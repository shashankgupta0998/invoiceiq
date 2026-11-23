"""Label-anchored rule extractor.

Used as the *offline* stand-in for the VLM tier (deterministic, no keys), and as an
independent second opinion: when two different extractors agree, the value is very
likely right. Confidence is a fixed prior per rule type, not a model probability.
"""
from __future__ import annotations

import re

from invoiceiq.config import get_settings
from invoiceiq.extract.normalize import IBAN_RE, PO_RE, VAT_RE, field_valid, normalize_field
from invoiceiq.ingest.pdf import Document

LABELS = {
    "invoice_number": [r"invoice\s*(?:no\.?|number|#)\s*:?", r"document number", r"rechnungsnummer"],
    "invoice_date": [r"invoice date\s*:?", r"issue date", r"^date\b"],
    "po_number": [r"po number\s*:?", r"your order ref", r"purchase order(?! no)"],
    "currency": [r"currency\s*:?"],
    "subtotal": [r"subtotal", r"net amount", r"total excl\.? vat"],
    "tax_amount": [r"^vat\s+\d+%", r"^tax\s*\(", r"vat amount"],
    "total": [r"total due", r"amount payable", r"total incl\.? vat", r"^total\b(?!\s+excl)"],
}


class RuleExtractor:
    name = "rules"

    def extract(self, doc: Document) -> dict[str, tuple]:
        lines = [" ".join(w.text for w in ln) for ln in doc.lines()]
        text = "\n".join(lines)
        out: dict[str, tuple] = {}
        for f, pats in LABELS.items():
            for p in pats:  # pattern priority first, then document order
                for ln in lines:
                    m = re.search(p, ln, re.I)
                    if not m:
                        continue
                    rest = ln[m.end():].strip(" :")
                    tok = rest.split("  ")[0]
                    if f in {"invoice_number", "po_number", "currency"}:
                        tok = rest.split(" ")[0] if rest else ""
                    if f in {"subtotal", "tax_amount", "total"}:
                        nums = re.findall(r"-?[\d.,]+\d", rest)
                        tok = nums[-1] if nums else ""
                    if f == "invoice_date":
                        tok = " ".join(rest.split(" ")[:1])
                    v = normalize_field(f, tok)
                    if v is not None and field_valid(f, v) and f not in out:
                        out[f] = (v, 0.85, tok)
        if (m := IBAN_RE.search(text.replace("IBAN:", "IBAN "))) and field_valid("iban", m.group(0)):
            out["iban"] = (m.group(0), 0.9, m.group(0))
        buyer_vats = {get_settings().buyer_vat_id}
        vats = [v for v in VAT_RE.findall(text) if v not in buyer_vats]
        if vats:
            out["vendor_vat_id"] = (vats[0], 0.85, vats[0])
        if "po_number" not in out and (m := PO_RE.search(text)):
            out["po_number"] = (m.group(0), 0.7, m.group(0))
        if lines:  # vendor name: first line of the document is usually the letterhead
            first = lines[0]
            for title in ("INVOICE", "CREDIT NOTE", "RECEIPT", "PURCHASE ORDER"):
                first = first.replace(title, "").strip()
            if first:
                out["vendor_name"] = (normalize_field("vendor_name", first), 0.6, first)
        return out
