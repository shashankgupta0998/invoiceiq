"""Extraction cascade: cheap layout model first, expensive tier only where it is unsure.

  1. LayoutLM doc-QA on every header field  -> raw score -> calibrated P(correct)
  2. Cross-field checks (validators, subtotal + tax == total)
  3. Fields below the accept threshold (or failing checks) -> fallback tier:
       live:    vision LLM (claude-sonnet via LiteLLM) on the page image + text layer
       offline: deterministic label-anchored rule extractor
     Agreement between independent tiers raises confidence; disagreement forces review.
  4. Line items: geometric table parser; low arithmetic consistency -> VLM (live) or review.
"""
from __future__ import annotations

import json
from pathlib import Path

from invoiceiq.config import get_settings
from invoiceiq.extract.calibration import Calibrator
from invoiceiq.extract.layout import INVOICE_QUESTIONS, LayoutQAExtractor
from invoiceiq.extract.normalize import field_valid, normalize_field, values_match
from invoiceiq.extract.rules import RuleExtractor
from invoiceiq.extract.tables import parse_line_items
from invoiceiq.ingest.pdf import Document
from invoiceiq.llm.client import get_llm
from invoiceiq.schemas import HEADER_FIELDS, ExtractedInvoice, FieldValue, LineItem

# fine-tuned model's SROIE entity -> AP header field
TOKCLS_FIELDS = {"company": "vendor_name", "date": "invoice_date", "total": "total"}

VLM_SYSTEM = ("You extract fields from supplier invoices for an accounts-payable team. Return only JSON. "
              "Use null when a field is not printed on the document; never guess.")


def _vlm_prompt(fields: list[str], text: str, want_lines: bool) -> str:
    spec = {f: "string|number|null" for f in fields}
    if want_lines:
        spec["lines"] = [{"description": "string", "qty": "number", "unit_price": "number", "amount": "number"}]
    return (f"Extract these fields as JSON with keys {json.dumps(spec)}. Dates as YYYY-MM-DD, amounts as numbers "
            f"without currency.\nText layer of the page (may be imperfect):\n{text[:6000]}")


class Cascade:
    def __init__(self, layout: LayoutQAExtractor | None = None, calibrator: Calibrator | None = None,
                 threshold: float | None = None, enable_fallback: bool = True, use_finetuned: bool | None = None):
        s = get_settings()
        self.layout = layout or (LayoutQAExtractor() if s.layout_backend == "hf" else None)
        self.rules = RuleExtractor()
        self.cal = calibrator or Calibrator.load(Path(s.models_dir) / "calibration_invoice.json")
        self.threshold = s.field_accept_threshold if threshold is None else threshold
        self.enable_fallback = enable_fallback
        self.tokcls, self.tokcls_cal = None, {}
        if s.use_finetuned_extractor if use_finetuned is None else use_finetuned:
            from invoiceiq.extract.token_cls import TokenClsExtractor, available, load_field_calibration

            d = Path(s.finetuned_extractor_dir)
            if s.layout_backend == "hf" and available(d):
                self.tokcls = TokenClsExtractor(str(d), device="cpu")
                self.tokcls_cal, _ = load_field_calibration(d)

    # ------------------------------------------------------------------ tiers
    def layout_pass(self, doc: Document) -> dict[str, FieldValue]:
        out = {}
        raw = self.layout.extract(doc, INVOICE_QUESTIONS) if self.layout else {}
        for f in HEADER_FIELDS:
            v, score, _ = raw.get(f, (None, 0.0, None))
            conf = self.cal(score) if v is not None else 0.0
            if v is not None and not field_valid(f, v):
                conf = min(conf, 0.3)
            out[f] = FieldValue(value=v, raw_confidence=round(score, 4), confidence=round(conf, 4), source="layout")
        if self.tokcls is not None:
            # fine-tuned token classifier: per field, keep whichever tier is more confident after calibration
            res = self.tokcls.extract(doc)
            for src, f in TOKCLS_FIELDS.items():
                text, score = res[src]
                v = normalize_field(f, text)
                if v is None or not field_valid(f, v):
                    continue
                conf = self.tokcls_cal[src](score) if src in self.tokcls_cal else score
                if conf > out[f].confidence:
                    out[f] = FieldValue(value=v, raw_confidence=round(score, 4), confidence=round(conf, 4),
                                        source="finetuned")
        return out

    def fallback_pass(self, doc: Document, fields: list[str], want_lines: bool) -> tuple[dict[str, tuple], list[LineItem] | None, str]:
        rules = self.rules.extract(doc)

        def mock() -> dict:
            d = {f: (rules[f][0] if f in rules else None) for f in fields}
            d["_conf"] = {f: rules[f][1] for f in fields if f in rules}
            return d

        llm = get_llm()
        data = llm.complete_json("extract_fallback", "vlm", VLM_SYSTEM, _vlm_prompt(fields, doc.text, want_lines),
                                 mock=mock, images=[doc.page_png()] if llm.live else None, max_tokens=1500)
        live = llm.live and not data.get("_llm_fallback")
        confs = data.get("_conf", {})
        out = {}
        for f in fields:
            v = normalize_field(f, data.get(f))
            if v is not None:
                out[f] = (v, 0.9 if live else confs.get(f, 0.6))
        lines = None
        if want_lines and live and isinstance(data.get("lines"), list):
            try:
                lines = [LineItem(description=str(l["description"]), qty=float(l["qty"]), unit_price=float(l["unit_price"]),
                                  amount=float(l["amount"])) for l in data["lines"]]
            except (KeyError, TypeError, ValueError):
                lines = None
        return out, lines, ("vlm" if live else "fallback")

    # ------------------------------------------------------------------ orchestration
    def extract(self, doc: Document) -> ExtractedInvoice:
        fields = self.layout_pass(doc)
        path = ["layout"] if self.layout else []
        self._arith(fields)
        sub = fields["subtotal"].value
        lines, lconf = parse_line_items(doc, sub if fields["subtotal"].confidence >= self.threshold else None)
        lines_source = "layout"

        weak = [f for f, fv in fields.items() if fv.confidence < self.threshold]
        want_lines = lconf < 0.9
        if self.enable_fallback and (weak or want_lines):
            fb, fb_lines, tier = self.fallback_pass(doc, weak or ["total"], want_lines)
            path.append(f"{tier}:{','.join(weak) or 'lines'}")
            for f in weak:
                if f not in fb:
                    continue
                v, c = fb[f]
                cur = fields[f]
                if cur.value is not None and values_match(f, cur.value, v):
                    # two independent extractors agree
                    fields[f] = FieldValue(value=cur.value, raw_confidence=cur.raw_confidence,
                                           confidence=round(max(cur.confidence, 0.95 if c >= 0.85 else c), 4),
                                           source=f"layout+{tier}")
                elif cur.value is None or not field_valid(f, cur.value) or c > cur.confidence:
                    # a valid-but-different layout answer is a disagreement: keep some doubt
                    disagree = cur.value is not None and field_valid(f, cur.value)
                    fields[f] = FieldValue(value=v, raw_confidence=cur.raw_confidence,
                                           confidence=round(c * (0.9 if disagree else 1.0), 4), source=tier)
            if fb_lines:
                lines, lconf, lines_source = fb_lines, 0.9, tier
            self._arith(fields)
        for f, fv in fields.items():
            if fv.value is not None and not field_valid(f, fv.value):
                fv.value, fv.confidence = None, 0.0  # never pass a syntactically invalid value downstream
            fv.needs_review = fv.confidence < self.threshold
        return ExtractedInvoice(fields=fields, lines=lines, lines_confidence=lconf, lines_source=lines_source,
                                extraction_path=path)

    @staticmethod
    def _arith(fields: dict[str, FieldValue]) -> None:
        """subtotal + tax == total is strong joint evidence; a violation lowers all three."""
        s, t, tot = (fields[k].value for k in ("subtotal", "tax_amount", "total"))
        if None in (s, t, tot):
            return
        ok = abs(s + t - tot) < 0.02
        for k in ("subtotal", "tax_amount", "total"):
            fv = fields[k]
            fv.confidence = round(max(fv.confidence, 0.97) if ok else min(fv.confidence, 0.5), 4)
