"""Ground-truth ExtractedInvoice from a synthetic case (isolates downstream components in evals/tests)."""
from __future__ import annotations

from invoiceiq.schemas import HEADER_FIELDS, ExtractedInvoice, FieldValue, LineItem
from synth.generator import InvoiceCase


def oracle_extraction(c: InvoiceCase) -> ExtractedInvoice:
    fields = {f: FieldValue(value=c.header.get(f), raw_confidence=1.0, confidence=1.0, source="oracle") for f in HEADER_FIELDS}
    lines = [LineItem(description=l["description"], qty=l["qty"], unit_price=l["unit_price"], amount=l["amount"]) for l in c.lines]
    return ExtractedInvoice(fields=fields, lines=lines, lines_confidence=1.0, extraction_path=["oracle"])
