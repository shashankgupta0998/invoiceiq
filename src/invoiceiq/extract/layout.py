"""Tier 1: layout-aware document QA (HF `document-question-answering` task).

Default model: impira/layoutlm-document-qa (LayoutLM v1 fine-tuned for DocVQA-style QA).
It consumes words + 0-1000 boxes from the PDF text layer, so no OCR engine is needed
for digital PDFs. Each field is a question; the model's span score is the raw confidence.
Top-k candidates are re-ranked by syntactic validity (e.g. IBAN checksum) before choosing.
"""
from __future__ import annotations

from functools import lru_cache

from invoiceiq.config import get_settings
from invoiceiq.extract.normalize import field_valid, normalize_field
from invoiceiq.ingest.pdf import Document

INVOICE_QUESTIONS = {
    "invoice_number": "What is the invoice number?",
    "invoice_date": "What is the invoice date?",
    "vendor_name": "What is the name of the company that issued this invoice?",
    "vendor_vat_id": "What is the VAT ID of the seller?",
    "iban": "What is the IBAN?",
    "po_number": "What is the purchase order number?",
    "currency": "What is the currency?",
    "subtotal": "What is the net amount before tax?",
    "tax_amount": "What is the VAT amount?",
    "total": "What is the total amount payable?",
}

SROIE_QUESTIONS = {
    "company": "What is the company name?",
    "date": "What is the date?",
    "address": "What is the address of the company?",
    "total": "What is the total amount?",
}


@lru_cache
def _qa_pipeline(model: str):
    from transformers import pipeline

    return pipeline("document-question-answering", model=model, device=-1)


class LayoutQAExtractor:
    name = "layoutlm-docqa"

    def __init__(self, model: str | None = None, top_k: int = 3):
        self.model = model or get_settings().layout_model
        self.top_k = top_k

    def answer(self, doc: Document, question: str) -> list[dict]:
        wb = doc.word_boxes()
        if not wb:
            return []
        out = _qa_pipeline(self.model)(image=None, question=question, word_boxes=wb, top_k=self.top_k)
        return out if isinstance(out, list) else [out]

    def extract(self, doc: Document, questions: dict[str, str] | None = None, validate: bool = True) -> dict[str, tuple]:
        """Returns {field: (normalised_value, raw_score, raw_answer)}."""
        questions = questions or INVOICE_QUESTIONS
        res = {}
        for name, q in questions.items():
            cands = self.answer(doc, q)
            chosen = None
            for c in cands:
                v = normalize_field(name, c.get("answer"))
                if name == "vendor_vat_id" and v == get_settings().buyer_vat_id:
                    continue  # the buyer's own VAT ID is printed on every invoice
                if v is not None and (not validate or name not in INVOICE_QUESTIONS or field_valid(name, v)):
                    chosen = (v, float(c["score"]), c.get("answer"))
                    break
            if chosen is None and cands:
                c = cands[0]
                chosen = (normalize_field(name, c.get("answer")), float(c["score"]) * 0.5, c.get("answer"))
            res[name] = chosen or (None, 0.0, None)
        return res
