"""Document-type classification (invoice / credit note / receipt / PO / other).

Two signals:
  * text-layer rules over the document title and key phrases (cheap, precise on digital PDFs)
  * DiT image classifier (HF image-classification, microsoft/dit-base-finetuned-rvlcdip)
    for scans or when text rules are unsure. RVL-CDIP has an `invoice` class but no receipt/PO
    classes, so DiT only separates invoice-like from everything else.
"""
from __future__ import annotations

import io
import math
import re
from functools import lru_cache

from invoiceiq.config import get_settings
from invoiceiq.ingest.pdf import Document
from invoiceiq.schemas import DocType

TITLE_PATTERNS = {
    DocType.CREDIT_NOTE: [r"^credit (note|memo)$", r"^gutschrift$", r"\bcredit note\b"],
    DocType.PURCHASE_ORDER: [r"^purchase order$", r"^bestellung$"],
    DocType.RECEIPT: [r"^(sales )?receipt$", r"^cash receipt$"],
    DocType.INVOICE: [r"^(tax )?invoice$", r"^rechnung$", r"^facture$"],
}
PHRASES = {
    DocType.INVOICE: [r"\biban\b", r"\bdue date\b", r"invoice (no|number|#)", r"amount payable", r"total due"],
    DocType.RECEIPT: [r"thank you for your (purchase|visit)", r"\bpaid\b", r"\bchange\b", r"\bcash\b"],
    DocType.PURCHASE_ORDER: [r"order date", r"\bbuyer:"],
    DocType.CREDIT_NOTE: [r"credit for", r"returned goods"],
}


def classify_text(doc: Document) -> tuple[DocType, float, dict[str, float]]:
    lines = [" ".join(w.text for w in ln).strip().lower() for ln in doc.lines()]
    scores = {t: 0.0 for t in DocType}
    head = lines[:15]
    for t, pats in TITLE_PATTERNS.items():
        for ln in head:
            # titles are short standalone lines; also catch a title sharing a line with vendor text
            for tok in [ln] + re.split(r"\s{2,}", ln):
                if any(re.search(p, tok) for p in pats) and len(tok) <= 20:
                    scores[t] += 4.0
        for ln in head:
            if any(re.search(p, ln) for p in pats if "\\b" in p):
                scores[t] += 1.0
    body = "\n".join(lines)
    for t, pats in PHRASES.items():
        scores[t] += sum(1.0 for p in pats if re.search(p, body))
    scores[DocType.OTHER] = 1.5
    z = sum(math.exp(v) for v in scores.values())
    probs = {t.value: math.exp(v) / z for t, v in scores.items()}
    best = max(scores, key=scores.get)
    return best, probs[best.value], probs


@lru_cache
def _dit():
    from transformers import pipeline

    return pipeline("image-classification", model=get_settings().doc_image_model, device=-1)


def classify_image(png: bytes) -> tuple[DocType, float, str]:
    from PIL import Image

    out = _dit()(Image.open(io.BytesIO(png)).convert("RGB"), top_k=3)
    top = out[0]
    label = top["label"].lower()
    return (DocType.INVOICE if label == "invoice" else DocType.OTHER), float(top["score"]), label


def classify(doc: Document, use_image: bool | None = None) -> tuple[DocType, float, dict]:
    t, p, probs = classify_text(doc)
    info: dict = {"text_probs": probs, "method": "text"}
    use_image = get_settings().doc_image_classifier if use_image is None else use_image
    if (p < 0.8 or not doc.words) and use_image:
        try:
            it, ip, label = classify_image(doc.page_png())
            info.update(method="text+image", image_label=label, image_score=ip)
            if not doc.words or p < 0.5:
                return it, ip, info
        except Exception as e:  # model not downloaded etc.
            info["image_error"] = str(e)[:200]
    return t, p, info
