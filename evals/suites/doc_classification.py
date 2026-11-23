"""Document-type classification.

  (a) DiT (microsoft/dit-base-finetuned-rvlcdip) on a REAL RVL-CDIP test subset
      (HF `jordyvl/rvl_cdip_100_examples_per_class`, 25 test pages per class, 16 classes).
      Reported: 16-class accuracy and invoice-vs-rest precision/recall (the signal the pipeline uses).
      Caveat: the subset's provenance relative to DiT's training split is not documented by the
      dataset card; treat as indicative.
  (b) Text-rule classifier on synthetic invoices / credit notes / POs / receipts.
"""
from __future__ import annotations

import io
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from evals.common import prf
from invoiceiq.classify.doc_classifier import classify_text
from invoiceiq.config import get_settings
from invoiceiq.ingest.pdf import load_pdf
from synth.generator import Generator
from synth.render import render_pdf


def run_dit(data_dir: Path, limit: int | None = None) -> dict:
    from PIL import Image
    from transformers import pipeline

    clf = pipeline("image-classification", model=get_settings().doc_image_model, device=-1)
    id2label = clf.model.config.id2label
    df = pd.read_parquet(data_dir / "raw" / "rvlcdip" / "test.parquet")
    if limit:
        df = df.groupby("label").head(limit)
    y, yhat = [], []
    for _, r in df.iterrows():
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        pred = clf(img, top_k=1)[0]["label"]
        y.append(id2label[int(r["label"])].lower())
        yhat.append(pred.lower())
    y, yhat = np.array(y), np.array(yhat)
    inv_t, inv_p = y == "invoice", yhat == "invoice"
    return {"dataset": "RVL-CDIP subset (jordyvl/rvl_cdip_100_examples_per_class, test)", "n": int(len(y)),
            "accuracy_16_class": round(float((y == yhat).mean()), 4),
            "invoice_vs_rest": prf(int((inv_t & inv_p).sum()), int((~inv_t & inv_p).sum()), int((inv_t & ~inv_p).sum())),
            "label_check": "dataset label ids mapped through the model's id2label (same RVL-CDIP ordering)"}


def run_text_rules(n_per_type: int = 30) -> dict:
    s = get_settings()
    g = Generator(505)
    vendors = g.vendors(20)
    out_dir = s.data_dir / "synthetic" / "eval_doctype"
    y, yhat = [], []
    for kind in ["invoice", "credit_note", "purchase_order", "receipt"]:
        for i in range(n_per_type):
            case = g.other_document(kind, vendors[i % len(vendors)])
            doc = load_pdf(render_pdf(case, out_dir / f"{kind}_{i}.pdf"))
            t, _, _ = classify_text(doc)
            y.append(kind)
            yhat.append(t.value)
    acc = float(np.mean(np.array(y) == np.array(yhat)))
    conf = Counter(f"{a}->{b}" for a, b in zip(y, yhat) if a != b)
    return {"dataset": f"synthetic, {n_per_type} per type x 4 types (seed 505)", "accuracy": round(acc, 4),
            "errors": dict(conf)}
