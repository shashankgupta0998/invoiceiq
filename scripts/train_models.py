"""Train / fit the small models the pipeline loads at runtime (all on synthetic training worlds,
disjoint seeds from the evaluation worlds):

  models/gl_classifier.npz        bge-small embeddings + logistic regression (train items only)
  models/risk_xgb.json            XGBoost duplicate/fraud model
  models/calibration_invoice.json isotonic calibration of LayoutLM doc-QA scores on invoices

Usage: python scripts/train_models.py [--skip-calibration]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "src")]

from invoiceiq.config import get_settings  # noqa: E402
from invoiceiq.embeddings import get_embedder  # noqa: E402
from invoiceiq.extract.calibration import Calibrator  # noqa: E402
from invoiceiq.gl.classifier import GLClassifier, item_split, training_texts  # noqa: E402
from invoiceiq.risk.model import RiskModel  # noqa: E402
from synth.catalog import catalog  # noqa: E402
from synth.generator import Generator  # noqa: E402
from synth.risk_dataset import build_rows  # noqa: E402

TRAIN_SEED_RISK = 101
TRAIN_SEED_CAL = 202


def calibration_samples(seed: int, n: int, out_dir: Path):
    from invoiceiq.extract.cascade import Cascade
    from invoiceiq.extract.normalize import values_match
    from invoiceiq.ingest.pdf import load_pdf
    from invoiceiq.schemas import HEADER_FIELDS
    from synth.render import render_pdf

    w = Generator(seed).world(n_vendors=30, n_history=0, n_cases=n)
    cas = Cascade(calibrator=Calibrator(), enable_fallback=False)
    scores, correct = [], []
    for c in w.cases:
        doc = load_pdf(render_pdf(c, out_dir / f"{c.case_id}.pdf"))
        fields = cas.layout_pass(doc)
        for f in HEADER_FIELDS:
            fv = fields[f]
            if fv.value is None and c.header.get(f) is None:
                continue
            scores.append(fv.raw_confidence)
            correct.append(int(values_match(f, fv.value, c.header.get(f))))
    return scores, correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-calibration", action="store_true")
    args = ap.parse_args()
    s = get_settings()
    emb = get_embedder()
    print("embedder:", emb.name)

    train_items, _ = item_split(catalog(), seed=0)
    X, y = training_texts(train_items, seed=0)
    GLClassifier(emb).fit(X, y).save(s.models_dir / "gl_classifier.npz")
    print(f"GL classifier: {len(X)} training texts from {len(train_items)} items")

    world = Generator(TRAIN_SEED_RISK).world(n_vendors=40, n_history=250, n_cases=900)
    rows, labels, _ = build_rows(world, emb)
    RiskModel().fit(rows, labels).save(s.models_dir / "risk_xgb.json")
    print(f"Risk model: {len(rows)} rows, {sum(labels)} positives")

    if not args.skip_calibration:
        sc, co = calibration_samples(TRAIN_SEED_CAL, 120, s.data_dir / "synthetic" / "calibration")
        Calibrator.fit(sc, co).save(s.models_dir / "calibration_invoice.json")
        print(f"Calibration: {len(sc)} field observations, raw accuracy {sum(co) / len(co):.3f}")


if __name__ == "__main__":
    main()
