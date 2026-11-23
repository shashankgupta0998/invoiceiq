"""Extraction on REAL receipts: SROIE (ICDAR 2019) via the HF dataset `darentang/sroie`.

SROIE ships OCR words + boxes + per-word labels (company, date, address, total). We ask the
LayoutLM document-QA models one question per field and score normalised exact match.
Calibration (isotonic) is fit on the SROIE *train* split and evaluated on *test*.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from evals.common import field_counts, prf
from invoiceiq.extract.calibration import Calibrator, ece, threshold_for_precision
from invoiceiq.extract.layout import SROIE_QUESTIONS, LayoutQAExtractor
from invoiceiq.extract.normalize import normalize_field, parse_amount, parse_date
from invoiceiq.ingest.pdf import from_word_boxes

TAGS = {"company": (1, 2), "date": (3, 4), "address": (5, 6), "total": (7, 8)}


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def match(field: str, pred, gold) -> bool:
    if field == "total":
        p, g = parse_amount(pred), parse_amount(gold)
        return p is not None and g is not None and abs(p - g) < 0.005
    if field == "date":
        pd_, gd = parse_date(pred), parse_date(gold)
        return (pd_ is not None and pd_ == gd) or _norm(pred) == _norm(gold)
    return _norm(pred) == _norm(gold)


def load(split: str, data_dir: Path, limit: int | None = None):
    df = pd.read_parquet(data_dir / "raw" / "sroie" / f"{split}.parquet")
    if limit:
        df = df.head(limit)
    docs = []
    for _, r in df.iterrows():
        words, boxes, tags = list(r["words"]), [list(map(int, b)) for b in r["bboxes"]], list(r["ner_tags"])
        gold = {f: " ".join(w for w, t in zip(words, tags) if t in ids) or None for f, ids in TAGS.items()}
        docs.append((r["id"], from_word_boxes(words, boxes), gold))
    return docs


def run_model(model: str, docs) -> list[dict]:
    ex = LayoutQAExtractor(model=model)
    out = []
    for doc_id, doc, gold in docs:
        res = ex.extract(doc, SROIE_QUESTIONS, validate=False)
        for f in SROIE_QUESTIONS:
            v, score, raw = res[f]
            out.append({"doc": doc_id, "field": f, "pred": raw, "score": score, "gold": gold[f],
                        "correct": int(gold[f] is not None and match(f, raw, gold[f]))})
    return out


def scores(rows: list[dict]) -> dict:
    per = {}
    for f in SROIE_QUESTIONS:
        c = np.array([field_counts(r["pred"], r["gold"], lambda p, g, f=f: match(f, p, g)) for r in rows if r["field"] == f])
        per[f] = prf(*map(int, c.sum(0)))
    tot = np.array([[per[f]["tp"], per[f]["fp"], per[f]["fn"]] for f in per]).sum(0)
    return {"per_field": per, "micro": prf(*map(int, tot))}


def run(data_dir: Path, models: list[str], limit: int | None = None, cal_model: str | None = None) -> dict:
    test = load("test", data_dir, limit)
    results = {"dataset": "SROIE test (darentang/sroie)", "n_docs": len(test), "fields": list(SROIE_QUESTIONS),
               "metric": "field-level P/R/F1, normalised exact match", "models": {}}
    rows_by_model = {}
    for m in models:
        rows = run_model(m, test)
        rows_by_model[m] = rows
        results["models"][m] = scores(rows)
    best = cal_model or max(models, key=lambda m: results["models"][m]["micro"]["f1"])
    results["selected_model"] = best

    # ---- calibration on the selected model: fit on train, evaluate on test
    train = load("train", data_dir, limit)
    tr = run_model(best, train)
    tr = [r for r in tr if r["gold"] is not None]
    te = [r for r in rows_by_model[best] if r["gold"] is not None]
    cal = Calibrator.fit([r["score"] for r in tr], [r["correct"] for r in tr])
    raw_p = np.array([r["score"] for r in te])
    cal_p = np.array([cal(r["score"]) for r in te])
    y = np.array([r["correct"] for r in te])
    e_raw, bins_raw = ece(raw_p, y)
    e_cal, bins_cal = ece(cal_p, y)
    tau = threshold_for_precision([cal(r["score"]) for r in tr], [r["correct"] for r in tr], 0.99)
    stp = {}
    if tau is not None:
        acc = cal_p >= tau
        docs = {}
        for r, a in zip(te, acc):
            docs.setdefault(r["doc"], []).append(a)
        stp = {"threshold": round(tau, 4), "field_coverage": round(float(acc.mean()), 4),
               "field_precision_at_threshold": round(float(y[acc].mean()), 4) if acc.any() else None,
               "doc_straight_through_rate": round(float(np.mean([all(v) for v in docs.values()])), 4)}
    results["calibration"] = {"fit_on": f"SROIE train ({len(train)} docs, {len(tr)} field obs)", "eval_on": "SROIE test",
                              "base_accuracy": round(float(y.mean()), 4),
                              "ece_raw": round(e_raw, 4), "ece_calibrated": round(e_cal, 4),
                              "reliability_raw": bins_raw, "reliability_calibrated": bins_cal,
                              "target_field_precision": 0.99, "straight_through": stp or "target precision not reachable"}
    results["_curves"] = {"raw": (raw_p, y), "calibrated": (cal_p, y)}
    return results
