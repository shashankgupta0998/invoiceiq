"""Extraction on REAL receipts: SROIE (ICDAR 2019) via the HF dataset `darentang/sroie`.

SROIE ships OCR words + boxes + per-word BIO labels (company, date, address, total).

Systems compared on SROIE *test* (347 docs), same metric throughout:
  * baseline : zero-shot LayoutLM document-QA (impira/layoutlm-document-qa, impira/layoutlm-invoices)
  * finetuned: LiLT token classification fine-tuned on SROIE train (scripts/finetune_sroie.py),
               with the address-aware multi-line merge (ablation: best single span)
  * cascade  : fine-tuned model first; fields below the calibrated accept threshold get a second
               opinion from the doc-QA model (agreement -> accept; disagreement -> higher calibrated conf)
  * vlm      : vision-LLM tier - only with ANTHROPIC_API_KEY; otherwise recorded as not_run

Metrics:
  * PRIMARY  field-level P/R/F1 with normalised exact match (lower-case alphanumerics; amounts to the
             cent; dates by parsed value) - unchanged from the baseline run.
  * SECONDARY token-level F1 per field (bag of normalised whitespace tokens, averaged over docs with
             gold). Reported because exact match scores a 20-token address with one OCR-token slip
             as a total miss; it is shown next to, never instead of, exact match.
Calibration: isotonic fit on the 15 % dev split of SROIE train (held out from fine-tuning), evaluated
on test; the accept threshold is the lowest one that reaches 99 % field precision on dev.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from evals.common import field_counts, pct, prf
from invoiceiq.extract.calibration import Calibrator, ece, threshold_for_precision
from invoiceiq.extract.layout import SROIE_QUESTIONS, LayoutQAExtractor
from invoiceiq.extract.normalize import parse_amount, parse_date
from invoiceiq.ingest.pdf import from_word_boxes

TAGS = {"company": (1, 2), "date": (3, 4), "address": (5, 6), "total": (7, 8)}
FIELDS = list(TAGS)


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


def token_f1(pred, gold) -> float:
    g = Counter(t for t in (_norm(x) for x in str(gold or "").split()) if t)
    p = Counter(t for t in (_norm(x) for x in str(pred or "").split()) if t)
    if not g or not p:
        return 0.0
    tp = sum((g & p).values())
    if not tp:
        return 0.0
    pr, rc = tp / sum(p.values()), tp / sum(g.values())
    return 2 * pr * rc / (pr + rc)


def load(split: str, data_dir: Path, limit: int | None = None, ids: set | None = None):
    df = pd.read_parquet(data_dir / "raw" / "sroie" / f"{split}.parquet")
    if ids is not None:
        df = df[df["id"].isin(ids)]
    if limit:
        df = df.head(limit)
    docs = []
    for _, r in df.iterrows():
        words, boxes, tags = list(r["words"]), [list(map(int, b)) for b in r["bboxes"]], list(r["ner_tags"])
        gold = {f: " ".join(w for w, t in zip(words, tags) if t in ids_) or None for f, ids_ in TAGS.items()}
        docs.append((r["id"], from_word_boxes(words, boxes), gold))
    return docs


def _row(doc_id, f, pred, score, gold):
    return {"doc": doc_id, "field": f, "pred": pred, "score": float(score), "gold": gold,
            "correct": int(gold is not None and pred is not None and match(f, pred, gold))}


def run_docqa(model: str, docs) -> tuple[list[dict], list[float]]:
    ex = LayoutQAExtractor(model=model)
    out, lat = [], []
    for doc_id, doc, gold in docs:
        t = time.perf_counter()
        res = ex.extract(doc, SROIE_QUESTIONS, validate=False)
        lat.append((time.perf_counter() - t) * 1000)
        out += [_row(doc_id, f, res[f][2], res[f][1], gold[f]) for f in FIELDS]
    return out, lat


def run_tokcls(extractor, docs, merge_address: bool = True) -> tuple[list[dict], list[float]]:
    out, lat = [], []
    for doc_id, doc, gold in docs:
        t = time.perf_counter()
        res = extractor.extract(doc, merge_address=merge_address)
        lat.append((time.perf_counter() - t) * 1000)
        out += [_row(doc_id, f, res[f][0], res[f][1], gold[f]) for f in FIELDS]
    return out, lat


def scores(rows: list[dict]) -> dict:
    per = {}
    for f in FIELDS:
        fr = [r for r in rows if r["field"] == f]
        c = np.array([field_counts(r["pred"], r["gold"], lambda p, g, f=f: match(f, p, g)) for r in fr])
        per[f] = prf(*map(int, c.sum(0)))
        per[f]["token_f1"] = round(float(np.mean([token_f1(r["pred"], r["gold"]) for r in fr if r["gold"]])), 4)
    tot = np.array([[per[f]["tp"], per[f]["fp"], per[f]["fn"]] for f in per]).sum(0)
    tf = [token_f1(r["pred"], r["gold"]) for r in rows if r["gold"]]
    return {"per_field": per, "micro": prf(*map(int, tot)), "token_f1_mean": round(float(np.mean(tf)), 4)}


def fit_field_calibrators(dev_rows) -> dict[str, Calibrator]:
    dv = [r for r in dev_rows if r["gold"] is not None]
    return {f: Calibrator.fit([r["score"] for r in dv if r["field"] == f], [r["correct"] for r in dv if r["field"] == f])
            for f in FIELDS}


def field_thresholds(dev_rows, cals: dict | None) -> dict[str, float | None]:
    """Per field: lowest calibrated threshold reaching 99 % precision on dev (None = never auto-accept)."""
    dv = [r for r in dev_rows if r["gold"] is not None]
    out = {}
    for f in FIELDS:
        fr = [r for r in dv if r["field"] == f]
        p = [cals[f](r["score"]) if cals else r["score"] for r in fr]
        out[f] = threshold_for_precision(p, [r["correct"] for r in fr], 0.99, min_support=10)
    return out


def calib_report(dev_rows, test_rows, cals: dict | None, label: str) -> dict:
    """cals: per-field calibrators fit on dev (None = scores are already calibrated probabilities)."""
    te = [r for r in test_rows if r["gold"] is not None]
    raw = np.array([r["score"] for r in te])
    cp = np.array([cals[r["field"]](r["score"]) if cals else r["score"] for r in te])
    y = np.array([r["correct"] for r in te])
    e_raw, b_raw = ece(raw, y)
    e_cal, b_cal = ece(cp, y)
    taus = field_thresholds(dev_rows, cals)
    rep = {"system": label, "fit_on": f"SROIE train dev split ({len({r['doc'] for r in dev_rows})} docs), per-field isotonic",
           "eval_on": "SROIE test", "base_accuracy": round(float(y.mean()), 4), "ece_raw": round(e_raw, 4),
           "ece_calibrated": round(e_cal, 4), "reliability_raw": b_raw, "reliability_calibrated": b_cal,
           "target_field_precision": 0.99, "per_field_thresholds_from_dev": {f: (None if t is None else round(t, 4)) for f, t in taus.items()}}
    rep["straight_through"] = _stp(te, cp, y, taus)
    rep["_curves"] = {"raw": (raw, y), "calibrated": (cp, y)}
    return rep, taus


def _stp(te, cp, y, taus) -> dict:
    acc = np.array([taus[r["field"]] is not None and c >= taus[r["field"]] for r, c in zip(te, cp)])
    docs: dict = {}
    for r, a in zip(te, acc):
        docs.setdefault(r["doc"], {})[r["field"]] = a
    by_field = {}
    for f in FIELDS:
        m = np.array([r["field"] == f for r in te])
        by_field[f] = {"coverage": round(float(acc[m].mean()), 4),
                       "precision": round(float(y[m & acc].mean()), 4) if (m & acc).any() else None}
    return {"field_coverage": round(float(acc.mean()), 4), "by_field": by_field,
            "field_precision_at_threshold": round(float(y[acc].mean()), 4) if acc.any() else None,
            "doc_straight_through_rate": round(float(np.mean([all(v.values()) for v in docs.values()])), 4),
            "doc_straight_through_rate_excl_address": round(float(np.mean(
                [all(a for f, a in v.items() if f != "address") for v in docs.values()])), 4)}


def cascade_rows(first: list[dict], second: list[dict], cal1: dict, cal2: dict, tau1: dict) -> list[dict]:
    """Per field: keep tier 1 if it clears its dev threshold; else consult tier 2.
    Output score is a calibrated confidence (per-field calibrators of the tier that supplied the value)."""
    idx2 = {(r["doc"], r["field"]): r for r in second}
    out = []
    for r in first:
        f = r["field"]
        c1 = cal1[f](r["score"])
        s = idx2[(r["doc"], f)]
        if (tau1[f] is not None and c1 >= tau1[f]) or s["pred"] is None:
            pred, conf, src = r["pred"], c1, "finetuned"
        else:
            c2 = cal2[f](s["score"])
            if r["pred"] is not None and match(f, r["pred"], s["pred"]):
                pred, conf, src = r["pred"], max(c1, c2), "agree"
            elif c2 > c1:
                pred, conf, src = s["pred"], c2, "docqa"
            else:
                pred, conf, src = r["pred"], c1, "finetuned"
        nr = _row(r["doc"], f, pred, conf, r["gold"])
        nr["source"] = src
        out.append(nr)
    return out


def run(data_dir: Path, models: list[str], limit: int | None = None, finetuned_dir: Path | None = None) -> dict:
    from invoiceiq.extract.token_cls import TokenClsExtractor, available, best_device

    test = load("test", data_dir, limit)
    res: dict = {"dataset": "SROIE test (darentang/sroie)", "n_docs": len(test), "fields": FIELDS,
                 "metric": "PRIMARY field-level P/R/F1 normalised exact match; SECONDARY token-level F1 (see docstring)",
                 "systems": {}, "latency_ms_per_doc": {}}
    rows: dict[str, list] = {}
    for m in models:
        rows[m], lat = run_docqa(m, test)
        res["systems"][f"baseline: {m} (zero-shot doc-QA)"] = scores(rows[m])
        res["latency_ms_per_doc"][m] = {"p50": pct(lat, 50), "p95": pct(lat, 95)}
    qa = "impira/layoutlm-invoices" if "impira/layoutlm-invoices" in models else models[0]

    if finetuned_dir is None or not available(finetuned_dir):
        res["finetuned"] = {"status": "not_run", "reason": "no fine-tuned weights: python scripts/finetune_sroie.py"}
        return res
    log = json.loads((finetuned_dir / "training_log.json").read_text())
    dev_ids = set(json.loads((finetuned_dir / "split.json").read_text())["dev_ids"])
    dev = load("train", data_dir, limit, ids=dev_ids)
    ext = TokenClsExtractor(str(finetuned_dir), device=best_device())
    ft, lat = run_tokcls(ext, test)
    res["systems"]["finetuned: LiLT token-cls + address merge"] = scores(ft)
    res["latency_ms_per_doc"]["finetuned"] = {"p50": pct(lat, 50), "p95": pct(lat, 95), "device": ext.device}
    ft_nomerge, _ = run_tokcls(ext, test, merge_address=False)
    res["systems"]["ablation: LiLT token-cls, best single span (no address merge)"] = scores(ft_nomerge)
    res["training"] = {k: v for k, v in log.items()}

    # calibration (dev -> test) for the fine-tuned model and for the doc-QA baseline
    ft_dev, _ = run_tokcls(ext, dev)
    qa_dev, _ = run_docqa(qa, dev)
    cal_ft, cal_qa = fit_field_calibrators(ft_dev), fit_field_calibrators(qa_dev)
    rep_ft, tau_ft = calib_report(ft_dev, ft, cal_ft, "finetuned LiLT")
    rep_qa, _ = calib_report(qa_dev, rows[qa], cal_qa, f"baseline {qa}")
    (finetuned_dir / "calibration.json").write_text(json.dumps({
        "fit_on": "SROIE train dev split", "target_precision": 0.99, "score": "product of word max-probs",
        "calibrators": {f: {"xs": c.xs, "ys": c.ys} for f, c in cal_ft.items()},
        "thresholds": tau_ft}))

    cas_test = cascade_rows(ft, rows[qa], cal_ft, cal_qa, tau_ft)
    cas_dev = cascade_rows(ft_dev, qa_dev, cal_ft, cal_qa, tau_ft)
    res["systems"]["cascade: LiLT -> doc-QA second opinion"] = scores(cas_test)
    res["systems"]["cascade: LiLT -> doc-QA second opinion"]["routing"] = dict(Counter(r["source"] for r in cas_test))
    rep_cas, _ = calib_report(cas_dev, cas_test, None, "cascade (already-calibrated confidences, per-field thresholds from dev)")
    res["calibration"] = {"finetuned": rep_ft, "baseline_docqa": rep_qa, "cascade": rep_cas}
    res["vlm"] = run_vlm(test[:100]) if _live() else {
        "status": "not_run", "reason": "ANTHROPIC_API_KEY not present in the eval environment; no VLM numbers were produced"}
    res["_curves"] = {"baseline": rep_qa.pop("_curves"), "finetuned": rep_ft.pop("_curves")}
    rep_cas.pop("_curves")
    return res


def _live() -> bool:
    from invoiceiq.config import get_settings

    return get_settings().llm_live


def run_vlm(docs) -> dict:
    """Live LLM tier on a bounded sample. SROIE parquet has no page images, so the model gets the OCR text
    laid out line by line (text-only); cost and latency come from the LiteLLM usage ledger."""
    from invoiceiq.llm.client import get_llm, start_ledger

    llm, rows, lat, cost = get_llm(), [], [], []
    for doc_id, doc, gold in docs:
        led = start_ledger()
        t = time.perf_counter()
        out = llm.complete_json("sroie_vlm", "vlm", "Extract receipt fields. Return only JSON; null if absent.",
                                'Return {"company": str, "date": str, "address": str, "total": str} copied verbatim '
                                "from this receipt text:\n" + doc.text[:6000], mock=lambda: {}, max_tokens=400)
        lat.append((time.perf_counter() - t) * 1000)
        cost.append(led.cost_usd)
        rows += [_row(doc_id, f, out.get(f), 1.0, gold[f]) for f in FIELDS]
    return {"status": "measured", "n_docs": len(docs), "input": "OCR text only (no images in the dataset)",
            **scores(rows), "cost_usd_per_doc_mean": round(float(np.mean(cost)), 6),
            "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95)}}
