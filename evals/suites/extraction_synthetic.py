"""Extraction on synthetic AP invoices (3 layouts, 3 number/date formats) - invoice-specific fields.

Variants:
  layout   : LayoutLM doc-QA only (calibrated with the isotonic map fit on a disjoint seed)
  fallback : rule tier only (the offline stand-in for the VLM)
  cascade  : layout -> fallback on low-confidence fields (what the pipeline runs)
  vlm / cascade+vlm : need ANTHROPIC_API_KEY; reported as not run otherwise
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from evals.common import field_counts, pct, prf
from invoiceiq.config import get_settings
from invoiceiq.extract.calibration import Calibrator, ece, threshold_for_precision
from invoiceiq.extract.cascade import Cascade
from invoiceiq.extract.normalize import values_match
from invoiceiq.extract.rules import RuleExtractor
from invoiceiq.extract.tables import parse_line_items
from invoiceiq.gate import CRITICAL_FIELDS
from invoiceiq.ingest.pdf import load_pdf
from invoiceiq.schemas import HEADER_FIELDS
from synth.generator import Generator
from synth.render import render_pdf

EVAL_SEED = 303
CAL_SEED = 202  # the seed scripts/train_models.py fits the calibrator on (disjoint)


def _score(preds: list[dict], cases) -> dict:
    per = {}
    for f in HEADER_FIELDS:
        c = np.array([field_counts(p.get(f), case.header.get(f), lambda a, b, f=f: values_match(f, a, b))
                      for p, case in zip(preds, cases)])
        per[f] = prf(*map(int, c.sum(0)))
    tot = np.array([[v["tp"], v["fp"], v["fn"]] for v in per.values()]).sum(0)
    return {"micro": prf(*map(int, tot)), "per_field": {f: v["f1"] for f, v in per.items()}}


def _line_f1(pred_lines, case) -> tuple[int, int, int]:
    gold = [(round(l["qty"], 3), round(l["amount"], 2)) for l in case.lines]
    pred = [(round(l.qty, 3), round(l.amount, 2)) for l in pred_lines]
    tp = 0
    g = gold[:]
    for p in pred:
        if p in g:
            tp += 1
            g.remove(p)
    return tp, len(pred) - tp, len(gold) - tp


def run(n: int = 150, out_dir: Path | None = None) -> dict:
    s = get_settings()
    out_dir = out_dir or s.data_dir / "synthetic" / "eval_extraction"
    w = Generator(EVAL_SEED).world(n_vendors=40, n_history=0, n_cases=n)
    cal = Calibrator.load(s.models_dir / "calibration_invoice.json")
    layout_only = Cascade(calibrator=cal, enable_fallback=False)
    cascade = Cascade(calibrator=cal, enable_fallback=True)
    # ablation: same cascade without the SROIE-fine-tuned token classifier (receipts -> invoices transfer)
    layout_qa = Cascade(calibrator=cal, enable_fallback=False, use_finetuned=False)
    cascade_qa = Cascade(calibrator=cal, enable_fallback=True, use_finetuned=False)
    finetuned_on = cascade.tokcls is not None
    rules = RuleExtractor()

    P = {"layout": [], "fallback": [], "cascade": [], "layout (doc-QA only, no fine-tuned)": [],
         "cascade (doc-QA only, no fine-tuned)": []}
    lat = {"layout": [], "cascade": []}
    conf_obs, line_counts, paths = [], np.zeros(3, int), []
    stp_docs = []
    for c in w.cases:
        doc = load_pdf(render_pdf(c, out_dir / f"{c.case_id}.pdf"))
        t = time.perf_counter()
        lf = layout_only.layout_pass(doc)
        lat["layout"].append((time.perf_counter() - t) * 1000)
        P["layout"].append({f: fv.value for f, fv in lf.items()})
        for f, fv in lf.items():
            if c.header.get(f) is not None:
                conf_obs.append((fv.raw_confidence, fv.confidence, int(values_match(f, fv.value, c.header[f]))))
        if finetuned_on:
            P["layout (doc-QA only, no fine-tuned)"].append({f: fv.value for f, fv in layout_qa.layout_pass(doc).items()})
            P["cascade (doc-QA only, no fine-tuned)"].append({f: fv.value for f, fv in cascade_qa.extract(doc).fields.items()})
        r = rules.extract(doc)
        P["fallback"].append({f: v[0] for f, v in r.items()})
        t = time.perf_counter()
        ex = cascade.extract(doc)
        lat["cascade"].append((time.perf_counter() - t) * 1000)
        P["cascade"].append({f: fv.value for f, fv in ex.fields.items()})
        paths.append(len(ex.extraction_path) > 1)
        lines, _ = parse_line_items(doc, c.header["subtotal"])
        line_counts += np.array(_line_f1(lines, c))
        crit_ok = [not ex.fields[f].needs_review for f in CRITICAL_FIELDS if c.header.get(f) is not None]
        crit_right = [values_match(f, ex.fields[f].value, c.header[f]) for f in CRITICAL_FIELDS if c.header.get(f) is not None]
        stp_docs.append((all(crit_ok), all(crit_right)))

    raw = np.array([o[0] for o in conf_obs])
    calp = np.array([o[1] for o in conf_obs])
    y = np.array([o[2] for o in conf_obs])
    e_raw, bins_raw = ece(raw, y)
    e_cal, bins_cal = ece(calp, y)
    accepted = [d for d in stp_docs if d[0]]
    res = {
        "dataset": f"synthetic invoices, seed {EVAL_SEED}, n={n}, 3 layouts (labels from generator)",
        "variants": {k: _score(v, w.cases) for k, v in P.items() if v},
        "finetuned_token_classifier_in_layout_tier": finetuned_on,
        "fallback_invoked_share": round(float(np.mean(paths)), 4),
        "line_items_table_parser": prf(*map(int, line_counts)),
        "latency_ms": {k: {"p50": pct(v, 50), "p95": pct(v, 95)} for k, v in lat.items()},
        "vlm": {"status": "not_run", "reason": "requires ANTHROPIC_API_KEY (LLM_MODE=live); the offline fallback tier is the rule extractor"}
        if not s.llm_live else {"status": "live run - see cascade variant"},
        "calibration_layout_fields": {"fit_on": f"synthetic seed {CAL_SEED}", "ece_raw": round(e_raw, 4),
                                      "ece_calibrated": round(e_cal, 4), "reliability_calibrated": bins_cal,
                                      "reliability_raw": bins_raw, "base_accuracy": round(float(y.mean()), 4)},
        "straight_through": {
            "doc_rate": round(len(accepted) / len(stp_docs), 4),
            "precision_of_auto_accepted_docs": round(float(np.mean([d[1] for d in accepted])), 4) if accepted else None,
            "definition": "doc auto-accepted when every critical field (invoice no, date, total, IBAN, PO, VAT ID) is above the accept threshold after the cascade; precision = all those fields correct",
            "accept_threshold": cascade.threshold},
    }
    tau = threshold_for_precision(calp, y, 0.99)
    res["calibration_layout_fields"]["threshold_for_99pct_field_precision_in_sample_diagnostic"] = tau
    if tau is not None:
        acc = calp >= tau
        res["calibration_layout_fields"]["layout_only_field_coverage_at_99"] = round(float(acc.mean()), 4)
    res["_curves"] = {"raw": (raw, y), "calibrated": (calp, y)}
    return res
