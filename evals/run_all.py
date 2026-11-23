"""Run the InvoiceIQ evaluation harness and write evals/results/results.{json,md} (+ reliability plots).

  python evals/run_all.py                     # full: every suite (needs data/raw + HF models; ~15-25 min CPU)
  python evals/run_all.py --suite ci          # fast component suites used by the CI eval gate
  python evals/run_all.py --suite sroie,e2e   # any subset; results merge into the existing file

Nothing here invents numbers: a suite that cannot run records {"status": "not_run", "reason": ...}.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import invoiceiq  # noqa: E402,F401  (sets OpenMP env before torch/xgboost load)
from evals.common import env_info  # noqa: E402
from invoiceiq.config import get_settings  # noqa: E402

RESULTS = ROOT / "evals" / "results"
SUITES = ["components", "sroie", "synthetic_extraction", "doc_classification", "e2e"]
CI_SUITES = ["components"]


def _plot(curves: dict, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from invoiceiq.extract.calibration import ece

    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=130)
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1, label="perfect")
    for name, (p, y), color in [("raw score", curves["raw"], "#d1495b"), ("isotonic-calibrated", curves["calibrated"], "#2e86ab")]:
        e, bins = ece(p, y)
        xs = [b["confidence"] for b in bins]
        ys = [b["accuracy"] for b in bins]
        ax.plot(xs, ys, "o-", color=color, label=f"{name} (ECE {e:.3f})")
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("observed accuracy")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_suite(name: str, args, tmp: Path) -> dict:
    s = get_settings()
    t0 = time.time()
    if name == "components":
        from evals.suites import components

        out = components.run(tmp / "components.db", n=args.n_components)
    elif name == "sroie":
        if not (s.data_dir / "raw" / "sroie" / "test.parquet").exists():
            return {"status": "not_run", "reason": "SROIE not downloaded: python scripts/download_data.py"}
        from evals.suites import extraction_sroie

        out = extraction_sroie.run(s.data_dir, ["impira/layoutlm-document-qa", "impira/layoutlm-invoices"],
                                   limit=args.limit, finetuned_dir=s.models_dir / "lilt-sroie")
        curves = out.pop("_curves", {})
        if "baseline" in curves:
            _plot(curves["baseline"], "Zero-shot LayoutLM doc-QA, SROIE test", RESULTS / "reliability_sroie.png")
        if "finetuned" in curves:
            _plot(curves["finetuned"], "Fine-tuned LiLT, SROIE test", RESULTS / "reliability_sroie_finetuned.png")
    elif name == "synthetic_extraction":
        from evals.suites import extraction_synthetic

        out = extraction_synthetic.run(n=args.n_extraction)
        _plot(out.pop("_curves"), "LayoutLM doc-QA on synthetic invoices", RESULTS / "reliability_synthetic.png")
    elif name == "doc_classification":
        from evals.suites import doc_classification

        out = {"text_rules_synthetic": doc_classification.run_text_rules()}
        if (s.data_dir / "raw" / "rvlcdip" / "test.parquet").exists():
            out["dit_rvlcdip"] = doc_classification.run_dit(s.data_dir, limit=args.limit)
        else:
            out["dit_rvlcdip"] = {"status": "not_run", "reason": "RVL-CDIP subset not downloaded"}
    elif name == "e2e":
        from evals.suites import e2e

        out = e2e.run(tmp / "e2e.db", n=args.n_e2e)
    else:
        raise ValueError(name)
    out["runtime_s"] = round(time.time() - t0, 1)
    out["status"] = "measured"
    return out


def write_markdown(res: dict) -> None:
    L = ["# InvoiceIQ - measured evaluation results", "",
         f"Generated {res['meta']['generated_at']} · commit `{res['meta']['env'].get('git_commit')}` · "
         f"{res['meta']['env'].get('platform')} · LLM mode: **{res['meta']['llm_mode']}**", "",
         "All numbers below were produced by `python evals/run_all.py`; raw values are in `results.json`.", ""]
    r = res["suites"]

    def get(*path, default="n/a"):
        cur = r
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        return cur

    L += ["## Headline", "", "| Area | Metric | Value | Data |", "|---|---|---|---|"]
    sroie = get("sroie")
    if isinstance(sroie, dict) and sroie.get("status") == "measured":
        for m, v in sroie["systems"].items():
            L.append(f"| Extraction (real) | exact-match micro-F1 / token-F1, {m} | {v['micro']['f1']:.3f} / {v['token_f1_mean']:.3f} | SROIE test, {sroie['n_docs']} receipts |")
        for k, c in sroie.get("calibration", {}).items():
            L.append(f"| Calibration (real) | ECE raw → isotonic, {k} | {c['ece_raw']:.3f} → {c['ece_calibrated']:.3f} | fit on SROIE-train dev split, scored on test |")
            stp = c["straight_through"]
            L.append(f"| Straight-through (real) | {k}: field coverage at 99% target (achieved precision) / docs fully auto-accepted / excl. address | "
                     f"{stp['field_coverage']:.3f} ({stp['field_precision_at_threshold']}) / {stp['doc_straight_through_rate']:.3f} / {stp['doc_straight_through_rate_excl_address']:.3f} | per-field thresholds from dev |")
        v = sroie.get("vlm", {})
        L.append(f"| Extraction (real) | VLM tier | {v.get('status')} | {v.get('reason', '')} |")
    syn = get("synthetic_extraction")
    if isinstance(syn, dict) and syn.get("status") == "measured":
        for k, v in syn["variants"].items():
            L.append(f"| Extraction (synthetic) | field micro-F1, {k} | {v['micro']['f1']:.3f} | 10 AP fields, n={syn['dataset'].split('n=')[1].split(',')[0]} |")
        L.append(f"| Extraction (synthetic) | VLM tier | not run | {syn['vlm']['reason'] if 'reason' in syn['vlm'] else ''} |")
        L.append(f"| Line items | table-parser F1 | {syn['line_items_table_parser']['f1']:.3f} | synthetic |")
        st = syn["straight_through"]
        L.append(f"| Straight-through (synthetic) | doc rate / precision of auto-accepted | {st['doc_rate']:.3f} / {st['precision_of_auto_accepted_docs']} | cascade, accept threshold {st['accept_threshold']} |")
    dc = get("doc_classification")
    if isinstance(dc, dict) and dc.get("status") == "measured":
        d = dc.get("dit_rvlcdip", {})
        if "accuracy_16_class" in d:
            L.append(f"| Doc classification (real) | DiT 16-class acc / invoice-vs-rest F1 | {d['accuracy_16_class']:.3f} / {d['invoice_vs_rest']['f1']:.3f} | RVL-CDIP subset, n={d['n']} |")
        L.append(f"| Doc classification | text rules, 4 AP doc types | {dc['text_rules_synthetic']['accuracy']:.3f} | synthetic |")
    comp = get("components")
    if isinstance(comp, dict) and comp.get("status") == "measured":
        mt = comp["matching"]
        L.append(f"| 3-way match | exception detection micro P / R | {mt['micro']['precision']:.3f} / {mt['micro']['recall']:.3f} | {mt['n_cases']} invoices, oracle extraction |")
        L.append(f"| 3-way match | clean-invoice false-alarm rate | {mt['clean_invoice_false_alarm_rate']:.3f} | |")
        lm = comp["line_matching"]["line_assignment_accuracy"]
        L.append(f"| Semantic line match | accuracy bge vs lexical (text-only) | {lm['bge-small text only']:.3f} vs {lm['lexical text only']:.3f} | {comp['line_matching']['n_lines']} lines |")
        fr = comp["fraud"]
        x = fr["xgboost"]
        L.append(f"| Fraud/duplicate | XGBoost P / R @0.5, PR-AUC | {x['at_threshold']['precision']:.3f} / {x['at_threshold']['recall']:.3f}, {x['pr_auc']:.3f} | {fr['n']} invoices, {fr['positives']} positives |")
        L.append(f"| Fraud/duplicate | rules baseline P / R | {fr['rules_baseline']['at_threshold']['precision']:.3f} / {fr['rules_baseline']['at_threshold']['recall']:.3f} | same |")
        d1, d0 = fr["embedding_duplicate_rule"], fr["embedding_duplicate_rule_ablation_no_date_gap"]
        L.append(f"| Duplicates | embedding near-dup rule P / R (without date-gap guard) | {d1['precision']:.3f} / {d1['recall']:.3f} ({d0['precision']:.3f} / {d0['recall']:.3f}) | {fr['recurring_legit_invoices_in_test']} legit recurring invoices as hard negatives |")
        for m, v in comp["gl"]["models"].items():
            L.append(f"| GL coding | top-1 / top-3, {m} | {v['top1']:.3f} / {v['top3']:.3f} | unseen items |")
        for m in ("hybrid (dense + 0.15 lexical, production)", "dense only"):
            v = comp["rag"][m]
            L.append(f"| Policy RAG | hit@1 / hit@3, {m} | {v['hit@1']:.3f} / {v['hit@3']:.3f} | {comp['rag']['n_queries']} queries |")
    e2e = get("e2e")
    if isinstance(e2e, dict) and e2e.get("status") == "measured":
        ro, ag, la, co = e2e["routing"], e2e["agents"], e2e["latency_ms_per_invoice"], e2e["cost_per_invoice"]
        L.append(f"| End-to-end | injected exceptions routed to review | {ro['injected_routed_to_exception (recall)']:.3f} ({ro['injected_auto_approved (unsafe misses)']} unsafe misses) | {e2e['n']} PDFs |")
        L.append(f"| End-to-end | straight-through rate, clean invoices | {ro['clean_straight_through_rate']:.3f} | |")
        L.append(f"| Agents | root-cause accuracy e2e / oracle extraction | {ag['root_cause_accuracy_e2e']} / {ag['root_cause_accuracy_oracle_extraction']['accuracy']} | {ag['llm_mode']} |")
        L.append(f"| Agents | verifier pass rate | {ag['verifier_pass_rate']} | |")
        L.append(f"| Latency | p50 / p95 per invoice (ms) | {la['p50']} / {la['p95']} | {la['hardware']} |")
        L.append(f"| Cost | actual / projected live USD per invoice (mean, p95) | {co['actual_usd']} / {co['projected_live_usd_mean']}, {co['projected_live_usd_p95']} | projection, see method |")
    L += ["", "## Not run / caveats", ""]
    for k, v in r.items():
        if isinstance(v, dict) and v.get("status") != "measured":
            L.append(f"- **{k}**: {v.get('reason') or v.get('error')}")
    L += ["- VLM extraction tier and live-LLM agent runs: not measured (no ANTHROPIC_API_KEY in the eval environment). "
          "The offline fallback tier is a deterministic rule extractor; agent LLM nodes ran their deterministic fallbacks.",
          "- Synthetic-data metrics measure the system against the generator's own distribution; they show the plumbing "
          "works and catch regressions, not real-world accuracy. Real-data numbers: SROIE and RVL-CDIP rows only.", ""]
    (RESULTS / "results.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="full")
    ap.add_argument("--limit", type=int, default=None, help="cap docs per real dataset (debug)")
    ap.add_argument("--n-components", type=int, default=400)
    ap.add_argument("--n-extraction", type=int, default=150)
    ap.add_argument("--n-e2e", type=int, default=250)
    args = ap.parse_args()
    names = SUITES if args.suite == "full" else CI_SUITES if args.suite == "ci" else args.suite.split(",")
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "results.json"
    res = json.loads(path.read_text()) if path.exists() else {"suites": {}}
    tmp = Path(tempfile.mkdtemp(prefix="invoiceiq-evals-"))
    for name in names:
        print(f"== {name}", flush=True)
        try:
            res["suites"][name] = run_suite(name, args, tmp)
        except Exception as e:  # record, never fabricate
            traceback.print_exc()
            res["suites"][name] = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        print(json.dumps({k: v for k, v in res["suites"][name].items() if k not in ("reliability_raw",)}, default=str)[:600], flush=True)
    s = get_settings()
    res["meta"] = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "env": env_info(),
                   "llm_mode": "live" if s.llm_live else "mock", "embeddings": s.embeddings_model,
                   "layout_model": s.layout_model}
    path.write_text(json.dumps(res, indent=1, default=float))
    write_markdown(res)
    print(f"wrote {path} and results.md")


if __name__ == "__main__":
    main()
