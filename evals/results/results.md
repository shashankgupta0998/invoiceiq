# InvoiceIQ - measured evaluation results

Generated 2026-11-23T08:50:33+00:00 · commit `32b2068` · macOS-27.2.1-arm64-arm-64bit · LLM mode: **mock**

All numbers below were produced by `python evals/run_all.py`; raw values are in `results.json`.

## Headline

| Area | Metric | Value | Data |
|---|---|---|---|
| Extraction (real) | field micro-F1, impira/layoutlm-document-qa | 0.501 | SROIE test, 347 receipts |
| Extraction (real) | field micro-F1, impira/layoutlm-invoices | 0.580 | SROIE test, 347 receipts |
| Calibration (real) | ECE raw → isotonic | 0.216 → 0.022 | SROIE train→test, impira/layoutlm-invoices |
| Straight-through (real) | field coverage at ≥99% precision target (achieved precision) | 0.191 (0.9962) | threshold 0.9826 fit on train |
| Straight-through (real) | docs with all 4 fields auto-accepted | 0.000 | SROIE test |
| Extraction (synthetic) | field micro-F1, layout | 0.873 | 10 AP fields, n=150 |
| Extraction (synthetic) | field micro-F1, fallback | 0.943 | 10 AP fields, n=150 |
| Extraction (synthetic) | field micro-F1, cascade | 0.985 | 10 AP fields, n=150 |
| Extraction (synthetic) | VLM tier | not run | requires ANTHROPIC_API_KEY (LLM_MODE=live); the offline fallback tier is the rule extractor |
| Line items | table-parser F1 | 1.000 | synthetic |
| Straight-through (synthetic) | doc rate / precision of auto-accepted | 0.820 / 0.9919 | cascade, accept threshold 0.8 |
| Doc classification (real) | DiT 16-class acc / invoice-vs-rest F1 | 0.955 / 0.960 | RVL-CDIP subset, n=400 |
| Doc classification | text rules, 4 AP doc types | 1.000 | synthetic |
| 3-way match | exception detection micro P / R | 1.000 / 0.995 | 400 invoices, oracle extraction |
| 3-way match | clean-invoice false-alarm rate | 0.000 | |
| Semantic line match | accuracy bge vs lexical (text-only) | 0.998 vs 0.950 | 1015 lines |
| Fraud/duplicate | XGBoost P / R @0.5, PR-AUC | 0.989 / 1.000, 1.000 | 400 invoices, 86 positives |
| Fraud/duplicate | rules baseline P / R | 0.956 / 1.000 | same |
| Duplicates | embedding near-dup rule P / R (without date-gap guard) | 1.000 / 0.968 (0.588 / 0.968) | 21 legit recurring invoices as hard negatives |
| GL coding | top-1 / top-3, BAAI/bge-small-en-v1.5 + logistic regression (production) | 0.759 / 0.944 | unseen items |
| GL coding | top-1 / top-3, TF-IDF char n-grams + logistic regression (baseline) | 0.472 / 0.704 | unseen items |
| Policy RAG | hit@1 / hit@3, hybrid (dense + 0.15 lexical, production) | 0.893 / 1.000 | 28 queries |
| Policy RAG | hit@1 / hit@3, dense only | 0.929 / 1.000 | 28 queries |
| End-to-end | injected exceptions routed to review | 1.000 (0 unsafe misses) | 250 PDFs |
| End-to-end | straight-through rate, clean invoices | 0.877 | |
| Agents | root-cause accuracy e2e / oracle extraction | 0.9333 / 1.0 | offline deterministic (mock) - LLM nodes ran their deterministic fallbacks |
| Agents | verifier pass rate | 1.0 | |
| Latency | p50 / p95 per invoice (ms) | 1517.3 / 2619.2 | CPU only (Apple Silicon laptop), OMP_NUM_THREADS=1 |
| Cost | actual / projected live USD per invoice (mean, p95) | 0.0 / 0.002683, 0.005496 | projection, see method |

## Not run / caveats

- VLM extraction tier and live-LLM agent runs: not measured (no ANTHROPIC_API_KEY in the eval environment). The offline fallback tier is a deterministic rule extractor; agent LLM nodes ran their deterministic fallbacks.
- Synthetic-data metrics measure the system against the generator's own distribution; they show the plumbing works and catch regressions, not real-world accuracy. Real-data numbers: SROIE and RVL-CDIP rows only.
