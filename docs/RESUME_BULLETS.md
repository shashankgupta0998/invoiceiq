# Resume bullets (measured numbers only)

Every number below appears in `evals/results/results.json`, from the 2026-11-23 runs at commits 6d963c4 (components, SROIE, doc classification) and 32b2068 (synthetic extraction, end to end),
offline LLM mode, laptop CPU. Re-run the evals before quoting anything that has changed since.
Always say which numbers come from synthetic data.

- Built **InvoiceIQ**, an accounts-payable automation system (FastAPI, Postgres/pgvector, LangGraph, LiteLLM, XGBoost,
  Hugging Face) in which AI extracts, matches, scores and drafts, and a durable LangGraph human-approval interrupt
  gates every exception. No code path can release a payment.
- Calibrated a LayoutLM document-QA extractor with isotonic regression. On real SROIE receipts (train→test), expected
  calibration error fell from **0.216 to 0.022**, and confidence-gated auto-acceptance covered **19% of fields at 99.6%
  precision** against a 99% target.
- Benchmarked two pre-trained LayoutLM QA models on SROIE (347 receipts) and picked the better one
  (**0.580 vs 0.501 field micro-F1**). Built a layout-model → fallback extraction cascade that raised synthetic-invoice
  field F1 from **0.873 to 0.985**, and measured that the cheap tier still escalates on 98% of invoices.
- Designed a 3-way match (PO ↔ goods receipt ↔ invoice) with embedding-based line matching (bge-small + Hungarian
  assignment): **99.8% line-assignment accuracy vs 95.0%** for a lexical baseline, and exception detection at
  **1.00 precision / 0.995 recall** on 400 synthetic invoices with injected price, quantity, tax, partial-delivery,
  duplicate, bank-change and fake-vendor errors.
- Added legitimate recurring invoices as hard negatives to the duplicate detector. A date-gap guard kept precision at
  **1.00 where the plain embedding rule fell to 0.59** (synthetic).
- GL-coding classifier on sentence embeddings: **0.759 top-1 / 0.944 top-3** on catalogue items never seen in
  training, against 0.472 / 0.704 for a TF-IDF baseline (synthetic, 12 accounts).
- Grounded the LangGraph exception agents with a verifier that resolves every numeric claim, policy citation and email
  amount against source data. **Root-cause accuracy was 0.93 end to end and 1.00 on oracle extractions; the verifier
  passed every case; 0 injected exceptions were auto-approved** in 250 synthetic PDFs (deterministic offline mode).
- Shipped an eval harness with a CI regression gate (GitHub Actions + pgvector service). Measured **p50 / p95 latency of
  1.5 s / 2.6 s per invoice** on a laptop CPU, and a projected live LLM cost of **$0.0027 per invoice** (estimate from the
  offline token ledger at list prices; live usage was not measured).
