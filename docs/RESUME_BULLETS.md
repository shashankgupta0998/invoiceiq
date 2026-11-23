# Resume bullets (measured numbers only)

Every number below appears in `evals/results/results.json` or `evals/results/finetune_log.json`, from the 2026-11-23 runs (components at commit 6d963c4; SROIE, synthetic extraction and end-to-end re-run after fine-tuning),
offline LLM mode, laptop CPU. Re-run the evals before quoting anything that has changed since.
Always say which numbers come from synthetic data.

- Built **InvoiceIQ**, an accounts-payable automation system (FastAPI, Postgres/pgvector, LangGraph, LiteLLM, XGBoost,
  Hugging Face) in which AI extracts, matches, scores and drafts, and a durable LangGraph human-approval interrupt
  gates every exception. No code path can release a payment.
- Fine-tuned a LiLT layout model (token classification, MIT licence) on SROIE receipts in **9 minutes on a laptop GPU (MPS)**.
  Real-document field F1 rose from **0.580 to 0.952** against the best zero-shot LayoutLM doc-QA baseline (address
  0.017 → 0.929, company 0.614 → 0.963), measured on the 347-receipt test set with normalised exact match.
- Gated auto-acceptance with per-field isotonic calibration and dev-set thresholds. Documents fully auto-accepted went
  from **0% to 11.2%**. Reported honestly that a 93-document calibration set reached **97.5%** field precision on test,
  short of the 99% target.
- Built a fine-tuned → zero-shot extraction cascade for invoices: field F1 **0.985 → 0.988** on synthetic invoices,
  vendor name **0.96 → 0.993**.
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
  0.67 s / 0.78 s per invoice** on a laptop CPU, and a projected live LLM cost of **$0.0027 per invoice** (estimate from the
  offline token ledger at list prices; live usage was not measured).
