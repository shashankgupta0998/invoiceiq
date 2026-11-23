# InvoiceIQ

Accounts-payable automation in which **the AI never pays anyone**. It classifies, extracts, validates, matches, codes,
scores risk and drafts. A human approves anything that is not a clean, low-risk, fully matched invoice, and payment
release stays in the ERP.

The point of the project is the engineering around the models:

- a calibrated extraction cascade
- a deterministic 3-way match
- an explainable fraud model
- grounded LangGraph agents with a verifier and a durable human-approval interrupt
- an eval harness that reports measured numbers (including the ones that aren't flattering)

## Architecture

```mermaid
flowchart LR
  A[PDF upload / email intake*] --> B[Ingest: text layer, words + boxes]
  B --> C{Doc type\ntext rules + DiT image classifier}
  C --> D[Tier 1: LayoutLM doc-QA\nper-field score]
  D --> E[Isotonic calibration\n+ validators + subtotal+tax=total]
  E -->|fields below threshold| F[Tier 2: Claude vision via LiteLLM\noffline: rule extractor]
  E --> G
  F --> G[Validation\nVIES VAT / GLEIF LEI / ECB FX]
  G --> H[3-way match vs ERP\nPO ↔ goods receipt ↔ invoice\nbge-small line matching + Hungarian]
  H --> I[GL coding\nbge + logistic regression]
  I --> J[Risk: XGBoost features\n+ pgvector near-duplicate]
  J --> K{Confidence gate}
  K -->|all checks pass| L[Straight-through:\nbook in ERP as approved-for-payment-run]
  K -->|any exception| M
  subgraph M[LangGraph exception workflow]
    direction TB
    R[Router] --> MM[Mismatch analysis\nfacts from tools, claims with sources]
    MM --> P[Policy agent\nRAG over AP policy + VAT rules]
    P --> V[Vendor-comms agent\nDRAFT only, master-data contact]
    V --> VF[Verifier\nclaims, citations, numbers, safety]
    VF --> HI[[Human approval interrupt]]
    HI --> U[ERP update]
  end
```
<sub>*Email intake (Gmail API) is not implemented. Upload and the REST API are the intake paths.</sub>

**Models and HF task types used:**

| HF task | Model |
|---|---|
| `token-classification` | LiLT (`SCUT-DLVCLab/lilt-roberta-en-base`, MIT) fine-tuned on SROIE: vendor name, date and total, the first tier |
| `document-question-answering` | `impira/layoutlm-document-qa` (compared against `impira/layoutlm-invoices`): every other field, plus the fallback when the fine-tuned weights are absent |
| `image-classification` | `microsoft/dit-base-finetuned-rvlcdip` |
| `feature-extraction` / sentence similarity | `BAAI/bge-small-en-v1.5`, used for line matching, near-duplicates, RAG, and as GL classifier features |
| `text-classification` | GL coding head (logistic regression on embeddings) |

**Stack:** Python 3.12, FastAPI, Jinja2 + HTMX review UI, SQLAlchemy, Postgres + pgvector (SQLite fallback for tests),
LangGraph (SQLite checkpointer), LiteLLM to Anthropic (`claude-sonnet-5-5` for agents and the VLM,
`claude-haiku-5-5` for routing), optional Langfuse tracing, XGBoost, scikit-learn, Docker Compose, GitHub Actions.

## Repository layout

```
src/invoiceiq/
  ingest/pdf.py            text layer -> words + 0-1000 boxes, page image
  classify/                doc-type: text rules + DiT
  extract/                 token_cls.py (fine-tuned LiLT), layout.py (LayoutLM QA), rules.py, tables.py, cascade.py,
                           calibration.py, normalize.py
  validation/services.py   VIES / GLEIF / ECB clients, each with live / cached / mock modes (+ recorded fixtures)
  erp/                     ERPAdapter protocol, SQL-backed MockERP, ERPNextAdapter (REST)
  matching/                three_way.py, semantic.py (embeddings + Hungarian)
  gl/classifier.py         GL coding
  risk/model.py            features, XGBoost, duplicate rule
  agents/                  graph.py (LangGraph), rag.py (policy index on pgvector)
  llm/client.py            LiteLLM gateway, deterministic offline mode, usage/cost ledger
  gate.py  pipeline.py  api/ (FastAPI + templates)
synth/                     synthetic AP world: vendors, POs, receipts, invoices, injected exceptions, PDF renderer
evals/                     harness (run_all.py), suites/, thresholds.json, gate.py, results/
docs/policies/             sample AP policy + VAT rules (RAG corpus)
docs/INTERVIEW_NOTES.md    design defence
docs/RESUME_BULLETS.md     bullets that use only measured numbers
```

## Run it

Requirements: Python 3.11 or 3.12. Postgres 16 with pgvector is optional; without it everything falls back to SQLite.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch && uv pip install -e ".[ml,dev,tracing]"
python scripts/download_data.py          # SROIE + RVL-CDIP subset + HF models (public, no account)
python scripts/train_models.py           # GL classifier, XGBoost risk model, calibration (seeded, ~2 min)
python scripts/finetune_sroie.py         # optional: fine-tune LiLT on SROIE (~9 min on Apple-silicon MPS)
python evals/run_all.py --suite sroie    # writes the per-field calibration the pipeline uses for the fine-tuned tier
python scripts/demo.py --n 40            # seed mock ERP + history, push 40 synthetic invoices through
uvicorn invoiceiq.api.main:app           # review UI on http://127.0.0.1:8000
```

To use Postgres + pgvector instead of SQLite, set
`DATABASE_URL=postgresql+psycopg://user@localhost:5432/invoiceiq` before running `demo.py` and `uvicorn`.

**Docker:** `docker compose up --build` starts pgvector/Postgres and the API. On first start the API trains the
small models and seeds the demo, then serves on `:8000`.
The compose file was written but **not executed**: there was no Docker on the build machine. The equivalent local run
above (Postgres 16 + pgvector) was verified end to end.

**Live LLM mode:** copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`. `LLM_MODE=auto` switches to live
whenever a key is present. Keys are read from the environment only. Without a key, every LLM node runs its
deterministic path, so the app, the tests and the evals all work offline.

**Tests:** `pytest -q` runs 47 offline tests: API, agents, verifier, matching, risk, extraction plumbing, validation
clients against recorded responses. `TEST_PG_URL=postgresql+psycopg://... pytest tests/test_pgvector.py` runs the
pgvector integration test.

**Evals:** `python evals/run_all.py` runs the full harness (about 20 min on a laptop CPU) and writes
`evals/results/results.{json,md}` plus reliability plots. `--suite ci` runs the fast component suites, and
`python evals/gate.py` enforces `evals/thresholds.json` (CI does both).

### Plugging in ERPNext

Set `ERP_BACKEND=erpnext`, `ERPNEXT_URL`, `ERPNEXT_API_KEY` and `ERPNEXT_API_SECRET`. `erp/erpnext.py` maps:

| InvoiceIQ | ERPNext doctype |
|---|---|
| Vendor | Supplier |
| PurchaseOrder | Purchase Order |
| GoodsReceipt | Purchase Receipt |
| approval | **draft** Purchase Invoice |

The adapter is written against the Frappe REST API but has not been run against a live ERPNext. The mock ERP
implements the same protocol and is what the tests and evals use.

## Measured results

All values come from `evals/results/results.json` (last written 2026-11-23T10:18:05+00:00, offline LLM mode, Apple-silicon laptop). Component, doc-classification and RVL-CDIP rows are from commit 6d963c4; SROIE, synthetic-extraction and end-to-end rows were re-run after fine-tuning.

| Area | Metric | Value | Data |
|---|---|---|---|
| Extraction (real) | exact-match micro-F1 / token-F1, baseline: impira/layoutlm-document-qa (zero-shot doc-QA) | 0.501 / 0.665 | SROIE test, 347 receipts |
| Extraction (real) | exact-match micro-F1 / token-F1, baseline: impira/layoutlm-invoices (zero-shot doc-QA) | 0.580 / 0.723 | SROIE test, 347 receipts |
| Extraction (real) | exact-match micro-F1 / token-F1, finetuned: LiLT token-cls + address merge | 0.952 / 0.962 | SROIE test, 347 receipts |
| Extraction (real) | exact-match micro-F1 / token-F1, ablation: LiLT token-cls, best single span (no address merge) | 0.951 / 0.962 | SROIE test, 347 receipts |
| Extraction (real) | exact-match micro-F1 / token-F1, cascade: LiLT -> doc-QA second opinion | 0.952 / 0.968 | SROIE test, 347 receipts |
| Calibration (real) | ECE raw → isotonic, finetuned | 0.021 → 0.027 | fit on SROIE-train dev split, scored on test |
| Straight-through (real) | finetuned: field coverage at 99% target (achieved precision) / docs fully auto-accepted / excl. address | 0.610 (0.9752) / 0.112 / 0.173 | per-field thresholds from dev |
| Calibration (real) | ECE raw → isotonic, baseline_docqa | 0.216 → 0.053 | fit on SROIE-train dev split, scored on test |
| Straight-through (real) | baseline_docqa: field coverage at 99% target (achieved precision) / docs fully auto-accepted / excl. address | 0.267 (0.9865) / 0.000 / 0.000 | per-field thresholds from dev |
| Calibration (real) | ECE raw → isotonic, cascade | 0.030 → 0.030 | fit on SROIE-train dev split, scored on test |
| Straight-through (real) | cascade: field coverage at 99% target (achieved precision) / docs fully auto-accepted / excl. address | 0.622 (0.9745) / 0.121 / 0.190 | per-field thresholds from dev |
| Extraction (real) | VLM tier | not_run | ANTHROPIC_API_KEY not present in the eval environment; no VLM numbers were produced |
| Extraction (synthetic) | field micro-F1, layout | 0.875 | 10 AP fields, n=150 |
| Extraction (synthetic) | field micro-F1, fallback | 0.943 | 10 AP fields, n=150 |
| Extraction (synthetic) | field micro-F1, cascade | 0.988 | 10 AP fields, n=150 |
| Extraction (synthetic) | field micro-F1, layout (doc-QA only, no fine-tuned) | 0.873 | 10 AP fields, n=150 |
| Extraction (synthetic) | field micro-F1, cascade (doc-QA only, no fine-tuned) | 0.985 | 10 AP fields, n=150 |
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
| Latency | p50 / p95 per invoice (ms) | 669.9 / 778.7 | CPU only (Apple Silicon laptop), OMP_NUM_THREADS=1 |
| Cost | actual / projected live USD per invoice (mean, p95) | 0.0 / 0.00268, 0.005496 | projection, see method |

### Fine-tuning for real documents (SROIE test, 347 receipts, same exact-match metric as the baseline)

| Field | baseline doc-QA (P / R / F1, token-F1) | fine-tuned LiLT | cascade |
|---|---|---|---|
| company | 0.614 / 0.614 / **0.614**, 0.752 | 0.963 / 0.963 / **0.963**, 0.983 | 0.960 / 0.960 / **0.960**, 0.980 |
| date | 0.997 / 0.997 / **0.997**, 0.997 | 0.997 / 0.994 / **0.996**, 0.994 | 0.997 / 0.997 / **0.997**, 0.997 |
| address | 0.017 / 0.017 / **0.017**, 0.479 | 0.931 / 0.928 / **0.929**, 0.991 | 0.931 / 0.928 / **0.929**, 0.991 |
| total | 0.692 / 0.692 / **0.692**, 0.665 | 0.940 / 0.899 / **0.919**, 0.882 | 0.922 / 0.922 / **0.922**, 0.905 |

- **Training:**
  - Model: LiLT token classification, LiLT `SCUT-DLVCLab/lilt-roberta-en-base` (MIT).
  - Data: SROIE train split 85/15 into 533 training and 93 dev docs, seed 0.
  - Settings: 4 epochs, lr 5e-5, batch 4.
  - Run: Apple-silicon MPS, 9.1 min in total. Best dev exact-match F1 0.943, at epoch 3.
  - Log: `evals/results/finetune_log.json`.
- **Why not LayoutLMv3:** its weights are CC BY-NC-SA 4.0, and it needs page images. The public SROIE parquet carries
  only OCR words and boxes. LiLT is a text + layout model under the MIT licence.
- **Other datasets:** CORD and FATURA were not added. CORD labels menu items and totals, with no company, date or
  address, so it would only help `total`. Weights live in git-ignored `models/lilt-sroie/`; recreate them with
  `scripts/finetune_sroie.py`.
- **Second metric:** token-F1 is reported because exact match counts a 20-token address with one OCR slip as a full
  miss. It sits next to exact match, never in its place.
- **Address merge:** joining every ADDRESS-tagged word across OCR lines is the "address-aware" strategy. It is worth
  only +0.003 F1 over the best single span, because the fine-tuned model rarely splits an address.

Key findings from these numbers:

- **Fine-tuning fixed real-document extraction.** Micro-F1 on SROIE went from 0.580 (best zero-shot doc-QA) to 0.952.
  - Address: 0.017 → 0.929.
  - Company: 0.614 → 0.963.
  - Total: 0.692 → 0.919.
  - The doc-QA second opinion in the cascade adds almost nothing (0.952), because the fine-tuned model already wins nearly every disagreement.
- **The 99% precision target is not met on real data.** Per-field thresholds come from 93 dev documents, and every
  one landed at the top isotonic bin. On test they accept 61% of fields at **97.5%** precision. Documents fully
  auto-accepted rise from 0% to 11.2% (17.3% excluding address).
  - Per-field isotonic calibration on so little data did not lower ECE (0.021 → 0.027).
  - Certifying 99% needs a larger calibration set: cross-fitting over train folds, or production review data.
- **The receipt-trained model transfers slightly to invoices.** Synthetic invoice cascade F1 went from 0.985 to 0.988,
  and vendor name from 0.96 to 0.993. It feeds vendor name, date and total, keeping whichever tier is more confident
  after calibration (`USE_FINETUNED_EXTRACTOR`).
- **The cheap tier still escalates on most invoices.** On synthetic invoices LayoutLM doc-QA zero-shot is weak on
  subtotal and VAT amount (F1 0.58 and 0.44), so nearly every invoice needs a fallback field. The real fix is
  fine-tuning on invoices with those labels (DocILE or design-partner data).
- **The date-gap guard is what makes the embedding duplicate check usable.** Without it, 21 legitimate recurring
  invoices drop duplicate precision to 0.588.
- **Root-cause accuracy is 1.00 on oracle extractions and 0.93 end to end.** The gap is extraction errors
  propagating downstream, not agent logic. These numbers come from the deterministic offline mode.
- **Latency varies between runs on a shared laptop.** End-to-end p50 was 1.5 s in the first run (under memory/swap
  pressure) and 0.67 s in the latest run. Read these as indicative, not as a benchmark.

Reliability curves: `evals/results/reliability_sroie.png` (zero-shot baseline), `evals/results/reliability_sroie_finetuned.png` and `evals/results/reliability_synthetic.png`.

## Limitations / what's next

- **The VLM tier and live agents are unmeasured.** No API key was available to the eval run. The code path exists
  (LiteLLM with image plus text, JSON output, deterministic fallback on parse failure). Next step: run
  `LLM_MODE=live python evals/run_all.py --suite synthetic_extraction,e2e` and compare cascade cost against accuracy.
- **Synthetic data flatters downstream components.** Match, fraud, GL and agent metrics are measured against the
  generator's own distribution. They are regression tests and plumbing proof, not real-world accuracy. Real-data
  evidence covers extraction and calibration (SROIE) and doc classification (RVL-CDIP subset) only. DocILE, a real
  invoice benchmark, needs a registration token and was not used.
- **The rule fallback knows the synthetic layouts.** Its synthetic F1 is optimistic by construction. On real,
  unseen layouts the VLM tier is the intended fallback.
- **The 99% straight-through target is not certified on real data.** Thresholds fit on 93 dev documents achieved
  97.5% on test. Next steps: cross-fitted calibration on train folds, and recalibration from reviewer decisions in
  production.
- **The fine-tuned model knows four receipt fields.** Invoice-only fields (invoice number, IBAN, VAT ID, PO number,
  subtotal, VAT amount) still come from zero-shot doc-QA plus the fallback tier.
- **SROIE is receipts, not invoices.** The fields there are company, date, address and total. Invoice-specific
  fields (IBAN, VAT ID, PO number) are only evaluated on synthetic invoices.
- **No OCR engine is bundled.** Text-layer PDFs work. Scans need Tesseract/docTR, or go straight to the VLM tier.
- **The XGBoost fraud model is trained on synthetic fraud patterns.** Real deployment needs historical labelled
  incidents. Until then, the rules baseline and the per-feature contributions are what you would rely on.
- **Approving a price-mismatch invoice books the invoiced amount.** A production version should book the short-pay
  amount and track the requested credit note.
- **Not implemented:** Gmail intake (stubbed), the Langfuse dashboard (callback wiring only), multi-page invoices
  (first page only), multi-currency GL posting, segregation-of-duties checks on the reviewer identity
  (there is no authentication).
- **Single-threaded OpenMP on macOS.** torch and xgboost each bundle libomp, and two OpenMP runtimes in one process
  segfault. The package pins `OMP_NUM_THREADS=1`, and measured latency includes that setting.
