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
| `document-question-answering` | `impira/layoutlm-document-qa` (compared against `impira/layoutlm-invoices`) |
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
  extract/                 layout.py (LayoutLM QA), rules.py, tables.py, cascade.py, calibration.py, normalize.py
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

**Tests:** `pytest -q` runs 45 offline tests: API, agents, verifier, matching, risk, extraction plumbing, validation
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

All values come from `evals/results/results.json` (run on 2026-11-23T08:50:33+00:00, offline LLM mode, laptop CPU).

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

Key findings from these numbers:

- **The layout tier escalates on 98% of invoices.** On synthetic invoices, LayoutLM doc-QA zero-shot is strong on IDs and dates
  but weak on amounts (subtotal F1 0.58, VAT amount 0.44), so most invoices need at least one fallback field. The cascade
  reaches 0.985 micro-F1, but most of that lift on amounts comes from the second tier. The next step is to fine-tune the
  layout model on invoices so the expensive tier is the exception rather than the rule.
- **Model choice was measured.** `impira/layoutlm-invoices` beats `impira/layoutlm-document-qa` on real SROIE receipts
  (0.580 vs 0.501 micro-F1). Address exact-match is near zero for both, because zero-shot span QA cannot reproduce multi-line
  addresses; this is why no SROIE document passes all four fields at the 99% precision target.
- **Isotonic calibration cut ECE from 0.216 to 0.022 on real data** (fit on SROIE train, scored on test). At a 99% field-precision target,
  19% of fields can be accepted untouched, with 99.6% achieved precision.
- **The date-gap guard is what makes the embedding duplicate check usable.** Without it, 21 legitimate recurring invoices drop
  duplicate precision to 0.588.
- **Root-cause accuracy is 1.00 on oracle extractions and 0.93 end to end.** The gap is extraction errors propagating
  downstream, not agent logic. These numbers come from the deterministic offline mode; live-LLM routing was not measured.


Reliability curves: `evals/results/reliability_sroie.png` (real data) and `evals/results/reliability_synthetic.png`.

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
