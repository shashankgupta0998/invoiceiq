# InvoiceIQ: interview defence notes

Short answers to the questions an interviewer is likely to push on. Every number quoted
here comes from `evals/results/results.json`. Do not quote numbers that aren't in that file.

## 1. Why is AI acceptable in accounts payable at all?

- **The market already accepts it.** Rossum, Coupa, SAP (Document Information Extraction), Ramp and Brex all ship
  ML-based invoice capture and coding. Buyers already expect this, so the question is how much you automate and how you
  control it, not whether to use AI at all.
- **The errors are financial and reversible, not life-safety.** A wrong GL code gets reclassified. A wrong
  amount gets caught by the 3-way match or the vendor statement reconciliation. The failure that really hurts
  is paying the wrong party (payment diversion) or paying twice, and those are exactly the cases that get the
  strictest controls here (AP-5, AP-6, AP-7).
- **The baseline is not perfect either.** Manual keying has its own error rate and gets slower at month-end. The
  system is judged on whether its controlled error rate beats that, and the eval harness exists so you can answer with numbers.

## 2. Where is the human in the loop, and what can the AI never do?

- **The AI never pays anyone.** No code path releases a payment. The ERP adapter can only *book* an approved purchase
  invoice (`erp_purchase_invoices.status = approved_for_payment_run`). The payment run stays a separate,
  human-released process in the ERP (AP-8). The ERPNext adapter creates *draft* purchase invoices (`docstatus=0`).
- **Straight-through processing is a policy decision, not a model decision.** The gate (`gate.py`) auto-books only when every hard check passes: the
  document is an invoice, the critical fields are above the calibrated threshold, the 3-way match is clean, the VAT ID is valid, there is
  no risk alert, and the amount is below EUR 25k. Everything else goes to a person.
- **Exceptions stop at a LangGraph `interrupt()`.** The graph is checkpointed in SQLite, so a reviewer can approve
  days later, after a restart (this was verified in the demo: the approval came from a fresh API process). Approve,
  reject or hold are explicit, named and audited (`audit_events`).
- **Supplier emails are drafts.** The comms agent never sends anything. The recipient is always the vendor-master contact, never the
  address printed on the invoice (AP-6). The verifier rejects any draft that repeats invoice bank details. A test
  covers this, and the verifier did catch the leak during development, before the comms template was fixed.

## 3. Why a cascade (layout model, then VLM) and not "just send everything to Claude"?

- **Cost and latency.** The layout model (LayoutLM doc-QA, 125M params) answers 10 field questions in a few hundred ms
  on a laptop CPU, at zero marginal cost. A vision-LLM call costs real money and takes seconds. Most invoices are
  routine, so you pay for the expensive model only on the fields the cheap one is unsure about. `results.md` reports what share of invoices hit the fallback tier.
- **Calibration makes the routing honest.** Raw softmax/QA scores are badly calibrated. Isotonic regression maps
  scores to P(correct). It was fit on SROIE *train* and evaluated on SROIE *test* (ECE before and after are in the results). The
  accept threshold is chosen for a target field precision (99%), and the straight-through rate is what you get at that precision.
  That is the trade-off a controller cares about: "how much is touchless at 99% precision?"
- **Independent second opinions.** When two different extractors agree on a value, it is much more likely to be right. When they disagree,
  the field goes to review. Cheap validators (IBAN mod-97, VAT format, subtotal + tax = total) do the rest.
- **Being honest about what was measured.** The VLM tier is wired up (LiteLLM, page image plus text layer) but was *not* evaluated here because no API
  key was available. Offline, the fallback tier is a rule extractor that knows the three synthetic layouts, so its synthetic
  score is optimistic by construction.

## 4. Why agents, and why this graph shape?

- Exceptions are where the manual effort concentrates: clean, matched invoices are already cheap. Resolving one is a
  multi-step investigation: work out what is wrong, quantify it, look up the rule, write to the supplier. That is a
  workflow with a few judgment calls, which is where an agent graph earns its keep. A plain extraction call does not need one.
- **Facts come from tools; the LLM picks and writes.** The mismatch node computes every number deterministically
  (price delta × quantity, received vs invoiced) and records it as a `Claim` with a source path into the evidence
  bundle. In live mode the LLM picks the root cause from a *closed set* and writes the prose. That keeps
  hallucinated numbers out of anything a human signs.
- **The verifier checks the agent's work.** Every claim is resolved against the evidence, every policy citation must be in the retrieved
  set, every amount in the email must exist in the evidence, and the root cause must be backed by a detected exception.
  A test corrupts a claim mid-graph (`interrupt_before=["verifier"]`) and asserts that the verifier fails it.
- **Policy RAG.** The AP policy and VAT rules are chunked by section, so each chunk has a stable id (`ap_policy#AP-6`) the verifier can check.
  The eval compares dense retrieval with a hybrid dense+lexical variant. On this small corpus the lexical bonus did not help,
  and the results say so.
- **Why not one big prompt?** Separate nodes give you separate checkpoints, separate eval targets (router accuracy vs
  retrieval hit@k vs verifier pass rate) and a model per node (Haiku for routing, Sonnet for writing).

## 5. Likely follow-up questions

- **"Your synthetic numbers are near-perfect. Isn't that meaningless?"** Partly, yes. The generator and the
  detector share assumptions, so synthetic numbers are regression tests and plumbing proof, not real-world accuracy. The
  real-data rows are SROIE (extraction and calibration) and RVL-CDIP (doc classification). To make the duplicate eval less
  circular, I added legitimate *recurring* invoices (same goods, same prices, same wording, a month apart) as hard
  negatives. The ablation shows what happens to duplicate precision without the date-gap guard.
- **"How would you get real AP data?"** DocILE (needs registration), a design partner's historical invoices with their
  ERP postings as labels (GL codes, approvals and rejections come labelled for free), plus active learning from reviewer
  corrections in the UI.
- **"What happens when the model is wrong in production?"** Every decision is persisted with its inputs (extraction,
  match, risk features, agent state, timings, LLM usage). Reviewer overrides are the labels for the next retraining
  and recalibration, and the calibrator is a small JSON artefact you can refit per vendor segment.
- **"Train/serve skew?"** The risk features are computed by the same function at training and serving time (`compute_features`).
  I found and fixed a skew during development: due date was in training but missing at serving time.
- **"Why XGBoost and not an LLM for fraud?"** Tabular features, the need for calibrated scores, millisecond latency,
  per-feature contributions (shown in the UI via SHAP-style `pred_contribs`), and auditors can understand it.
- **"Cost per invoice?"** It's measured offline as $0 actual, with a *projected* live cost from the ledger (token estimate × list
  price). The projection method is written next to the number. Live LiteLLM usage is metered by the same ledger.
