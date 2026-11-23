"""LangGraph exception workflow.

    router -> mismatch -> policy (RAG) -> comms (draft only) -> verifier -> human_approval (interrupt) -> erp_update

Design rules:
  * Facts come from tools, not from the model. The mismatch agent computes every number
    deterministically from ERP + extraction data and records it as a Claim with a source path.
    The LLM (live mode) only chooses the root cause from a closed set and writes prose.
  * The verifier checks every claim against the evidence bundle, every citation against the
    retrieved policy chunks, and every number in the email draft against the evidence.
  * Nothing leaves the system: the comms agent drafts, a human sends. ERP update happens only
    after the human-approval interrupt is resumed with an explicit decision.
"""
from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from invoiceiq.agents.rag import Chunk, PolicyIndex
from invoiceiq.llm.client import get_llm
from invoiceiq.schemas import AgentOutcome, Claim

ROOT_CAUSE_PRIORITY = [
    ("unknown_vendor", "unknown_vendor"), ("bank_change", "bank_change"), ("duplicate", "duplicate"),
    ("partial_delivery", "partial_delivery"), ("qty_mismatch", "qty_mismatch"), ("price_mismatch", "price_mismatch"),
    ("tax_mismatch", "tax_mismatch"), ("high_risk", "suspected_fraud"), ("no_po", "no_po"),
    ("unmatched_line", "unmatched_line"), ("validation_failed", "vat_invalid"),
    ("not_an_invoice", "not_an_invoice"), ("low_confidence", "extraction_uncertain"),
    ("high_amount", "approval_limit"),
]
ROOT_CAUSES = [rc for _, rc in ROOT_CAUSE_PRIORITY]
POLICY_QUERY = {
    "unknown_vendor": "supplier not in vendor master, VAT ID not valid, look-alike supplier name",
    "bank_change": "bank details changed on invoice, payment diversion fraud, call-back verification",
    "duplicate": "duplicate invoice re-submitted with altered invoice number, same amount",
    "partial_delivery": "partial delivery, goods receipt shows only part of ordered quantity delivered",
    "qty_mismatch": "invoiced quantity exceeds quantity received on goods receipt, over-billing",
    "price_mismatch": "invoice unit price above purchase order price tolerance, short-pay, credit note",
    "tax_mismatch": "wrong VAT rate charged on invoice, reverse charge, domestic 19 percent",
    "suspected_fraud": "unknown supplier or suspicious invoice, do not pay, escalate",
    "no_po": "invoice without matching purchase order, three-way match requirement",
    "unmatched_line": "invoice line cannot be matched to purchase order line",
    "vat_invalid": "VAT ID validation VIES invalid",
    "not_an_invoice": "document is not an invoice, mandatory invoice content",
    "extraction_uncertain": "key invoice fields could not be read with sufficient confidence, manual verification",
    "approval_limit": "approval limits, invoice above straight-through limit, human approver",
}
INTERNAL_ONLY = {"unknown_vendor", "duplicate", "suspected_fraud", "extraction_uncertain", "approval_limit",
                 "not_an_invoice"}


class APState(TypedDict, total=False):
    invoice_id: str
    evidence: dict
    exceptions: list[str]
    root_cause: str
    router_rationale: str
    claims: list[dict]
    amount_at_stake: float
    analysis: str
    policy_chunks: list[dict]
    policy_citations: list[str]
    recommended_action: str
    email_draft: str | None
    email_recipient: str | None
    verifier_passed: bool
    verifier_notes: list[str]
    decision: dict
    erp_ref: str | None
    status: str


# ------------------------------------------------------------------ evidence helpers
def resolve(evidence: dict, path: str) -> Any:
    cur: Any = evidence
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            raise KeyError(path)
    return cur


def _num_strings(evidence: dict) -> set[str]:
    out: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            out.update({f"{x:.2f}", f"{x:,.2f}", f"{x:g}"})
    walk(evidence)
    return out


# ------------------------------------------------------------------ nodes
def make_graph(policy_index: PolicyIndex, erp=None, checkpointer=None):
    llm = get_llm()

    def router(state: APState) -> APState:
        exc = state["exceptions"]
        det = next((rc for e, rc in ROOT_CAUSE_PRIORITY if e in exc), "extraction_uncertain")

        def mock():
            return {"root_cause": det, "rationale": f"Highest-severity detected exception per AP policy: {det}."}

        ev = state["evidence"]
        user = ("Detected exceptions: " + ", ".join(exc) + "\nMatch details:\n- " +
                "\n- ".join(ev["gate"]["reasons"]) + f"\nChoose root_cause from {ROOT_CAUSES}. When several apply, "
                "pick the most severe: fraud indicators > receiving issues > price > tax. Return JSON "
                '{"root_cause": str, "rationale": str}.')
        out = llm.complete_json("router", "cheap", "You triage accounts-payable exceptions.", user, mock, max_tokens=300)
        rc = out.get("root_cause")
        if rc not in ROOT_CAUSES:
            rc, out = det, mock()
        return {"root_cause": rc, "router_rationale": out.get("rationale", "")}

    def mismatch(state: APState) -> APState:
        ev, rc = state["evidence"], state["root_cause"]
        inv, m = ev["invoice"], ev["match"]
        claims: list[Claim] = []
        stake = 0.0
        for lm in m.get("line_matches", []):
            i = lm["invoice_line"]
            ln = inv["lines"][i]
            if lm.get("po_line_no") is None:
                continue
            pj = next(k for k, pl in enumerate(ev["po"]["lines"]) if pl["line_no"] == lm["po_line_no"])
            if "price above PO" in lm["issues"]:
                claims += [Claim(text=f"Invoice line {i + 1} unit price", source=f"invoice.lines.{i}.unit_price", value=ln["unit_price"]),
                           Claim(text=f"PO line {lm['po_line_no']} unit price", source=f"po.lines.{pj}.unit_price", value=ev["po"]["lines"][pj]["unit_price"])]
                stake += (ln["unit_price"] - ev["po"]["lines"][pj]["unit_price"]) * ln["qty"]
            if any("received" in s for s in lm["issues"]):
                claims += [Claim(text=f"Invoice line {i + 1} quantity", source=f"invoice.lines.{i}.qty", value=ln["qty"]),
                           Claim(text=f"Received quantity for PO line {lm['po_line_no']}", source=f"match.line_matches.{m['line_matches'].index(lm)}.received_qty",
                                 value=lm["received_qty"])]
                stake += (ln["qty"] - lm["received_qty"]) * ln["unit_price"]
        if rc == "tax_mismatch" or "tax_mismatch" in state["exceptions"]:
            claims += [Claim(text="Invoice VAT rate (%)", source="match.invoice_tax_rate", value=m.get("invoice_tax_rate")),
                       Claim(text="Expected VAT rate (%)", source="match.expected_tax_rate", value=m.get("expected_tax_rate"))]
            if rc == "tax_mismatch":
                stake = (inv.get("tax_amount") or 0.0) - (inv.get("subtotal") or 0.0) * (m.get("expected_tax_rate") or 0) / 100
        if rc == "bank_change":
            claims += [Claim(text="IBAN on invoice", source="invoice.iban", value=inv.get("iban")),
                       Claim(text="IBAN in vendor master", source="vendor_master.iban", value=(ev.get("vendor_master") or {}).get("iban"))]
        if rc == "duplicate":
            claims += [Claim(text="Suspected original invoice", source="risk.duplicate_of", value=ev["risk"].get("duplicate_of")),
                       Claim(text="Near-duplicate similarity", source="risk.near_duplicate_similarity", value=ev["risk"].get("near_duplicate_similarity"))]
        if rc == "unknown_vendor":
            claims += [Claim(text="Supplier name on invoice", source="invoice.vendor_name", value=inv.get("vendor_name")),
                       Claim(text="VAT ID on invoice", source="invoice.vendor_vat_id", value=inv.get("vendor_vat_id"))]
        if rc in {"bank_change", "duplicate", "unknown_vendor", "suspected_fraud"}:
            stake = inv.get("total") or 0.0
        claims.append(Claim(text="Invoice total", source="invoice.total", value=inv.get("total")))
        stake = round(abs(stake), 2)

        def mock():
            facts = "; ".join(f"{c.text}: {c.value}" for c in claims)
            return {"analysis": f"Root cause {rc.replace('_', ' ')}. {facts}. Amount at stake {stake:.2f} {inv.get('currency') or ''}."}

        out = llm.complete_json("mismatch_analysis", "agent", "You are an AP analyst. Explain the discrepancy using ONLY the facts given.",
                                f"Root cause: {rc}\nFacts (verified, with sources): {json.dumps([c.model_dump() for c in claims])}\n"
                                f"Amount at stake: {stake:.2f}\nReturn JSON {{\"analysis\": str}} in 2-3 sentences.", mock, max_tokens=400)
        return {"claims": [c.model_dump() for c in claims], "amount_at_stake": stake, "analysis": out.get("analysis", mock()["analysis"])}

    def policy(state: APState) -> APState:
        rc = state["root_cause"]
        query = POLICY_QUERY.get(rc, rc) + ". " + " ".join(state["evidence"]["gate"]["reasons"][:2])
        chunks = policy_index.search(query, k=3)
        top = chunks[0]

        def mock():
            return {"recommended_action": top.action, "citations": [top.id]}

        ctx = "\n\n".join(f"[{c.id}] {c.heading}\n{c.text}" for c in chunks)
        out = llm.complete_json("policy", "agent", "You apply company AP policy. Cite chunk ids in [brackets] exactly as given.",
                                f"Exception: {rc}\nAnalysis: {state['analysis']}\nPolicy excerpts:\n{ctx}\n"
                                'Return JSON {"recommended_action": str, "citations": [chunk_id, ...]}.', mock, max_tokens=500)
        cites = [c for c in out.get("citations", []) if isinstance(c, str)] or [top.id]
        return {"policy_chunks": [c.__dict__ for c in chunks], "policy_citations": cites,
                "recommended_action": out.get("recommended_action") or top.action}

    def comms(state: APState) -> APState:
        ev, rc = state["evidence"], state["root_cause"]
        inv = ev["invoice"]
        vm = ev.get("vendor_master") or {}
        if rc in INTERNAL_ONLY or not vm:
            return {"email_draft": None, "email_recipient": None}
        po_no, inv_no = inv.get("po_number"), inv.get("invoice_number")
        cur = inv.get("currency") or "EUR"

        def mock():
            hidden = {"invoice.total", "invoice.iban", "vendor_master.iban"}  # never echo bank details (AP-6)
            facts = "\n".join(f"- {c['text']}: {c['value']}" for c in state["claims"] if c["source"] not in hidden)
            ask = {
                "price_mismatch": "a credit note for the price difference, or a corrected invoice at the PO price",
                "qty_mismatch": "a corrected invoice or credit note for the quantity above what we received",
                "partial_delivery": "an invoice for the delivered quantity only (or confirmation of the outstanding delivery date)",
                "tax_mismatch": "a corrected invoice with the correct VAT treatment",
                "bank_change": "confirmation of your bank details. We will call you on the number held in our records",
                "no_po": "the purchase order number this invoice relates to",
                "unmatched_line": "clarification of the invoice lines that do not appear on our purchase order",
                "vat_invalid": "confirmation of your VAT identification number",
            }.get(rc, "clarification")
            body = (f"Subject: Invoice {inv_no} / PO {po_no} - {rc.replace('_', ' ')}\n\nDear {vm.get('name')} accounts team,\n\n"
                    f"We are unable to process invoice {inv_no} (total {cur} {inv.get('total'):.2f}) against purchase order {po_no} "
                    f"in its current form. We found the following:\n{facts}\n\nCould you please send {ask}.\n\n"
                    f"Kind regards,\nAccounts Payable, Nordlicht Maschinenbau GmbH")
            return {"email": body}

        out = llm.complete_json("vendor_email", "agent",
                                "You draft factual supplier emails for an AP clerk to review. Use only the numbers provided. "
                                "Never include bank details, internal risk scores, or payment promises.",
                                f"Root cause: {rc}\nPolicy action: {state['recommended_action']}\nFacts: {json.dumps([c for c in state['claims'] if 'iban' not in c['source']])}\n"
                                f"Invoice {inv_no}, PO {po_no}, supplier {vm.get('name')}.\nReturn JSON {{\"email\": str}}.", mock, max_tokens=700)
        return {"email_draft": out.get("email") or mock()["email"], "email_recipient": vm.get("email")}

    def verifier(state: APState) -> APState:
        ev = state["evidence"]
        notes, ok = [], True
        for c in state["claims"]:
            try:
                actual = resolve(ev, c["source"])
            except (KeyError, IndexError, ValueError):
                ok = False
                notes.append(f"Claim '{c['text']}' cites missing source {c['source']}.")
                continue
            same = (abs(float(actual) - float(c["value"])) < 0.005) if isinstance(actual, (int, float)) and c["value"] is not None \
                else actual == c["value"]
            c["verified"] = bool(same)
            if not same:
                ok = False
                notes.append(f"Claim '{c['text']}'={c['value']} does not match {c['source']}={actual}.")
        retrieved = {ch["id"] for ch in state.get("policy_chunks", [])}
        for cid in state.get("policy_citations", []):
            if cid not in retrieved:
                ok = False
                notes.append(f"Citation {cid} was not in the retrieved policy context.")
        rc_exc = {rc: e for e, rc in ROOT_CAUSE_PRIORITY}
        if rc_exc.get(state["root_cause"]) not in state["exceptions"]:
            ok = False
            notes.append(f"Root cause {state['root_cause']} not supported by any detected exception.")
        email = state.get("email_draft")
        if email:
            allowed = _num_strings(ev)
            for n in re.findall(r"\d[\d,]*\.\d{2}", email):
                if n not in allowed:
                    ok = False
                    notes.append(f"Email mentions amount {n} not found in evidence.")
            iban = ev["invoice"].get("iban")
            if iban and iban in email.replace(" ", ""):
                ok = False
                notes.append("Email repeats the bank details from the invoice.")
            vm = ev.get("vendor_master") or {}
            if state.get("email_recipient") and state["email_recipient"] != vm.get("email"):
                ok = False
                notes.append("Email recipient is not the vendor-master contact.")
        if ok:
            notes.append(f"{len(state['claims'])} claims, {len(state.get('policy_citations', []))} citations and the draft verified against source data.")
        return {"verifier_passed": ok, "verifier_notes": notes, "claims": state["claims"], "status": "awaiting_approval"}

    def human_approval(state: APState) -> APState:
        decision = interrupt({"invoice_id": state["invoice_id"], "root_cause": state["root_cause"],
                              "recommended_action": state["recommended_action"], "verifier_passed": state["verifier_passed"]})
        if not isinstance(decision, dict) or decision.get("decision") not in {"approve", "reject", "hold"}:
            decision = {"decision": "hold", "user": "unknown", "note": "invalid resume payload"}
        return {"decision": decision}

    def erp_update(state: APState) -> APState:
        d = state["decision"]
        if d["decision"] != "approve":
            return {"status": "rejected" if d["decision"] == "reject" else "on_hold", "erp_ref": None}
        ref = None
        if erp is not None:
            inv = state["evidence"]["invoice"]
            payload = {"vendor_id": state["evidence"]["match"].get("vendor_id"), "po_number": inv.get("po_number"),
                       "invoice_number": inv.get("invoice_number"), "total": inv.get("total"), "currency": inv.get("currency") or "EUR",
                       "gl_lines": inv["lines"], "close_po": True}
            ref = erp.post_purchase_invoice(state["invoice_id"], payload, approved_by=d.get("user", "unknown"))
        return {"status": "approved", "erp_ref": ref}

    g = StateGraph(APState)
    for name, fn in [("router", router), ("mismatch", mismatch), ("policy", policy), ("comms", comms),
                     ("verifier", verifier), ("human_approval", human_approval), ("erp_update", erp_update)]:
        g.add_node(name, fn)
    g.add_edge(START, "router")
    g.add_edge("router", "mismatch")
    g.add_edge("mismatch", "policy")
    g.add_edge("policy", "comms")
    g.add_edge("comms", "verifier")
    g.add_edge("verifier", "human_approval")
    g.add_edge("human_approval", "erp_update")
    g.add_edge("erp_update", END)
    return g.compile(checkpointer=checkpointer)


def outcome_from_state(st: dict) -> AgentOutcome:
    return AgentOutcome(root_cause=st.get("root_cause", ""), summary=st.get("analysis", ""),
                        recommended_action=st.get("recommended_action", ""),
                        claims=[Claim(**c) for c in st.get("claims", [])], policy_citations=st.get("policy_citations", []),
                        email_draft=st.get("email_draft"), verifier_passed=bool(st.get("verifier_passed")),
                        verifier_notes=st.get("verifier_notes", []))
