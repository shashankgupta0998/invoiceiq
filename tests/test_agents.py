"""LangGraph exception workflow: grounded claims, verifier, human interrupt, ERP update."""
from langgraph.types import Command
from sqlalchemy import select

from invoiceiq.agents.graph import make_graph, resolve
from invoiceiq.agents.rag import PolicyIndex, load_chunks
from invoiceiq.db.models import ERPPurchaseInvoice
from invoiceiq.db.session import session_scope
from invoiceiq.embeddings import get_embedder
from synth.oracle import oracle_extraction


def _run(seeded, case):
    db, p = seeded
    ex = oracle_extraction(case)
    res = p.process.__self__  # pipeline instance
    from invoiceiq.gate import decide
    from invoiceiq.matching.three_way import three_way_match

    val = p.validate(ex)
    match = three_way_match(ex, p.erp, p.embedder)
    risk, _ = p.assess_risk(ex, match, val)
    gate = decide(ex, val, match, risk)
    po = p.erp.get_po(ex.get("po_number")) if match.po_found else None
    vm = p.erp.get_vendor(match.vendor_id) if match.vendor_id else None
    ev = p._evidence(ex, val, match, risk, gate, po, vm)
    return ev, [e.value for e in gate.exceptions]


def test_policy_chunks_load_with_stable_ids():
    ids = {c.id for c in load_chunks()}
    assert {"ap_policy#AP-2", "ap_policy#AP-6", "vat_rules#VAT-2"} <= ids


def test_graph_interrupts_then_books_on_approval(seeded, world):
    db, p = seeded
    case = next(c for c in world.cases if c.injected == ["price_mismatch"])
    ev, exc = _run(seeded, case)
    from langgraph.checkpoint.memory import MemorySaver

    g = make_graph(PolicyIndex(get_embedder()), p.erp, MemorySaver())
    cfg = {"configurable": {"thread_id": "t-price"}}
    g.invoke({"invoice_id": case.case_id, "evidence": ev, "exceptions": exc}, cfg)
    st = g.get_state(cfg)
    assert st.next == ("human_approval",)  # paused for a human
    v = st.values
    assert v["root_cause"] == "price_mismatch"
    assert v["verifier_passed"], v["verifier_notes"]
    assert all(resolve(ev, c["source"]) is not None for c in v["claims"])
    assert "ap_policy#AP-2" in v["policy_citations"]
    assert v["email_draft"] and case.header["iban"] not in v["email_draft"]
    with session_scope(db) as s:
        before = len(s.scalars(select(ERPPurchaseInvoice)).all())
    g.invoke(Command(resume={"decision": "approve", "user": "tester"}), cfg)
    assert g.get_state(cfg).values["status"] == "approved"
    with session_scope(db) as s:
        assert len(s.scalars(select(ERPPurchaseInvoice)).all()) == before + 1


def test_bank_change_email_never_echoes_invoice_bank_details(seeded, world):
    db, p = seeded
    case = next(c for c in world.cases if c.root_cause == "bank_change")
    ev, exc = _run(seeded, case)
    from langgraph.checkpoint.memory import MemorySaver

    g = make_graph(PolicyIndex(get_embedder()), p.erp, MemorySaver())
    cfg = {"configurable": {"thread_id": "t-bank"}}
    g.invoke({"invoice_id": case.case_id, "evidence": ev, "exceptions": exc}, cfg)
    v = g.get_state(cfg).values
    assert v["root_cause"] == "bank_change"
    assert "ap_policy#AP-6" in [c["id"] for c in v["policy_chunks"]]
    assert v["email_recipient"] == ev["vendor_master"]["email"]  # master-data contact, not the invoice's
    assert case.header["iban"] not in (v["email_draft"] or "")
    g.invoke(Command(resume={"decision": "reject", "user": "tester"}), cfg)
    assert g.get_state(cfg).values["status"] == "rejected"


def test_verifier_catches_tampered_claim(seeded, world):
    db, p = seeded
    case = next(c for c in world.cases if c.injected == ["price_mismatch"])
    ev, exc = _run(seeded, case)
    from langgraph.checkpoint.memory import MemorySaver

    g = make_graph(PolicyIndex(get_embedder()), p.erp, MemorySaver())
    cfg = {"configurable": {"thread_id": "t-tamper"}}
    # interrupt before the verifier, corrupt a claim value, then continue
    g.invoke({"invoice_id": case.case_id, "evidence": ev, "exceptions": exc}, cfg, interrupt_before=["verifier"])
    st = g.get_state(cfg).values
    claims = st["claims"]
    claims[0]["value"] = 999999.99
    g.update_state(cfg, {"claims": claims})
    g.invoke(None, cfg)
    v = g.get_state(cfg).values
    assert not v["verifier_passed"]
    assert any("does not match" in n for n in v["verifier_notes"])
