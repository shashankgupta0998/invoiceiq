"""End-to-end: rendered PDFs -> full pipeline (LayoutLM cascade, validation, match, GL, XGBoost risk,
gate, LangGraph agents up to the human interrupt) on the held-out world (seed 404).

Measures routing safety, root-cause accuracy of the agent workflow, verifier pass rate,
per-invoice latency and LLM cost (offline: projected from prompt sizes at list prices).
Root-cause accuracy is also measured on oracle extractions to separate agent errors
from extraction errors.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np

from evals.common import pct
from invoiceiq.agents.graph import make_graph
from invoiceiq.config import get_settings
from invoiceiq.embeddings import get_embedder
from invoiceiq.gate import decide
from invoiceiq.matching.three_way import three_way_match
from invoiceiq.pipeline import Pipeline
from synth.generator import INJECTIONS
from synth.oracle import oracle_extraction
from synth.seed import history_into, seed_world
from evals.suites.components import test_world


def run(db_path: Path, n: int = 250) -> dict:
    s = get_settings()
    w = test_world(n)
    url = f"sqlite:///{db_path}"
    emb = get_embedder()
    inbox = s.data_dir / "synthetic" / "eval_e2e"
    paths = seed_world(url, w, emb, inbox)
    p = Pipeline(db_url=url, embedder=emb)
    history_into(p, w)
    p.process(paths[0], invoice_id="warmup", run_agents=False)  # load models outside the timed loop
    from invoiceiq.db.models import InvoiceRow
    from invoiceiq.db.session import session_scope

    with session_scope(url) as sess:
        sess.delete(sess.get(InvoiceRow, "warmup"))

    rows = []
    for c, path in zip(w.cases, paths):
        t = time.perf_counter()
        r = p.process(path, invoice_id=c.case_id)
        wall = (time.perf_counter() - t) * 1000
        rows.append({"case": c, "route": r.route, "exc": r.gate["exceptions"], "agent": r.agent, "wall_ms": wall,
                     "timings": r.timings_ms, "llm": r.llm, "fallback": len(r.extraction.extraction_path) > 1})

    inj = [x for x in rows if x["case"].injected]
    clean = [x for x in rows if not x["case"].injected]
    routed = [x for x in inj if x["route"] == "exception"]
    rc_ok = [x["agent"]["root_cause"] == x["case"].root_cause for x in routed if x["agent"]]
    rc_by_type = {}
    for t in INJECTIONS:
        xs = [x for x in routed if x["case"].root_cause == t and x["agent"]]
        if xs:
            rc_by_type[t] = round(float(np.mean([x["agent"]["root_cause"] == t for x in xs])), 4)
    det = {t: [0, 0] for t in INJECTIONS}
    for x in inj:
        for t in x["case"].injected:
            det[t][0] += t in x["exc"]
            det[t][1] += 1
    fa = Counter(e for x in clean if x["route"] == "exception" for e in x["exc"])
    agents = [x["agent"] for x in rows if x["agent"]]
    walls = [x["wall_ms"] for x in rows]
    stage = {k: pct([x["timings"].get(k, 0) for x in rows], 95) for k in rows[0]["timings"]}
    cost = [x["llm"]["cost_usd"] for x in rows]
    res = {
        "dataset": f"synthetic held-out world seed 404, first {n} invoices rendered to PDF, processed in arrival order",
        "n": n, "n_injected": len(inj), "n_clean": len(clean),
        "routing": {
            "injected_routed_to_exception (recall)": round(len(routed) / max(len(inj), 1), 4),
            "injected_auto_approved (unsafe misses)": len(inj) - len(routed),
            "clean_straight_through_rate": round(np.mean([x["route"] == "auto_approve" for x in clean]), 4),
            "overall_straight_through_rate": round(np.mean([x["route"] == "auto_approve" for x in rows]), 4),
            "clean_false_alarm_reasons": dict(fa.most_common()),
        },
        "detection_recall_by_type": {t: round(a / b, 4) for t, (a, b) in det.items() if b},
        "agents": {
            "root_cause_accuracy_e2e": round(float(np.mean(rc_ok)), 4) if rc_ok else None,
            "root_cause_accuracy_by_type_e2e": rc_by_type,
            "verifier_pass_rate": round(float(np.mean([a["verifier_passed"] for a in agents])), 4) if agents else None,
            "emails_drafted": sum(bool(a.get("email_draft")) for a in agents),
            "llm_mode": "live" if s.llm_live else "offline deterministic (mock) - LLM nodes ran their deterministic fallbacks",
        },
        "latency_ms_per_invoice": {"p50": pct(walls, 50), "p95": pct(walls, 95), "max": round(max(walls), 1),
                                   "stage_p95": stage, "hardware": "CPU only (Apple Silicon laptop), OMP_NUM_THREADS=1"},
        "cost_per_invoice": {
            "actual_usd": 0.0 if not s.llm_live else round(float(np.mean(cost)), 6),
            "projected_live_usd_mean": round(float(np.mean(cost)), 6) if not s.llm_live else None,
            "projected_live_usd_p95": round(float(np.percentile(cost, 95)), 6) if not s.llm_live else None,
            "projection_method": "offline ledger: tokens estimated as prompt chars/4 (+1600 per page image), output = JSON chars/4; "
                                 "priced at claude-sonnet-5-5 $2/$10 and claude-haiku-5-5 $0.10/$0.50 per MTok",
            "share_invoices_hitting_fallback_tier": round(float(np.mean([x["fallback"] for x in rows])), 4),
            "share_invoices_running_agents": round(len(agents) / len(rows), 4),
        },
    }
    res["agents"]["root_cause_accuracy_oracle_extraction"] = _oracle_agents(db_path.with_name(db_path.stem + "_oracle.db"), w, emb)
    return res


def _oracle_agents(db_path: Path, w, emb) -> dict:
    """Same gate + graph on ground-truth extractions, replayed in arrival order (isolates the agent layer)."""
    from langgraph.checkpoint.memory import MemorySaver

    from invoiceiq.db.models import InvoiceRow
    from invoiceiq.db.session import session_scope

    url = f"sqlite:///{db_path}"
    seed_world(url, w, emb, inbox=None, render=False)
    p = Pipeline(db_url=url, embedder=emb)
    history_into(p, w)
    g = make_graph(p.policy_index, None, MemorySaver())
    ok, n, ver, by = 0, 0, [], {}
    for c in w.cases:
        ex = oracle_extraction(c)
        val = p.validate(ex)
        m = three_way_match(ex, p.erp, p.embedder)
        risk, e = p.assess_risk(ex, m, val, doc_text=" ".join(c.notes))
        with session_scope(url) as sess:  # make this invoice visible to later duplicate checks
            sess.add(InvoiceRow(id=c.case_id, filename=c.case_id, status="received", vendor_id=m.vendor_id,
                                vendor_name=c.header["vendor_name"], invoice_number=c.header["invoice_number"],
                                invoice_date=c.header["invoice_date"], total=c.header["total"], iban=c.header["iban"],
                                embedding=e))
        if not c.injected:
            continue
        gate = decide(ex, val, m, risk)
        if gate.route != "exception":
            continue
        po = p.erp.get_po(ex.get("po_number")) if m.po_found else None
        vm = p.erp.get_vendor(m.vendor_id) if m.vendor_id else None
        ev = p._evidence(ex, val, m, risk, gate, po, vm)
        cfg = {"configurable": {"thread_id": f"oracle-{c.case_id}"}}
        g.invoke({"invoice_id": c.case_id, "evidence": ev, "exceptions": [x.value for x in gate.exceptions]}, cfg)
        st = g.get_state(cfg).values
        n += 1
        hit = st["root_cause"] == c.root_cause
        ok += hit
        by.setdefault(c.root_cause, []).append(hit)
        ver.append(st["verifier_passed"])
    return {"accuracy": round(ok / max(n, 1), 4), "n": n,
            "by_type": {k: round(float(np.mean(v)), 4) for k, v in sorted(by.items())},
            "verifier_pass_rate": round(float(np.mean(ver)), 4) if ver else None}
