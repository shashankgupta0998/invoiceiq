"""End-to-end invoice pipeline.

ingest -> classify -> extract (cascade) -> validate (VIES/GLEIF/ECB) -> 3-way match
-> GL coding -> risk -> gate -> [auto-approve | LangGraph exception agents -> human]
"""
from __future__ import annotations

import re
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from sqlalchemy import select

from invoiceiq.agents.graph import make_graph, outcome_from_state
from invoiceiq.agents.rag import PolicyIndex
from invoiceiq.classify.doc_classifier import classify
from invoiceiq.config import get_settings
from invoiceiq.db.models import AuditEvent, InvoiceRow
from invoiceiq.db.session import init_db, nearest, session_scope
from invoiceiq.embeddings import Embedder, get_embedder
from invoiceiq.erp.mock import MockERP
from invoiceiq.extract.cascade import Cascade
from invoiceiq.extract.normalize import parse_date
from invoiceiq.gate import decide
from invoiceiq.gl.classifier import GLClassifier
from invoiceiq.ingest.pdf import Document, load_pdf
from invoiceiq.llm.client import start_ledger
from invoiceiq.matching.three_way import three_way_match
from invoiceiq.risk.model import HistRecord, RiskModel, compute_features
from invoiceiq.schemas import ExtractedInvoice, RiskResult, ValidationResult
from invoiceiq.validation.services import ValidationServices, build_services

DUP_SIM = 0.96


class DBHistory:
    def __init__(self, db_url: str | None):
        self.db_url = db_url

    @staticmethod
    def _rec(r: InvoiceRow) -> HistRecord:
        return HistRecord(r.id, r.vendor_id, r.vendor_name or "", r.invoice_number or "", r.invoice_date or "",
                          r.total or 0.0, r.iban, r.embedding)

    def by_vendor(self, vendor_id: str) -> list[HistRecord]:
        with session_scope(self.db_url) as s:
            return [self._rec(r) for r in s.scalars(select(InvoiceRow).where(InvoiceRow.vendor_id == vendor_id))]

    def nearest(self, emb: np.ndarray, k: int = 3) -> list[tuple[HistRecord, float]]:
        with session_scope(self.db_url) as s:
            return [(self._rec(r), sim) for r, sim in nearest(s, InvoiceRow, emb, k=k)]


@dataclass
class Result:
    invoice_id: str
    route: str
    status: str
    extraction: ExtractedInvoice
    validation: ValidationResult
    match: dict
    risk: RiskResult
    gate: dict
    agent: dict | None
    timings_ms: dict = field(default_factory=dict)
    llm: dict = field(default_factory=dict)
    doc_info: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, db_url: str | None = None, embedder: Embedder | None = None, cascade: Cascade | None = None,
                 services: ValidationServices | None = None, checkpoint_path: Path | None = None,
                 risk_model: RiskModel | None = None, gl_model: GLClassifier | None = None):
        s = get_settings()
        self.db_url = db_url
        from invoiceiq.db.session import get_engine

        init_db(get_engine(db_url))
        self.embedder = embedder or get_embedder()
        self.cascade = cascade or Cascade()
        self.erp = MockERP(db_url) if s.erp_backend == "mock" else __import__("invoiceiq.erp.base", fromlist=["get_erp"]).get_erp()
        self._services = services
        self.history = DBHistory(db_url)
        self.risk_model = risk_model or RiskModel.load(s.models_dir / "risk_xgb.json")
        self.gl = gl_model or GLClassifier.load(s.models_dir / "gl_classifier.npz", self.embedder)
        self.policy_index = PolicyIndex(self.embedder)
        if checkpoint_path is None:
            from langgraph.checkpoint.memory import MemorySaver

            self.checkpointer = MemorySaver()
        else:
            from langgraph.checkpoint.sqlite import SqliteSaver

            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            self.checkpointer = SqliteSaver(sqlite3.connect(str(checkpoint_path), check_same_thread=False))
        self.graph = make_graph(self.policy_index, self.erp, self.checkpointer)

    @property
    def services(self) -> ValidationServices:
        if self._services is None:
            from sqlalchemy import select as _s

            from invoiceiq.db.models import VendorRow

            with session_scope(self.db_url) as s:
                vendors = s.scalars(_s(VendorRow)).all()
            self._services = build_services(vendors=vendors)
        return self._services

    # ------------------------------------------------------------------ stages
    def validate(self, ex: ExtractedInvoice) -> ValidationResult:
        v = ValidationResult()
        svc = self.services
        vat = ex.get("vendor_vat_id")
        if vat:
            try:
                r = svc.vat.check(vat)
                v.vat_valid, v.vat_name = r.valid, r.name
            except Exception as e:  # network failure must not crash intake
                v.notes.append(f"VIES unavailable: {e}")
        name = ex.get("vendor_name")
        if name:
            try:
                hits = svc.lei.search(name)
                v.lei_found = bool(hits)
                v.lei_legal_name = hits[0]["legal_name"] if hits else None
            except Exception as e:
                v.notes.append(f"GLEIF unavailable: {e}")
        cur = ex.get("currency") or "EUR"
        rate = svc.fx.rate_to_eur(cur)
        v.fx_rate_to_eur = rate
        if rate and ex.get("total") is not None:
            v.total_eur = round(ex.get("total") * rate, 2)
        return v

    def code_gl(self, ex: ExtractedInvoice, match: dict, po) -> None:
        po_gl = {l.line_no: l.gl_account for l in po.lines} if po else {}
        by_inv = {lm["invoice_line"]: lm.get("po_line_no") for lm in match.get("line_matches", [])}
        for i, ln in enumerate(ex.lines):
            top = self.gl.top_k(ln.description, 3) if self.gl else []
            ln.gl_top3 = top
            pn = by_inv.get(i)
            if pn in po_gl:
                ln.gl_account, ln.gl_confidence = po_gl[pn], 1.0
            elif top:
                ln.gl_account, ln.gl_confidence = top[0]

    def assess_risk(self, ex: ExtractedInvoice, match, val: ValidationResult, doc_text: str = "") -> tuple[RiskResult, np.ndarray]:
        vendor = self.erp.get_vendor(match.vendor_id) if match.vendor_id else None
        inv = {k: ex.get(k) for k in ("vendor_name", "invoice_number", "invoice_date", "total", "iban", "po_number")}
        m = re.search(r"Due date:?\s*(\S+)", doc_text)  # same feature the model was trained on
        inv["due_date"] = parse_date(m.group(1)) if m else None
        notes = doc_text[-600:]
        lines = [l.model_dump() for l in ex.lines]
        feats, emb, near = compute_features(inv, lines, vendor, val.vat_valid, self.history, self.embedder, notes)
        p = float(self.risk_model.predict([feats])[0])
        dup = None
        if near and vendor and near.vendor_id == vendor.vendor_id and feats["near_dup_same_vendor"] >= DUP_SIM \
                and inv["total"] and abs(near.total - inv["total"]) / max(inv["total"], 1) <= 0.02:
            dup = near.invoice_id
        return RiskResult(fraud_probability=round(p, 4), duplicate_of=dup, near_duplicate_similarity=round(feats["near_dup_sim"], 4),
                          bank_detail_changed=bool(feats["bank_changed"]), features={k: round(v, 4) for k, v in feats.items()},
                          top_factors=self.risk_model.contributions(feats)), emb

    # ------------------------------------------------------------------ main entry
    def process(self, source: str | Path | Document, invoice_id: str | None = None, filename: str | None = None,
                run_agents: bool = True) -> Result:
        invoice_id = invoice_id or uuid.uuid4().hex[:12]
        led = start_ledger()
        t: dict[str, float] = {}
        t0 = time.perf_counter()

        def lap(name):
            nonlocal t0
            now = time.perf_counter()
            t[name] = round((now - t0) * 1000, 1)
            t0 = now

        doc = source if isinstance(source, Document) else load_pdf(source)
        lap("ingest")
        dtype, dconf, dinfo = classify(doc)
        lap("classify")
        ex = self.cascade.extract(doc)
        ex.doc_type, ex.doc_type_confidence = dtype, round(dconf, 4)
        lap("extract")
        val = self.validate(ex)
        lap("validate")
        match = three_way_match(ex, self.erp, self.embedder)
        lap("match")
        po = self.erp.get_po(ex.get("po_number")) if match.po_found else None
        self.code_gl(ex, match.model_dump(), po)
        lap("gl")
        risk, emb = self.assess_risk(ex, match, val, doc_text=doc.text)
        lap("risk")
        gate = decide(ex, val, match, risk)
        lap("gate")

        vm = self.erp.get_vendor(match.vendor_id) if match.vendor_id else None
        evidence = self._evidence(ex, val, match, risk, gate, po, vm)
        agent_state = None
        status = "auto_approved"
        if gate.route == "exception" and run_agents:
            cfg = {"configurable": {"thread_id": invoice_id}}
            self.graph.invoke({"invoice_id": invoice_id, "evidence": evidence,
                               "exceptions": [e.value for e in gate.exceptions]}, cfg)
            agent_state = self.graph.get_state(cfg).values
            status = "awaiting_approval"
        elif gate.route == "exception":
            status = "exception"
        lap("agents")
        erp_ref = None
        if gate.route == "auto_approve":
            erp_ref = self.erp.post_purchase_invoice(invoice_id, {
                "vendor_id": match.vendor_id, "po_number": ex.get("po_number"), "invoice_number": ex.get("invoice_number"),
                "total": ex.get("total"), "currency": ex.get("currency") or "EUR",
                "gl_lines": [l.model_dump() for l in ex.lines], "close_po": True}, approved_by="policy:straight-through")
        lap("erp")

        agent = None
        if agent_state:
            agent = outcome_from_state(agent_state).model_dump()
            agent["amount_at_stake"] = agent_state.get("amount_at_stake")
            agent["email_recipient"] = agent_state.get("email_recipient")
            agent["router_rationale"] = agent_state.get("router_rationale")
            agent["policy_chunks"] = agent_state.get("policy_chunks")
        llm = led.summary()
        res = Result(invoice_id, gate.route, status, ex, val, match.model_dump(mode="json"), risk,
                     gate.model_dump(mode="json"), agent, t, llm, {"doc_type": dtype.value, **dinfo})
        self._persist(res, filename or (str(source) if not isinstance(source, Document) else "<document>"),
                      None if isinstance(source, Document) else str(source), emb, erp_ref)
        return res

    def resume(self, invoice_id: str, decision: str, user: str, note: str = "") -> dict:
        cfg = {"configurable": {"thread_id": invoice_id}}
        from langgraph.types import Command

        self.graph.invoke(Command(resume={"decision": decision, "user": user, "note": note}), cfg)
        st = self.graph.get_state(cfg).values
        with session_scope(self.db_url) as s:
            row = s.get(InvoiceRow, invoice_id)
            if row:
                row.status = st.get("status", row.status)
            s.add(AuditEvent(invoice_id=invoice_id, actor=user, action=f"human_{decision}",
                             detail={"note": note, "erp_ref": st.get("erp_ref")}))
        return {"status": st.get("status"), "erp_ref": st.get("erp_ref")}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _evidence(ex, val, match, risk, gate, po, vm) -> dict:
        inv = {k: fv.value for k, fv in ex.fields.items()}
        inv["lines"] = [l.model_dump() for l in ex.lines]
        return {"invoice": inv, "validation": val.model_dump(), "match": match.model_dump(mode="json"),
                "risk": risk.model_dump(), "gate": gate.model_dump(mode="json"),
                "po": po.model_dump(mode="json") if po else None,
                "vendor_master": vm.model_dump(mode="json") if vm else None}

    def _persist(self, res: Result, filename: str, path: str | None, emb: np.ndarray, erp_ref: str | None) -> None:
        ex = res.extraction
        vm = self.erp.get_vendor(res.match.get("vendor_id")) if res.match.get("vendor_id") else None
        with session_scope(self.db_url) as s:
            row = s.get(InvoiceRow, res.invoice_id) or InvoiceRow(id=res.invoice_id, filename=filename)
            row.file_path, row.status, row.doc_type = path, res.status, res.extraction.doc_type.value
            row.vendor_id = res.match.get("vendor_id")
            row.vendor_name, row.invoice_number = ex.get("vendor_name"), ex.get("invoice_number")
            row.invoice_date, row.total, row.currency, row.iban = ex.get("invoice_date"), ex.get("total"), ex.get("currency"), ex.get("iban")
            row.extraction = ex.model_dump(mode="json")
            row.validation = res.validation.model_dump(mode="json")
            row.match, row.risk, row.gate, row.agent = res.match, res.risk.model_dump(mode="json"), res.gate, res.agent
            row.metrics = {"timings_ms": res.timings_ms, "llm": res.llm, "doc": res.doc_info,
                           "vendor_master": vm.model_dump(mode="json") if vm else None, "erp_ref": erp_ref}
            row.thread_id = res.invoice_id if res.agent else None
            row.embedding = emb
            s.merge(row)
            s.add(AuditEvent(invoice_id=res.invoice_id, actor="system", action=f"processed:{res.route}",
                             detail={"exceptions": res.gate["exceptions"], "erp_ref": erp_ref}))


def seed_history(pipeline: Pipeline, history_cases, vendors_by_id: dict, embedder: Embedder) -> None:
    """Insert already-paid invoices (from the synthetic world) into the invoice store."""
    from invoiceiq.risk.model import fingerprint

    texts = [fingerprint(c.header["vendor_name"], c.header["invoice_number"], c.header["total"], c.lines) for c in history_cases]
    embs = embedder.encode(texts) if texts else []
    with session_scope(pipeline.db_url) as s:
        for c, e in zip(history_cases, embs):
            h = c.header
            s.merge(InvoiceRow(id=c.case_id, filename=f"{c.case_id}.pdf", status="paid", doc_type="invoice",
                               vendor_id=c.vendor_id, vendor_name=h["vendor_name"], invoice_number=h["invoice_number"],
                               invoice_date=h["invoice_date"], total=h["total"], currency=h["currency"], iban=h["iban"],
                               embedding=e))
