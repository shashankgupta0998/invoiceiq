"""FastAPI app: JSON API + server-rendered review UI (Jinja2 + HTMX).

Run:  uvicorn invoiceiq.api.main:app --reload
"""
from __future__ import annotations

import shutil
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select

from invoiceiq.config import get_settings
from invoiceiq.db.models import AuditEvent, ERPPurchaseInvoice, InvoiceRow
from invoiceiq.db.session import init_db, session_scope
from invoiceiq.schemas import HEADER_FIELDS

app = FastAPI(title="InvoiceIQ", version="0.1.0",
              description="AP automation: AI extracts, matches, scores and drafts; humans approve.")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
QUEUES = {"awaiting_approval": "Exceptions - awaiting approval", "auto_approved": "Straight-through (auto-approved)",
          "approved": "Approved by reviewer", "rejected": "Rejected", "on_hold": "On hold"}


@lru_cache
def pipeline():
    from invoiceiq.pipeline import Pipeline

    return Pipeline(checkpoint_path=get_settings().checkpoint_db)


@app.on_event("startup")
def _startup():
    init_db()


@app.get("/health")
def health():
    s = get_settings()
    return {"status": "ok", "llm_mode": "live" if s.llm_live else "mock", "db": s.database_url.split(":")[0],
            "validation_mode": s.validation_mode, "erp": s.erp_backend}


# ------------------------------------------------------------------ JSON API
@app.post("/api/invoices")
async def api_upload(file: UploadFile = File(...)):
    row_id = _save_and_process(file)
    return api_get(row_id)


@app.get("/api/invoices")
def api_list(status: str | None = None, limit: int = 100):
    with session_scope() as s:
        q = select(InvoiceRow).where(InvoiceRow.status != "paid").order_by(InvoiceRow.created_at.desc()).limit(limit)
        if status:
            q = q.where(InvoiceRow.status == status)
        return [{"id": r.id, "status": r.status, "vendor": r.vendor_name, "invoice_number": r.invoice_number,
                 "total": r.total, "currency": r.currency, "exceptions": (r.gate or {}).get("exceptions", [])}
                for r in s.scalars(q)]


@app.get("/api/invoices/{invoice_id}")
def api_get(invoice_id: str):
    with session_scope() as s:
        r = s.get(InvoiceRow, invoice_id)
        if not r:
            raise HTTPException(404)
        return {"id": r.id, "status": r.status, "extraction": r.extraction, "validation": r.validation, "match": r.match,
                "risk": r.risk, "gate": r.gate, "agent": r.agent, "metrics": r.metrics}


@app.post("/api/invoices/{invoice_id}/decision")
def api_decision(invoice_id: str, decision: str = Form(...), user: str = Form(...), note: str = Form("")):
    if decision not in {"approve", "reject", "hold"}:
        raise HTTPException(400, "decision must be approve|reject|hold")
    if not user.strip():
        raise HTTPException(400, "reviewer name required")
    with session_scope() as s:
        r = s.get(InvoiceRow, invoice_id)
        if not r or r.status != "awaiting_approval":
            raise HTTPException(409, "invoice is not awaiting approval")
    return pipeline().resume(invoice_id, decision, user.strip(), note)


# ------------------------------------------------------------------ UI
@app.get("/", response_class=HTMLResponse)
def ui_queue(request: Request, status: str = "awaiting_approval"):
    with session_scope() as s:
        counts = dict(s.execute(select(InvoiceRow.status, func.count()).group_by(InvoiceRow.status)).all())
        rows = s.scalars(select(InvoiceRow).where(InvoiceRow.status == status).order_by(InvoiceRow.created_at.desc()).limit(300)).all()
        posted = s.scalar(select(func.count()).select_from(ERPPurchaseInvoice))
    return templates.TemplateResponse(request, "queue.html", {"rows": rows, "status": status, "queues": QUEUES,
                                                              "counts": counts, "posted": posted, "settings": get_settings()})


@app.get("/invoices/{invoice_id}", response_class=HTMLResponse)
def ui_detail(request: Request, invoice_id: str):
    with session_scope() as s:
        r = s.get(InvoiceRow, invoice_id)
        if not r:
            raise HTTPException(404)
        events = s.scalars(select(AuditEvent).where(AuditEvent.invoice_id == invoice_id).order_by(AuditEvent.ts)).all()
    return templates.TemplateResponse(request, "detail.html", {"r": r, "events": events, "fields": HEADER_FIELDS})


@app.post("/upload")
async def ui_upload(file: UploadFile = File(...)):
    row_id = _save_and_process(file)
    return RedirectResponse(f"/invoices/{row_id}", status_code=303)


@app.post("/invoices/{invoice_id}/decision", response_class=HTMLResponse)
def ui_decision(request: Request, invoice_id: str, decision: str = Form(...), user: str = Form(...), note: str = Form("")):
    out = api_decision(invoice_id, decision, user, note)
    return HTMLResponse(f"<div class='ok'>Decision recorded: <b>{decision}</b> by {user}. "
                        f"Status: {out['status']}{' · ERP ' + out['erp_ref'] if out.get('erp_ref') else ''}. "
                        f"<a href='/invoices/{invoice_id}'>reload</a></div>")


@app.get("/files/{invoice_id}")
def ui_file(invoice_id: str):
    with session_scope() as s:
        r = s.get(InvoiceRow, invoice_id)
        if not r or not r.file_path or not Path(r.file_path).exists():
            raise HTTPException(404)
        return FileResponse(r.file_path, media_type="application/pdf")


def _save_and_process(file: UploadFile) -> str:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Only text-layer PDFs are supported in this MVP (no OCR engine bundled).")
    s = get_settings()
    row_id = uuid.uuid4().hex[:12]
    dest = s.data_dir / "uploads" / f"{row_id}.pdf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    pipeline().process(dest, invoice_id=row_id, filename=file.filename)
    return row_id
