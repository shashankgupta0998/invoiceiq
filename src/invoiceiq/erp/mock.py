"""SQL-backed mock ERP (same DB as the app; Postgres in compose, SQLite in tests)."""
from __future__ import annotations

import difflib
import re
from datetime import date

from sqlalchemy import select

from invoiceiq.db.models import ERPPurchaseInvoice, GRLineRow, GRRow, POLineRow, PORow, VendorRow
from invoiceiq.db.session import session_scope
from invoiceiq.schemas import GoodsReceipt, GRLine, POLine, PurchaseOrder, Vendor


def _norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _vendor(r: VendorRow) -> Vendor:
    return Vendor(vendor_id=r.vendor_id, name=r.name, country=r.country, vat_id=r.vat_id, iban=r.iban,
                  lei=r.lei, email=r.email, created=r.created)


def _po(r: PORow) -> PurchaseOrder:
    return PurchaseOrder(po_number=r.po_number, vendor_id=r.vendor_id, order_date=r.order_date, currency=r.currency,
                         tax_rate=r.tax_rate, lines=[POLine(line_no=l.line_no, sku=l.sku, description=l.description,
                                                            qty=l.qty, unit_price=l.unit_price, gl_account=l.gl_account)
                                                     for l in r.lines])


class MockERP:
    def __init__(self, db_url: str | None = None):
        self.db_url = db_url

    def get_vendor(self, vendor_id: str) -> Vendor | None:
        with session_scope(self.db_url) as s:
            r = s.get(VendorRow, vendor_id)
            return _vendor(r) if r else None

    def find_vendor(self, name: str | None, vat_id: str | None) -> tuple[Vendor | None, float, str]:
        """Exact VAT-ID match first (method "vat"); otherwise fuzzy name match (method "name", score = ratio).

        A near-miss name with no VAT match is *not* treated as the vendor: look-alike
        names are a classic fake-vendor pattern, so the caller gets the score to reason with.
        """
        with session_scope(self.db_url) as s:
            if vat_id:
                r = s.scalars(select(VendorRow).where(VendorRow.vat_id == vat_id.replace(" ", "").upper())).first()
                if r:
                    return _vendor(r), 1.0, "vat"
            rows = s.scalars(select(VendorRow)).all()
            if not name or not rows:
                return None, 0.0, "none"
            n = _norm(name)
            best = max(rows, key=lambda r: difflib.SequenceMatcher(None, n, _norm(r.name)).ratio())
            return _vendor(best), difflib.SequenceMatcher(None, n, _norm(best.name)).ratio(), "name"

    def get_po(self, po_number: str) -> PurchaseOrder | None:
        with session_scope(self.db_url) as s:
            r = s.get(PORow, po_number)
            return _po(r) if r else None

    def get_receipts(self, po_number: str) -> list[GoodsReceipt]:
        with session_scope(self.db_url) as s:
            rows = s.scalars(select(GRRow).where(GRRow.po_number == po_number)).all()
            return [GoodsReceipt(gr_number=r.gr_number, po_number=r.po_number, received_date=r.received_date,
                                 lines=[GRLine(po_line_no=l.po_line_no, qty_received=l.qty_received) for l in r.lines])
                    for r in rows]

    def open_pos_for_vendor(self, vendor_id: str) -> list[PurchaseOrder]:
        with session_scope(self.db_url) as s:
            rows = s.scalars(select(PORow).where(PORow.vendor_id == vendor_id, PORow.status == "open")).all()
            return [_po(r) for r in rows]

    def post_purchase_invoice(self, invoice_id: str, payload: dict, approved_by: str) -> str:
        with session_scope(self.db_url) as s:
            row = ERPPurchaseInvoice(invoice_id=invoice_id, vendor_id=payload.get("vendor_id"),
                                     po_number=payload.get("po_number"), invoice_number=payload["invoice_number"],
                                     total=payload["total"], currency=payload["currency"],
                                     gl_lines=payload["gl_lines"], approved_by=approved_by)
            s.add(row)
            if payload.get("po_number") and payload.get("close_po"):
                po = s.get(PORow, payload["po_number"])
                if po:
                    po.status = "invoiced"
            s.flush()
            return f"PINV-{row.id:06d}"

    # ------------------------------------------------------------------ seeding
    def seed(self, vendors: list[dict], pos: list[dict], grs: list[dict]) -> None:
        with session_scope(self.db_url) as s:
            for v in vendors:
                s.merge(VendorRow(vendor_id=v["vendor_id"], name=v["name"], country=v["country"], vat_id=v["vat_id"],
                                  iban=v["iban"], lei=v.get("lei"), email=v["email"], address=v.get("address", ""),
                                  created=date.fromisoformat(v["created"])))
            s.flush()
            for p in pos:
                po = PORow(po_number=p["po_number"], vendor_id=p["vendor_id"],
                           order_date=date.fromisoformat(p["order_date"]), currency=p["currency"],
                           tax_rate=p["tax_rate"])
                po.lines = [POLineRow(line_no=l["line_no"], sku=l["sku"], description=l["description"], qty=l["qty"],
                                      unit_price=l["unit_price"], gl_account=l["gl_account"]) for l in p["lines"]]
                s.merge(po)
            s.flush()
            for g in grs:
                gr = GRRow(gr_number=g["gr_number"], po_number=g["po_number"],
                           received_date=date.fromisoformat(g["received_date"]))
                gr.lines = [GRLineRow(po_line_no=l["po_line_no"], qty_received=l["qty_received"]) for l in g["lines"]]
                s.merge(gr)
