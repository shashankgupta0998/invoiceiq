"""SQLAlchemy models: invoice store + audit log + policy RAG chunks + the mock ERP tables.

The `Embedding` column type is pgvector `vector(384)` on Postgres and JSON elsewhere
(SQLite for tests), so the same code runs in both places.
"""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
from sqlalchemy import JSON, Date, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from invoiceiq.embeddings import DIM


class Embedding(TypeDecorator):
    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import Vector

            return dialect.type_descriptor(Vector(DIM))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float32)
        return arr if dialect.name == "postgresql" else arr.tolist()

    def process_result_value(self, value, dialect):
        return None if value is None else np.asarray(value, dtype=np.float32)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------- mock ERP master data
class VendorRow(Base):
    __tablename__ = "erp_vendors"
    vendor_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), index=True)
    country: Mapped[str] = mapped_column(String(2))
    vat_id: Mapped[str] = mapped_column(String(32), index=True)
    iban: Mapped[str] = mapped_column(String(40))
    lei: Mapped[str | None] = mapped_column(String(20), nullable=True)
    email: Mapped[str] = mapped_column(String(200))
    address: Mapped[str] = mapped_column(String(300), default="")
    created: Mapped[date] = mapped_column(Date)


class PORow(Base):
    __tablename__ = "erp_purchase_orders"
    po_number: Mapped[str] = mapped_column(String(30), primary_key=True)
    vendor_id: Mapped[str] = mapped_column(ForeignKey("erp_vendors.vendor_id"), index=True)
    order_date: Mapped[date] = mapped_column(Date)
    currency: Mapped[str] = mapped_column(String(3))
    tax_rate: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(20), default="open")
    lines: Mapped[list["POLineRow"]] = relationship(back_populates="po", cascade="all, delete-orphan",
                                                    order_by="POLineRow.line_no")


class POLineRow(Base):
    __tablename__ = "erp_po_lines"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    po_number: Mapped[str] = mapped_column(ForeignKey("erp_purchase_orders.po_number"), index=True)
    line_no: Mapped[int] = mapped_column(Integer)
    sku: Mapped[str] = mapped_column(String(30))
    description: Mapped[str] = mapped_column(String(300))
    qty: Mapped[float] = mapped_column(Float)
    unit_price: Mapped[float] = mapped_column(Float)
    gl_account: Mapped[str] = mapped_column(String(10))
    po: Mapped[PORow] = relationship(back_populates="lines")


class GRRow(Base):
    __tablename__ = "erp_goods_receipts"
    gr_number: Mapped[str] = mapped_column(String(30), primary_key=True)
    po_number: Mapped[str] = mapped_column(ForeignKey("erp_purchase_orders.po_number"), index=True)
    received_date: Mapped[date] = mapped_column(Date)
    lines: Mapped[list["GRLineRow"]] = relationship(back_populates="gr", cascade="all, delete-orphan")


class GRLineRow(Base):
    __tablename__ = "erp_gr_lines"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    gr_number: Mapped[str] = mapped_column(ForeignKey("erp_goods_receipts.gr_number"), index=True)
    po_line_no: Mapped[int] = mapped_column(Integer)
    qty_received: Mapped[float] = mapped_column(Float)
    gr: Mapped[GRRow] = relationship(back_populates="lines")


class ERPPurchaseInvoice(Base):
    """What the ERP receives after a human approves: a booked AP document. Not a payment."""
    __tablename__ = "erp_purchase_invoices"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    invoice_id: Mapped[str] = mapped_column(String(40), index=True)
    vendor_id: Mapped[str | None] = mapped_column(String(20), nullable=True)
    po_number: Mapped[str | None] = mapped_column(String(30), nullable=True)
    invoice_number: Mapped[str] = mapped_column(String(60))
    total: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(3))
    gl_lines: Mapped[list] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(30), default="approved_for_payment_run")
    approved_by: Mapped[str] = mapped_column(String(100))
    posted_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------- AP workflow
class InvoiceRow(Base):
    __tablename__ = "invoices"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    filename: Mapped[str] = mapped_column(String(300))
    file_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    status: Mapped[str] = mapped_column(String(30), index=True, default="received")
    doc_type: Mapped[str | None] = mapped_column(String(30), nullable=True)
    vendor_id: Mapped[str | None] = mapped_column(String(20), index=True, nullable=True)
    vendor_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    invoice_number: Mapped[str | None] = mapped_column(String(60), index=True, nullable=True)
    invoice_date: Mapped[str | None] = mapped_column(String(10), nullable=True)
    total: Mapped[float | None] = mapped_column(Float, nullable=True)
    currency: Mapped[str | None] = mapped_column(String(3), nullable=True)
    iban: Mapped[str | None] = mapped_column(String(40), nullable=True)
    extraction: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    validation: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    match: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    risk: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    gate: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    agent: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    thread_id: Mapped[str | None] = mapped_column(String(60), nullable=True)
    embedding = mapped_column(Embedding, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    invoice_id: Mapped[str] = mapped_column(String(40), index=True)
    ts: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    actor: Mapped[str] = mapped_column(String(100))
    action: Mapped[str] = mapped_column(String(60))
    detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class PolicyChunk(Base):
    __tablename__ = "policy_chunks"
    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    doc: Mapped[str] = mapped_column(String(100))
    heading: Mapped[str] = mapped_column(String(200))
    text: Mapped[str] = mapped_column(Text)
    embedding = mapped_column(Embedding, nullable=True)
