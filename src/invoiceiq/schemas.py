"""Domain types shared across the pipeline (pydantic, JSON-serialisable)."""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DocType(str, Enum):
    INVOICE = "invoice"
    CREDIT_NOTE = "credit_note"
    RECEIPT = "receipt"
    PURCHASE_ORDER = "purchase_order"
    OTHER = "other"


class ExceptionType(str, Enum):
    PRICE_MISMATCH = "price_mismatch"
    QTY_MISMATCH = "qty_mismatch"
    PARTIAL_DELIVERY = "partial_delivery"
    TAX_MISMATCH = "tax_mismatch"
    DUPLICATE = "duplicate"
    BANK_CHANGE = "bank_change"
    UNKNOWN_VENDOR = "unknown_vendor"
    NO_PO = "no_po"
    UNMATCHED_LINE = "unmatched_line"
    LOW_CONFIDENCE = "low_confidence"
    VALIDATION_FAILED = "validation_failed"
    HIGH_AMOUNT = "high_amount"
    HIGH_RISK = "high_risk"
    NOT_AN_INVOICE = "not_an_invoice"


# --- master / ERP data -------------------------------------------------------------------
class Vendor(BaseModel):
    vendor_id: str
    name: str
    country: str
    vat_id: str
    iban: str
    lei: str | None = None
    email: str
    created: date


class POLine(BaseModel):
    line_no: int
    sku: str
    description: str
    qty: float
    unit_price: float
    gl_account: str


class PurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    order_date: date
    currency: str
    tax_rate: float  # percent
    lines: list[POLine]


class GRLine(BaseModel):
    po_line_no: int
    qty_received: float


class GoodsReceipt(BaseModel):
    gr_number: str
    po_number: str
    received_date: date
    lines: list[GRLine]


# --- extracted invoice -------------------------------------------------------------------
class FieldValue(BaseModel):
    value: Any = None
    raw_confidence: float = 0.0      # model score
    confidence: float = 0.0          # calibrated P(correct)
    source: str = "layout"           # layout | fallback | vlm | human
    needs_review: bool = False


class LineItem(BaseModel):
    description: str
    qty: float
    unit_price: float
    amount: float
    gl_account: str | None = None
    gl_confidence: float | None = None
    gl_top3: list[tuple[str, float]] = Field(default_factory=list)


HEADER_FIELDS = [
    "invoice_number", "invoice_date", "vendor_name", "vendor_vat_id", "iban",
    "po_number", "currency", "subtotal", "tax_amount", "total",
]
NUMERIC_FIELDS = {"subtotal", "tax_amount", "total"}


class ExtractedInvoice(BaseModel):
    doc_type: DocType = DocType.INVOICE
    doc_type_confidence: float = 0.0
    fields: dict[str, FieldValue] = Field(default_factory=dict)
    lines: list[LineItem] = Field(default_factory=list)
    lines_confidence: float = 0.0
    lines_source: str = "layout"
    extraction_path: list[str] = Field(default_factory=list)  # e.g. ["layout", "fallback:total"]

    def get(self, name: str) -> Any:
        f = self.fields.get(name)
        return None if f is None else f.value


# --- downstream results ------------------------------------------------------------------
class ValidationResult(BaseModel):
    vat_valid: bool | None = None
    vat_name: str | None = None
    lei_found: bool | None = None
    lei_legal_name: str | None = None
    fx_rate_to_eur: float | None = None
    total_eur: float | None = None
    notes: list[str] = Field(default_factory=list)


class LineMatch(BaseModel):
    invoice_line: int
    po_line_no: int | None
    similarity: float
    po_description: str | None = None
    po_qty: float | None = None
    po_unit_price: float | None = None
    received_qty: float | None = None
    issues: list[str] = Field(default_factory=list)


class MatchResult(BaseModel):
    po_found: bool
    vendor_found: bool
    vendor_id: str | None = None
    line_matches: list[LineMatch] = Field(default_factory=list)
    exceptions: list[ExceptionType] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)
    expected_tax_rate: float | None = None
    invoice_tax_rate: float | None = None


class RiskResult(BaseModel):
    fraud_probability: float
    duplicate_of: str | None = None
    near_duplicate_similarity: float = 0.0
    bank_detail_changed: bool = False
    features: dict[str, float] = Field(default_factory=dict)
    top_factors: list[tuple[str, float]] = Field(default_factory=list)


class GateDecision(BaseModel):
    route: str  # "auto_approve" | "exception"
    reasons: list[str] = Field(default_factory=list)
    exceptions: list[ExceptionType] = Field(default_factory=list)


class Claim(BaseModel):
    text: str
    source: str              # dotted path into the evidence bundle, or "policy:<chunk_id>"
    value: Any = None
    verified: bool | None = None


class AgentOutcome(BaseModel):
    root_cause: str
    summary: str
    recommended_action: str
    claims: list[Claim] = Field(default_factory=list)
    policy_citations: list[str] = Field(default_factory=list)
    email_draft: str | None = None
    verifier_passed: bool = False
    verifier_notes: list[str] = Field(default_factory=list)
