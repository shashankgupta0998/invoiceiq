"""Confidence gate: straight-through (auto-approve queue) vs exception queue.

Straight-through requires *all* of: document is an invoice, key fields above the calibrated
accept threshold, clean 3-way match, valid VAT ID, no risk alert, amount below the
auto-approval limit (AP policy AP-8). Anything else goes to the exception agents and a human.
"""
from __future__ import annotations

from invoiceiq.config import get_settings
from invoiceiq.schemas import DocType, ExceptionType as E, ExtractedInvoice, GateDecision, MatchResult, RiskResult, ValidationResult

CRITICAL_FIELDS = ["invoice_number", "invoice_date", "total", "iban", "po_number", "vendor_vat_id"]


def decide(ex: ExtractedInvoice, val: ValidationResult, match: MatchResult, risk: RiskResult) -> GateDecision:
    s = get_settings()
    exc: list[E] = list(match.exceptions)
    reasons: list[str] = list(match.details)
    if ex.doc_type != DocType.INVOICE:
        exc.append(E.NOT_AN_INVOICE)
        reasons.append(f"Document classified as {ex.doc_type.value}, not an invoice.")
    low = [f for f in CRITICAL_FIELDS if f in ex.fields and ex.fields[f].needs_review and
           not (f == "vendor_vat_id" and ex.fields[f].value is None and match.vendor_found)]
    if low:
        exc.append(E.LOW_CONFIDENCE)
        reasons.append("Low extraction confidence: " + ", ".join(low))
    if val.vat_valid is False and E.UNKNOWN_VENDOR not in exc:
        exc.append(E.VALIDATION_FAILED)
        reasons.append("Supplier VAT ID not valid in VIES.")
    if risk.duplicate_of:
        exc.append(E.DUPLICATE)
        reasons.append(f"Near-duplicate of invoice {risk.duplicate_of} (similarity {risk.near_duplicate_similarity:.3f}).")
    if risk.fraud_probability >= s.risk_block_threshold and not ({E.DUPLICATE, E.BANK_CHANGE, E.UNKNOWN_VENDOR} & set(exc)):
        exc.append(E.HIGH_RISK)
        reasons.append(f"Risk model score {risk.fraud_probability:.2f} above threshold {s.risk_block_threshold}.")
    if (val.total_eur or 0) > s.auto_approve_max_amount:
        exc.append(E.HIGH_AMOUNT)
        reasons.append(f"Amount EUR {val.total_eur:,.2f} above straight-through limit EUR {s.auto_approve_max_amount:,.0f}.")
    exc = list(dict.fromkeys(exc))
    return GateDecision(route="exception" if exc else "auto_approve", reasons=reasons, exceptions=exc)
