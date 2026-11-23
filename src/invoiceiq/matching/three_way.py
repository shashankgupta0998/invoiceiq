"""3-way match: purchase order <-> goods receipt <-> invoice, plus vendor and VAT checks.

Deterministic by design: every exception it raises is reproducible from ERP data and
the extracted invoice, which is what auditors (and the Verifier agent) need.
"""
from __future__ import annotations

from invoiceiq.config import get_settings
from invoiceiq.embeddings import Embedder
from invoiceiq.erp.base import ERPAdapter
from invoiceiq.matching.semantic import match_lines
from invoiceiq.schemas import ExceptionType as E
from invoiceiq.schemas import ExtractedInvoice, LineMatch, MatchResult

VAT_RULES_EXPECTED = {"DE": 19.0}  # buyer is DE: domestic 19 %, intra-EU reverse charge / non-EU 0 %


def expected_rate(vendor_country: str | None) -> float:
    return VAT_RULES_EXPECTED.get(vendor_country or "", 0.0)


def three_way_match(inv: ExtractedInvoice, erp: ERPAdapter, embedder: Embedder | None) -> MatchResult:
    s = get_settings()
    tol = s.price_tolerance_pct / 100
    res = MatchResult(po_found=False, vendor_found=False)

    vendor, score, method = erp.find_vendor(inv.get("vendor_name"), inv.get("vendor_vat_id"))
    vat = inv.get("vendor_vat_id")
    if vendor and method == "vat":
        res.vendor_found = True
    elif vendor and method == "name" and not vat and not vendor.vat_id and score >= 0.97:
        res.vendor_found = True  # only suppliers without a VAT ID on file (non-EU) may match by name
        res.details.append(f"Vendor matched by name only (similarity {score:.2f}).")
    if not res.vendor_found:
        res.exceptions.append(E.UNKNOWN_VENDOR)
        hint = f" Closest master record: '{vendor.name}' ({vendor.vendor_id}, similarity {score:.2f})." if vendor else ""
        res.details.append(f"Vendor '{inv.get('vendor_name')}' / VAT {vat} not in vendor master.{hint}")
    else:
        res.vendor_id = vendor.vendor_id
        iban = inv.get("iban")
        if iban and iban != vendor.iban:
            res.exceptions.append(E.BANK_CHANGE)
            res.details.append(f"Invoice IBAN {iban} differs from vendor master IBAN {vendor.iban}.")

    po = erp.get_po(inv.get("po_number")) if inv.get("po_number") else None
    if po is None:
        res.exceptions.append(E.NO_PO)
        res.details.append(f"PO '{inv.get('po_number')}' not found in ERP.")
        return _dedupe(res)
    res.po_found = True
    if not res.vendor_found or po.vendor_id != res.vendor_id:
        # a PO of another supplier proves nothing about this invoice: stop before line-level checks
        if E.UNKNOWN_VENDOR not in res.exceptions:
            res.exceptions.append(E.UNKNOWN_VENDOR)
        res.details.append(f"PO {po.po_number} belongs to vendor {po.vendor_id}, not to the invoicing party.")
        return _dedupe(res)

    received: dict[int, float] = {}
    for gr in erp.get_receipts(po.po_number):
        for gl in gr.lines:
            received[gl.po_line_no] = received.get(gl.po_line_no, 0.0) + gl.qty_received

    inv_lines = [l.model_dump() for l in inv.lines]
    po_lines = [l.model_dump() for l in po.lines]
    for i, j, sim in match_lines(inv_lines, po_lines, embedder):
        il = inv.lines[i]
        if j is None:
            res.line_matches.append(LineMatch(invoice_line=i, po_line_no=None, similarity=sim,
                                              issues=["no matching PO line"]))
            res.exceptions.append(E.UNMATCHED_LINE)
            res.details.append(f"Invoice line {i + 1} '{il.description}' has no matching PO line.")
            continue
        pl = po.lines[j]
        rq = received.get(pl.line_no, 0.0)
        lm = LineMatch(invoice_line=i, po_line_no=pl.line_no, similarity=round(sim, 3), po_description=pl.description,
                       po_qty=pl.qty, po_unit_price=pl.unit_price, received_qty=rq)
        if pl.unit_price and (il.unit_price - pl.unit_price) / pl.unit_price > tol:
            lm.issues.append("price above PO")
            res.exceptions.append(E.PRICE_MISMATCH)
            res.details.append(f"Line {i + 1}: unit price {il.unit_price:.2f} vs PO {pl.unit_price:.2f} "
                               f"(+{100 * (il.unit_price / pl.unit_price - 1):.1f}%, tolerance {s.price_tolerance_pct}%).")
        if il.qty > rq + 1e-9:
            if rq < pl.qty and il.qty <= pl.qty + 1e-9:
                lm.issues.append("billed for goods not yet received")
                res.exceptions.append(E.PARTIAL_DELIVERY)
                res.details.append(f"Line {i + 1}: invoiced qty {il.qty:g}, ordered {pl.qty:g}, received only {rq:g}.")
            else:
                lm.issues.append("qty above received")
                res.exceptions.append(E.QTY_MISMATCH)
                res.details.append(f"Line {i + 1}: invoiced qty {il.qty:g} exceeds received {rq:g} (ordered {pl.qty:g}).")
        res.line_matches.append(lm)

    sub, tax = inv.get("subtotal"), inv.get("tax_amount")
    exp = po.tax_rate if po else expected_rate(vendor.country if vendor else None)
    res.expected_tax_rate = exp
    if sub:
        rate = round(100 * (tax or 0.0) / sub, 2)
        res.invoice_tax_rate = rate
        if abs(rate - exp) > 0.5:
            res.exceptions.append(E.TAX_MISMATCH)
            res.details.append(f"Invoice VAT rate {rate:.1f}% but {exp:.0f}% expected for this supplier "
                               f"({'domestic DE' if exp else 'reverse charge / non-EU'}).")
    return _dedupe(res)


def _dedupe(res: MatchResult) -> MatchResult:
    seen, ex = set(), []
    for e in res.exceptions:
        if e not in seen:
            seen.add(e)
            ex.append(e)
    res.exceptions = ex
    return res
