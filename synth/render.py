"""Render synthetic documents to text-layer PDFs with three different vendor layouts.

Layouts differ in label wording, field placement, number format (1,234.56 / 1234.56 /
1.234,56) and date format, so extraction is not a fixed-template lookup.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from synth.generator import BUYER, InvoiceCase

TEMPLATES = [
    {"inv_no": "Invoice No.:", "date": "Invoice Date:", "po": "PO Number:", "vat": "VAT ID:", "iban": "IBAN:",
     "cols": ["Description", "Qty", "Unit Price", "Amount"], "sub": "Subtotal", "tax": "VAT {r}%",
     "total": "Total Due", "cur": "Currency:", "num": "en", "date_fmt": "iso"},
    {"inv_no": "Invoice #", "date": "Date", "po": "Your Order Ref", "vat": "Tax ID", "iban": "Bank account (IBAN)",
     "cols": ["Item", "Quantity", "Price", "Line Total"], "sub": "Net amount", "tax": "Tax ({r}%)",
     "total": "Amount payable", "cur": "Currency", "num": "plain", "date_fmt": "slash"},
    {"inv_no": "Document number", "date": "Issue date", "po": "Purchase order", "vat": "VAT reg. no.", "iban": "IBAN",
     "cols": ["Article", "Units", "Rate", "Total"], "sub": "Total excl. VAT", "tax": "VAT amount {r}%",
     "total": "Total incl. VAT", "cur": "Currency", "num": "eu", "date_fmt": "dot"},
]
TITLES = {"invoice": "INVOICE", "credit_note": "CREDIT NOTE", "purchase_order": "PURCHASE ORDER",
          "receipt": "RECEIPT"}


def fmt_num(x: float, style: str) -> str:
    if style == "en":
        return f"{x:,.2f}"
    if style == "plain":
        return f"{x:.2f}"
    s = f"{x:,.2f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_qty(q: float) -> str:
    return str(int(q)) if float(q).is_integer() else f"{q:g}"


def fmt_date(iso: str, style: str) -> str:
    d = date.fromisoformat(iso)
    return {"iso": d.isoformat(), "slash": d.strftime("%d/%m/%Y"), "dot": d.strftime("%d.%m.%Y")}[style]


def render_pdf(case: InvoiceCase, path: Path) -> Path:
    t = TEMPLATES[case.template % len(TEMPLATES)]
    h = case.header
    sign = -1 if case.doc_type == "credit_note" else 1
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=A4)
    W, H = A4
    y = H - 60

    def text(x, yy, s, size=9, bold=False):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x, yy, s)

    def rtext(x, yy, s, size=9, bold=False):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawRightString(x, yy, s)

    vendor_x, meta_x = (40, 340) if case.template != 1 else (340, 40)
    text(vendor_x, y, h["vendor_name"], 12, True)
    addr = case.vendor_address.split(", ")
    for i, part in enumerate(addr[:3]):
        text(vendor_x, y - 14 - 11 * i, part)
    text(vendor_x, y - 52, f"{t['vat']} {h['vendor_vat_id']}" if h.get("vendor_vat_id") else "")
    text(vendor_x, y - 63, h.get("vendor_email", ""))

    title = TITLES.get(case.doc_type, "INVOICE")
    text(meta_x, y, title, 16, True)
    if case.doc_type == "purchase_order":
        meta = [("PO Number:", h["po_number"] or ""), ("Order date:", fmt_date(h["invoice_date"], t["date_fmt"]))]
    elif case.doc_type == "receipt":
        meta = [("Receipt no.", h["invoice_number"]), ("Date", fmt_date(h["invoice_date"], t["date_fmt"])),
                ("Payment", "Card - PAID")]
    else:
        meta = [(t["inv_no"], h["invoice_number"]), (t["date"], fmt_date(h["invoice_date"], t["date_fmt"]))]
        if h.get("po_number"):
            meta.append((t["po"], h["po_number"]))
        meta.append((t["cur"], h["currency"]))
    for i, (k, v) in enumerate(meta):
        text(meta_x, y - 22 - 13 * i, k, 9, True)
        text(meta_x + 105, y - 22 - 13 * i, str(v))

    y -= 110
    text(40, y, "Bill to:" if case.doc_type != "purchase_order" else "Buyer:", 9, True)
    text(40, y - 12, BUYER["name"])
    text(40, y - 23, BUYER["address"])
    text(40, y - 34, f"VAT: {BUYER['vat_id']}")

    y -= 70
    cols_x = [40, 330, 420, 540]
    for i, col in enumerate(t["cols"]):
        (text if i == 0 else rtext)(cols_x[i] if i == 0 else cols_x[i] + (0 if i == 3 else 30), y, col, 9, True)
    c.line(40, y - 4, 555, y - 4)
    y -= 18
    for ln in case.lines:
        text(cols_x[0], y, ln["description"][:58])
        rtext(cols_x[1] + 30, y, fmt_qty(ln["qty"]))
        rtext(cols_x[2] + 30, y, fmt_num(ln["unit_price"], t["num"]))
        rtext(cols_x[3], y, fmt_num(sign * ln["amount"], t["num"]))
        y -= 14
    c.line(330, y + 4, 555, y + 4)
    y -= 10
    totals = [(t["sub"], sign * h["subtotal"]), (t["tax"].format(r=fmt_qty(h["tax_rate"])), sign * h["tax_amount"]),
              (t["total"], sign * h["total"])]
    for k, v in totals:
        text(330, y, k, 9, k == t["total"])
        rtext(540, y, f"{h['currency']} {fmt_num(v, t['num'])}", 9, k == t["total"])
        y -= 14

    y -= 20
    for note in case.notes:
        text(40, y, note[:110], 8)
        y -= 11
    if case.doc_type in ("invoice", "credit_note"):
        y -= 10
        text(40, y, "Payment details", 9, True)
        text(40, y - 12, f"{t['iban']} {h['iban']}")
        text(40, y - 24, f"Due date: {fmt_date(h['due_date'], t['date_fmt'])}")
    if case.doc_type == "receipt":
        text(40, y - 12, "Thank you for your purchase!")
    c.showPage()
    c.save()
    return path
