"""Line-item table parser over the PDF text layer (geometric, model-free).

Finds the header row by column keywords, derives column anchors from the header word
positions, then reads rows until the totals block. Confidence comes from arithmetic:
qty x unit price == amount per row, and sum(amount) == subtotal.
"""
from __future__ import annotations

import re

from invoiceiq.extract.normalize import parse_amount
from invoiceiq.ingest.pdf import Document, Word
from invoiceiq.schemas import LineItem

HEAD = {
    "desc": {"description", "item", "article", "items"},
    "qty": {"qty", "quantity", "units"},
    "price": {"price", "rate", "unit"},
    "amount": {"amount", "total"},
}
# totals-block labels only; a line item may legitimately start with "VAT" or "Tax" ("VAT/tax advice")
STOP = re.compile(r"^(subtotal|net amount|total\b|tax\s*\(\d|vat\s+\d+(\.\d+)?%|vat amount)", re.I)
NUM = re.compile(r"^-?[\d.,]*\d$")


def _header(lines: list[list[Word]]):
    for i, ln in enumerate(lines):
        toks = [w.text.lower().strip(":") for w in ln]
        hits = sum(any(t in HEAD[k] for t in toks) for k in HEAD)
        if hits >= 3 and len(ln) <= 8:
            return i
    return None


def parse_line_items(doc: Document, subtotal: float | None = None) -> tuple[list[LineItem], float]:
    lines = doc.lines()
    h = _header(lines)
    if h is None:
        return [], 0.0
    header = lines[h]
    # numeric columns are right-aligned: anchor on the right edge of the header words
    anchors = {}
    for w in header:
        t = w.text.lower()
        if t in HEAD["qty"]:
            anchors["qty"] = w.x1
        elif t in HEAD["price"] or t == "price":
            anchors["price"] = w.x1
        elif t in HEAD["amount"]:
            anchors["amount"] = w.x1
    # multi-word headers ("Unit Price", "Line Total"): the last word carries the right edge
    if "price" not in anchors:
        for w in header:
            if w.text.lower() == "price":
                anchors["price"] = w.x1
    if len(anchors) < 3:
        return [], 0.0
    qty_left = anchors["qty"] - 60
    items: list[LineItem] = []
    for ln in lines[h + 1:]:
        text = " ".join(w.text for w in ln)
        if STOP.match(text.strip()) or len(items) > 60:
            break
        desc_words = [w for w in ln if w.x1 < qty_left]
        nums = [w for w in ln if w.x0 >= qty_left - 5 and NUM.match(w.text)]
        if not desc_words or len(nums) < 3:
            continue
        cols = {}
        for k, x in anchors.items():
            best = min(nums, key=lambda w: abs(w.x1 - x))
            if abs(best.x1 - x) < 45:
                cols[k] = parse_amount(best.text) if k != "qty" else _qty(best.text)
        if len(cols) < 3 or None in cols.values():
            continue
        items.append(LineItem(description=" ".join(w.text for w in desc_words), qty=cols["qty"],
                              unit_price=cols["price"], amount=abs(cols["amount"])))
    if not items:
        return [], 0.0
    row_ok = sum(abs(it.qty * it.unit_price - it.amount) <= 0.011 + 0.0001 * it.amount for it in items) / len(items)
    sum_ok = 1.0 if subtotal is None else float(abs(sum(i.amount for i in items) - subtotal) < 0.02)
    conf = 0.6 * row_ok + 0.4 * sum_ok
    return items, round(conf, 3)


def _qty(t: str) -> float | None:
    v = parse_amount(t)
    if v is None:
        return None
    # quantities are printed without thousands separators; "1.000" (EU) is ambiguous -> parse_amount handles
    return float(v)
