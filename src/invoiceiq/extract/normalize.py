"""Field normalisers and validators shared by extraction tiers and evals."""
from __future__ import annotations

import re
from datetime import date, datetime

IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
VAT_RE = re.compile(r"\b(?:DE\d{9}|FR[0-9A-Z]{2}\d{9}|NL\d{9}B\d{2}|IT\d{11}|ES[0-9A-Z]\d{7}[0-9A-Z]|ATU\d{8}|BE[01]\d{9}|IE\d{7}[A-Z]{1,2}|GB\d{9})\b")
PO_RE = re.compile(r"\bPO-\d{5,}\b")
CURRENCIES = {"EUR", "USD", "GBP", "CHF", "RM", "MYR"}


def parse_amount(s) -> float | None:
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    t = str(s)
    for sym in ("EUR", "USD", "GBP", "CHF", "MYR", "RM", "€", "$", "£"):
        t = t.replace(sym, "")
    t = t.strip(" :")
    if re.search(r"[A-Za-z]", t):  # codes like VAT IDs / invoice numbers are not amounts
        return None
    m = re.search(r"-?\d[\d.,]*", t)
    if not m:
        return None
    x = m.group(0).rstrip(".,")
    neg = x.startswith("-")
    x = x.lstrip("-")
    if "," in x and "." in x:
        dec = "," if x.rfind(",") > x.rfind(".") else "."
        x = x.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif "," in x:
        head, _, tail = x.rpartition(",")
        x = (head.replace(",", "") + "." + tail) if len(tail) in (1, 2) else x.replace(",", "")
    elif x.count(".") > 1 or (x.count(".") == 1 and len(x.rpartition(".")[2]) == 3):
        x = x.replace(".", "")
    try:
        v = float(x)
    except ValueError:
        return None
    return -v if neg else v


_DATE_FORMATS = ["%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d.%m.%y", "%d %b %Y", "%d %B %Y",
                 "%b %d, %Y", "%d-%b-%Y", "%d %b %y", "%Y/%m/%d"]


def parse_date(s) -> str | None:
    if s is None:
        return None
    if isinstance(s, date):
        return s.isoformat()
    t = str(s).strip().strip(",.:")
    m = re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}[ -][A-Za-z]{3,9}[ -,]+\d{2,4}|[A-Za-z]{3} \d{1,2}, \d{4}", t)
    if m:
        t = m.group(0)
    for f in _DATE_FORMATS:
        try:
            return datetime.strptime(t, f).date().isoformat()
        except ValueError:
            continue
    return None


def clean_code(s) -> str | None:
    if s is None:
        return None
    t = re.sub(r"\s+", "", str(s)).strip(".,:;").upper()
    return t or None


def iban_ok(s: str | None) -> bool:
    if not s:
        return False
    t = re.sub(r"\s+", "", s).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", t):
        return False
    r = t[4:] + t[:4]
    return int("".join(str(int(c, 36)) for c in r)) % 97 == 1


def norm_text(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def normalize_field(name: str, value):
    if value is None or value == "":
        return None
    if name in {"subtotal", "tax_amount", "total"}:
        v = parse_amount(value)
        return None if v is None else round(abs(v), 2)
    if name in {"invoice_date", "date"}:
        return parse_date(value)
    if name in {"iban", "vendor_vat_id", "po_number", "invoice_number"}:
        return clean_code(value)
    if name == "currency":
        t = clean_code(value)
        if t == "€":
            return "EUR"
        return t if t in CURRENCIES else None
    return re.sub(r"\s+", " ", str(value)).strip(" :,")


def field_valid(name: str, v) -> bool:
    """Cheap syntactic validators; a failing value never auto-accepts."""
    if v is None:
        return False
    if name == "iban":
        return iban_ok(v)
    if name == "vendor_vat_id":
        return bool(VAT_RE.fullmatch(v))
    if name == "po_number":
        return bool(PO_RE.fullmatch(v))
    if name == "currency":
        return v in CURRENCIES
    if name in {"subtotal", "tax_amount", "total"}:
        return isinstance(v, float)
    if name == "invoice_date":
        return isinstance(v, str) and len(v) == 10
    if name == "invoice_number":
        return len(v) >= 3 and any(c.isdigit() for c in v)
    return len(str(v)) >= 2


def values_match(name: str, pred, gold) -> bool:
    """Eval comparator (normalised exact match; amounts to the cent)."""
    if pred is None or gold is None:
        return False
    if name in {"subtotal", "tax_amount", "total"}:
        p, g = parse_amount(pred), parse_amount(gold)
        return p is not None and g is not None and abs(abs(p) - abs(g)) < 0.005
    if name in {"invoice_date", "date"}:
        return parse_date(pred) == parse_date(gold)
    return norm_text(pred) == norm_text(gold)
