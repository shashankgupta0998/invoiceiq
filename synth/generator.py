"""Synthetic AP world: vendors, POs, goods receipts and invoices with injected exceptions.

The buyer is a German company (DE). VAT logic follows the simplified EU rules in
docs/policies/vat_rules.md: domestic DE suppliers charge 19 %, intra-EU B2B suppliers
invoice under reverse charge (0 %), non-EU suppliers invoice without VAT.

Every invoice case carries ground truth: the header fields, line items, and the set of
exceptions that were injected, so match / fraud / agent evals have labels.
"""
from __future__ import annotations

import random
import string
from dataclasses import dataclass, field
from datetime import date, timedelta

from faker import Faker

from synth.catalog import PRICE_RANGE, catalog

BUYER = {"name": "Nordlicht Maschinenbau GmbH", "country": "DE", "vat_id": "DE811234567",
         "address": "Industriestrasse 12, 70565 Stuttgart, Germany"}

EU = {"DE", "FR", "NL", "IT", "ES", "AT", "BE", "IE"}
COUNTRY_LOCALE = {"DE": "de_DE", "FR": "fr_FR", "NL": "nl_NL", "IT": "it_IT", "ES": "es_ES",
                  "AT": "de_AT", "BE": "nl_BE", "IE": "en_IE", "GB": "en_GB", "US": "en_US"}
DOMESTIC_VAT = {"DE": 19.0, "FR": 20.0, "NL": 21.0, "IT": 22.0, "ES": 21.0, "AT": 20.0,
                "BE": 21.0, "IE": 23.0, "GB": 20.0, "US": 0.0}
CURRENCY = {"GB": "GBP", "US": "USD"}  # everyone else EUR

INJECTIONS = ["price_mismatch", "qty_mismatch", "partial_delivery", "tax_mismatch",
              "duplicate", "bank_change", "unknown_vendor"]
FRAUD_TYPES = {"duplicate", "bank_change", "unknown_vendor"}
# AP policy: when several issues coexist, the primary root cause is the most severe one
SEVERITY = ["unknown_vendor", "bank_change", "duplicate", "partial_delivery", "qty_mismatch", "price_mismatch",
            "tax_mismatch"]


def primary_cause(injected: list[str]) -> str:
    return min(injected, key=SEVERITY.index) if injected else "clean"


def expected_tax_rate(vendor_country: str) -> float:
    if vendor_country == "DE":
        return 19.0
    return 0.0  # intra-EU reverse charge, or non-EU (no VAT charged)


# --- identifiers ----------------------------------------------------------------------
_IBAN_BBAN = {"DE": "n18", "AT": "n16", "BE": "n12", "ES": "n20", "FR": "n23", "IT": "a1n22",
              "NL": "a4n10", "IE": "a4n14", "GB": "a4n14"}


def _bban(rng: random.Random, spec: str) -> str:
    out, i = "", 0
    while i < len(spec):
        kind = spec[i]
        j = i + 1
        while j < len(spec) and spec[j].isdigit():
            j += 1
        n = int(spec[i + 1:j])
        pool = string.digits if kind == "n" else string.ascii_uppercase
        out += "".join(rng.choice(pool) for _ in range(n))
        i = j
    return out


def iban_checksum_ok(iban: str) -> bool:
    s = iban.replace(" ", "").upper()
    if len(s) < 15:
        return False
    s = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in s)
    return int(num) % 97 == 1


def make_iban(rng: random.Random, country: str) -> str:
    if country not in _IBAN_BBAN:
        country = "DE"
    bban = _bban(rng, _IBAN_BBAN[country])
    raw = bban + country + "00"
    num = "".join(str(int(c, 36)) for c in raw)
    check = 98 - int(num) % 97
    return f"{country}{check:02d}{bban}"


def make_vat(rng: random.Random, country: str) -> str:
    d = lambda n: "".join(rng.choice(string.digits) for _ in range(n))  # noqa: E731
    return {
        "DE": lambda: "DE" + d(9), "FR": lambda: "FR" + d(2) + d(9), "NL": lambda: "NL" + d(9) + "B01",
        "IT": lambda: "IT" + d(11), "ES": lambda: "ES" + "B" + d(8), "AT": lambda: "ATU" + d(8),
        "BE": lambda: "BE0" + d(9), "IE": lambda: "IE" + d(7) + "WA", "GB": lambda: "GB" + d(9),
        "US": lambda: "",
    }[country]()


def make_lei(rng: random.Random) -> str:
    return "".join(rng.choice(string.digits + string.ascii_uppercase) for _ in range(18)) + d2(rng)


def d2(rng: random.Random) -> str:
    return f"{rng.randint(10, 99)}"


# --- data classes ---------------------------------------------------------------------
@dataclass
class InvoiceCase:
    case_id: str
    vendor_id: str | None          # true vendor in master (None for fake vendor)
    po_number: str | None
    header: dict                   # ground-truth header fields
    lines: list[dict]              # description, qty, unit_price, amount, gl_account, sku, po_line_no
    injected: list[str]            # injected exception types ([] = clean)
    root_cause: str                # primary label for agent eval ("clean" if none)
    duplicate_of: str | None = None
    template: int = 0
    doc_type: str = "invoice"
    vendor_address: str = ""
    notes: list[str] = field(default_factory=list)
    scenario: str = ""             # e.g. "recurring" = legit repeat of an earlier invoice (hard negative)


@dataclass
class World:
    vendors: list[dict]
    pos: list[dict]
    grs: list[dict]
    history: list[InvoiceCase]     # prior, already-paid invoices (seeded into the invoice store)
    cases: list[InvoiceCase]       # invoices to process
    valid_vat_ids: set[str]
    buyer: dict = field(default_factory=lambda: dict(BUYER))


# --- generator ------------------------------------------------------------------------
class Generator:
    def __init__(self, seed: int = 7, items: list[dict] | None = None):
        self.rng = random.Random(seed)
        self.fake = Faker()
        self.fake.seed_instance(seed)
        self.items = items or catalog()
        self.by_gl: dict[str, list[dict]] = {}
        for it in self.items:
            self.by_gl.setdefault(it["gl_account"], []).append(it)
        self._inv_seq = 1000
        self._po_seq = 4500000

    # vendors -----------------------------------------------------------------------------
    def vendors(self, n: int) -> list[dict]:
        rng = self.rng
        countries = ["DE"] * 8 + ["FR", "NL", "IT", "ES", "AT", "BE", "IE"] * 2 + ["GB", "US"]
        gls = list(self.by_gl)
        out = []
        for i in range(n):
            c = rng.choice(countries)
            f = Faker(COUNTRY_LOCALE[c])
            f.seed_instance(rng.randint(0, 10**9))
            suffix = {"DE": "GmbH", "AT": "GmbH", "FR": "SARL", "NL": "B.V.", "BE": "BV", "IT": "S.r.l.",
                      "ES": "S.L.", "IE": "Ltd", "GB": "Ltd", "US": "Inc."}[c]
            base = f.last_name().replace(" ", "")
            kind = rng.choice(["Solutions", "Supplies", "Systems", "Services", "Industries", "Partners",
                               "Logistik", "Tech", "Consulting", "Trading"])
            name = f"{base} {kind} {suffix}"
            domain = base.lower().encode("ascii", "ignore").decode() or f"vendor{i}"
            out.append({
                "vendor_id": f"V{1000 + i}",
                "name": name,
                "country": c,
                "vat_id": make_vat(rng, c),
                "iban": make_iban(rng, c if c != "US" else "DE"),
                "lei": make_lei(rng) if rng.random() < 0.5 else None,
                "email": f"billing@{domain}-{kind.lower()}.example",
                "address": f.address().replace("\n", ", "),
                "created": (date(2026, 1, 1) - timedelta(days=rng.randint(30, 2500))).isoformat(),
                "gl_focus": rng.sample(gls, 2),
                "inv_format": rng.choice(["INV-{y}-{n:05d}", "{n:06d}", "{cc}-{n}", "RE{y}{n:04d}", "{y}/{n:04d}"]),
            })
        return out

    def _next_inv_no(self, v: dict, d: date) -> str:
        self._inv_seq += self.rng.randint(1, 9)
        return v["inv_format"].format(y=d.year, n=self._inv_seq, cc=v["country"])

    # purchase orders + receipts ----------------------------------------------------------
    def purchase_order(self, v: dict, d: date) -> dict:
        rng = self.rng
        self._po_seq += rng.randint(1, 5)
        n_lines = rng.choice([1, 1, 2, 2, 3, 3, 4, 5])
        gl_pool = v["gl_focus"] + rng.sample(list(self.by_gl), 1)
        chosen: list[dict] = []
        while len(chosen) < n_lines:
            it = rng.choice(self.by_gl[rng.choice(gl_pool)])
            if it not in chosen:
                chosen.append(it)
        lines = []
        for i, it in enumerate(chosen, 1):
            lo, hi = PRICE_RANGE[it["gl_account"]]
            price = round(rng.uniform(lo, hi), 2)
            qty = float(rng.choice([1, 1, 2, 3, 5, 10, 12, 20, 25, 50, 100]) if price < 200 else rng.choice([1, 1, 2, 3, 4, 5]))
            lines.append({"line_no": i, "sku": it["sku"], "description": it["po_description"],
                          "qty": qty, "unit_price": price, "gl_account": it["gl_account"],
                          "_variants": it["invoice_variants"]})
        return {"po_number": f"PO-{self._po_seq}", "vendor_id": v["vendor_id"], "order_date": d.isoformat(),
                "currency": CURRENCY.get(v["country"], "EUR"), "tax_rate": expected_tax_rate(v["country"]),
                "lines": lines}

    def goods_receipt(self, po: dict, d: date, partial: bool = False) -> dict:
        lines = []
        for ln in po["lines"]:
            q = ln["qty"]
            if partial and q >= 2:
                q = float(max(1, int(q * self.rng.uniform(0.3, 0.8))))
            lines.append({"po_line_no": ln["line_no"], "qty_received": q})
        if partial and all(gl["qty_received"] == pl["qty"] for gl, pl in zip(lines, po["lines"])):
            # ensure at least one line is genuinely short: bump its PO qty instead
            po["lines"][0]["qty"] += 2
        return {"gr_number": f"GR-{po['po_number'][3:]}", "po_number": po["po_number"],
                "received_date": d.isoformat(), "lines": lines}

    # invoices -------------------------------------------------------------------------------
    def invoice_from(self, case_id: str, v: dict, po: dict, gr: dict, d: date,
                     injected: list[str], template: int) -> InvoiceCase:
        rng = self.rng
        tax_rate = expected_tax_rate(v["country"])
        recv = {g["po_line_no"]: g["qty_received"] for g in gr["lines"]}
        lines = []
        for pl in po["lines"]:
            qty = recv[pl["line_no"]]
            lines.append({"description": rng.choice(pl["_variants"]), "qty": qty, "unit_price": pl["unit_price"],
                          "gl_account": pl["gl_account"], "sku": pl["sku"], "po_line_no": pl["line_no"]})
        notes = []
        target = rng.randrange(len(lines))
        if "price_mismatch" in injected:
            lines[target]["unit_price"] = round(lines[target]["unit_price"] * rng.uniform(1.05, 1.18), 2)
        if "qty_mismatch" in injected:
            lines[target]["qty"] = lines[target]["qty"] + rng.choice([1, 2, 5])
        if "partial_delivery" in injected:
            # vendor bills the full ordered quantity although only part was received
            for ln, pl in zip(lines, po["lines"]):
                ln["qty"] = pl["qty"]
        if "tax_mismatch" in injected:
            tax_rate = rng.choice([7.0, 16.0]) if v["country"] == "DE" else DOMESTIC_VAT.get(v["country"], 20.0) or 20.0
        for ln in lines:
            ln["amount"] = round(ln["qty"] * ln["unit_price"], 2)
        subtotal = round(sum(ln["amount"] for ln in lines), 2)
        tax = round(subtotal * tax_rate / 100, 2)
        iban = v["iban"]
        if "bank_change" in injected:
            iban = make_iban(rng, rng.choice(["GB", "IE", "NL", "DE"]))
            notes.append("Please note our new bank details below. Kindly update your records.")
        if tax_rate == 0 and v["country"] in EU and v["country"] != "DE":
            notes.append("Reverse charge: VAT to be accounted for by the recipient (Art. 196 VAT Directive).")
        header = {
            "invoice_number": self._next_inv_no(v, d), "invoice_date": d.isoformat(),
            "due_date": (d + timedelta(days=30)).isoformat(), "vendor_name": v["name"],
            "vendor_vat_id": v["vat_id"], "iban": iban, "po_number": po["po_number"],
            "currency": po["currency"], "subtotal": subtotal, "tax_rate": tax_rate,
            "tax_amount": tax, "total": round(subtotal + tax, 2), "vendor_email": v["email"],
        }
        root = primary_cause(injected)
        return InvoiceCase(case_id, v["vendor_id"], po["po_number"], header, lines, list(injected), root,
                           template=template, vendor_address=v["address"], notes=notes)

    def recurring(self, case_id: str, v: dict, prior: InvoiceCase, d: date, template: int, pos: list, grs: list) -> InvoiceCase:
        """Legit repeat order: same goods, same prices, same wording as an earlier invoice, new PO, weeks later."""
        rng = self.rng
        self._po_seq += rng.randint(1, 5)
        by_sku = {it["sku"]: it for it in self.items}
        po = {"po_number": f"PO-{self._po_seq}", "vendor_id": v["vendor_id"],
              "order_date": (d - timedelta(days=rng.randint(10, 20))).isoformat(),
              "currency": CURRENCY.get(v["country"], "EUR"), "tax_rate": expected_tax_rate(v["country"]),
              "lines": [{"line_no": i, "sku": l["sku"], "description": by_sku[l["sku"]]["po_description"], "qty": l["qty"],
                         "unit_price": l["unit_price"], "gl_account": l["gl_account"], "_variants": [l["description"]]}
                        for i, l in enumerate(prior.lines, 1)]}
        gr = self.goods_receipt(po, d - timedelta(days=3))
        pos.append(po)
        grs.append(gr)
        case = self.invoice_from(case_id, v, po, gr, d, [], template)
        case.scenario = "recurring"
        return case

    def near_duplicate(self, case_id: str, orig: InvoiceCase, template: int) -> InvoiceCase:
        rng = self.rng
        h = dict(orig.header)
        n = h["invoice_number"]
        h["invoice_number"] = rng.choice([n + "-A", n.replace("-", ""), n + "1", n.lstrip("RE"), n + " "]).strip()
        if h["invoice_number"] == n:
            h["invoice_number"] = n + "-1"
        d = date.fromisoformat(h["invoice_date"]) + timedelta(days=rng.randint(0, 6))
        h["invoice_date"] = d.isoformat()
        lines = [dict(ln) for ln in orig.lines]
        if rng.random() < 0.4:  # slightly altered amount to dodge exact-match checks
            lines[0]["unit_price"] = round(lines[0]["unit_price"] * rng.uniform(0.99, 1.01), 2)
            lines[0]["amount"] = round(lines[0]["qty"] * lines[0]["unit_price"], 2)
        h["subtotal"] = round(sum(ln["amount"] for ln in lines), 2)
        h["tax_amount"] = round(h["subtotal"] * h["tax_rate"] / 100, 2)
        h["total"] = round(h["subtotal"] + h["tax_amount"], 2)
        return InvoiceCase(case_id, orig.vendor_id, orig.po_number, h, lines, ["duplicate"], "duplicate",
                           duplicate_of=orig.case_id, template=template, vendor_address=orig.vendor_address,
                           notes=list(orig.notes))

    def fake_vendor_invoice(self, case_id: str, real: dict, d: date, template: int) -> InvoiceCase:
        rng = self.rng
        name = real["name"]
        tweak = rng.choice(["swap", "dot", "suffix"])
        if tweak == "swap" and len(name) > 5:
            i = rng.randrange(1, 4)
            name = name[:i] + name[i + 1] + name[i] + name[i + 2:]
        elif tweak == "dot":
            name = name.replace(" ", "  ", 1).replace("  ", " ") + "."
        else:
            name = name.split(" ")[0] + " Group " + name.split(" ")[-1]
        country = real["country"]
        items = rng.sample(self.items, rng.randint(1, 3))
        lines = []
        for it in items:
            lo, hi = PRICE_RANGE[it["gl_account"]]
            p = round(rng.uniform(lo, hi) * 1.3, 2)
            q = float(rng.choice([1, 2, 5, 10]))
            lines.append({"description": rng.choice(it["invoice_variants"]), "qty": q, "unit_price": p,
                          "amount": round(p * q, 2), "gl_account": it["gl_account"], "sku": it["sku"],
                          "po_line_no": None})
        tax_rate = expected_tax_rate(country)
        sub = round(sum(ln["amount"] for ln in lines), 2)
        tax = round(sub * tax_rate / 100, 2)
        header = {"invoice_number": f"{rng.randint(100, 9999)}", "invoice_date": d.isoformat(),
                  "due_date": (d + timedelta(days=7)).isoformat(), "vendor_name": name,
                  "vendor_vat_id": make_vat(rng, country), "iban": make_iban(rng, rng.choice(["GB", "NL", "IE"])),
                  "po_number": f"PO-{self._po_seq + rng.randint(50, 900)}" if rng.random() < 0.6 else None,
                  "currency": CURRENCY.get(country, "EUR"), "subtotal": sub, "tax_rate": tax_rate,
                  "tax_amount": tax, "total": round(sub + tax, 2), "vendor_email": f"accounts@{rng.choice(['mail', 'billing', 'pay'])}-{real['vendor_id'].lower()}.example"}
        return InvoiceCase(case_id, None, header["po_number"], header, lines, ["unknown_vendor"], "unknown_vendor",
                           template=template, vendor_address=real["address"],
                           notes=["Payment urgently required within 7 days."])

    # world ----------------------------------------------------------------------------------
    def world(self, n_vendors: int = 40, n_history: int = 200, n_cases: int = 300,
              exception_rate: float = 0.45, start: date = date(2026, 3, 1), recurring_rate: float = 0.15) -> World:
        rng = self.rng
        vendors = self.vendors(n_vendors)
        pos, grs, history, cases = [], [], [], []

        def new_po(v, d, partial=False):
            po = self.purchase_order(v, d)
            gr = self.goods_receipt(po, d + timedelta(days=rng.randint(2, 10)), partial=partial)
            pos.append(po)
            grs.append(gr)
            return po, gr

        for i in range(n_history):
            v = rng.choice(vendors)
            d = start - timedelta(days=rng.randint(5, 360))
            po, gr = new_po(v, d - timedelta(days=15))
            history.append(self.invoice_from(f"H{i:04d}", v, po, gr, d, [], rng.randrange(3)))

        for i in range(n_cases):
            cid = f"C{i:04d}"
            d = start + timedelta(days=i // 4)
            t = rng.randrange(3)
            v = rng.choice(vendors)
            injected: list[str] = []
            if rng.random() < exception_rate:
                injected = [rng.choice(INJECTIONS)]
                # a few compound cases (more realistic, harder for root-cause attribution)
                if rng.random() < 0.12 and injected[0] in {"price_mismatch", "qty_mismatch"}:
                    injected.append(rng.choice(["tax_mismatch", "bank_change"]))
            kind = injected[0] if injected else "clean"
            if kind == "duplicate":
                pool = history + [c for c in cases if not c.injected]
                cases.append(self.near_duplicate(cid, rng.choice(pool), t))
                continue
            if kind == "unknown_vendor":
                cases.append(self.fake_vendor_invoice(cid, v, d, t))
                continue
            prior = [h for h in history + cases if h.vendor_id == v["vendor_id"] and not h.injected and h.po_number
                     and (d - date.fromisoformat(h.header["invoice_date"])).days >= 25]
            if kind == "clean" and prior and rng.random() < recurring_rate:
                cases.append(self.recurring(cid, v, rng.choice(prior), d, t, pos, grs))
                continue
            po, gr = new_po(v, d - timedelta(days=rng.randint(10, 30)), partial=(kind == "partial_delivery"))
            cases.append(self.invoice_from(cid, v, po, gr, d, injected, t))

        for po in pos:
            for ln in po["lines"]:
                ln.pop("_variants", None)
        valid = {v["vat_id"] for v in vendors if v["vat_id"]}
        return World(vendors, pos, grs, history, cases, valid)

    # non-invoice documents for the doc-type classifier eval --------------------------------
    def other_document(self, kind: str, v: dict) -> InvoiceCase:
        rng = self.rng
        d = date(2026, 3, 1) + timedelta(days=rng.randint(0, 90))
        po = self.purchase_order(v, d)
        gr = self.goods_receipt(po, d)
        case = self.invoice_from(f"D-{kind}-{rng.randint(0, 10**6)}", v, po, gr, d, [], rng.randrange(3))
        case.doc_type = kind
        if kind == "credit_note":
            case.notes = [f"Credit for returned goods against invoice {case.header['invoice_number']}."]
        for ln in po["lines"]:
            ln.pop("_variants", None)
        return case
