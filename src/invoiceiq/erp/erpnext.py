"""ERPNext (Frappe) REST adapter.

Not exercised by the test-suite (needs a running ERPNext). Mapping used:
  Supplier            -> Vendor        (GET /api/resource/Supplier/{name})
  Purchase Order      -> PurchaseOrder (GET /api/resource/Purchase Order/{name}, child table `items`)
  Purchase Receipt    -> GoodsReceipt  (GET /api/resource/Purchase Receipt?filters=[["Purchase Receipt Item","purchase_order","=",po]])
  Purchase Invoice    <- post_purchase_invoice (POST /api/resource/Purchase Invoice, docstatus=0 = draft)
Auth: `Authorization: token <api_key>:<api_secret>` from env (ERPNEXT_API_KEY / ERPNEXT_API_SECRET).
The adapter creates *draft* purchase invoices only; submission and the payment run stay in ERPNext
under its own approval workflow.
"""
from __future__ import annotations

import json
from datetime import date

import httpx

from invoiceiq.schemas import GoodsReceipt, GRLine, POLine, PurchaseOrder, Vendor


class ERPNextAdapter:
    def __init__(self, base_url: str | None, api_key: str | None, api_secret: str | None):
        if not (base_url and api_key and api_secret):
            raise RuntimeError("ERPNext backend needs ERPNEXT_URL, ERPNEXT_API_KEY and ERPNEXT_API_SECRET")
        self.http = httpx.Client(base_url=base_url.rstrip("/"), timeout=20,
                                 headers={"Authorization": f"token {api_key}:{api_secret}"})

    def _get(self, doctype: str, name: str) -> dict | None:
        r = self.http.get(f"/api/resource/{doctype}/{name}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()["data"]

    def _list(self, doctype: str, filters: list, fields: list[str]) -> list[dict]:
        r = self.http.get(f"/api/resource/{doctype}", params={"filters": json.dumps(filters),
                                                              "fields": json.dumps(fields), "limit_page_length": 500})
        r.raise_for_status()
        return r.json()["data"]

    def get_vendor(self, vendor_id: str) -> Vendor | None:
        d = self._get("Supplier", vendor_id)
        if not d:
            return None
        return Vendor(vendor_id=d["name"], name=d.get("supplier_name", d["name"]), country=(d.get("country") or "")[:2],
                      vat_id=d.get("tax_id") or "", iban=d.get("iban") or "", email=d.get("email_id") or "",
                      created=date.fromisoformat(d["creation"][:10]))

    def find_vendor(self, name, vat_id):
        if vat_id:
            rows = self._list("Supplier", [["tax_id", "=", vat_id]], ["name"])
            if rows:
                return self.get_vendor(rows[0]["name"]), 1.0, "vat"
        if name:
            rows = self._list("Supplier", [["supplier_name", "like", f"%{name[:20]}%"]], ["name"])
            if rows:
                return self.get_vendor(rows[0]["name"]), 0.8, "name"
        return None, 0.0, "none"

    def get_po(self, po_number: str) -> PurchaseOrder | None:
        d = self._get("Purchase Order", po_number)
        if not d:
            return None
        taxes = d.get("taxes") or []
        rate = float(taxes[0]["rate"]) if taxes else 0.0
        return PurchaseOrder(po_number=d["name"], vendor_id=d["supplier"], order_date=date.fromisoformat(d["transaction_date"]),
                             currency=d["currency"], tax_rate=rate,
                             lines=[POLine(line_no=i["idx"], sku=i["item_code"], description=i.get("description") or i["item_name"],
                                           qty=float(i["qty"]), unit_price=float(i["rate"]), gl_account=i.get("expense_account") or "")
                                    for i in d["items"]])

    def get_receipts(self, po_number: str) -> list[GoodsReceipt]:
        heads = self._list("Purchase Receipt", [["Purchase Receipt Item", "purchase_order", "=", po_number],
                                                ["docstatus", "=", 1]], ["name"])
        out = []
        for h in heads:
            d = self._get("Purchase Receipt", h["name"])
            out.append(GoodsReceipt(gr_number=d["name"], po_number=po_number, received_date=date.fromisoformat(d["posting_date"]),
                                    lines=[GRLine(po_line_no=i.get("purchase_order_item_idx") or i["idx"], qty_received=float(i["received_qty"]))
                                           for i in d["items"] if i.get("purchase_order") == po_number]))
        return out

    def open_pos_for_vendor(self, vendor_id: str) -> list[PurchaseOrder]:
        rows = self._list("Purchase Order", [["supplier", "=", vendor_id], ["status", "in", ["To Bill", "To Receive and Bill"]]], ["name"])
        return [p for p in (self.get_po(r["name"]) for r in rows) if p]

    def post_purchase_invoice(self, invoice_id: str, payload: dict, approved_by: str) -> str:
        doc = {"doctype": "Purchase Invoice", "supplier": payload.get("vendor_id"), "bill_no": payload["invoice_number"],
               "currency": payload["currency"], "docstatus": 0,
               "remarks": f"InvoiceIQ {invoice_id}; approved by {approved_by}",
               "items": [{"item_name": g["description"][:140], "qty": g["qty"], "rate": g["unit_price"],
                          "expense_account": g["gl_account"], "purchase_order": payload.get("po_number")}
                         for g in payload["gl_lines"]]}
        r = self.http.post("/api/resource/Purchase Invoice", json=doc)
        r.raise_for_status()
        return r.json()["data"]["name"]
