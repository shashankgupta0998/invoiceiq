"""ERP adapter interface. The pipeline only talks to this protocol.

Implementations: `MockERP` (SQL tables seeded by the synthetic generator) and
`ERPNextAdapter` (Frappe REST). Write operations only *book* an approved purchase invoice;
no adapter method can release a payment.
"""
from __future__ import annotations

from typing import Protocol

from invoiceiq.schemas import GoodsReceipt, PurchaseOrder, Vendor


class ERPAdapter(Protocol):
    def get_vendor(self, vendor_id: str) -> Vendor | None: ...
    def find_vendor(self, name: str | None, vat_id: str | None) -> tuple[Vendor | None, float, str]: ...
    def get_po(self, po_number: str) -> PurchaseOrder | None: ...
    def get_receipts(self, po_number: str) -> list[GoodsReceipt]: ...
    def open_pos_for_vendor(self, vendor_id: str) -> list[PurchaseOrder]: ...
    def post_purchase_invoice(self, invoice_id: str, payload: dict, approved_by: str) -> str: ...


def get_erp() -> ERPAdapter:
    from invoiceiq.config import get_settings

    s = get_settings()
    if s.erp_backend == "erpnext":
        from invoiceiq.erp.erpnext import ERPNextAdapter

        return ERPNextAdapter(s.erpnext_url, s.erpnext_api_key, s.erpnext_api_secret)
    from invoiceiq.erp.mock import MockERP

    return MockERP()
