"""Turn a synthetic world into risk-model rows (features computed exactly as at serve time).

Cases are replayed in arrival order against an in-memory history seeded with the
already-paid invoices, so duplicate features only see the past.
"""
from __future__ import annotations

from datetime import date

from invoiceiq.embeddings import Embedder
from invoiceiq.risk.model import HistRecord, InMemoryHistory, compute_features, duplicate_of, fingerprint
from invoiceiq.schemas import Vendor
from synth.generator import FRAUD_TYPES, World


def vendor_objs(world: World) -> dict[str, Vendor]:
    return {v["vendor_id"]: Vendor(vendor_id=v["vendor_id"], name=v["name"], country=v["country"], vat_id=v["vat_id"],
                                   iban=v["iban"], lei=v.get("lei"), email=v["email"], created=date.fromisoformat(v["created"]))
            for v in world.vendors}


def build_rows(world: World, embedder: Embedder):
    vendors = vendor_objs(world)
    hist = InMemoryHistory()
    texts = [fingerprint(c.header["vendor_name"], c.header["invoice_number"], c.header["total"], c.lines) for c in world.history]
    for c, e in zip(world.history, embedder.encode(texts)):
        hist.add(HistRecord(c.case_id, c.vendor_id, c.header["vendor_name"], c.header["invoice_number"],
                            c.header["invoice_date"], c.header["total"], c.header["iban"], e))
    rows, labels, meta = [], [], []
    for c in world.cases:
        v = vendors.get(c.vendor_id) if c.vendor_id else None
        h = c.header
        notes = " ".join(c.notes)
        feats, emb, near = compute_features(h, c.lines, v, h.get("vendor_vat_id") in world.valid_vat_ids, hist, embedder, notes)
        rows.append(feats)
        labels.append(int(bool(set(c.injected) & FRAUD_TYPES)))
        meta.append({"case_id": c.case_id, "injected": c.injected, "near": near.invoice_id if near else None,
                     "duplicate_of": c.duplicate_of, "dup_rule": duplicate_of(near, v, feats, h["total"]),
                     "dup_rule_no_gap": duplicate_of(near, v, feats, h["total"], max_days=1e9), "scenario": c.scenario})
        hist.add(HistRecord(c.case_id, c.vendor_id, h["vendor_name"], h["invoice_number"], h["invoice_date"], h["total"], h["iban"], emb))
    return rows, labels, meta
