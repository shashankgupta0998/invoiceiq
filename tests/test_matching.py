"""3-way match on oracle extractions: each injected exception type must be detected."""
import pytest

from invoiceiq.embeddings import get_embedder
from invoiceiq.erp.mock import MockERP
from invoiceiq.matching.semantic import match_lines
from invoiceiq.matching.three_way import three_way_match
from synth.oracle import oracle_extraction

EXPECT = {"price_mismatch": "price_mismatch", "qty_mismatch": "qty_mismatch", "partial_delivery": "partial_delivery",
          "tax_mismatch": "tax_mismatch", "bank_change": "bank_change", "unknown_vendor": "unknown_vendor"}


@pytest.mark.parametrize("kind", list(EXPECT))
def test_injected_exception_detected(seeded, world, kind):
    db, _ = seeded
    cases = [c for c in world.cases if kind in c.injected]
    if not cases:
        pytest.skip(f"no {kind} case in this world")
    for c in cases:
        res = three_way_match(oracle_extraction(c), MockERP(db), get_embedder())
        assert EXPECT[kind] in [e.value for e in res.exceptions], (c.case_id, res.details)


def test_clean_invoices_match_cleanly(seeded, world):
    db, _ = seeded
    for c in [c for c in world.cases if not c.injected][:15]:
        res = three_way_match(oracle_extraction(c), MockERP(db), get_embedder())
        assert res.exceptions == [], (c.case_id, res.details)


def test_semantic_matching_pairs_reworded_lines():
    inv = [{"description": "Notebook computer 14\" 16GB/512GB", "qty": 2, "unit_price": 1200},
           {"description": "Blue biro pens 50pk", "qty": 10, "unit_price": 7.5}]
    po = [{"description": "Ballpoint pens blue, pack of 50", "qty": 10, "unit_price": 7.5},
          {"description": "Laptop 14-inch 16GB RAM 512GB SSD", "qty": 2, "unit_price": 1200}]
    pairs = match_lines(inv, po, get_embedder())
    assert [(i, j) for i, j, _ in pairs] == [(0, 1), (1, 0)]
