from invoiceiq.embeddings import get_embedder
from invoiceiq.risk.model import RiskModel, rule_score
from synth.risk_dataset import build_rows


def test_features_flag_bank_change_and_unknown_vendor(world):
    rows, labels, meta = build_rows(world, get_embedder())
    for r, m in zip(rows, meta):
        if "bank_change" in m["injected"]:
            assert r["bank_changed"] == 1.0
        if "unknown_vendor" in m["injected"]:
            assert r["vendor_known"] == 0.0
        if not m["injected"]:
            assert r["bank_changed"] == 0.0 and r["vendor_known"] == 1.0


def test_duplicates_have_high_near_dup_similarity(world):
    rows, _, meta = build_rows(world, get_embedder())
    dups = [r for r, m in zip(rows, meta) if "duplicate" in m["injected"]]
    assert dups and sum(r["near_dup_same_vendor"] > 0.9 for r in dups) / len(dups) >= 0.8


def test_xgboost_trains_and_explains(world):
    rows, labels, _ = build_rows(world, get_embedder())
    m = RiskModel().fit(rows, labels)
    p = m.predict(rows)
    assert p.shape == (len(rows),)
    assert len(m.contributions(rows[0])) == 4
    assert RiskModel(None).predict(rows[:1])[0] == rule_score(rows[0])
