"""Duplicate / fraud risk scoring.

Engineered features (vendor master, invoice history, bank details, timing, wording)
+ an embedding near-duplicate check, scored by XGBoost. Hard signals (bank-detail change,
unknown vendor, near-duplicate) are also surfaced individually so a reviewer sees *why*.

The history store abstracts "previously received invoices": the DB in the app,
an in-memory list in evals.
"""
from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Protocol

import numpy as np

from invoiceiq.embeddings import Embedder

FEATURES = [
    "log_total", "amount_z", "vendor_known", "vat_valid", "bank_changed", "iban_country_mismatch",
    "same_amount_30d", "inv_no_sim_max", "inv_no_exact_dup", "near_dup_sim", "near_dup_same_vendor",
    "days_to_due", "urgent_language", "po_missing", "round_amount", "vendor_age_days", "n_vendor_history",
    "near_dup_days_gap",
]


@dataclass
class HistRecord:
    invoice_id: str
    vendor_id: str | None
    vendor_name: str
    invoice_number: str
    invoice_date: str
    total: float
    iban: str | None
    embedding: np.ndarray | None = None


class HistoryStore(Protocol):
    def by_vendor(self, vendor_id: str) -> list[HistRecord]: ...
    def nearest(self, emb: np.ndarray, k: int = 3) -> list[tuple[HistRecord, float]]: ...


@dataclass
class InMemoryHistory:
    records: list[HistRecord] = field(default_factory=list)
    _mat: np.ndarray | None = None

    def add(self, r: HistRecord) -> None:
        self.records.append(r)
        self._mat = None

    def by_vendor(self, vendor_id: str) -> list[HistRecord]:
        return [r for r in self.records if r.vendor_id == vendor_id]

    def nearest(self, emb: np.ndarray, k: int = 3) -> list[tuple[HistRecord, float]]:
        recs = [r for r in self.records if r.embedding is not None]
        if not recs:
            return []
        if self._mat is None or len(self._mat) != len(recs):
            self._mat = np.stack([r.embedding for r in recs])
        sims = self._mat @ emb
        idx = np.argsort(-sims)[:k]
        return [(recs[i], float(sims[i])) for i in idx]


def fingerprint(vendor_name: str, invoice_number: str, total: float, lines: list[dict]) -> str:
    """Text used for the embedding near-duplicate check (wording + amounts, not just IDs)."""
    body = "; ".join(f"{l['description']} {l['qty']:g} x {l['unit_price']:.2f}" for l in lines)
    return f"{vendor_name} | total {total:.2f} | {body}"


def _norm_no(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", (s or "").lower()).lstrip("0")


def compute_features(inv: dict, lines: list[dict], vendor, vat_valid: bool | None, history: HistoryStore,
                     embedder: Embedder, notes: str = "") -> tuple[dict[str, float], np.ndarray, HistRecord | None]:
    """inv keys: vendor_name, invoice_number, invoice_date, due_date?, total, iban, po_number."""
    total = float(inv.get("total") or 0.0)
    d = date.fromisoformat(inv["invoice_date"]) if inv.get("invoice_date") else None
    hist = history.by_vendor(vendor.vendor_id) if vendor else []
    totals = [math.log1p(h.total) for h in hist]
    mu, sd = (np.mean(totals), np.std(totals) + 0.25) if len(totals) >= 2 else (math.log1p(total), 1.0)

    same_amt = 0
    inv_no_sim, exact = 0.0, 0.0
    me = _norm_no(inv.get("invoice_number") or "")
    for h in hist:
        if d and h.invoice_date:
            dd = abs((d - date.fromisoformat(h.invoice_date)).days)
            if dd <= 30 and total and abs(h.total - total) / total < 0.01:
                same_amt += 1
        o = _norm_no(h.invoice_number)
        if me and o:
            if me == o:
                exact = 1.0
            inv_no_sim = max(inv_no_sim, difflib.SequenceMatcher(None, me, o).ratio())

    fp = fingerprint(inv.get("vendor_name") or "", inv.get("invoice_number") or "", total, lines)
    emb = embedder.encode_one(fp)
    near = history.nearest(emb, k=3)
    near_sim, near_same, dup_of, gap = 0.0, 0.0, None, 365.0
    for rec, sim in near:
        if sim > near_sim:
            near_sim, dup_of = sim, rec
        if vendor and rec.vendor_id == vendor.vendor_id and sim > near_same:
            near_same = sim
            if d and rec.invoice_date:
                gap = float(abs((d - date.fromisoformat(rec.invoice_date)).days))

    iban = (inv.get("iban") or "").upper()
    due = inv.get("due_date")
    days_to_due = (date.fromisoformat(due) - d).days if (due and d) else 30
    feats = {
        "log_total": math.log1p(total),
        "amount_z": (math.log1p(total) - mu) / sd,
        "vendor_known": 1.0 if vendor else 0.0,
        "vat_valid": 1.0 if vat_valid else 0.0,
        "bank_changed": 1.0 if (vendor and iban and iban != vendor.iban) else 0.0,
        "iban_country_mismatch": 1.0 if (vendor and iban[:2] and iban[:2] != vendor.country and vendor.country != "US") else 0.0,
        "same_amount_30d": float(same_amt),
        "inv_no_sim_max": inv_no_sim,
        "inv_no_exact_dup": exact,
        "near_dup_sim": near_sim,
        "near_dup_same_vendor": near_same,
        "days_to_due": float(days_to_due),
        "urgent_language": 1.0 if re.search(r"urgent|immediately|new bank", notes, re.I) else 0.0,
        "po_missing": 0.0 if inv.get("po_number") else 1.0,
        "round_amount": 1.0 if total and abs(total - round(total, -2)) < 0.01 else 0.0,
        "vendor_age_days": float((d - vendor.created).days) if (vendor and d) else 0.0,
        "n_vendor_history": float(len(hist)),
        "near_dup_days_gap": gap,
    }
    return feats, emb, dup_of


DUP_SIM = 0.96
DUP_MAX_DAYS = 20  # legit recurring invoices (subscriptions, standing orders) repeat monthly


def duplicate_of(near: HistRecord | None, vendor, feats: dict[str, float], total: float | None,
                 max_days: float = DUP_MAX_DAYS) -> str | None:
    """Deterministic duplicate rule: same vendor, near-identical content embedding, amount within 2 %."""
    if near and vendor and total and near.vendor_id == vendor.vendor_id and feats["near_dup_same_vendor"] >= DUP_SIM \
            and abs(near.total - total) / max(total, 1) <= 0.02 and feats["near_dup_days_gap"] <= max_days:
        return near.invoice_id
    return None


class RiskModel:
    def __init__(self, booster=None):
        self.booster = booster

    @staticmethod
    def matrix(rows: list[dict[str, float]]) -> np.ndarray:
        return np.array([[r[f] for f in FEATURES] for r in rows], dtype=np.float32)

    def fit(self, rows: list[dict[str, float]], y: list[int], seed: int = 0) -> "RiskModel":
        import xgboost as xgb

        clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                                colsample_bytree=0.9, random_state=seed, eval_metric="logloss")
        clf.fit(self.matrix(rows), np.asarray(y))
        self.booster = clf
        return self

    def predict(self, rows: list[dict[str, float]]) -> np.ndarray:
        if self.booster is None:
            return np.array([rule_score(r) for r in rows])
        return self.booster.predict_proba(self.matrix(rows))[:, 1]

    def contributions(self, row: dict[str, float], k: int = 4) -> list[tuple[str, float]]:
        if self.booster is None:
            return []
        import xgboost as xgb

        dm = xgb.DMatrix(self.matrix([row]), feature_names=FEATURES)
        contrib = self.booster.get_booster().predict(dm, pred_contribs=True)[0][:-1]
        idx = np.argsort(-np.abs(contrib))[:k]
        return [(FEATURES[i], round(float(contrib[i]), 3)) for i in idx]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> "RiskModel":
        if not path.exists():
            return cls(None)
        import xgboost as xgb

        clf = xgb.XGBClassifier()
        clf.load_model(str(path))
        return cls(clf)


def rule_score(r: dict[str, float]) -> float:
    """Transparent rules baseline (also the fallback when no trained model is present)."""
    s = 0.0
    s = max(s, 0.9 * r["bank_changed"], 0.9 * (1 - r["vendor_known"]), 0.95 * r["inv_no_exact_dup"])
    if (r["near_dup_same_vendor"] > 0.97 and r["near_dup_days_gap"] <= DUP_MAX_DAYS) or \
            (r["same_amount_30d"] >= 1 and r["inv_no_sim_max"] > 0.7):
        s = max(s, 0.8)
    return s
