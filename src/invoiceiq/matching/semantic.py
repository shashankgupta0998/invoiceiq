"""Semantic invoice-line <-> PO-line matching.

Vendors rarely reuse the buyer's PO wording ("Notebook computer 14\" 16GB/512GB" vs
"Laptop 14-inch 16GB RAM 512GB SSD"). We score every pair with embedding cosine plus
price/quantity proximity and solve a one-to-one assignment (Hungarian algorithm).
"""
from __future__ import annotations

import difflib

import numpy as np
from scipy.optimize import linear_sum_assignment

from invoiceiq.embeddings import Embedder


def _prox(a: float, b: float) -> float:
    if not b:
        return 0.0
    return max(0.0, 1.0 - abs(a - b) / abs(b))


def pair_scores(inv: list[dict], po: list[dict], embedder: Embedder | None, w_text: float = 0.7) -> np.ndarray:
    if embedder is not None:
        A = embedder.encode([l["description"] for l in inv])
        B = embedder.encode([l["description"] for l in po])
        text = A @ B.T
    else:  # lexical baseline
        text = np.array([[difflib.SequenceMatcher(None, a["description"].lower(), b["description"].lower()).ratio()
                          for b in po] for a in inv])
    price = np.array([[_prox(a["unit_price"], b["unit_price"]) for b in po] for a in inv])
    qty = np.array([[_prox(a["qty"], b["qty"]) for b in po] for a in inv])
    w_rest = 1 - w_text
    return w_text * text + w_rest * 0.7 * price + w_rest * 0.3 * qty, text


def match_lines(inv: list[dict], po: list[dict], embedder: Embedder | None, min_score: float = 0.40,
                w_text: float = 0.7) -> list[tuple[int, int | None, float]]:
    """Return [(invoice_idx, po_idx | None, text_similarity)]."""
    if not inv:
        return []
    if not po:
        return [(i, None, 0.0) for i in range(len(inv))]
    score, text = pair_scores(inv, po, embedder, w_text)
    rows, cols = linear_sum_assignment(-score)
    out = {i: (i, None, 0.0) for i in range(len(inv))}
    for r, c in zip(rows, cols):
        if score[r, c] >= min_score:
            out[r] = (int(r), int(c), float(text[r, c]))
    return [out[i] for i in range(len(inv))]
