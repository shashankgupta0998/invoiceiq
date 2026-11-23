"""GL-account prediction for invoice lines (HF text-classification on sentence embeddings).

Model: bge-small sentence embeddings -> multinomial logistic regression. Weights are saved
as a small .npz (no pickles). A TF-IDF + logistic-regression baseline is trained by the
eval for comparison. At runtime a line matched to a PO line inherits the PO's GL account;
the classifier codes non-PO lines and flags PO/classifier disagreement.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np

from invoiceiq.embeddings import Embedder

NOISE_SUFFIX = ["", "", "", " - Q3", " (ref 4471)", " x2", " / monthly", " - batch 7", " incl. delivery", " EU"]


def augment(text: str, rng: random.Random, n: int = 3) -> list[str]:
    out = [text]
    for _ in range(n):
        t = text
        r = rng.random()
        if r < 0.3:
            t = t.lower()
        elif r < 0.5:
            t = t.upper()
        if rng.random() < 0.4:
            t = re.sub(r"\s*,\s*", " ", t)
        t = t + rng.choice(NOISE_SUFFIX)
        if rng.random() < 0.3:
            t = f"{rng.choice(['ART', 'SKU', 'Item'])}-{rng.randint(100, 99999)} " + t
        out.append(t)
    return out


def item_split(items: list[dict], test_frac: float = 0.25, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Split by catalogue item within each GL account: test items are never seen in training."""
    rng = random.Random(seed)
    train, test = [], []
    by_gl: dict[str, list[dict]] = {}
    for it in items:
        by_gl.setdefault(it["gl_account"], []).append(it)
    for gl, its in sorted(by_gl.items()):
        its = its[:]
        rng.shuffle(its)
        k = max(1, int(round(len(its) * test_frac)))
        test += its[:k]
        train += its[k:]
    return train, test


def training_texts(items: list[dict], seed: int = 0) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    X, y = [], []
    for it in items:
        for t in [it["po_description"], *it["invoice_variants"]]:
            for a in augment(t, rng):
                X.append(a)
                y.append(it["gl_account"])
    return X, y


class GLClassifier:
    def __init__(self, embedder: Embedder, W: np.ndarray | None = None, b: np.ndarray | None = None,
                 classes: list[str] | None = None):
        self.embedder, self.W, self.b, self.classes = embedder, W, b, classes or []

    def fit(self, texts: list[str], labels: list[str], C: float = 10.0) -> "GLClassifier":
        from sklearn.linear_model import LogisticRegression

        X = self.embedder.encode(texts)
        clf = LogisticRegression(C=C, max_iter=3000)
        clf.fit(X, labels)
        self.W, self.b, self.classes = clf.coef_.astype(np.float32), clf.intercept_.astype(np.float32), list(clf.classes_)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        X = self.embedder.encode(texts)
        z = X @ self.W.T + self.b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def top_k(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        p = self.predict_proba([text])[0]
        idx = np.argsort(-p)[:k]
        return [(self.classes[i], round(float(p[i]), 4)) for i in idx]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W=self.W, b=self.b, classes=np.array(self.classes), embedder=np.array(self.embedder.name))

    @classmethod
    def load(cls, path: Path, embedder: Embedder) -> "GLClassifier | None":
        if not path.exists():
            return None
        d = np.load(path, allow_pickle=False)
        if str(d["embedder"]) != embedder.name:
            return None  # trained with a different embedding space
        return cls(embedder, d["W"], d["b"], [str(c) for c in d["classes"]])
