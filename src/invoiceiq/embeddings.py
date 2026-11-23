"""Sentence embeddings (HF feature-extraction task).

`hf`    -> BAAI/bge-small-en-v1.5 via sentence-transformers (384-d, normalised)
`light` -> deterministic hashed character n-gram vectors (384-d). No downloads; used by
           unit tests and as a CI-safe fallback. Clearly weaker; evals report which ran.
"""
from __future__ import annotations

import hashlib
import logging
import re
from functools import lru_cache

import numpy as np

from invoiceiq.config import get_settings

DIM = 384


class Embedder:
    name: str = "base"

    def encode(self, texts: list[str]) -> np.ndarray:  # (n, DIM), L2-normalised
        raise NotImplementedError

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class HashEmbedder(Embedder):
    name = "hash-char-ngram"

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            t = " " + re.sub(r"\s+", " ", t.lower()) + " "
            for n in (3, 4):
                for j in range(len(t) - n + 1):
                    h = int(hashlib.md5(t[j:j + n].encode()).hexdigest()[:8], 16)
                    out[i, h % DIM] += 1.0 if (h >> 31) & 1 else -1.0
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out


class HFEmbedder(Embedder):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=64,
                                            show_progress_bar=False), dtype=np.float32)


@lru_cache
def get_embedder(backend: str | None = None) -> Embedder:
    s = get_settings()
    backend = backend or s.embeddings_backend
    if backend == "hf":
        try:
            return HFEmbedder(s.embeddings_model)
        except Exception as e:  # pragma: no cover - missing optional deps / offline without cache
            logging.getLogger(__name__).warning("HF embedder unavailable (%s); using hash fallback", e)
            return HashEmbedder()
    return HashEmbedder()


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T
