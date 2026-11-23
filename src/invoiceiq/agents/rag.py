"""Policy RAG: AP policy + VAT rules, chunked by section, embedded into pgvector.

Retrieval is hybrid: dense cosine (bge-small) + a small lexical overlap bonus, which helps
on short, jargon-heavy queries ("reverse charge", "short-pay"). Each chunk keeps a stable
id (e.g. `ap_policy#AP-6`) so agent outputs can cite it and the verifier can check it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import delete, select

from invoiceiq.config import ROOT
from invoiceiq.db.models import PolicyChunk
from invoiceiq.db.session import nearest, session_scope
from invoiceiq.embeddings import Embedder

POLICY_DIR = ROOT / "docs" / "policies"
STOP = set("the a an of and or to for in on is are be by with must not from any only this that as it its at".split())


@dataclass
class Chunk:
    id: str
    doc: str
    heading: str
    text: str
    score: float = 0.0

    @property
    def action(self) -> str:
        m = re.search(r"Required action:\s*(.+)", self.text)
        return m.group(1).strip() if m else self.text[:300]


def load_chunks(policy_dir: Path = POLICY_DIR) -> list[Chunk]:
    out = []
    for p in sorted(policy_dir.glob("*.md")):
        parts = re.split(r"^## ", p.read_text(), flags=re.M)[1:]
        for part in parts:
            heading, _, body = part.partition("\n")
            code = heading.split(" ")[0]
            out.append(Chunk(f"{p.stem}#{code}", p.stem, heading.strip(), body.strip()))
    return out


def _terms(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP and len(w) > 2}


class PolicyIndex:
    """In-memory index (tests/evals) with optional persistence into the policy_chunks table."""

    def __init__(self, embedder: Embedder, chunks: list[Chunk] | None = None):
        self.embedder = embedder
        self.chunks = chunks or load_chunks()
        self.mat = embedder.encode([f"{c.heading}. {c.text}" for c in self.chunks])
        self.terms = [_terms(c.heading + " " + c.text) for c in self.chunks]

    def search(self, query: str, k: int = 3, lexical_weight: float = 0.15) -> list[Chunk]:
        q = self.embedder.encode_one(query)
        dense = self.mat @ q
        qt = _terms(query)
        lex = np.array([len(qt & t) / (len(qt) or 1) for t in self.terms])
        score = (1 - lexical_weight) * dense + lexical_weight * lex
        idx = np.argsort(-score)[:k]
        return [Chunk(self.chunks[i].id, self.chunks[i].doc, self.chunks[i].heading, self.chunks[i].text,
                      round(float(score[i]), 4)) for i in idx]

    def persist(self) -> None:
        with session_scope() as s:
            s.execute(delete(PolicyChunk))
            for c, e in zip(self.chunks, self.mat):
                s.add(PolicyChunk(id=c.id, doc=c.doc, heading=c.heading, text=c.text, embedding=e))


def db_search(embedder: Embedder, query: str, k: int = 3) -> list[Chunk]:
    """Dense retrieval straight from pgvector (used by the API when the table is populated)."""
    with session_scope() as s:
        if s.scalars(select(PolicyChunk.id).limit(1)).first() is None:
            return []
        rows = nearest(s, PolicyChunk, embedder.encode_one(query), k=k)
        return [Chunk(r.id, r.doc, r.heading, r.text, round(sim, 4)) for r, sim in rows]
