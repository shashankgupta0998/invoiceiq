"""Runs only when TEST_PG_URL points at Postgres with pgvector: vector column round-trip + cosine search."""
import os

import numpy as np
import pytest

PG = os.environ.get("TEST_PG_URL", "")


@pytest.mark.skipif(not PG.startswith("postgresql"), reason="needs a Postgres URL with pgvector")
def test_pgvector_roundtrip_and_nearest():
    from invoiceiq.db.models import PolicyChunk
    from invoiceiq.db.session import get_engine, init_db, nearest, session_scope

    init_db(get_engine(PG))
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(5, 384)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    with session_scope(PG) as s:
        for i, v in enumerate(vecs):
            s.merge(PolicyChunk(id=f"t{i}", doc="t", heading="h", text="x", embedding=v))
    with session_scope(PG) as s:
        hits = nearest(s, PolicyChunk, vecs[3], k=2, where=PolicyChunk.doc == "t")
        assert hits[0][0].id == "t3" and abs(hits[0][1] - 1.0) < 1e-4
        assert isinstance(hits[0][0].embedding, np.ndarray)
        for i in range(5):
            s.delete(s.get(PolicyChunk, f"t{i}"))
