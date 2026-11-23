"""Engine / session factory and vector search helper (pgvector on Postgres, numpy elsewhere)."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache

import numpy as np
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from invoiceiq.config import get_settings
from invoiceiq.db.models import Base


@lru_cache
def get_engine(url: str | None = None):
    url = url or get_settings().database_url
    kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
    return create_engine(url, future=True, **kw)


def init_db(engine=None) -> None:
    engine = engine or get_engine()
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)


def reset_db(engine=None) -> None:
    engine = engine or get_engine()
    Base.metadata.drop_all(engine)
    init_db(engine)


@lru_cache
def _factory(url: str | None = None):
    return sessionmaker(bind=get_engine(url), expire_on_commit=False, future=True)


@contextmanager
def session_scope(url: str | None = None):
    s: Session = _factory(url)()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def nearest(session: Session, model, query: np.ndarray, k: int = 5, where=None) -> list[tuple[object, float]]:
    """Top-k rows by cosine similarity on `model.embedding`. Returns (row, similarity)."""
    col = model.embedding
    if session.bind.dialect.name == "postgresql":
        dist = col.comparator.cosine_distance(query.tolist()) if hasattr(col.comparator, "cosine_distance") \
            else col.op("<=>")(np.asarray(query, dtype=np.float32))
        stmt = select(model, dist.label("d")).where(col.is_not(None))
        if where is not None:
            stmt = stmt.where(where)
        rows = session.execute(stmt.order_by(dist).limit(k)).all()
        return [(r[0], 1.0 - float(r[1])) for r in rows]
    stmt = select(model).where(col.is_not(None))
    if where is not None:
        stmt = stmt.where(where)
    rows = session.scalars(stmt).all()
    if not rows:
        return []
    mat = np.stack([r.embedding for r in rows])
    sims = mat @ np.asarray(query, dtype=np.float32)
    idx = np.argsort(-sims)[:k]
    return [(rows[i], float(sims[i])) for i in idx]
