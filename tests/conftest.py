"""Offline, dependency-light test configuration: no network, no API keys, no HF downloads."""
import os
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="invoiceiq-tests-"))
os.environ.update({
    "LLM_MODE": "mock",
    # bge-small (130 MB, cached after first download) unless TEST_LIGHT=1; the hashed fallback
    # cannot bridge reworded line descriptions, which is exactly what the matching tests check.
    "EMBEDDINGS_BACKEND": "light" if os.environ.get("TEST_LIGHT") else "hf",
    "LAYOUT_BACKEND": "light",
    "VALIDATION_MODE": "mock",
    "DATABASE_URL": f"sqlite:///{_tmp / 'test.db'}",
    "DATA_DIR": str(_tmp / "data"),
    "MODELS_DIR": str(_tmp / "models"),
    "CHECKPOINT_DB": str(_tmp / "ckpt.sqlite"),
})
os.environ.pop("ANTHROPIC_API_KEY", None)

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def tmpdir_session():
    return _tmp


@pytest.fixture(scope="session")
def world():
    from synth.generator import Generator

    return Generator(5).world(n_vendors=15, n_history=40, n_cases=60, exception_rate=0.6)


@pytest.fixture(scope="session")
def seeded(world, tmpdir_session):
    """SQLite DB seeded with the world; returns (db_url, pipeline)."""
    from invoiceiq.embeddings import get_embedder
    from invoiceiq.pipeline import Pipeline
    from synth.seed import history_into, seed_world

    db = f"sqlite:///{tmpdir_session / 'seeded.db'}"
    seed_world(db, world, get_embedder(), tmpdir_session / "inbox")
    p = Pipeline(db_url=db)
    history_into(p, world)
    return db, p
