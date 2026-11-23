"""Seed a database with a synthetic world (mock ERP + paid invoice history) and render the inbox PDFs."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from invoiceiq.db.session import get_engine, reset_db
from invoiceiq.erp.mock import MockERP
from synth.generator import Generator, World
from synth.render import render_pdf


def seed_world(db_url: str | None, world: World, embedder, inbox: Path | None = None, render: bool = True) -> list[Path]:
    from invoiceiq.pipeline import Pipeline, seed_history  # local import: heavy

    reset_db(get_engine(db_url))
    MockERP(db_url).seed(world.vendors, world.pos, world.grs)
    paths = []
    if render and inbox is not None:
        inbox.mkdir(parents=True, exist_ok=True)
        for c in world.cases:
            paths.append(render_pdf(c, inbox / f"{c.case_id}.pdf"))
        (inbox / "manifest.json").write_text(json.dumps([asdict(c) for c in world.cases], indent=1, default=str))
    return paths


def history_into(pipeline, world: World) -> None:
    from invoiceiq.pipeline import seed_history

    seed_history(pipeline, world.history, {v["vendor_id"]: v for v in world.vendors}, pipeline.embedder)


def make_world(seed: int = 7, n_cases: int = 60, n_history: int = 150, n_vendors: int = 30) -> World:
    return Generator(seed).world(n_vendors=n_vendors, n_history=n_history, n_cases=n_cases)
