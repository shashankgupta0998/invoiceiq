"""Seed the demo world into the configured database and push sample invoices through the pipeline.

  python scripts/demo.py               # 40 invoices into DATABASE_URL (default: SQLite in data/)
  python scripts/demo.py --n 80 --reset

Trains the small runtime models first if they are missing.
"""
from __future__ import annotations

import argparse
import collections
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from invoiceiq.config import get_settings  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    s = get_settings()
    if not (s.models_dir / "risk_xgb.json").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "train_models.py")], check=True)

    from invoiceiq.embeddings import get_embedder
    from invoiceiq.pipeline import Pipeline
    from synth.seed import history_into, make_world, seed_world

    world = make_world(seed=args.seed, n_cases=args.n)
    emb = get_embedder()
    inbox = s.data_dir / "synthetic" / "inbox"
    paths = seed_world(None, world, emb, inbox)
    if s.checkpoint_db.exists():
        s.checkpoint_db.unlink()
    p = Pipeline(checkpoint_path=s.checkpoint_db, embedder=emb)
    history_into(p, world)
    routes = collections.Counter()
    for case, path in zip(world.cases, paths):
        r = p.process(path, invoice_id=case.case_id, filename=path.name)
        routes[r.status] += 1
        rc = (r.agent or {}).get("root_cause", "-")
        print(f"{case.case_id}  injected={','.join(case.injected) or 'clean':<28} -> {r.status:<18} root_cause={rc}")
    print("\nSummary:", dict(routes))
    print("Open the review UI: uvicorn invoiceiq.api.main:app  ->  http://127.0.0.1:8000")


if __name__ == "__main__":
    main()
