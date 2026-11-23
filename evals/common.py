"""Shared eval helpers: metrics, timing, environment capture."""
from __future__ import annotations

import platform
import subprocess
import time
from contextlib import contextmanager

import numpy as np


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def field_counts(pred, gold, match_fn) -> tuple[int, int, int]:
    """Field-level counting (SROIE/DocILE convention): a wrong prediction is both an FP and an FN."""
    if gold in (None, ""):
        return (0, 1, 0) if pred not in (None, "") else (0, 0, 0)
    if pred in (None, ""):
        return 0, 0, 1
    return (1, 0, 0) if match_fn(pred, gold) else (0, 1, 1)


def pct(xs, q) -> float:
    return round(float(np.percentile(xs, q)), 1) if len(xs) else float("nan")


@contextmanager
def timer(out: dict, key: str):
    t = time.perf_counter()
    yield
    out[key] = round(time.perf_counter() - t, 1)


def env_info() -> dict:
    import torch

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = "?"
    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "git_commit": commit}
