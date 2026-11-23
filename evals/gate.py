"""CI eval gate: compare evals/results/results.json against evals/thresholds.json; exit 1 on regression."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lookup(res: dict, dotted: str):
    cur = res["suites"]
    head, _, rest = dotted.partition(".")
    cur = cur[head]
    # keys may themselves contain dots/spaces: greedy match against existing keys
    while rest:
        for k in sorted(cur, key=len, reverse=True):
            if rest == k or rest.startswith(k + "."):
                cur, rest = cur[k], rest[len(k) + 1:]
                break
        else:
            raise KeyError(dotted)
    return cur


def main() -> int:
    res = json.loads((ROOT / "evals" / "results" / "results.json").read_text())
    th = json.loads((ROOT / "evals" / "thresholds.json").read_text())
    failed = 0
    for key, rule in th.items():
        if key.startswith("_"):
            continue
        try:
            val = lookup(res, key)
        except KeyError:
            print(f"MISSING  {key}")
            failed += 1
            continue
        ok = val <= rule["max"] if isinstance(rule, dict) else val >= rule
        print(f"{'ok  ' if ok else 'FAIL'}  {key} = {val} ({'<=' if isinstance(rule, dict) else '>='} {rule['max'] if isinstance(rule, dict) else rule})")
        failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
