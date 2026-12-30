#!/usr/bin/env python3
"""Strict same-result comparison of engine_run.py outputs (reference vs candidate).

  compare_same.py static <ref.json> <cand.json>   -> prints "<same>/<n>"; exit 1 if counts differ or a value is missing
  compare_same.py search <ref.json> <cand.json>   -> same, comparing sfen, bestmove, depth, seldepth, nodes, score, pv
Missing keys, null values, extra/missing rows, a row count other than --expect, rc != 0 or an empty file are
errors (exit 2), never counted as equal (reviews 1 and 2 of the speed patches, middle: zip() dropped extra rows,
.get() treated two missing values as equal, two nulls or two equally short files compared equal, a bool or two empty strings passed).
  compare_same.py <mode> <ref.json> <cand.json> [--expect N]"""
from __future__ import annotations

import json
import sys

KEYS = ("sfen", "bestmove", "depth", "seldepth", "nodes", "score", "pv")


def load(path: str) -> dict:
    with open(path) as f:
        j = json.load(f)
    if j.get("rc") != 0:
        raise ValueError(f"{path}: rc {j.get('rc')}")
    return j


def compare(mode: str, ref: dict, cand: dict, expect: int | None = None) -> tuple[int, int]:
    a, b = ref["results"], cand["results"]
    if len(a) != len(b) or not a:
        raise ValueError(f"row count differs or empty: {len(a)} vs {len(b)}")
    if expect is not None and len(a) != expect:
        raise ValueError(f"expected {expect} rows, got {len(a)}")
    if mode == "static":
        if not all(type(x) is int for x in a + b):  # bool is not accepted (review 3, middle)
            raise ValueError("static values must be integers")
        return sum(x == y for x, y in zip(a, b)), len(a)
    for x, y in zip(a, b):
        for k in KEYS:
            for v in (x.get(k), y.get(k)):
                ok = (type(v) is int) if k in ("depth", "seldepth", "nodes") else (type(v) is str and v.strip() != "")
                if not ok:  # missing, null, bool, or empty string (reviews 2 and 3, middle)
                    raise ValueError(f"bad value for {k}: {v!r}")
    return sum(all(x[k] == y[k] for k in KEYS) for x, y in zip(a, b)), len(a)


def main() -> int:
    mode, ref, cand = sys.argv[1:4]
    expect = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[4] == "--expect" else None
    try:
        same, n = compare(mode, load(ref), load(cand), expect)
    except (ValueError, KeyError, json.JSONDecodeError, OSError) as e:
        print(f"ERROR {e}")
        return 2
    print(f"{same}/{n}")
    return 0 if same == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
