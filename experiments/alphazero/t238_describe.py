#!/usr/bin/env python3
"""Task 238, descriptive only (not part of the verdict; reports/task238_carryover.md "decide のあとに, 記述として").

Per parameter, the 12.5k slopes of three conditions on the same 1,000 openings:
    fresh  Task 238 (`--isready-each-game 1`, 20-game chunks)
    c20    Task 235's 12.5k stage (20-game chunks, carryover)
    c100   Task 235's first 12.5k stage (100-game chunks, carryover; the condition of the earlier judging games)
and the paired differences fresh - c20 and fresh - c100 under two bootstraps:
    opening  openings drawn independently (as decide)
    block    blocks of 10 consecutive openings (one 20-game chunk) drawn, so carryover-induced correlation
             inside a chunk would widen the interval

    python t238_describe.py            fresh vs c20 / c100
    python t238_describe.py --dry      c20 in place of fresh (checks the code on data already opened)
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t235_transfer as t235  # noqa: E402
import t238_carryover as t238  # noqa: E402

BLOCK = 10   # openings per 20-game chunk
SEED = t238.BOOT_SEED + 1


def by_param(cl, per, p):
    """(sorted opening keys, {pair: per-opening mean score array}) of one parameter."""
    sc = {q: t235.pair_scores([x for _, x, k in cl if k == (p, q)], per) for q in t235.PAIRS}
    keys = sorted(sc["pm"])
    if len(keys) != t238.OPENINGS or any(sorted(sc[q]) != keys for q in t235.PAIRS):
        raise SystemExit(f"{p}: pairings do not share the same {t238.OPENINGS} openings")
    return keys, {q: np.array([sc[q][k] for k in keys]) for q in t235.PAIRS}


def draws(rng):
    n = t238.OPENINGS
    opening = rng.integers(0, n, size=(t238.BOOT, n))
    b = rng.integers(0, n // BLOCK, size=(t238.BOOT, n // BLOCK))
    block = (b[:, :, None] * BLOCK + np.arange(BLOCK)).reshape(t238.BOOT, n)
    return {"opening": opening, "block": block}


def main():
    dry = "--dry" in sys.argv
    _repo, _data, logs, *_ = std_frame.paths()
    conds = {"fresh": (t238.chunks(aa=False), t238.PER),
             "c20": (t235.chunks(t238.NODES, aa=False), t238.PER),
             "c100": (t235.chunks(t238.NODES, aa=False, legacy=True), t235.LEGACY[t238.NODES][1])}
    if dry:
        conds["fresh"] = conds["c20"]
    rng = np.random.default_rng(SEED)
    dr = draws(rng)
    out = {"dry": dry, "params": {}}
    for p in t235.PARAMS:
        m, keys = {}, None
        for c, (cl, per) in conds.items():
            k, m[c] = by_param(cl, per, p)
            if keys is not None and k != keys:
                raise SystemExit(f"{p}: {c} does not share the same openings")
            keys = k
        r = {}
        for kind, idx in dr.items():
            fits = {c: t235.stage_fit(m[c], idx) for c in m}
            r[kind] = {c: dict(slope=f[0][2], slope_ci=t235.ci(f[1][2]), D=f[0][0], x=f[0][1]) for c, f in fits.items()}
            for base in ("c20", "c100"):
                d = fits["fresh"][1][2] - fits[base][1][2]
                r[kind][f"fresh-{base}"] = dict(delta=fits["fresh"][0][2] - fits[base][0][2], ci95=t235.ci(d),
                                                sd=float(np.nanstd(d)))
        out["params"][p] = r
        o, b = r["opening"], r["block"]
        print(f"T238_DESC {p} slopes fresh={o['fresh']['slope']:+.1f} c20={o['c20']['slope']:+.1f} "
              f"c100={o['c100']['slope']:+.1f}", flush=True)
        for base in ("c20", "c100"):
            k = f"fresh-{base}"
            print(f"T238_DESC {p} {k}={o[k]['delta']:+.1f} opening95={[round(v, 1) for v in o[k]['ci95']]} "
                  f"sd={o[k]['sd']:.1f} block95={[round(v, 1) for v in b[k]['ci95']]} sd={b[k]['sd']:.1f}",
                  flush=True)
    name = "task238_describe_dry.json" if dry else "task238_describe.json"
    (logs / name).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
