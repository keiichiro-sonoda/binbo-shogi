#!/usr/bin/env python3
"""Task 229: F512 vs F204 at 4x the judge's depth and equal time, with the production speed ratio (reports/task229_prod_ratio.md).

Task 224 played its equal-time arm with r = min(r_xeon_X4, 0.785) = 0.785 (Task 222's cap). The production engines
(PGO builds, 28 threads, Hash 8 GB) measured r = 0.827 locally (logs/task224_speed.json, 10/29). This task adds one arm
that only changes r to that production ratio and reuses Task 224's F204 arm (same X4 frame, seed sets and openings), so
F512 plays at 400k x r nodes and every game pairs with an F204 game already played.

    python t229_prod_ratio.py judge     preflight, then F512 @ 400k x r_prod (TSVs X4E<k>s28N_task219_F512_..., Xeon job)
    python t229_prod_ratio.py decide    verdict on this arm - Task 224's F204 arm, plus descriptive comparisons

Codex review (10/30): no verdict is written unless every frame is complete and valid (t106.combine's checks, 800 games
per set and anchor) and the arms pair on the same openings and colours; the inputs are checked before dispatch.
"""

from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t224_deep as d  # noqa: E402

GAMES = 4_800


def frozen_ratio(logs):
    """The production ratio: the median of the 4 rounds of t224_speed.py, and the candidate nodes (rounded to 1,000)."""
    speed = json.loads((logs / "task224_speed.json").read_text(encoding="utf-8"))
    r = float(speed["ratio_median"])
    return dict(r_prod=r, source="logs/task224_speed.json ratio_median (28 threads, Hash 8 GB, PGO builds, 10/29)",
                nodes=int(round(d.NODES * r / 1000.0)) * 1000)


def ratio(logs):
    """frozen_ratio, written on first use and checked against the speed record on every later use."""
    path = logs / "task229_ratio.json"
    now = frozen_ratio(logs)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved["nodes"], saved["r_prod"]) != (now["nodes"], now["r_prod"]):
            raise SystemExit(f"task229_ratio.json {saved} disagrees with task224_speed.json {now}")
        return saved
    path.write_text(json.dumps(now, indent=1), encoding="utf-8")
    return now


def checked_frames(logs, name, prefix, which=None):
    """t219_wide.frames, but stop on t106.combine's validation failures or a frame that is not 800 games.
    which: anchor nodes (default X4; Task 230 passes its X8)."""
    out, bad = {}, []
    for set_name, seeds in std_frame.SEED_SETS.items():
        for anchor, nodes in (which or d.X4).items():
            paths = std_frame.tsv_names(logs, name, anchor, std_frame.FV_DEFAULT, seeds, prefix + set_name, nodes)
            if not all(t106.complete(t) for t in paths):
                raise SystemExit(f"{name} {prefix}{set_name} {anchor}: frames incomplete")
            rows, problems = t106.combine(paths, std_frame.CHUNK)
            bad += problems
            if len(rows) != std_frame.CHUNK * len(paths):
                bad.append(f"{name} {prefix}{set_name} {anchor}: {len(rows)} games")
            out.setdefault(set_name, {})[anchor] = rows
    n = sum(len(rows) for s in out.values() for rows in s.values())
    if n != GAMES:
        bad.append(f"{name} {prefix}: {n} games, expected {GAMES}")
    if bad:
        raise SystemExit(f"{name} {prefix}: invalid frames: {bad[:5]}")
    return out


def paired(cand, base, label):
    total, per, _per_set, bad = std_frame.delta_sets(cand, base, label)
    if bad:
        raise SystemExit(f"{label}: arms do not pair: {bad}")
    return total, per


def main():
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "decide"
    rr = ratio(logs)
    prefix = d.eqtime_prefix(rr["nodes"])
    r224 = json.loads((logs / "task224_ratio.json").read_text(encoding="utf-8"))
    if rr["nodes"] == r224["nodes"]:
        raise SystemExit("same nodes as Task 224's equal-time arm: nothing new to play")
    if cmd == "judge":
        import xeon_frame

        # preflight (Codex review): everything decide needs besides the new arm, before the 6-hour run
        base = checked_frames(logs, d.BASE, d.PREFIX)
        old = checked_frames(logs, d.WIDE, d.eqtime_prefix(r224["nodes"]))
        paired(old, base, "preflight t224 eqtime")
        json.loads((logs / "task224_results.json").read_text(encoding="utf-8"))["elo_per_doubling_x4"]
        print(f"T229_PREFLIGHT ok base={d.BASE} t224_eqtime={d.eqtime_prefix(r224['nodes'])} games={GAMES}", flush=True)
        print(f"T229_RATIO r_prod={rr['r_prod']:.4f} nodes={rr['nodes']} prefix={prefix}", flush=True)
        chunks = w.chunk_list(d.WIDE, 1, which=d.X4, cand_nodes=rr["nodes"], prefix_tag=prefix)
        xeon_frame.GB_PER_GAME = 2.6
        xeon_frame.run_remote([d.WIDE], chunks, xeon_frame.PARALLEL, f"task229_eqtime_prod_{d.WIDE}")
        print("T229_JUDGE_DONE", flush=True)
    elif cmd == "decide":
        base = checked_frames(logs, d.BASE, d.PREFIX)
        new = checked_frames(logs, d.WIDE, prefix)
        old = checked_frames(logs, d.WIDE, d.eqtime_prefix(r224["nodes"]))
        total, per = paired(new, base, "X4 eqtime prod")
        lo, hi = total["ci95"]
        res = dict(ratio=rr, eqtime_prod=dict(pooled=total, per_anchor=per),
                   verdict="HELPS_AT_X4_PROD" if lo > 0 else "HURTS_AT_X4_PROD" if hi < 0 else "NOT_SHOWN")
        # descriptive only. Both equal-time arms pair with the same F204 games, so they are correlated (not a
        # replication); the step between them is estimated directly, F512 @ new nodes vs F512 @ Task 224's nodes on
        # the same openings, and turned into an Elo per node doubling with the actual node ratio.
        t224 = json.loads((logs / "task224_results.json").read_text(encoding="utf-8"))
        prev = t224["eqtime"]["pooled"]["delta_elo"]
        res["t224_eqtime_delta"] = prev
        res["interpolated"] = prev + t224["elo_per_doubling_x4"] * (math.log2(1 / r224["r"]) - math.log2(1 / rr["r_prod"]))
        step, _ = paired(new, old, "F512 new nodes - F512 t224 nodes")
        res["step_between_arms"] = step
        res["elo_per_doubling_between_arms"] = step["delta_elo"] / math.log2(rr["nodes"] / r224["nodes"])
        (logs / "task229_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"T229_DELTA eqtime_prod F512 - F204 = {total['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}] "
              + " ".join(f"{k}={v['delta_elo']:+.1f}" for k, v in per.items()), flush=True)
        print(f"T229_STEP F512 {rr['nodes']} - F512 {r224['nodes']} = {step['delta_elo']:+.1f} "
              f"[{step['ci95'][0]:+.1f}, {step['ci95'][1]:+.1f}]", flush=True)
        print(f"T229_VERDICT {res['verdict']} (t224 eqtime {prev:+.1f} at r={r224['r']}, interpolated "
              f"{res['interpolated']:+.1f}, elo/doubling between the arms {res['elo_per_doubling_between_arms']:.0f})",
              flush=True)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
