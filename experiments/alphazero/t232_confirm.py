#!/usr/bin/env python3
"""Task 232: adoption confirmation of F512 under Task 230's X8 equal-time conditions, on a fresh opening set
(reports/task232_f512_confirm.md).

The protocol's confirmation (docs/evaluation_protocol.md): a fresh spaced set, both the candidate and the adopted
eval, the routine anchors plus micro. Here everything else is Task 230's X8 frame: F204 @800k with the judge's
YaneuraOu build, F512 @661k (800k x Task 229's frozen r_prod) with the wide AVX2 build, the default 1 GiB hash,
6 opening plies, max 320 plies, and every anchor at 8x its judge budget: tanuki- 448k, AobaNNUE 160k, micro 176k.
conf232 = std_frame.spaced_set(20332000), never played before. Both arms go to the Xeon as ONE job (48 chunks).

    python t232_confirm.py preflight  checks only (fresh set, nodes, seeds, chunk counts); sends nothing
    python t232_confirm.py judge      preflight, then both arms on the Xeon
    python t232_confirm.py decide     ADOPT_CANDIDATE iff the routine pooled point (tanuki- + AobaNNUE) > 0 and the
                                      micro point > 0, else NOT_CONFIRMED

No verdict is written unless both arms are complete, valid (800 games per anchor) and paired on the same openings
and colours.
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t230_x8 as t230  # noqa: E402

SET = "conf232"
CONF = {SET: std_frame.spaced_set(20332000)}
X8C = {**t230.X8, **{a: t230.MUL * n for a, n in std_frame.CONFIRM_ANCHORS_TASK203.items()}}   # tanuki, aoba, micro
ROUTINE = tuple(std_frame.ANCHORS_TASK203)
WIDE, BASE = t230.WIDE, t230.BASE
GAMES = std_frame.CHUNK * len(CONF[SET]) * len(X8C)   # 2,400 per arm


def chunks(logs, wn, yane):
    base = w.chunk_list(BASE, 1, sets=CONF, which=X8C, cand_nodes=t230.NODES, prefix_tag=t230.PREFIX, engine=yane)
    wide = w.chunk_list(WIDE, 1, sets=CONF, which=X8C, cand_nodes=wn, prefix_tag=t230.eqtime_prefix(wn))
    return base, wide


def preflight(data, logs, wn, rr, yane):
    for name in (BASE, WIDE):
        if not (data / "eval_dirs" / name / "nn.bin").exists():
            raise SystemExit(f"missing eval_dirs/{name}/nn.bin")
    base, wide = chunks(logs, wn, yane)
    names = [t.name for _, t in base + wide]
    if len(base) != len(wide) or len(names) != len(set(names)) or len(names) != 2 * GAMES // std_frame.CHUNK:
        raise SystemExit(f"unexpected chunk lists: {len(base)} + {len(wide)}, {len(set(names))} distinct names")
    if [c[c.index("--seed") + 1] for c, _ in base] != [c[c.index("--seed") + 1] for c, _ in wide]:
        raise SystemExit("the two arms do not use the same seeds")
    # fresh: a chunk with seed s and n games draws its openings from s .. s + n/2 - 1 (yane-vs-yane-ex, Task 143); no
    # conf232 interval may overlap the routine sets or any TSV other than this task's own (a resumed run)
    seeds = CONF[SET]
    mine = [(s, s + std_frame.CHUNK // 2) for s in seeds]
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for ss in std_frame.SEED_SETS.values() for u in ss):
        raise SystemExit(f"{SET} overlaps a routine seed set")
    own = set(names)
    other = []
    for p in logs.glob("*.tsv"):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", p.name)
        if m and p.name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(p.name)
    if other:
        raise SystemExit(f"{SET} openings were played before: {other[:3]}")
    print(f"T232_PREFLIGHT ok set={list(CONF)} seeds={seeds[0]}..{seeds[-1]} nodes F204={t230.NODES} F512={wn} "
          f"(r_prod={rr['r_prod']:.4f}) anchors={X8C} chunks={len(names)}", flush=True)
    return base, wide


def checked_frames(logs, name, prefix):
    """{set: {anchor: rows}}; stops on an incomplete frame, t106.combine's validation failures or a frame that is not
    800 games (Task 229's checks, for the confirmation set and three anchors)."""
    out, bad = {}, []
    for set_name, seeds in CONF.items():
        for anchor, nodes in X8C.items():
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


def pick(frames, anchors):
    return {s: {a: rows for a, rows in per.items() if a in anchors} for s, per in frames.items()}


def decide(logs, wn, rr, base_prefix, wide_prefix):
    b = checked_frames(logs, BASE, base_prefix)
    c = checked_frames(logs, WIDE, wide_prefix)
    routine, per, _per_set, bad = std_frame.delta_sets(pick(c, ROUTINE), pick(b, ROUTINE), f"{SET} routine")
    micro, _pm, bad_m = std_frame.delta({"micro": c[SET]["micro"]}, {"micro": b[SET]["micro"]}, f"{SET} micro")
    all3, _p3, _s3, bad3 = std_frame.delta_sets(c, b, f"{SET} all anchors")
    if bad or bad_m or bad3:
        raise SystemExit(f"arms do not pair: {bad + bad_m + bad3}")
    verdict = "ADOPT_CANDIDATE" if routine["delta_elo"] > 0 and micro["delta_elo"] > 0 else "NOT_CONFIRMED"
    res = dict(set=CONF, nodes=dict(F204=t230.NODES, F512=wn, r_prod=rr["r_prod"], anchors=X8C),
               routine=dict(pooled=routine, per_anchor=per), micro=micro, all_anchors=all3, verdict=verdict)
    (logs / "task232_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    fmt = lambda d: f"{d['delta_elo']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]"
    print(f"T232_DELTA {SET} F512 - F204 routine {fmt(routine)} "
          + " ".join(f"{k}={v['delta_elo']:+.1f}" for k, v in per.items())
          + f"; micro {fmt(micro)}; all anchors {fmt(all3)}", flush=True)
    print(f"T232_VERDICT {verdict} (routine point {routine['delta_elo']:+.1f}, micro point {micro['delta_elo']:+.1f}; "
          f"both must be > 0)", flush=True)
    return res


def main():
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "decide"
    wn, rr = t230.wide_nodes(logs)
    if cmd in ("preflight", "judge"):
        base, wide = preflight(data, logs, wn, rr, yane)
        if cmd == "judge":
            import xeon_frame

            xeon_frame.GB_PER_GAME = 2.6
            xeon_frame.run_remote([BASE, WIDE], base + wide, xeon_frame.PARALLEL, "task232_confirm")
            print("T232_JUDGE_DONE", flush=True)
    elif cmd == "decide":
        decide(logs, wn, rr, t230.PREFIX, t230.eqtime_prefix(wn))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
