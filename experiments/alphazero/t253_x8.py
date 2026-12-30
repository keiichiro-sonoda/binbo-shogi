#!/usr/bin/env python3
"""Task 253: the adoption candidate of Task 247 against F512 at 8x the judge's nodes (reports/task253_x8_candidate.md).

Task 247 chose task247_fin_c0-31-lrdecay and its confirmation (conf247fresh, 1x = 100k nodes, no carryover) said
ADOPT_CANDIDATE (+39.5 routine, +31.9 micro). Production searches far deeper; when F512 replaced F204 the conclusion
moved with depth (Task 222 -> 224 -> 230). Both models here are 512x2-8-96 with the same build, so equal nodes is
equal time. Frame: both at 800k nodes, every anchor at 8x its judge budget (tanuki- 448k, AobaNNUE 160k, micro 176k),
the default hash, 6 opening plies, max 320 plies, --isready-each-game 1, a never-played set conf253 =
std_frame.spaced_set(20353000): 3 anchors x 800 = 2,400 games per arm, both arms as one Xeon job (48 chunks).
The play, the Xeon checks (runner sha, artifacts, a job left without DONE, pre-import) and the pairing come from
Task 247 / 234 (reviewed there).

    python t253_x8.py preflight   checks only (fresh set, nodes, seeds, chunk counts, the flag); sends nothing
    python t253_x8.py judge       preflight, then both arms on the Xeon
    python t253_x8.py decide      on the routine pooled difference (tanuki- + AobaNNUE, 800 pairs), as Task 230:
                                  CI lower > 0 -> HELPS_AT_X8, CI upper < 0 -> HURTS_AT_X8, else NOT_SHOWN_AT_X8;
                                  micro, all three anchors and the ratio to the 1x answer are descriptive
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t219_wide as w  # noqa: E402
import t247_factorial as t247  # noqa: E402

TAG = "task253"
CAND, F512 = "task247_fin_c0-31-lrdecay", t247.F512
MUL = 8
NODES = MUL * std_frame.NODES                                               # 800k, both arms (same net, same build)
X8C = {a: MUL * n for a, n in {**std_frame.ANCHORS_TASK203, **std_frame.CONFIRM_ANCHORS_TASK203}.items()}   # 448k, 160k, 176k
ROUTINE = tuple(std_frame.ANCHORS_TASK203)
SET = {"conf253": std_frame.spaced_set(20353000)}
PREFIX = "X8"
GAMES = std_frame.CHUNK * len(SET["conf253"]) * len(X8C)                  # 2,400 per arm
ONE_X = {"routine": 39.5, "micro": 31.9}                                    # Task 247's conf247fresh (descriptive)
ONE_X_SE = {"routine": 13.6, "micro": 18.8}                                 # from its 95% CIs (reviewer-stats R1)


def arm_chunks(name):
    return [([*c, "--isready-each-game", "1"], t)
            for c, t in w.chunk_list(name, 1, sets=SET, which=X8C, cand_nodes=NODES, prefix_tag=PREFIX)]


def chunk_list():
    cl = [x for n in (CAND, F512) for x in arm_chunks(n)]
    names = [t.name for _, t in cl]
    seeds = lambda n: [c[c.index("--seed") + 1] for c, _ in arm_chunks(n)]
    if len(cl) != 2 * GAMES // std_frame.CHUNK or len(set(names)) != len(names) or seeds(CAND) != seeds(F512):
        raise SystemExit(f"unexpected chunk list: {len(cl)} chunks, {len(set(names))} distinct names")
    for c, _ in cl:
        if c[c.index("--a-nodes") + 1] != NODES or c[-2:] != ["--isready-each-game", "1"]:
            raise SystemExit("a chunk has other candidate nodes or lacks --isready-each-game 1")
        anchor_nodes = int(c[c.index("--b-nodes") + 1])
        if anchor_nodes not in X8C.values():
            raise SystemExit(f"a chunk has anchor nodes {anchor_nodes}")
    return cl


def preflight(logs):
    cl = chunk_list()
    t247.fresh_check(logs, SET, {t.name for _, t in cl})
    print(f"T253_PREFLIGHT ok set={list(SET)} seeds={SET['conf253'][0]}..{SET['conf253'][-1]} nodes={NODES} "
          f"anchors={X8C} chunks={len(cl)} arms={CAND},{F512}", flush=True)
    return cl


def decide(logs):
    import t234_new_vs_f512 as t234

    c = t234.checked_frames(logs, CAND, {f"{PREFIX}conf253": SET["conf253"]}, X8C)
    b = t234.checked_frames(logs, F512, {f"{PREFIX}conf253": SET["conf253"]}, X8C)
    if any(sum(len(r) for s in x.values() for r in s.values()) != GAMES for x in (c, b)):
        raise SystemExit(f"expected {GAMES} games per arm")
    routine, per, _ = t234.compare(t234.pick(c, ROUTINE), t234.pick(b, ROUTINE), "conf253 X8 routine")
    micro, _, _ = t234.compare(t234.pick(c, ("micro",)), t234.pick(b, ("micro",)), "conf253 X8 micro")
    all3, _, _ = t234.compare(c, b, "conf253 X8 all anchors")
    lo, hi = routine["ci95"]
    verdict = "HELPS_AT_X8" if lo > 0 else "HURTS_AT_X8" if hi < 0 else "NOT_SHOWN_AT_X8"
    out = dict(cand=CAND, ref=F512, set=SET, nodes=NODES, anchors=X8C, routine=dict(pooled=routine, per_anchor=per),
               micro=micro, all_anchors=all3, verdict=verdict,
               descriptive_ratio_to_1x=dict(routine=routine["delta_elo"] / ONE_X["routine"],
                                            micro=micro["delta_elo"] / ONE_X["micro"]),
               descriptive_x8_minus_1x={k: dict(diff=d["delta_elo"] - ONE_X[k],
                                                se=((ONE_X_SE[k]) ** 2 + ((d["ci95"][1] - d["ci95"][0]) / 3.92) ** 2) ** 0.5)
                                        for k, d in (("routine", routine), ("micro", micro))},
               recommend_adoption=bool((verdict == "HELPS_AT_X8" or (verdict == "NOT_SHOWN_AT_X8"
                                                                      and routine["delta_elo"] >= 10))
                                       and micro["delta_elo"] >= 0))
    (logs / f"{TAG}_results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    fmt = lambda d: f"{d['delta_elo']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]"
    print(f"T253_DELTA {CAND} - F512 at X8 routine {fmt(routine)} "
          + " ".join(f"{k}={v['delta_elo']:+.1f}" for k, v in per.items())
          + f"; micro {fmt(micro)}; all anchors {fmt(all3)}", flush=True)
    dd = out["descriptive_x8_minus_1x"]["routine"]
    print(f"T253_VERDICT {verdict} recommend_adoption={out['recommend_adoption']} (1x on conf247fresh: routine "
          f"{ONE_X['routine']:+.1f}, micro {ONE_X['micro']:+.1f}; X8 - 1x routine {dd['diff']:+.1f} se {dd['se']:.1f}, "
          f"descriptive: only a sign reversal counts for type 2)", flush=True)


def main():
    _repo, _data, logs, *_ = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight(logs)
    elif cmd == "judge":
        import xeon_frame

        cl = preflight(logs)
        xeon_frame.GB_PER_GAME = 2.6                                      # the default 1 GiB hash (Task 232)
        t247.play([CAND, F512], cl, f"{TAG}_x8", f"{PREFIX}conf253_*.tsv")
        print(f"T253_JUDGE_DONE {CAND} and {F512}", flush=True)
    elif cmd == "decide":
        decide(logs)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
