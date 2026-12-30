#!/usr/bin/env python3
"""Task 234: F512_new (Task 233) against F512 (Task 219) on six fresh opening sets (reports/task234_new_vs_f512.md).

Task 233's F512_new - F512 on the routine sets s280-s282 was +13.4 [-2.1, +28.8]; those games are not reused (the
protocol's rule 5). Both arms are played anew on conf234a..f = std_frame.spaced_set(20334000 + 1000 i), i = 0..5,
never played before, in the routine frame: candidate 100k nodes with the wide AVX2 build (both are 512x2-8-96 on the
same build, so equal nodes is comparable, not proven identical, time), the default 1 GiB hash, tanuki- 56k / AobaNNUE 20k, plus micro 22k on the same sets.
Both arms go to the Xeon as ONE job (288 chunks).

    python t234_new_vs_f512.py preflight  checks only (fresh sets, seeds, chunk counts); sends nothing
    python t234_new_vs_f512.py judge      preflight, then both arms on the Xeon
    python t234_new_vs_f512.py decide     main = pooled routine F512_new - F512 over the six sets:
                                            CI low > 0 and micro point > 0 -> NEW_ADOPT_CANDIDATE
                                            CI low > 0 and micro point <= 0 -> NOT_CONFIRMED
                                            CI high < 0 -> NEW_WORSE, else NOT_SHOWN
    python t234_new_vs_f512.py selftest   decide's arithmetic on Task 233's routine frames (must give +13.4 [-2.1, +28.8])

No verdict is written unless both arms are complete, valid (800 games per set and anchor) and paired on the same
openings and colours.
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

NEW = "task233_F512_new"
OLD = "task219_F512"
SETS = {f"conf234{c}": std_frame.spaced_set(20334000 + 1000 * i) for i, c in enumerate("abcdef")}
ANCHORS = {**std_frame.ANCHORS_TASK203, **std_frame.CONFIRM_ANCHORS_TASK203}   # tanuki 56k, aoba 20k, micro 22k
ROUTINE = tuple(std_frame.ANCHORS_TASK203)
GAMES = std_frame.CHUNK * sum(len(s) for s in SETS.values()) * len(ANCHORS)   # 14,400 per arm


def chunks(name):
    return w.chunk_list(name, 1, sets=SETS, which=ANCHORS, prefix_tag="")


def preflight(data, logs):
    for name in (NEW, OLD):
        if not (data / "eval_dirs" / name / "nn.bin").exists():
            raise SystemExit(f"missing eval_dirs/{name}/nn.bin")
    new, old = chunks(NEW), chunks(OLD)
    names = [t.name for _, t in new + old]
    if len(new) != len(old) or len(names) != len(set(names)) or len(names) != 2 * GAMES // std_frame.CHUNK:
        raise SystemExit(f"unexpected chunk lists: {len(new)} + {len(old)}, {len(set(names))} distinct names")
    seed = lambda c: c[c.index("--seed") + 1]
    if [seed(c) for c, _ in new] != [seed(c) for c, _ in old]:
        raise SystemExit("the two arms do not use the same seeds")
    # fresh (Task 232's check): a chunk with seed s and n games draws its openings from s .. s + n/2 - 1; no conf234
    # interval may overlap another conf234 chunk, the routine sets or any TSV other than this task's own (a resumed run)
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(b > c for (_, b), (c, _) in zip(mine, mine[1:])):
        raise SystemExit("conf234 chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for ss in std_frame.SEED_SETS.values() for u in ss):
        raise SystemExit("conf234 overlaps a routine seed set")
    own = set(names)
    other = []
    for p in logs.glob("*.tsv"):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", p.name)
        if m and p.name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(p.name)
    if other:
        raise SystemExit(f"conf234 openings were played before: {other[:3]}")
    print(f"T234_PREFLIGHT ok sets={list(SETS)} seeds={mine[0][0]}..{mine[-1][0]} nodes cand={std_frame.NODES} "
          f"anchors={ANCHORS} chunks={len(names)}", flush=True)
    return new, old


def checked_frames(logs, name, sets, anchors):
    """{set: {anchor: rows}}; stops on an incomplete frame, t106.combine's validation failures or a frame that is not
    800 games (Task 232's checks)."""
    out, bad = {}, []
    for set_name, seeds in sets.items():
        for anchor, nodes in anchors.items():
            paths = std_frame.tsv_names(logs, name, anchor, std_frame.FV_DEFAULT, seeds, set_name, nodes)
            if not all(t106.complete(t) for t in paths):
                raise SystemExit(f"{name} {set_name} {anchor}: frames incomplete")
            rows, problems = t106.combine(paths, std_frame.CHUNK)
            bad += problems
            if len(rows) != std_frame.CHUNK * len(paths):
                bad.append(f"{name} {set_name} {anchor}: {len(rows)} games")
            out.setdefault(set_name, {})[anchor] = rows
    if bad:
        raise SystemExit(f"{name}: invalid frames: {bad[:5]}")
    return out


def pick(frames, anchors):
    return {s: {a: rows for a, rows in per.items() if a in anchors} for s, per in frames.items()}


def compare(c, b, label):
    total, per, per_set, bad = std_frame.delta_sets(c, b, label)
    if bad:
        raise SystemExit(f"arms do not pair: {bad}")
    return total, per, per_set


def verdict_of(routine, micro):
    lo, hi = routine["ci95"]
    if lo > 0:
        return "NEW_ADOPT_CANDIDATE" if micro["delta_elo"] > 0 else "NOT_CONFIRMED"
    return "NEW_WORSE" if hi < 0 else "NOT_SHOWN"


def decide(logs):
    c = checked_frames(logs, NEW, SETS, ANCHORS)
    b = checked_frames(logs, OLD, SETS, ANCHORS)
    n = sum(len(rows) for s in c.values() for rows in s.values())
    if n != GAMES or sum(len(rows) for s in b.values() for rows in s.values()) != GAMES:
        raise SystemExit(f"expected {GAMES} games per arm")
    routine, per, per_set = compare(pick(c, ROUTINE), pick(b, ROUTINE), "conf234 routine")
    micro, _pm, micro_set = compare(pick(c, ("micro",)), pick(b, ("micro",)), "conf234 micro")
    all3, _p3, _s3 = compare(c, b, "conf234 all anchors")
    verdict = verdict_of(routine, micro)
    res = dict(sets=SETS, anchors=ANCHORS, routine=dict(pooled=routine, per_anchor=per, per_set=per_set),
               micro=dict(pooled=micro, per_set=micro_set), all_anchors=all3, verdict=verdict)
    (logs / "task234_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    fmt = lambda d: f"{d['delta_elo']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]"
    print(f"T234_DELTA F512_new - F512 routine {fmt(routine)} "
          + " ".join(f"{k}={v['delta_elo']:+.1f}" for k, v in per.items())
          + " sets " + " ".join(f"{k}={v['delta_elo']:+.1f}" for k, v in per_set.items())
          + f"; micro {fmt(micro)}; all anchors {fmt(all3)}", flush=True)
    print(f"T234_VERDICT {verdict} (routine CI low {routine['ci95'][0]:+.1f}, high {routine['ci95'][1]:+.1f}; "
          f"micro point {micro['delta_elo']:+.1f})", flush=True)
    return res


def selftest(logs):
    """decide's arithmetic on Task 233's routine frames: F512_new - F512 on s280-s282 = +13.4 [-2.1, +28.8]."""
    c = checked_frames(logs, NEW, std_frame.SEED_SETS, std_frame.ANCHORS_TASK203)
    b = checked_frames(logs, OLD, std_frame.SEED_SETS, std_frame.ANCHORS_TASK203)
    total, _per, _ps = compare(c, b, "selftest s280-s282")
    got = (round(total["delta_elo"], 1), round(total["ci95"][0], 1), round(total["ci95"][1], 1))
    if got != (13.4, -2.1, 28.8):
        raise SystemExit(f"selftest: got {got}, expected (13.4, -2.1, 28.8)")
    print(f"T234_SELFTEST ok {got} verdict_of={verdict_of(total, {'delta_elo': 1.0})}", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "decide"
    if cmd in ("preflight", "judge"):
        new, old = preflight(data, logs)
        if cmd == "judge":
            import xeon_frame

            xeon_frame.run_remote([NEW, OLD], new + old, xeon_frame.PARALLEL, "task234_new_vs_f512")
            print("T234_JUDGE_DONE", flush=True)
    elif cmd == "decide":
        decide(logs)
    elif cmd == "selftest":
        selftest(logs)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
