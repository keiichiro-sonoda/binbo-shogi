#!/usr/bin/env python3
"""Task 230: F512 vs F204 at 8x the judge's depth, equal time at the production speed ratio (reports/task230_x8_eqtime.md).

The X8 frame multiplies every node count of the Task 203b judge by 8 (F204 800k, tanuki- 448k, AobaNNUE 160k); the
same 3 seed sets, openings, default 1 GiB hash and engines as Tasks 224/229 (F204 with the judge's YaneuraOu build,
F512 with the wide AVX2 build of Task 198). F512 plays at 800k x r_prod, r_prod frozen by Task 229
(logs/task229_ratio.json, the local 28-thread PGO measurement 0.8266). Both arms go to the Xeon as ONE job (96 chunks
through 20 slots), so the second arm fills the first arm's tail.

    python t230_x8.py judge     preflight, then both arms (TSVs X8s28N_task205_F204_..., X8E661ks28N_task219_F512_...)
    python t230_x8.py decide    verdict on F512 - F204 (pooled over the 3 sets), plus the descriptive depth trend

No verdict is written unless both arms are complete, valid (800 games per set and anchor) and paired on the same
openings and colours (Task 229's checks).
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t219_wide as w  # noqa: E402
import t229_prod_ratio as t229  # noqa: E402

MUL = 8
NODES = MUL * std_frame.NODES
X8 = {a: MUL * n for a, n in std_frame.ANCHORS_TASK203.items()}
PREFIX = "X8"
WIDE, BASE = w.FINISHED, "task205_F204"
GAMES = 4_800
# descriptive only: the same comparison at the shallower depths (reports of Tasks 222, 224, 229)
TREND = [("X1, r 0.785 (Task 222)", -23.2), ("X4, r 0.785 (Task 224)", 6.0), ("X4, r 0.827 (Task 229)", 10.5)]


def wide_nodes(logs):
    """800k x Task 229's frozen production ratio, rounded to 1,000 (checked against its source like Task 229)."""
    rr = t229.ratio(logs)
    return int(round(NODES * rr["r_prod"] / 1000.0)) * 1000, rr


def eqtime_prefix(nodes):
    return f"{PREFIX}E{nodes // 1000}k"


def nps_ratio(logs, wn):
    """Descriptive: F512's median nps over F204's in these games (different node counts, same Xeon load)."""
    import numpy as np

    def nps(name, prefix):
        fr = w.frames(logs, name, prefix, fields=True, which=X8)
        return np.array([float(g["cand_avg_nodes"]) / float(g["cand_avg_ms"]) for s in fr for a in fr[s] for g in fr[s][a]])

    return float(np.median(nps(WIDE, eqtime_prefix(wn))) / np.median(nps(BASE, PREFIX)))


def main():
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "decide"
    wn, rr = wide_nodes(logs)
    if cmd == "judge":
        import xeon_frame

        for name in (BASE, WIDE):
            if not (data / "eval_dirs" / name / "nn.bin").exists():
                raise SystemExit(f"missing eval_dirs/{name}/nn.bin")
        base = w.chunk_list(BASE, 1, which=X8, cand_nodes=NODES, prefix_tag=PREFIX, engine=yane)
        wide = w.chunk_list(WIDE, 1, which=X8, cand_nodes=wn, prefix_tag=eqtime_prefix(wn))
        names = [t.name for _, t in base + wide]
        if len(base) != len(wide) or len(names) != len(set(names)) or len(names) != 2 * GAMES // std_frame.CHUNK:
            raise SystemExit(f"unexpected chunk lists: {len(base)} + {len(wide)}, {len(set(names))} distinct names")
        if [c[c.index("--seed") + 1] for c, _ in base] != [c[c.index("--seed") + 1] for c, _ in wide]:
            raise SystemExit("the two arms do not use the same seeds")
        print(f"T230_PREFLIGHT ok nodes F204={NODES} F512={wn} (r_prod={rr['r_prod']:.4f}) anchors={X8} "
              f"chunks={len(names)}", flush=True)
        xeon_frame.GB_PER_GAME = 2.6
        xeon_frame.run_remote([BASE, WIDE], base + wide, xeon_frame.PARALLEL, "task230_x8")
        print("T230_JUDGE_DONE", flush=True)
    elif cmd == "decide":
        base = t229.checked_frames(logs, BASE, PREFIX, which=X8)
        new = t229.checked_frames(logs, WIDE, eqtime_prefix(wn), which=X8)
        total, per, per_set, bad = std_frame.delta_sets(new, base, "X8 eqtime prod")
        if bad:
            raise SystemExit(f"arms do not pair: {bad}")
        lo, hi = total["ci95"]
        verdict = "HELPS_AT_X8" if lo > 0 else "HURTS_AT_X8" if hi < 0 else "NOT_SHOWN"
        res = dict(nodes=dict(F204=NODES, F512=wn, r_prod=rr["r_prod"], anchors=X8),
                   eqtime=dict(pooled=total, per_anchor=per, per_set=per_set), verdict=verdict,
                   trend=TREND, nps_ratio_x8=nps_ratio(logs, wn))
        (logs / "task230_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"T230_DELTA X8 eqtime F512 - F204 = {total['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}] "
              + " ".join(f"{k}={v['delta_elo']:+.1f}" for k, v in per.items())
              + " sets " + " ".join(f"{k}={v['delta_elo']:+.1f}" for k, v in per_set.items()), flush=True)
        print(f"T230_VERDICT {verdict} (trend {', '.join(f'{k} {v:+.1f}' for k, v in TREND)}; "
              f"nps ratio at X8 {res['nps_ratio_x8']:.3f})", flush=True)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
