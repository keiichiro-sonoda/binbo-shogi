#!/usr/bin/env python3
"""Task 201: does the win-rate-trained net want a smaller FV_SCALE? (reports/task201_fv_wdl.md)

On 3,000 never-trained Suisho5 positions (chunk 16), task194_D2w (win-rate objective) gives mid-range static evals
0.78x those of task188_S2 (cp objective) at FV_SCALE 16 (|eval| < 1500; its tails are larger instead). YaneuraOu's
pruning margins assume an eval scale, so the same net may play better scaled up. Arm (fixed before running):
task194_D2w at FV_SCALE 13 (evals x1.23, near S2's mid-range scale) vs the same net at 16 (Task 194's frame), Task 186
yardsticks, pooled 3 sets, on the Xeon. Rule: FV13_HELPS if the 95% CI low > 0, else FV16_HOLDS. Task 118 (an older
cp net): 12 was -52.5, 16 best.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import xeon_frame  # noqa: E402

NAME, FV = "task194_D2w", 13


def main():
    logs = std_frame.paths()[2]
    cand, bad = xeon_frame.remote_measure_sets(NAME, fv=FV)
    base, bad2 = xeon_frame.remote_measure_sets(NAME)
    total, per, per_set, bad3 = std_frame.delta_sets(cand, base, f"({NAME} FV{FV} - FV16)")
    failures = bad + bad2 + bad3
    verdict = "INVALID" if failures else ("FV13_HELPS" if total["ci95"][0] > 0 else "FV16_HOLDS")
    print(f"T201_DELTA FV{FV}-FV16 pooled={total['delta_elo']:+.2f} ci={[round(v, 2) for v in total['ci95']]} "
          + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items()), flush=True)
    (logs / "task201_results.json").write_text(json.dumps({"verdict": verdict, "pooled": total, "per_anchor": per,
                                                           "per_set": per_set, "failures": failures},
                                                          indent=1, default=str), encoding="utf-8")
    print(f"T201_VERDICT {verdict} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
