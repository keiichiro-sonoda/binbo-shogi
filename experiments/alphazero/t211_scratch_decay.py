#!/usr/bin/env python3
"""Task 211: build the base from scratch with the LR decayed linearly over the whole run (reports/task211_scratch_decay.md;
Codex r6 first rank).

Arms (fixed before running):
  task211_D16d  = task200_D16w_lazy's exact command (Suisho5 chunks 0-15 as 64 ranges, 2 epochs, lazy Adam, lambda 1,
                  batch 1024, Factorizer, mirror, QAT, --fast, the same trainer seed) with only the LR changed: 6e-5
                  decayed linearly to 6e-7 over every update of both epochs (--lr-schedule wsd --lr-decay-frac 1
                  --lr-min-frac 0.01) instead of 6e-5 constant.
  task211_F     = task211_D16d + the same finish as Task 205's F204 (work/task205/F204.json).
Judged on the Task 203b yardsticks, pooled 3 sets: F - task205_F204 (F204 = D16w_lazy + the same finish, frame reused).
CI low > 0 -> confirmation on conf211 (spaced_set(20311000)) with the routine anchors and micro, both arms; both pooled
point estimates positive -> ADOPT_CANDIDATE F (adoption is the author's call), else NOT_CONFIRMED F. CI high < 0 ->
DECAY_WORSE (keep the constant LR for scratch bases), else NOT_SHOWN. No sweep of the decay either way.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t199_lazy as t199  # noqa: E402
import xeon_frame  # noqa: E402
from t179_refinish import parallel  # noqa: E402
from t194_scale import ensure_chunks, judge_workers  # noqa: E402
from t202_finish import train as finish  # noqa: E402
from t207_result_mix import delta  # noqa: E402

TAG = "task211"
CAND = "task205_F204"
BASE = f"{TAG}_D16d"
NAME = f"{TAG}_F"
CONF = {"conf211": std_frame.spaced_set(20311000)}


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    t199.SPLIT[BASE] = 4
    t199.train(py, data, logs, repo, env, BASE, ensure_chunks(data, 16, {}), 2,
               ["--lazy-ft-adam", "--lr-schedule", "wsd", "--lr-decay-frac", "1", "--lr-min-frac", "0.01"])
    finish(py, data, logs, repo, env, NAME, data / "work/task205/F204.json", BASE)
    todo, got, errors = queue.Queue(), {}, []
    done, threads = judge_workers(todo, got, errors)
    todo.put(NAME)
    done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    cand, failures = xeon_frame.remote_measure_sets(CAND)   # Task 205's frame: nothing to play
    failures = list(failures) + got[NAME][1]
    results = {}
    results["F-F204"], bad = delta(got[NAME][0], cand, f"F - {CAND}")
    failures += bad
    lo, hi = results["F-F204"]["pooled"]["ci95"]
    verdict = "DECAY_WORSE" if hi < 0 else "NOT_SHOWN"
    if not failures and lo > 0:
        conf = {}
        for which, label in ((None, "routine"), (std_frame.CONFIRM_ANCHORS_TASK203, "micro")):
            pair = parallel({"cand": lambda w=which: xeon_frame.remote_measure_sets(NAME, sets=CONF, which=w),
                             "base": lambda w=which: xeon_frame.remote_measure_sets(CAND, sets=CONF, which=w)})
            (cc, b1), (cb, b2) = pair["cand"], pair["base"]
            ct, cper, _ps, b3 = std_frame.delta_sets(cc, cb, f"confirm {label} ({NAME} - {CAND})")
            failures += b1 + b2 + b3
            conf[label] = {"pooled": ct, "per_anchor": cper}
            print(f"T211_CONFIRM {label} pooled={ct['delta_elo']:+.2f} ci={[round(v, 2) for v in ct['ci95']]}", flush=True)
        results["confirm"] = conf
        verdict = "ADOPT_CANDIDATE F" if all(conf[k]["pooled"]["delta_elo"] > 0 for k in conf) else "NOT_CONFIRMED F"
    if failures:
        verdict = "INVALID"
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "results": results, "failures": failures},
                                                         indent=1, default=str), encoding="utf-8")
    print(f"T211_VERDICT {verdict} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
