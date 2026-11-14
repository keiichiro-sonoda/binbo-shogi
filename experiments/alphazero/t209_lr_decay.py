#!/usr/bin/env python3
"""Task 209: linear LR decay over the whole continued run (reports/task209_lr_decay.md; Codex r4 rank 2, r5 rank 2).

Arm (fixed before running): task209_WSD = Task 207's control task207_C with only the LR changed - from
task200_D16w_lazy's final weights (fresh optimizer state), Suisho5 chunks 0-1 as 8 ranges, 1 epoch, lambda 1, batch 1024,
Factorizer, mirror, QAT, --fast, lazy Adam, the same trainer seed, final weights; LR 6e-5 decayed linearly to 6e-7 over
every update (--lr-schedule wsd --lr-decay-frac 1 --lr-min-frac 0.01) instead of 6e-5 constant.
Judged on the Task 203b yardsticks, pooled 3 sets: WSD - task207_C. CI low > 0 -> DECAY_HELPS (a later task finishes
both arms with the same F204 finish to see whether the gain survives), CI high < 0 -> DECAY_HURTS, else DECAY_NOT_SHOWN
(no sweep of the decay). Judging starts after Task 207 has its verdict (task207_C's frame is reused, and the local
judging budget of 4 games is not exceeded).
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t199_lazy as t199  # noqa: E402
import xeon_frame  # noqa: E402
from t194_scale import ensure_chunks, judge_workers  # noqa: E402
from t207_result_mix import BASE, delta  # noqa: E402

TAG = "task209"
CONTROL = "task207_C"
NAME = f"{TAG}_WSD"


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    t199.SPLIT[NAME] = 4
    t199.train(py, data, logs, repo, env, NAME, ensure_chunks(data, 2, {}), 1,
               ["--lazy-ft-adam", "--init-weights", data / "models" / BASE / "nnue_final.pt",
                "--lr-schedule", "wsd", "--lr-decay-frac", "1", "--lr-min-frac", "0.01"])
    while not (logs / "task207_results.json").exists():
        time.sleep(300)
    todo, got, errors = queue.Queue(), {}, []
    done, threads = judge_workers(todo, got, errors)
    todo.put(NAME)
    done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    control, failures = xeon_frame.remote_measure_sets(CONTROL)   # played by Task 207: nothing to play
    failures = list(failures) + got[NAME][1]
    res, bad = delta(got[NAME][0], control, f"WSD - {CONTROL}")
    failures += bad
    lo, hi = res["pooled"]["ci95"]
    verdict = "INVALID" if failures else ("DECAY_HELPS" if lo > 0 else "DECAY_HURTS" if hi < 0 else "DECAY_NOT_SHOWN")
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "result": res, "failures": failures},
                                                         indent=1, default=str), encoding="utf-8")
    print(f"T209_VERDICT {verdict} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
