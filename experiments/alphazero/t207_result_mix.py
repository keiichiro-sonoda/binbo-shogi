#!/usr/bin/env python3
"""Task 207: mix the public teacher's game results into the base training (reports/task207_result_mix.md;
Codex r4 rank 3).

Arms (fixed before running), both continued from task200_D16w_lazy's final weights (its Adam state is gone, so both
start a fresh optimizer state), Suisho5 chunks 0-1 (127.9M rows, each file read as 4 ranges of 15,987,500 rows),
1 epoch, lr 6e-5 constant, batch 1024, win-rate objective, Factorizer, mirror, QAT, --fast, lazy Adam, the same
trainer seed, final weights:
  task207_C    lambda 1   (target = sigmoid(eval/600)); also the constant-LR control for a later LR-decay task
  task207_W07  lambda 0.7 (target = 0.7 sigmoid(eval/600) + 0.3 result; every row of chunks 0-1 has a result)
Judged on the Task 203b yardsticks, pooled 3 sets: W07 - C. CI low > 0 -> MIX_HELPS, CI high < 0 -> MIX_HURTS,
else MIX_NOT_SHOWN. Descriptive: C - task202_D16_new and W07 - task202_D16_new (unfinished bases vs the adopted eval).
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
from t194_scale import ensure_chunks, judge_workers  # noqa: E402

TAG = "task207"
BASE = "task200_D16w_lazy"
ADOPTED = "task202_D16_new"
ARMS = {f"{TAG}_C": "1.0", f"{TAG}_W07": "0.7"}


def delta(a, b, label):
    total, per, _ps, bad = std_frame.delta_sets(a, b, label)
    print(f"T207_DELTA {label} pooled={total['delta_elo']:+.2f} ci={[round(v, 2) for v in total['ci95']]} "
          + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items()), flush=True)
    return {"pooled": total, "per_anchor": per}, bad


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    init = data / "models" / BASE / "nnue_final.pt"
    todo, got, errors = queue.Queue(), {}, []
    done, threads = judge_workers(todo, got, errors)
    try:
        for name, lam in ARMS.items():
            t199.SPLIT[name] = 4
            t199.train(py, data, logs, repo, env, name, ensure_chunks(data, 2, {}), 1,
                       ["--lazy-ft-adam", "--init-weights", init, "--wdl-lambda", lam])
            todo.put(name)
    finally:
        done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    adopted, failures = xeon_frame.remote_measure_sets(ADOPTED)   # Task 203b's frame: nothing to play
    failures = list(failures)
    c, w = (got[n][0] for n in ARMS)
    for n in ARMS:
        failures += got[n][1]
    results = {}
    for key, a, b, label in (("W07-C", w, c, "W07 - C"), ("C-adopted", c, adopted, f"C - {ADOPTED}"),
                             ("W07-adopted", w, adopted, f"W07 - {ADOPTED}")):
        results[key], bad = delta(a, b, label)
        failures += bad
    lo, hi = results["W07-C"]["pooled"]["ci95"]
    verdict = "INVALID" if failures else ("MIX_HELPS" if lo > 0 else "MIX_HURTS" if hi < 0 else "MIX_NOT_SHOWN")
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "results": results,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T207_VERDICT {verdict} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
