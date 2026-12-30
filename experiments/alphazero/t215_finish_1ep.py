#!/usr/bin/env python3
"""Task 215: finish for 1 epoch instead of 2 (reports/task215_finish_1ep.md; Codex r8 rank 1, reports/strategy_codex_r8.md).

Arms (fixed before running): the F204 finish (work/task205/F204.json, same rows, constant lr 1e-5, batch 1024,
Factorizer, mirror, QAT, --fast, lazy Adam, lambda 1, same trainer seed, final weights) with only the epochs changed,
2 -> 1:
  task215_F1   from task200_D16w_lazy  (control task205_F204, the 2-epoch finish on the same base)
  task215_F1d  from task211_D16d       (control task211_F, the 2-epoch finish on the same base)
Judged on the Task 203b yardsticks, pooled 3 sets; per comparison CI low > 0 -> HELPS, CI high < 0 -> HURTS, else
NOT_SHOWN:
  MAIN   F1d - task205_F204   CI low <= 0 -> stop rescuing the decayed base through the finish
  F1     F1 - task205_F204
  F1d2   F1d - task211_F
Descriptive: (F1d - F1) against the unfinished gap D16d - D16w_lazy (+28.7, Task 213): does a lighter finish keep it?
Candidate: the arm with the larger point estimate against F204; CI low > 0 -> confirmation on conf215
(spaced_set(20315000)) with the routine anchors and micro, both arms; both pooled point estimates positive ->
ADOPT_CANDIDATE (adoption is the author's call), else NOT_CONFIRMED. No sweep of epochs or LR.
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
import xeon_frame  # noqa: E402
from t179_refinish import parallel  # noqa: E402
from t194_scale import judge_workers  # noqa: E402
from t202_finish import train  # noqa: E402
from t207_result_mix import delta  # noqa: E402

TAG = "task215"
CAND = "task205_F204"
ARMS = {f"{TAG}_F1": "task200_D16w_lazy", f"{TAG}_F1d": "task211_D16d"}
ONE = ["--epochs", "1"]   # argparse keeps the last value: overrides the finish's "--epochs 2"
CONF = {"conf215": std_frame.spaced_set(20315000)}


def call(lo, hi):
    return "HELPS" if lo > 0 else "HURTS" if hi < 0 else "NOT_SHOWN"


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    manifest = data / "work/task205/F204.json"
    todo, got, errors = queue.Queue(), {}, []
    done, threads = judge_workers(todo, got, errors)
    try:
        for name, base in ARMS.items():
            train(py, data, logs, repo, env, name, manifest, base, ONE)
            hist = json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))["history"]
            if len(hist) != 1:
                raise RuntimeError(f"{name}: {len(hist)} epochs, expected 1")
            print(f"T215_TRAINED {name} val={hist[-1]['val_loss']:.6f}", flush=True)
            todo.put(name)
    finally:
        done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    failures = [b for n in got for b in got[n][1]]
    frames = {n: got[n][0] for n in got}
    for name in (CAND, "task211_F", "task200_D16w_lazy", "task211_D16d"):   # played before: nothing to play
        frames[name], bad = xeon_frame.remote_measure_sets(name)
        failures += bad
    results, verdicts = {}, {}
    for key, a, b in (("MAIN", f"{TAG}_F1d", CAND), ("F1", f"{TAG}_F1", CAND), ("F1d2", f"{TAG}_F1d", "task211_F")):
        results[key], bad = delta(frames[a], frames[b], f"{a} - {b}")
        failures += bad
        verdicts[key] = call(*results[key]["pooled"]["ci95"])
    for key, a, b in (("finished_gap", f"{TAG}_F1d", f"{TAG}_F1"), ("base_gap", "task211_D16d", "task200_D16w_lazy")):
        results[key], bad = delta(frames[a], frames[b], f"{a} - {b} (descriptive)")
        failures += bad
    best = max(ARMS, key=lambda n: results["MAIN" if n.endswith("F1d") else "F1"]["pooled"]["delta_elo"])
    adopt = "KEEP F204"
    if not failures and results["MAIN" if best.endswith("F1d") else "F1"]["pooled"]["ci95"][0] > 0:
        conf = {}
        for which, label in ((None, "routine"), (std_frame.CONFIRM_ANCHORS_TASK203, "micro")):
            pair = parallel({"cand": lambda w=which: xeon_frame.remote_measure_sets(best, sets=CONF, which=w),
                             "base": lambda w=which: xeon_frame.remote_measure_sets(CAND, sets=CONF, which=w)})
            (cc, b1), (cb, b2) = pair["cand"], pair["base"]
            ct, cper, _ps, b3 = std_frame.delta_sets(cc, cb, f"confirm {label} ({best} - {CAND})")
            failures += b1 + b2 + b3
            conf[label] = {"pooled": ct, "per_anchor": cper}
            print(f"T215_CONFIRM {label} pooled={ct['delta_elo']:+.2f} ci={[round(v, 2) for v in ct['ci95']]}", flush=True)
        results["confirm"] = conf
        adopt = (f"ADOPT_CANDIDATE {best}" if all(conf[k]["pooled"]["delta_elo"] > 0 for k in conf)
                 else f"NOT_CONFIRMED {best}")
    if failures:
        verdicts = {k: "INVALID" for k in verdicts}
        adopt = "INVALID"
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdicts": verdicts, "adopt": adopt, "results": results,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T215_VERDICT {' '.join(f'{k}={v}' for k, v in verdicts.items())} {adopt} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
