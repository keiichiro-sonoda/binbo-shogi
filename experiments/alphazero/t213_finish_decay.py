#!/usr/bin/env python3
"""Task 213: decay the finish's LR too, on both bases; judge the unfinished bases (reports/task213_finish_decay.md;
Codex r7 ranks 1-2, reports/strategy_codex_r7.md).

Arms (fixed before running): the F204 finish (work/task205/F204.json, same rows, lr 1e-5, 2 epochs, batch 1024,
Factorizer, mirror, QAT, --fast, lazy Adam, lambda 1, same trainer seed) with only the LR changed - 1e-5 decayed
linearly to 1e-7 over every update (--lr-schedule wsd --lr-decay-frac 1 --lr-min-frac 0.01) - applied to
  task213_FD   from task200_D16w_lazy  (control task205_F204, constant finish on the same base)
  task213_FDd  from task211_D16d       (control task211_F,    constant finish on the same base)
Also judged (no training): the unfinished bases task200_D16w_lazy and task211_D16d (Task 203b yardsticks have never
been played for them), queued first so the Xeon starts on them while the GPU trains.
Judged on the Task 203b yardsticks, pooled 3 sets:
  BASE  D16d - D16w_lazy   (exploratory: does the decayed base's lower loss show in play; it does not undo Task 211)
  FD    FD - F204          CI low > 0 -> confirmation on conf213 (spaced_set(20313000)) with the routine anchors and
                           micro, both arms; both pooled point estimates positive -> ADOPT_CANDIDATE FD (adoption is
                           the author's call), else NOT_CONFIRMED FD
  FDd   FDd - task211_F
Per comparison: CI low > 0 -> HELPS, CI high < 0 -> HURTS, else NOT_SHOWN. FD and FDd not both HELPS -> the finish
stays constant. No sweep of the end value or the curve.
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

TAG = "task213"
BASES = ["task200_D16w_lazy", "task211_D16d"]
ARMS = {f"{TAG}_FD": ("task200_D16w_lazy", "task205_F204"), f"{TAG}_FDd": ("task211_D16d", "task211_F")}
DECAY = ["--lr-schedule", "wsd", "--lr-decay-frac", "1", "--lr-min-frac", "0.01"]
CONF = {"conf213": std_frame.spaced_set(20313000)}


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
        for name in BASES:
            todo.put(name)
        for name, (base, _control) in ARMS.items():
            train(py, data, logs, repo, env, name, manifest, base, DECAY)
            last = json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))
            lr = last["history"][-1]["lr"] if isinstance(last, dict) else last[-1]["lr"]
            if not lr <= 1.01e-7:
                raise RuntimeError(f"{name}: final lr {lr} is not the decayed end value")
            print(f"T213_TRAINED {name} final_lr={lr:g}", flush=True)
            todo.put(name)
    finally:
        done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    failures = [b for n in got for b in got[n][1]]
    results, verdicts = {}, {}
    results["BASE"], bad = delta(got["task211_D16d"][0], got["task200_D16w_lazy"][0], "D16d - D16w_lazy")
    failures += bad
    verdicts["BASE"] = call(*results["BASE"]["pooled"]["ci95"])
    for name, (_base, control) in ARMS.items():
        ref, bad = xeon_frame.remote_measure_sets(control)   # played by Tasks 205 / 211: nothing to play
        failures += bad
        key = name.split("_")[-1]
        results[key], bad = delta(got[name][0], ref, f"{name} - {control}")
        failures += bad
        verdicts[key] = call(*results[key]["pooled"]["ci95"])
    adopt = "KEEP F204"
    if not failures and verdicts["FD"] == "HELPS":
        name, conf = f"{TAG}_FD", {}
        for which, label in ((None, "routine"), (std_frame.CONFIRM_ANCHORS_TASK203, "micro")):
            pair = parallel({"cand": lambda w=which: xeon_frame.remote_measure_sets(name, sets=CONF, which=w),
                             "base": lambda w=which: xeon_frame.remote_measure_sets("task205_F204", sets=CONF, which=w)})
            (cc, b1), (cb, b2) = pair["cand"], pair["base"]
            ct, cper, _ps, b3 = std_frame.delta_sets(cc, cb, f"confirm {label} ({name} - task205_F204)")
            failures += b1 + b2 + b3
            conf[label] = {"pooled": ct, "per_anchor": cper}
            print(f"T213_CONFIRM {label} pooled={ct['delta_elo']:+.2f} ci={[round(v, 2) for v in ct['ci95']]}", flush=True)
        results["confirm"] = conf
        adopt = "ADOPT_CANDIDATE FD" if all(conf[k]["pooled"]["delta_elo"] > 0 for k in conf) else "NOT_CONFIRMED FD"
    if failures:
        verdicts = {k: "INVALID" for k in verdicts}
        adopt = "INVALID"
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdicts": verdicts, "adopt": adopt, "results": results,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T213_VERDICT {' '.join(f'{k}={v}' for k, v in verdicts.items())} {adopt} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
