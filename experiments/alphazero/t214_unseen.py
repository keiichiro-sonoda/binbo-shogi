#!/usr/bin/env python3
"""Task 214: continue the base on Suisho5 chunks it has never seen (reports/task214_unseen.md; Codex r7 rank 3).

Arms (fixed before running): Task 207's control task207_C and Task 209's task209_WSD with only the data changed -
Suisho5 chunks 17-18 (127.9M rows never used by any base; Task 212) instead of chunks 0-1 (already seen twice). From
task200_D16w_lazy's final weights (fresh optimizer state), each file read as 4 ranges, 1 epoch, lambda 1, batch 1024,
Factorizer, mirror, QAT, --fast, lazy Adam, the same trainer seed, final weights:
  task214_U    lr 6e-5 constant                      (control task207_C)
  task214_UD   lr 6e-5 -> 6e-7 linear over every update (control task209_WSD)
Then the F204 finish (work/task205/F204.json, constant lr 1e-5, 2 epochs; the same finish as Task 210) on each:
  task214_FU   from task214_U    (control task210_FC)
  task214_FUD  from task214_UD   (control task210_FW)
Judged on the Task 203b yardsticks, pooled 3 sets; per comparison CI low > 0 -> HELPS, CI high < 0 -> HURTS, else
NOT_SHOWN:
  DATA_CONST    U - C        new data instead of seen data, constant LR
  DATA_DECAY    UD - WSD     new data instead of seen data, decayed LR
  DECAY_UNSEEN  UD - U       decay on new data (does the Task 209 gain need seen data?)
  FIN_CONST     FU - FC      and   FIN_DECAY  FUD - FW     (does the data gain survive the finish?)
Candidate: the finished arm with the larger pooled point estimate against task205_F204; CI low > 0 -> confirmation on
conf214 (spaced_set(20314000)) with the routine anchors and micro, both arms; both pooled point estimates positive ->
ADOPT_CANDIDATE (adoption is the author's call), else NOT_CONFIRMED. No sweep; no more chunks unless a later task says so.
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
from t194_scale import chunk_dir, judge_workers  # noqa: E402
from t202_finish import train as finish  # noqa: E402
from t207_result_mix import BASE, delta  # noqa: E402

TAG = "task214"
CHUNKS = (17, 18)
DECAY = ["--lr-schedule", "wsd", "--lr-decay-frac", "1", "--lr-min-frac", "0.01"]
BASES = {f"{TAG}_U": [], f"{TAG}_UD": DECAY}
FINISHED = {f"{TAG}_FU": f"{TAG}_U", f"{TAG}_FUD": f"{TAG}_UD"}
PAIRS = [("DATA_CONST", f"{TAG}_U", "task207_C"), ("DATA_DECAY", f"{TAG}_UD", "task209_WSD"),
         ("DECAY_UNSEEN", f"{TAG}_UD", f"{TAG}_U"), ("FIN_CONST", f"{TAG}_FU", "task210_FC"),
         ("FIN_DECAY", f"{TAG}_FUD", "task210_FW")]
CAND = "task205_F204"
CONF = {"conf214": std_frame.spaced_set(20314000)}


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
    paths = [chunk_dir(data) / f"suisho5_c{i:03d}.bin" for i in CHUNKS]   # pulled and sha256-checked beforehand
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise RuntimeError(f"chunks not on disk: {missing}")
    init = data / "models" / BASE / "nnue_final.pt"
    todo, got, errors = queue.Queue(), {}, []
    done, threads = judge_workers(todo, got, errors)
    try:
        for name, extra in BASES.items():
            t199.SPLIT[name] = 4
            t199.train(py, data, logs, repo, env, name, paths, 1, ["--lazy-ft-adam", "--init-weights", init, *extra])
            todo.put(name)
        for name, base in FINISHED.items():
            finish(py, data, logs, repo, env, name, data / "work/task205/F204.json", base)
            todo.put(name)
    finally:
        done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    failures = [b for n in got for b in got[n][1]]
    frames = {n: got[n][0] for n in got}
    for name in ("task207_C", "task209_WSD", "task210_FC", "task210_FW", CAND):   # played before: nothing to play
        frames[name], bad = xeon_frame.remote_measure_sets(name)
        failures += bad
    results, verdicts = {}, {}
    for key, a, b in PAIRS:
        results[key], bad = delta(frames[a], frames[b], f"{a} - {b}")
        failures += bad
        verdicts[key] = call(*results[key]["pooled"]["ci95"])
    for name in FINISHED:
        results[f"{name}-F204"], bad = delta(frames[name], frames[CAND], f"{name} - {CAND}")
        failures += bad
    best = max(FINISHED, key=lambda n: results[f"{n}-F204"]["pooled"]["delta_elo"])
    adopt = "KEEP F204"
    if not failures and results[f"{best}-F204"]["pooled"]["ci95"][0] > 0:
        conf = {}
        for which, label in ((None, "routine"), (std_frame.CONFIRM_ANCHORS_TASK203, "micro")):
            pair = parallel({"cand": lambda w=which: xeon_frame.remote_measure_sets(best, sets=CONF, which=w),
                             "base": lambda w=which: xeon_frame.remote_measure_sets(CAND, sets=CONF, which=w)})
            (cc, b1), (cb, b2) = pair["cand"], pair["base"]
            ct, cper, _ps, b3 = std_frame.delta_sets(cc, cb, f"confirm {label} ({best} - {CAND})")
            failures += b1 + b2 + b3
            conf[label] = {"pooled": ct, "per_anchor": cper}
            print(f"T214_CONFIRM {label} pooled={ct['delta_elo']:+.2f} ci={[round(v, 2) for v in ct['ci95']]}", flush=True)
        results["confirm"] = conf
        adopt = (f"ADOPT_CANDIDATE {best}" if all(conf[k]["pooled"]["delta_elo"] > 0 for k in conf)
                 else f"NOT_CONFIRMED {best}")
    if failures:
        verdicts = {k: "INVALID" for k in verdicts}
        adopt = "INVALID"
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdicts": verdicts, "adopt": adopt, "results": results,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T214_VERDICT {' '.join(f'{k}={v}' for k, v in verdicts.items())} {adopt} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
