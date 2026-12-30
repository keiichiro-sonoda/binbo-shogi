#!/usr/bin/env python3
"""Task 210: does Task 209's LR-decay gain survive the finish? (reports/task210_decay_finish.md)

Arms (fixed before running): the same finish as Task 205's F204 (work/task205/F204.json = Task 204's self-play masked to
9,770,993 rows + P, 30% result premixed, lr 1e-5, 2 epochs, batch 1024, Factorizer, mirror, QAT, --fast, lazy Adam,
lambda 1) applied to
  task210_FC  from task207_C    (constant LR continuation)
  task210_FW  from task209_WSD  (linearly decayed LR continuation)
Judged on the Task 203b yardsticks, pooled 3 sets: FW - FC. CI low > 0 -> DECAY_SURVIVES, CI high < 0 -> DECAY_LOST,
else DECAY_NOT_SHOWN. Then FW - task205_F204 (the current candidate, frame reused): CI low > 0 -> confirmation on
conf210 (spaced_set(20310000)) with the routine anchors and micro, both arms; both pooled point estimates positive ->
ADOPT_CANDIDATE FW (adoption is the author's call), else NOT_CONFIRMED FW. Otherwise the candidate stays F204.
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

TAG = "task210"
CAND = "task205_F204"
ARMS = {f"{TAG}_FC": "task207_C", f"{TAG}_FW": "task209_WSD"}
CONF = {"conf210": std_frame.spaced_set(20310000)}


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
            train(py, data, logs, repo, env, name, manifest, base)
            todo.put(name)
    finally:
        done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    fc, fw = (got[n][0] for n in ARMS)
    failures = [b for n in ARMS for b in got[n][1]]
    cand, bad = xeon_frame.remote_measure_sets(CAND)   # Task 205's frame: nothing to play
    failures += bad
    results = {}
    results["FW-FC"], bad = delta(fw, fc, "FW - FC")
    failures += bad
    results["FW-F204"], bad = delta(fw, cand, f"FW - {CAND}")
    failures += bad
    lo, hi = results["FW-FC"]["pooled"]["ci95"]
    verdict = "DECAY_SURVIVES" if lo > 0 else "DECAY_LOST" if hi < 0 else "DECAY_NOT_SHOWN"
    adopt = "KEEP F204"
    if not failures and results["FW-F204"]["pooled"]["ci95"][0] > 0:
        name, conf = f"{TAG}_FW", {}
        for which, label in ((None, "routine"), (std_frame.CONFIRM_ANCHORS_TASK203, "micro")):
            pair = parallel({"cand": lambda w=which: xeon_frame.remote_measure_sets(name, sets=CONF, which=w),
                             "base": lambda w=which: xeon_frame.remote_measure_sets(CAND, sets=CONF, which=w)})
            (cc, b1), (cb, b2) = pair["cand"], pair["base"]
            ct, cper, _ps, b3 = std_frame.delta_sets(cc, cb, f"confirm {label} ({name} - {CAND})")
            failures += b1 + b2 + b3
            conf[label] = {"pooled": ct, "per_anchor": cper}
            print(f"T210_CONFIRM {label} pooled={ct['delta_elo']:+.2f} ci={[round(v, 2) for v in ct['ci95']]}", flush=True)
        results["confirm"] = conf
        adopt = "ADOPT_CANDIDATE FW" if all(conf[k]["pooled"]["delta_elo"] > 0 for k in conf) else "NOT_CONFIRMED FW"
    if failures:
        verdict = adopt = "INVALID"
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "adopt": adopt, "results": results,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T210_VERDICT {verdict} {adopt} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
