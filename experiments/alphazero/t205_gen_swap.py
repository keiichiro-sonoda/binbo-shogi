#!/usr/bin/env python3
"""Task 205: swap only the self-play generation of the finish (reports/task205_gen_swap.md; Codex r4 rank 1).

Arm (fixed before running):
  F204 = task200_D16w_lazy + Task 204's self-play (task202_D16_new vs itself), 30% result premixed like Task 202,
         kept to exactly 9,770,993 rows (the size of Task 196's self-play) by a fixed random mask (numpy seed 205),
         + P (Suisho5 validation 7.24M) -> 17,011,666 kept rows, the same finish recipe as Task 202 (lr 1e-5, 2 epochs,
         batch 1024, Factorizer, mirror, QAT, --fast, lazy Adam, wdl lambda 1).
Control: task202_D16_new (= the same base + Task 196's self-play (task188_S2_MR vs itself) + P), already trained by
Task 202 with the same trainer code; its Task 203b frame is the reference and is reused.
Judged on the Task 203b yardsticks, pooled 3 sets: F204 - task202_D16_new. CI low > 0 -> confirmation on conf205
(spaced_set(20304000)) with the routine anchors and micro; both pooled point estimates positive -> ADOPT_CANDIDATE
(replaces D16_new as the candidate; adoption is the author's call) and one more generation may be made from F204.
Otherwise NOT_SHOWN: no further generation. (F204 - its base is not played: the base has no Task 203b frame and
Task 202 already measured the finish gain.)
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import xeon_frame  # noqa: E402
from t172_build import dump, part_record, premix  # noqa: E402
from t179_refinish import parallel  # noqa: E402
from t194_scale import judge_workers  # noqa: E402
from t202_finish import delta, train  # noqa: E402
from trainer.multi_cache import FORMAT_MULTI, Manifest  # noqa: E402

TAG = "task205"
CONTROL = "task202_D16_new"
BASE = "task200_D16w_lazy"
KEEP = 9_770_993   # rows of Task 196's self-play in Task 202's F_new
CONF = {"conf205": std_frame.spaced_set(20304000)}


def build(data, work):
    """F204's manifest: Task 204's self-play (premixed like Task 202, masked to KEEP rows) + P from MR.json."""
    path = work / "F204.json"
    if path.exists():
        return path
    cache = data / "work/task204/cache"
    raw = np.load(cache / "train_evals.npy", mmap_mode="r")
    wdl = np.load(cache / "train_wdl.npy", mmap_mode="r")
    labels = work / "B204_result30.npy"
    if not labels.exists():
        out = np.lib.format.open_memmap(work / "B204_result30.tmp.npy", mode="w+", dtype=np.int16, shape=raw.shape)
        for start in range(0, len(raw), 65536):
            out[start:start + 65536] = premix(raw[start:start + 65536], wdl[start:start + 65536])
        out.flush()
        del out
        os.replace(work / "B204_result30.tmp.npy", labels)
    mask = work / "B204_keep.npy"
    if not mask.exists():
        keep = np.zeros(len(raw), dtype=np.bool_)
        keep[np.random.default_rng(205).choice(len(raw), KEEP, replace=False)] = True
        np.save(work / "B204_keep.tmp.npy", keep)
        os.replace(work / "B204_keep.tmp.npy", mask)
    mr = json.loads((data / "work/task182/MR.json").read_text(encoding="utf-8"))
    p = mr["parts"][2]
    b = part_record(cache, data / "work/task204/cache_compact", labels, len(raw), "train", mask, 0)
    dump(path, dict(format=FORMAT_MULTI, rows=b["rows"] + p["rows"], parts=[b, dict(p, offset=b["rows"])],
                    val=mr["val"], arm="F204",
                    provenance="B204: task202_D16_new selfplay (Task 204), 30% result premixed, "
                               f"{KEEP} rows kept (seed 205); P: Suisho5 validation 7.24M",
                    result_lambda_cli=1, result_mix=0.3))
    Manifest(path)
    return path


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    work = data / "work" / TAG
    work.mkdir(parents=True, exist_ok=True)
    name = f"{TAG}_F204"
    todo, got, errors = queue.Queue(), {}, []
    done, threads = judge_workers(todo, got, errors)
    try:
        train(py, data, logs, repo, env, name, build(data, work), BASE)
        todo.put(name)
    finally:
        done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    control, failures = xeon_frame.remote_measure_sets(CONTROL)   # Task 203b's frame: nothing to play
    failures = list(failures) + got[name][1]
    results = {}
    results["F204-control"], bad = delta(got[name][0], control, f"F204 - {CONTROL}")
    failures += bad
    verdict = "INVALID" if failures else "NOT_SHOWN"
    if not failures and results["F204-control"]["pooled"]["ci95"][0] > 0:
        conf = {}
        for which, label in ((None, "routine"), (std_frame.CONFIRM_ANCHORS_TASK203, "micro")):
            pair = parallel({"cand": lambda w=which: xeon_frame.remote_measure_sets(name, sets=CONF, which=w),
                             "base": lambda w=which: xeon_frame.remote_measure_sets(CONTROL, sets=CONF, which=w)})
            (cc, b1), (cb, b2) = pair["cand"], pair["base"]
            ct, cper, _ps, b3 = std_frame.delta_sets(cc, cb, f"confirm {label} ({name} - {CONTROL})")
            failures += b1 + b2 + b3
            conf[label] = {"pooled": ct, "per_anchor": cper}
            print(f"T205_CONFIRM {label} pooled={ct['delta_elo']:+.2f} ci={[round(v, 2) for v in ct['ci95']]}", flush=True)
        results["confirm"] = conf
        ok = all(conf[k]["pooled"]["delta_elo"] > 0 for k in conf)
        verdict = "INVALID" if failures else ("ADOPT_CANDIDATE F204" if ok else "NOT_CONFIRMED F204")
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "results": results,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T205_VERDICT {verdict} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
