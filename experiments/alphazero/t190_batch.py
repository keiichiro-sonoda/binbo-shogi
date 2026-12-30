#!/usr/bin/env python3
"""Task 190: can the student recipe train with a larger batch? (reports/task190_batch.md)

At batch 1024 the fast trainer reads ~112k rows/s; 4096 reads ~284k and 16384 ~640k (10/26 bench, 8M rows, same
GPU). If a large batch keeps the strength, every later run (more data, more passes, other losses) gets 2.5-6x cheaper.
Arms (fixed before running): the Task 145 student's recipe on the same 63.95M rows (chunk A, work/task188/chunk_a.json,
from scratch, Factorizer, mirror, QAT, --fast, 12 epochs, constant lr, final weights); only batch and lr change:
  b16k_lr24      batch 16384, lr 2.4e-4 (6e-5 x sqrt(16))
  b16k_lr48      batch 16384, lr 4.8e-4 (x 8)
  b4k_lr12       batch 4096,  lr 1.2e-4 (x sqrt(4))
  b16k_lr24_e36  batch 16384, lr 2.4e-4, 36 epochs (descriptive: do more passes help at the large batch?)
Judged raw against task145_suisho5_student_final (batch 1024, lr 6e-5, 12 epochs) with the Task 186 yardsticks,
pooled 3 sets, on the Xeon. Rule: the better of the two 16k arms (by point estimate) is BATCH_OK if its point estimate
is >= -5 Elo and nothing failed; else b4k_lr12 under the same rule; else KEEP_1024.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
import xeon_frame  # noqa: E402
from t147_self_relabel_train import export  # noqa: E402
from t179_refinish import parallel  # noqa: E402

TAG = "task190"
STUDENT = "task145_suisho5_student_final"
ARMS = {"b16k_lr24": (16384, "2.4e-4", 12), "b16k_lr48": (16384, "4.8e-4", 12),
        "b4k_lr12": (4096, "1.2e-4", 12), "b16k_lr24_e36": (16384, "2.4e-4", 36)}
MARGIN = -5.0


def train(py, data, logs, repo, env, name, batch, lr, epochs):
    out = data / "models" / name
    if not (out / "history.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        print(f"=== T190 STAGE train {name} ===", flush=True)
        t106.run([py, "-m", "trainer.train_nnue", data / t129.QS64, "--out", out, "--manifest",
                  data / "work/task188/chunk_a.json", "--qat", "--qat-tie", "--feature-dim", "256", "--hidden-dim", "32",
                  "--batch", str(batch), "--scale-cp", "600", "--lr", lr, "--epochs", str(epochs), "--factorize",
                  "--augment-mirror", "--mirror-cache", data / t129.MIRROR_CACHE, "--fast", "--checkpoint-minutes", "10",
                  "--resume"], logs / f"{name}.log", cwd=repo, env=env)
    failures = export(name, out, "nnue_final.pt", data, logs, py, repo, env)
    if failures:
        raise RuntimeError(f"export gate failed: {failures}")


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    print(f"T190_ANCHORS {std_frame.ANCHORS_TASK203}", flush=True)
    got, threads = {}, []
    for arm, (batch, lr, epochs) in ARMS.items():
        name = f"{TAG}_{arm}"
        train(py, data, logs, repo, env, name, batch, lr, epochs)
        # judge on the Xeon while the GPU trains the next arm (the Xeon lock serialises the arms)
        th = threading.Thread(target=lambda a=arm, n=name: got.update(parallel({a: lambda: xeon_frame.remote_measure_sets(n)})))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    if set(got) != set(ARMS):
        raise RuntimeError(f"judging failed for {sorted(set(ARMS) - set(got))}")
    base, failures = xeon_frame.remote_measure_sets(STUDENT)
    failures = list(failures)
    results = {}
    for arm in ARMS:
        cand, bad = got[arm]
        total, per, per_set, bad2 = std_frame.delta_sets(cand, base, f"({TAG}_{arm} - {STUDENT})")
        failures += bad + bad2
        results[arm] = {"pooled": total, "per_anchor": per, "per_set": per_set}
        print(f"T190_DELTA ({arm} - student) pooled={total['delta_elo']:+.2f} ci={[round(v, 2) for v in total['ci95']]} "
              + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items()), flush=True)
    verdict = "INVALID" if failures else "KEEP_1024"
    if not failures:
        best16 = max(("b16k_lr24", "b16k_lr48"), key=lambda a: results[a]["pooled"]["delta_elo"])
        for arm in (best16, "b4k_lr12"):
            if results[arm]["pooled"]["delta_elo"] >= MARGIN:
                verdict = f"BATCH_OK {arm}"
                break
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "results": results,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T190_VERDICT {verdict} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
