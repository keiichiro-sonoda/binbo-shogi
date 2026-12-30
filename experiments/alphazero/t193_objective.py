#!/usr/bin/env python3
"""Task 193: train the student in win-rate space instead of clamped centipawns? (reports/task193_objective.md)

Task 051 (2M rows, a small net, Gikou labels) chose the cp objective and said to revisit after scaling the data. The
Suisho5 data differs a lot: 25% of its rows have |score| > 3000 (the cp objective clamps them to +-2000 and still spends
capacity on them), every row has a decided game result (+-1, no draws), and sign(score) agrees with it on 76%.
Arms (fixed before running), all exactly Task 190's b16k_lr24 (chunk A, from scratch, batch 16384, lr 2.4e-4, 12 epochs,
Factorizer, mirror, QAT, --fast, final weights) except the objective:
  wdl10  --objective wdl --wdl-lambda 1.0   (MSE on sigmoid(eval/600), eval only)
  wdl07  --objective wdl --wdl-lambda 0.7   (30% of the target from the game result)
Control: task190_b16k_lr24 (cp, Huber 600, clamp 2000). Judged raw with the Task 186 yardsticks, pooled 3 sets, on the
Xeon. Rule: an arm whose 95% CI low (arm - control) > 0 is WDL_HELPS (the better point estimate if both); else CP_HOLDS.
Descriptive: each arm - task145_suisho5_student_final. Starts training only after Task 190 has trained its last arm.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
import xeon_frame  # noqa: E402
from t147_self_relabel_train import export  # noqa: E402
from t179_refinish import parallel  # noqa: E402

TAG = "task193"
CONTROL = "task190_b16k_lr24"
STUDENT = "task145_suisho5_student_final"
ARMS = {"wdl10": ["--objective", "wdl", "--wdl-lambda", "1.0"], "wdl07": ["--objective", "wdl", "--wdl-lambda", "0.7"]}
GPU_FREE = "models/task190_b16k_lr24_e36/history.json"   # Task 190's last arm


def train(py, data, logs, repo, env, name, extra):
    out = data / "models" / name
    if not (out / "history.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        print(f"=== T193 STAGE train {name} ===", flush=True)
        t106.run([py, "-m", "trainer.train_nnue", data / t129.QS64, "--out", out, "--manifest",
                  data / "work/task188/chunk_a.json", "--qat", "--qat-tie", "--feature-dim", "256", "--hidden-dim", "32",
                  "--batch", "16384", "--scale-cp", "600", "--lr", "2.4e-4", "--epochs", "12", *extra, "--factorize",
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
    while not (data / GPU_FREE).exists():
        time.sleep(120)
    print(f"T193_ANCHORS {std_frame.ANCHORS_TASK203}", flush=True)
    got, threads = {}, []
    for arm, extra in ARMS.items():
        name = f"{TAG}_{arm}"
        train(py, data, logs, repo, env, name, extra)
        th = threading.Thread(target=lambda a=arm, n=name: got.update(parallel({a: lambda: xeon_frame.remote_measure_sets(n)})))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    if set(got) != set(ARMS):
        raise RuntimeError(f"judging failed for {sorted(set(ARMS) - set(got))}")
    control, failures = xeon_frame.remote_measure_sets(CONTROL)
    student, bad = xeon_frame.remote_measure_sets(STUDENT)
    failures = list(failures) + list(bad)
    results = {}
    for arm in ARMS:
        cand, bad = got[arm]
        total, per, per_set, bad2 = std_frame.delta_sets(cand, control, f"({TAG}_{arm} - {CONTROL})")
        desc = std_frame.delta_sets(cand, student, f"({TAG}_{arm} - {STUDENT})")[0]
        failures += bad + bad2
        results[arm] = {"pooled": total, "per_anchor": per, "per_set": per_set, "vs_student": desc}
        print(f"T193_DELTA ({arm} - cp control) pooled={total['delta_elo']:+.2f} "
              f"ci={[round(v, 2) for v in total['ci95']]} "
              + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items())
              + f" | vs student {desc['delta_elo']:+.1f}", flush=True)
    ok = [a for a in ARMS if results[a]["pooled"]["ci95"][0] > 0]
    verdict = "INVALID" if failures else (
        f"WDL_HELPS {max(ok, key=lambda a: results[a]['pooled']['delta_elo'])}" if ok else "CP_HOLDS")
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "results": results,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T193_VERDICT {verdict} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
