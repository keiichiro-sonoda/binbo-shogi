#!/usr/bin/env python3
"""Tasks 199 + 200: lazy FT Adam (2.3x faster) judged by strength, then the data-scale arms with it.
(reports/task199_lazy_adam.md, reports/task200_scale_lazy.md)

Task 194 v2's runner was stopped after it started D2w (10/26 08:14) so that the next arms could use lazy Adam if it
holds; D2w (dense) keeps training and is exported/judged here. Every arm: batch 1024, lr 6e-5 constant, win-rate
objective (wdl, lambda 1), Factorizer, mirror, QAT, --fast, final weights, val = first 200,000 records of the Suisho5
validation file. Arms (fixed before running), in this order:
  task194_D2w        chunks 0-1 x 12 epochs, dense Adam (Task 194's control; already training)
  task199_D2w_lazy   the same with --lazy-ft-adam
  task200_D8w_lazy   chunks 0-7  x 3 epochs, lazy   (trained before Task 199's verdict; discarded if LAZY_WORSE)
  task200_D16w_lazy  chunks 0-15 x 2 epochs, lazy   (ditto; not started if the verdict is already LAZY_WORSE)
Judging: the Xeon, and this machine with CPU room left (at most 4 games, E-cores only, lowest priority) - 10/26: six
games here next to the trainer made the author's desktop lag, and the Xeon is not always available. The runner waits
for a trainer it finds already running for an arm (it was restarted while D2w_lazy trained).
Rules (pooled 3 sets, Task 186 yardsticks):
  Task 194:  D2w - task188_S2 (cp): WDL_HELPS if the 95% CI low > 0, else WDL_NOT_SHOWN.
  Task 199:  D2w_lazy - D2w: LAZY_OK if the point estimate >= -5 Elo (Task 190's bar), else LAZY_WORSE.
  Task 200 (only if LAZY_OK): D8w_lazy - D2w_lazy: SCALE_HELPS if the 95% CI low > 0, else SCALE_NOT_SHOWN.
  Descriptive: every arm - task188_S2, D16w_lazy - D8w_lazy.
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
import t106_filter as t106  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
import xeon_frame  # noqa: E402
from t147_self_relabel_train import export  # noqa: E402
from t194_scale import ensure_chunks, judge_workers, remote_table  # noqa: E402

S2 = "task188_S2"
COMMON = ["--qat", "--qat-tie", "--feature-dim", "256", "--hidden-dim", "32", "--batch", "1024", "--scale-cp", "600",
          "--lr", "6e-5", "--objective", "wdl", "--wdl-lambda", "1.0", "--factorize", "--augment-mirror", "--fast",
          "--checkpoint-minutes", "10", "--resume"]
LAZY = {"task199_D2w_lazy": (2, 12), "task200_D8w_lazy": (8, 3), "task200_D16w_lazy": (16, 2)}
# 10/26 14:00 (the author's desktop lagged: each 63.95M-row decode wrote ~9.5 GB through the page cache and pushed idle
# apps into swap): D16w_lazy reads every chunk file as 4 ranges of 15,987,500 rows (same records, same epochs, ~2.4 GB
# of scratch and ~3 GB of GPU memory per resident range).
SPLIT = {"task200_D16w_lazy": 4}


def running(out):
    """A trainer for this output dir is already running (e.g. left by a stopped runner)."""
    return subprocess.run(["pgrep", "-f", f"out {out} --psv"], capture_output=True).returncode == 0


def ranges(paths, split):
    if split == 1:
        return [str(p) for p in paths]
    step = 63_950_000 // split
    return [f"{p}:{i * step}:{63_950_000 if i == split - 1 else (i + 1) * step}" for p in paths for i in range(split)]


def train(py, data, logs, repo, env, name, paths, epochs, extra):
    out = data / "models" / name
    specs = ranges(paths, SPLIT.get(name, 1))
    while running(out):
        time.sleep(120)
    if not (out / "history.json").exists():
        while (data / "run/DISK_LOW").exists():
            print(f"T199_DISK_WAIT before training {name}", flush=True)
            time.sleep(300)
        out.mkdir(parents=True, exist_ok=True)
        print(f"=== T199 STAGE train {name} ({len(paths)} chunks as {len(specs)} ranges x {epochs} epochs) ===",
              flush=True)
        val = data / "public/nodchip_suisho5_depth9/shuffled.bin"
        t106.run([py, "-m", "trainer.train_nnue", "--out", out, "--psv-chunks", ",".join(specs),
                  "--val-psv", f"{val}:0:200000", "--val-every-chunks", str(max(1, len(specs) // 2)),
                  "--epochs", str(epochs), "--mirror-cache", data / t129.MIRROR_CACHE, *COMMON, *extra],
                 logs / f"{name}.log", cwd=repo, env=env)
    (out / "train_state.pt").unlink(missing_ok=True)
    failures = export(name, out, "nnue_final.pt", data, logs, py, repo, env)
    if failures:
        raise RuntimeError(f"export gate failed: {failures}")


def delta(a, b, label):
    total, per, _ps, bad = std_frame.delta_sets(a, b, label)
    print(f"T199_DELTA {label} pooled={total['delta_elo']:+.2f} ci={[round(v, 2) for v in total['ci95']]} "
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
    d2w = data / "models/task194_D2w"
    while not (d2w / "history.json").exists() or running(d2w):
        time.sleep(120)
    todo, got, errors = queue.Queue(), {}, []
    done, threads = judge_workers(todo, got, errors)
    results, failures, verdicts = {}, [], {}

    def judged(*names):
        while not all(n in got for n in names) and not errors:
            time.sleep(60)
        if errors:
            raise RuntimeError(f"judging failed: {errors}")
        return [got[n][0] for n in names]

    try:
        train(py, data, logs, repo, env, "task194_D2w", ensure_chunks(data, 2, {}), 12, [])
        todo.put("task194_D2w")
        train(py, data, logs, repo, env, "task199_D2w_lazy", ensure_chunks(data, 2, {}), 12, ["--lazy-ft-adam"])
        todo.put("task199_D2w_lazy")
        table = remote_table()
        for name in ("task200_D8w_lazy", "task200_D16w_lazy"):
            if verdicts.get("task199", "").startswith("LAZY_WORSE"):
                break
            k, epochs = LAZY[name]
            k = min(k, len(table))
            train(py, data, logs, repo, env, name, ensure_chunks(data, k, table), epochs, ["--lazy-ft-adam"])
            todo.put(name)
            if "task199" not in verdicts and all(n in got for n in ("task194_D2w", "task199_D2w_lazy")):
                a, b = judged("task199_D2w_lazy", "task194_D2w")
                r, bad = delta(a, b, "D2w_lazy - D2w")
                failures += bad
                results["task199"] = r
                verdicts["task199"] = "LAZY_OK" if r["pooled"]["delta_elo"] >= -5 else "LAZY_WORSE"
                print(f"T199_VERDICT {verdicts['task199']}", flush=True)
    finally:
        done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    s2, bad = xeon_frame.remote_measure_sets(S2)
    failures += bad
    res = {n: got[n][0] for n in got}
    for n in got:
        failures += got[n][1]
    r, bad = delta(res["task194_D2w"], s2, "D2w - S2")
    failures += bad
    results["task194_objective"] = r
    verdicts["task194"] = "WDL_HELPS" if r["pooled"]["ci95"][0] > 0 else "WDL_NOT_SHOWN"
    if "task199" not in verdicts:
        r, bad = delta(res["task199_D2w_lazy"], res["task194_D2w"], "D2w_lazy - D2w")
        failures += bad
        results["task199"] = r
        verdicts["task199"] = "LAZY_OK" if r["pooled"]["delta_elo"] >= -5 else "LAZY_WORSE"
    if verdicts["task199"] == "LAZY_OK" and "task200_D8w_lazy" in res:
        r, bad = delta(res["task200_D8w_lazy"], res["task199_D2w_lazy"], "D8w_lazy - D2w_lazy")
        failures += bad
        results["task200_scale"] = r
        verdicts["task200"] = "SCALE_HELPS" if r["pooled"]["ci95"][0] > 0 else "SCALE_NOT_SHOWN"
        if "task200_D16w_lazy" in res:
            results["task200_D16_vs_D8"] = delta(res["task200_D16w_lazy"], res["task200_D8w_lazy"],
                                                 "D16w_lazy - D8w_lazy")[0]
    for n in res:
        results[f"{n}_vs_S2"] = delta(res[n], s2, f"{n} - S2")[0]
    if failures:
        verdicts = {k: "INVALID" for k in verdicts}
    (logs / "task199_results.json").write_text(json.dumps({"verdicts": verdicts, "results": results,
                                                           "failures": failures}, indent=1, default=str),
                                              encoding="utf-8")
    print(f"T199_VERDICTS {verdicts} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
