#!/usr/bin/env python3
"""Task 226: the 256 base at batch 4096 (reports/task226_batch4096.md; docs/PROJECT_MAP.md §6 row 4, B07).

Every flag as task200_D16w_lazy except --batch-size 4096 and lr 1.2e-4 (sqrt(4) x 6e-5, as Task 190's b4k arm); then
the F204 finish unchanged (t202_finish.train, the code that made F204). Names follow docs/MODELS.md §1.

    python t226_batch.py speed     chunk 2's first 16M-row range, 1 epoch, batch 1024 / 4096 / 4096 / 1024; exits 3
                                   (no base) unless 4096 trains >= 1.3x faster (median train_secs per batch size)
    python t226_batch.py base      task226_base_b4096: chunks 0-15 x 2 epochs from scratch
    python t226_batch.py finish    task226_fin_b4096: the F204 finish on it
    python t226_batch.py l8        cheap judgment of both; drops the arm at fin - F204 <= -30, else queues `full`
    python t226_batch.py full      full judgment at equal nodes (same net shape and engine as F204, so same speed)
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t219_wide as w  # noqa: E402
from t147_self_relabel_train import export  # noqa: E402
from t194_scale import ensure_chunks  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task226"
BATCH, LR = 4096, "1.2e-4"
EXTRA = ["--batch-size", str(BATCH), "--lr", LR]   # after COMMON's --batch 1024 --lr 6e-5: the last one wins
BASE, FINISHED = f"{TAG}_base_b4096", f"{TAG}_fin_b4096"
REF, REF_BASE = "task205_F204", "task200_D16w_lazy"
DROP_L8 = -30.0          # docs/evaluation_protocol.md (2026-10-29)
MIN_SPEEDUP = 1.3


def speed(data, logs, py, repo, env):
    spec = ranges([ensure_chunks(data, 3, {})[2]], 4)[:1]   # chunk 2, first 15,987,500 rows (as Tasks 219 / 225)
    secs = {1024: [], BATCH: []}
    for i, batch in enumerate((1024, BATCH, BATCH, 1024)):
        out = data / "work" / TAG / "speed" / f"{i}_b{batch}"
        if not (out / "history.json").exists():
            extra = EXTRA if batch == BATCH else []   # 1024 is D16w_lazy's COMMON as it is
            w.run_train(py, logs, repo, env, out, w.base_args(data, spec, 1, extra), f"{TAG}_speed_{i}_b{batch}")
        hist = json.loads((out / "history.json").read_text(encoding="utf-8"))
        got = hist["run_identity"]["batch_size"]
        if got != batch:
            raise RuntimeError(f"{out}: batch_size {got}, wanted {batch}")
        secs[batch].append(hist["history"][-1]["train_secs"])
        print(f"T226_SPEED run {i} batch {batch} train_secs={secs[batch][-1]:.1f} "
              f"val_loss={hist['history'][-1]['val_loss']:.6f}", flush=True)
    speedup = statistics.median(secs[1024]) / statistics.median(secs[BATCH])
    res = dict(train_secs=secs, speedup=speedup, min_speedup=MIN_SPEEDUP, go=speedup >= MIN_SPEEDUP)
    (logs / f"{TAG}_speed.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"T226_SPEEDUP {speedup:.2f}x ({'GO' if res['go'] else 'STOP'}, needs >= {MIN_SPEEDUP})", flush=True)
    if not res["go"]:
        raise SystemExit(3)


def judge(names, div, label):
    import xeon_frame

    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    xeon_frame.GB_PER_GAME = 2.6 if div == 1 else 0.6
    chunks = [c for n in names for c in w.chunk_list(n, div, engine=yane)]
    xeon_frame.run_remote(names, chunks, 20 if div == 1 else 48, f"{TAG}_{label}_{'+'.join(names)}")


def delta(logs, a, b, tag, div, label):
    total, per, _ps, bad = std_frame.delta_sets(w.frames(logs, a, tag, div=div), w.frames(logs, b, tag, div=div), label)
    lo, hi = total["ci95"]
    print(f"T226_DELTA {label} {total['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}] "
          + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items()), flush=True)
    return dict(pooled=total, per_anchor=per, bad=bad)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "speed"
    if cmd in ("speed", "base", "finish"):
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                               cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    if cmd == "speed":
        speed(data, logs, py, repo, env)
    elif cmd == "base":
        out = data / "models" / BASE
        if not (out / "history.json").exists():
            specs = ranges(ensure_chunks(data, 16, {}), 4)
            secs = w.run_train(py, logs, repo, env, out, w.base_args(data, specs, 2, EXTRA), BASE)
            print(f"T226_BASE_TRAINED wall_h={secs / 3600:.2f}", flush=True)
        failures = export(BASE, out, "nnue_final.pt", data, logs, py, repo, env)
        if failures:
            raise RuntimeError(f"export gate failed: {failures}")
        print("T226_BASE_DONE", flush=True)
    elif cmd == "finish":
        from t202_finish import train

        train(py, data, logs, repo, env, FINISHED, data / "work/task205/F204.json", BASE)
        print("T226_FINISH_DONE", flush=True)
    elif cmd == "l8":
        judge([FINISHED, BASE], 8, "L8")
        res = {"fin-F204 L8": delta(logs, FINISHED, REF, "L8", 8, "fin_b4096 - F204 L8"),
               "base-D16w_lazy L8": delta(logs, BASE, REF_BASE, "L8", 8, "base_b4096 - D16w_lazy L8")}
        point = res["fin-F204 L8"]["pooled"]["delta_elo"]
        res["l8_rule"] = "DROP" if point <= DROP_L8 else "GO"
        (logs / f"{TAG}_l8_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"T226_L8_RULE {res['l8_rule']} ({point:+.1f}, drop at <= {DROP_L8})", flush=True)
        if res["l8_rule"] == "GO":
            job = data / "work/queue/xeon/pending/108_t226_full.sh"
            job.write_text("set -e\n$VENV_PY experiments/alphazero/t226_batch.py full\n", encoding="utf-8")
            print(f"T226_FULL_QUEUED {job.name}", flush=True)
    elif cmd == "full":
        judge([FINISHED], 1, "L1")
        res = {"main fin-F204 same nodes": delta(logs, FINISHED, REF, "", 1, "fin_b4096 - F204 (same nodes)")}
        lo, hi = res["main fin-F204 same nodes"]["pooled"]["ci95"]
        res["verdict"] = "HELPS" if lo > 0 else "HURTS" if hi < 0 else "NOT_SHOWN"
        (logs / f"{TAG}_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"T226_VERDICT {res['verdict']}", flush=True)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
