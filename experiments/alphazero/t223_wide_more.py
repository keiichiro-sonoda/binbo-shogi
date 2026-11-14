#!/usr/bin/env python3
"""Task 223: one more epoch for the 512 base on the same chunks 0-15 (reports/task223_wide_more.md).

The control arm of Codex r10's "512 on unseen chunks 16-31 vs the same 512 on chunks 0-15 again", and on its own
"train the 512 longer". task219_D16w512 + 1 epoch over the same 64 ranges at the same constant lr 6e-5 (weights only,
Adam restarts, as in Tasks 207/214) -> task223_D16w512_more, then the F204 finish -> task223_F512_more.

    python t223_wide_more.py train     both stages (skips what exists)
    python t223_wide_more.py decide    F512_more - F512 on the full frames (needs both judged), L8 base difference
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
import t219_wide as w  # noqa: E402
from t194_scale import ensure_chunks  # noqa: E402
from t199_lazy import ranges  # noqa: E402

BASE = "task223_D16w512_more"
FINISHED = "task223_F512_more"


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train":
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                               cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
        env = dict(os.environ, PYTHONPATH=str(repo))
        out = data / "models" / BASE
        if not (out / "history.json").exists():
            specs = ranges(ensure_chunks(data, 16, {}), 4)
            init = data / "models" / w.BASE / "nnue_final.pt"
            secs = w.run_train(py, logs, repo, env, out, w.base_args(data, specs, 1, [*w.WIDE, "--init-weights", init]),
                               BASE)
            print(f"T223_BASE_TRAINED wall_h={secs / 3600:.2f}", flush=True)
        w.export_wide(BASE, out, data, logs, py, repo, env)
        fin = data / "models" / FINISHED
        manifest = data / "work/task205/F204.json"
        if not (fin / "history.json").exists():
            val_cache = json.loads(manifest.read_text(encoding="utf-8"))["val"]["cache"]
            w.run_train(py, logs, repo, env, fin,
                        [val_cache, "--manifest", manifest, "--qat", "--qat-tie", *w.WIDE, "--batch", "1024",
                         "--scale-cp", "600", "--factorize", "--augment-mirror", "--mirror-cache",
                         data / t129.MIRROR_CACHE, "--fast", "--lazy-ft-adam", "--objective", "wdl", "--wdl-lambda",
                         "1.0", "--checkpoint-minutes", "10", "--resume", "--lr", "1e-5", "--epochs", "2",
                         "--init-weights", out / "nnue_final.pt"], FINISHED)
        w.export_wide(FINISHED, fin, data, logs, py, repo, env)
        print("T223_TRAIN_DONE", flush=True)
    elif cmd == "decide":
        res = {}
        for label, a, b, tag, div in (("main F512_more-F512 full", FINISHED, w.FINISHED, "", 1),
                                      ("D16w512_more-D16w512 L8", BASE, w.BASE, "L8", 8),
                                      ("F512_more-F512 L8", FINISHED, w.FINISHED, "L8", 8)):
            try:
                total, per, _ps, bad = std_frame.delta_sets(w.frames(logs, a, tag, div=div),
                                                            w.frames(logs, b, tag, div=div), label)
            except RuntimeError as e:
                print(f"T223_SKIP {label}: {e}", flush=True)
                continue
            res[label] = dict(pooled=total, per_anchor=per, bad=bad)
            lo, hi = total["ci95"]
            print(f"T223_DELTA {label} {total['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}]", flush=True)
        main_res = res.get("main F512_more-F512 full")
        if main_res:
            lo, hi = main_res["pooled"]["ci95"]
            res["verdict"] = "HELPS" if lo > 0 else "HURTS" if hi < 0 else "NOT_SHOWN"
            print(f"T223_VERDICT {res['verdict']}", flush=True)
        (logs / "task223_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
