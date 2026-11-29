#!/usr/bin/env python3
"""Task 218: screen cheap changes to the F204 finish with the cheap judgment, promote few to the full one
(reports/task218_finish_screen.md).

Every arm is the F204 finish (work/task205/F204.json from task200_D16w_lazy, lr 1e-5, 2 epochs, same flags and seed)
with ONE change (fixed before running):
  task218_noP    no P part (self-play only, 9.77M rows per epoch instead of 17.0M)
  task218_r0     self-play labels = the raw evals (no 30% game result mixed in)
  task218_r60    self-play labels with 60% game result mixed in (instead of 30%)
  task218_lr2    lr 2e-5
  task218_lr05   lr 5e-6
  task218_e4     4 epochs
  task218_2gen   + Task 196's self-play (task188_S2_MR vs itself, 9.77M rows, 30% result) as a third part
Stage 1 (screen): Task 216's cheap judgment (nodes / 8, the same 3 sets) for every arm, queued on the Xeon.
Stage 2 (`decide`): the arms with the two largest cheap-judgment point estimates against F204, if positive, go to the
full judgment (Task 203b frames) in that order; then the usual rule (pooled CI low > 0 -> confirmation set).

    python t218_screen.py train       # builds manifests and labels, trains every arm (GPU)
    python t218_screen.py decide      # after the cheap judgment: writes the promotion and queues the full judgment
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t216_analyze as t216a  # noqa: E402
from t172_build import dump, part_record  # noqa: E402
from t202_finish import train  # noqa: E402

TAG = "task218"
BASE = "task200_D16w_lazy"
ARMS = ["noP", "r0", "r60", "lr2", "lr05", "e4", "2gen"]
REF = "task205_F204"


def premix_ratio(raw, wdl, result):
    """t172_build.premix with the result share as a parameter (0.3 there)."""
    out = np.asarray(raw, dtype=np.int16).copy()
    known = np.asarray(wdl) != 0
    x = np.asarray(raw)[known].astype(np.float64) / 600
    p = (1 - result) / (1 + np.exp(-x)) + result * (np.asarray(wdl)[known] > 0)
    p = np.clip(p, 1e-15, 1 - 1e-15)
    out[known] = np.rint(np.clip(600 * (np.log(p) - np.log1p(-p)), -2000, 2000)).astype(np.int16)
    return out


def manifests(data, work):
    """arm -> (manifest path, extra trainer flags)."""
    f204 = data / "work/task205/F204.json"
    base = json.loads(f204.read_text(encoding="utf-8"))
    sp, p = base["parts"]
    out = {"lr2": (f204, ["--lr", "2e-5"]), "lr05": (f204, ["--lr", "5e-6"]), "e4": (f204, ["--epochs", "4"])}
    work.mkdir(parents=True, exist_ok=True)

    def write(arm, parts, provenance):
        path = work / f"{arm}.json"
        if not path.exists():
            offset, fixed = 0, []
            for part in parts:
                fixed.append(dict(part, offset=offset))
                offset += part["rows"]
            dump(path, dict(base, rows=offset, parts=fixed, arm=arm, provenance=provenance))
        return path

    out["noP"] = (write("noP", [sp], "F204 without P (self-play B204 only)"), [])
    cache = data / "work/task204/cache"
    raw = np.load(cache / "train_evals.npy", mmap_mode="r")
    wdl = np.load(cache / "train_wdl.npy", mmap_mode="r")
    for arm, result in (("r0", 0.0), ("r60", 0.6)):
        labels = work / f"B204_result{int(result * 100)}.npy"
        if not labels.exists():
            tmp = work / f"B204_result{int(result * 100)}.tmp.npy"
            mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int16, shape=raw.shape)
            for start in range(0, len(raw), 65536):
                mm[start:start + 65536] = premix_ratio(raw[start:start + 65536], wdl[start:start + 65536], result)
            mm.flush()
            del mm
            os.replace(tmp, labels)
        part = part_record(cache, data / "work/task204/cache_compact", labels, len(raw), "train",
                           sp.get("mask"), 0)
        out[arm] = (write(arm, [part, p], f"F204 with self-play labels at {int(result * 100)}% result"), [])
    f_new = json.loads((data / "work/task202/F_new.json").read_text(encoding="utf-8"))
    b196 = f_new["parts"][0]
    out["2gen"] = (write("2gen", [sp, b196, p], "F204 + B196 (task188_S2_MR self-play, 30% result) as a third part"),
                   [])
    return out


def main():
    repo, data, logs, *_ = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    work = data / "work" / TAG
    if cmd == "train":
        py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                               cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
        env = dict(os.environ, PYTHONPATH=str(repo))
        for arm, (manifest, extra) in manifests(data, work).items():
            name = f"{TAG}_{arm}"
            train(py, data, logs, repo, env, name, manifest, BASE, extra)
            hist = json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))
            print(f"T218_TRAINED {name} epochs={len(hist['history'])} val={hist['history'][-1]['val_loss']:.6f}",
                  flush=True)
        print("T218_TRAIN_DONE", flush=True)
    elif cmd == "decide":
        ref = t216a.load(logs, REF, std_frame.FV_DEFAULT, 8)
        rows = []
        for arm in ARMS:
            name = f"{TAG}_{arm}"
            got = t216a.load(logs, name, std_frame.FV_DEFAULT, 8)
            if got is None:
                raise RuntimeError(f"{name}: cheap judgment incomplete")
            point, se = t216a.elo_delta(got[0], ref[0])
            rows.append((point, se, name))
        rows.sort(reverse=True)
        promote = [n for p, _se, n in rows[:2] if p > 0]
        result = {"screen": [{"model": n, "low_delta": p, "low_ci95": [p - 1.96 * s, p + 1.96 * s]} for p, s, n in rows],
                  "promote": promote}
        (logs / f"{TAG}_screen.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        for p, s, n in rows:
            print(f"T218_SCREEN {n:20s} low {p:+6.1f} [{p - 1.96 * s:+6.1f}, {p + 1.96 * s:+6.1f}]", flush=True)
        print(f"T218_PROMOTE {' '.join(promote) or 'none'}", flush=True)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
