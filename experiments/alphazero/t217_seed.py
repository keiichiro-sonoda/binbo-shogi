#!/usr/bin/env python3
"""Task 217: how far apart are two finishes that differ only in the trainer seed? (reports/task217_seed_noise.md)

Arms (fixed before running): the F204 finish exactly (work/task205/F204.json, base task200_D16w_lazy, lr 1e-5,
2 epochs, same flags) with only --seed changed (F204 used the default 20260621):
  task217_S1  --seed 1
  task217_S2  --seed 2
The seed drives the row order of every epoch and the mirror flips. Judged first with Task 216's cheap judgment
(nodes / 8, 3 sets) and then with the full Task 203b frames (3 sets); F204's frames are reused.
Descriptive, no adoption: S1 - F204, S2 - F204, S1 - S2 with CIs, and the spread of the three.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t216_lowfi  # noqa: E402
import xeon_frame  # noqa: E402
from t202_finish import train  # noqa: E402

TAG = "task217"
ARMS = {f"{TAG}_S1": 1, f"{TAG}_S2": 2}
BASE = "task200_D16w_lazy"


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    for name, seed in ARMS.items():
        train(py, data, logs, repo, env, name, data / "work/task205/F204.json", BASE, ["--seed", str(seed)])
        hist = json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))
        print(f"T217_TRAINED {name} seed={seed} val={hist['history'][-1]['val_loss']:.6f}", flush=True)
    xeon_frame.GB_PER_GAME = 0.6
    chunks = [c for name in ARMS for c in t216_lowfi.chunk_list(name, std_frame.FV_DEFAULT, 8)]
    xeon_frame.run_remote(list(ARMS), chunks, 48, f"{TAG}_L8")
    print("T217_L8_DONE", flush=True)
    xeon_frame.GB_PER_GAME = 2.6
    failures = []
    for name in ARMS:
        _frames, bad = xeon_frame.remote_measure_sets(name)
        failures += bad
    print(f"T217_FULL_DONE failures={failures}", flush=True)


if __name__ == "__main__":
    main()
