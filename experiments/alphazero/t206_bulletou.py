#!/usr/bin/env python3
"""Task 206: the public trainer BulletOu (yaneurao/BulletOu, MIT) against binbo's own trainer on the same data
(reports/task206_bulletou.md).

Arms (fixed before running):
  control  = task199_D2w_lazy: binbo's trainer, Suisho5 chunks 0-1 (127.9M rows) x 12 epochs, lazy Adam, wdl lambda 1,
             lr 6e-5 constant, batch 1024, Factorizer, mirror, QAT (already trained), played at FV_SCALE 16.
  BU       = BulletOu at its documented defaults for NNUE_halfkp_256x2_32_32 (Ranger, lr 8.75e-4 stepped down to 1e-5
             over the run, WRM loss, batch 65,536, FT factorizer), the same two chunk files, one LR cycle of
             120 superbatches x 12,779,520 = 1,533.5M positions (= 11.99 passes), 8 loader threads on the E-cores.
FV_SCALE of BU: matched to the control's output size, round(16 * slope_BU / slope_control), where slope is the
least-squares ratio of YaneuraOu's static eval at FV_SCALE 16 to the teacher score on the first 2,000 validation
records (t206_fv_fit.py). (A teacher-matched FV would put binbo's own nets near 11, but 16 plays best: Task 201.)
Judged on the Task 203b yardsticks, pooled 3 sets: BU - control. CI low > 0 -> BU_BETTER, CI high < 0 -> BU_WORSE,
else SIMILAR. Descriptive: training speed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import xeon_frame  # noqa: E402
from t202_finish import delta  # noqa: E402

TAG = "task206"
CONTROL = "task199_D2w_lazy"
BU = "task206_BU"
SB, NSB = 12_779_520, 120


def fit(py, repo, yane, evaldir, val):
    out = subprocess.run([py, "experiments/alphazero/t206_fv_fit.py", "--yane", yane, "--evaldir", evaldir,
                          "--psv", val], cwd=repo, capture_output=True, text=True, check=True).stdout
    print(out.strip(), flush=True)
    return float(out.split("slope=")[1].split()[0])


def main():
    repo, data, logs, _binbo, yane, _anchors = std_frame.paths()
    py = os.environ.get("VENV_PY", str(data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    bu_dir = data / "trainers/BulletOu"
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=bu_dir, capture_output=True, text=True,
                            check=True).stdout.strip()
    work = data / "work" / f"{TAG}_bulletou"
    val = work / "val/val200k.bin"
    out = data / "models" / BU
    evaldir = data / "eval_dirs" / BU
    if not (evaldir / "nn.bin").exists():
        print(f"=== T206 STAGE train {BU} (BulletOu {commit[:7]}) ===", flush=True)
        shutil.rmtree(out, ignore_errors=True)
        env = dict(os.environ, CUDA_PATH="/usr/local/cuda-12.5",
                   PATH=f"/usr/local/cuda-12.5/bin:{os.environ['PATH']}")
        t0 = time.time()
        with open(logs / f"{BU}.log", "w", encoding="utf-8") as f:
            subprocess.run(["nice", "-n", "19", "taskset", "-c", "16-27", bu_dir / "target/release/examples/bulletou",
                            "--arch", "NNUE_halfkp_256x2_32_32", "--teacher", work / "teachers2",
                            "--test-teacher", val, "--positions-per-superbatch", str(SB), "--superbatches", str(NSB),
                            "--max-epochs", "1", "--threads", "8", "--loader-threads", "8", "--save-rate", "none",
                            "--validation-rate", "10", "--output", out],
                           stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
        seconds = time.time() - t0
        evaldir.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "0001/nn.bin", evaldir / "nn.bin")
        (out / "0001/state.bin").unlink(missing_ok=True)   # 0.5 GB; the run is reproducible from the commit
        (out / "t206_meta.json").write_text(json.dumps({"bulletou_commit": commit, "seconds": seconds}),
                                            encoding="utf-8")
        print(f"T206_TRAINED seconds={seconds:.0f} pos_per_s={SB * NSB / seconds:,.0f}", flush=True)
    s_bu = fit(py, repo, yane, evaldir, val)
    s_ctrl = fit(py, repo, yane, data / "eval_dirs" / CONTROL, val)
    fv = round(16 * s_bu / s_ctrl)
    print(f"T206_FV {fv} (slope BU {s_bu:.3f} / control {s_ctrl:.3f})", flush=True)
    control, failures = xeon_frame.remote_measure_sets(CONTROL)
    bu, bad = xeon_frame.remote_measure_sets(BU, fv=fv)
    failures = list(failures) + bad
    res, bad = delta(bu, control, f"{BU}@fv{fv} - {CONTROL}")
    failures += bad
    lo, hi = res["pooled"]["ci95"]
    verdict = "INVALID" if failures else ("BU_BETTER" if lo > 0 else "BU_WORSE" if hi < 0 else "SIMILAR")
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "fv": fv, "result": res,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T206_VERDICT {verdict} fv={fv} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
