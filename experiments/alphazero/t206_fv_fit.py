#!/usr/bin/env python3
"""Task 206: estimate the FV_SCALE an nn.bin needs, from YaneuraOu's static eval (`e`) at FV_SCALE 16 against the
teacher score on the first N records of a PSV file (|teacher| < 1000, side to move). The fitted FV_SCALE is
16 * slope, where slope is the least-squares (through 0) ratio engine_eval / teacher."""

from __future__ import annotations

import argparse
import subprocess

import cshogi
import numpy as np

REC = 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yane", required=True)
    ap.add_argument("--evaldir", required=True)
    ap.add_argument("--psv", required=True)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    raw = np.fromfile(a.psv, dtype=np.uint8, count=a.n * REC).reshape(-1, REC)
    board, sfens, teacher = cshogi.Board(), [], []
    for r in raw:
        board.set_psfen(r[:32])
        score = int(r[32:34].view(np.int16)[0])
        if abs(score) < 1000 and not board.is_check():
            sfens.append(board.sfen())
            teacher.append(score)
    cmds = ["usi", "setoption name Threads value 1", f"setoption name EvalDir value {a.evaldir}",
            "setoption name FV_SCALE value 16", "isready"]
    for s in sfens:
        cmds += [f"position sfen {s}", "e"]
    out = subprocess.run([a.yane], input="\n".join(cmds + ["quit"]) + "\n", capture_output=True, text=True,
                         timeout=600).stdout
    evals = [int(line.split("=")[1]) for line in out.splitlines() if line.startswith("eval =")]
    if len(evals) != len(sfens):
        raise RuntimeError(f"got {len(evals)} evals for {len(sfens)} positions")
    e, t = np.array(evals, float), np.array(teacher, float)
    slope = float((e * t).sum() / (t * t).sum())
    print(f"FV_FIT n={len(t)} slope={slope:.3f} fv={16 * slope:.1f} corr={np.corrcoef(e, t)[0, 1]:.3f}", flush=True)


if __name__ == "__main__":
    main()
