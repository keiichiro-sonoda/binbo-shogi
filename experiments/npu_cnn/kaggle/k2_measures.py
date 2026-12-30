#!/usr/bin/env python3
"""K2's measures 1 and 2 (reports/npu_k2_distill.md 3.3), descriptive: agreement of each net's best move on the laptop's
NPU (8-bit, the <tag>_eval_top.npy files pack_build.py writes) with
  1. the depth-7 move (test_move.npy, run3's test labels), and
  2. DL Suisho 15b's best move (make_dl_test_moves.py),
on the 20,000 test positions, on the 16,995 without a copy in run3's training, and on the 9,059 without a copy in run3's
or K2's training (the set the K2 record fixed for reading k2n "above / below": make_k2_copy_mask.py). Paired differences
k2n - r3cn and k2n - r5n with a 95% interval (normal approximation of the per-position differences, as qat_paired.py).

  python3 -I experiments/npu_cnn/kaggle/k2_measures.py --top <dir with r3cn_/r5n_/k2n_eval_top.npy> [--out <json>]
"""
import argparse
import json
import os

import numpy as np

D = os.path.expanduser("~/binbo-shogi-data/work")
TEST_MOVE = D + "/kaggle_npu/dell_send/m_k1/test_move.npy"
DL_MOVE = D + "/kaggle_npu/dl_test_moves/dl_test_move.npy"
RUN3_MASK = D + "/npu_cnn/run3_c192b10/test20k_copy_in_run3_train.npy"
K2_MASK = D + "/kaggle_npu/k2_copy_mask/test20k_copy_in_k2_train.npy"
NETS = ("r3cn", "r5n", "k2n")


def paired(a, b, y):
    d = (b == y).astype(float) - (a == y).astype(float)
    m, se = 100 * d.mean(), 100 * d.std(ddof=1) / np.sqrt(len(d))
    return round(m, 2), round(m - 1.96 * se, 2), round(m + 1.96 * se, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", required=True)
    ap.add_argument("--suffix", default="_eval_top.npy", help="_eval_top.npy = NPU, _evalcpu_top.npy = 8-bit on the CPU")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    top = {n: np.load(os.path.join(a.top, n + a.suffix)).astype(np.int64) for n in NETS}
    labels = {"d7": np.load(TEST_MOVE).astype(np.int64), "dl": np.load(DL_MOVE).astype(np.int64)}
    r3, k2 = np.load(RUN3_MASK), np.load(K2_MASK)
    sets = {"all20000": np.ones(20000, bool), "no_run3_copy": ~r3, "no_copy_either": ~(r3 | k2)}
    assert all(len(v) == 20000 for v in (*top.values(), *labels.values(), r3, k2))
    out = {"n": {s: int(m.sum()) for s, m in sets.items()}, "rate": {}, "k2n_minus": {}}
    for ln, y in labels.items():
        for sn, m in sets.items():
            out["rate"][f"{ln}/{sn}"] = {n: round(100 * float((top[n][m] == y[m]).mean()), 2) for n in NETS}
            out["k2n_minus"][f"{ln}/{sn}"] = {o: paired(top[o][m], top["k2n"][m], y[m]) for o in ("r3cn", "r5n")}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
