#!/usr/bin/env python3
"""K2's measure 2 (reports/npu_k2_distill.md 3.3): DL Suisho 15b's best move on the 20,000 test positions.

"Best move" = the same as K2's targets: the top move of DL Suisho 15b's policy over the legal moves (relabel_dl15b.py's
Labeler and top_moves, the code that made r1's .pol files), here on the CPU in float32 (r1 ran in half precision on
the GPU, so a near tie can come out the other way; the measure is descriptive). Positions: the first 20,000 rows of
K1's val.bin (= test_input.npy's order, run3's test set). Writes <out>/dl_test_move.npy (int16 dlshogi move labels, the
format of test_move.npy), dl_test_pol.npy (the 8-move rows) and dl_test_move.json (sha256, settings).

  $VENV_PY -I experiments/npu_cnn/kaggle/make_dl_test_moves.py --out <dir> [--threads 8 --workers 2]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cshogi
import numpy as np
from cshogi import dlshogi

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/teacher_dl/dl15b"))
import relabel_dl15b as rl  # noqa: E402

VAL = Path(os.path.expanduser("~/binbo-shogi-data/work/kaggle_npu/k1_data/val.bin"))
N = 20000


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t = time.time()
    lab = rl.Labeler("cpu", a.workers, policy=True)
    lab.torch.set_num_threads(a.threads)
    try:
        _, pol = lab.logits(VAL, 0, N, moves=True)
    finally:
        lab.close()
    recs = np.fromfile(VAL, dtype=cshogi.PackedSfenValue)[:N]
    b = cshogi.Board()
    mv = np.empty(N, np.int16)
    for i in range(N):
        m = int(pol["move"][i, 0])
        assert m, i
        b.set_psfen(recs[i]["sfen"])
        mv[i] = dlshogi.make_move_label(m, b.turn)
    np.save(os.path.join(a.out, "dl_test_move.npy"), mv)
    np.save(os.path.join(a.out, "dl_test_pol.npy"), pol)
    info = dict(rows=N, val=str(VAL), val_sha256=sha(VAL), model_sha256=sha(rl.MODEL), code_sha256=sha(__file__),
                relabel_code_sha256=sha(rl.__file__), device="cpu float32", secs=round(time.time() - t, 1),
                dl_test_move_sha256=sha(os.path.join(a.out, "dl_test_move.npy")))
    json.dump(info, open(os.path.join(a.out, "dl_test_move.json"), "w"), indent=1)
    print("DL_TEST_MOVES " + json.dumps({k: info[k] for k in ("rows", "secs")}))


if __name__ == "__main__":
    main()
