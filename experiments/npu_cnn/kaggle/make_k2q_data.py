#!/usr/bin/env python3
"""K2's 8-bit fine-tune (reports/npu_k2_distill.md 2.2): write qat_cnn.py's --seq-data files from K2's data.

Fixed before K2's training: the fine-tune reads the first 12,000 batches of K2's training data in training
order (rows [0, 12,000 x 1,024) of K2's seq.bin, which make_k2_data.py already wrote batch by batch), the move target
is DL Suisho 15b's top-1 move (qat_cnn.py learns from one move), the value target is DL's value (seq.bin's score =
round(600 x logit), qat_cnn.py uses sigmoid(score / 600) like k2_train.py). So:
  seq.bin       = the first N rows of K2's seq.bin (copied byte for byte)
  seq_lab.npy   = int16 dlshogi move label of K2's seq.pol move[0] (best first) with the row's side to move
                  (k2_train.py's label code); a row whose move[0] is 0 (no move) stops the script
  seq_score.npy = int16 score of those rows
plus manifest.json (sha256, sizes, the source manifest's sha256). Validation files are K1's (same 21,999 positions).

  $VENV_PY -I experiments/npu_cnn/kaggle/make_k2q_data.py --out <dir> [--steps 12000 --batch 1024]
  $VENV_PY -I experiments/npu_cnn/kaggle/make_k2q_data.py check --out <dir>
      (check: random rows against K2's data with k2_train.SeqData's own label code, and qat_cnn.SeqBatches' first
       and last batches against K2's rows)
"""
import argparse
import hashlib
import json
import os
import sys

import cshogi
import numpy as np
from cshogi import dlshogi

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.expanduser("~/binbo-shogi-data/work/kaggle_npu")
K2 = D + "/k2_data"
POL = np.dtype([("move", "<u2", (8,)), ("prob", "<u2", (8,))])


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def label(recs, pol, rows):
    board = cshogi.Board()
    lab = np.empty(len(rows), np.int16)
    for j, i in enumerate(rows):
        m = int(pol["move"][i, 0])
        if not m:
            raise SystemExit(f"K2Q_NO_TOP1 row {i}")
        board.set_psfen(recs[i]["sfen"])
        lab[j] = dlshogi.make_move_label(m, board.turn)
    return lab


def build(a):
    os.makedirs(a.out, exist_ok=True)
    n = a.steps * a.batch
    recs = np.memmap(os.path.join(a.src, "seq.bin"), dtype=cshogi.PackedSfenValue, mode="r")
    pol = np.memmap(os.path.join(a.src, "seq.pol"), dtype=POL, mode="r")
    assert len(recs) == len(pol) >= n
    np.asarray(recs[:n]).tofile(os.path.join(a.out, "seq.bin"))
    lab = np.empty(n, np.int16)
    for s in range(0, n, 1 << 20):
        lab[s:s + (1 << 20)] = label(recs, pol, range(s, min(n, s + (1 << 20))))
    np.save(os.path.join(a.out, "seq_lab.npy"), lab)
    np.save(os.path.join(a.out, "seq_score.npy"), np.asarray(recs["score"][:n]).astype(np.int16))
    files = ["seq.bin", "seq_lab.npy", "seq_score.npy"]
    man = {"steps": a.steps, "batch": a.batch, "rows": n, "source": a.src,
           "source_manifest_sha256": sha(os.path.join(a.src, "manifest.json")),
           "target": "move = DL Suisho 15b top-1 (seq.pol move[0]), value = score (600 x logit of DL's value)",
           "files": {f: {"bytes": os.path.getsize(os.path.join(a.out, f)), "sha256": sha(os.path.join(a.out, f))} for f in files}}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print("K2Q_DATA " + json.dumps({k: man[k] for k in ("steps", "batch", "rows")}))


def check(a):
    import torch  # noqa: F401
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.dirname(HERE))
    from k2_train import SeqData
    from qat_cnn import SeqBatches
    man = json.load(open(os.path.join(a.out, "manifest.json")))
    n, B = man["rows"], man["batch"]
    recs = np.memmap(os.path.join(a.src, "seq.bin"), dtype=cshogi.PackedSfenValue, mode="r")
    out = np.memmap(os.path.join(a.out, "seq.bin"), dtype=cshogi.PackedSfenValue, mode="r")
    lab = np.load(os.path.join(a.out, "seq_lab.npy"), mmap_mode="r")
    ok = len(out) == len(lab) == n and bool((np.asarray(out[-B:]) == np.asarray(recs[n - B:n])).all())
    # k2_train's own label code: its top-1 label (lab[:, 0]) and score for batches 0, 1 and the last
    for b in (0, 1, man["steps"] - 1):
        x, l8, w, s = next(iter(SeqData(a.src, B, 0, B, b, b + 1)))
        x1, y1, s1 = next(iter(SeqBatches(a.out, B, b, b + 1)))
        same = bool((x == x1).all() and (l8[:, 0] == y1).all() and (s == s1.float()).all())
        print(f"K2Q_CHECK batch {b} same={same}")
        ok &= same
    rng = np.random.default_rng(7)
    rows = np.sort(rng.choice(n, 2000, replace=False))
    pol = np.memmap(os.path.join(a.src, "seq.pol"), dtype=POL, mode="r")
    same = bool((label(recs, pol, rows) == lab[rows]).all())
    print(f"K2Q_CHECK 2000 random rows same={same}")
    ok &= same
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="build", choices=["build", "check"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=K2)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=1024)
    a = ap.parse_args()
    build(a) if a.mode == "build" else check(a)


if __name__ == "__main__":
    main()
