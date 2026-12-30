#!/usr/bin/env python3
"""K1 (reports/npu_k1_rounding.md): write run4's training batches in order, so the Kaggle run reads only them.

run4 (run4_qat.sh) trained 12,000 steps x 1,024 positions from a permutation (seed 1119) of the 127.9M labelled
positions of c000 and c001; with 1 epoch only the first 12.3M of that permutation are ever read. This script rebuilds
the same arrays as qat_cnn.py's train mode (same files, same order, same filtering), takes the same permutation, and
writes batch b = sorted(order[b*B:(b+1)*B]) (train_cnn.Batches sorts inside a batch) as rows [b*B, (b+1)*B) of:
  seq.bin (40-byte PackedSfenValue rows), seq_lab.npy (int16 move label), seq_score.npy (int16 score).
It also writes the 21,999 validation positions (val.bin + labels_val/part_0.npz with idx 0..n-1) so that qat_cnn's
--val-psv/--val-labels give the same validation set, and manifest.json with sha256 and sizes.

  $VENV_PY -I experiments/npu_cnn/kaggle/make_k1_data.py --out <dir> [--steps 12000 --batch 1024 --seed 1119]
  $VENV_PY -I experiments/npu_cnn/kaggle/make_k1_data.py check --out <dir> [--batches 3]
      (check: the first batches from qat_cnn's original loader (train_cnn.Batches) equal the in-order batches)
"""
import argparse
import hashlib
import json
import os
import sys

import cshogi
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from train_cnn import load_labels  # noqa: E402

D = os.path.expanduser("~/binbo-shogi-data")
W = D + "/work/npu_cnn"
C0 = D + "/public/suisho5_chunks/suisho5_c000.bin"
C1 = D + "/public/suisho5_chunks/suisho5_c001.bin"
PSV = [C0, C0, C1, C1, C1]                                       # run4_qat.sh, in this order
LABELS = [W + "/labels_c000_d7", W + "/labels_c000_d7_b", W + "/labels_c001_d7_a", W + "/labels_c001_d7_b",
          W + "/labels_c001_d7_c"]
VAL_LABELS = W + "/labels_val_c001_d7"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def arrays():
    """Same as qat_cnn.py's train mode."""
    psvs = list(dict.fromkeys(PSV))
    parts = [(psvs.index(p),) + load_labels(d) for p, d in zip(PSV, LABELS)]
    fid = np.concatenate([np.full(len(i), k, np.uint8) for k, i, _, _ in parts])
    idx = np.concatenate([i for _, i, _, _ in parts]).astype(np.int32)
    lab = np.concatenate([l for _, _, l, _ in parts]).astype(np.int16)
    score = np.concatenate([c for _, _, _, c in parts])
    return psvs, fid, idx, lab, score


def build(a):
    os.makedirs(a.out, exist_ok=True)
    psvs, fid, idx, lab, score = arrays()
    recs = [np.memmap(p, dtype=cshogi.PackedSfenValue, mode="r") for p in psvs]
    order = np.random.default_rng(a.seed + 0).permutation(len(idx))
    n = a.steps * a.batch
    assert n <= len(order)
    sel = np.concatenate([np.sort(order[b * a.batch:(b + 1) * a.batch]) for b in range(a.steps)])
    out = np.empty(n, dtype=cshogi.PackedSfenValue)
    for k in range(len(recs)):
        m = fid[sel] == k
        rows = idx[sel[m]]
        srt = np.argsort(rows, kind="stable")          # read the memmap in file order (faster), put back in place
        got = recs[k][rows[srt]]
        tmp = np.empty(len(rows), dtype=cshogi.PackedSfenValue)
        tmp[srt] = got
        out[m] = tmp
    out.tofile(os.path.join(a.out, "seq.bin"))
    np.save(os.path.join(a.out, "seq_lab.npy"), lab[sel])
    np.save(os.path.join(a.out, "seq_score.npy"), score[sel].astype(np.int16))
    vidx, vlab, vscore = load_labels(VAL_LABELS)
    vrecs = np.memmap(C1, dtype=cshogi.PackedSfenValue, mode="r")
    np.asarray(vrecs[vidx]).tofile(os.path.join(a.out, "val.bin"))
    os.makedirs(os.path.join(a.out, "labels_val"), exist_ok=True)
    np.savez(os.path.join(a.out, "labels_val", "part_0.npz"), idx=np.arange(len(vidx), dtype=np.int64),
             label=vlab.astype(np.int16), move16=np.zeros(len(vidx), np.uint16), score=vscore.astype(np.int16))
    files = ["seq.bin", "seq_lab.npy", "seq_score.npy", "val.bin", "labels_val/part_0.npz"]
    man = {"steps": a.steps, "batch": a.batch, "seed": a.seed, "rows": n, "val_rows": int(len(vidx)),
           "source": {"psv": PSV, "labels": LABELS, "val_labels": VAL_LABELS},
           "files": {f: {"bytes": os.path.getsize(os.path.join(a.out, f)), "sha256": sha(os.path.join(a.out, f))} for f in files}}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print("K1_DATA " + json.dumps({k: man[k] for k in ("steps", "batch", "rows", "val_rows")}))


def check(a):
    """The first batches of qat_cnn's original loader equal the in-order batches (features, labels, scores)."""
    import torch  # noqa: F401
    from train_cnn import Batches
    sys.path.insert(0, os.path.dirname(HERE))
    from qat_cnn import SeqBatches
    man = json.load(open(os.path.join(a.out, "manifest.json")))
    psvs, fid, idx, lab, score = arrays()
    orig = iter(Batches(psvs, fid, idx, lab, score, man["batch"], man["seed"], 1))
    seq = iter(SeqBatches(a.out, man["batch"], 0, man["steps"]))
    for b in range(a.batches):
        x0, y0, s0 = next(orig)
        x1, y1, s1 = next(seq)
        same = bool((x0 == x1).all() and (y0 == y1).all() and (s0 == s1).all())
        print(f"K1_CHECK batch {b} same={same}")
        if not same:
            sys.exit(1)
    last = man["steps"] - 1
    x1, y1, s1 = next(iter(SeqBatches(a.out, man["batch"], last, man["steps"])))
    order = np.random.default_rng(man["seed"]).permutation(len(idx))
    o = np.sort(order[last * man["batch"]:(last + 1) * man["batch"]])
    same = bool((y1.numpy() == lab[o]).all() and (s1.numpy() == score[o]).all())
    print(f"K1_CHECK last batch {last} labels/scores same={same}")
    sys.exit(0 if same else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="build", choices=["build", "check"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1119)
    ap.add_argument("--batches", type=int, default=3)
    a = ap.parse_args()
    build(a) if a.mode == "build" else check(a)


if __name__ == "__main__":
    main()
