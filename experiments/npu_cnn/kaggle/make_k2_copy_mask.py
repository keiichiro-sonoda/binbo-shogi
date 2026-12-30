#!/usr/bin/env python3
"""K2 (reports/npu_k2_distill.md 3.3): mark the validation positions that also appear in K2's training data.

Same definition as run3's marks (check_overlap.py; its record is not published): a validation position has a copy when
the same 32-byte packed position (PackedSfenValue "sfen") is among the training rows. Training rows = all 127,856,640
rows of K2's seq.bin (K2's training; the 8-bit fine-tune reads its first 12,288,000). Validation = K1's val.bin (the
21,999 positions in labels_val_c001_d7 order); the first 20,000 are test_input.npy's order.
Writes <out>/val21999_copy_in_k2_train.npy and test20k_copy_in_k2_train.npy (bool, True = has a copy) and prints the
counts. Hash match first (64-bit), then every hit is checked byte for byte.

  $VENV_PY -I experiments/npu_cnn/kaggle/make_k2_copy_mask.py --out <dir>
"""
import argparse
import json
import os

import cshogi
import numpy as np

D = os.path.expanduser("~/binbo-shogi-data/work/kaggle_npu")


def h64(s):  # check_overlap.py's hash: s (n, 32) uint8 -> uint64
    w = np.ascontiguousarray(s).view(np.uint64).reshape(-1, 4)
    h = w[:, 0] * np.uint64(0x9E3779B97F4A7C15)
    for k in (1, 2, 3):
        h = (h ^ (h >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9) + w[:, k]
    return h ^ (h >> np.uint64(32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=D + "/k2_data/seq.bin")
    ap.add_argument("--val", default=D + "/k1_data/val.bin")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    val = np.fromfile(a.val, dtype=cshogi.PackedSfenValue)
    vs = np.ascontiguousarray(val["sfen"])
    vh = h64(vs)
    order = np.argsort(vh)
    vhs = vh[order]
    recs = np.memmap(a.train, dtype=cshogi.PackedSfenValue, mode="r")
    mask = np.zeros(len(val), bool)
    hash_hits = 0
    for s in range(0, len(recs), 1 << 22):
        ts = np.ascontiguousarray(recs["sfen"][s:s + (1 << 22)])
        th = h64(ts)
        pos = np.searchsorted(vhs, th)
        pos[pos == len(vhs)] = 0
        hit = np.nonzero(vhs[pos] == th)[0]
        hash_hits += len(hit)
        for j in hit:   # every val position with that hash, byte for byte
            p = pos[j]
            while p < len(vhs) and vhs[p] == th[j]:
                v = order[p]
                if (vs[v] == ts[j]).all():
                    mask[v] = True
                p += 1
    np.save(os.path.join(a.out, "val21999_copy_in_k2_train.npy"), mask)
    np.save(os.path.join(a.out, "test20k_copy_in_k2_train.npy"), mask[:20000])
    r = dict(train_rows=int(len(recs)), val=int(len(val)), hash_hits=int(hash_hits), val_with_copy=int(mask.sum()),
             test20k_with_copy=int(mask[:20000].sum()), test20k_without=int(20000 - mask[:20000].sum()))
    json.dump(r, open(os.path.join(a.out, "copy_mask.json"), "w"), indent=1)
    print("K2_COPY_MASK " + json.dumps(r))


if __name__ == "__main__":
    main()
