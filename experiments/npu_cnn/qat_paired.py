"""Paired comparison of two sets of per-position best moves (argmax_*.npy written by qat_cnn.py) on the same positions.
usage: qat_paired.py <labels: test_move.npy or 'val'> <copy mask .npy> <a.npy> <b.npy> [val_labels_dir]
Prints b - a in points (all / no copy) with a 95% interval from the paired normal approximation (McNemar's counts).
"""
import sys

import numpy as np

lab_arg, mask_path, a_path, b_path = sys.argv[1:5]
if lab_arg == "val":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from train_cnn import load_labels
    y = load_labels(sys.argv[5])[1]
else:
    y = np.load(lab_arg).astype(np.int64)
mask = np.load(mask_path)
a, b = np.load(a_path).astype(np.int64), np.load(b_path).astype(np.int64)
assert len(a) == len(b) == len(y) == len(mask)
for name, keep in (("all", np.ones(len(y), bool)), ("nocopy", ~mask)):
    ha, hb = (a == y)[keep], (b == y)[keep]
    n = int(keep.sum())
    d = hb.astype(float) - ha.astype(float)
    diff = 100 * d.mean()
    se = 100 * d.std(ddof=1) / np.sqrt(n)
    print(f"PAIRED {name} n={n} a={100 * ha.mean():.2f} b={100 * hb.mean():.2f} b-a={diff:+.2f} [{diff - 1.96 * se:+.2f}, {diff + 1.96 * se:+.2f}] "
          f"only_a={int((ha & ~hb).sum())} only_b={int((hb & ~ha).sum())}")
