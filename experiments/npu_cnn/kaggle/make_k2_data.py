#!/usr/bin/env python3
"""K2 (reports/npu_k2_distill.md): write the distillation data in training order, so the Kaggle run reads it in order.

Source: the home DL Suisho 15b relabel r1 (work/relabel_dl15b/r1/part_KKKK.bin = 40-byte PackedSfenValue rows whose
score is round(600 * logit) of DL Suisho 15b's value; part_KKKK.pol = 32-byte rows: 8 move16 then 8 probabilities x
65535, best first). The first N = steps x batch rows of parts 0, 1, ... (124,860 x 1,024 = 127,856,640 = run3 C's
updates; the rows after N are dropped so that the number of updates equals run3 C's, instead of adding epochs). The order is a permutation of the N rows (seed 1115, run3's
seed), batch b = sorted(order[b*B:(b+1)*B]) as train_cnn.Batches does. Each part's .bin/.pol sha256 is checked against
its part_KKKK.json before use.

Writes <out>/seq.bin (N x 40 bytes), <out>/seq.pol (N x 32 bytes), manifest.json (sha256, sizes, the source parts).

  $VENV_PY -I experiments/npu_cnn/kaggle/make_k2_data.py --out <dir> [--steps 124860 --batch 1024 --seed 1115] [--skip-rows N]
  $VENV_PY -I experiments/npu_cnn/kaggle/make_k2_data.py check --out <dir>    (spot-check rows against the sources)
"""
import argparse
import hashlib
import json
import os

import numpy as np

R1 = os.path.expanduser("~/binbo-shogi-data/work/relabel_dl15b/r1")
PART = 5_000_000
POL = np.dtype([("move", "<u2", (8,)), ("prob", "<u2", (8,))])
REC = np.dtype((np.void, 40))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def parts_needed(n, skip=0):
    """records of parts 0 .. the last one holding row skip + n - 1 (list index = part number; parts before skip's
    part are None: not read, not checked)"""
    k = (skip + n + PART - 1) // PART
    out = []
    for i in range(k):
        if i < skip // PART:
            out.append(None)
            continue
        rec = json.load(open(os.path.join(R1, f"part_{i:04d}.json")))
        assert rec["rows"] == PART, rec
        out.append(rec)
    return out


def order(n, batch, steps, seed):
    o = np.random.default_rng(seed).permutation(n)
    return np.concatenate([np.sort(o[b * batch:(b + 1) * batch]) for b in range(steps)])


def build(a):
    n = a.steps * a.batch
    recs = parts_needed(n, a.skip_rows)
    for i, rec in enumerate(recs):
        if rec is None:
            continue
        for ext, key in (("bin", "sha256"), ("pol", "pol_sha256")):
            got = sha(os.path.join(R1, f"part_{i:04d}.{ext}"))
            assert got == rec[key], f"part {i} {ext} sha256 differs from its record"
    sel = order(n, a.batch, a.steps, a.seed) + a.skip_rows   # --skip-rows: the rows after the first skip rows
    os.makedirs(a.out, exist_ok=True)
    bins = [None if recs[i] is None else np.memmap(os.path.join(R1, f"part_{i:04d}.bin"), dtype=REC, mode="r") for i in range(len(recs))]
    pols = [None if recs[i] is None else np.memmap(os.path.join(R1, f"part_{i:04d}.pol"), dtype=POL, mode="r") for i in range(len(recs))]
    fb = open(os.path.join(a.out, "seq.bin.tmp"), "wb")
    fp = open(os.path.join(a.out, "seq.pol.tmp"), "wb")
    step = 1 << 22                                          # rows per slab (about 0.3 GB of output)
    for lo in range(0, n, step):
        s = sel[lo:lo + step]
        pid, row = s // PART, s % PART
        ob = np.empty(len(s), REC)
        op = np.empty(len(s), POL)
        for k in np.unique(pid):
            m = pid == k
            r = row[m]
            srt = np.argsort(r, kind="stable")
            tb, tp = np.empty(len(r), REC), np.empty(len(r), POL)
            tb[srt] = bins[k][r[srt]]
            tp[srt] = pols[k][r[srt]]
            ob[m], op[m] = tb, tp
        ob.tofile(fb)
        op.tofile(fp)
        print(f"K2_DATA rows {lo + len(s)}/{n}", flush=True)
    for f in (fb, fp):
        f.flush()
        os.fsync(f.fileno())
        f.close()
    for x in ("seq.bin", "seq.pol"):
        os.replace(os.path.join(a.out, x + ".tmp"), os.path.join(a.out, x))
    man = {"steps": a.steps, "batch": a.batch, "seed": a.seed, "rows": n, "skip_rows": a.skip_rows, "parts": len(recs),  # parts = index span 0..last part read (kept for K2's manifest form)
           "parts_used": sum(r is not None for r in recs),
           "source": {"dir": "work/relabel_dl15b/r1", "parts": [{k: r[k] for k in ("part", "src_lo", "src_hi", "sha256", "pol_sha256")} for r in recs if r is not None]},
           "files": {x: {"bytes": os.path.getsize(os.path.join(a.out, x)), "sha256": sha(os.path.join(a.out, x))} for x in ("seq.bin", "seq.pol")}}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print("K2_DATA_DONE " + json.dumps({k: man[k] for k in ("rows", "parts", "parts_used", "steps", "batch")}))


def check(a):
    man = json.load(open(os.path.join(a.out, "manifest.json")))
    n, B = man["rows"], man["batch"]
    sel = order(n, B, man["steps"], man["seed"]) + man.get("skip_rows", 0)
    sb = np.memmap(os.path.join(a.out, "seq.bin"), dtype=REC, mode="r")
    sp = np.memmap(os.path.join(a.out, "seq.pol"), dtype=POL, mode="r")
    rng = np.random.default_rng(7)
    ok = True
    for j in np.concatenate([np.arange(5), rng.integers(0, n, 2000), [n - 1]]):
        k, r = divmod(int(sel[j]), PART)
        b = np.memmap(os.path.join(R1, f"part_{k:04d}.bin"), dtype=REC, mode="r")[r]
        p = np.memmap(os.path.join(R1, f"part_{k:04d}.pol"), dtype=POL, mode="r")[r]
        ok &= bytes(b) == bytes(sb[j]) and p.tobytes() == sp[j].tobytes()
    print(f"K2_CHECK rows_spot_checked 2006 same={bool(ok)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="build", choices=["build", "check"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=124860)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1115)
    ap.add_argument("--skip-rows", type=int, default=0,
                    help="take the rows after the first SKIP rows of the parts (12/16, K3: after K2's 127,856,640)")
    a = ap.parse_args()
    build(a) if a.mode == "build" else check(a)


if __name__ == "__main__":
    main()
