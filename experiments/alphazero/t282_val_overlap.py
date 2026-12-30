#!/usr/bin/env python3
"""Task 282 (reports/task282_all_data_two_epochs.md §2): do the base trainer's validation positions
(nodchip_suisho5_depth9/shuffled.bin rows 0..199,999, the --val-psv of Tasks 258-279) appear in the training chunks?

For every chunk 0..124 (124 = suisho5_c124.partial.bin) and every distinct validation position, count the training
rows with the same 32-byte packed position, and for every distinct validation record the training rows with the same
whole 40-byte record (position, score, move, ply, result). Matching is by a 64-bit hash, then a full byte compare.
Chunks 0-31 and 33-64 (what Task 279 trained on) are scanned too: repeats of opening positions are normal in this
data, so the old chunks give the reference level against which the new chunks 32 and 65-124 are read.
Read only; one process per chunk on the CPUs given by taskset (keep 0-3 free); reads drop the page cache behind them.

    taskset -c 4-11,16-27 $VENV_PY -B experiments/alphazero/t282_val_overlap.py [--workers 16]
writes ~/binbo-shogi-data/work/task282/val_overlap.npz (per chunk count arrays) and val_overlap.json (summary).
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DATA = Path(os.path.expanduser("~/binbo-shogi-data"))
VAL = DATA / "public/nodchip_suisho5_depth9/shuffled.bin"
VAL_ROWS = 200_000
CHUNK_DIR = DATA / "public/suisho5_chunks"
REC = np.dtype([("sfen", "u1", 32), ("score", "<i2"), ("move", "<u2"), ("ply", "<u2"), ("result", "i1"), ("pad", "u1")])
STEP = 4_000_000
OUT = DATA / "work/task282/val_overlap"
OLD = [i for i in range(65) if i != 32]          # Task 279's chunks
NEW = [32, *range(65, 125)]                      # what Task 282 adds


def chunk_path(i):
    return CHUNK_DIR / (f"suisho5_c{i:03d}.partial.bin" if i == 124 else f"suisho5_c{i:03d}.bin")


def h64(raw, words):
    w = np.ascontiguousarray(raw[:, :8 * words]).view(np.uint64).reshape(-1, words)
    h = w[:, 0] * np.uint64(0x9E3779B97F4A7C15)
    for k in range(1, words):
        h = (h ^ (h >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9) + w[:, k]
    return h ^ (h >> np.uint64(32))


class Keys:
    """Distinct validation keys (the first `nbytes` bytes of a record): sorted hashes, one representative row each,
    and for every validation row its key id."""

    def __init__(self, vraw, nbytes):
        self.nbytes = nbytes
        h = h64(vraw, nbytes // 8)
        _, first, inv = np.unique(vraw[:, :nbytes], axis=0, return_index=True, return_inverse=True)
        self.row_key = inv.reshape(-1)
        self.rep = vraw[first, :nbytes]
        self.hash = h[first]
        order = np.argsort(self.hash, kind="stable")
        self.hs, self.ho = self.hash[order], order
        if len(np.unique(self.hash)) != len(self.hash):
            raise SystemExit(f"T282_OVERLAP: a 64-bit hash collision among distinct validation keys ({nbytes} bytes)")

    def count(self, raw):
        """Counts of training rows (raw: (n, 40) uint8) per key id."""
        h = h64(raw, self.nbytes // 8)
        pos = np.searchsorted(self.hs, h)
        pos[pos == len(self.hs)] = 0
        m = np.nonzero(self.hs[pos] == h)[0]
        key = self.ho[pos[m]]
        same = (raw[m, :self.nbytes] == self.rep[key]).all(axis=1)
        return np.bincount(key[same], minlength=len(self.hs))


def load_val():
    v = np.array(np.memmap(VAL, dtype=REC, mode="r")[:VAL_ROWS])
    vraw = v.view(np.uint8).reshape(-1, 40)
    return v, Keys(vraw, 32), Keys(vraw, 40)


def scan(i):
    _, pos_keys, rec_keys = load_val()
    path = chunk_path(i)
    n = path.stat().st_size // 40
    pc = np.zeros(len(pos_keys.hs), np.int64)
    rc = np.zeros(len(rec_keys.hs), np.int64)
    fd = os.open(path, os.O_RDONLY)
    try:
        for a in range(0, n, STEP):
            m = min(a + STEP, n) - a
            buf = os.pread(fd, m * 40, a * 40)
            os.posix_fadvise(fd, a * 40, m * 40, os.POSIX_FADV_DONTNEED)   # do not push the desktop's apps to swap
            if len(buf) != m * 40:
                raise RuntimeError(f"short read in {path} at row {a}")
            raw = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 40)
            pc += pos_keys.count(raw)
            rc += rec_keys.count(raw)
    finally:
        os.close(fd)
    return i, n, pc, rc


def selfcheck():
    """The validation rows counted against themselves: each key's count is its multiplicity in validation."""
    v, pos_keys, rec_keys = load_val()
    vraw = v.view(np.uint8).reshape(-1, 40)
    want_p = np.bincount(pos_keys.row_key, minlength=len(pos_keys.hs))
    want_r = np.bincount(rec_keys.row_key, minlength=len(rec_keys.hs))
    if not ((pos_keys.count(vraw) == want_p).all() and (rec_keys.count(vraw) == want_r).all()):
        raise SystemExit("T282_OVERLAP selfcheck failed")
    print(f"T282_OVERLAP selfcheck ok: {VAL_ROWS} rows, {len(want_p)} distinct positions, {len(want_r)} distinct "
          f"records", flush=True)
    return v, pos_keys, rec_keys


def main():
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 16
    t0 = time.time()
    v, pos_keys, rec_keys = selfcheck()
    print(f"T282_OVERLAP workers={workers} cpus={sorted(os.sched_getaffinity(0))}", flush=True)
    rows = np.zeros(125, np.int64)
    P = np.zeros((125, len(pos_keys.hs)), np.int32)
    R = np.zeros((125, len(rec_keys.hs)), np.int32)
    with ProcessPoolExecutor(workers) as ex:
        for i, n, pc, rc in ex.map(scan, range(125)):
            rows[i], P[i], R[i] = n, pc, rc
            print(f"T282_CHUNK {i} rows={n} position_copies={int(pc.sum())} record_copies={int(rc.sum())} "
                  f"val_rows_with_position_copy={int((pc[pos_keys.row_key] > 0).sum())} "
                  f"val_rows_with_record_copy={int((rc[rec_keys.row_key] > 0).sum())} {time.time() - t0:.0f}s",
                  flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT.with_suffix(".npz"), rows=rows, P=P, R=R, pos_row_key=pos_keys.row_key,
                        rec_row_key=rec_keys.row_key)
    ply = v["ply"].astype(np.int64)
    po, pn = P[OLD].sum(0)[pos_keys.row_key], P[NEW].sum(0)[pos_keys.row_key]   # per validation row
    ro, rn = R[OLD].sum(0)[rec_keys.row_key], R[NEW].sum(0)[rec_keys.row_key]
    pct = lambda x: np.percentile(ply[x], [0, 25, 50, 75, 100]).tolist() if x.any() else None
    s = dict(val=f"{VAL}:0:{VAL_ROWS}", rows_old=int(rows[OLD].sum()), rows_new=int(rows[NEW].sum()),
             val_median_ply=float(np.median(ply)))
    for g, p, r in (("old", po, ro), ("new", pn, rn)):
        s[g] = dict(val_rows_with_position_copy=int((p > 0).sum()), val_rows_with_record_copy=int((r > 0).sum()),
                    ply_of_rows_with_position_copy=pct(p > 0), ply_of_rows_with_record_copy=pct(r > 0))
    s["position_copy_only_in_new"] = int(((pn > 0) & (po == 0)).sum())
    s["record_copy_only_in_new"] = int(((rn > 0) & (ro == 0)).sum())
    s["ply_of_record_copy_only_in_new"] = pct((rn > 0) & (ro == 0))
    s["position_copy_only_in_old"] = int(((po > 0) & (pn == 0)).sum())
    for lim in (20, 40, 60):    # deeper positions: repeats there are not just the common openings
        k = ply > lim
        s[f"ply_gt_{lim}"] = dict(val_rows=int(k.sum()), pos_old=int((k & (po > 0)).sum()),
                                  pos_new=int((k & (pn > 0)).sum()), rec_old=int((k & (ro > 0)).sum()),
                                  rec_new=int((k & (rn > 0)).sum()))
    s["at"] = time.strftime("%F %T")
    OUT.with_suffix(".json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(f"T282_OVERLAP_SUMMARY {json.dumps(s)}", flush=True)
    print(f"T282_OVERLAP_DONE wall={time.time() - t0:.0f}s -> {OUT}.json/.npz", flush=True)


if __name__ == "__main__":
    main()
