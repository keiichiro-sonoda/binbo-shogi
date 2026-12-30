#!/usr/bin/env python3
"""Count repeated positions in PSV teacher data (40-byte records; the position is bytes 0-31).

Measurement only: reads the chunks, writes nothing but the summary JSON. Two modes.

  exact  <chunk> [<chunk> ...]     hash every row of a few chunks and count exact repeats among them
  sample --mod 64 <chunk> ...      keep every row whose position hash is 0 modulo M. All copies of a kept position
                                   are kept, so (rows - distinct) / rows of the sample estimates the share of rows
                                   that a de-duplication of the whole input would remove.

    $VENV_PY -B -m experiments.dedup.count_dups sample --mod 64 --out <json> "$DATA_ROOT"/public/suisho5_chunks/*.bin

Reading is throttled (--mbps per worker) and the page cache is dropped behind the read, so that a pass over the
whole 320 GB does not disturb other work on the machine. CPU pinning is the caller's job.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REC = 40
BLOCK = 4_000_000  # rows per read (160 MB)
K = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB),
     np.uint64(0xD6E8FEB86659FD93))


def mix(x):
    x = (x ^ (x >> np.uint64(30))) * K[1]
    x = (x ^ (x >> np.uint64(27))) * K[2]
    return x ^ (x >> np.uint64(31))


def position_hash(rec: np.ndarray) -> np.ndarray:
    """64-bit hash of bytes 0-31 of each record (rec: uint8, shape [n, 40])."""
    w = np.ascontiguousarray(rec[:, :32]).view("<u8")
    h = mix(w[:, 0] + K[0])
    for i in (1, 2, 3):
        h = mix((h ^ w[:, i]) + K[i] * np.uint64(i + 1))
    return h


def fields(rec: np.ndarray):
    score = np.ascontiguousarray(rec[:, 32:34]).view("<i2").ravel()
    ply = np.ascontiguousarray(rec[:, 36:38]).view("<u2").ravel()
    result = rec[:, 38].view("i1")
    return score, ply, result


def scan(job):
    path, mod, mbps = job
    size = os.path.getsize(path)
    if size % REC:
        raise ValueError(f"{path}: size is not a multiple of {REC}")
    out_h, out_s, out_p, out_r = [], [], [], []
    rows = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        pos = 0
        while pos < size:
            t0 = time.monotonic()
            n = min(BLOCK * REC, size - pos)
            buf = os.pread(fd, n, pos)
            if len(buf) != n:
                raise IOError(f"{path}: short read at {pos}")
            os.posix_fadvise(fd, pos, n, os.POSIX_FADV_DONTNEED)
            pos += n
            rec = np.frombuffer(buf, np.uint8).reshape(-1, REC)
            rows += len(rec)
            h = position_hash(rec)
            score, ply, result = fields(rec)
            keep = slice(None) if mod <= 1 else (h % np.uint64(mod)) == 0
            out_h.append(h[keep].copy())
            out_s.append(score[keep].copy())
            out_p.append(ply[keep].copy())
            out_r.append(result[keep].copy())
            if mbps > 0:
                spare = n / (mbps * 1e6) - (time.monotonic() - t0)
                if spare > 0:
                    time.sleep(spare)
    finally:
        os.close(fd)
    return path, rows, np.concatenate(out_h), np.concatenate(out_s), np.concatenate(out_p), np.concatenate(out_r)


def band_table(edges, labels, key, rows_extra, first):
    """Per band of `key`: rows, rows that are a 2nd or later copy, share."""
    idx = np.searchsorted(edges, key, side="right")
    table = []
    for b, name in enumerate(labels):
        m = idx == b
        n = int(m.sum())
        extra = int((m & ~first).sum())
        table.append({"band": name, "rows": n, "extra": extra, "share": round(extra / n, 5) if n else None})
    return table


def summarize(h, score, ply, result, mod, total_rows):
    order = np.argsort(h, kind="stable")
    h, score, ply, result = h[order], score[order], ply[order], result[order]
    n = len(h)
    first = np.ones(n, bool)
    first[1:] = h[1:] != h[:-1]
    start = np.flatnonzero(first)
    count = np.diff(np.append(start, n))
    distinct = len(start)
    out = {
        "mod": mod, "rows_read": int(total_rows), "rows_in_sample": n, "distinct_in_sample": distinct,
        "extra_rows": n - distinct, "extra_share": round((n - distinct) / n, 6),
    }
    # how the rows are spread over the number of copies of their position
    edges = np.array([2, 3, 5, 9, 17, 65, 257, 1025, 65537])
    labels = ["1", "2", "3-4", "5-8", "9-16", "17-64", "65-256", "257-1024", "1025-65536", "65537+"]
    idx = np.searchsorted(edges, count, side="right")
    out["by_copies"] = [
        {"copies": name, "positions": int((idx == b).sum()), "rows": int(count[idx == b].sum()),
         "row_share": round(float(count[idx == b].sum()) / n, 6)}
        for b, name in enumerate(labels)
    ]
    out["largest_groups"] = [int(c) for c in np.sort(count)[-10:][::-1]]
    out["by_ply"] = band_table(np.array([10, 20, 30, 40, 60, 80, 120, 200]),
                               ["0-9", "10-19", "20-29", "30-39", "40-59", "60-79", "80-119", "120-199", "200+"],
                               ply, None, first)
    a = np.abs(score.astype(np.int32))
    out["by_abs_score"] = band_table(np.array([100, 300, 600, 1000, 2000, 3000, 10000]),
                                     ["0-99", "100-299", "300-599", "600-999", "1000-1999", "2000-2999",
                                      "3000-9999", "10000+"], a, None, first)
    # labels inside the groups with 2+ copies
    group = np.cumsum(first) - 1
    multi = count[group] > 1
    if multi.any():
        g = group[multi]
        _, g = np.unique(g, return_inverse=True)
        k = np.bincount(g)
        s = score[multi].astype(np.float64)
        mean = np.bincount(g, s) / k
        dev = np.abs(s - mean[g])
        t = 1.0 / (1.0 + np.exp(-np.clip(s, -32000, 32000) / 600.0))
        tm = np.bincount(g, t) / k
        r = result[multi].astype(np.int64)
        rmin = np.full(len(k), 127); rmax = np.full(len(k), -127)
        np.minimum.at(rmin, g, r); np.maximum.at(rmax, g, r)
        smin = np.full(len(k), 1 << 20); smax = np.full(len(k), -(1 << 20))
        np.minimum.at(smin, g, s.astype(np.int64)); np.maximum.at(smax, g, s.astype(np.int64))
        out["labels_in_repeated_groups"] = {
            "groups": int(len(k)), "rows": int(multi.sum()),
            "groups_with_one_score": round(float((smin == smax).mean()), 5),
            "mean_abs_dev_from_group_mean_score": round(float(dev.mean()), 3),
            "median_score_range_in_group": float(np.median(smax - smin)),
            "p90_score_range_in_group": float(np.percentile(smax - smin, 90)),
            "win_prob_600_mse_within_group_over_all_sample_rows": float(((t - tm[g]) ** 2).sum() / n),
            "groups_with_mixed_game_result": round(float((rmin != rmax).mean()), 5),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("exact", "sample"))
    ap.add_argument("chunks", nargs="+")
    ap.add_argument("--mod", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mbps", type=float, default=80.0, help="read rate per worker, MB/s (0 = no limit)")
    ap.add_argument("--out")
    a = ap.parse_args()
    mod = 1 if a.mode == "exact" else a.mod
    chunks = sorted(c for c in a.chunks if c.endswith(".bin"))
    jobs = [(c, mod, a.mbps) for c in chunks]
    hs, ss, ps, rs, total = [], [], [], [], 0
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (path, rows, h, s, p, r) in enumerate(pool.imap_unordered(scan, jobs), 1):
            hs.append(h); ss.append(s); ps.append(p); rs.append(r); total += rows
            print(f"DEDUP_SCAN {i}/{len(jobs)} {Path(path).name} rows={rows} kept={len(h)} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
    out = summarize(np.concatenate(hs), np.concatenate(ss), np.concatenate(ps), np.concatenate(rs), mod, total)
    out["chunks"] = [Path(c).name for c in chunks]
    out["seconds"] = round(time.time() - t0, 1)
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")
    print(text)
    print(f"DEDUP_DONE rows={total} sample={out['rows_in_sample']} extra_share={out['extra_share']}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
