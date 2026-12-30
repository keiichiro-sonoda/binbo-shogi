#!/usr/bin/env python3
"""Stage 1b of docs/new_positions_plan_2026-12-10.md: count, without training or GPU, what the 64 downloaded files hold.

The downloaded files are untrusted data: run with `python -I`, this script lives outside their directory, nothing in
them is executed. Nothing but <work> is written. Same fingerprint as experiments/dedup/make_full.py (two 64-bit hashes
of bytes 0-31 of a PackedSfenValue record: count_dups.position_hash and make_slice.second_hash).

  scan  <src dir> <work> --files <tsv>   every row of every listed file (size and sha256 checked against the tsv): its
                                         two hashes, score, ply, result, and flags from cshogi (does the position decode,
                                         is the side to move in check, is the record's move legal). Keys grouped by the
                                         top 6 bits of h1 to <work>/keys/fNN.bin; every 50th row (row % 50 == 0) of each
                                         file to <work>/sample/fNN.in as a qsearch_psv input (sfen only, score +1).
  dedup <work>                           per bucket: distinct positions, copies, nested-subset distinct counts (first
                                         1, 2, 4, ... 64 files), the copies' mean score (make_slice.mean_score) and
                                         whether it is within 3000. <work>/uniq/{h1,h2,cnt,news,minply}.npy, globally
                                         sorted by (h1, h2).
  qs    <work> --engine E --evaldir D    YaneuraOu `qsearch_psv` on every sample file (experiments/alphazero/qs_replace.py),
                                         timed; the leaves' hashes and the changed / flipped flags to <work>/qs/.
  old   <work> <full_thin.bin>           reads the current training rows once (128 GB, page cache dropped behind) and
                                         marks which new distinct positions and which sampled leaves are among them.
  report <work> <out json>               the five numbers of stage 1b.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "alphazero"))
from experiments.dedup.count_dups import REC, position_hash  # noqa: E402
from experiments.dedup.make_slice import mean_score, read_blocks, second_hash  # noqa: E402

NB = 64                       # buckets = top 6 bits of h1, so bucket order is h1 order
SHIFT = np.uint64(58)
SAMPLE = 50
CUT = 3000
KEY = np.dtype([("h1", "<u8"), ("h2", "<u8"), ("s", "<i2"), ("ply", "<u2"), ("fr", "u1"), ("fl", "u1"),
                ("res", "i1")])
F_CHECK, F_BAD, F_ILLEGAL, F_SAMPLE = 1, 2, 4, 8
PLY_EDGES = np.array([21, 41, 61, 81, 101, 151, 201])
PLY_BANDS = ["1-20", "21-40", "41-60", "61-80", "81-100", "101-150", "151-200", "201+"]
SCORE_EDGES = np.array([100, 300, 600, 1000, 2000, 3001, 10000, 32000])
SCORE_BANDS = ["0-99", "100-299", "300-599", "600-999", "1000-1999", "2000-3000", "3001-9999", "10000-31999",
               "32000+"]


def file_order(names):
    """Nesting order: thread 000 of every start time first, then thread 016 of every start time, ..."""
    def key(n):
        st = int(n.split("start_time=")[1].split(".")[0])
        th = int(n.split("thread_index=")[1].split(".")[0])
        return (th, st)
    return sorted(names, key=key)


def read_files(tsv):
    with open(tsv, newline="") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r and not r[0].startswith("#") and r[0] != "file"]
    return {r[0]: (int(r[1]), r[2]) for r in rows}


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def scan_file(job):
    import cshogi
    rank, path, work, want_size, want_sha = job
    if os.path.getsize(path) != want_size:
        raise RuntimeError(f"{path}: size is not the listed one")
    board = cshogi.Board()
    sha, rows, buckets = hashlib.sha256(), 0, [[] for _ in range(NB)]
    samples = []
    stats = {"bad": 0, "check": 0, "illegal": 0}
    for rec in read_blocks(path, 0, 2_000_000):
        sha.update(rec.tobytes())
        n = len(rec)
        psv = rec.view(cshogi.PackedSfenValue).ravel()
        k = np.empty(n, KEY)
        k["h1"], k["h2"] = position_hash(rec), second_hash(rec)
        k["s"] = psv["score"]
        k["ply"] = psv["gamePly"]
        k["res"] = psv["game_result"]
        k["fr"] = rank
        fl = np.zeros(n, np.uint8)
        sfen, move = psv["sfen"], psv["move"]
        for j in range(n):
            ok = board.set_psfen(sfen[j])
            if ok is False or not board.is_ok():
                fl[j] = F_BAD
                continue
            f = F_CHECK if board.is_check() else 0
            if not board.is_legal(board.move_from_psv(int(move[j]))):
                f |= F_ILLEGAL
            fl[j] = f
        idx = np.arange(rows, rows + n)
        smp = (idx % SAMPLE) == 0
        fl[smp] |= F_SAMPLE
        k["fl"] = fl
        if smp.any():
            out = np.zeros(int(smp.sum()), cshogi.PackedSfenValue)
            out["sfen"] = sfen[smp]
            out["score"], out["gamePly"] = 1, 1
            samples.append((out, k[smp][["h1", "h2", "ply"]].copy()))
        b = (k["h1"] >> SHIFT).astype(np.int64)
        order = np.argsort(b, kind="stable")
        k, edges = k[order], np.concatenate(([0], np.cumsum(np.bincount(b, minlength=NB))))
        for c in range(NB):
            if edges[c + 1] > edges[c]:
                buckets[c].append(k[edges[c]:edges[c + 1]])
        stats["bad"] += int((fl & F_BAD).astype(bool).sum())
        stats["check"] += int((fl & F_CHECK).astype(bool).sum())
        stats["illegal"] += int((fl & F_ILLEGAL).astype(bool).sum())
        rows += n
    if sha.hexdigest() != want_sha:
        raise RuntimeError(f"{path}: sha256 is not the listed one")
    counts = [int(sum(len(a) for a in buckets[c])) for c in range(NB)]
    with open(Path(work) / "keys" / f"f{rank:02d}.bin", "wb") as f:
        for c in range(NB):
            for a in buckets[c]:
                f.write(a.tobytes())
    smp_in = np.concatenate([s[0] for s in samples])
    smp_k = np.concatenate([s[1] for s in samples])
    smp_in.tofile(Path(work) / "sample" / f"f{rank:02d}.in")
    np.save(Path(work) / "sample" / f"f{rank:02d}.keys.npy", smp_k)
    return {"rank": rank, "file": Path(path).name, "rows": rows, "sha256": sha.hexdigest(), "cells": counts,
            "sample_rows": len(smp_in), **stats}


def scan(src, work, files_tsv, workers):
    src, work = Path(src), Path(work)
    listed = read_files(files_tsv)
    names = file_order(listed)
    if len(names) != 64:
        raise SystemExit(f"{len(names)} files listed")
    (work / "keys").mkdir(parents=True)
    (work / "sample").mkdir()
    jobs = [(r, str(src / n), str(work), listed[n][0], listed[n][1]) for r, n in enumerate(names)]
    got, t0 = [], time.time()
    with Pool(workers) as pool:
        for r in pool.imap_unordered(scan_file, jobs):
            got.append(r)
            print(f"NP_SCAN {len(got)}/{len(jobs)} f{r['rank']:02d} rows={r['rows']} bad={r['bad']} "
                  f"check={r['check']} illegal={r['illegal']} elapsed={time.time() - t0:.0f}s", flush=True)
    got.sort(key=lambda r: r["rank"])
    info = {"files": got, "rows": sum(r["rows"] for r in got), "seconds": round(time.time() - t0, 1)}
    write_json(work / "scan.json", info)
    print(f"NP_SCAN_DONE rows={info['rows']} seconds={info['seconds']}", flush=True)


def read_cell(path, start, count):
    with open(path, "rb") as f:
        f.seek(start * KEY.itemsize)
        buf = f.read(count * KEY.itemsize)
    if len(buf) != count * KEY.itemsize:
        raise IOError(f"{path}: short read")
    return np.frombuffer(buf, KEY)


def bucket_keys(work, info, b):
    parts = []
    for f in info["files"]:
        cnt = f["cells"][b]
        if cnt:
            parts.append(read_cell(Path(work) / "keys" / f"f{f['rank']:02d}.bin", sum(f["cells"][:b]), cnt))
    return np.concatenate(parts)


def dedup_bucket(job):
    work, b = job
    info = json.loads((Path(work) / "scan.json").read_text())
    k = bucket_keys(work, info, b)
    if ((k["h1"] >> SHIFT) != np.uint64(b)).any():
        raise RuntimeError(f"bucket {b}: a key of another bucket")
    order = np.lexsort((k["h2"], k["h1"]))
    k = k[order]
    first = np.ones(len(k), bool)
    first[1:] = (k["h1"][1:] != k["h1"][:-1]) | (k["h2"][1:] != k["h2"][:-1])
    starts = np.flatnonzero(first)
    counts = np.diff(np.append(starts, len(k)))
    group = np.cumsum(first) - 1
    news = mean_score(k["s"], starts, counts)
    minply = np.minimum.reduceat(k["ply"], starts)
    minfr = np.minimum.reduceat(k["fr"], starts)                        # first file (nesting order) holding it
    nested = [int((minfr < (1 << j)).sum()) for j in range(7)]          # distinct among the first 1, 2, ... 64 files
    nested_rows = [int((k["fr"] < (1 << j)).sum()) for j in range(7)]
    # rows by ply band: all rows, rows that are a 2nd or later copy (sorted order: the first in sort order stays)
    band = np.searchsorted(PLY_EDGES, k["ply"], side="right")
    rows_b = np.bincount(band, minlength=len(PLY_BANDS))
    extra_b = np.bincount(band[~first], minlength=len(PLY_BANDS))
    multi_b = np.bincount(band[counts[group] > 1], minlength=len(PLY_BANDS))
    within = np.abs(news.astype(np.int32)) <= CUT
    d = Path(work) / "uniq"
    for name, arr in (("h1", k["h1"][starts]), ("h2", k["h2"][starts]), ("cnt", counts.astype(np.uint32)),
                      ("news", news), ("minply", minply)):
        np.save(d / f"b{b:02d}.{name}.npy", np.ascontiguousarray(arr))
    return {"b": b, "rows": len(k), "positions": len(starts), "within_cut": int(within.sum()),
            "rows_within_cut_raw": int((np.abs(k["s"].astype(np.int32)) <= CUT).sum()),
            "nested_positions": nested, "nested_rows": nested_rows,
            "rows_by_ply": rows_b.tolist(), "extra_by_ply": extra_b.tolist(), "multi_by_ply": multi_b.tolist(),
            "copies_hist": np.bincount(np.minimum(counts, 64)).tolist()}


def dedup(work, workers):
    work = Path(work)
    (work / "uniq").mkdir()
    t0, recs = time.time(), []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(dedup_bucket, [(str(work), b) for b in range(NB)]):
            recs.append(r)
            print(f"NP_DEDUP b{r['b']:02d} rows={r['rows']} positions={r['positions']} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
    recs.sort(key=lambda r: r["b"])
    # one globally sorted array per field (bucket order is h1 order)
    for name in ("h1", "h2", "cnt", "news", "minply"):
        arr = np.concatenate([np.load(work / "uniq" / f"b{b:02d}.{name}.npy") for b in range(NB)])
        np.save(work / "uniq" / f"{name}.npy", arr)
        for b in range(NB):
            os.unlink(work / "uniq" / f"b{b:02d}.{name}.npy")
    h1 = np.load(work / "uniq" / "h1.npy", mmap_mode="r")
    if not (np.diff(h1) >= 0).all():
        raise RuntimeError("the distinct h1 are not sorted")
    write_json(work / "dedup.json", {"buckets": recs, "seconds": round(time.time() - t0, 1)})
    print(f"NP_DEDUP_DONE rows={sum(r['rows'] for r in recs)} positions={sum(r['positions'] for r in recs)}",
          flush=True)


def run_qs(work, engine, evaldir, threads):
    import cshogi
    import qs_replace as qs
    work = Path(work)
    (work / "qs").mkdir()
    eng = qs.QSearchEngine(engine, evaldir, threads=threads)
    per, t_all = [], 0.0
    try:
        for rank in range(64):
            src = work / "sample" / f"f{rank:02d}.in"
            out = work / "qs" / f"f{rank:02d}.out"
            t = time.time()
            st = eng.run(str(src), str(out))
            dt = time.time() - t
            t_all += dt
            inp = np.fromfile(src, cshogi.PackedSfenValue)
            got = np.fromfile(out, cshogi.PackedSfenValue)
            if len(got) != len(inp):
                raise RuntimeError(f"f{rank:02d}: {len(got)} records out of {len(inp)}")
            changed, flip = qs.leaf_rows(inp, got)
            raw = got.view(np.uint8).reshape(-1, REC)
            np.save(work / "qs" / f"f{rank:02d}.leaf.npy",
                    np.rec.fromarrays([position_hash(raw), second_hash(raw), changed, flip],
                                      names="h1,h2,changed,flip"))
            os.unlink(out)
            per.append({"rank": rank, "rows": len(inp), "seconds": round(dt, 2), **st})
            print(f"NP_QS f{rank:02d} rows={len(inp)} replaced={st['replaced']} sec={dt:.1f} "
                  f"rate={len(inp) / dt:.0f}/s", flush=True)
    finally:
        eng.close()
    rows = sum(p["rows"] for p in per)
    write_json(work / "qs.json", {"engine": str(engine), "evaldir": str(evaldir), "threads": threads,
                                  "rows": rows, "replaced": sum(p["replaced"] for p in per),
                                  "seconds": round(t_all, 1), "rows_per_s": round(rows / t_all, 1), "files": per})
    print(f"NP_QS_DONE rows={rows} seconds={t_all:.0f} rate={rows / t_all:.0f}/s", flush=True)


def lookup(sh1, sh2, q1, q2):
    """Indices into the sorted (sh1, sh2) of the queries (q1, q2) that are there; -1 for the rest."""
    i = np.searchsorted(sh1, q1)
    out = np.full(len(q1), -1, np.int64)
    n = len(sh1)
    for step in range(3):                                   # equal h1 with another h2: look a few places on
        j = i + step
        ok = j < n
        jj = np.where(ok, j, 0)
        hit = ok & (out < 0) & (np.asarray(sh1[jj]) == q1) & (np.asarray(sh2[jj]) == q2)
        out[hit] = j[hit]
    return out


_CACHE = {}


def old_block(job):
    work, path, start, count = job
    work = Path(work)
    if work not in _CACHE:
        lf = np.load(work / "qs" / "leafset.npz")
        _CACHE[work] = (np.load(work / "uniq" / "h1.npy", mmap_mode="r"), np.load(work / "uniq" / "h2.npy", mmap_mode="r"),
                        {"h1": lf["h1"], "h2": lf["h2"]})
    uh1, uh2, lf = _CACHE[work]
    fd = os.open(path, os.O_RDONLY)
    try:
        buf = os.pread(fd, count * REC, start * REC)
        if len(buf) != count * REC:
            raise IOError("short read")
        os.posix_fadvise(fd, start * REC, count * REC, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    rec = np.frombuffer(buf, np.uint8).reshape(-1, REC)
    h1, h2 = position_hash(rec), second_hash(rec)
    o = np.argsort(h1)
    h1, h2 = h1[o], h2[o]
    hit = lookup(uh1, uh2, h1, h2)
    lhit = lookup(lf["h1"], lf["h2"], h1, h2)
    return int((hit >= 0).sum()), np.unique(hit[hit >= 0]), np.unique(lhit[lhit >= 0])


def old(work, full, workers, block=4_000_000):
    work, full = Path(work), Path(full)
    # the distinct leaves of the sample, sorted (the set the old rows are looked up in)
    lv = np.concatenate([np.load(work / "qs" / f"f{r:02d}.leaf.npy") for r in range(64)])
    u = np.unique(np.rec.fromarrays([lv["h1"], lv["h2"]], names="h1,h2"))
    np.savez(work / "qs" / "leafset.npz", h1=np.ascontiguousarray(u["h1"]), h2=np.ascontiguousarray(u["h2"]))
    nrows = os.path.getsize(full) // REC
    if os.path.getsize(full) % REC:
        raise SystemExit("the old file is not whole records")
    npos = len(np.load(work / "uniq" / "h1.npy", mmap_mode="r"))
    in_old = np.zeros(npos, bool)
    leaf_in_old = np.zeros(len(u), bool)
    jobs = [(str(work), str(full), s, min(block, nrows - s)) for s in range(0, nrows, block)]
    old_rows_hit, t0 = 0, time.time()
    with Pool(workers) as pool:
        for n, (c, idx, lidx) in enumerate(pool.imap_unordered(old_block, jobs), 1):
            old_rows_hit += c
            in_old[idx] = True
            leaf_in_old[lidx] = True
            if n % 50 == 0 or n == len(jobs):
                print(f"NP_OLD {n}/{len(jobs)} old_rows_hit={old_rows_hit} new_positions_in_old={int(in_old.sum())} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
    np.save(work / "uniq" / "in_old.npy", in_old)
    np.save(work / "qs" / "leaf_in_old.npy", leaf_in_old)
    write_json(work / "old.json", {"file": str(full.name), "rows": nrows, "old_rows_hit": old_rows_hit,
                                   "new_positions_in_old": int(in_old.sum()), "new_positions": npos,
                                   "sample_leaves": len(u), "sample_leaves_in_old": int(leaf_in_old.sum()),
                                   "seconds": round(time.time() - t0, 1)})
    print(f"NP_OLD_DONE old_rows_hit={old_rows_hit} new_positions_in_old={int(in_old.sum())}/{npos}", flush=True)


def band_pass(job):
    """Per bucket: rows by ply band, and those whose position is among the old rows."""
    work, b = job
    work = Path(work)
    info = json.loads((work / "scan.json").read_text())
    k = bucket_keys(work, info, b)
    uh1 = np.load(work / "uniq" / "h1.npy", mmap_mode="r")
    uh2 = np.load(work / "uniq" / "h2.npy", mmap_mode="r")
    lo = int(np.searchsorted(uh1, np.uint64(b) << SHIFT))
    hi = int(np.searchsorted(uh1, (np.uint64(b + 1) << SHIFT) - np.uint64(1), side="right")) if b < NB - 1 else len(uh1)
    sh1, sh2 = np.asarray(uh1[lo:hi]), np.asarray(uh2[lo:hi])
    idx = lookup(sh1, sh2, k["h1"], k["h2"])
    if (idx < 0).any():
        raise RuntimeError(f"bucket {b}: a row whose position is not among the distinct ones")
    in_old = np.load(work / "uniq" / "in_old.npy", mmap_mode="r")[lo:hi]
    hit = np.asarray(in_old)[idx]
    band = np.searchsorted(PLY_EDGES, k["ply"], side="right")
    sband = np.searchsorted(SCORE_EDGES, np.abs(k["s"].astype(np.int32)), side="right")
    chk = (k["fl"] & F_CHECK) > 0
    return {"b": b, "rows_by_ply": np.bincount(band, minlength=len(PLY_BANDS)).tolist(),
            "old_by_ply": np.bincount(band[hit], minlength=len(PLY_BANDS)).tolist(),
            "check_by_ply": np.bincount(band[chk], minlength=len(PLY_BANDS)).tolist(),
            "rows_by_score": np.bincount(sband, minlength=len(SCORE_BANDS)).tolist(),
            "ply_hist": np.bincount(np.minimum(k["ply"], 400), minlength=401).tolist(),
            "res": {str(v): int((k["res"] == v).sum()) for v in (-1, 0, 1)}}


def sample_view(work):
    """Per sampled row: its distinct position's index, copies, mean score, in_old; its leaf and whether it changed."""
    work = Path(work)
    uh1 = np.load(work / "uniq" / "h1.npy", mmap_mode="r")
    uh2 = np.load(work / "uniq" / "h2.npy", mmap_mode="r")
    sk = np.concatenate([np.load(work / "sample" / f"f{r:02d}.keys.npy") for r in range(64)])
    lv = np.concatenate([np.load(work / "qs" / f"f{r:02d}.leaf.npy") for r in range(64)])
    o = np.argsort(sk["h1"])
    idx = np.empty(len(sk), np.int64)
    idx[o] = lookup(uh1, uh2, sk["h1"][o], sk["h2"][o])
    if (idx < 0).any():
        raise RuntimeError("a sampled row is not among the distinct positions")
    lset = np.load(work / "qs" / "leafset.npz")
    lio = np.load(work / "qs" / "leaf_in_old.npy")
    o2 = np.argsort(lv["h1"])
    li = np.empty(len(lv), np.int64)
    li[o2] = lookup(lset["h1"], lset["h2"], lv["h1"][o2], lv["h2"][o2])
    leaf_old = lio[li]
    o3 = np.argsort(lv["h1"])
    lr = np.empty(len(lv), np.int64)
    lr[o3] = lookup(uh1, uh2, lv["h1"][o3], lv["h2"][o3])           # the leaf is a raw position of the 64 files
    return idx, lv, leaf_old, lr


def report(work, out):
    work = Path(work)
    scan_i = json.loads((work / "scan.json").read_text())
    dd = json.loads((work / "dedup.json").read_text())["buckets"]
    qsj = json.loads((work / "qs.json").read_text())
    oldj = json.loads((work / "old.json").read_text())
    with Pool(8) as pool:
        bp = pool.map(band_pass, [(str(work), b) for b in range(NB)])
    rows = scan_i["rows"]
    S = lambda key, recs: np.sum([r[key] for r in recs], axis=0)          # noqa: E731
    cnt = np.load(work / "uniq" / "cnt.npy")
    news = np.load(work / "uniq" / "news.npy")
    in_old = np.load(work / "uniq" / "in_old.npy")
    minply = np.load(work / "uniq" / "minply.npy")
    within = np.abs(news.astype(np.int32)) <= CUT
    npos = len(cnt)
    keep_raw = within & ~in_old                                           # dedup -> cut -> not in old (raw positions)
    pos_by, pos_old_by = np.zeros(len(PLY_BANDS), np.int64), np.zeros(len(PLY_BANDS), np.int64)
    for lo in range(0, npos, 1 << 26):
        pb = np.searchsorted(PLY_EDGES, minply[lo:lo + (1 << 26)], side="right")
        pos_by += np.bincount(pb, minlength=len(PLY_BANDS))
        pos_old_by += np.bincount(pb[in_old[lo:lo + (1 << 26)]], minlength=len(PLY_BANDS))
    # qs sample: per sampled row, weight 1/copies so that sums estimate counts of distinct positions
    idx, lv, leaf_old, lr = sample_view(work)
    w = 1.0 / cnt[idx]
    scale = npos / w.sum()                                                # sum of weights -> number of positions
    ch = lv["changed"].astype(bool)
    kr = keep_raw[idx]
    # a kept raw position whose leaf (changed) is among the old rows or is another raw position of the 64 files
    lost_old = kr & ch & leaf_old
    lost_raw = kr & ch & ~leaf_old & (lr >= 0) & (lr != idx)
    est_lost = (w * (lost_old | lost_raw)).sum() * scale
    res = {
        "rows": rows, "files": len(scan_i["files"]),
        "format": {"bad": sum(f["bad"] for f in scan_i["files"]), "in_check": sum(f["check"] for f in scan_i["files"]),
                   "illegal_move": sum(f["illegal"] for f in scan_i["files"]),
                   "results": {k: int(sum(b["res"][k] for b in bp)) for k in ("-1", "0", "1")},
                   "ply_bands": PLY_BANDS, "rows_by_ply": S("rows_by_ply", bp).tolist(),
                   "check_by_ply": S("check_by_ply", bp).tolist(),
                   "score_bands": SCORE_BANDS, "rows_by_score": S("rows_by_score", bp).tolist(),
                   "ply_quantiles": None},
        "dedup": {"positions": npos, "rows_extra": rows - npos, "extra_share": (rows - npos) / rows,
                  "extra_by_ply": S("extra_by_ply", dd).tolist(), "multi_by_ply": S("multi_by_ply", dd).tolist(),
                  "nested_files": [1, 2, 4, 8, 16, 32, 64],
                  "nested_rows": S("nested_rows", dd).tolist(), "nested_positions": S("nested_positions", dd).tolist(),
                  "copies_hist": np.sum([np.pad(r["copies_hist"], (0, 65 - len(r["copies_hist"]))) for r in dd],
                                        axis=0).tolist(),
                  "positions_within_cut": int(within.sum()),
                  "rows_within_cut_raw": int(sum(r["rows_within_cut_raw"] for r in dd))},
        "overlap": {"old_rows": oldj["rows"], "old_rows_whose_position_is_new_too": oldj["old_rows_hit"],
                    "new_positions_in_old": int(in_old.sum()),
                    "new_rows_in_old": int(S("old_by_ply", bp).sum()),
                    "old_by_ply": S("old_by_ply", bp).tolist(),
                    "positions_by_minply": pos_by.tolist(), "positions_in_old_by_minply": pos_old_by.tolist()},
        "qs": {"rows": int(len(lv)), "changed": int(ch.sum()), "flip": int(lv["flip"].sum()),
               "changed_by_ply_note": "see sample_by_ply",
               "seconds": qsj["seconds"], "threads": qsj["threads"], "rows_per_s": qsj["rows_per_s"],
               "leaf_in_old_rows": int((ch & leaf_old).sum()),
               "leaf_is_other_raw_rows": int((ch & ~leaf_old & (lr >= 0) & (lr != idx)).sum()),
               "unchanged_in_old_rows": int((~ch & in_old[idx]).sum())},
        "remaining": {"after_dedup": npos, "after_cut": int(within.sum()), "after_overlap_raw": int(keep_raw.sum()),
                      "est_lost_by_qs_merge": float(est_lost),
                      "est_after_qs": float(keep_raw.sum() - est_lost)},
    }
    ph = S("ply_hist", bp)
    c = np.cumsum(ph) / ph.sum()
    res["format"]["ply_quantiles"] = {q: int(np.searchsorted(c, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
    # changed share by ply band of the sampled rows (their plies were kept with their keys)
    sply = np.concatenate([np.load(work / "sample" / f"f{r:02d}.keys.npy")["ply"] for r in range(64)])
    band = np.searchsorted(PLY_EDGES, sply, side="right")
    by = np.stack([np.bincount(band, minlength=len(PLY_BANDS)), np.bincount(band[ch], minlength=len(PLY_BANDS))])
    by_old = np.bincount(band[ch & leaf_old], minlength=len(PLY_BANDS))
    res["qs"]["sample_leaf_in_old_by_ply"] = by_old.tolist()
    res["qs"]["sample_by_ply"] = {"rows": by[0].tolist(), "changed": by[1].tolist()}
    write_json(out, res)
    print(f"NP_REPORT_DONE {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("scan", "dedup", "qs", "old", "report"))
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--files")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--engine")
    ap.add_argument("--evaldir")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    if a.mode == "scan":
        scan(a.paths[0], a.paths[1], a.files, a.workers)
    elif a.mode == "dedup":
        dedup(a.paths[0], a.workers)
    elif a.mode == "qs":
        run_qs(a.paths[0], a.engine, a.evaldir, a.threads)
    elif a.mode == "old":
        old(a.paths[0], a.paths[1], a.workers)
    else:
        report(a.paths[0], a.paths[1])


if __name__ == "__main__":
    sys.exit(main())
