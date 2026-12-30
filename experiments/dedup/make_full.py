#!/usr/bin/env python3
"""One row per position over the WHOLE public data, written chunk by chunk in the input's order (after Task 292).

make_slice.py does this for one position in eight (the rows whose position hash is 0 modulo 8). Here all eight
residues are done with the same rule, so the rows of residue 0 in this tool's output are, in order and byte for byte,
make_slice.py's slice_dedup.bin (and with --cut, make_both.py's slice_both.bin). `write` checks that against a sha256.

  scan    <work> <chunk dir>     every chunk listed in the ledger (rows and sha256 checked while it is read): for each
                                 row its two position hashes, its score and its number among the rows of its residue,
                                 to <work>/keys/cNNN.bin, grouped by (residue, bucket). <work>/scan.json has the counts.
  decide  <work>                 per residue: which copy of each position stays (make_slice.py's rule: the smallest
                                 hash of (position, row number)) and its new score (the copies' mean target taken
                                 back to a score), to <work>/dec/rN.keep.npy, rN.news.npy and rN.json (with the
                                 sha256 of the two arrays as they were in memory). Then `seal`.
                                 The key files are read whole, not throttled (--mbps is not used here).
  seal    <work>                 <work>/dec/seal.json: per residue the sha256 of the two arrays read back from the
                                 files (they must be the ones decide had in memory), the number of kept rows and
                                 the number of them with |new score| <= CUT. `write` refuses decision files that
                                 are not the sealed ones, and its row counts must be these.
  write   <work> <chunk dir> <dest>
                                 <dest>/full_thin.bin: the kept rows of every chunk, in the chunks' order and each
                                 chunk's own order, with the new score (one file, as make_slice.py's, so that the
                                 trainer's ranges are cut the same way). --cut N keeps only |new score| <= N. --keep
                                 T/D keeps only the positions whose third hash is below T modulo D (to match a number
                                 of updates; a whole position stays or goes). <dest>/full.json: the file's rows and
                                 sha256, the rows from each chunk, and the sha256 of the residue-0 rows before --keep.
                                 --res0 ROWS:SHA256 is the small frame's file: the residue-0 rows must be it, or
                                 no full.json is written. The key files are not needed (only decide's records are).
  selftest                       a made-up input against make_slice.py run once per residue, and make_both.py.

Reading is throttled (--mbps per worker) and the page cache is dropped behind it; CPU pinning is the caller's job.
Nothing but <work> and <dest> is written, and nothing there is overwritten.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.dedup.count_dups import K, REC, mix, position_hash  # noqa: E402
from experiments.dedup.make_slice import (BUCKETS, KEY, MOD, Appender, mean_score, read_blocks,  # noqa: E402
                                          row_check, second_hash, wrapped_sum)

BLOCK = 4_000_000
NAME, RECORD, SEAL = "full_thin.bin", "full.json", "seal.json"
CUT = 3000                                                 # the line `seal` counts for (make_slice.py's CUT)
CELLS = MOD * BUCKETS
EDGES = np.array([2, 3, 5, 9, 65, 1025, 65537])
BANDS = ["1", "2", "3-4", "5-8", "9-64", "65-1024", "1025-65536", "65537+"]
K3 = np.uint64(0x2545F4914F6CDD1D)
U64 = 2 ** 64 - 1


def chunk_name(i):
    return f"suisho5_c{i:03d}.bin"


def chunk_files(chunk_dir):
    """Chunk number -> file name, for every suisho5_cNNN*.bin in the directory (the last one is named .partial.bin)."""
    names = {}
    for p in sorted(Path(chunk_dir).glob("suisho5_c*.bin")):
        i = int(p.name.split("_c")[1][:3])
        if i in names:
            raise SystemExit(f"two files for chunk {i}: {names[i]} and {p.name}")
        names[i] = p.name
    return names


def read_ledger(path):
    with open(path, newline="") as f:
        return [(int(r["index"]), int(r["rows"]), r["sha256"]) for r in csv.DictReader(f, delimiter="\t")]


def third_hash(h2):
    return mix(h2 ^ K3)


def link_new(tmp, dst):
    os.link(tmp, dst)                  # never replaces a file that is there
    os.unlink(tmp)


def save_new(path, arr):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    link_new(tmp, path)


def write_json_new(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    link_new(tmp, path)


def block_keys(rec, counters):
    """Hashes, score, residue and the row's number among its residue's rows (counters carry on across blocks)."""
    h1 = position_hash(rec)
    h2 = second_hash(rec)
    s = np.ascontiguousarray(rec[:, 32:34]).view("<i2").ravel()
    res = (h1 % np.uint64(MOD)).astype(np.int64)
    i = np.empty(len(rec), np.int64)
    for r in range(MOD):
        m = res == r
        c = int(m.sum())
        i[m] = counters[r] + np.arange(c, dtype=np.int64)
        counters[r] += c
    return h1, h2, s, res, i


def scan_chunk(job):
    idx, path, keydir, mbps, block = job
    name = Path(path).name
    sha, rows, counters = hashlib.sha256(), 0, np.zeros(MOD, np.int64)
    cells = [[] for _ in range(CELLS)]
    for rec in read_blocks(path, mbps, block):
        sha.update(rec.tobytes())
        rows += len(rec)
        h1, h2, s, res, i = block_keys(rec, counters)
        k = np.empty(len(rec), KEY)
        k["i"], k["h1"], k["h2"], k["s"] = i, h1, h2, s
        cell = res * BUCKETS + ((h1 // np.uint64(MOD)) % np.uint64(BUCKETS)).astype(np.int64)
        order = np.argsort(cell, kind="stable")                 # input order kept inside a cell
        k, edges = k[order], np.concatenate(([0], np.cumsum(np.bincount(cell, minlength=CELLS))))
        for c in range(CELLS):
            if edges[c + 1] > edges[c]:
                cells[c].append(k[edges[c]:edges[c + 1]])
    counts = [int(sum(len(a) for a in cells[c])) for c in range(CELLS)]
    tmp = Path(keydir) / f"c{idx:03d}.bin.part"
    with open(tmp, "wb") as f:
        for c in range(CELLS):
            for a in cells[c]:
                f.write(a.tobytes())
        f.flush()
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    link_new(tmp, Path(keydir) / f"c{idx:03d}.bin")
    return {"index": idx, "file": name, "rows": rows, "sha256": sha.hexdigest(), "cells": counts,
            "res": [int(c) for c in counters]}


def scan(work, chunk_dir, ledger_path, workers, mbps, block=BLOCK):
    work, chunk_dir = Path(work), Path(chunk_dir)
    ledger = read_ledger(ledger_path)
    if (work / "scan.json").exists() or (work / "keys").exists():
        raise SystemExit(f"{work} already has a scan; use a new directory")
    names = chunk_files(chunk_dir)
    if sorted(names) != sorted(i for i, _, _ in ledger):
        raise SystemExit(f"the chunk numbers in {chunk_dir} are not the ledger's ({len(names)} files, "
                         f"{len(ledger)} ledger rows)")
    for i, rows, _ in ledger:
        if os.path.getsize(chunk_dir / names[i]) != rows * REC:
            raise SystemExit(f"{names[i]} is not {rows} rows")
    (work / "keys").mkdir(parents=True)
    jobs = [(i, str(chunk_dir / names[i]), str(work / "keys"), mbps, block) for i, _, _ in ledger]
    want, got, t0 = {i: (rows, sha) for i, rows, sha in ledger}, [], time.time()
    with Pool(workers) as pool:
        for n, r in enumerate(pool.imap(scan_chunk, jobs), 1):
            if (r["rows"], r["sha256"]) != want[r["index"]]:
                raise SystemExit(f"FULL_SCAN {r['file']} is not the chunk the ledger lists")
            got.append(r)
            print(f"FULL_SCAN {n}/{len(jobs)} c{r['index']:03d} rows={r['rows']} elapsed={time.time() - t0:.0f}s",
                  flush=True)
    info = {"mod": MOD, "buckets": BUCKETS, "ledger_sha256": hashlib.sha256(Path(ledger_path).read_bytes()).hexdigest(),
            "rows": sum(r["rows"] for r in got), "chunks": got, "seconds": round(time.time() - t0, 1)}
    write_json_new(work / "scan.json", info)
    print(f"FULL_SCAN_DONE chunks={len(got)} rows={info['rows']}", flush=True)
    return info


def read_part(path, count, start):
    """count key records from record number start, the pages dropped from the cache behind the read."""
    fd = os.open(path, os.O_RDONLY)
    try:
        n, off = count * KEY.itemsize, start * KEY.itemsize
        buf = bytearray(n)
        got = os.preadv(fd, [buf], off)
        if got != n:
            raise IOError(f"{path}: short read ({got} of {n} bytes at {off})")
        os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return np.frombuffer(buf, KEY)


def res_offsets(info):
    """Per chunk, per residue: the number of that residue's rows in the chunks before it. Last row: the totals."""
    per = np.array([c["res"] for c in info["chunks"]], np.int64)
    return np.vstack([np.zeros((1, MOD), np.int64), np.cumsum(per, axis=0)])


def decide_res(job):
    work, res, mbps = job
    work = Path(work)
    info = json.loads((work / "scan.json").read_text())
    off = res_offsets(info)
    n = int(off[-1, res])
    if n >= 1 << 32:
        raise RuntimeError("more than 2^32 rows in a residue")
    keep, news = np.zeros(n, bool), np.zeros(n, "<i2")
    copies, changed, sum_keys, seen, t0 = np.zeros(8, np.int64), 0, 0, 0, time.time()
    for b in range(BUCKETS):
        cell, parts = res * BUCKETS + b, []
        for ci, c in enumerate(info["chunks"]):
            cnt = c["cells"][cell]
            if not cnt:
                continue
            start = sum(c["cells"][:cell])
            a = read_part(work / "keys" / f"c{c['index']:03d}.bin", cnt, start)
            if int(a["i"].max()) >= c["res"][res]:
                raise RuntimeError("a row number is outside its chunk")
            a["i"] += np.uint32(off[ci, res])
            parts.append(a)
        k = np.concatenate(parts) if parts else np.empty(0, KEY)
        del parts
        seen += len(k)
        if ((k["h1"] % np.uint64(MOD)) != np.uint64(res)).any() or \
                (((k["h1"] // np.uint64(MOD)) % np.uint64(BUCKETS)) != np.uint64(b)).any():
            # copies of a position must all be in one cell, or they would be kept once per cell
            raise RuntimeError(f"a key in residue {res} bucket {b} belongs to another cell")
        sum_keys = (sum_keys + wrapped_sum(row_check(k["i"], k["h1"], k["h2"], k["s"]))) & U64
        r = mix((k["h1"] * K[1]) ^ (k["i"].astype(np.uint64) * K[2] + K[3]))     # which copy stays: smallest r
        order = np.lexsort((r, k["h2"], k["h1"]))
        k = k[order]
        del r, order
        first = np.ones(len(k), bool)
        first[1:] = (k["h1"][1:] != k["h1"][:-1]) | (k["h2"][1:] != k["h2"][:-1])
        starts = np.flatnonzero(first)
        counts = np.diff(np.append(starts, len(k)))
        score = mean_score(k["s"], starts, counts)
        idx = k["i"][starts]
        if keep[idx].any():
            raise RuntimeError("a row was chosen twice")
        keep[idx], news[idx] = True, score
        changed += int((score != k["s"][starts]).sum())
        np.add.at(copies, np.searchsorted(EDGES, counts, side="right"), counts)
        print(f"FULL_BUCKET res={res} {b + 1}/{BUCKETS} rows={len(k)} positions={len(starts)} "
              f"elapsed={time.time() - t0:.0f}s", flush=True)
        del k
    if seen != n or int(copies.sum()) != n:
        raise RuntimeError(f"residue {res}: keys hold {seen} rows, the scan counted {n}")
    rec = {"res": res, "rows": n, "positions": int(keep.sum()), "rows_whose_score_changed": changed,
           "rows_by_copies": dict(zip(BANDS, (int(c) for c in copies))), "sum_keys": sum_keys,
           "keep_data_sha256": hashlib.sha256(keep.tobytes()).hexdigest(),          # as they are in memory, before
           "news_data_sha256": hashlib.sha256(news.tobytes()).hexdigest(),          # they go to the files
           "seconds": round(time.time() - t0, 1)}
    save_new(work / "dec" / f"r{res}.keep.npy", keep)
    save_new(work / "dec" / f"r{res}.news.npy", news)
    write_json_new(work / "dec" / f"r{res}.json", rec)               # last: its presence means the residue is whole
    return rec


def decide(work, workers, mbps, only=None):
    work = Path(work)
    (work / "dec").mkdir(exist_ok=True)
    todo = [r for r in (range(MOD) if only is None else only) if not (work / "dec" / f"r{r}.json").exists()]
    for r in todo:
        for f in (f"r{r}.keep.npy", f"r{r}.news.npy"):
            if (work / "dec" / f).exists():
                raise SystemExit(f"{work}/dec has {f} without r{r}.json (a decide that stopped in between): "
                                 f"move it away and decide again")
    with Pool(workers) as pool:
        for rec in pool.imap_unordered(decide_res, [(str(work), r, mbps) for r in todo]):
            print(f"FULL_DECIDE res={rec['res']} rows={rec['rows']} positions={rec['positions']} "
                  f"({100 * rec['positions'] / max(rec['rows'], 1):.2f}%)", flush=True)
    recs = [json.loads((work / "dec" / f"r{r}.json").read_text()) for r in range(MOD)
            if (work / "dec" / f"r{r}.json").exists()]
    if len(recs) == MOD:
        print(f"FULL_DECIDE_DONE rows={sum(r['rows'] for r in recs)} positions={sum(r['positions'] for r in recs)}",
              flush=True)
        if not (work / "dec" / SEAL).exists():
            seal(work, workers)
    return recs


STEP = 1 << 24                                             # rows per piece when the decision files are read back


def read_back(d, res):
    """The two decision files of a residue, memory-mapped and read in pieces: the sha256 of each array's data, the
    number of kept rows and the number of them within CUT."""
    keep = np.load(d / f"r{res}.keep.npy", mmap_mode="r")
    news = np.load(d / f"r{res}.news.npy", mmap_mode="r")
    if keep.dtype != np.bool_ or news.dtype != np.dtype("<i2") or keep.shape != news.shape or keep.ndim != 1:
        raise RuntimeError(f"residue {res}: the decision files are not a bool and an int16 array of one length")
    hk, hn, positions, within = hashlib.sha256(), hashlib.sha256(), 0, 0
    for lo in range(0, len(keep), STEP):
        k, v = np.ascontiguousarray(keep[lo:lo + STEP]), np.ascontiguousarray(news[lo:lo + STEP])
        hk.update(k.tobytes())
        hn.update(v.tobytes())
        positions += int(k.sum())
        within += int((k & (np.abs(v.astype(np.int32)) <= CUT)).sum())
    return len(keep), positions, within, hk.hexdigest(), hn.hexdigest()


def seal_res(job):
    work, res = job
    d = Path(work) / "dec"
    rec = json.loads((d / f"r{res}.json").read_text())
    rows, positions, within, hk, hn = read_back(d, res)
    if (rows, positions, hk, hn) != (rec["rows"], rec["positions"], rec.get("keep_data_sha256"),
                                     rec.get("news_data_sha256")):
        # also a record without the two sha256 (written by an older decide): decide that residue again
        raise RuntimeError(f"residue {res}: the decision files are not the arrays its record describes")
    return {"res": res, "rows": rows, "positions": positions, "within_cut": within,
            "keep_data_sha256": hk, "news_data_sha256": hn}


def seal(work, workers):
    work = Path(work)
    if (work / "dec" / SEAL).exists():
        raise SystemExit(f"{work}/dec is already sealed")
    with Pool(workers) as pool:
        per = sorted(pool.imap_unordered(seal_res, [(str(work), r) for r in range(MOD)]), key=lambda r: r["res"])
    out = {"cut_line": CUT, "res": per, "rows": sum(r["rows"] for r in per),
           "positions": sum(r["positions"] for r in per), "within_cut": sum(r["within_cut"] for r in per)}
    write_json_new(work / "dec" / SEAL, out)
    print(f"FULL_SEAL rows={out['rows']} positions={out['positions']} within_cut={out['within_cut']}", flush=True)
    return out


def check_seal(job):
    work, r = job
    rows, positions, within, hk, hn = read_back(Path(work) / "dec", r["res"])
    return r["res"], (rows, positions, within, hk, hn) == (r["rows"], r["positions"], r["within_cut"],
                                                           r["keep_data_sha256"], r["news_data_sha256"])


def write_chunk(job):
    ci, idx, path, work, cut, keep_t, keep_d, mbps, block = job
    work, name = Path(work), Path(path).name
    info = json.loads((work / "scan.json").read_text())
    off = res_offsets(info)
    lo, hi = off[ci], off[ci + 1]
    keeps = [np.load(work / "dec" / f"r{r}.keep.npy", mmap_mode="r")[lo[r]:hi[r]] for r in range(MOD)]
    newss = [np.load(work / "dec" / f"r{r}.news.npy", mmap_mode="r")[lo[r]:hi[r]] for r in range(MOD)]
    sha, rows, counters = hashlib.sha256(), 0, np.zeros(MOD, np.int64)
    sums, res0, outs, before_keep = [0] * MOD, [], [], 0
    for rec in read_blocks(path, mbps, block):
        sha.update(rec.tobytes())
        rows += len(rec)
        h1, h2, s, res, i = block_keys(rec, counters)
        sel, new = np.zeros(len(rec), bool), np.zeros(len(rec), "<i2")
        for r in range(MOD):
            m = res == r
            sel[m], new[m] = keeps[r][i[m]], newss[r][i[m]]
            gi = (i[m] + lo[r]).astype(np.uint64)
            sums[r] = (sums[r] + wrapped_sum(row_check(gi, h1[m], h2[m], s[m]))) & U64
        if cut is not None:
            sel &= np.abs(new.astype(np.int32)) <= cut
        out = rec[sel].copy()
        out[:, 32:34] = new[sel].view(np.uint8).reshape(-1, 2)
        before_keep += len(out)
        res0.append(out[res[sel] == 0].tobytes())
        if keep_d:
            out = out[(third_hash(h2[sel]) % np.uint64(keep_d)) < np.uint64(keep_t)]
        outs.append(out.tobytes())
    want = info["chunks"][ci]
    if (rows, sha.hexdigest(), [int(c) for c in counters]) != (want["rows"], want["sha256"], want["res"]):
        raise RuntimeError(f"{name} is not the chunk that was scanned")
    out = b"".join(outs)
    return {"index": idx, "chunk": name, "rows": len(out) // REC, "rows_in": rows,
            "rows_before_keep": before_keep}, sums, b"".join(res0), out


class Inline:
    """Pool's three calls used by write, run in this process and in order (the self-test's stand-in)."""

    def __init__(self, workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def imap_unordered(self, fn, jobs):
        return [fn(j) for j in jobs]

    def apply_async(self, fn, args):
        out = fn(*args)
        return type("Done", (), {"get": lambda self: out})()


def write(work, chunk_dir, dest, workers, mbps, cut=None, keep=None, res0=None, block=BLOCK, pool_cls=Pool):
    work, chunk_dir, dest = Path(work), Path(chunk_dir), Path(dest)
    info = json.loads((work / "scan.json").read_text())
    recs = [json.loads((work / "dec" / f"r{r}.json").read_text()) for r in range(MOD)]     # all eight must be there
    sealed = json.loads((work / "dec" / SEAL).read_text())
    if cut is not None and cut != sealed["cut_line"]:
        raise SystemExit(f"--cut {cut} is not the sealed line {sealed['cut_line']} (its row count is not known)")
    keep_t, keep_d = keep if keep else (0, 0)
    if keep and not 0 < keep_t < keep_d:
        raise SystemExit("--keep T/D needs 0 < T < D")
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise SystemExit(f"{dest} is not empty; use a new directory")
    jobs = [(ci, c["index"], str(chunk_dir / c["file"]), str(work), cut, keep_t, keep_d, mbps, block)
            for ci, c in enumerate(info["chunks"])]
    files, sums, sha0, rows0, t0 = [], [0] * MOD, hashlib.sha256(), 0, time.time()
    part = dest / (NAME + ".part")
    with pool_cls(workers) as pool:
        changed = [r for r, same in pool.imap_unordered(globals()['check_seal'], [(str(work), r) for r in sealed["res"]]) if not same]
        if changed or len(sealed["res"]) != MOD:
            raise RuntimeError(f"the decision files of residues {sorted(changed)} are not the sealed ones")
        w = Appender(part)
        waiting, todo = [], list(jobs)
        for n in range(1, len(jobs) + 1):
            while todo and len(waiting) <= workers:          # input order, at most workers + 1 chunks not yet written
                waiting.append(pool.apply_async(write_chunk, (todo.pop(0),)))
            f, s, b0, rows_out = waiting.pop(0).get()
            w.write(np.frombuffer(rows_out, np.uint8))
            del rows_out
            files.append(f)
            sums = [(a + b) & U64 for a, b in zip(sums, s)]
            sha0.update(b0)
            rows0 += len(b0) // REC
            print(f"FULL_WRITE {n}/{len(jobs)} {f['chunk']} in={f['rows_in']} out={f['rows']} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
        # the workers opened the decision files again for every chunk: they must still be the sealed ones now
        changed = [r for r, same in pool.imap_unordered(globals()['check_seal'], [(str(work), r) for r in sealed["res"]]) if not same]
        if changed:
            w.close()
            raise RuntimeError(f"the decision files of residues {sorted(changed)} changed while the rows were written")
    got = w.close()
    positions = sum(r["positions"] for r in recs)
    before = sum(f["rows_before_keep"] for f in files)
    if sums != [r["sum_keys"] for r in recs] or before != (sealed["positions"] if cut is None else sealed["within_cut"]) \
            or positions != sealed["positions"] or got["rows"] != sum(f["rows"] for f in files):
        # the rows read now are not the rows the decisions were made from (or the counts do not add up): the data
        # file stays under its .part name and no full.json is written, so nothing can use it
        raise RuntimeError("the chunks do not match the keys the decisions were made from")
    if res0 is not None and (rows0, sha0.hexdigest()) != tuple(res0):
        raise RuntimeError(f"the residue-0 rows ({rows0} rows, sha256 {sha0.hexdigest()[:12]}) are not the small "
                           f"frame's file ({res0[0]} rows, sha256 {res0[1][:12]})")
    link_new(part, dest / NAME)
    out = {"file": NAME, "rows": got["rows"], "sha256": got["sha256"], "chunks": files,
           "rows_in": info["rows"], "positions": positions,
           "cut_line": cut, "keep": [keep_t, keep_d] if keep else None, "rows_before_keep": before,
           "res0_before_keep": {"rows": rows0, "sha256": sha0.hexdigest()}, "res0_checked": res0 is not None,
           "ledger_sha256": info["ledger_sha256"], "seconds": round(time.time() - t0, 1)}
    write_json_new(dest / RECORD, out)
    print(f"FULL_WRITE_DONE in={info['rows']} out={out['rows']} ({100 * out['rows'] / info['rows']:.2f}%) "
          f"res0_rows={rows0} res0_sha256={out['res0_before_keep']['sha256']}", flush=True)
    return out


def selftest():
    from experiments.dedup import make_both, make_slice
    rng = np.random.default_rng(294)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src = d / "src"
        src.mkdir()
        # few distinct positions, many copies, scores on both sides of the line; three chunks of unequal size
        pool_pos = rng.integers(0, 256, size=(700, 32), dtype=np.uint8)
        sizes, ledger, chunks = (5000, 1, 7300), ["index\trows\tsha256\tfirst_record"], []
        first = 0
        fname = [chunk_name(0), chunk_name(1), chunk_name(2).replace(".bin", ".partial.bin")]
        for i, n in enumerate(sizes):
            rec = rng.integers(0, 256, size=(n, REC), dtype=np.uint8)
            rec[:, :32] = pool_pos[rng.integers(0, len(pool_pos), size=n)]
            rec[: n // 3, :32] = rng.integers(0, 256, size=(n // 3, 32), dtype=np.uint8)      # some seen once
            rec[:, 32:34] = rng.integers(-6000, 6001, size=n).astype("<i2").view(np.uint8).reshape(-1, 2)
            (src / fname[i]).write_bytes(rec.tobytes())
            ledger.append(f"{i}\t{n}\t{hashlib.sha256(rec.tobytes()).hexdigest()}\t{first}")
            first += n
            chunks.append(rec)
        (d / "ledger.tsv").write_text("\n".join(ledger) + "\n")
        allrec = np.concatenate(chunks)
        work = d / "work"
        info = scan(work, src, d / "ledger.tsv", 2, 0, block=777)
        assert info["rows"] == len(allrec) and sum(sum(c["cells"]) for c in info["chunks"]) == len(allrec)
        import experiments.dedup.make_full as me           # decide without its seal, to change a file in between
        real_seal, me.seal = me.seal, lambda *a, **k: None
        try:
            recs = me.decide(work, 2, 0)
        finally:
            me.seal = real_seal
        assert len(recs) == MOD and sum(r["rows"] for r in recs) == len(allrec) and not (work / "dec" / SEAL).exists()
        f1 = work / "dec" / "r1.news.npy"                  # one kept row's new score, residue 1, before the seal
        orig = f1.read_bytes()
        arr, kp1 = np.load(f1), np.load(work / "dec" / "r1.keep.npy")
        arr[np.flatnonzero(kp1)[0]] += 1
        with open(f1, "wb") as fh:
            np.save(fh, arr)
        try:
            seal(work, 2)
            raise AssertionError("decision files changed before the seal were sealed")
        except RuntimeError as e:
            assert "residue 1" in str(e)
        assert not (work / "dec" / SEAL).exists()
        f1.write_bytes(orig)
        r1 = json.loads((work / "dec" / "r1.json").read_text())      # a record of an older decide (no sha256)
        (work / "dec" / "r1.json").write_text(json.dumps({k: v for k, v in r1.items() if "data_sha256" not in k}))
        try:
            seal(work, 2)
            raise AssertionError("a record without the arrays' sha256 was sealed")
        except RuntimeError as e:
            assert "residue 1" in str(e)
        (work / "dec" / "r1.json").write_text(json.dumps(r1, indent=1) + "\n")
        seal(work, 2)
        sealed = json.loads((work / "dec" / SEAL).read_text())
        assert sealed["rows"] == len(allrec) and sealed["positions"] == sum(r["positions"] for r in recs)
        full = write(work, src, d / "dd", 2, 0, block=1013)
        got = np.frombuffer((d / "dd" / NAME).read_bytes(), np.uint8).reshape(-1, REC)
        h_all, h_got = position_hash(allrec), position_hash(got)
        distinct = len({r[:32].tobytes() for r in allrec})
        assert len(got) == distinct == full["rows"] == full["positions"] and len(np.unique(h_got)) == len(got)
        assert 0 < distinct < len(allrec)
        # the oracle: make_slice.py, run once per residue, on the same chunks
        paths = [str(src / fname[i]) for i in range(len(sizes))]
        assert [f["chunk"] for f in full["chunks"]] == fname and sum(f["rows"] for f in full["chunks"]) == len(got)
        assert [f["rows_in"] for f in full["chunks"]] == list(sizes) and full["chunks"][1]["rows"] in (0, 1)
        assert full["sha256"] == hashlib.sha256(got.tobytes()).hexdigest() and full["file"] == NAME
        assert json.loads((d / "dd" / RECORD).read_text()) == full and not (d / "dd" / (NAME + ".part")).exists()
        for r in range(MOD):
            out = d / f"slice{r}"
            make_slice.scan(out, paths, 1, 0, block=555, res=r)
            fin = make_slice.finish(out, 0, block=555)
            want = (out / "slice_dedup.bin").read_bytes()
            mine = got[(h_got % np.uint64(MOD)) == np.uint64(r)].tobytes()
            assert mine == want, f"residue {r}: not make_slice.py's rows"
            assert recs[r]["positions"] == fin["positions"] and recs[r]["rows"] == fin["all"]["rows"]
            assert recs[r]["rows_by_copies"] == fin["rows_by_copies"]
            assert recs[r]["rows_whose_score_changed"] == fin["rows_whose_score_changed"]
            if r == 0:
                assert full["res0_before_keep"] == {"rows": fin["dedup"]["rows"], "sha256": fin["dedup"]["sha256"]}
                both = make_both.build(out, d / "both0", 0, block=333)
        assert int((h_all % np.uint64(MOD) == 0).sum()) > 0
        # the sealed counts are the rows `write` makes, known before it runs (the keep share is chosen from them)
        sc_all = np.ascontiguousarray(got[:, 32:34]).view("<i2").ravel().astype(np.int32)
        assert sealed["positions"] == len(got) == full["rows_before_keep"]
        assert sealed["within_cut"] == int((np.abs(sc_all) <= CUT).sum()) and sealed["cut_line"] == CUT == 3000
        fin0 = json.loads((d / "slice0" / "finish.json").read_text())["dedup"]
        ok0 = write(work, src, d / "dd0", 2, 0, res0=(fin0["rows"], fin0["sha256"]), block=1013)
        assert ok0["res0_checked"] and ok0["sha256"] == full["sha256"] and not full["res0_checked"]
        for wrong in ((fin0["rows"] + 1, fin0["sha256"]), (fin0["rows"], "0" * 64)):
            try:
                write(work, src, d / f"dd_wrong{wrong[0]}_{wrong[1][:2]}", 2, 0, res0=wrong, block=1013)
                raise AssertionError("residue-0 rows that are not the small frame's were accepted")
            except RuntimeError as e:
                assert "not the small" in str(e)
            assert not (d / f"dd_wrong{wrong[0]}_{wrong[1][:2]}" / RECORD).exists()
        # --cut: the rows within the line, by the new score; residue 0 is make_both.py's file
        cut = write(work, src, d / "bt", 2, 0, cut=3000, res0=(both["both"]["rows"], both["both"]["sha256"]), block=1013)
        assert cut["rows_before_keep"] == sealed["within_cut"] and cut["res0_checked"]
        try:
            write(work, src, d / "bt2000", 2, 0, cut=2000)
            raise AssertionError("a line that was not sealed was accepted")
        except SystemExit as e:
            assert "sealed line" in str(e)
        gc = np.frombuffer((d / "bt" / NAME).read_bytes(), np.uint8).reshape(-1, REC)
        sc = np.ascontiguousarray(got[:, 32:34]).view("<i2").ravel().astype(np.int32)
        assert gc.tobytes() == got[np.abs(sc) <= 3000].tobytes() and 0 < len(gc) < len(got)
        assert cut["res0_before_keep"] == {"rows": both["both"]["rows"], "sha256": both["both"]["sha256"]}
        # --keep: whole positions stay or go, about T/D of them, the others unchanged and in order
        kp = write(work, src, d / "kp", 2, 0, keep=(3, 4), block=1013)
        gk = np.frombuffer((d / "kp" / NAME).read_bytes(), np.uint8).reshape(-1, REC)
        stay = (third_hash(second_hash(got)) % np.uint64(4)) < np.uint64(3)
        assert gk.tobytes() == got[stay].tobytes() and 0.6 < len(gk) / len(got) < 0.9
        assert kp["res0_before_keep"] == full["res0_before_keep"] and kp["rows_before_keep"] == len(got)
        assert kp["rows"] == len(gk) and cut["rows"] == len(gc) and cut["rows_before_keep"] == len(gc)
        # a decision file changed after the seal (one kept row's new score, residue 1): write refuses
        f1 = work / "dec" / "r1.news.npy"
        orig = f1.read_bytes()
        arr, kp1 = np.load(f1), np.load(work / "dec" / "r1.keep.npy")
        arr[np.flatnonzero(kp1)[0]] += 1
        with open(f1, "wb") as fh:
            np.save(fh, arr)
        try:
            write(work, src, d / "mut", 2, 0)
            raise AssertionError("a changed decision file was accepted")
        except RuntimeError as e:
            assert "not the sealed ones" in str(e) and "[1]" in str(e)
        assert not (d / "mut" / RECORD).exists() and not (d / "mut" / NAME).exists()
        f1.write_bytes(orig)
        # ... and one changed after write's first check, before the chunks are read: the check after the last chunk
        real_check, calls = me.check_seal, []
        try:
            def late(job):
                ok = real_check(job)
                calls.append(job[1]["res"])
                if len(calls) == MOD:                      # the first round of checks is over: change residue 1 now
                    with open(f1, "wb") as fh:
                        np.save(fh, arr)
                return ok
            me.check_seal = late
            me.write(work, src, d / "mut2", 1, 0, pool_cls=me.Inline)
            raise AssertionError("decision files changed during the write were accepted")
        except RuntimeError as e:
            assert "changed while the rows were written" in str(e) and "[1]" in str(e)
        finally:
            me.check_seal = real_check
        assert not (d / "mut2" / RECORD).exists() and not (d / "mut2" / NAME).exists()
        f1.write_bytes(orig)
        try:
            seal(work, 1)
            raise AssertionError("a second seal was accepted")
        except SystemExit as e:
            assert "already sealed" in str(e)
        # nothing is overwritten
        for fn, args in ((scan, (work, src, d / "ledger.tsv", 1, 0)), (write, (work, src, d / "dd", 1, 0))):
            try:
                fn(*args)
                raise AssertionError("a second run was accepted")
            except SystemExit as e:
                assert "already" in str(e) or "not empty" in str(e)
        # a chunk changed after the scan: write refuses and leaves no full.json
        bad = chunks[2].copy()
        bad[11, 33] ^= 1
        (src / fname[2]).write_bytes(bad.tobytes())
        try:
            write(work, src, d / "bad", 1, 0)
            raise AssertionError("a changed chunk was accepted")
        except RuntimeError as e:
            assert "not the chunk that was scanned" in str(e)
        assert not (d / "bad" / RECORD).exists() and not (d / "bad" / NAME).exists()
        # a chunk that is not the ledger's: scan refuses
        try:
            scan(d / "work2", src, d / "ledger.tsv", 1, 0)
            raise AssertionError("a chunk that is not the ledger's was scanned")
        except SystemExit as e:
            assert "not the chunk the ledger lists" in str(e)
        assert not (d / "work2" / "scan.json").exists()
    print("FULL_SELFTEST ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("scan", "decide", "seal", "write", "selftest"))
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--ledger", default="docs/suisho5_chunks.tsv")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mbps", type=float, default=80.0, help="read rate per worker, MB/s (0 = no limit)")
    ap.add_argument("--cut", type=int)
    ap.add_argument("--keep", help="T/D: keep the positions whose third hash is below T modulo D")
    ap.add_argument("--res0", help="ROWS:SHA256 of the small frame's file the residue-0 rows must be")
    a = ap.parse_args()
    if a.mode == "selftest":
        return selftest()
    if a.mode == "scan":
        if len(a.paths) != 2:
            ap.error("scan needs <work> <chunk dir>")
        scan(a.paths[0], a.paths[1], a.ledger, a.workers, a.mbps)
    elif a.mode == "decide":
        if len(a.paths) != 1:
            ap.error("decide needs <work>")
        decide(a.paths[0], a.workers, a.mbps)
    elif a.mode == "seal":
        if len(a.paths) != 1:
            ap.error("seal needs <work>")
        seal(a.paths[0], a.workers)
    else:
        if len(a.paths) != 3:
            ap.error("write needs <work> <chunk dir> <dest>")
        keep = tuple(int(x) for x in a.keep.split("/")) if a.keep else None
        res0 = (int(a.res0.split(":")[0]), a.res0.split(":")[1]) if a.res0 else None
        write(a.paths[0], a.paths[1], a.paths[2], a.workers, a.mbps, cut=a.cut, keep=keep, res0=res0)


if __name__ == "__main__":
    sys.exit(main())
