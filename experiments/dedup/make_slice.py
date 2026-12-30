#!/usr/bin/env python3
"""Cut a small frame out of the PSV teacher data by position, and make its two thinned versions (Task 290).

  scan    <out dir> <chunk> ...   every row whose position hash is RES modulo MOD, in the order of the input, goes to
                                  <out>/slice_all.bin. All copies of a kept position are kept, so the slice has the
                                  same mix of repeats as the whole input (a row sample would lose most same-game
                                  repeats; reports/dedup_count_2026-11-22.md).
  finish  <out dir>               <out>/slice_dedup.bin: one row per position. The row is one of the copies, chosen by
                                  a hash of (position, row number), so the kept rows stay spread over the file; its
                                  score is the mean of the copies' targets, mean of sigmoid(score / 600) taken back to
                                  a score (the trainer's target is sigmoid(score / 600) and its loss is squared error
                                  in that space, so one row with the mean target stands for the copies).
                                  <out>/slice_cut.bin: the rows of slice_all.bin with |score| <= CUT, scores unchanged.
  selftest                        a small made-up input against a plain-Python count.

Positions are compared by two independent 64-bit hashes of bytes 0-31 (a 128-bit key). Reading is throttled and the
page cache is dropped behind it; CPU pinning is the caller's job. Nothing but <out dir> is written.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.dedup.count_dups import K, REC, mix, position_hash  # noqa: E402

MOD, RES, BUCKETS, CUT, SCALE = 8, 0, 16, 3000, 600.0
BLOCK = 4_000_000
KEY = np.dtype([("i", "<u4"), ("h1", "<u8"), ("h2", "<u8"), ("s", "<i2")])
K2 = (np.uint64(0xC2B2AE3D27D4EB4F), np.uint64(0x165667B19E3779F9), np.uint64(0x27D4EB2F165667C5),
      np.uint64(0x85EBCA77C2B2AE63))


def second_hash(rec: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(rec[:, :32]).view("<u8")
    h = mix(w[:, 3] ^ K2[0])
    for i in (2, 1, 0):
        h = mix((h + w[:, i]) ^ K2[3 - i])
    return h


def read_blocks(path, mbps, block=BLOCK):
    size = os.path.getsize(path)
    if size % REC:
        raise ValueError(f"{path}: size is not a multiple of {REC}")
    fd = os.open(path, os.O_RDONLY)
    try:
        pos = 0
        while pos < size:
            t0 = time.monotonic()
            n = min(block * REC, size - pos)
            buf = os.pread(fd, n, pos)
            if len(buf) != n:
                raise IOError(f"{path}: short read at {pos}")
            os.posix_fadvise(fd, pos, n, os.POSIX_FADV_DONTNEED)
            pos += n
            yield np.frombuffer(buf, np.uint8).reshape(-1, REC)
            if mbps > 0:
                spare = n / (mbps * 1e6) - (time.monotonic() - t0)
                if spare > 0:
                    time.sleep(spare)
    finally:
        os.close(fd)


def read_keys(path, mbps, step=1 << 28):
    """A key file, read at the limited rate and dropped from the page cache behind the read (as read_blocks)."""
    size = os.path.getsize(path)
    if size % KEY.itemsize:
        raise ValueError(f"{path}: size is not a multiple of {KEY.itemsize}")
    buf = bytearray(size)
    view, pos, fd = memoryview(buf), 0, os.open(path, os.O_RDONLY)
    try:
        while pos < size:
            t0 = time.monotonic()
            n = os.preadv(fd, [view[pos:pos + step]], pos)
            if n <= 0:
                raise IOError(f"{path}: short read at {pos}")
            os.posix_fadvise(fd, pos, n, os.POSIX_FADV_DONTNEED)
            pos += n
            if mbps > 0:
                spare = n / (mbps * 1e6) - (time.monotonic() - t0)
                if spare > 0:
                    time.sleep(spare)
    finally:
        os.close(fd)
    return np.frombuffer(buf, KEY)


def scan_chunk(job):
    path, mbps, block, mod, res = job
    rows, parts, h1s, h2s = 0, [], [], []
    for rec in read_blocks(path, mbps, block):
        rows += len(rec)
        h1 = position_hash(rec)
        keep = (h1 % np.uint64(mod)) == np.uint64(res)
        sel = rec[keep]
        parts.append(sel.copy())
        h1s.append(h1[keep].copy())
        h2s.append(second_hash(sel))
    return path, rows, np.concatenate(parts), np.concatenate(h1s), np.concatenate(h2s)


class Appender:
    """Append-only output with a running sha256; drops its pages from the cache as it goes."""

    def __init__(self, path):
        self.path, self.f, self.sha, self.rows, self.since = Path(path), open(path, "wb"), hashlib.sha256(), 0, 0

    def write(self, rec):
        b = np.ascontiguousarray(rec).tobytes()
        self.f.write(b)
        self.sha.update(b)
        self.rows += len(b) // REC
        self.since += len(b)
        if self.since >= 1 << 30:
            self.flush()

    def flush(self):
        self.f.flush()
        os.fsync(self.f.fileno())
        os.posix_fadvise(self.f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        self.since = 0

    def close(self):
        self.flush()
        self.f.close()
        return {"file": self.path.name, "rows": self.rows, "sha256": self.sha.hexdigest()}


def scan(out, chunks, workers, mbps, block=BLOCK, mod=MOD, res=RES):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "scan.json").exists() or (out / "slice_all.bin").exists():
        raise SystemExit(f"{out} already has a slice; use a new directory")
    (out / "keys").mkdir()
    allf = Appender(out / "slice_all.bin")
    keys = [open(out / "keys" / f"b{b:02d}.bin", "wb") for b in range(BUCKETS)]
    total, per_chunk, t0 = 0, [], time.time()
    jobs = [(str(c), mbps, block, mod, res) for c in chunks]
    with Pool(workers) as pool:
        for n, (path, rows, sel, h1, h2) in enumerate(pool.imap(scan_chunk, jobs), 1):     # imap: input order
            if allf.rows + len(sel) >= 1 << 32:
                raise RuntimeError("more than 2^32 rows in the slice")
            k = np.empty(len(sel), KEY)
            k["i"] = np.arange(allf.rows, allf.rows + len(sel), dtype=np.uint64)
            k["h1"], k["h2"] = h1, h2
            k["s"] = np.ascontiguousarray(sel[:, 32:34]).view("<i2").ravel()
            bucket = ((h1 // np.uint64(mod)) % np.uint64(BUCKETS)).astype(np.int64)
            for b in range(BUCKETS):
                keys[b].write(k[bucket == b].tobytes())
            allf.write(sel)
            total += rows
            per_chunk.append({"chunk": Path(path).name, "rows": rows, "kept": len(sel)})
            print(f"SLICE_SCAN {n}/{len(jobs)} {Path(path).name} rows={rows} kept={len(sel)} "
                  f"slice_rows={allf.rows} elapsed={time.time() - t0:.0f}s", flush=True)
    for f in keys:
        f.flush()
        os.fsync(f.fileno())
        f.close()
    info = {"mod": mod, "res": res, "buckets": BUCKETS, "rows_read": total, "all": allf.close(),
            "chunks": per_chunk, "seconds": round(time.time() - t0, 1)}
    (out / "scan.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"SLICE_SCAN_DONE rows_read={total} slice_rows={info['all']['rows']} sha256={info['all']['sha256']}",
          flush=True)
    return info


def row_check(i, h1, h2, score):
    """A 64-bit value per row from its number, both hashes and its score; the wrapped sum over all rows is the same
    for slice_all.bin and for the key files only if the keys are the file's rows (any order)."""
    tag = (i.astype(np.uint64) << np.uint64(16)) | (score.astype(np.int64).astype(np.uint64) & np.uint64(0xFFFF))
    return mix(h1 ^ mix(h2 + tag * K[3]))


def wrapped_sum(a):
    return int(np.add.reduce(a, dtype=np.uint64))


def mean_score(s_sorted, starts, counts):
    """Per group: the score whose target is the mean target of the group, kept inside the group's own range."""
    s = s_sorted.astype(np.float64)
    p = 1.0 / (1.0 + np.exp(-s / SCALE))
    m = np.add.reduceat(p, starts) / counts
    lo, hi = np.minimum.reduceat(s, starts), np.maximum.reduceat(s, starts)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        back = SCALE * (np.log(m) - np.log1p(-m))
    back = np.where(np.isfinite(back), back, hi)          # mean target of 1.0 in floating point: the top of the range
    out = np.clip(np.rint(back), lo, hi)
    return np.where(lo == hi, lo, out).astype(np.int16)


def finish(out, mbps, block=BLOCK, mod=MOD):
    out = Path(out)
    scan_info = json.loads((out / "scan.json").read_text())
    if (out / "finish.json").exists():
        raise SystemExit(f"{out} is already finished")
    n = scan_info["all"]["rows"]
    keep, news = np.zeros(n, bool), np.zeros(n, "<i2")
    seen, t0 = 0, time.time()
    copies = np.zeros(8, np.int64)                         # rows by number of copies: 1, 2, 3-4, 5-8, 9-64, 65-1024, ...
    edges = np.array([2, 3, 5, 9, 65, 1025, 65537])
    changed, sum_keys, sum_file = 0, 0, 0
    for b in range(scan_info["buckets"]):
        k = read_keys(out / "keys" / f"b{b:02d}.bin", mbps)
        seen += len(k)
        if (((k["h1"] // np.uint64(scan_info["mod"])) % np.uint64(scan_info["buckets"])) != np.uint64(b)).any():
            # copies of a position must all be in one bucket, or they would be kept once per bucket
            raise RuntimeError(f"a key in bucket {b} belongs to another bucket")
        sum_keys = (sum_keys + wrapped_sum(row_check(k["i"], k["h1"], k["h2"], k["s"]))) & (2 ** 64 - 1)
        r = mix((k["h1"] * K[1]) ^ (k["i"].astype(np.uint64) * K[2] + K[3]))     # which copy stays: smallest r
        order = np.lexsort((r, k["h2"], k["h1"]))
        k = k[order]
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
        np.add.at(copies, np.searchsorted(edges, counts, side="right"), counts)
        print(f"SLICE_BUCKET {b + 1}/{scan_info['buckets']} rows={len(k)} positions={len(starts)} "
              f"elapsed={time.time() - t0:.0f}s", flush=True)
        del k, r, order
    if seen != n:
        raise RuntimeError(f"keys hold {seen} rows, slice_all.bin has {n}")
    dd, cut, lo = Appender(out / "slice_dedup.bin"), Appender(out / "slice_cut.bin"), 0
    sha = hashlib.sha256()
    for rec in read_blocks(out / "slice_all.bin", mbps, block):
        hi = lo + len(rec)
        sha.update(rec.tobytes())
        sel = keep[lo:hi]
        d = rec[sel].copy()
        d[:, 32:34] = news[lo:hi][sel].view(np.uint8).reshape(-1, 2)
        dd.write(d)
        s16 = np.ascontiguousarray(rec[:, 32:34]).view("<i2").ravel()
        s = s16.astype(np.int32)
        cut.write(rec[np.abs(s) <= CUT])
        h1 = position_hash(rec)
        if ((h1 % np.uint64(scan_info["mod"])) != np.uint64(scan_info["res"])).any():
            raise RuntimeError("slice_all.bin has a row that is not of the slice")
        sum_file = (sum_file + wrapped_sum(row_check(np.arange(lo, hi, dtype=np.uint64), h1, second_hash(rec), s16))) \
            & (2 ** 64 - 1)
        lo = hi
    dd_info, cut_info = dd.close(), cut.close()
    if lo != n or sha.hexdigest() != scan_info["all"]["sha256"]:
        raise RuntimeError("slice_all.bin is not the file the scan wrote")
    if sum_keys != sum_file:
        # the key files (row number, hashes, score) are not slice_all.bin's rows: the groups and means made from them
        # cannot be trusted. No finish.json is written, so nothing can use the two files just made.
        raise RuntimeError("the key files do not match slice_all.bin (written wrongly or changed since the scan)")
    info = {"all": scan_info["all"], "dedup": dd_info, "cut": cut_info, "cut_line": CUT, "scale": SCALE,
            "keys_match_file": True, "source_chunks": len(scan_info["chunks"]), "source_rows": scan_info["rows_read"],
            "positions": int(keep.sum()), "rows_whose_score_changed": changed,
            "rows_by_copies": dict(zip(["1", "2", "3-4", "5-8", "9-64", "65-1024", "1025-65536", "65537+"],
                                       (int(c) for c in copies))),
            "seconds": round(time.time() - t0, 1)}
    if info["dedup"]["rows"] != info["positions"] or int(copies.sum()) != n:
        raise RuntimeError("row counts do not add up")
    (out / "finish.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"SLICE_FINISH_DONE all={n} dedup={info['dedup']['rows']} cut={info['cut']['rows']}", flush=True)
    return info


def selftest():
    rng = np.random.default_rng(290)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = rng.integers(0, 256, (3000, REC), dtype=np.uint8)
        base[:, 39] = 0
        rows = [base]
        for copies in (1, 1, 2, 5, 40):                                   # repeats of some positions, other labels
            again = base[rng.integers(0, 600, 400 * copies)].copy()
            again[:, 32:34] = rng.integers(-4000, 4000, len(again), dtype=np.int16).view(np.uint8).reshape(-1, 2)
            again[:, 36] = rng.integers(0, 200, len(again))
            rows.append(again)
        in_slice = np.flatnonzero((position_hash(base) % np.uint64(MOD)) == np.uint64(RES))
        in_slice = in_slice[in_slice >= 600][:3]                           # rows the repeats above do not touch
        base[in_slice, 32:34] = np.array([32000], np.int16).view(np.uint8)
        big = base[in_slice].repeat(50, axis=0).copy()                     # saturated scores: mean target is 1.0
        big[:, 32:34] = np.array([32000, 31999] * 75, np.int16).view(np.uint8).reshape(-1, 2)
        rows.append(big)
        data = np.concatenate(rows)
        data = data[rng.permutation(len(data))]
        cuts = [0, 1700, 1701, 9000, len(data)]
        files = []
        for j in range(4):
            files.append(tmp / f"c{j}.bin")
            files[-1].write_bytes(data[cuts[j]:cuts[j + 1]].tobytes())
        out = tmp / "out"
        scan(out, files, 2, 0, block=777)
        info = finish(out, 0, block=555)
        h1 = position_hash(data)
        want = data[(h1 % np.uint64(MOD)) == np.uint64(RES)]
        got = np.fromfile(out / "slice_all.bin", np.uint8).reshape(-1, REC)
        assert np.array_equal(got, want), "slice_all.bin is not the kept rows in input order"
        groups = {}
        for row in want:
            groups.setdefault(row[:32].tobytes(), []).append(row)
        dd = np.fromfile(out / "slice_dedup.bin", np.uint8).reshape(-1, REC)
        assert len(dd) == len(groups) == info["positions"] and len(want) > len(groups) > 100
        seen = set()
        for row in dd:
            key = row[:32].tobytes()
            assert key not in seen
            seen.add(key)
            members = groups[key]
            ss = [int(np.frombuffer(m[32:34].tobytes(), "<i2")[0]) for m in members]
            mean = sum(1 / (1 + math.exp(-s / SCALE)) for s in ss) / len(ss)
            exact = SCALE * math.log(mean / (1 - mean)) if 0 < mean < 1 else float(max(ss))
            s = int(np.frombuffer(row[32:34].tobytes(), "<i2")[0])
            assert min(ss) <= s <= max(ss) and (abs(s - exact) <= 0.5 + 1e-6 or s in (min(ss), max(ss))), (s, exact, ss)
            assert len(set(ss)) > 1 or s == ss[0]
            assert any(np.array_equal(row[34:], m[34:]) for m in members), "the kept row is not one of the copies"
        top = [int(np.frombuffer(r[32:34].tobytes(), "<i2")[0]) for r in dd if r[:32].tobytes() in
               {base[j, :32].tobytes() for j in in_slice}]
        assert len(top) == 3 and all(31999 <= v <= 32000 for v in top), top   # 51 copies each, all saturated
        order = [seen_key for seen_key in (r[:32].tobytes() for r in dd)]
        firsts = list(dict.fromkeys(r[:32].tobytes() for r in want))
        assert sorted(order) == sorted(firsts) and order != firsts, "kept rows should not all be first copies"
        ws = np.ascontiguousarray(want[:, 32:34]).view("<i2").ravel().astype(np.int32)
        cut = np.fromfile(out / "slice_cut.bin", np.uint8).reshape(-1, REC)
        assert np.array_equal(cut, want[np.abs(ws) <= CUT]) and 0 < len(cut) < len(want)
        for name in ("all", "dedup", "cut"):
            f = out / info[name]["file"]
            assert hashlib.sha256(f.read_bytes()).hexdigest() == info[name]["sha256"]
            assert info[name]["rows"] * REC == f.stat().st_size
        assert sum(info["rows_by_copies"].values()) == len(want)
        try:
            scan(out, files, 1, 0)
        except SystemExit:
            pass
        else:
            raise AssertionError("a second scan into the same directory must stop")
        assert info["keys_match_file"] and info["source_chunks"] == 4 and info["source_rows"] == len(data)
        kf0 = sorted((out / "keys").glob("b*.bin"))[0]
        assert np.array_equal(read_keys(kf0, 0, step=1000), np.fromfile(kf0, KEY))      # read in pieces = read whole
        # a key moved to another bucket's file (the sums and the row count still agree) stops finish too
        out3 = tmp / "out_moved"
        scan(out3, files, 2, 0, block=777)
        kfs = sorted((out3 / "keys").glob("b*.bin"), key=lambda f: -f.stat().st_size)
        k0, k1 = np.fromfile(kfs[0], KEY), np.fromfile(kfs[1], KEY)
        np.concatenate([k1, k0[:1]]).tofile(kfs[1])
        k0[1:].tofile(kfs[0])
        try:
            finish(out3, 0, block=555)
        except RuntimeError as e:
            assert "belongs to another bucket" in str(e), e
        else:
            raise AssertionError("finish must stop on a key in the wrong bucket")
        assert not (out3 / "finish.json").exists()
        # a key file that is not the slice's rows (one score, one row number) stops finish and leaves no finish.json
        for field, delta in (("s", 1), ("i", 1)):
            out2 = tmp / f"out_{field}"
            scan(out2, files, 2, 0, block=777)
            kf = sorted((out2 / "keys").glob("b*.bin"), key=lambda f: -f.stat().st_size)[0]
            k = np.fromfile(kf, KEY)
            k[field][len(k) // 2] += delta
            k.tofile(kf)
            try:
                finish(out2, 0, block=555)
            except RuntimeError as e:
                assert "key files do not match" in str(e) or "chosen twice" in str(e) or "hold" in str(e), e
            else:
                raise AssertionError(f"finish must stop on a changed key file ({field})")
            assert not (out2 / "finish.json").exists()
    print(f"SLICE_SELFTEST ok rows={len(want)} positions={len(groups)} cut={len(cut)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("scan", "finish", "selftest"))
    ap.add_argument("out", nargs="?")
    ap.add_argument("chunks", nargs="*")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mbps", type=float, default=80.0, help="read rate per worker, MB/s (0 = no limit)")
    a = ap.parse_args()
    if a.mode == "selftest":
        return selftest()
    if not a.out:
        ap.error("an output directory is needed")
    if a.mode == "scan":
        chunks = sorted(c for c in a.chunks if c.endswith(".bin"))
        if not chunks:
            ap.error("no chunks")
        scan(a.out, chunks, a.workers, a.mbps)
    else:
        finish(a.out, a.mbps)


if __name__ == "__main__":
    sys.exit(main())
