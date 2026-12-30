#!/usr/bin/env python3
"""Stage 1c of docs/new_positions_plan_2026-12-10.md: the 64 downloaded files -> one file for the relabel (stage 1d).

Order, the same as the current 31.97e8 training rows (the public Suisho 5 rows, already quiescence-replaced by their
publisher, then experiments/dedup/make_full.py `write --cut 3000`), with one more step at the end:
  1. qs     every row of every file replaced by the leaf of its qsearch PV (YaneuraOu `qsearch_psv`, the same command as
            experiments/alphazero/qs_replace.py and stage 1b), all 40 bytes kept as the engine writes them (score and
            game_result negated when the leaf is an odd number of plies away, move set to none, gamePly the leaf's).
  2.-3.     make_full.py scan / decide / seal / write --cut 3000 on the replaced files (called, not changed): one row per
            position (make_full's copy, its score the copies' mean target taken back to a score), |that score| <= 3000.
  4. index  the (h1, h2) fingerprints of make_full's output, sorted (64 buckets on disk, never all in memory at once).
  5. old    the current rows (full_thin.bin, read once, page cache dropped) looked up in the index.
  6. final  make_full's output without the positions found in 5, in its order -> <work>/final/np_s1c.bin and .json.

The downloaded files are untrusted data: run with `python -I`; this script is outside their directory; the engine only
reads them as PSV records. Each mode writes its outputs under a temporary name, then its record (the done mark) last;
`qs` goes file by file and goes on from the first file without a record; <work>/STOP stops it between two files (exit 3).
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
from experiments.dedup.make_slice import Appender, read_blocks, second_hash  # noqa: E402
from experiments.new_positions.count_stage1 import file_order, lookup, read_files  # noqa: E402

BLOCK = 2_000_000
NB = 64
SHIFT = np.uint64(58)
HKEY = np.dtype([("h1", "<u8"), ("h2", "<u8")])
ENGINE_SHA = "ed4129bfc9106bbb4733fcba77388decddbaf2ffc117a9eddc7ff4bde4da9919"   # stage 1b's engine and eval
EVAL_SHA = "bc908cd3d31d3e2934df9733edf3d9afaec19b072f4662fbb4d35603d17022fe"
SAMPLE_TOL = 0.01          # changed share of the sampled rows vs stage 1b, per file (absolute)
STOPPED = 3


def code_sha():
    h = hashlib.sha256()
    for p in (Path(__file__).resolve(), REPO / "experiments/new_positions/run_stage1c.sh",
              REPO / "experiments/dedup/make_full.py", REPO / "experiments/dedup/make_slice.py",
              REPO / "experiments/dedup/count_dups.py", REPO / "experiments/alphazero/qs_replace.py",
              REPO / "experiments/new_positions/count_stage1.py"):
        h.update(p.read_bytes())
    return h.hexdigest()


CODE_SHA = code_sha()


def sha_file(path, block=1 << 24):
    """sha256 of a file, the page cache dropped behind the read as it goes."""
    h, pos = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
            os.posix_fadvise(f.fileno(), pos, len(b), os.POSIX_FADV_DONTNEED)
            pos += len(b)
    return h.hexdigest()


def write_json_new(path, obj):
    """The record is the done mark: written to .tmp, then linked (never over a record that is there)."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    os.link(tmp, path)
    os.unlink(tmp)


def unlink_own(path):
    """A temporary file of this tool, left by a run that stopped in between."""
    p = Path(path)
    if p.exists():
        os.unlink(p)


def stop_asked(work):
    return (Path(work) / "STOP").exists()


# ---------------------------------------------------------------- 1. qs


def compare(src, out, step):
    """Checks a replaced file against its input; -> counts and the output's sha256."""
    sha = hashlib.sha256()
    rows = changed = flipped = s_rows = s_changed = 0
    ga, gb = read_blocks(src, 0, BLOCK), read_blocks(out, 0, BLOCK)
    for a in ga:
        b = next(gb, None)
        if b is None or len(b) != len(a):
            raise RuntimeError(f"{out}: not as many rows as {src}")
        sha.update(b.tobytes())
        pa, pb = a.view(PSV).ravel(), b.view(PSV).ravel()
        ch = np.any(a[:, :32] != b[:, :32], axis=1)
        if (a[~ch] != b[~ch]).any():
            raise RuntimeError(f"{out}: a row whose position did not change is not byte for byte its input")
        ra, rb = pa["game_result"][ch].astype(np.int32), pb["game_result"][ch].astype(np.int32)
        sa, sb = pa["score"][ch].astype(np.int32), pb["score"][ch].astype(np.int32)
        fl = rb == -ra
        turn = (a[ch, 0] & 1) != (b[ch, 0] & 1)                 # bit 0 of a packed sfen is the side to move
        dply = pb["gamePly"][ch].astype(np.int64) - pa["gamePly"][ch].astype(np.int64)
        if (turn != fl).any() or (dply <= 0).any() or (((dply & 1) == 1) != fl).any():
            raise RuntimeError(f"{out}: a sign flip that is not the leaf's side to move or ply parity")
        if (ra == 0).any() or not ((rb == ra) | fl).all():
            raise RuntimeError(f"{out}: a draw row or a result that is neither kept nor negated")
        neg = np.where(sa == -32768, 32767, -sa)
        if not np.where(fl, sb == neg, sb == sa).all():
            raise RuntimeError(f"{out}: a score that does not follow its result's sign")
        if (pb["move"][ch] != 0).any() or (pb["gamePly"][ch] < pa["gamePly"][ch]).any():
            raise RuntimeError(f"{out}: a replaced row with a move or a smaller gamePly")
        if (a[ch, 39] != b[ch, 39]).any():                     # byte 38 is game_result, 39 the padding
            raise RuntimeError(f"{out}: the padding of a replaced row changed")
        idx = np.arange(rows, rows + len(a))
        sm = (idx % step) == 0
        rows += len(a)
        changed += int(ch.sum())
        flipped += int(fl.sum())
        s_rows += int(sm.sum())
        s_changed += int((ch & sm).sum())
    if next(gb, None) is not None:
        raise RuntimeError(f"{out}: more rows than {src}")
    return {"rows": rows, "changed": changed, "flipped": flipped, "sample_step": step, "sample_rows": s_rows,
            "sample_changed": s_changed, "sha256": sha.hexdigest()}


def qs(src, work, files_tsv, engine, evaldir, threads, step, ref):
    import qs_replace
    src, work = Path(src), Path(work)
    listed = read_files(files_tsv)
    names = file_order(listed)
    refq = {f["rank"]: f for f in json.loads(Path(ref).read_text())["files"]} if ref else {}
    (work / "qs").mkdir(parents=True, exist_ok=True)
    eng_sha, eval_sha = sha_file(engine), sha_file(Path(evaldir) / "nn.bin")
    if (eng_sha, eval_sha) != (ENGINE_SHA, EVAL_SHA):
        raise SystemExit(f"the engine or the eval is not stage 1b's ({eng_sha[:8]}, {eval_sha[:8]})")
    eng, t0 = None, time.time()
    try:
        for rank, name in enumerate(names):
            done = work / "qs" / f"f{rank:02d}.json"
            outp = work / "qs" / f"f{rank:02d}.bin"
            if done.exists():
                rec = json.loads(done.read_text())
                if rec["file"] != name or rec["engine_sha256"] != eng_sha or rec["eval_sha256"] != eval_sha \
                        or rec.get("code_sha256") != CODE_SHA or rec["threads"] != threads \
                        or rec["input_sha256"] != listed[name][1] \
                        or os.path.getsize(outp) != rec["rows"] * REC:
                    raise SystemExit(f"{done} is not this run's record for {name} (engine, eval, code, input or size)")
                continue
            if stop_asked(work):
                print(f"NP_S1C_STOPPED before f{rank:02d} {time.strftime('%F %T')}", flush=True)
                return STOPPED
            part = work / "qs" / f"f{rank:02d}.bin.part"
            unlink_own(part)
            if outp.exists():                    # named, but its record was not written: not done, made again
                print(f"NP_S1C_QS f{rank:02d}: output without its record, made again", flush=True)
                os.unlink(outp)
            path = src / name
            size, want = listed[name]
            if os.path.getsize(path) != size or sha_file(path) != want:
                raise SystemExit(f"{name}: size or sha256 is not the listed one")
            if eng is None:
                eng = qs_replace.QSearchEngine(engine, evaldir, threads=threads)
            t = time.time()
            st = eng.run(str(path), str(part))
            dt = time.time() - t
            rows = size // REC
            if st.get("records") != rows or st.get("decode_errors") != 0 or st.get("illegal_pv") != 0 \
                    or st.get("workers") != threads:
                raise RuntimeError(f"{name}: qsearch_psv stats {st}")
            with open(part, "rb") as f:
                os.fsync(f.fileno())
            c = compare(path, part, step)
            if c["rows"] != rows or c["changed"] != st["replaced"]:
                raise RuntimeError(f"{name}: {c['rows']} rows, {c['changed']} changed; the engine said {st}")
            rr = refq.get(rank)
            if rr is not None:
                if rr["rows"] != c["sample_rows"]:
                    raise RuntimeError(f"{name}: {c['sample_rows']} sampled rows, stage 1b had {rr['rows']}")
                d = c["sample_changed"] / c["sample_rows"] - rr["replaced"] / rr["rows"]
                if abs(d) > SAMPLE_TOL:
                    raise RuntimeError(f"{name}: changed share of the sampled rows differs from stage 1b by {d:+.4f}")
            os.link(part, outp)
            os.unlink(part)
            rec = {"rank": rank, "file": name, "input_sha256": want, "engine_sha256": eng_sha, "code_sha256": CODE_SHA,
                   "eval_sha256": eval_sha, "threads": threads, "seconds": round(dt, 1), "stats": st, **c,
                   "ref_sample_rows": rr["rows"] if rr else None, "ref_sample_replaced": rr["replaced"] if rr else None}
            write_json_new(done, rec)
            print(f"NP_S1C_QS f{rank:02d} rows={rows} changed={c['changed']} ({100 * c['changed'] / rows:.2f}%) "
                  f"sample={c['sample_changed']}/{c['sample_rows']} ref={rec['ref_sample_replaced']} "
                  f"sec={dt:.0f} rate={rows / dt:.0f}/s elapsed={time.time() - t0:.0f}s", flush=True)
    finally:
        if eng is not None:
            eng.close()
    recs = [json.loads((work / "qs" / f"f{r:02d}.json").read_text()) for r in range(len(names))]
    print(f"NP_S1C_QS_DONE rows={sum(r['rows'] for r in recs)} changed={sum(r['changed'] for r in recs)}", flush=True)
    return 0


# ---------------------------------------------------------------- make_full's input


def ledger(work):
    """<work>/mfsrc/suisho5_cNNN.bin -> qs/fNN.bin (make_full.py reads chunks by that name) and its ledger."""
    work = Path(work)
    recs = [json.loads((work / "qs" / f"f{r:02d}.json").read_text()) for r in range(64)]
    d = work / "mfsrc"
    d.mkdir(exist_ok=True)
    lines, first = ["index\trows\tsha256\tfirst_record"], 0
    for r in recs:
        link = d / f"suisho5_c{r['rank']:03d}.bin"
        if link.is_symlink() or link.exists():
            if os.readlink(link) != f"../qs/f{r['rank']:02d}.bin":
                raise SystemExit(f"{link} points elsewhere")
        else:
            os.symlink(f"../qs/f{r['rank']:02d}.bin", link)
        lines.append(f"{r['rank']}\t{r['rows']}\t{r['sha256']}\t{first}")
        first += r["rows"]
    unlink_own(work / "mfsrc.tsv.tmp")
    (work / "mfsrc.tsv.tmp").write_text("\n".join(lines) + "\n")
    os.link(work / "mfsrc.tsv.tmp", work / "mfsrc.tsv")
    os.unlink(work / "mfsrc.tsv.tmp")
    print(f"NP_S1C_LEDGER rows={first}", flush=True)


# ---------------------------------------------------------------- 4. index


def index(work, dd):
    work, dd = Path(work), Path(dd)
    idx = work / "idx"
    idx.mkdir(exist_ok=True)
    for b in range(NB):
        unlink_own(idx / f"b{b:02d}.bin")
    for n in ("h1.npy", "h2.npy", "h1.npy.part", "h2.npy.part"):
        unlink_own(idx / n)
    want = json.loads((dd.parent / "full.json").read_text())
    fs = [open(idx / f"b{b:02d}.bin", "wb") for b in range(NB)]
    sha, rows, t0 = hashlib.sha256(), 0, time.time()
    try:
        for rec in read_blocks(dd, 0, 4_000_000):
            sha.update(rec.tobytes())
            k = np.empty(len(rec), HKEY)
            k["h1"], k["h2"] = position_hash(rec), second_hash(rec)
            b = (k["h1"] >> SHIFT).astype(np.int64)
            o = np.argsort(b, kind="stable")
            k, e = k[o], np.concatenate(([0], np.cumsum(np.bincount(b, minlength=NB))))
            for c in range(NB):
                fs[c].write(k[e[c]:e[c + 1]].tobytes())
            rows += len(rec)
    finally:
        for f in fs:
            f.close()
    if (rows, sha.hexdigest()) != (want["rows"], want["sha256"]):
        raise RuntimeError(f"{dd} is not the file its full.json describes")
    h1 = np.lib.format.open_memmap(idx / "h1.npy.part", "w+", np.uint64, (rows,))
    h2 = np.lib.format.open_memmap(idx / "h2.npy.part", "w+", np.uint64, (rows,))
    at, counts = 0, []
    for b in range(NB):
        k = np.fromfile(idx / f"b{b:02d}.bin", HKEY)
        k = k[np.lexsort((k["h2"], k["h1"]))]
        if len(k) > 1 and ((k["h1"][1:] == k["h1"][:-1]) & (k["h2"][1:] == k["h2"][:-1])).any():
            raise RuntimeError(f"bucket {b}: one position twice in make_full's output")
        h1[at:at + len(k)], h2[at:at + len(k)] = k["h1"], k["h2"]
        at += len(k)
        counts.append(len(k))
        os.unlink(idx / f"b{b:02d}.bin")
    if at != rows:
        raise RuntimeError("the buckets do not hold every row")
    h1.flush()
    h2.flush()
    del h1, h2
    for n in ("h1", "h2"):
        os.link(idx / f"{n}.npy.part", idx / f"{n}.npy")
        os.unlink(idx / f"{n}.npy.part")
    s1 = np.load(idx / "h1.npy", mmap_mode="r")
    for lo in range(0, rows, 1 << 26):
        seg = np.asarray(s1[max(lo - 1, 0):lo + (1 << 26)])
        if (seg[1:] < seg[:-1]).any():
            raise RuntimeError("h1 is not sorted")
    write_json_new(idx / "idx.json", {"dd": str(dd), "rows": rows, "sha256": sha.hexdigest(), "buckets": counts,
                                      "seconds": round(time.time() - t0, 1)})
    print(f"NP_S1C_INDEX rows={rows} seconds={time.time() - t0:.0f}", flush=True)


# ---------------------------------------------------------------- 5. old


_C = {}


def old_block(job):
    work, path, start, count = job
    if work not in _C:
        _C[work] = (np.load(Path(work) / "idx" / "h1.npy", mmap_mode="r"),
                    np.load(Path(work) / "idx" / "h2.npy", mmap_mode="r"))
    uh1, uh2 = _C[work]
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
    hit = lookup(uh1, uh2, h1[o], h2[o])
    return start, int((hit >= 0).sum()), np.unique(hit[hit >= 0]), hashlib.sha256(buf).hexdigest()


def old(work, full, workers, block=4_000_000):
    work, full = Path(work), Path(full)
    unlink_own(work / "idx" / "in_old.npy.part")
    unlink_own(work / "idx" / "in_old.npy")              # named, but old.json was not written: made again
    n = json.loads((work / "idx" / "idx.json").read_text())["rows"]
    size = os.path.getsize(full)
    if size % REC:
        raise SystemExit("the old file is not whole records")
    nrows = size // REC
    fj = full.parent / "full.json"
    want = json.loads(fj.read_text()) if fj.exists() else None
    if want is not None and want["rows"] != nrows:
        raise SystemExit(f"{full} is not as many rows as its full.json")
    st0 = os.stat(full)
    import threading
    whole = {}
    th = threading.Thread(target=lambda: whole.update(sha=sha_file(full)), daemon=True)
    th.start()                                            # the whole file's sha256, read once more in order
    blk = {}
    in_old = np.zeros(n, bool)
    jobs = [(str(work), str(full), s, min(block, nrows - s)) for s in range(0, nrows, block)]
    hits, seen, t0 = 0, 0, time.time()
    with Pool(workers) as pool:
        for k, (s, c, idx, bs) in enumerate(pool.imap_unordered(old_block, jobs), 1):
            blk[s] = bs
            hits += c
            seen += min(block, nrows - s)
            in_old[idx] = True
            if k % 50 == 0 or k == len(jobs):
                print(f"NP_S1C_OLD {k}/{len(jobs)} old_rows_hit={hits} in_old={int(in_old.sum())} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
    if seen != nrows:
        raise RuntimeError("not every old row was read")
    st1 = os.stat(full)
    stat = lambda st: (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)       # noqa: E731
    if stat(st0) != stat(st1):
        raise RuntimeError(f"{full} changed while it was read")
    blocks_sha = hashlib.sha256("".join(blk[s] for s in sorted(blk)).encode()).hexdigest()
    th.join()
    if os.stat(full).st_mtime_ns != st0.st_mtime_ns or "sha" not in whole:
        raise RuntimeError(f"{full}: the sha256 pass did not finish")
    if want is not None and whole["sha"] != want["sha256"]:
        raise RuntimeError(f"{full} is not the file its full.json describes (sha256 {whole['sha'][:12]})")
    import resource
    peak_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    with open(work / "idx" / "in_old.npy.part", "wb") as f:
        np.save(f, in_old)
    os.link(work / "idx" / "in_old.npy.part", work / "idx" / "in_old.npy")
    os.unlink(work / "idx" / "in_old.npy.part")
    write_json_new(work / "idx" / "old.json", {"old_file": str(full), "old_rows": nrows, "old_size": size,
                                              "old_inode": st1.st_ino, "old_mtime_ns": st1.st_mtime_ns,
                                              "old_block_rows": block, "old_blocks_sha256": blocks_sha,
                                              "old_sha256": whole["sha"], "old_sha256_is_full_json": want is not None,
                                              "worker_peak_rss_gb": round(peak_kb / 2 ** 20, 2),
                                              "old_rows_hit": hits, "in_old": int(in_old.sum()), "positions": n,
                                              "in_old_sha256": hashlib.sha256(in_old.tobytes()).hexdigest(),
                                              "seconds": round(time.time() - t0, 1)})
    print(f"NP_S1C_OLD_DONE in_old={int(in_old.sum())}/{n} old_rows_hit={hits} old_sha256={whole['sha'][:12]} "
          f"worker_peak_rss={peak_kb / 2 ** 20:.2f}GB", flush=True)


# ---------------------------------------------------------------- 6. final


def final(work):
    work = Path(work)
    ij = json.loads((work / "idx" / "idx.json").read_text())
    oj = json.loads((work / "idx" / "old.json").read_text())
    dd = Path(ij["dd"])
    full = json.loads((dd.parent / "full.json").read_text())
    uh1 = np.load(work / "idx" / "h1.npy", mmap_mode="r")
    uh2 = np.load(work / "idx" / "h2.npy", mmap_mode="r")
    in_old = np.load(work / "idx" / "in_old.npy")
    if hashlib.sha256(in_old.tobytes()).hexdigest() != oj["in_old_sha256"] or len(in_old) != ij["rows"]:
        raise RuntimeError("in_old.npy is not the array old.json describes")
    out = work / "final"
    out.mkdir(exist_ok=True)
    part = out / "np_s1c.bin.part"
    unlink_own(part)
    unlink_own(out / "np_s1c.bin")                       # named, but np_s1c.json was not written: made again
    w = Appender(part)
    sha, rows, dropped, t0 = hashlib.sha256(), 0, 0, time.time()
    for rec in read_blocks(dd, 0, 4_000_000):
        sha.update(rec.tobytes())
        h1, h2 = position_hash(rec), second_hash(rec)
        o = np.argsort(h1)
        hit = np.empty(len(rec), np.int64)
        hit[o] = lookup(uh1, uh2, h1[o], h2[o])
        if (hit < 0).any():
            raise RuntimeError("a row of make_full's output is not in the index")
        drop = in_old[hit]
        dropped += int(drop.sum())
        w.write(rec[~drop])
        rows += len(rec)
    got = w.close()
    if (rows, sha.hexdigest()) != (full["rows"], full["sha256"]) or (rows, sha.hexdigest()) != (ij["rows"], ij["sha256"]):
        raise RuntimeError(f"{dd} changed after it was indexed")
    if dropped != oj["in_old"] or got["rows"] != rows - dropped:
        raise RuntimeError(f"dropped {dropped} rows, old.json found {oj['in_old']} positions")
    os.link(part, out / "np_s1c.bin")
    os.unlink(part)
    qrecs = [json.loads((work / "qs" / f"f{r:02d}.json").read_text()) for r in range(64)]
    seal = json.loads((Path(work) / "mf" / "dec" / "seal.json").read_text())
    res = {"file": "np_s1c.bin", "rows": got["rows"], "sha256": got["sha256"],
           "stages": {"rows_in": sum(r["rows"] for r in qrecs),
                      "qs_changed": sum(r["changed"] for r in qrecs), "qs_flipped": sum(r["flipped"] for r in qrecs),
                      "positions_after_dedup": seal["positions"], "within_cut_3000": seal["within_cut"],
                      "make_full_rows": full["rows"], "in_old": dropped, "final": got["rows"]},
           "make_full": {"rows": full["rows"], "sha256": full["sha256"], "cut_line": full["cut_line"]},
           "old": {"file": oj["old_file"], "rows": oj["old_rows"]},
           "code_sha256": CODE_SHA, "engine_sha256": qrecs[0]["engine_sha256"], "eval_sha256": qrecs[0]["eval_sha256"],
           "seconds": round(time.time() - t0, 1)}
    write_json_new(out / "np_s1c.json", res)
    print(f"NP_S1C_FINAL rows={got['rows']} dropped_in_old={dropped} sha256={got['sha256']}", flush=True)


# ---------------------------------------------------------------- 7. verify (every run, also when all is done)


def verify(work):
    """The files the records describe are those bytes: every qs output and the final file (sha256 read back)."""
    work = Path(work)
    for r in range(64):
        rec = json.loads((work / "qs" / f"f{r:02d}.json").read_text())
        if rec.get("code_sha256") != CODE_SHA or sha_file(work / "qs" / f"f{r:02d}.bin") != rec["sha256"]:
            raise RuntimeError(f"qs/f{r:02d}.bin is not its record (or the code changed)")
    fin = json.loads((work / "final" / "np_s1c.json").read_text())
    p = work / "final" / "np_s1c.bin"
    if os.path.getsize(p) != fin["rows"] * REC or sha_file(p) != fin["sha256"]:
        raise RuntimeError("final/np_s1c.bin is not its record")
    print(f"NP_S1C_VERIFY_OK rows={fin['rows']} sha256={fin['sha256']}", flush=True)


# ---------------------------------------------------------------- selftest (no engine, no data: a few seconds)


def selftest():
    """compare() on made-up pairs: a good leaf passes; a sign flip without the side to move changing, a side to move
    change without the flip, an even ply step with a flip, a changed unchanged-row and a short output are refused."""
    import tempfile
    import cshogi
    b = cshogi.Board()
    rows = []
    for ply, mv in ((1, "7g7f"), (2, "3c3d")):
        r = np.zeros(1, PSV)
        b.to_psfen(r["sfen"][0])
        r["score"], r["move"], r["gamePly"], r["game_result"] = 123, 1, ply, 1
        rows.append(r)
        b.push_usi(mv)
    a = np.concatenate([rows[0], rows[0], rows[1]])
    good = a.copy()
    lb = cshogi.Board()
    lb.push_usi("7g7f")
    lb.to_psfen(good["sfen"][1])                            # row 1: a leaf one ply on, side to move flipped
    good[1]["score"], good[1]["game_result"], good[1]["move"], good[1]["gamePly"] = -123, -1, 0, 2
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "in.bin", Path(d) / "out.bin"
        a.tofile(src)

        def run(o):
            o.tofile(out)
            return compare(src, out, 1)
        c = run(good)
        assert (c["rows"], c["changed"], c["flipped"]) == (3, 1, 1), c
        bad = {}
        x = good.copy(); x[1]["score"], x[1]["game_result"] = 123, 1; bad["flip missing"] = x       # noqa: E702
        x = good.copy(); x[1]["gamePly"] = 3; bad["even step"] = x                                   # noqa: E702
        b2 = cshogi.Board()
        b2.push_usi("7g7f")
        b2.push_usi("3c3d")                                 # the same side to move as the input row: no turn change
        x = good.copy(); b2.to_psfen(x[1]["sfen"]); bad["no turn change"] = x                          # noqa: E702
        x = good.copy(); x[1]["move"] = 5; bad["move kept"] = x                                       # noqa: E702
        x = good.copy(); x[0]["score"] = 1; bad["unchanged row"] = x                                  # noqa: E702
        bad["short"] = good[:2].copy()
        for k, o in bad.items():
            try:
                run(o)
                raise AssertionError(f"compare accepted: {k}")
            except RuntimeError as e:
                print(f"  refused ({k}): {e}", flush=True)
    print("NP_S1C_SELFTEST ok", flush=True)


# ---------------------------------------------------------------- the small check before the run


def sample_copy(src, dst, files_tsv, step):
    """Every step-th row (row % step == 0) of each listed file, the records as they are, under the same names: the rows
    stage 1b replaced (its sample, there with score +1). <dst>/files.tsv lists them for `qs --files`."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True)
    listed = read_files(files_tsv)
    lines = ["file\tbytes\tsha256"]
    for name in file_order(listed):
        size, want = listed[name]
        sha, parts, rows = hashlib.sha256(), [], 0
        for rec in read_blocks(src / name, 0, BLOCK):
            sha.update(rec.tobytes())
            idx = np.arange(rows, rows + len(rec))
            parts.append(rec[(idx % step) == 0].copy())
            rows += len(rec)
        if (rows * REC, sha.hexdigest()) != (size, want):
            raise SystemExit(f"{name}: size or sha256 is not the listed one")
        out = np.concatenate(parts)
        out.tofile(dst / name)
        lines.append(f"{name}\t{out.size}\t{hashlib.sha256(out.tobytes()).hexdigest()}")
    (dst / "files.tsv").write_text("\n".join(lines) + "\n")
    print(f"NP_S1C_SAMPLE_COPY files={len(lines) - 1}", flush=True)


def head_copy(old, dst, rows, extra, extra_rows, seed=1):
    """The first rows of the current file, then extra_rows rows drawn from extra (a make_full output of the check)."""
    a = np.fromfile(old, np.uint8, count=rows * REC).reshape(-1, REC)
    parts = [a]
    if extra:
        e = np.fromfile(extra, np.uint8).reshape(-1, REC)
        pick = np.sort(np.random.default_rng(seed).choice(len(e), extra_rows, replace=False))
        parts.append(e[pick])
    np.concatenate(parts).tofile(dst)
    print(f"NP_S1C_HEAD_COPY rows={sum(len(p) for p in parts)}", flush=True)


PSV = None


def main():
    global PSV
    import cshogi
    PSV = cshogi.PackedSfenValue
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("qs", "ledger", "index", "old", "final", "verify", "selftest", "sample_copy", "head_copy"))
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--files")
    ap.add_argument("--engine")
    ap.add_argument("--evaldir")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--sample-step", type=int, default=50)
    ap.add_argument("--ref")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--rows", type=int, default=2_000_000)
    ap.add_argument("--extra")
    ap.add_argument("--extra-rows", type=int, default=3000)
    a = ap.parse_args()
    if a.mode == "qs":
        return qs(a.paths[0], a.paths[1], a.files, a.engine, a.evaldir, a.threads, a.sample_step, a.ref)
    if a.mode == "ledger":
        return ledger(a.paths[0])
    if a.mode == "index":
        return index(a.paths[0], a.paths[1])
    if a.mode == "old":
        return old(a.paths[0], a.paths[1], a.workers)
    if a.mode == "selftest":
        return selftest()
    if a.mode == "verify":
        return verify(a.paths[0])
    if a.mode == "sample_copy":
        return sample_copy(a.paths[0], a.paths[1], a.files, a.sample_step)
    if a.mode == "head_copy":
        return head_copy(a.paths[0], a.paths[1], a.rows, a.extra, a.extra_rows)
    return final(a.paths[0])


if __name__ == "__main__":
    sys.exit(main())
