#!/usr/bin/env python3
"""Task 327 (reports/task327_all_rows.md): the adopted base's rows plus every row the 3000 line took out, relabelled
with DL Suisho 15b, as one training file.

    ALL  per public chunk c = 0 .. 124, in chunk order: the chunk's rows of dk_full.bin (Task 313's file: full_thin.bin
         with the DL Suisho 15b relabel's score / 1.75; within the line, |Suisho 5 score| <= 3000) and the chunk's
         rows the line took out (work/relabel_dl15b/cut3000/src/cut_cNNN.bin, relabelled on Kaggle with the same model
         and the same relabel code into work/relabel_dl15b/cut3000/out/cNNN/part_KKKK.bin; the score made the DK way:
         |s| < 30000 -> rint(s / 1.75), round half to even, mates kept), merged by a seeded random interleave that
         keeps each side's own order (numpy PCG64 seeded [SEED, c]: the out rows go to a uniformly drawn set of the
         chunk's slots). 4,484,205,291 rows, 179.4 GB.

Why the two sides are disjoint and together are "the data as if the line had not been drawn": both come from
make_full.py's `decide` (one row per position over all 125 chunks) and the same third-hash thinning; make_cut_rows.py
checked per chunk that the within rows are byte for byte full_thin.bin's slice and that within + out = the chunk's kept
rows (reports/relabel_cut3000_kaggle.md, section 1). Checked again here (any failure stops; nothing is named done):
  1. dk_full.bin read from the start to the end is its record's sha256 (dk_full.json), and its record is Task 313's
     (k 1.75, mates kept, full_thin.bin's sha256 and rows);
  2. per chunk: cut_cNNN.json is this chunk's (keep, cut 3000, full.json's sha256, thin_lo = the rows of the chunks
     before it, within_rows = full.json's rows of the chunk); cut_cNNN.bin is its record's size and sha256;
  3. the chunk's relabel parts cover [0, rows) of cut_cNNN.bin once, in order; each part's .bin is its json's size and
     sha256, its path.json names the same sha256, the model (4c9e656f...) and the relabel code (a6a8e6b8..., the r2
     code) and the trt route on kaggle, and done.tsv has the part with the same rows and sha256; its rows equal the
     source rows but for the two score bytes; the |raw DL score| <= 3000 count equals done.tsv's le3000;
  4. every out row passes full.json's keep rule; no out row's position (the 32 position bytes) equals a within row's
     position of the same chunk (a 64-bit position hash, then the bytes of any hash match);
  5. totals: within rows = 3,197,210,834 (full.json), out rows = 1,286,994,457 (done.tsv), the output's rows their sum.
The output is written to <out_dir>/dk_all.part (the directory must be on a mounted file system with room), read back
against the sha256 of what was written, linked to dk_all.bin, and <out_dir>/dk_all.json is written last (rows, sha256,
the sources, the rule, the seed, the target win rate's mean and variance of the file and of its first 15,987,500 rows,
the share of out rows per trainer range of 15,987,500 rows, the code's sha256). An existing dk_all.json stops it;
without one, leftovers of a stopped build are removed and the build starts again.

    source scripts/env.sh
    nice -n 19 taskset -c <CPUs> $VENV_PY -I experiments/teacher_dl/make_all_dk.py build <out_dir> [--mbps M]   # once
    $VENV_PY -I experiments/teacher_dl/make_all_dk.py selftest                                     # made-up data, seconds
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_t311 as T  # noqa: E402

np.seterr(over="ignore")
NAME, RECORD, PART_NAME = "dk_all.bin", "dk_all.json", "dk_all.part"
SEED = 20261227                     # the interleave's seed (with the chunk's number)
NCHUNK, CUT = 125, 3000
RANGE = 15_987_500                  # the trainer's ranges (t290_thin_data.RANGE)
WITHIN_ROWS = 3_197_210_834         # full.json
OUT_ROWS = 1_286_994_457            # done.tsv: 375 parts
CUT_CODE_SHA = "a6a8e6b8c080d5d4edac8252c05a85b4eb59e68d40642f5e5f4d41b0603f6653"   # the relabel code (r2's)
DK_REC = "work/task313/data/dk_full.json"
CUT_SRC = "work/relabel_dl15b/cut3000/src"
CUT_OUT = "work/relabel_dl15b/cut3000/out"
FREE_MARGIN = 10 * 2 ** 30


def own_code():
    here = Path(__file__).resolve().parent
    return {n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ("make_all_dk.py", "make_t311.py")}


def stop(msg):
    raise SystemExit(f"MAKE_ALL_DK: {msg}")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def done_table(path):
    """done.tsv -> {(chunk, part): (rows, sha256, le3000)}; a part listed twice stops."""
    out = {}
    lines = Path(path).read_text().splitlines()
    head = lines[0].split("\t")
    ix = {k: head.index(k) for k in ("chunk", "part", "rows", "sha256", "le3000")}
    for ln in lines[1:]:
        f = ln.split("\t")
        key = (int(f[ix["chunk"]]), int(f[ix["part"]]))
        if key in out:
            stop(f"done.tsv lists chunk {key[0]} part {key[1]} twice")
        out[key] = (int(f[ix["rows"]]), f[ix["sha256"]], int(f[ix["le3000"]]))
    return out


def chunk_out_rows(c, cj, src, pdir, done, keep, model_sha, code_sha):
    """The chunk's relabelled out rows (raw DL scores), checked against the source, the records and done.tsv."""
    n = cj["rows"]
    if len(src) != n:
        stop(f"c{c:03d}: cut_c{c:03d}.bin is not {n} rows")
    parts = sorted(pdir.glob("part_*.json"))
    parts = [p for p in parts if not p.name.endswith(".path.json")]
    got, at, le = [], 0, 0
    other = np.r_[0:32, 34:T.REC]
    for k, pj_path in enumerate(parts):
        j = json.loads(pj_path.read_text())
        pj = json.loads((pdir / f"part_{k:04d}.path.json").read_text())
        if pj_path.name != f"part_{k:04d}.json" or j["part"] != k or j["src_lo"] != at or j["rows"] != j["src_hi"] - at:
            stop(f"c{c:03d} part {k}: the parts do not cover the source once, in order")
        b = pdir / f"part_{k:04d}.bin"
        raw = b.read_bytes()
        if len(raw) != j["rows"] * T.REC or sha_bytes(raw) != j["sha256"]:
            stop(f"c{c:03d} part {k}: the .bin is not its record (size or sha256)")
        if (pj.get("route"), pj.get("place"), pj.get("chunk"), pj.get("part"), pj.get("part_sha256"), pj.get("model_sha256"),
                pj.get("code_sha256"), pj.get("src")) != ("trt", "kaggle", c, k, j["sha256"], model_sha, code_sha,
                                                          f"cut_c{c:03d}.bin"):
            stop(f"c{c:03d} part {k}: path.json (route, place, chunk, part, sha256, model, code or source)")
        d = done.get((c, k))
        rows = np.frombuffer(raw, np.uint8).reshape(-1, T.REC)
        s = T.scores(rows).astype(np.int64)
        n_le = int((np.abs(s) <= CUT).sum())
        if d is None or d[0] != j["rows"] or d[1] != j["sha256"] or d[2] != n_le:
            stop(f"c{c:03d} part {k}: not done.tsv's (rows, sha256 or le3000)")
        if not np.array_equal(rows[:, other], src[at:j["src_hi"]][:, other]):
            stop(f"c{c:03d} part {k}: rows other than the score differ from cut_c{c:03d}.bin")
        got.append(rows)
        at, le = j["src_hi"], le + n_le
    if at != n:
        stop(f"c{c:03d}: the parts cover {at} of {n} rows")
    if sum(1 for (ci, _) in done if ci == c) != len(parts):
        stop(f"c{c:03d}: done.tsv lists another number of parts")
    out = np.concatenate(got) if got else np.zeros((0, T.REC), np.uint8)
    keep_t, keep_d = (np.uint64(x) for x in keep)
    if not np.all(T.third_hash(T.second_hash(out)) % keep_d < keep_t):
        stop(f"c{c:03d}: an out row fails full.json's keep rule")
    return out, le


def read_dk(fd, lo, hi, mbps=0.0, block=1 << 26):
    """dk_full.bin's rows [lo, hi), read in blocks at most `mbps` MB/s (0: no limit; the file is shared with a
    training that reads it at about 9 MB/s), dropped from the page cache behind the read."""
    n, pos, out = (hi - lo) * T.REC, lo * T.REC, bytearray()
    while len(out) < n:
        t = time.monotonic()
        b = os.pread(fd, min(block, n - len(out)), pos + len(out))
        if not b:
            stop(f"short read of dk_full.bin at row {lo}")
        os.posix_fadvise(fd, pos + len(out), len(b), os.POSIX_FADV_DONTNEED)
        out += b
        if mbps > 0:
            time.sleep(max(0.0, len(b) / (mbps * 1e6) - (time.monotonic() - t)))
    return np.frombuffer(bytes(out), np.uint8).reshape(-1, T.REC)


def same_positions(a, b):
    """Rows of b whose 32 position bytes equal a row of a (a hash first, then the bytes of the hash matches)."""
    ha, hb = T.second_hash(a), T.second_hash(b)
    common = np.intersect1d(ha, hb)
    if len(common) == 0:
        return 0
    ia = {h: i for i, h in zip(np.flatnonzero(np.isin(ha, common)), ha[np.isin(ha, common)])}
    return int(sum(1 for i in np.flatnonzero(np.isin(hb, common)) if np.array_equal(a[ia[hb[i]], :32], b[i, :32])))


def interleave(within, out, c, seed=SEED):
    n = len(within) + len(out)
    rng = np.random.Generator(np.random.PCG64([seed, c]))
    mask = np.zeros(n, bool)
    mask[rng.permutation(n)[:len(out)]] = True
    res = np.empty((n, T.REC), np.uint8)
    res[mask] = out
    res[~mask] = within
    return res, mask


def check_mounted(out_dir):
    """A /mnt/<x>/... target (after the links) must be a mounted file system: checked before anything is created,
    locked or removed there (code r1 mid 3)."""
    p = Path(out_dir).resolve()
    if str(p).startswith("/mnt/") and not os.path.ismount("/" + "/".join(p.parts[1:3])):
        stop(f"{'/' + '/'.join(p.parts[1:3])} is not mounted (findmnt); not writing to the boot disk")


def check_out_dir(out_dir, need):
    check_mounted(out_dir)
    p = Path(out_dir).resolve()
    q = p
    while not q.exists():
        q = q.parent
    free = shutil.disk_usage(q).free
    if free < need + FREE_MARGIN:
        stop(f"{q}: free {free / 2 ** 30:.1f} GiB < {need / 2 ** 30:.1f} GiB + 10 GiB")


def build_core(dk, dk_rec, full_rec, src_dir, out_root, out_dir, keep, model_sha=T.MODEL_SHA, code_sha=CUT_CODE_SHA,
               log=print, first_range=RANGE, rng_range=RANGE, want_within=WITHIN_ROWS, want_out=OUT_ROWS, seed=SEED,
               mbps=0.0):
    code = own_code()
    log(f"MAKE_ALL_DK_CODE {json.dumps(code)}")
    dk, src_dir, out_root, out_dir = Path(dk), Path(src_dir), Path(out_root), Path(out_dir)
    path, tmp_path, record = out_dir / NAME, out_dir / PART_NAME, out_dir / RECORD
    if record.exists():
        stop(f"{record} exists; nothing is overwritten")
    nch = len(full_rec["chunks"])
    if (dk_rec["rule"].get("k"), dk_rec["rule"].get("mate_cp")) != (T.K, T.MATE_CP) or \
            dk_rec["source"]["full_sha256"] != full_rec["sha256"] or dk_rec["file"]["rows"] != full_rec["rows"] or \
            full_rec["rows"] != want_within or dk.stat().st_size != want_within * T.REC:
        stop("dk_full.json is not Task 313's record of full_thin.bin with the DK scores (or the file is another size)")
    check_mounted(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = open(out_dir / "build.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stop(f"another build holds {out_dir / 'build.lock'}; not started")
    if record.exists():
        stop(f"{record} exists; nothing is overwritten")
    for p in (path, tmp_path):
        if p.exists():
            log(f"MAKE_ALL_DK_REMOVE_LEFTOVER {p.name} (no {record.name}: an earlier build stopped before its record)")
            p.unlink()
    check_out_dir(out_dir, (want_within + want_out) * T.REC)
    done = done_table(out_root / "done.tsv")
    if sum(v[0] for v in done.values()) != want_out:
        stop(f"done.tsv's rows are not {want_out}")
    h_dk, h_out, st, st_first, st_out = hashlib.sha256(), hashlib.sha256(), T.Stats(), T.Stats(), T.Stats()
    per_range = np.zeros(-(-(want_within + want_out) // rng_range), np.int64)
    n_within = n_out = n_all = le_all = gt_dk_raw = 0
    chunks = []
    t0 = time.time()
    fd = os.open(dk, os.O_RDONLY)
    f = open(tmp_path, "xb")
    # the writes (the slow USB disk) run on one helper thread, one chunk behind the reading and checking; the order of
    # the bytes and of the hash is the chunks' order (one pending chunk at a time; a failed write stops the build)
    from concurrent.futures import ThreadPoolExecutor
    pool, pending = ThreadPoolExecutor(max_workers=1), None

    def write(b):
        f.write(b)
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        h_out.update(b)
    try:
        for c in range(nch):
            cj = json.loads((src_dir / f"cut_c{c:03d}.json").read_text())
            fr = full_rec["chunks"][c]
            if (cj["chunk"], cj["cut"], cj["keep"], cj["full_json_sha256"], cj["thin_lo"], cj["within_rows"]) != \
                    (c, CUT, list(keep), full_rec["sha256"], n_within, fr["rows"]) or fr["index"] != c:
                stop(f"c{c:03d}: cut_c{c:03d}.json is not this chunk's (cut, keep, full.json, thin_lo or within_rows)")
            sraw = (src_dir / f"cut_c{c:03d}.bin").read_bytes()
            if len(sraw) != cj["rows"] * T.REC or sha_bytes(sraw) != cj["sha256"]:
                stop(f"c{c:03d}: cut_c{c:03d}.bin is not its record (size or sha256)")
            src = np.frombuffer(sraw, np.uint8).reshape(-1, T.REC)
            out_raw, le = chunk_out_rows(c, cj, src, out_root / f"c{c:03d}", done, keep, model_sha, code_sha)
            del src, sraw
            out = T.with_scores(out_raw, T.scaled(T.scores(out_raw)))
            within = read_dk(fd, n_within, n_within + fr["rows"], mbps)
            h_dk.update(within.tobytes())
            dup = same_positions(within, out)
            if dup:
                stop(f"c{c:03d}: {dup} out rows have a within row's position")
            res, mask = interleave(within, out, c, seed)
            if pending is not None:
                pending.result()
            pending = pool.submit(write, res.tobytes())
            sc = T.scores(res)
            st.add(sc)
            st_out.add(T.scores(out))
            room = first_range - st_first.n
            if room > 0:
                st_first.add(sc[:room])
            per_range += np.bincount((n_all + np.flatnonzero(mask)) // rng_range, minlength=len(per_range))
            chunks.append(dict(chunk=c, within=int(fr["rows"]), out=int(len(out)), lo=n_all, le3000=le))
            n_within += int(fr["rows"])
            n_out += len(out)
            n_all += len(res)
            le_all += le
            gt_dk_raw += int(np.sum(np.abs(T.scores(out_raw).astype(np.int32)) > CUT))
            del res, out, out_raw, within, mask, sc
            if c % 10 == 0:
                log(f"MAKE_ALL_DK_PROGRESS {c + 1}/{nch} chunks rows_out={n_all} {time.time() - t0:.0f}s")
        if pending is not None:
            pending.result()
        rest = os.pread(fd, 1, n_within * T.REC)
        if rest:
            stop("dk_full.bin has rows after the last chunk")
        f.flush()
        os.fsync(f.fileno())
    finally:
        pool.shutdown(wait=True)
        os.close(fd)
        f.close()
    if h_dk.hexdigest() != dk_rec["file"]["sha256"]:
        stop("dk_full.bin read is not its record's sha256")
    if (n_within, n_out, n_all) != (want_within, want_out, want_within + want_out):
        stop(f"rows within/out/all {n_within}/{n_out}/{n_all}, not {want_within}/{want_out}/{want_within + want_out}")
    sha = h_out.hexdigest()
    if tmp_path.stat().st_size != n_all * T.REC or T.sha_file(tmp_path) != sha:
        stop(f"{tmp_path} read back is not what was written")
    os.link(tmp_path, path)
    os.unlink(tmp_path)
    sizes = [min(rng_range, n_all - lo) for lo in range(0, n_all, rng_range)]
    share = per_range / np.array(sizes)
    rec = dict(task="task327", rule=dict(k=T.K, mate_cp=T.MATE_CP, keep=list(keep), seed=seed,
                                         note="per chunk: dk_full.bin's rows and the relabelled cut rows (score DK "
                                              "way), a seeded random interleave keeping each side's order"),
               file=dict(file=str(path), rows=n_all, sha256=sha, **{x: v for x, v in st.out().items() if x != "rows"},
                         first_range_rows=st_first.n, first_range_var=st_first.out()["target_var"],
                         out_target=st_out.out()),
               within=dict(file=str(dk), rows=n_within, sha256=dk_rec["file"]["sha256"]),
               out=dict(rows=n_out, raw_abs_le3000=le_all, raw_abs_gt3000=gt_dk_raw, parts=len(done),
                        done_tsv_sha256=T.sha_file(out_root / "done.tsv")),
               range_out_share=dict(rows=rng_range, n=len(share), min=float(share.min()), max=float(share.max()),
                                    first=float(share[0]), mean=float(n_out / n_all)),
               chunks=chunks, code=code, seconds=round(time.time() - t0, 1), at=time.strftime("%F %T"))
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.link(tmp, record)
    os.unlink(tmp)
    log(f"MAKE_ALL_DK_DONE rows={n_all} sha256={sha} out={n_out} out_le3000={le_all} "
        f"range_share=[{share.min():.4f}, {share.max():.4f}]")
    return rec


def build(out_dir, mbps):
    full_rec = json.loads((T.DATA / T.FULL_REC).read_text())
    if full_rec.get("file") != "full_thin.bin" or full_rec.get("keep") != [939355, 1000000] or \
            len(full_rec["chunks"]) != NCHUNK:
        stop(f"{T.FULL_REC} is not Task 294's record of the thinned file")
    dk_rec = json.loads((T.DATA / DK_REC).read_text())
    return build_core(Path(dk_rec["file"]["file"]), dk_rec, full_rec, T.DATA / CUT_SRC, T.DATA / CUT_OUT, out_dir,
                      full_rec["keep"], log=lambda m: print(m, flush=True), mbps=mbps)


# ---------------------------------------------------------------- selftest (made-up data)
def selftest():
    rng = np.random.default_rng(7)
    quiet = lambda m: None  # noqa: E731
    keep = (7, 10)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)

        def rows_passing(n):
            r = rng.integers(0, 256, size=(int(n * 1.6) + 50, T.REC), dtype=np.uint8)
            r = r[T.third_hash(T.second_hash(r)) % np.uint64(keep[1]) < np.uint64(keep[0])][:n]
            assert len(r) == n
            return r
        nw, no = [700, 650, 800], [300, 0, 420]
        within = [T.with_scores(rows_passing(n), rng.integers(-2900, 2900, n)) for n in nw]
        full = np.concatenate(within)
        full_rec = dict(file="full_thin.bin", sha256="F" * 64, rows=len(full), keep=list(keep),
                        chunks=[dict(index=i, rows=n) for i, n in enumerate(nw)])
        dk_scores = rng.integers(-1700, 1700, len(full))
        dk = T.with_scores(full, dk_scores)
        (d / "dk.bin").write_bytes(dk.tobytes())
        dk_rec = dict(rule=dict(k=T.K, mate_cp=T.MATE_CP), source=dict(full_sha256="F" * 64),
                      file=dict(rows=len(full), sha256=sha_bytes(dk.tobytes())))
        src_dir, out_root = d / "src", d / "out"
        src_dir.mkdir()
        out_root.mkdir()
        done_lines = ["at\trun\tchunk\tpart\trows\tsha256\tpol_sha256\tcheck_mae\tle3000\tengine\tgpu"]
        raws, lo = [], 0
        for c, n in enumerate(no):
            s = rows_passing(n)
            s = T.with_scores(s, rng.choice([-1, 1], n) * rng.integers(3001, 9000, n))
            (src_dir / f"cut_c{c:03d}.bin").write_bytes(s.tobytes())
            (src_dir / f"cut_c{c:03d}.json").write_text(json.dumps(dict(
                chunk=c, cut=CUT, keep=list(keep), full_json_sha256="F" * 64, thin_lo=lo, within_rows=nw[c], rows=n,
                sha256=sha_bytes(s.tobytes()))))
            lo += nw[c]
            raw = rng.integers(-32000, 32001, n)
            if n:
                raw[:4] = [32000, -30000, 2999, -5250]
            relab = T.with_scores(s, raw)
            raws.append(relab)
            pdir = out_root / f"c{c:03d}"
            pdir.mkdir()
            for k, a in enumerate(range(0, n, 128)):
                b = min(a + 128, n)
                part = relab[a:b].tobytes()
                (pdir / f"part_{k:04d}.bin").write_bytes(part)
                (pdir / f"part_{k:04d}.json").write_text(json.dumps(dict(part=k, src_lo=a, src_hi=b, rows=b - a,
                                                                         sha256=sha_bytes(part))))
                (pdir / f"part_{k:04d}.path.json").write_text(json.dumps(dict(
                    route="trt", place="kaggle", chunk=c, part=k, part_sha256=sha_bytes(part), model_sha256="m",
                    code_sha256="c", src=f"cut_c{c:03d}.bin")))
                le = int((np.abs(raw[a:b]) <= CUT).sum())
                done_lines.append(f"t\tk\t{c}\t{k}\t{b - a}\t{sha_bytes(part)}\tp\t8.0\t{le}\te\tg")
        (out_root / "done.tsv").write_text("\n".join(done_lines) + "\n")
        args = dict(dk=d / "dk.bin", dk_rec=dk_rec, full_rec=full_rec, src_dir=src_dir, out_root=out_root,
                    keep=keep, model_sha="m", code_sha="c", log=quiet, first_range=500, rng_range=400,
                    want_within=sum(nw), want_out=sum(no))
        rec = build_core(out_dir=d / "o", **args)
        got = np.fromfile(d / "o" / NAME, np.uint8).reshape(-1, T.REC)
        assert len(got) == sum(nw) + sum(no) == rec["file"]["rows"]
        at = 0
        for c in range(3):
            seg = got[at:at + nw[c] + no[c]]
            _, mask = interleave(within[c], raws[c], c)
            assert mask.sum() == no[c]
            assert np.array_equal(seg[~mask], dk[sum(nw[:c]):sum(nw[:c + 1])])            # within: dk's rows, in order
            want = T.with_scores(raws[c], T.scaled(T.scores(raws[c])))
            assert np.array_equal(seg[mask], want)                                          # out: DK scores, in order
            at += len(seg)
        assert T.scores(T.with_scores(raws[0], T.scaled(T.scores(raws[0]))))[:4].tolist() == [32000, -30000, 1714, -3000]
        assert rec["file"]["sha256"] == sha_bytes(got.tobytes()) and rec["code"] == own_code()
        assert rec["out"]["rows"] == sum(no) and rec["range_out_share"]["n"] == -(-len(got) // 400)
        assert abs(rec["range_out_share"]["mean"] - sum(no) / len(got)) < 1e-12
        q = 1 / (1 + np.exp(-T.scores(got[:500]).astype(np.float64) / T.SCALE))
        assert rec["file"]["first_range_rows"] == 500 and abs(rec["file"]["first_range_var"] - q.var()) < 1e-12
        assert not (d / "o" / PART_NAME).exists()
        rec2 = build_core(out_dir=d / "o2", **args, mbps=50.0)                # the same seed (and a slow read): the same file
        assert rec2["file"]["sha256"] == rec["file"]["sha256"]

        def fails(why, **kw):
            a = dict(args, out_dir=d / f"x_{why}")
            a.update(kw)
            try:
                build_core(**a)
            except SystemExit as e:
                assert "MAKE_ALL_DK" in str(e) or "MAKE_T311" in str(e), e
                return str(e)
            raise AssertionError(f"build passed: {why}")
        assert "exists" in fails("again", out_dir=d / "o")
        assert "keep" in fails("keep", keep=(3, 10))
        assert "path.json" in fails("model", model_sha="other")
        assert "path.json" in fails("code", code_sha="other")
        assert "record's sha256" in fails("dksha", dk_rec=dict(dk_rec, file=dict(dk_rec["file"], sha256="0" * 64)))
        assert "Task 313" in fails("dkrule", dk_rec=dict(dk_rec, rule=dict(k=1.0, mate_cp=T.MATE_CP)))
        assert "done.tsv's rows" in fails("outrows", want_out=sum(no) + 1)
        # a tampered part, a part whose bytes other than the score differ, a missing part, done.tsv's le3000 off
        p = out_root / "c002/part_0001.bin"
        good = p.read_bytes()
        bad = bytearray(good)
        bad[0] ^= 1
        p.write_bytes(bytes(bad))
        assert "not its record" in fails("tamper")
        j = out_root / "c002/part_0001.json"
        pjp = out_root / "c002/part_0001.path.json"
        jr, pjr = json.loads(j.read_text()), json.loads(pjp.read_text())
        j.write_text(json.dumps({**jr, "sha256": sha_bytes(bytes(bad))}))
        pjp.write_text(json.dumps({**pjr, "part_sha256": sha_bytes(bytes(bad))}))
        assert "done.tsv's" in fails("donetsv_sha")
        dl = (out_root / "done.tsv").read_text()
        (out_root / "done.tsv").write_text(dl.replace(jr["sha256"], sha_bytes(bytes(bad))))
        assert "differ from cut_c002.bin" in fails("otherbytes")
        (out_root / "done.tsv").write_text(dl)
        p.write_bytes(good)
        j.write_text(json.dumps(jr))
        pjp.write_text(json.dumps(pjr))
        lines = dl.splitlines()
        i = next(k for k, ln in enumerate(lines) if ln.split("\t")[2:4] == ["2", "1"])
        f = lines[i].split("\t")
        f[8] = str(int(f[8]) + 1)
        (out_root / "done.tsv").write_text("\n".join(lines[:i] + ["\t".join(f)] + lines[i + 1:]) + "\n")
        assert "le3000" in fails("le3000")
        (out_root / "done.tsv").write_text(dl)
        last = out_root / "c002" / f"part_{(no[2] - 1) // 128:04d}"
        moved = {s: Path(str(last) + s).read_bytes() for s in (".bin", ".json", ".path.json")}
        for s in moved:
            Path(str(last) + s).unlink()
        assert "cover" in fails("missing")
        for s, b in moved.items():
            Path(str(last) + s).write_bytes(b)
        # a cut record pointing at the wrong place in full_thin.bin
        cjp = src_dir / "cut_c001.json"
        cjr = json.loads(cjp.read_text())
        cjp.write_text(json.dumps({**cjr, "thin_lo": cjr["thin_lo"] + 1}))
        assert "thin_lo" in fails("thinlo")
        cjp.write_text(json.dumps(cjr))
        # an out row with a within row's position; an out row failing the keep rule (source, part, records, done.tsv)
        s_good = (src_dir / "cut_c000.bin").read_bytes()
        cj0_good = (src_dir / "cut_c000.json").read_text()
        p0 = {x: (out_root / f"c000/part_0000{x}").read_bytes() for x in (".bin", ".json", ".path.json")}

        def put_row(pos32):
            s0 = np.frombuffer(s_good, np.uint8).reshape(-1, T.REC).copy()
            s0[5, :32] = pos32
            sraw = s0.tobytes()
            (src_dir / "cut_c000.bin").write_bytes(sraw)
            (src_dir / "cut_c000.json").write_text(json.dumps({**json.loads(cj0_good), "sha256": sha_bytes(sraw)}))
            r0 = raws[0].copy()
            r0[5, :32] = pos32
            part = r0[:128].tobytes()
            (out_root / "c000/part_0000.bin").write_bytes(part)
            (out_root / "c000/part_0000.json").write_text(json.dumps(dict(part=0, src_lo=0, src_hi=128, rows=128,
                                                                          sha256=sha_bytes(part))))
            pj0 = json.loads(p0[".path.json"])
            (out_root / "c000/part_0000.path.json").write_text(json.dumps({**pj0, "part_sha256": sha_bytes(part)}))
            (out_root / "done.tsv").write_text(dl.replace(pj0["part_sha256"], sha_bytes(part)))
        put_row(within[0][9, :32])
        assert "within row's position" in fails("dup")
        while True:
            cand = rng.integers(0, 256, size=(1, T.REC), dtype=np.uint8)
            if not T.third_hash(T.second_hash(cand))[0] % np.uint64(keep[1]) < np.uint64(keep[0]):
                break
        put_row(cand[0, :32])
        assert "keep rule" in fails("keeprule")
        (src_dir / "cut_c000.bin").write_bytes(s_good)
        (src_dir / "cut_c000.json").write_text(cj0_good)
        for x, v in p0.items():
            (out_root / f"c000/part_0000{x}").write_bytes(v)
        (out_root / "done.tsv").write_text(dl)
        assert build_core(out_dir=d / "o3", **args)["file"]["sha256"] == rec["file"]["sha256"]   # restored: passes
        # an unmounted /mnt/<x> target stops before anything is created there (also through a link)
        (d / "link").symlink_to("/mnt/no-such-mount-327/x")
        for target in ("/mnt/no-such-mount-327/x", d / "link"):
            assert "not mounted" in fails("unmounted", out_dir=Path(target))
        assert not Path("/mnt/no-such-mount-327").exists()
    print("MAKE_ALL_DK_SELFTEST ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build" and len(sys.argv) in (3, 5) and (len(sys.argv) == 3 or sys.argv[3] == "--mbps"):
        build(Path(sys.argv[2]), float(sys.argv[4]) if len(sys.argv) == 5 else 0.0)
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)
