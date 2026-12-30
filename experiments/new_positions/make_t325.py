#!/usr/bin/env python3
"""Task 325 (reports/task325_swap_gate.md): the two files of the swap gate, the same number of rows.

    C  Task 311's DK file remade: full_thin.bin's rows whose position hash is 0 modulo 8, in full_thin.bin's order,
       with the DL Suisho 15b relabel's score (work/relabel_dl15b/r1, r2) divided by 1.75 (make_t311.py's rule). Its
       sha256 must be Task 311's DK (work/task311/data.json), or the build stops.
    M  C row by row, but every row whose DROP bit is 1 (a hash of the position independent of the selection above:
       the top bit of mix(position_hash ^ K_DROP)) is replaced by the next new row: the new positions' rows
       (work/new_positions_s1d/part_*.bin, stage 1d's DL Suisho 15b values, divided by 1.75 by the same rule) in a
       uniformly random order (seed SEED_NEW). So M keeps about half of C's rows in their places, and the new rows sit
       in the other half's places, spread over the whole file. M has exactly C's rows count.

    source scripts/env.sh
    nice -n 19 ionice -c3 taskset -c <CPUs> $VENV_PY -I experiments/new_positions/make_t325.py build   # about an hour
    $VENV_PY -I experiments/new_positions/make_t325.py selftest                                        # seconds

The new rows' random order: a bucket shuffle (each new row to one of NB bucket files by a seeded generator, read in the
parts' order; then each bucket read whole and permuted by its own seeded generator; the buckets in order). That is a
uniformly random permutation of all new rows; M takes its first R rows (R = the number of C's rows with DROP 1). The
buckets are temporary files (BUCKETS: $T325_BUCKETS, default under $DATA_ROOT/work; about 12 GB), removed after M is read back.

Checks: full_thin.bin's sha256 (full.json), each relabel part's sha256 and range (make_t311.parts_of / run_info), each
stage-1d part's sha256 against s1d_done.json and its .s1d.json (engine sha256), the stage-1d input's sha256
(np_s1c.bin, d029eba0...), the new rows' total = s1d_done.json's rows, C's sha256 = Task 311's DK sha256, both files
read back (size, sha256), M differs from C, M's rows = C's rows, each M row is either C's row in that place (DROP 0) or
a new row (DROP 1; the new rows used are counted and distinct by position hash from C's positions in the gate's check of
stage 1c), no new row is used twice (the bucket rows are counted). The record work/task325/data.json is written last
(rows, sha256, the target win rate's mean and variance and its first 15,987,500 rows' variance (the runner's loss guard),
the counts). An existing data.json stops it; without one, leftovers of a stopped build are removed and it starts again.
"""
import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

np.seterr(over="ignore")   # the hashes wrap around 2^64 on purpose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher_dl"))
import make_t311 as m311  # noqa: E402  (the hashes, the 1.75 rule, the relabel parts' checks; not modified)

REC = 40
DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
OUT_DIR, RECORD = "work/task325/data", "work/task325/data.json"
NAMES = {"C": "c.bin", "M": "m.bin"}
T311_RECORD = "work/task311/data.json"
S1D_DIR = "work/new_positions_s1d"
S1C_SHA = "d029eba0e326098a5945870810c711b5359820f7e19077231540c7be1c09758b"
S1D_ROWS = 299_651_176
ENGINE_SHA = "b1ea2f540ee8956ff83d9eeb6e0b012f636250451dfd65c940c6be09c1425584"
BUCKETS = Path(os.environ.get("T325_BUCKETS", str(DATA / "work/task325_buckets")))
NB = 64
SEED_NEW = 20261211
K_DROP = np.uint64(0x3C6EF372FE94F82B)
FIRST_RANGE = 15_987_500
BLOCK = 2_000_000


def drop_bit(rec):
    """1 for the C rows M replaces: the top bit of mix(position_hash ^ K_DROP)."""
    return (m311.mix(m311.position_hash(rec) ^ K_DROP) >> np.uint64(63)).astype(bool)


def s1d_parts(s1d_dir, rows_total=S1D_ROWS, input_sha=S1C_SHA, engine_sha=ENGINE_SHA):
    """Stage 1d's parts in order, each checked against s1d_done.json (sha256, rows) and its .s1d.json."""
    s1d_dir = Path(s1d_dir)
    done = json.loads((s1d_dir / "s1d_done.json").read_text())
    if done.get("input_sha256") != input_sha or done.get("rows") != rows_total or done.get("engine_sha256") != engine_sha:
        raise SystemExit("MAKE_T325: s1d_done.json is not stage 1d's record of np_s1c.bin")
    out, total = [], 0
    for p in done["parts_list"]:
        k = p["part"]
        path = s1d_dir / f"part_{k:04d}.bin"
        mark = json.loads((s1d_dir / f"part_{k:04d}.s1d.json").read_text())
        if mark.get("sha256") != p["sha256"] or mark.get("engine_sha256") != engine_sha or \
                mark.get("outside_score_same") is not True or path.stat().st_size != p["rows"] * REC:
            raise SystemExit(f"MAKE_T325: {path} is not stage 1d's part {k}")
        out.append((path, p["rows"], p["sha256"]))
        total += p["rows"]
    if [k for k in range(len(out))] != [p["part"] for p in done["parts_list"]] or total != rows_total:
        raise SystemExit(f"MAKE_T325: stage 1d's parts are {total} rows, not {rows_total}")
    return out


class Stats(m311.Stats):
    pass


def write_buckets(parts, bdir, log):
    """Pass 1: every new row (its score / 1.75) to one of NB bucket files; returns the bucket sizes."""
    bdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED_NEW)
    files = [open(bdir / f"b{j:03d}.bin", "wb") for j in range(NB)]
    sizes = np.zeros(NB, np.int64)
    hb = [hashlib.sha256() for _ in range(NB)]
    try:
        for path, rows, sha in parts:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for lo in range(0, rows, BLOCK):
                    raw = f.read(min(BLOCK, rows - lo) * REC)
                    h.update(raw)
                    rec = np.frombuffer(raw, np.uint8).reshape(-1, REC)
                    rec = m311.with_scores(rec, m311.scaled(m311.scores(rec)))
                    b = rng.integers(0, NB, size=len(rec))
                    order = np.argsort(b, kind="stable")
                    cnt = np.bincount(b, minlength=NB)
                    pos = 0
                    for j in range(NB):
                        if cnt[j]:
                            b_ = rec[order[pos:pos + cnt[j]]].tobytes()
                            files[j].write(b_)
                            hb[j].update(b_)
                            pos += cnt[j]
                    sizes += cnt
            if h.hexdigest() != sha:
                raise SystemExit(f"MAKE_T325: {path} read is not its recorded sha256")
        for f in files:
            f.flush()
            os.fsync(f.fileno())
    finally:
        for f in files:
            f.close()
    for j in range(NB):
        if (bdir / f"b{j:03d}.bin").stat().st_size != sizes[j] * REC:
            raise SystemExit(f"MAKE_T325: bucket {j} is not what was written")
    log(f"MAKE_T325_BUCKETS {int(sizes.sum())} rows in {NB} buckets (min {int(sizes.min())}, max {int(sizes.max())})")
    return sizes, [h.hexdigest() for h in hb]


def new_rows(bdir, sizes, shas):
    """Pass 2's source: each bucket read whole (its sha256 checked against what was written: code r2 mid 3) and
    permuted by its own generator, in bucket order (blocks)."""
    for j in range(NB):
        raw = (bdir / f"b{j:03d}.bin").read_bytes()
        if len(raw) != sizes[j] * REC or hashlib.sha256(raw).hexdigest() != shas[j]:
            raise SystemExit(f"MAKE_T325: bucket {j} read back is not what was written")
        a = np.frombuffer(raw, np.uint8).reshape(-1, REC)
        a = a[np.random.default_rng([SEED_NEW, j]).permutation(len(a))]
        for lo in range(0, len(a), BLOCK):
            yield a[lo:lo + BLOCK]


class Taker:
    def __init__(self, gen):
        self.gen, self.buf, self.used = gen, np.zeros((0, REC), np.uint8), 0

    def take(self, k):
        parts, have = [], 0
        while have < k:
            if len(self.buf) == 0:
                try:
                    self.buf = next(self.gen)
                except StopIteration:
                    raise SystemExit(f"MAKE_T325: the new rows ran out after {self.used + have}")
            n = min(k - have, len(self.buf))
            parts.append(self.buf[:n])
            self.buf = self.buf[n:]
            have += n
        self.used += k
        return np.concatenate(parts) if parts else np.zeros((0, REC), np.uint8)


def build_core(full, full_rec, runs, keep, s1d_dir, out_dir, record, t311_dk_sha, bdir, code_sha=m311.CODE_SHA,
               model_sha=m311.MODEL_SHA, s1d_kw=None, log=print, first_range=FIRST_RANGE):
    full, out_dir, record, bdir = Path(full), Path(out_dir), Path(record), Path(bdir)
    if record.exists():
        raise SystemExit(f"MAKE_T325: {record} exists; nothing is overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = open(out_dir / "build.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"MAKE_T325: another build holds {out_dir / 'build.lock'}; not started")
    if record.exists():
        raise SystemExit(f"MAKE_T325: {record} exists; nothing is overwritten")
    paths = {k: out_dir / n for k, n in NAMES.items()}
    tmp = {k: p.with_suffix(".part") for k, p in paths.items()}
    for p in [*paths.values(), *tmp.values()]:
        if p.exists():
            log(f"MAKE_T325_REMOVE_LEFTOVER {p.name} (no {record.name}: an earlier build stopped before its record)")
            p.unlink()
    if bdir.exists():
        log(f"MAKE_T325_REMOVE_LEFTOVER buckets {bdir}")
        shutil.rmtree(bdir)
    t0 = time.time()
    parts_new = s1d_parts(s1d_dir, **(s1d_kw or {}))
    # ---- pass 0: C (Task 311's DK remade)
    rows_total = full_rec["rows"]
    if full.stat().st_size != rows_total * REC:
        raise SystemExit(f"MAKE_T325: {full} is not {rows_total} rows")
    info = m311.run_info(runs, full_rec["sha256"], code_sha, model_sha)
    parts = m311.parts_of(runs, rows_total, {r: v["fp"] for r, v in info.items()})
    keep_t, keep_d = (np.uint64(x) for x in keep)
    h_full, h_c = hashlib.sha256(), hashlib.sha256()
    n_c, n_drop = 0, 0
    fd = os.open(full, os.O_RDONLY)
    try:
        with open(tmp["C"], "xb") as fc:
            for i, (run, k, path, rec) in enumerate(parts):
                lo, hi = rec["src_lo"], rec["src_hi"]
                raw = path.read_bytes()
                if len(raw) != (hi - lo) * REC or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
                    raise SystemExit(f"MAKE_T325: {path} is not its record (size or sha256)")
                dl = np.frombuffer(raw, np.uint8).reshape(-1, REC)
                src = m311.read_rows(fd, lo, hi)
                h_full.update(src.tobytes())
                if not (np.array_equal(dl[:, :32], src[:, :32]) and np.array_equal(dl[:, 34:], src[:, 34:])):
                    raise SystemExit(f"MAKE_T325: {run} part {k} is not full_thin.bin's rows [{lo}, {hi}) but for the score")
                sel = (m311.position_hash(src) % np.uint64(m311.MOD)) == np.uint64(m311.RESIDUE)
                s5 = src[sel]
                if not np.all(m311.third_hash(m311.second_hash(s5)) % keep_d < keep_t):
                    raise SystemExit(f"MAKE_T325: a kept row of part {k} fails full.json's keep rule")
                c = m311.with_scores(s5, m311.scaled(m311.scores(dl[sel])))
                b = c.tobytes()
                fc.write(b)
                h_c.update(b)
                n_c += len(c)
                n_drop += int(drop_bit(c).sum())
                if i % 80 == 0:
                    log(f"MAKE_T325_C {i + 1}/{len(parts)} parts rows={n_c} {time.time() - t0:.0f}s")
            fc.flush()
            os.fsync(fc.fileno())
    finally:
        os.close(fd)
    if h_full.hexdigest() != full_rec["sha256"]:
        raise SystemExit("MAKE_T325: full_thin.bin read is not full.json's sha256")
    if h_c.hexdigest() != t311_dk_sha:
        raise SystemExit(f"MAKE_T325: C is not Task 311's DK (sha256 {h_c.hexdigest()[:12]} != {t311_dk_sha[:12]})")
    log(f"MAKE_T325_C_DONE rows={n_c} sha256={h_c.hexdigest()} (= Task 311's DK) drop={n_drop} {time.time() - t0:.0f}s")
    n_new = sum(r for _, r, _ in parts_new)
    if n_drop > n_new:
        raise SystemExit(f"MAKE_T325: {n_drop} places to fill, {n_new} new rows")
    # ---- pass 1: the new rows to buckets
    sizes, bshas = write_buckets(parts_new, bdir, log)
    if int(sizes.sum()) != n_new:
        raise SystemExit("MAKE_T325: the buckets do not hold every new row")
    # ---- pass 2: M
    taker = Taker(new_rows(bdir, sizes, bshas))
    st = {k: Stats() for k in NAMES}
    st_first = {k: Stats() for k in NAMES}
    h_m = hashlib.sha256()
    gt3000 = {"C": 0, "M": 0, "M_new": 0}
    new_hashes = []
    with open(tmp["C"], "rb") as fc, open(tmp["M"], "xb") as fm:
        done = 0
        while done < n_c:
            k = min(BLOCK, n_c - done)
            c = np.frombuffer(fc.read(k * REC), np.uint8).reshape(-1, REC)
            d = drop_bit(c)
            m = c.copy()
            nd = int(d.sum())
            if nd:
                m[d] = taker.take(nd)
                gt3000["M_new"] += int(np.sum(np.abs(m311.scores(m[d]).astype(np.int32)) > 3000 * 1.0 / m311.K))
                new_hashes.append(m311.position_hash(m[d]))
            for name, arr in (("C", c), ("M", m)):
                sc = m311.scores(arr)
                st[name].add(sc)
                room = first_range - st_first[name].n
                if room > 0:
                    st_first[name].add(sc[:room])
                gt3000[name] += int(np.sum(np.abs(sc.astype(np.int32)) > 3000 / m311.K))
            b = m.tobytes()
            fm.write(b)
            h_m.update(b)
            done += k
        fm.flush()
        os.fsync(fm.fileno())
    if taker.used != n_drop:
        raise SystemExit(f"MAKE_T325: {taker.used} new rows used, {n_drop} places")
    nh = np.concatenate(new_hashes) if new_hashes else np.zeros(0, np.uint64)
    if len(np.unique(nh)) != len(nh):
        raise SystemExit("MAKE_T325: a new position is used twice")
    shas = {"C": h_c.hexdigest(), "M": h_m.hexdigest()}
    for k, p in tmp.items():
        if p.stat().st_size != n_c * REC or m311.sha_file(p) != shas[k]:
            raise SystemExit(f"MAKE_T325: {p} read back is not what was written")
    if shas["C"] == shas["M"]:
        raise SystemExit("MAKE_T325: the two files are the same")
    for k, p in tmp.items():
        os.link(p, paths[k])
        os.unlink(p)
    shutil.rmtree(bdir)
    rel = (lambda p: str(p.relative_to(DATA)) if DATA in p.parents else str(p))
    rec = dict(task="task325",
               rule=dict(residue=m311.RESIDUE, mod=m311.MOD, keep=list(keep), k=m311.K, mate_cp=m311.MATE_CP,
                         k_drop=int(K_DROP), seed_new=SEED_NEW, buckets=NB,
                         note="C: Task 311's DK remade (sha256 checked). M: C with every row whose drop bit (top bit "
                              "of mix(position_hash ^ k_drop)) is 1 replaced by the next of the new rows (stage 1d, "
                              "score / k by the same rule) in a uniformly random order (bucket shuffle, seed_new)"),
               files={k: dict(file=rel(paths[k]), rows=n_c, sha256=shas[k],
                              **{x: v for x, v in st[k].out().items() if x != "rows"},
                              first_range_rows=st_first[k].n, first_range_var=st_first[k].out()["target_var"])
                      for k in NAMES},
               counts=dict(c_rows=n_c, replaced=n_drop, kept=n_c - n_drop, new_available=n_new,
                           new_unused=n_new - n_drop, scaled_abs_gt_3000_over_k=gt3000),
               source=dict(full=str(full), full_sha256=full_rec["sha256"], full_rows=rows_total, runs=info,
                           relabel_parts=len(parts), t311_dk_sha256=t311_dk_sha, s1c_sha256=S1C_SHA,
                           s1d_parts=len(parts_new), s1d_engine_sha256=ENGINE_SHA,
                           s1d_parts_sha256=hashlib.sha256(json.dumps([s for _, _, s in parts_new]).encode()).hexdigest()),
               seconds=round(time.time() - t0, 1), at=time.strftime("%F %T"))
    t = record.with_suffix(".tmp")
    t.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.link(t, record)
    os.unlink(t)
    log(f"MAKE_T325_DONE rows={n_c} replaced={n_drop} c={shas['C'][:12]} m={shas['M'][:12]}")
    return rec


def build():
    full_rec = json.loads((DATA / m311.FULL_REC).read_text())
    if full_rec.get("file") != "full_thin.bin" or full_rec.get("keep") != [939355, 1000000]:
        raise SystemExit(f"MAKE_T325: {m311.FULL_REC} is not Task 294's record of the thinned file")
    t311 = json.loads((DATA / T311_RECORD).read_text())
    dk_sha = t311["files"]["DK"]["sha256"]
    if dk_sha != "b00a39c3abc738256092dd98064f401b4e7b5c868da45417c413286a50dab426":
        raise SystemExit("MAKE_T325: Task 311's record is not the one in reports/task311_teacher_value.md")
    s1c = json.loads((DATA / "work/new_positions_s1c/final/np_s1c.json").read_text())
    if s1c.get("sha256") != S1C_SHA or s1c.get("rows") != S1D_ROWS:
        raise SystemExit("MAKE_T325: np_s1c.json is not stage 1c's record")
    return build_core(DATA / m311.FULL, full_rec, [(r, DATA / d) for r, d in m311.RUNS], full_rec["keep"],
                      DATA / S1D_DIR, DATA / OUT_DIR, DATA / RECORD, dk_sha, BUCKETS,
                      log=lambda m: print(m, flush=True))


def selftest():
    global NB, BLOCK
    rng = np.random.default_rng(325)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        n_pre, keep = 9000, (7, 10)
        pre = rng.integers(0, 256, size=(n_pre, REC), dtype=np.uint8)
        pre = m311.with_scores(pre, rng.integers(-2900, 2900, n_pre))
        full = pre[m311.third_hash(m311.second_hash(pre)) % np.uint64(keep[1]) < np.uint64(keep[0])]
        n = len(full)
        (d / "full.bin").write_bytes(full.tobytes())
        full_rec = dict(rows=n, sha256=hashlib.sha256(full.tobytes()).hexdigest())
        dl_scores = rng.integers(-32000, 32001, n)
        relab = m311.with_scores(full, dl_scores)
        runs = []
        for run, a, b in (("r1", 0, 3000), ("r2", 3000, n)):
            rd = d / run
            rd.mkdir()
            for k, lo in enumerate(range(a, b, 700)):
                hi = min(lo + 700, b)
                (rd / f"part_{k:04d}.bin").write_bytes(relab[lo:hi].tobytes())
                (rd / f"part_{k:04d}.json").write_text(json.dumps(dict(
                    part=k, src_lo=lo, src_hi=hi, rows=hi - lo, settings_fp="f" + run,
                    sha256=hashlib.sha256(relab[lo:hi].tobytes()).hexdigest())))
            (rd / "run.json").write_text(json.dumps(dict(src_record_sha256=full_rec["sha256"], model_sha256="m",
                                                         code_sha256="c" + run, scale=600.0, fp="f" + run, at="t")))
            runs.append((run, rd))
        sel = (m311.position_hash(full) % np.uint64(8)) == 0
        want_c = m311.with_scores(full[sel], m311.scaled(dl_scores[sel]))
        c_sha = hashlib.sha256(want_c.tobytes()).hexdigest()
        # new rows: 3 parts
        nn_ = 2000
        new = rng.integers(0, 256, size=(nn_, REC), dtype=np.uint8)
        new = m311.with_scores(new, rng.integers(-32000, 32001, nn_))
        sd = d / "s1d"
        sd.mkdir()
        plist = []
        for k, (lo, hi) in enumerate(((0, 700), (700, 1400), (1400, nn_))):
            b = new[lo:hi].tobytes()
            sha = hashlib.sha256(b).hexdigest()
            (sd / f"part_{k:04d}.bin").write_bytes(b)
            (sd / f"part_{k:04d}.s1d.json").write_text(json.dumps(dict(part=k, sha256=sha, engine_sha256="e",
                                                                       outside_score_same=True)))
            plist.append(dict(part=k, rows=hi - lo, sha256=sha))
        (sd / "s1d_done.json").write_text(json.dumps(dict(input_sha256="i", rows=nn_, engine_sha256="e",
                                                          parts_list=plist)))
        kw = dict(rows_total=nn_, input_sha="i", engine_sha="e")
        old = (NB, BLOCK)
        NB, BLOCK = 4, 97
        try:
            quiet = lambda m: None  # noqa: E731
            args = dict(full=d / "full.bin", full_rec=full_rec, runs=runs, keep=keep, s1d_dir=sd, out_dir=d / "out",
                        record=d / "data.json", t311_dk_sha=c_sha, bdir=d / "bk", code_sha={"r1": "cr1", "r2": "cr2"},
                        model_sha="m", s1d_kw=kw, log=quiet, first_range=101)
            rec = build_core(**args)
            c = np.fromfile(d / "out/c.bin", np.uint8).reshape(-1, REC)
            m = np.fromfile(d / "out/m.bin", np.uint8).reshape(-1, REC)
            assert np.array_equal(c, want_c) and len(m) == len(c) == rec["files"]["M"]["rows"] > 100
            dr = drop_bit(c)
            assert 0.3 < dr.mean() < 0.7 and np.array_equal(m[~dr], c[~dr])
            newsc = m311.with_scores(new, m311.scaled(m311.scores(new)))
            keys = {r.tobytes() for r in newsc}
            assert all(r.tobytes() in keys for r in m[dr]) and len({r.tobytes() for r in m[dr]}) == int(dr.sum())
            assert rec["counts"]["replaced"] == int(dr.sum()) and rec["counts"]["new_unused"] == nn_ - int(dr.sum())
            # the order of the new rows is the bucket shuffle's: rebuild it independently
            bsz = np.zeros(NB, np.int64)
            g = np.random.default_rng(SEED_NEW)
            bucket_rows = [[] for _ in range(NB)]
            for lo, hi in ((0, 700), (700, 1400), (1400, nn_)):
                for blo in range(lo, hi, BLOCK):
                    blk = newsc[blo:min(blo + BLOCK, hi)]
                    bb = g.integers(0, NB, size=len(blk))
                    for j in range(NB):
                        bucket_rows[j].extend(blk[bb == j])
            seq = []
            for j in range(NB):
                a = np.array(bucket_rows[j]).reshape(-1, REC)
                seq.extend(a[np.random.default_rng([SEED_NEW, j]).permutation(len(a))])
            assert np.array_equal(m[dr], np.array(seq[:int(dr.sum())]))
            assert not (d / "bk").exists() and not (d / "out/c.part").exists()
            assert rec["files"]["C"]["first_range_rows"] == 101
            # again: refused; a wrong Task 311 sha256: stops; leftovers are removed on a fresh build
            for kw2, word in ((dict(), "exists"), (dict(record=d / "r2.json", out_dir=d / "o2", t311_dk_sha="0" * 64),
                                                  "Task 311's DK")):
                try:
                    build_core(**{**args, **kw2})
                    raise AssertionError("passed")
                except SystemExit as e:
                    assert word in str(e), e
            (d / "o3").mkdir()
            (d / "o3/m.part").write_bytes(b"x")
            r3 = build_core(**{**args, "record": d / "r3.json", "out_dir": d / "o3"})
            assert r3["files"] == {k: {**rec["files"][k], "file": str(d / "o3" / NAMES[k])} for k in NAMES}
            # a bucket changed between writing and reading (one score byte): stops (code r2 mid 3)
            real_new_rows = new_rows

            def bad_new_rows(bdir, sizes, shas):
                f = Path(bdir) / "b000.bin"
                b_ = bytearray(f.read_bytes())
                b_[32] ^= 1
                f.write_bytes(bytes(b_))
                return real_new_rows(bdir, sizes, shas)
            g = globals()
            g["new_rows"] = bad_new_rows
            try:
                build_core(**{**args, "record": d / "r5.json", "out_dir": d / "o5"})
                raise AssertionError("passed a changed bucket")
            except SystemExit as e:
                assert "bucket 0 read back" in str(e), e
            finally:
                g["new_rows"] = real_new_rows
            # a stage-1d part changed after its record: stops
            p = sd / "part_0001.bin"
            good = p.read_bytes()
            p.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
            try:
                build_core(**{**args, "record": d / "r4.json", "out_dir": d / "o4"})
                raise AssertionError("passed a changed part")
            except SystemExit as e:
                assert "sha256" in str(e), e
            p.write_bytes(good)
        finally:
            NB, BLOCK = old
    print("MAKE_T325_SELFTEST ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)
