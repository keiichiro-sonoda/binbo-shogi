#!/usr/bin/env python3
"""Task 311: the two files of the comparison (reports/task311_teacher_value.md), the same rows in the same order with
only the score differing:

    S5  the rows of full_thin.bin (Task 294: the whole public data de-duplicated, |score| > 3000 cut, thinned to 93.94%
        of the positions) whose position hash is 0 modulo 8 (the small frame of Tasks 290-295), as they are (Suisho 5's
        depth-9 values, the mean over each position's copies)
    DK  the same rows from the DL Suisho 15b relabel (work/relabel_dl15b/r1 and r2: full_thin.bin's rows with the score
        replaced by round(600 x DL Suisho 15b's value logit)), the score divided by 1.75 (make_dk.py's rule: |s| < 30000
        -> rint(s / 1.75), round half to even; the mate values kept)

    source scripts/env.sh
    nice -n 19 taskset -c <CPUs> $VENV_PY -I experiments/teacher_dl/make_t311.py build   # once (about an hour)
    $VENV_PY -I experiments/teacher_dl/make_t311.py selftest                            # made-up data, seconds

build reads full_thin.bin from the start to the end (its sha256 must be full.json's) and, part by part, the relabel's
part_KKKK.bin (its sha256 must be its part_KKKK.json's, which must cover exactly that range of full_thin.bin; r1 and r2
together cover every row once). A part's rows must equal full_thin.bin's rows but for the two score bytes. The kept
rows (residue 0) are written to work/task311/data/s5.bin and dk.bin (.part first, renamed when both are complete and
read back), and work/task311/data.json last: the files' rows and sha256, the sources (full_thin.bin's sha256, the two
relabel runs' model / code sha256 and the per-part sha256 checked), the rule, and the target win rate's mean and
variance of each file and of its first 15,987,500 rows (the runner's loss guard is 0.8 x the latter). Every kept row must also pass full.json's
keep rule (its third hash below T modulo D), which is how full_thin.bin was thinned. The relabel's .pol files are not
read. An existing data.json stops it; without one, leftover outputs of a stopped build (.part or named files) are removed
and the build starts again from the beginning.
"""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

np.seterr(over="ignore")   # the hashes wrap around 2^64 on purpose

# ---- copies of the hashes and the scale rule this file needs, byte for byte the definitions in
# experiments/dedup/count_dups.py (REC, mix, position_hash), make_slice.py (MOD, second_hash), make_full.py
# (third_hash) and experiments/teacher_dl/make_dk.py (K, MATE_CP, scaled); selftest compares them with the originals
# when those files are there.
REC = 40
MOD = 8
HK = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB),
      np.uint64(0xD6E8FEB86659FD93))
K2 = (np.uint64(0xC2B2AE3D27D4EB4F), np.uint64(0x165667B19E3779F9), np.uint64(0x27D4EB2F165667C5),
      np.uint64(0x85EBCA77C2B2AE63))
K3 = np.uint64(0x2545F4914F6CDD1D)
K = 1.75          # the score scale of Task 295's DK (tanuki-'s FV_SCALE 28 / 16)
MATE_CP = 30000   # |score| at or above this is a mate value and is kept


def mix(x):
    x = (x ^ (x >> np.uint64(30))) * HK[1]
    x = (x ^ (x >> np.uint64(27))) * HK[2]
    return x ^ (x >> np.uint64(31))


def position_hash(rec):
    """64-bit hash of bytes 0-31 of each record (rec: uint8, shape [n, 40])."""
    w = np.ascontiguousarray(rec[:, :32]).view("<u8")
    h = mix(w[:, 0] + HK[0])
    for i in (1, 2, 3):
        h = mix((h ^ w[:, i]) + HK[i] * np.uint64(i + 1))
    return h


def second_hash(rec):
    w = np.ascontiguousarray(rec[:, :32]).view("<u8")
    h = mix(w[:, 3] ^ K2[0])
    for i in (2, 1, 0):
        h = mix((h + w[:, i]) ^ K2[3 - i])
    return h


def third_hash(h2):
    return mix(h2 ^ K3)


def scaled(score, k=K, mate=MATE_CP):
    """int16 scores -> int16 scores divided by k (rint), the mate values kept."""
    s = score.astype(np.int64)
    out = np.where(np.abs(s) >= mate, s, np.rint(s / k).astype(np.int64))
    return out.astype("<i2")


def same_as_originals():
    """The copies against the original files (in the private repository; skipped where they are not)."""
    root = Path(__file__).resolve().parents[2]
    if not (root / "experiments/dedup/make_full.py").exists() or not (root / "experiments/teacher_dl/make_dk.py").exists():
        return False
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from experiments.dedup.count_dups import REC as R0, position_hash as ph0
    from experiments.dedup.make_slice import MOD as M0, second_hash as sh0
    from experiments.dedup.make_full import third_hash as th0
    import make_dk
    rec = np.random.default_rng(7).integers(0, 256, size=(5000, REC), dtype=np.uint8)
    sc = np.random.default_rng(8).integers(-32000, 32001, 5000)
    with np.errstate(over="ignore"):
        assert (R0, M0, make_dk.K, make_dk.MATE_CP) == (REC, MOD, K, MATE_CP)
        assert np.array_equal(ph0(rec), position_hash(rec)) and np.array_equal(sh0(rec), second_hash(rec))
        assert np.array_equal(th0(sh0(rec)), third_hash(second_hash(rec)))
        assert np.array_equal(make_dk.scaled(sc), scaled(sc))
    return True

DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
FULL_DIR = "work/task294/thin-both"
FULL, FULL_REC = f"{FULL_DIR}/full_thin.bin", f"{FULL_DIR}/full.json"
RUNS = (("r1", "work/relabel_dl15b/r1"), ("r2", "work/relabel_dl15b/r2"))
OUT_DIR, RECORD = "work/task311/data", "work/task311/data.json"
NAMES = {"S5": "s5.bin", "DK": "dk.bin"}
RESIDUE = 0
FIRST_RANGE = 15_987_500   # the trainer's first range (the runner's RANGE): its target variance bounds the loss guard
SCALE = 600.0
# the relabel tool's two versions (r2 added only --start; reports/task311_teacher_value.md section 1.2)
CODE_SHA = {"r1": "2e277dbb512ae1e199596495972e76d540a57d9090cbb75fd8f61c68a73a76fd",
            "r2": "a6a8e6b8c080d5d4edac8252c05a85b4eb59e68d40642f5e5f4d41b0603f6653"}
MODEL_SHA = "4c9e656f01b3ec692478965ee222a2116b73310368ed5aa499f1be1451484c0d"


def sha_file(path, block=1 << 26):
    h, fd, pos = hashlib.sha256(), os.open(path, os.O_RDONLY), 0
    try:
        while True:
            buf = os.pread(fd, block, pos)
            if not buf:
                break
            h.update(buf)
            os.posix_fadvise(fd, pos, len(buf), os.POSIX_FADV_DONTNEED)
            pos += len(buf)
    finally:
        os.close(fd)
    return h.hexdigest()


def read_rows(fd, lo, hi):
    n = (hi - lo) * REC
    buf = os.pread(fd, n, lo * REC)
    if len(buf) != n:
        raise SystemExit(f"MAKE_T311: short read at row {lo}")
    os.posix_fadvise(fd, lo * REC, n, os.POSIX_FADV_DONTNEED)
    return np.frombuffer(buf, np.uint8).reshape(-1, REC)


def scores(rec):
    return np.ascontiguousarray(rec[:, 32:34]).view("<i2").ravel()


def with_scores(rec, s):
    out = rec.copy()
    out[:, 32:34] = s.astype("<i2").view(np.uint8).reshape(-1, 2)
    return out


def parts_of(runs, rows_total, fps):
    """Every relabel part as (run, k, bin path, its record), checked to cover [0, rows_total) once, in order, each
    part's record made by its run's settings (its settings_fp is the run.json's fp; code r1 mid 3)."""
    out = []
    for run, d in runs:
        d = Path(d)
        for j in sorted(d.glob("part_*.json")):
            rec = json.loads(j.read_text())
            k = int(j.stem.split("_")[1])
            if rec["part"] != k or rec["rows"] != rec["src_hi"] - rec["src_lo"]:
                raise SystemExit(f"MAKE_T311: {j} is not part {k}'s record")
            if rec.get("settings_fp") != fps[run]:
                raise SystemExit(f"MAKE_T311: {j} was not made by {run}'s settings ({rec.get('settings_fp')} != {fps[run]})")
            out.append((run, k, d / f"part_{k:04d}.bin", rec))
    out.sort(key=lambda x: x[3]["src_lo"])
    pos = 0
    for run, k, _, rec in out:
        if rec["src_lo"] != pos:
            raise SystemExit(f"MAKE_T311: the parts do not cover the rows once: {run} part {k} starts at "
                             f"{rec['src_lo']}, expected {pos}")
        pos = rec["src_hi"]
    if pos != rows_total:
        raise SystemExit(f"MAKE_T311: the parts end at row {pos}, not {rows_total}")
    return out


def run_info(runs, full_sha, code_sha=CODE_SHA, model_sha=MODEL_SHA):
    """The relabel runs are of this full_thin.bin, with the one model and the recorded tool versions."""
    info = {}
    for run, d in runs:
        r = json.loads((Path(d) / "run.json").read_text())
        if (r.get("src_record_sha256") != full_sha or r.get("model_sha256") != model_sha
                or r.get("code_sha256") != code_sha[run] or r.get("scale") != SCALE):
            raise SystemExit(f"MAKE_T311: {d}/run.json is not the recorded relabel run of this file")
        info[run] = {k: r[k] for k in ("model_sha256", "code_sha256", "fp", "at")}
    return info


class Stats:
    """Count, mean and variance of the target win rate sigmoid(score / 600) (mates as they are), exact sums."""
    def __init__(self):
        self.n, self.s, self.ss = 0, 0.0, 0.0

    def add(self, sc):
        p = 1.0 / (1.0 + np.exp(-sc.astype(np.float64) / SCALE))
        self.n += len(p)
        self.s += float(p.sum())
        self.ss += float((p * p).sum())

    def out(self):
        m = self.s / self.n
        return dict(rows=self.n, target_mean=m, target_var=self.ss / self.n - m * m)


def build_core(full, full_rec, runs, out_dir, record, keep, code_sha=CODE_SHA, model_sha=MODEL_SHA, log=print,
               first_range=FIRST_RANGE):
    full, out_dir, record = Path(full), Path(out_dir), Path(record)
    if record.exists():
        raise SystemExit(f"MAKE_T311: {record} exists; nothing is overwritten")
    paths = {k: out_dir / n for k, n in NAMES.items()}
    parts_tmp = {k: p.with_suffix(".part") for k, p in paths.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = open(out_dir / "build.lock", "a")       # one build at a time (code r2 mid 3); released if the process dies
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"MAKE_T311: another build holds {out_dir / 'build.lock'}; not started")
    if record.exists():            # again under the lock: a build that finished meanwhile is not undone (code r3 mid 1)
        raise SystemExit(f"MAKE_T311: {record} exists; nothing is overwritten")
    left = [p for p in [*paths.values(), *parts_tmp.values()] if p.exists()]
    for p in left:            # no record: a stopped earlier build; its files are remade from the start (code r1 mid 4)
        log(f"MAKE_T311_REMOVE_LEFTOVER {p.name} (no {record.name}: an earlier build stopped before its record)")
        p.unlink()
    rows_total = full_rec["rows"]
    if full.stat().st_size != rows_total * REC:
        raise SystemExit(f"MAKE_T311: {full} is not {rows_total} rows")
    info = run_info(runs, full_rec["sha256"], code_sha, model_sha)
    parts = parts_of(runs, rows_total, {r: v["fp"] for r, v in info.items()})
    keep_t, keep_d = (np.uint64(x) for x in keep)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_full = hashlib.sha256()
    h_out = {k: hashlib.sha256() for k in NAMES}
    st = {k: Stats() for k in NAMES}
    st_first = {k: Stats() for k in NAMES}
    n_out, dl_gt3000, part_sha = 0, 0, []
    t0 = time.time()
    fd = os.open(full, os.O_RDONLY)
    files = {k: open(p, "xb") for k, p in parts_tmp.items()}
    try:
        for i, (run, k, path, rec) in enumerate(parts):
            lo, hi = rec["src_lo"], rec["src_hi"]
            raw = path.read_bytes()
            if len(raw) != (hi - lo) * REC or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
                raise SystemExit(f"MAKE_T311: {path} is not its record (size or sha256)")
            dl = np.frombuffer(raw, np.uint8).reshape(-1, REC)
            src = read_rows(fd, lo, hi)
            h_full.update(src.tobytes())
            if not (np.array_equal(dl[:, :32], src[:, :32]) and np.array_equal(dl[:, 34:], src[:, 34:])):
                raise SystemExit(f"MAKE_T311: {run} part {k} is not full_thin.bin's rows [{lo}, {hi}) but for the score")
            sel = (position_hash(src) % np.uint64(MOD)) == np.uint64(RESIDUE)
            s5 = src[sel]
            if not np.all(third_hash(second_hash(s5)) % keep_d < keep_t):
                raise SystemExit(f"MAKE_T311: a kept row of part {k} fails full.json's keep rule")
            dls = scores(dl[sel])
            dk = with_scores(s5, scaled(dls))
            for name, arr in (("S5", s5), ("DK", dk)):
                b = arr.tobytes()
                files[name].write(b)
                h_out[name].update(b)
                st[name].add(scores(arr))
                room = first_range - st_first[name].n
                if room > 0:
                    st_first[name].add(scores(arr[:room]))
            n_out += len(s5)
            dl_gt3000 += int(np.sum(np.abs(dls.astype(np.int32)) > 3000))
            part_sha.append([run, k, rec["sha256"]])
            if i % 40 == 0:
                log(f"MAKE_T311_PROGRESS {i + 1}/{len(parts)} parts rows_out={n_out} {time.time() - t0:.0f}s")
        for f in files.values():
            f.flush()
            os.fsync(f.fileno())
    finally:
        os.close(fd)
        for f in files.values():
            f.close()
    if h_full.hexdigest() != full_rec["sha256"]:
        raise SystemExit("MAKE_T311: full_thin.bin read is not full.json's sha256")
    shas = {k: h.hexdigest() for k, h in h_out.items()}
    for k, p in parts_tmp.items():                       # read back what was written
        if p.stat().st_size != n_out * REC or sha_file(p) != shas[k]:
            raise SystemExit(f"MAKE_T311: {p} read back is not what was written")
    if shas["S5"] == shas["DK"]:
        raise SystemExit("MAKE_T311: the two files are the same")
    for k, p in parts_tmp.items():
        os.link(p, paths[k])
        os.unlink(p)
    rec = dict(task="task311", rule=dict(residue=RESIDUE, mod=MOD, keep=list(keep), k=K, mate_cp=MATE_CP,
                                         note="S5: full_thin.bin's residue-0 rows as they are; DK: the same rows with "
                                              "the DL Suisho 15b relabel's score, |s| < mate_cp -> rint(s / k)"),
               files={k: dict(file=str(paths[k].relative_to(DATA)) if DATA in paths[k].parents else str(paths[k]),
                              rows=n_out, sha256=shas[k], **{x: v for x, v in st[k].out().items() if x != "rows"},
                              first_range_rows=st_first[k].n, first_range_var=st_first[k].out()["target_var"])
                      for k in NAMES},
               source=dict(full=str(full), full_sha256=full_rec["sha256"], full_rows=rows_total, runs=info,
                           parts=len(parts), parts_sha256=hashlib.sha256(json.dumps(part_sha).encode()).hexdigest()),
               dl_raw_abs_gt3000=dl_gt3000, seconds=round(time.time() - t0, 1), at=time.strftime("%F %T"))
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.link(tmp, record)
    os.unlink(tmp)
    log(f"MAKE_T311_DONE rows={n_out} s5={shas['S5'][:12]} dk={shas['DK'][:12]} dl_raw_gt3000={dl_gt3000}")
    return rec


def build():
    full_rec = json.loads((DATA / FULL_REC).read_text())
    if full_rec.get("file") != "full_thin.bin" or full_rec.get("keep") != [939355, 1000000]:
        raise SystemExit(f"MAKE_T311: {FULL_REC} is not Task 294's record of the thinned file")
    return build_core(DATA / FULL, full_rec, [(r, DATA / d) for r, d in RUNS], DATA / OUT_DIR, DATA / RECORD,
                      full_rec["keep"], log=lambda m: print(m, flush=True))


def selftest():
    rng = np.random.default_rng(311)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        n_pre, keep = 9000, (7, 10)
        pre = rng.integers(0, 256, size=(n_pre, REC), dtype=np.uint8)
        pre = with_scores(pre, rng.integers(-2900, 2900, n_pre))
        full = pre[third_hash(second_hash(pre)) % np.uint64(keep[1]) < np.uint64(keep[0])]
        n = len(full)
        (d / "full.bin").write_bytes(full.tobytes())
        full_rec = dict(rows=n, sha256=hashlib.sha256(full.tobytes()).hexdigest())
        dl_scores = rng.integers(-32000, 32001, n)
        dl_scores[:5] = [32000, -32000, 29999, -30000, 7]
        relab = with_scores(full, dl_scores)
        cut, part = 3000, 700
        runs = []
        for run, a, b in (("r1", 0, cut), ("r2", cut, n)):
            rd = d / run
            rd.mkdir()
            for k, lo in enumerate(range(a, b, part)):
                hi = min(lo + part, b)
                (rd / f"part_{k:04d}.bin").write_bytes(relab[lo:hi].tobytes())
                (rd / f"part_{k:04d}.json").write_text(json.dumps(dict(
                    part=k, src_lo=lo, src_hi=hi, rows=hi - lo, settings_fp="f" + run,
                    sha256=hashlib.sha256(relab[lo:hi].tobytes()).hexdigest())))
                (rd / f"part_{k:04d}.pol").write_bytes(b"not read")
            (rd / "run.json").write_text(json.dumps(dict(src_record_sha256=full_rec["sha256"], model_sha256="m",
                                                         code_sha256="c" + run, scale=SCALE, fp="f" + run, at="t")))
            runs.append((run, rd))
        cs = {"r1": "cr1", "r2": "cr2"}
        quiet = lambda m: None  # noqa: E731
        rec = build_core(d / "full.bin", full_rec, runs, d / "out", d / "data.json", keep, cs, "m", quiet)
        sel = (position_hash(full) % np.uint64(MOD)) == 0
        want_s5 = full[sel]
        got_s5 = np.fromfile(d / "out/s5.bin", np.uint8).reshape(-1, REC)
        got_dk = np.fromfile(d / "out/dk.bin", np.uint8).reshape(-1, REC)
        assert np.array_equal(got_s5, want_s5) and rec["files"]["S5"]["rows"] == len(want_s5) > 100
        assert np.array_equal(got_dk[:, :32], want_s5[:, :32]) and np.array_equal(got_dk[:, 34:], want_s5[:, 34:])
        want_dk = scaled(dl_scores[sel])
        assert np.array_equal(scores(got_dk), want_dk)
        mate = np.abs(dl_scores[sel]) >= 30000
        assert mate.any() and np.array_equal(scores(got_dk)[mate], dl_scores[sel][mate])
        assert np.all(np.abs(scores(got_dk)[np.abs(dl_scores[sel]) < 30000]) <= 17143)
        assert scaled(np.array([7, 2, -2, 3, 29999, 30000, -32000]))[:].tolist() == [4, 1, -1, 2, 17142, 30000, -32000]
        assert rec["dl_raw_abs_gt3000"] == int(np.sum(np.abs(dl_scores[sel]) > 3000))
        assert rec["files"]["S5"]["sha256"] == hashlib.sha256(want_s5.tobytes()).hexdigest()
        assert 0 < rec["files"]["DK"]["target_var"] and 0 < rec["files"]["S5"]["target_var"] < 0.25
        fr = rec["files"]["S5"]["first_range_rows"]
        assert fr == min(FIRST_RANGE, len(want_s5))
        p_ = 1 / (1 + np.exp(-scores(want_s5[:fr]).astype(np.float64) / SCALE))
        assert abs(rec["files"]["S5"]["first_range_var"] - p_.var()) < 1e-12
        # a first range shorter than the data and ending inside a part (code r3 low 1): its own variance, not the whole's
        r_short = build_core(d / "full.bin", full_rec, runs, d / "o_short", d / "r_short.json", keep, cs, "m", quiet,
                             first_range=101)
        for k, rows_ in (("S5", want_s5), ("DK", with_scores(want_s5, want_dk))):
            q_ = 1 / (1 + np.exp(-scores(rows_[:101]).astype(np.float64) / SCALE))
            assert r_short["files"][k]["first_range_rows"] == 101 and abs(r_short["files"][k]["first_range_var"] - q_.var()) < 1e-12
            assert abs(r_short["files"][k]["first_range_var"] - r_short["files"][k]["target_var"]) > 1e-6
        assert json.loads((d / "data.json").read_text()) == rec

        def fails(why, **kw):
            args = dict(full=d / "full.bin", full_rec=full_rec, runs=runs, out_dir=d / f"o_{why}",
                        record=d / f"r_{why}.json", keep=keep, code_sha=cs, model_sha="m", log=quiet)
            args.update(kw)
            try:
                build_core(**args)
            except SystemExit as e:
                assert "MAKE_T311" in str(e), e
                return str(e)
            raise AssertionError(f"build passed: {why}")
        assert "exists" in fails("again", out_dir=d / "out", record=d / "data.json")
        import fcntl                                   # a second build while one holds the lock is refused
        (d / "o_lock").mkdir()
        held = open(d / "o_lock/build.lock", "a")
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert "another build" in fails("lock", out_dir=d / "o_lock")
        held.close()
        # a part made by other settings (its settings_fp) is refused
        j0 = d / "r1/part_0000.json"
        j0r = json.loads(j0.read_text())
        j0.write_text(json.dumps({**j0r, "settings_fp": "other"}))
        assert "settings" in fails("fp")
        j0.write_text(json.dumps(j0r))
        # a build stopped after the outputs were named but before the record: the next build removes them and remakes
        (d / "o_left").mkdir()
        for n in ("s5.bin", "dk.part"):
            (d / "o_left" / n).write_bytes(b"left")
        got = build_core(d / "full.bin", full_rec, runs, d / "o_left", d / "r_left.json", keep, cs, "m", quiet)
        assert got["files"]["S5"]["sha256"] == rec["files"]["S5"]["sha256"] and not (d / "o_left/dk.part").exists()
        assert "run.json" in fails("fullrec", full_rec={**full_rec, "sha256": "0" * 64})
        other = full.copy()                                   # full_thin.bin with a score changed: only its sha256 shows it
        other[3, 32] ^= 1
        (d / "other.bin").write_bytes(other.tobytes())
        assert "full.json's sha256" in fails("fullsha", full=d / "other.bin")
        assert "run.json" in fails("model", model_sha="other")
        assert "run.json" in fails("code", code_sha={"r1": "cr1", "r2": "x"})
        assert "keep rule" in fails("keep", keep=(3, 10))
        # a part changed after its record, a part not covering its range, a part's other bytes changed
        p = d / "r2/part_0001.bin"
        good = p.read_bytes()
        p.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        assert "not its record" in fails("tamper")
        bad = bytearray(good)
        bad[0] ^= 1
        p.write_bytes(bytes(bad))
        j = d / "r2/part_0001.json"
        jr = json.loads(j.read_text())
        j.write_text(json.dumps({**jr, "sha256": hashlib.sha256(bytes(bad)).hexdigest()}))
        assert "but for the score" in fails("otherbytes")
        p.write_bytes(good)
        j.write_text(json.dumps(jr))
        q = d / "r1/part_0002.json"
        qr = json.loads(q.read_text())
        q.unlink()
        assert "cover the rows once" in fails("gap")
        q.write_text(json.dumps(qr))
        assert build_core(d / "full.bin", full_rec, runs, d / "out2", d / "data2.json", keep, cs, "m", quiet)["files"] \
            == rec["files"] | {k: {**rec["files"][k], "file": str(d / "out2" / NAMES[k])} for k in NAMES}
    print(f"MAKE_T311_SELFTEST ok (copies checked against the originals: {same_as_originals()})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)
