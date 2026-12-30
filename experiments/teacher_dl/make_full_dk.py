#!/usr/bin/env python3
"""The whole relabelled data as one DK file.

    DK  every row of full_thin.bin (Task 294: the whole public data de-duplicated, |score| > 3000 cut, thinned to
        93.94% of the positions; 3,197,210,834 rows) in its order, with the score replaced by the DL Suisho 15b
        relabel's (work/relabel_dl15b/r1 and r2) divided by 1.75 (make_dk.py's rule: |s| < 30000 -> rint(s / 1.75),
        round half to even; the mate values kept). Task 311's dk.bin is this file's residue-0 rows.

    source scripts/env.sh
    nice -n 19 taskset -c <CPUs> $VENV_PY -I experiments/teacher_dl/make_full_dk.py build <out_dir>   # once (1-2 hours)
    $VENV_PY -I experiments/teacher_dl/make_full_dk.py selftest                                     # made-up data, seconds

The checks are make_t311.py's (this file imports its helpers and copies its build loop without the residue
selection): full_thin.bin read from the start to the end must be full.json's sha256; each relabel part must be its
part_KKKK.json's sha256 and size, made by its run's settings, the parts covering every row once; a part's rows must
equal full_thin.bin's rows but for the two score bytes; every row must pass full.json's keep rule. The output is written
to <out_dir>/dk_full.part, read back against the sha256 of what was written, then named dk_full.bin, and
<out_dir>/dk_full.json is written last (rows, sha256, the sources, the rule, the target win rate's mean and variance of
the file and of its first 15,987,500 rows). An existing dk_full.json stops it; without one, leftovers of a stopped build
are removed and the build starts again. The relabel's .pol files are not read.
"""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_t311 as T  # noqa: E402

np.seterr(over="ignore")
NAME, RECORD = "dk_full.bin", "dk_full.json"


def own_code():
    """sha256 of this file and of make_t311.py (its helpers), read when the build starts (code r2 mid 2)."""
    here = Path(__file__).resolve().parent
    return {n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ("make_full_dk.py", "make_t311.py")}


def build_core(full, full_rec, runs, out_dir, keep, code_sha=T.CODE_SHA, model_sha=T.MODEL_SHA, log=print,
               first_range=T.FIRST_RANGE):
    code = own_code()
    log(f"MAKE_FULL_DK_CODE {json.dumps(code)}")
    full, out_dir = Path(full), Path(out_dir)
    path, tmp_path, record = out_dir / NAME, out_dir / "dk_full.part", out_dir / RECORD
    if record.exists():
        raise SystemExit(f"MAKE_FULL_DK: {record} exists; nothing is overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = open(out_dir / "build.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"MAKE_FULL_DK: another build holds {out_dir / 'build.lock'}; not started")
    if record.exists():
        raise SystemExit(f"MAKE_FULL_DK: {record} exists; nothing is overwritten")
    for p in (path, tmp_path):
        if p.exists():
            log(f"MAKE_FULL_DK_REMOVE_LEFTOVER {p.name} (no {record.name}: an earlier build stopped before its record)")
            p.unlink()
    rows_total = full_rec["rows"]
    if full.stat().st_size != rows_total * T.REC:
        raise SystemExit(f"MAKE_FULL_DK: {full} is not {rows_total} rows")
    info = T.run_info(runs, full_rec["sha256"], code_sha, model_sha)
    parts = T.parts_of(runs, rows_total, {r: v["fp"] for r, v in info.items()})
    keep_t, keep_d = (np.uint64(x) for x in keep)
    h_full, h_out, st, st_first = hashlib.sha256(), hashlib.sha256(), T.Stats(), T.Stats()
    n_out, dl_gt3000, part_sha = 0, 0, []
    t0 = time.time()
    fd = os.open(full, os.O_RDONLY)
    f = open(tmp_path, "xb")
    try:
        for i, (run, k, ppath, rec) in enumerate(parts):
            lo, hi = rec["src_lo"], rec["src_hi"]
            raw = ppath.read_bytes()
            if len(raw) != (hi - lo) * T.REC or hashlib.sha256(raw).hexdigest() != rec["sha256"]:
                raise SystemExit(f"MAKE_FULL_DK: {ppath} is not its record (size or sha256)")
            dl = np.frombuffer(raw, np.uint8).reshape(-1, T.REC)
            src = T.read_rows(fd, lo, hi)
            h_full.update(src.tobytes())
            if not (np.array_equal(dl[:, :32], src[:, :32]) and np.array_equal(dl[:, 34:], src[:, 34:])):
                raise SystemExit(f"MAKE_FULL_DK: {run} part {k} is not full_thin.bin's rows [{lo}, {hi}) but for the score")
            if not np.all(T.third_hash(T.second_hash(src)) % keep_d < keep_t):
                raise SystemExit(f"MAKE_FULL_DK: a row of part {k} fails full.json's keep rule")
            dls = T.scores(dl)
            dk = T.with_scores(src, T.scaled(dls))
            b = dk.tobytes()
            f.write(b)
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            h_out.update(b)
            st.add(T.scores(dk))
            room = first_range - st_first.n
            if room > 0:
                st_first.add(T.scores(dk[:room]))
            n_out += len(dk)
            dl_gt3000 += int(np.sum(np.abs(dls.astype(np.int32)) > 3000))
            part_sha.append([run, k, rec["sha256"]])
            if i % 40 == 0:
                log(f"MAKE_FULL_DK_PROGRESS {i + 1}/{len(parts)} parts rows_out={n_out} {time.time() - t0:.0f}s")
        f.flush()
        os.fsync(f.fileno())
    finally:
        os.close(fd)
        f.close()
    if h_full.hexdigest() != full_rec["sha256"]:
        raise SystemExit("MAKE_FULL_DK: full_thin.bin read is not full.json's sha256")
    if n_out != rows_total:
        raise SystemExit(f"MAKE_FULL_DK: wrote {n_out} rows, not {rows_total}")
    sha = h_out.hexdigest()
    if tmp_path.stat().st_size != n_out * T.REC or T.sha_file(tmp_path) != sha:
        raise SystemExit(f"MAKE_FULL_DK: {tmp_path} read back is not what was written")
    os.link(tmp_path, path)
    os.unlink(tmp_path)
    rec = dict(task="net_shape stage 5", rule=dict(k=T.K, mate_cp=T.MATE_CP, keep=list(keep),
                                                   note="every row of full_thin.bin in its order with the DL Suisho 15b "
                                                        "relabel's score, |s| < mate_cp -> rint(s / k)"),
               file=dict(file=str(path), rows=n_out, sha256=sha,
                         **{x: v for x, v in st.out().items() if x != "rows"},
                         first_range_rows=st_first.n, first_range_var=st_first.out()["target_var"]),
               source=dict(full=str(full), full_sha256=full_rec["sha256"], full_rows=rows_total, runs=info,
                           parts=len(parts), parts_sha256=hashlib.sha256(json.dumps(part_sha).encode()).hexdigest()),
               code=code, dl_raw_abs_gt3000=dl_gt3000, seconds=round(time.time() - t0, 1), at=time.strftime("%F %T"))
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.link(tmp, record)
    os.unlink(tmp)
    log(f"MAKE_FULL_DK_DONE rows={n_out} sha256={sha} dl_raw_gt3000={dl_gt3000}")
    return rec


def build(out_dir):
    full_rec = json.loads((T.DATA / T.FULL_REC).read_text())
    if full_rec.get("file") != "full_thin.bin" or full_rec.get("keep") != [939355, 1000000]:
        raise SystemExit(f"MAKE_FULL_DK: {T.FULL_REC} is not Task 294's record of the thinned file")
    return build_core(T.DATA / T.FULL, full_rec, [(r, T.DATA / d) for r, d in T.RUNS], out_dir, full_rec["keep"],
                      log=lambda m: print(m, flush=True))


def selftest():
    rng = np.random.default_rng(5)
    quiet = lambda m: None  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        keep = (7, 10)
        pre = rng.integers(0, 256, size=(9000, T.REC), dtype=np.uint8)
        pre = T.with_scores(pre, rng.integers(-2900, 2900, 9000))
        full = pre[T.third_hash(T.second_hash(pre)) % np.uint64(keep[1]) < np.uint64(keep[0])]
        n = len(full)
        (d / "full.bin").write_bytes(full.tobytes())
        full_rec = dict(rows=n, sha256=hashlib.sha256(full.tobytes()).hexdigest())
        dl_scores = rng.integers(-32000, 32001, n)
        dl_scores[:5] = [32000, -32000, 29999, -30000, 7]
        relab = T.with_scores(full, dl_scores)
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
                                                         code_sha256="c" + run, scale=T.SCALE, fp="f" + run, at="t")))
            runs.append((run, rd))
        cs = {"r1": "cr1", "r2": "cr2"}
        rec = build_core(d / "full.bin", full_rec, runs, d / "out", keep, cs, "m", quiet, first_range=101)
        got = np.fromfile(d / "out" / NAME, np.uint8).reshape(-1, T.REC)
        assert got.shape == full.shape and rec["file"]["rows"] == n
        assert np.array_equal(got[:, :32], full[:, :32]) and np.array_equal(got[:, 34:], full[:, 34:])
        assert np.array_equal(T.scores(got), T.scaled(dl_scores))
        assert T.scores(got)[:5].tolist() == [32000, -32000, 17142, -30000, 4]
        assert rec["file"]["sha256"] == hashlib.sha256(got.tobytes()).hexdigest()
        q = 1 / (1 + np.exp(-T.scores(got[:101]).astype(np.float64) / T.SCALE))
        assert rec["file"]["first_range_rows"] == 101 and abs(rec["file"]["first_range_var"] - q.var()) < 1e-12
        assert rec["dl_raw_abs_gt3000"] == int(np.sum(np.abs(dl_scores) > 3000))
        assert not (d / "out/dk_full.part").exists() and rec["code"] == own_code()

        def fails(why, **kw):
            args = dict(full=d / "full.bin", full_rec=full_rec, runs=runs, out_dir=d / f"o_{why}", keep=keep,
                        code_sha=cs, model_sha="m", log=quiet)
            args.update(kw)
            try:
                build_core(**args)
            except SystemExit as e:
                assert "MAKE_FULL_DK" in str(e) or "MAKE_T311" in str(e), e
                return str(e)
            raise AssertionError(f"build passed: {why}")
        assert "exists" in fails("again", out_dir=d / "out")
        assert "keep rule" in fails("keep", keep=(3, 10))
        assert "run.json" in fails("model", model_sha="other")
        other = full.copy()
        other[3, 32] ^= 1
        (d / "other.bin").write_bytes(other.tobytes())
        assert "full.json's sha256" in fails("fullsha", full=d / "other.bin")
        p = d / "r2/part_0001.bin"
        good = p.read_bytes()
        bad = bytearray(good)
        bad[0] ^= 1
        p.write_bytes(bytes(bad))
        assert "not its record" in fails("tamper")
        j = d / "r2/part_0001.json"
        jr = json.loads(j.read_text())
        j.write_text(json.dumps({**jr, "sha256": hashlib.sha256(bytes(bad)).hexdigest()}))
        assert "but for the score" in fails("otherbytes")
        p.write_bytes(good)
        j.write_text(json.dumps(jr))
        (d / "o_left").mkdir()
        (d / "o_left/dk_full.part").write_bytes(b"left")
        got2 = build_core(d / "full.bin", full_rec, runs, d / "o_left", keep, cs, "m", quiet, first_range=101)
        assert got2["file"]["sha256"] == rec["file"]["sha256"]
    print("MAKE_FULL_DK_SELFTEST ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build" and len(sys.argv) == 3:
        build(Path(sys.argv[2]))
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)
