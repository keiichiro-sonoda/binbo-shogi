#!/usr/bin/env python3
"""Stage 1d's description (docs/new_positions_plan_2026-12-10.md section 10.6, item 4): the distribution of the DL
Suisho 15b values (round(600 x logit), not divided by 1.75) of the new rows (work/new_positions_s1d/part_*.bin) next to
the current 3,197,210,834 rows' DL values (work/relabel_dl15b/r1 and r2 part_*.bin), and, for the new rows, against the
depth-9 values they came with (work/new_positions_s1c/final/np_s1c.bin, the same rows in the same order).

    source scripts/env.sh
    nice -n 19 ionice -c3 taskset -c 16-27 $VENV_PY -I experiments/new_positions/s1d_value_dist.py run <out.json>
    $VENV_PY -I experiments/new_positions/s1d_value_dist.py selftest

PackedSfenValue (40 bytes): sfen 0-31, score int16 32-33, move 34-35, gamePly uint16 36-37, game_result int8 38.
Reads only; writes <out.json> once (refuses to overwrite). No verdict depends on it (a description).
"""
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REC = 40
DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
NEW_DIR = DATA / "work/new_positions_s1d"
OLD_DIRS = (DATA / "work/relabel_dl15b/r1", DATA / "work/relabel_dl15b/r2")
NEW_SRC = DATA / "work/new_positions_s1c/final/np_s1c.bin"
LINES = (1000, 3000, 30000)
BLOCK = 2_000_000


def zero():
    return dict(rows=0, sum=0, sum_abs=0, sum_sq=0, zero=0, **{f"abs_gt{t}": 0 for t in LINES[:2]},
                abs_ge30000=0, res_pos=0, res_neg=0, res_zero=0, dec=0, dec_agree=0, dec_gt3000=0,
                dec_gt3000_agree=0, ply_sum=0, src_rows=0, src_sign_agree=0, src_nonzero_both=0,
                src_abs_diff_sum=0, src_abs_gt3000=0)


def add(acc, rec, src=None):
    s = np.ascontiguousarray(rec[:, 32:34]).view("<i2").ravel().astype(np.int64)
    r = rec[:, 38].view(np.int8).astype(np.int64)
    ply = np.ascontiguousarray(rec[:, 36:38]).view("<u2").ravel().astype(np.int64)
    a = np.abs(s)
    acc["rows"] += len(s)
    acc["sum"] += int(s.sum())
    acc["sum_abs"] += int(a.sum())
    acc["sum_sq"] += int((s * s).sum())
    acc["zero"] += int((s == 0).sum())
    for t in LINES[:2]:
        acc[f"abs_gt{t}"] += int((a > t).sum())
    acc["abs_ge30000"] += int((a >= 30000).sum())
    acc["res_pos"] += int((r > 0).sum())
    acc["res_neg"] += int((r < 0).sum())
    acc["res_zero"] += int((r == 0).sum())
    dec = (r != 0) & (s != 0)
    agree = dec & (np.sign(s) == np.sign(r))
    acc["dec"] += int(dec.sum())
    acc["dec_agree"] += int(agree.sum())
    acc["dec_gt3000"] += int((dec & (a > 3000)).sum())
    acc["dec_gt3000_agree"] += int((agree & (a > 3000)).sum())
    acc["ply_sum"] += int(ply.sum())
    if src is not None:
        if not (np.array_equal(src[:, :32], rec[:, :32]) and np.array_equal(src[:, 34:], rec[:, 34:])):
            raise SystemExit("S1D_DIST: a new row is not its source row but for the score")
        o = np.ascontiguousarray(src[:, 32:34]).view("<i2").ravel().astype(np.int64)
        both = (o != 0) & (s != 0)
        acc["src_rows"] += len(o)
        acc["src_nonzero_both"] += int(both.sum())
        acc["src_sign_agree"] += int((both & (np.sign(o) == np.sign(s))).sum())
        acc["src_abs_diff_sum"] += int(np.abs(np.where(np.abs(s) < 30000, np.rint(s / 1.75), s) - o).sum())
        acc["src_abs_gt3000"] += int((np.abs(o) > 3000).sum())
    return acc


def one_file(job):
    path, src_path, src_lo = job
    acc = zero()
    n = os.path.getsize(path) // REC
    if os.path.getsize(path) != n * REC:
        raise SystemExit(f"S1D_DIST: {path} is not whole rows")
    with open(path, "rb") as f, (open(src_path, "rb") if src_path else open(os.devnull, "rb")) as g:
        for lo in range(0, n, BLOCK):
            k = min(BLOCK, n - lo)
            rec = np.frombuffer(f.read(k * REC), np.uint8).reshape(-1, REC)
            src = None
            if src_path:
                g.seek((src_lo + lo) * REC)
                src = np.frombuffer(g.read(k * REC), np.uint8).reshape(-1, REC)
            add(acc, rec, src)
    return acc


def merge(accs):
    out = zero()
    for a in accs:
        for k in out:
            out[k] += a[k]
    return out


def summary(acc):
    n = acc["rows"]
    mean = acc["sum"] / n
    out = dict(rows=n, mean=round(mean, 3), mean_abs=round(acc["sum_abs"] / n, 3),
               sd=round((acc["sum_sq"] / n - mean * mean) ** 0.5, 3), zero_frac=round(acc["zero"] / n, 6),
               abs_gt1000_frac=round(acc["abs_gt1000"] / n, 6), abs_gt3000_frac=round(acc["abs_gt3000"] / n, 6),
               abs_ge30000_frac=round(acc["abs_ge30000"] / n, 6),
               result_win_frac=round(acc["res_pos"] / n, 6), result_loss_frac=round(acc["res_neg"] / n, 6),
               result_draw_frac=round(acc["res_zero"] / n, 6),
               sign_agree_with_result=round(acc["dec_agree"] / max(acc["dec"], 1), 6),
               sign_agree_with_result_abs_gt3000=round(acc["dec_gt3000_agree"] / max(acc["dec_gt3000"], 1), 6),
               ply_mean=round(acc["ply_sum"] / n, 3), counts=acc)
    if acc["src_rows"]:
        out.update(src_sign_agree=round(acc["src_sign_agree"] / max(acc["src_nonzero_both"], 1), 6),
                   src_mean_abs_diff_dl_over_1_75=round(acc["src_abs_diff_sum"] / acc["src_rows"], 3),
                   src_abs_gt3000_frac=round(acc["src_abs_gt3000"] / acc["src_rows"], 6))
    return out


def jobs_new():
    parts = sorted(NEW_DIR.glob("part_*.bin"))
    jobs, lo = [], 0
    for p in parts:
        jobs.append((str(p), str(NEW_SRC), lo))
        lo += os.path.getsize(p) // REC
    if lo != os.path.getsize(NEW_SRC) // REC:
        raise SystemExit(f"S1D_DIST: the new parts are {lo} rows, the source {os.path.getsize(NEW_SRC) // REC}")
    return jobs


def jobs_old():
    return [(str(p), None, 0) for d in OLD_DIRS for p in sorted(d.glob("part_*.bin"))]


def run(out, workers=12):
    out = Path(out)
    if out.exists():
        raise SystemExit(f"S1D_DIST: {out} exists; nothing is overwritten")
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for name, jobs in (("new_s1d", jobs_new()), ("current_dl", jobs_old())):
            accs = list(ex.map(one_file, jobs))
            res[name] = dict(files=len(jobs), **summary(merge(accs)))
            print(f"S1D_DIST {name} files={len(jobs)} rows={res[name]['rows']} mean={res[name]['mean']} "
                  f"gt3000={res[name]['abs_gt3000_frac']} agree={res[name]['sign_agree_with_result']} "
                  f"{time.time() - t0:.0f}s", flush=True)
    rec = dict(what="DL Suisho 15b values, raw round(600 x logit) (not / 1.75); new rows next to the current rows",
               new_dir=str(NEW_DIR).replace(str(Path.home()), "~"), current_dirs=[str(d).replace(str(Path.home()), "~")
                                                                                  for d in OLD_DIRS],
               result_byte=38, seconds=round(time.time() - t0, 1), at=time.strftime("%F %T"), **res)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.link(tmp, out)
    os.unlink(tmp)
    print(f"S1D_DIST_DONE {out}", flush=True)


def selftest():
    rng = np.random.default_rng(1)
    rec = rng.integers(0, 256, size=(1000, REC), dtype=np.uint8)
    s = rng.integers(-5000, 5001, 1000).astype("<i2")
    s[:3] = [32000, -32000, 0]
    r = rng.choice([-1, 0, 1], 1000).astype(np.int8)
    rec[:, 32:34] = s.view(np.uint8).reshape(-1, 2)
    rec[:, 38] = r.view(np.uint8)
    src = rec.copy()
    o = (s.astype(np.int64) // 2).astype("<i2")
    src[:, 32:34] = o.view(np.uint8).reshape(-1, 2)
    with tempfile.TemporaryDirectory() as d:
        p, q = Path(d) / "a.bin", Path(d) / "s.bin"
        p.write_bytes(rec[200:].tobytes())
        q.write_bytes(src.tobytes())
        acc = merge([add(zero(), rec[:200], src[:200]), one_file((str(p), str(q), 200))])
    a = summary(acc)
    si = s.astype(np.int64)
    assert a["rows"] == 1000 and abs(a["mean"] - si.mean()) < 1e-3
    assert acc["abs_gt3000"] == int((np.abs(si) > 3000).sum()) and acc["abs_ge30000"] == 2
    dec = (r != 0) & (si != 0)
    assert acc["dec_agree"] == int((dec & (np.sign(si) == r)).sum())
    oi = o.astype(np.int64)
    both = (oi != 0) & (si != 0)
    assert acc["src_sign_agree"] == int((both & (np.sign(oi) == np.sign(si))).sum())
    bad = src.copy()
    bad[5, 0] ^= 1
    try:
        add(zero(), rec, bad)
        raise AssertionError("a changed source row passed")
    except SystemExit:
        pass
    print("S1D_DIST_SELFTEST ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "run" and len(sys.argv) == 3:
        run(sys.argv[2])
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)
