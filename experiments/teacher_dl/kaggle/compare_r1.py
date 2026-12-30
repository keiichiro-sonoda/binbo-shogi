"""Compare the parts relabelled on Kaggle with the home values (r1) of the same rows (local, read-only on r1).

Counted as in reports/dl15b_tensorrt_speed.md §2: the share of rows whose stored value (int16 score) is the same, within
2, the mean and max |difference|; the share of rows whose top-1 move is the same, whose 8 moves are in the same order,
and the max difference of the stored probabilities (x65535). Before counting: every Kaggle part's .bin/.pol must match
the sha256 in its .json (the download is intact), and every field of the 40-byte row other than `score` must equal r1's
(the same positions in the same order). Nothing about games or verdicts.

    $VENV_PY -I experiments/teacher_dl/kaggle/compare_r1.py --kaggle <downloaded>/parts [--parts 0,1] [--out x.json]
    $VENV_PY -I experiments/teacher_dl/kaggle/compare_r1.py selftest
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
R1 = DATA / "work/relabel_dl15b/r1"
PSV = np.dtype([("sfen", "u1", 32), ("score", "<i2"), ("move", "<u2"), ("gamePly", "<u2"), ("game_result", "i1"),
                ("padding", "u1")])                       # cshogi.PackedSfenValue, 40 bytes
POL = np.dtype([("move", "<u2", (8,)), ("prob", "<u2", (8,))])
assert PSV.itemsize == 40 and POL.itemsize == 32


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def compare(kdir, rdir, parts, rows=None):
    res = dict(parts={}, kaggle=str(kdir), r1=str(rdir))
    sv, sp = [], []
    for k in parts:
        kb, kp, kj = (kdir / f"part_{k:04d}.{x}" for x in ("bin", "pol", "json"))
        rec = json.loads(kj.read_text())
        if sha256_file(kb) != rec["sha256"] or sha256_file(kp) != rec["pol_sha256"]:
            raise SystemExit(f"COMPARE_SHA_MISMATCH part {k}: the downloaded files differ from their record")
        a = np.fromfile(kb, dtype=PSV, count=rows if rows else -1)
        b = np.fromfile(rdir / f"part_{k:04d}.bin", dtype=PSV, count=len(a))
        pa = np.fromfile(kp, dtype=POL, count=len(a))
        pb = np.fromfile(rdir / f"part_{k:04d}.pol", dtype=POL, count=len(a))
        if len(b) != len(a) or len(pa) != len(a) or len(pb) != len(a):
            raise SystemExit(f"COMPARE_LENGTH part {k}")
        for f in ("sfen", "move", "gamePly", "game_result", "padding"):
            if not np.array_equal(a[f], b[f]):
                raise SystemExit(f"COMPARE_ROWS_DIFFER part {k} field {f}: not the same positions as r1")
        rj = json.loads((rdir / f"part_{k:04d}.json").read_text())
        res["parts"][str(k)] = dict(rows=len(a), kaggle_check_mae=rec.get("check_mae"), r1_check_mae=rj.get("check_mae"),
                                    kaggle_secs=rec.get("secs"), r1_secs=rj.get("secs"),
                                    **stats(a["score"], b["score"], pa, pb))
        sv.append((a["score"], b["score"]))
        sp.append((pa, pb))
    res["all"] = stats(np.concatenate([x for x, _ in sv]), np.concatenate([y for _, y in sv]),
                       np.concatenate([x for x, _ in sp]), np.concatenate([y for _, y in sp]))
    return res


def stats(va, vb, pa, pb):
    d = np.abs(va.astype(np.int64) - vb.astype(np.int64))
    return dict(value_same=float(np.mean(d == 0)), value_within2=float(np.mean(d <= 2)),
                value_mean_diff=float(d.mean()), value_max_diff=int(d.max()),
                top1_same=float(np.mean(pa["move"][:, 0] == pb["move"][:, 0])),
                top8_order_same=float(np.mean(np.all(pa["move"] == pb["move"], axis=1))),
                prob_max_diff=int(np.abs(pa["prob"].astype(np.int64) - pb["prob"].astype(np.int64)).max()))


def selftest():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        kd, rd = t / "k", t / "r"
        kd.mkdir()
        rd.mkdir()
        n = 1000
        for k in (0, 1):
            r = np.zeros(n, PSV)
            r["sfen"] = rng.integers(0, 256, (n, 32))
            r["score"] = rng.integers(-3000, 3000, n)
            r["gamePly"] = rng.integers(0, 300, n)
            p = np.zeros(n, POL)
            p["move"] = rng.integers(1, 60000, (n, 8))
            p["prob"] = np.sort(rng.integers(0, 8000, (n, 8)), axis=1)[:, ::-1]
            a, q = r.copy(), p.copy()
            if k == 1:
                a["score"][:10] += 3                       # 10 rows off by 3, 5 rows by -1, one by 20
                a["score"][10:15] -= 1
                a["score"][15] += 20
                q["move"][:4, 0] += 1                      # 4 rows: another top move
                q["move"][4:6, 7] += 1                     # 2 more rows: another 8th move
                q["prob"][0, 0] += 7
            r.tofile(rd / f"part_{k:04d}.bin")
            p.tofile(rd / f"part_{k:04d}.pol")
            a.tofile(kd / f"part_{k:04d}.bin")
            q.tofile(kd / f"part_{k:04d}.pol")
            for d in (kd, rd):
                (d / f"part_{k:04d}.json").write_text(json.dumps(dict(
                    sha256=sha256_file(d / f"part_{k:04d}.bin"), pol_sha256=sha256_file(d / f"part_{k:04d}.pol"),
                    check_mae=11.64, secs=1.0)))
        res = compare(kd, rd, [0, 1])
        p0, p1, al = res["parts"]["0"], res["parts"]["1"], res["all"]
        assert p0["value_same"] == 1.0 and p0["value_max_diff"] == 0 and p0["top8_order_same"] == 1.0, p0
        assert p1["value_same"] == 1 - 16 / n and p1["value_within2"] == 1 - 11 / n and p1["value_max_diff"] == 20, p1
        assert abs(p1["value_mean_diff"] - (30 + 5 + 20) / n) < 1e-12, p1
        assert p1["top1_same"] == 1 - 4 / n and p1["top8_order_same"] == 1 - 6 / n and p1["prob_max_diff"] == 7, p1
        assert al["value_same"] == 1 - 16 / (2 * n) and al["value_max_diff"] == 20
        # a download that does not match its record stops
        b = (kd / "part_0001.bin").read_bytes()
        (kd / "part_0001.bin").write_bytes(b[:-1] + bytes([b[-1] ^ 1]))
        try:
            compare(kd, rd, [1])
            raise AssertionError("a changed download was counted")
        except SystemExit as e:
            assert "COMPARE_SHA_MISMATCH" in str(e)
        (kd / "part_0001.bin").write_bytes(b)
        # other positions (not the same rows as r1) stop
        a = np.fromfile(kd / "part_0001.bin", dtype=PSV)
        a["gamePly"][5] += 1
        a.tofile(kd / "part_0001.bin")
        j = json.loads((kd / "part_0001.json").read_text())
        j["sha256"] = sha256_file(kd / "part_0001.bin")
        (kd / "part_0001.json").write_text(json.dumps(j))
        try:
            compare(kd, rd, [1])
            raise AssertionError("other rows were counted")
        except SystemExit as e:
            assert "COMPARE_ROWS_DIFFER part 1 field gamePly" in str(e)
    print("COMPARE_SELFTEST ok", flush=True)


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", type=Path, required=True)
    ap.add_argument("--r1", type=Path, default=R1)
    ap.add_argument("--parts", default="0,1")
    ap.add_argument("--rows", type=int, default=None, help="only the first rows of each part (tests)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = compare(a.kaggle, a.r1, [int(x) for x in a.parts.split(",")], a.rows)
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        a.out.write_text(txt)


if __name__ == "__main__":
    main()
