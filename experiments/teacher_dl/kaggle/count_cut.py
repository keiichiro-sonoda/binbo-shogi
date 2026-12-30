"""Count, on the relabelled sample of the rows the 3000 line took out, how many DL Suisho 15b still calls open.

Inputs: the Kaggle parts (<kaggle>/part_0000..0001.bin/.json, DL value in `score`, raw 600 x logit scale) and the
sample made by make_cut_sample.py (<sample>/positions.bin with the Suisho5 mean score, sample_chunk.npy, sample.json).
Checks first: every part matches its record's sha256; every field but `score` equals the sample's (same rows, same
order). Then (pre-registered in reports/kaggle_cut3000_sample_2026-11-29.md §2) the shares of rows with
|DL| <= 1000, <= 3000 (primary), <= 5250 (= 3000 after the / 1.75 the DL-labelled bases use), the share whose DL sign
is opposite to Suisho5's (and opposite with |DL| >= 1000), the same by Suisho5 band (3000-5000, 5000-30000, >= 30000),
per chunk, and the mean over chunks with a t interval over the 8 chunks (df 7). Nothing about games or verdicts.

    $VENV_PY -I experiments/teacher_dl/kaggle/count_cut.py --kaggle DIR --sample DIR [--out x.json]
    $VENV_PY -I experiments/teacher_dl/kaggle/count_cut.py selftest
"""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_r1 import PSV, sha256_file  # noqa: E402

T975 = {7: 2.3646}                       # Student t, 97.5% point
BANDS = [("3000-5000", 3001, 5000), ("5000-30000", 5001, 29999), (">=30000", 30000, 10 ** 6)]
POPULATION = (4_773_683_144 - 3_403_616_125) * 939_355 / 1_000_000   # out-of-line rows after the position filter


def shares(dl, s5):
    a = np.abs(dl.astype(np.int64))
    opp = (dl.astype(np.int64) * s5.astype(np.int64)) < 0
    return dict(rows=int(len(dl)), le1000=float(np.mean(a <= 1000)), le3000=float(np.mean(a <= 3000)),
                le5250=float(np.mean(a <= 5250)), opposite=float(np.mean(opp)),
                opposite_ge1000=float(np.mean(opp & (a >= 1000))))


def count(kdir, sdir, nparts=2):
    pos = np.fromfile(sdir / "positions.bin", dtype=PSV)
    ch = np.load(sdir / "sample_chunk.npy")
    meta = json.loads((sdir / "sample.json").read_text())
    assert len(ch) == len(pos) == meta["rows"]
    if hashlib.sha256(pos.tobytes()).hexdigest() != meta["sha256"]:      # stats review 1st round, mid 3
        raise SystemExit("COUNT_SAMPLE_SHA the sample positions.bin is not the one sample.json records")
    got = []
    for k in range(nparts):
        rec = json.loads((kdir / f"part_{k:04d}.json").read_text())
        b = kdir / f"part_{k:04d}.bin"
        if sha256_file(b) != rec["sha256"] or sha256_file(kdir / f"part_{k:04d}.pol") != rec["pol_sha256"]:
            raise SystemExit(f"COUNT_SHA_MISMATCH part {k}")
        got.append(np.fromfile(b, dtype=PSV))
    dl = np.concatenate(got)
    if len(dl) != len(pos):
        raise SystemExit(f"COUNT_LENGTH {len(dl)} DL rows, {len(pos)} sample rows")
    for f in ("sfen", "move", "gamePly", "game_result", "padding"):
        if not np.array_equal(dl[f], pos[f]):
            raise SystemExit(f"COUNT_ROWS_DIFFER field {f}")
    d, s = dl["score"], pos["score"]
    if not np.all(np.abs(s.astype(np.int64)) > 3000):
        raise SystemExit("COUNT_NOT_OUT_OF_LINE a sample row has |Suisho5| <= 3000")
    res = dict(all=shares(d, s), population_rows=POPULATION, chunks={}, bands={})
    for lo_name, lo, hi in BANDS:
        m = (np.abs(s.astype(np.int64)) >= lo) & (np.abs(s.astype(np.int64)) <= hi)
        res["bands"][lo_name] = shares(d[m], s[m]) if m.any() else dict(rows=0)
        res["bands"][lo_name]["share_of_sample"] = float(m.mean())
    if "per" in meta and any(int((ch == c).sum()) != meta["per"] for c in set(ch.tolist())):   # stats review 2, low 4
        raise SystemExit("COUNT_SAMPLE_CHUNKS sample_chunk.npy does not give each chunk its per rows")
    for c in sorted(set(ch.tolist())):
        m = ch == c
        res["chunks"][str(c)] = shares(d[m], s[m])
    per = np.array([v["le3000"] for v in res["chunks"].values()])
    n = len(per)
    half = T975.get(n - 1, float("nan")) * per.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    res["le3000_over_chunks"] = dict(n=n, mean=float(per.mean()), lo=float(per.mean() - half),
                                     hi=float(per.mean() + half), min=float(per.min()), max=float(per.max()))
    res["le3000_rows_estimate"] = res["all"]["le3000"] * POPULATION
    ool = {str(c["chunk"]): c["out_of_line"] for c in meta.get("chunks", [])}   # stats review, low 5
    if set(ool) == set(res["chunks"]):
        w = np.array([ool[c] for c in res["chunks"]], np.float64)
        res["le3000_weighted_by_out_of_line"] = float((per * w).sum() / w.sum())
        res["population_check_mean_x125"] = float(w.mean() * 125)
    return res


def selftest():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        kd, sd = t / "k", t / "s"
        kd.mkdir()
        sd.mkdir()
        n = 800                                      # 8 chunks x 100, two parts of 400
        pos = np.zeros(n, PSV)
        pos["sfen"] = rng.integers(0, 256, (n, 32))
        pos["score"] = np.where(rng.random(n) < 0.5, 1, -1) * rng.integers(3001, 32001, n)
        ch = np.repeat(np.arange(8, dtype=np.uint8) * 10, 100)
        pos.tofile(sd / "positions.bin")
        np.save(sd / "sample_chunk.npy", ch)
        meta = dict(rows=n, per=100, sha256=hashlib.sha256(pos.tobytes()).hexdigest(),
                    chunks=[dict(chunk=c * 10, out_of_line=1000 + c) for c in range(8)])
        (sd / "sample.json").write_text(json.dumps(meta))
        dl = pos.copy()
        dl["score"] = np.sign(pos["score"]) * 5000                     # all decided ...
        dl["score"][:200] = np.sign(pos["score"][:200]) * 2000         # ... except 200 rows within 3000
        dl["score"][:50] = -np.sign(pos["score"][:50]) * 500           # 50 of them with the sign turned, |DL| < 1000
        dl["score"][200:210] = -np.sign(pos["score"][200:210]) * 6000  # 10 rows turned, far
        for k in range(2):
            part = dl[k * 400:(k + 1) * 400]
            part.tofile(kd / f"part_{k:04d}.bin")
            (kd / f"part_{k:04d}.pol").write_bytes(b"x" * 32 * 400)
            (kd / f"part_{k:04d}.json").write_text(json.dumps(dict(
                sha256=sha256_file(kd / f"part_{k:04d}.bin"), pol_sha256=sha256_file(kd / f"part_{k:04d}.pol"))))
        r = count(kd, sd)
        a = r["all"]
        assert a["le3000"] == 200 / n and a["le1000"] == 50 / n and a["le5250"] == 790 / n, a
        assert a["opposite"] == 60 / n and a["opposite_ge1000"] == 10 / n, a
        assert r["chunks"]["0"]["le3000"] == 1.0 and r["chunks"]["20"]["le3000"] == 0.0
        oc = r["le3000_over_chunks"]
        assert oc["n"] == 8 and abs(oc["mean"] - 0.25) < 1e-12 and oc["lo"] < 0.25 < oc["hi"], oc
        assert abs(sum(v["share_of_sample"] for v in r["bands"].values()) - 1) < 1e-12
        # other rows, or a changed download, stop
        assert abs(r["le3000_weighted_by_out_of_line"] - (1000 + 1001) / sum(1000 + c for c in range(8))) < 1e-12
        p2 = pos.copy()
        p2["score"][5] += 1                                             # a changed sample score stops
        p2.tofile(sd / "positions.bin")
        try:
            count(kd, sd)
            raise AssertionError("a changed sample was counted")
        except SystemExit as e:
            assert "COUNT_SAMPLE_SHA" in str(e)
        p2 = pos.copy()
        p2["gamePly"][3] += 1
        p2.tofile(sd / "positions.bin")
        (sd / "sample.json").write_text(json.dumps(dict(meta, sha256=hashlib.sha256(p2.tobytes()).hexdigest())))
        try:
            count(kd, sd)
            raise AssertionError("other rows were counted")
        except SystemExit as e:
            assert "COUNT_ROWS_DIFFER field gamePly" in str(e)
        pos.tofile(sd / "positions.bin")
        (sd / "sample.json").write_text(json.dumps(meta))
        (kd / "part_0001.pol").write_bytes(b"y" * 32 * 400)
        try:
            count(kd, sd)
            raise AssertionError("a changed download was counted")
        except SystemExit as e:
            assert "COUNT_SHA_MISMATCH part 1" in str(e)
    print("COUNT_SELFTEST ok", flush=True)


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", type=Path, required=True)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    txt = json.dumps(count(a.kaggle, a.sample), indent=1)
    print(txt)
    if a.out:
        a.out.write_text(txt)


if __name__ == "__main__":
    main()
