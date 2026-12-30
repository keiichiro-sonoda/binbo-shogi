"""The rows the 3000 line took out of binbo's training data, chunk by chunk, for relabelling with DL Suisho 15b on Kaggle
(reports/relabel_cut3000_kaggle.md). BINBO_EXT_CHUNKS: another folder of the public chunks (an external disk), if any.

The training data (work/task294/thin-both/full_thin.bin, full.json) is make_full.py `write --cut 3000 --keep
939355/1000000` over the public Suisho5 data (nodchip/shogi_suisho5_depth9, MIT): per chunk, the rows that `decide`
kept (one row per position, the score = the copies' mean win rate taken back to a score, sealed in dec/seal.json), with |new| <= 3000, whose position
passes the third-hash filter. This tool redoes make_full.py's `write_chunk` selection for one chunk (make_full.py's own
functions, read only; nothing of it is changed) and splits the kept rows that pass the filter by the line:

  within  |new| <= 3000: must be, byte for byte, the chunk's slice of full_thin.bin (its offset = the rows of the
          chunks before it in full.json). Only its sha256 is kept, compared with the slice's sha256.
  out     |new| > 3000: written to <out>/cut_cNNN.bin (40-byte rows, the chunk's order, `score` = the new score).

Why a chunk can be done on its own and the chunks together are the whole complement: which row of a position stays
and its new score were decided once over all 125 chunks (`decide`; the decision arrays are global, indexed per
residue, each chunk owns the slice res_offsets gives it); a chunk's selection reads only its own rows and its slice.
Every kept row is in exactly one chunk, so the chunks' `out` files do not overlap and, with the `within` rows, cover
every kept row passing the filter. Checked per chunk (any mismatch stops; nothing is written for that chunk):
  1. the chunk's rows, sha256 and per-residue counts are scan.json's (the chunk that was scanned);
  2. kept rows in the chunk (the sum of its decision slices, read without the chunk) = within + out before the filter;
  3. within before the filter = full.json's rows_before_keep, within after it = full.json's rows for the chunk;
  4. the within rows' sha256 = the sha256 of the chunk's slice of full_thin.bin.
`total` checks, once all 125 are there, that the out rows before the filter add up to seal.json's positions minus its
within_cut (1,370,067,019) and that within adds up to full.json's rows. `seal-check` reads the decision arrays back
against seal.json (make_full.py's check, 24 GB read).

Resumable: a chunk whose cut_cNNN.json and .bin agree (size, sha256) is skipped; files are written as .tmp, fsynced,
renamed, the .json last.

    $VENV_PY -I experiments/teacher_dl/kaggle/make_cut_rows.py run --out DIR --chunks 0,1 [--mbps 200]
    $VENV_PY -I experiments/teacher_dl/kaggle/make_cut_rows.py seal-check
    $VENV_PY -I experiments/teacher_dl/kaggle/make_cut_rows.py total --out DIR
    $VENV_PY -I experiments/teacher_dl/kaggle/make_cut_rows.py selftest
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experiments.dedup.make_full import (MOD, block_keys, check_seal, chunk_files, read_blocks,  # noqa: E402
                                         res_offsets, third_hash)

DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
WORK = DATA / "work/task294/full"
FULL = DATA / "work/task294/thin-both/full.json"
THIN = DATA / "work/task294/thin-both/full_thin.bin"
CHUNK_DIRS = [DATA / "public/suisho5_chunks"] + [Path(d) for d in [os.environ.get("BINBO_EXT_CHUNKS")] if d]
CUT, REC, NCHUNK = 3000, 40, 125
OUT_BEFORE_KEEP_TOTAL = 4_773_683_144 - 3_403_616_125     # seal.json positions - within_cut (checked in `total`)


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def sha256_range(p, lo, n, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        f.seek(lo)
        left = n
        while left:
            b = f.read(min(block, left))
            if not b:
                raise SystemExit(f"CUTROWS_SHORT_READ {p}")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def chunk_paths():
    found = {}
    for d in CHUNK_DIRS:
        if d.is_dir():
            for i, name in chunk_files(d).items():
                found.setdefault(i, d / name)
    return found


def select(ci, path, work, full, mbps, block=4_000_000):
    """make_full.py write_chunk's selection for chunk ci, split by the line. Returns (out rows, record)."""
    info = json.loads((work / "scan.json").read_text())
    off = res_offsets(info)
    lo, hi = off[ci], off[ci + 1]
    keeps = [np.load(work / "dec" / f"r{r}.keep.npy", mmap_mode="r")[lo[r]:hi[r]] for r in range(MOD)]
    newss = [np.load(work / "dec" / f"r{r}.news.npy", mmap_mode="r")[lo[r]:hi[r]] for r in range(MOD)]
    kept_slices = int(sum(int(np.count_nonzero(k)) for k in keeps))
    keep_t, keep_d = full["keep"]
    sha, rows, counters = hashlib.sha256(), 0, np.zeros(MOD, np.int64)
    wsha, within_b, within_a, out_b, outs = hashlib.sha256(), 0, 0, 0, []
    for rec in read_blocks(str(path), mbps, block):
        sha.update(rec.tobytes())
        rows += len(rec)
        h1, h2, s, res, i = block_keys(rec, counters)
        sel, new = np.zeros(len(rec), bool), np.zeros(len(rec), "<i2")
        for r in range(MOD):
            m = res == r
            if m.any() and int(i[m].max()) >= len(keeps[r]):      # more rows of a residue than were scanned
                raise SystemExit(f"CUTROWS_CHUNK_MISMATCH {path.name} is not the chunk that was scanned")
            sel[m], new[m] = keeps[r][i[m]], newss[r][i[m]]
        big = np.abs(new.astype(np.int32)) > CUT
        passf = (third_hash(h2) % np.uint64(keep_d)) < np.uint64(keep_t)
        w, o = sel & ~big, sel & big
        within_b += int(w.sum())
        out_b += int(o.sum())
        for m, sink in ((w & passf, "w"), (o & passf, "o")):
            x = rec[m].copy()
            x[:, 32:34] = new[m].view(np.uint8).reshape(-1, 2)
            if sink == "w":
                wsha.update(x.tobytes())
                within_a += len(x)
            else:
                outs.append(x)
    want = info["chunks"][ci]
    if (rows, sha.hexdigest(), [int(c) for c in counters]) != (want["rows"], want["sha256"], want["res"]):
        raise SystemExit(f"CUTROWS_CHUNK_MISMATCH {path.name} is not the chunk that was scanned")
    fc = full["chunks"][ci]
    if kept_slices != within_b + out_b:
        raise SystemExit(f"CUTROWS_KEPT_MISMATCH chunk {ci}: kept {kept_slices} != {within_b} + {out_b}")
    if (within_b, within_a) != (fc["rows_before_keep"], fc["rows"]):
        raise SystemExit(f"CUTROWS_NOT_MAKE_FULL chunk {ci}: within {within_b}/{within_a}, full.json "
                         f"{fc['rows_before_keep']}/{fc['rows']}")
    out = np.concatenate(outs) if outs else np.zeros((0, REC), np.uint8)
    return out, dict(chunk=ci, file=path.name, chunk_rows=rows, chunk_sha256=want["sha256"], kept=kept_slices,
                     within_before_keep=within_b, within_rows=within_a, within_sha256=wsha.hexdigest(),
                     out_before_keep=out_b, rows=int(len(out)), keep=[keep_t, keep_d], cut=CUT)


def thin_offset(full, ci):
    return sum(c["rows"] for c in full["chunks"][:ci])


def write_new(path, data):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def chunk_ok(out, ci):
    b, j = out / f"cut_c{ci:03d}.bin", out / f"cut_c{ci:03d}.json"
    if not (b.exists() and j.exists()):
        return False
    try:
        rec = json.loads(j.read_text())
        return rec["chunk"] == ci and b.stat().st_size == rec["rows"] * REC and sha256_file(b) == rec["sha256"]
    except (ValueError, KeyError, OSError):
        return False


def do_chunk(out, ci, path, mbps, work=WORK, full_path=FULL, thin=THIN):
    full = json.loads(full_path.read_text())
    rows, rec = select(ci, path, work, full, mbps)
    lo = thin_offset(full, ci)
    got = sha256_range(thin, lo * REC, rec["within_rows"] * REC)
    if got != rec["within_sha256"]:
        raise SystemExit(f"CUTROWS_THIN_MISMATCH chunk {ci}: the within rows are not full_thin.bin's rows "
                         f"[{lo}, {lo + rec['within_rows']})")
    rec.update(thin_lo=lo, full_json_sha256=full["sha256"], sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
               seal_sha256=sha256_file(work / "dec" / "seal.json"))
    write_new(out / f"cut_c{ci:03d}.bin", rows.tobytes())
    write_new(out / f"cut_c{ci:03d}.json", (json.dumps(rec, indent=1) + "\n").encode())
    print(f"CUTROWS_CHUNK {ci} rows={rec['rows']} out_before_keep={rec['out_before_keep']} "
          f"within={rec['within_rows']} sha256={rec['sha256']}", flush=True)
    return rec


def total(out, full_path=FULL):
    full = json.loads(full_path.read_text())
    recs = [json.loads((out / f"cut_c{ci:03d}.json").read_text()) for ci in range(NCHUNK)
            if (out / f"cut_c{ci:03d}.json").exists()]
    if len(recs) != NCHUNK or not all(chunk_ok(out, r["chunk"]) for r in recs):
        raise SystemExit(f"CUTROWS_TOTAL_INCOMPLETE {len(recs)} of {NCHUNK} chunks")
    ob = sum(r["out_before_keep"] for r in recs)
    wa = sum(r["within_rows"] for r in recs)
    if ob != OUT_BEFORE_KEEP_TOTAL or wa != full["rows"]:
        raise SystemExit(f"CUTROWS_TOTAL_MISMATCH out_before_keep {ob} (want {OUT_BEFORE_KEEP_TOTAL}), within {wa}")
    n = sum(r["rows"] for r in recs)
    print(f"CUTROWS_TOTAL ok chunks={NCHUNK} rows={n} out_before_keep={ob} within={wa}", flush=True)


def seal_check(work=WORK):
    sealed = json.loads((work / "dec" / "seal.json").read_text())
    for r in sealed["res"]:
        res, ok = check_seal((str(work), r))
        print(f"CUTROWS_SEAL res {res} {'ok' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            raise SystemExit("CUTROWS_SEAL_MISMATCH")
    print("CUTROWS_SEAL ok", flush=True)


def selftest():
    """A made-up public data of 3 chunks through make_full.py (scan, decide, seal, write --cut --keep), then this tool:
    per chunk, the within rows are write's file's slice, the out rows are exactly the kept rows with |new| > CUT that
    pass the filter (the same file written without --cut minus the --cut file), the chunks resume, `total` passes
    (with the selftest's own expected total)."""
    import tempfile
    from experiments.dedup import make_full as mf
    global OUT_BEFORE_KEEP_TOTAL, NCHUNK
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src, work = d / "chunks", d / "work"
        src.mkdir()
        # positions: random sfens with repeats across chunks, scores spread over the line
        base = rng.integers(0, 256, (900, 32), dtype=np.uint8)
        ledger = ["index\trows\tsha256\tfirst_record"]
        first = 0
        for ci, n in enumerate((1000, 1000, 700)):
            rec = np.zeros((n, REC), np.uint8)
            rec[:, :32] = base[rng.integers(0, len(base), n)]
            sc = rng.integers(-6000, 6000, n).astype("<i2")
            rec[:, 32:34] = sc.view(np.uint8).reshape(-1, 2)
            rec[:, 34:] = rng.integers(0, 256, (n, 6), dtype=np.uint8)
            p = src / mf.chunk_name(ci)
            p.write_bytes(rec.tobytes())
            ledger.append(f"{ci}\t{n}\t{hashlib.sha256(rec.tobytes()).hexdigest()}\t{first}")
            first += n
        (d / "ledger.tsv").write_text("\n".join(ledger) + "\n")
        mf.scan(work, src, d / "ledger.tsv", 2, 0, block=97)
        mf.decide(work, 2, 0)                         # decide seals at its end
        mf.write(work, src, d / "bt", 2, 0, cut=3000, keep=(5, 7), block=97, pool_cls=mf.Inline)
        mf.write(work, src, d / "all", 2, 0, keep=(5, 7), block=97, pool_cls=mf.Inline)
        full = json.loads((d / "bt" / mf.RECORD).read_text())
        alln = np.frombuffer((d / "all" / mf.NAME).read_bytes(), np.uint8).reshape(-1, REC)
        sealed = json.loads((work / "dec" / "seal.json").read_text())
        OUT_BEFORE_KEEP_TOTAL, NCHUNK = sealed["positions"] - sealed["within_cut"], 3
        out = d / "out"
        out.mkdir()
        outs = []
        for ci in range(3):
            do_chunk(out, ci, src / mf.chunk_name(ci), 0, work=work, full_path=d / "bt" / mf.RECORD,
                     thin=d / "bt" / mf.NAME)
            outs.append(np.frombuffer((out / f"cut_c{ci:03d}.bin").read_bytes(), np.uint8).reshape(-1, REC))
            assert chunk_ok(out, ci)
        got = np.concatenate(outs)
        sc = alln[:, 32:34].copy().view("<i2").ravel()
        want = alln[np.abs(sc.astype(np.int32)) > 3000]
        assert len(got) > 0 and np.array_equal(got, want), (len(got), len(want))
        total(out, full_path=d / "bt" / mf.RECORD)
        # a changed chunk stops; a broken out file is not counted as done
        bad = d / "bad"
        bad.mkdir()
        b = bytearray((src / mf.chunk_name(1)).read_bytes())
        b[0] ^= 1
        (bad / mf.chunk_name(1)).write_bytes(bytes(b))
        try:
            do_chunk(d / "out", 1, bad / mf.chunk_name(1), 0, work=work, full_path=d / "bt" / mf.RECORD,
                     thin=d / "bt" / mf.NAME)
            raise AssertionError("a changed chunk was accepted")
        except SystemExit as e:
            assert "CUTROWS_CHUNK_MISMATCH" in str(e)
        (out / "cut_c002.bin").write_bytes(b"x" * REC)
        assert not chunk_ok(out, 2)
    print("CUTROWS_SELFTEST ok", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "total", "seal-check", "selftest"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--chunks", default="", help="comma list, or 'all'")
    ap.add_argument("--mbps", type=float, default=200.0)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "seal-check":
        return seal_check()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "total":
        return total(a.out)
    paths = chunk_paths()
    want = list(range(NCHUNK)) if a.chunks == "all" else [int(x) for x in a.chunks.split(",") if x]
    missing = [c for c in want if c not in paths]
    if missing:
        raise SystemExit(f"CUTROWS_NO_CHUNK {missing} (the chunks are not here; BINBO_EXT_CHUNKS names another folder that holds them)")
    for ci in want:                          # only this run's chunks: another run may be writing its own .tmp
        for t in a.out.glob(f"cut_c{ci:03d}.*.tmp"):
            t.unlink()
    for ci in want:
        if chunk_ok(a.out, ci):
            print(f"CUTROWS_SKIP {ci} done", flush=True)
            continue
        do_chunk(a.out, ci, paths[ci], a.mbps)
    print("CUTROWS_DONE " + ",".join(map(str, want)), flush=True)


if __name__ == "__main__":
    main()
