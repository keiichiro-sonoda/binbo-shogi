"""A seeded random sample of the rows the 3000 line took out of binbo's training data, for relabelling on Kaggle.

The training data (work/task294/thin-both/full_thin.bin)
is the whole public Suisho5 data with one row per position (score = the copies' mean, make_full.py `decide`) and
|score| <= 3000 kept (`write --cut 3000`), then a position filter (`--keep 939355/1000000`). The rows in question are
the ones the same steps keep WITHOUT the cut and the cut removes: kept position, |new score| > 3000, passing the same
position filter. This tool redoes make_full.py's `write_chunk` selection for a few chunks (its own functions, read-only;
make_full.py is not changed) and keeps that complement. BINBO_EXT_CHUNKS: another folder of the public chunks, if any.

Sample (pre-registered in reports/kaggle_cut3000_sample_2026-11-29.md): rng = numpy default_rng(SEED); CHUNKS chunks
drawn without replacement from the 125; from each, PER rows drawn without replacement among its out-of-line rows,
kept in file order; chunks in increasing order. Each chunk is checked against scan.json (rows, sha256, residue counts),
and its within-the-line rows after the position filter must be full.json's count for that chunk (so the selection is
make_full.py's). Writes <out>/positions.bin (the rows, Suisho5 mean score in `score`), <out>/sample.json (the chunks,
the out-of-line count of each, sha256) and <out>/sample_chunk.npy (each row's chunk number; stays at home).

    $VENV_PY -I experiments/teacher_dl/kaggle/make_cut_sample.py --out DIR [--mbps 200]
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
from experiments.dedup.make_full import (MOD, block_keys, chunk_files, read_blocks, res_offsets,  # noqa: E402
                                         third_hash)

DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
WORK = DATA / "work/task294/full"
FULL = DATA / "work/task294/thin-both/full.json"
CHUNK_DIRS = [DATA / "public/suisho5_chunks"] + [Path(d) for d in [os.environ.get("BINBO_EXT_CHUNKS")] if d]
SEED, CHUNKS, PER, CUT = 20261129, 8, 1_250_000, 3000
REC = 40


def chunk_paths():
    found = {}
    for d in CHUNK_DIRS:
        for i, name in chunk_files(d).items():
            found.setdefault(i, d / name)
    return found


def out_of_line(ci, path, keep_t, keep_d, mbps):
    """make_full.py write_chunk's selection for chunk ci, both sides of the line: (rows with |new| > CUT that pass
    the position filter, with the new score; the number of rows with |new| <= CUT that pass it)."""
    info = json.loads((WORK / "scan.json").read_text())
    off = res_offsets(info)
    lo, hi = off[ci], off[ci + 1]
    keeps = [np.load(WORK / "dec" / f"r{r}.keep.npy", mmap_mode="r")[lo[r]:hi[r]] for r in range(MOD)]
    newss = [np.load(WORK / "dec" / f"r{r}.news.npy", mmap_mode="r")[lo[r]:hi[r]] for r in range(MOD)]
    sha, rows, counters = hashlib.sha256(), 0, np.zeros(MOD, np.int64)
    outs, within = [], 0
    for rec in read_blocks(str(path), mbps):
        sha.update(rec.tobytes())
        rows += len(rec)
        h1, h2, s, res, i = block_keys(rec, counters)
        sel, new = np.zeros(len(rec), bool), np.zeros(len(rec), "<i2")
        for r in range(MOD):
            m = res == r
            sel[m], new[m] = keeps[r][i[m]], newss[r][i[m]]
        sel &= (third_hash(h2) % np.uint64(keep_d)) < np.uint64(keep_t)
        big = np.abs(new.astype(np.int32)) > CUT
        within += int((sel & ~big).sum())
        out = rec[sel & big].copy()
        out[:, 32:34] = new[sel & big].view(np.uint8).reshape(-1, 2)
        outs.append(out)
    want = info["chunks"][ci]
    if (rows, sha.hexdigest(), [int(c) for c in counters]) != (want["rows"], want["sha256"], want["res"]):
        raise SystemExit(f"CUTSAMPLE_CHUNK_MISMATCH {path.name} is not the chunk that was scanned")
    return np.concatenate(outs), within


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mbps", type=float, default=200.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "positions.bin").exists():
        raise SystemExit(f"{a.out}/positions.bin exists")
    full = json.loads(FULL.read_text())
    keep_t, keep_d = full["keep"]
    assert full["cut_line"] == CUT and len(full["chunks"]) == 125
    paths = chunk_paths()
    assert sorted(paths) == list(range(125)), sorted(set(range(125)) - set(paths))
    rng = np.random.default_rng(SEED)
    picks = sorted(int(x) for x in rng.choice(125, CHUNKS, replace=False))
    print(f"CUTSAMPLE_CHUNKS {picks}", flush=True)
    parts, ids, per_chunk = [], [], []
    for ci in picks:
        rows, within = out_of_line(ci, paths[ci], keep_t, keep_d, a.mbps)
        if within != full["chunks"][ci]["rows"]:
            raise SystemExit(f"CUTSAMPLE_NOT_MAKE_FULL chunk {ci}: {within} rows within the line, full.json has "
                             f"{full['chunks'][ci]['rows']}")
        idx = np.sort(rng.choice(len(rows), PER, replace=False))
        parts.append(rows[idx])
        ids.append(np.full(PER, ci, np.uint8))
        per_chunk.append(dict(chunk=ci, out_of_line=int(len(rows)), within=within))
        print(f"CUTSAMPLE_CHUNK {ci} out_of_line={len(rows)} within={within}", flush=True)
    sample = np.concatenate(parts)
    tmp = a.out / "positions.bin.tmp"
    with open(tmp, "wb") as f:
        f.write(sample.tobytes())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, a.out / "positions.bin")
    np.save(a.out / "sample_chunk.npy", np.concatenate(ids))
    h = hashlib.sha256(sample.tobytes()).hexdigest()
    rec = dict(seed=SEED, chunks=per_chunk, per=PER, rows=int(len(sample)), cut=CUT, keep=[keep_t, keep_d],
               sha256=h, bytes=int(sample.nbytes), full_json=str(FULL), full_sha256=full["sha256"])
    (a.out / "sample.json").write_text(json.dumps(rec, indent=1))
    print(f"CUTSAMPLE_DONE rows={len(sample)} sha256={h}", flush=True)


if __name__ == "__main__":
    main()
