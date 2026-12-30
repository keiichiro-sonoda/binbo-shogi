#!/usr/bin/env python3
"""Inspect downloaded PackedSfenValue (40-byte) files: format, score/ply/result fields, duplicates, order.

Measurement only. Reads the files given as arguments, writes one JSON (and optional sample files) under --out.
Run isolated and niced, one process:

    source scripts/env.sh
    nice -n 19 taskset -c 4-27 $VENV_PY -I experiments/teacher_dl/inspect_psv.py scan --out <dir> <file> [<file> ...]
    nice -n 19 taskset -c 4-27 $VENV_PY -I experiments/teacher_dl/inspect_psv.py boards --out <dir> --n 200000 <file> ...
    nice -n 19 taskset -c 4-27 $VENV_PY -I experiments/teacher_dl/inspect_psv.py overlap --out <dir> --mod 16 \
        --dl <dir>/hash_mod16_*.npy -- <suisho5 chunk> ...

Layout (YaneuraOu PackedSfenValue): bytes 0-31 packed position, 32-33 int16 score (side to move),
34-35 uint16 move16, 36-37 uint16 game ply, 38 int8 game result, 39 padding.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

np.seterr(over="ignore")
REC = 40
BLOCK = 4_000_000  # rows per read (160 MB)
K = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB),
     np.uint64(0xD6E8FEB86659FD93))


def mix(x):
    x = (x ^ (x >> np.uint64(30))) * K[1]
    x = (x ^ (x >> np.uint64(27))) * K[2]
    return x ^ (x >> np.uint64(31))


def position_hash(rec):
    """Same 64-bit hash of bytes 0-31 as experiments/dedup/count_dups.py (so samples can be compared)."""
    w = np.ascontiguousarray(rec[:, :32]).view("<u8")
    h = mix(w[:, 0] + K[0])
    for i in (1, 2, 3):
        h = mix((h ^ w[:, i]) + K[i] * np.uint64(i + 1))
    return h


def rows_of(path):
    size = os.path.getsize(path)
    if size % REC:
        raise SystemExit(f"FORMAT_BAD {path}: size {size} is not a multiple of {REC}")
    return size // REC


def drop_cache(f, lo, hi):
    try:
        os.posix_fadvise(f.fileno(), lo, hi - lo, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass


def scan(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"files": {}, "mod": args.mod}
    np.seterr(over="ignore")
    for path in args.files:
        path = Path(path)
        n = rows_of(path)
        t0 = time.time()
        score_hist = np.zeros(65536, np.int64)
        ply_hist = np.zeros(65536, np.int64)
        res_hist = np.zeros(256, np.int64)
        pad_hist = np.zeros(256, np.int64)
        move_zero = 0
        deciles = [dict(rows=0, abs_gt3000=0, zero=0, sum_abs=0, sum_ply=0) for _ in range(10)]
        hashes = []
        adjacent_same = 0
        prev_last = None
        with open(path, "rb") as f:
            lo = 0
            while lo < n:
                hi = min(n, lo + BLOCK)
                buf = f.read((hi - lo) * REC)
                drop_cache(f, lo * REC, hi * REC)
                rec = np.frombuffer(buf, np.uint8).reshape(-1, REC)
                score = rec[:, 32:34].copy().view("<i2").ravel()
                move = rec[:, 34:36].copy().view("<u2").ravel()
                ply = rec[:, 36:38].copy().view("<u2").ravel()
                score_hist += np.bincount(score.astype(np.int64) + 32768, minlength=65536)
                ply_hist += np.bincount(ply, minlength=65536)
                res_hist += np.bincount(rec[:, 38], minlength=256)
                pad_hist += np.bincount(rec[:, 39], minlength=256)
                move_zero += int((move == 0).sum())
                h = position_hash(rec)
                adjacent_same += int((h[1:] == h[:-1]).sum())
                if prev_last is not None and h[0] == prev_last:
                    adjacent_same += 1
                prev_last = h[-1]
                hashes.append(h[h % np.uint64(args.mod) == 0])
                idx = (np.arange(lo, hi) * 10 // n).astype(np.int64)
                a = np.abs(score.astype(np.int64))
                for d in np.unique(idx):
                    m = idx == d
                    dd = deciles[d]
                    dd["rows"] += int(m.sum())
                    dd["abs_gt3000"] += int((a[m] > 3000).sum())
                    dd["zero"] += int((score[m] == 0).sum())
                    dd["sum_abs"] += int(a[m].sum())
                    dd["sum_ply"] += int(ply[m].astype(np.int64).sum())
                lo = hi
        hs = np.sort(np.concatenate(hashes))
        np.save(out / f"hash_mod{args.mod}_{path.stem}.npy", hs)
        uniq = int(np.count_nonzero(np.diff(hs)) + (1 if len(hs) else 0))
        np.save(out / f"score_hist_{path.stem}.npy", score_hist)
        np.save(out / f"ply_hist_{path.stem}.npy", ply_hist)
        vals = np.nonzero(score_hist)[0] - 32768
        cnt = score_hist[score_hist > 0]
        absv = np.abs(np.arange(65536) - 32768)
        def share(mask):
            return float(score_hist[mask].sum() / n)
        top_abs = sorted(zip(cnt.tolist(), vals.tolist()), reverse=True)[:15]
        q = np.cumsum(score_hist) / n
        quant = {str(p): int(np.searchsorted(q, p) - 32768) for p in (0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)}
        lim99 = 600 * math.log(99)  # |cp| where sigmoid(cp/600) reaches 99%
        report["files"][path.name] = dict(
            rows=int(n), bytes=int(n * REC), seconds=round(time.time() - t0, 1),
            score=dict(min=int(vals.min()), max=int(vals.max()), quantiles=quant,
                       zero=share(absv == 0), abs_gt3000=share(absv > 3000), abs_ge_lim99=share(absv >= lim99),
                       lim99_cp=round(lim99, 1), abs_gt10000=share(absv > 10000), abs_ge30000=share(absv >= 30000),
                       mean_abs=float((score_hist * absv).sum() / n), most_common=top_abs),
            ply=dict(min=int(np.nonzero(ply_hist)[0].min()), max=int(np.nonzero(ply_hist)[0].max()),
                     zero=float(ply_hist[0] / n), mean=float((ply_hist * np.arange(65536)).sum() / n),
                     most_common=sorted(zip(ply_hist[ply_hist > 0].tolist(), np.nonzero(ply_hist)[0].tolist()), reverse=True)[:10]),
            result={str(int(np.int8(np.uint8(v)))): int(c) for v, c in enumerate(res_hist) if c},
            pad={str(v): int(c) for v, c in enumerate(pad_hist) if c},
            move16_zero=int(move_zero), adjacent_same_position=int(adjacent_same),
            hash_sample=dict(rows=int(len(hs)), distinct=uniq, dup_share=float((len(hs) - uniq) / max(1, len(hs)))),
            deciles=[dict(rows=d["rows"], abs_gt3000=d["abs_gt3000"] / max(1, d["rows"]), zero=d["zero"] / max(1, d["rows"]),
                          mean_abs=d["sum_abs"] / max(1, d["rows"]), mean_ply=d["sum_ply"] / max(1, d["rows"])) for d in deciles],
        )
        print(f"SCAN_FILE {path.name} rows={n} {time.time() - t0:.0f}s", flush=True)
    files = list(report["files"])
    if len(files) >= 2:
        a = np.load(out / f"hash_mod{args.mod}_{Path(args.files[0]).stem}.npy")
        b = np.load(out / f"hash_mod{args.mod}_{Path(args.files[1]).stem}.npy")
        ua, ub = np.unique(a), np.unique(b)
        inter = np.intersect1d(ua, ub, assume_unique=True)
        report["cross"] = dict(sample_distinct_a=int(len(ua)), sample_distinct_b=int(len(ub)), common=int(len(inter)),
                               common_share_of_a=float(len(inter) / max(1, len(ua))))
    (out / "scan.json").write_text(json.dumps(report, indent=1) + "\n")
    print("SCAN_DONE", flush=True)


# YaneuraOu-style piece values; index = cshogi piece type 1..14 (P L N S B R G K +P +L +N +S +B +R)
PV = [0, 90, 315, 405, 495, 855, 990, 540, 0, 540, 540, 540, 540, 945, 1395]
HV = [90, 315, 405, 495, 540, 855, 990]  # hand order P L N S G B R


def material(b):
    """Material balance (side to move positive) from the board and hands."""
    m = 0
    for pc in b.pieces:
        if pc:
            v = PV[pc & 15]
            m += v if pc < 16 else -v
    for c, hand in enumerate(b.pieces_in_hand):
        for k, cnt in enumerate(hand):
            m += (HV[k] if c == 0 else -HV[k]) * cnt
    return m if b.turn == 0 else -m


def boards(args):
    import cshogi
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    per = args.n // len(args.files)
    b = cshogi.Board()
    stats = dict(n=0, set_fail=0, not_ok=0, in_check=0, move_legal=0, move_zero=0, move_illegal=0,
                 move_illegal_examples=[], bad_examples=[])
    sf = open(out / "sample.sfen", "w")
    sc = open(out / "sample.tsv", "w")
    sc.write("file\trow\tscore\tply\tresult\tin_check\tmove_legal\tmaterial\n")
    for path in args.files:
        n = rows_of(path)
        rows = np.sort(rng.choice(n, size=per, replace=False))
        with open(path, "rb") as f:
            for r in rows.tolist():
                f.seek(r * REC)
                raw = np.frombuffer(f.read(REC), np.uint8)
                score = int(raw[32:34].view("<i2")[0])
                move = int(raw[34:36].view("<u2")[0])
                ply = int(raw[36:38].view("<u2")[0])
                res = int(raw[38:39].view("i1")[0])
                stats["n"] += 1
                try:
                    b.set_psfen(raw[:32].copy())
                except Exception as e:  # noqa: BLE001
                    stats["set_fail"] += 1
                    if len(stats["bad_examples"]) < 5:
                        stats["bad_examples"].append([Path(path).name, r, repr(e)[:80]])
                    continue
                if not b.is_ok():
                    stats["not_ok"] += 1
                    if len(stats["bad_examples"]) < 5:
                        stats["bad_examples"].append([Path(path).name, r, b.sfen()])
                    continue
                chk = int(b.is_check())
                stats["in_check"] += chk
                legal = 0
                if move == 0:
                    stats["move_zero"] += 1
                else:
                    m = b.move_from_move16(move)
                    if b.is_legal(m):
                        legal = 1
                        stats["move_legal"] += 1
                    else:
                        stats["move_illegal"] += 1
                        if len(stats["move_illegal_examples"]) < 5:
                            stats["move_illegal_examples"].append([b.sfen(), move])
                sf.write(b.sfen() + "\n")
                sc.write(f"{Path(path).name}\t{r}\t{score}\t{ply}\t{res}\t{chk}\t{legal}\t{material(b)}\n")
    sf.close()
    sc.close()
    (out / "boards.json").write_text(json.dumps(stats, indent=1) + "\n")
    print("BOARDS_DONE", json.dumps({k: v for k, v in stats.items() if not k.endswith("examples")}), flush=True)


def overlap(args):
    """Share of the DL sample positions (hash % mod == 0) that also occur in the given reference chunks."""
    out = Path(args.out)
    dl = np.unique(np.concatenate([np.load(p) for p in args.dl]))
    hits = np.zeros(len(dl), bool)
    ref_rows = 0
    per_chunk = {}
    for path in args.refs:
        n = rows_of(path)
        ref_rows += n
        found = []
        with open(path, "rb") as f:
            lo = 0
            while lo < n:
                hi = min(n, lo + BLOCK)
                rec = np.frombuffer(f.read((hi - lo) * REC), np.uint8).reshape(-1, REC)
                drop_cache(f, lo * REC, hi * REC)
                h = position_hash(rec)
                found.append(np.unique(h[h % np.uint64(args.mod) == 0]))
                lo = hi
        u = np.unique(np.concatenate(found))
        m = np.isin(dl, u, assume_unique=True)
        per_chunk[Path(path).name] = dict(rows=int(n), ref_sample_distinct=int(len(u)), common=int(m.sum()))
        hits |= m
        print(f"OVERLAP_CHUNK {Path(path).name} common={int(m.sum())}", flush=True)
    res = dict(mod=args.mod, dl_sample_distinct=int(len(dl)), ref_rows=int(ref_rows),
               dl_in_refs=int(hits.sum()), dl_in_refs_share=float(hits.sum() / max(1, len(dl))), per_chunk=per_chunk)
    (out / "overlap.json").write_text(json.dumps(res, indent=1) + "\n")
    print("OVERLAP_DONE", json.dumps({k: v for k, v in res.items() if k != "per_chunk"}), flush=True)


def summarize(args):
    """Score vs material on a boards sample: correlation, and rows where a big material lead meets a big score
    for the other side (a crude detector of sign errors / out-of-place values; compare against a reference sample)."""
    import csv
    rows = list(csv.DictReader(open(Path(args.out) / "sample.tsv"), delimiter="\t"))
    sc = np.array([int(r["score"]) for r in rows], float)
    ma = np.array([int(r["material"]) for r in rows], float)
    m = np.abs(sc) < 3000
    res = dict(n=len(rows), corr_abs_lt3000=float(np.corrcoef(sc[m], ma[m])[0, 1]),
               corr_all_clipped=float(np.corrcoef(np.clip(sc, -3000, 3000), np.clip(ma, -3000, 3000))[0, 1]))
    for t in (1500, 3000):
        bad = (np.abs(ma) >= t) & (np.abs(sc) >= t) & (np.sign(ma) != np.sign(sc))
        res[f"contra_{t}"] = float(bad.mean())
        res[f"contra_{t}_given_mat"] = float(bad.sum() / max(1, (np.abs(ma) >= t).sum()))
    res["in_check"] = float(np.mean([int(r["in_check"]) for r in rows]))
    (Path(args.out) / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print("SUMMARY", json.dumps(res), flush=True)


def collect(path, mod):
    """(hash, score) of the rows whose position hash is 0 modulo mod."""
    n = rows_of(path)
    hs, ss = [], []
    with open(path, "rb") as f:
        lo = 0
        while lo < n:
            hi = min(n, lo + BLOCK)
            rec = np.frombuffer(f.read((hi - lo) * REC), np.uint8).reshape(-1, REC)
            drop_cache(f, lo * REC, hi * REC)
            h = position_hash(rec)
            k = h % np.uint64(mod) == 0
            hs.append(h[k])
            ss.append(rec[k, 32:34].copy().view("<i2").ravel())
            lo = hi
    return np.concatenate(hs), np.concatenate(ss).astype(np.int64)


def pairs(args):
    """Teacher values of the same positions in the DL files (A) and a reference file (B). Copies in B are merged
    by the mean win rate sigmoid(score/600), as the Task 290 de-duplication does."""
    out = Path(args.out)
    ha, sa = zip(*[collect(p, args.mod) for p in args.a])
    ha, sa = np.concatenate(ha), np.concatenate(sa)
    hb, sb = collect(args.b, args.mod)
    o = np.argsort(hb, kind="stable")
    hb, sb = hb[o], sb[o]
    ub, start, cnt = np.unique(hb, return_index=True, return_counts=True)
    wr = 1 / (1 + np.exp(-sb / 600.0))
    mean_wr = np.add.reduceat(wr, start) / cnt
    lo_s, hi_s = np.minimum.reduceat(sb, start), np.maximum.reduceat(sb, start)
    mean_sb = np.clip(np.round(600 * np.log(np.clip(mean_wr, 1e-12, 1 - 1e-12) / np.clip(1 - mean_wr, 1e-12, 1))), lo_s, hi_s)
    idx = np.searchsorted(ub, ha)
    idx[idx >= len(ub)] = 0
    hit = ub[idx] == ha
    A, B, C = sa[hit], mean_sb[idx[hit]], cnt[idx[hit]]
    np.savez(out / f"pairs_mod{args.mod}.npz", a=A, b=B, copies=C)
    res = dict(mod=args.mod, a_rows=int(len(ha)), b_rows=int(len(hb)), b_distinct=int(len(ub)), pairs=int(hit.sum()))
    print("PAIRS_DONE", json.dumps(res), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--out", required=True)
    s.add_argument("--mod", type=int, default=16)
    s.add_argument("files", nargs="+")
    s = sub.add_parser("boards")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=200_000)
    s.add_argument("--seed", type=int, default=20261123)
    s.add_argument("files", nargs="+")
    s = sub.add_parser("overlap")
    s.add_argument("--out", required=True)
    s.add_argument("--mod", type=int, default=16)
    s.add_argument("--dl", nargs="+", required=True)
    s.add_argument("refs", nargs="+")
    s = sub.add_parser("pairs")
    s.add_argument("--out", required=True)
    s.add_argument("--mod", type=int, default=64)
    s.add_argument("--b", required=True)
    s.add_argument("a", nargs="+")
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    {"scan": scan, "boards": boards, "overlap": overlap, "summarize": summarize, "pairs": pairs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
