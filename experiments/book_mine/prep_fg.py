#!/usr/bin/env python3
"""The moves strong floodgate players played, by position: an input of mine.py (reports/task300_book_mine.md §3).

No engine, no games, no network. Reads the public CSA records fetch_floodgate.py saved (untrusted text: parsed with the
reader of experiments/book/fg_scripts.py, never executed; run with -I). For every position up to --max-ply plies in
which the mover's rating is >= --min-rate, the moves played there are counted; a move is kept when it was played at
least --min-count times. Positions are keyed by board, side to move and hands (book_probe.key), as mine.py does.

Output: one JSON object {"meta": {...}, "index": {key: {usi: count}}} with sorted keys (the same records give the same
bytes, so the file's sha256 names the input).

    $VENV_PY -I experiments/book_mine/prep_fg.py --csa ~/binbo-shogi-data/public/floodgate_csa --out <dir>/fg_index.json
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in (HERE.parents[1] / "tools/denryusen", HERE.parent / "book"):
    sys.path.insert(0, str(d))
import fg_scripts  # noqa: E402


def build(games, min_rate, min_count):
    index = collections.defaultdict(collections.Counter)
    for br, wr, usis, keys in games:
        for i, (u, k) in enumerate(zip(usis, keys)):
            if (br if i % 2 == 0 else wr) >= min_rate:
                index[k][u] += 1
    out = {}
    for k, c in index.items():
        kept = {u: n for u, n in c.items() if n >= min_count}
        if kept:
            out[k] = dict(sorted(kept.items()))
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csa", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-rate", type=float, default=3000)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--max-ply", type=int, default=40)
    a = ap.parse_args()
    games, bad = [], 0
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(a.csa), "*", "*.csa"))):
        g = fg_scripts.read_game(path, a.max_ply)
        if g is None:
            bad += 1
        else:
            games.append(g)
    index = build(games, a.min_rate, a.min_count)
    meta = {"games": len(games), "unreadable_or_short": bad, "min_rate": a.min_rate, "min_count": a.min_count,
            "max_ply": a.max_ply, "positions": len(index), "moves": sum(len(v) for v in index.values())}
    body = json.dumps({"meta": meta, "index": index}, ensure_ascii=False, sort_keys=True) + "\n"
    out = Path(os.path.expanduser(a.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, out)
    print(f"FGINDEX {json.dumps(meta)} sha256={hashlib.sha256(body.encode()).hexdigest()} -> {out}")


if __name__ == "__main__":
    sys.exit(main())
