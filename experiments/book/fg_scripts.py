#!/usr/bin/env python3
"""Opponent scripts from public floodgate games, and how long a book-playing side stays in a book against them.

Reads the CSA records fetch_floodgate.py saved (untrusted text: parsed here, never executed; run with -I).
  index:  for every position up to --max-ply in games where the mover's rating >= --min-rate, the moves played there.
  sim:    side X plays the book's best move while its position is in the book; the opponent answers from the index
          (a move chosen by a hash of seed and position, so frequent replies come up more often). A line ends when X's
          position is not in the book ("out_of_book") or the opponent's position is not in the index ("unscripted").
Prints rating and opening statistics and the distribution of book moves X got. No engine, no games.

    $VENV_PY -I experiments/book/fg_scripts.py --csa ~/binbo-shogi-data/public/floodgate_csa --book <user_book1.db>
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import re
import statistics as st
import sys
from pathlib import Path

import cshogi

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import book_probe as bp  # noqa: E402

RATE = re.compile(r"^'(black|white)_rate:[^:]*:(-?[\d.]+)\s*$")
MOVE = re.compile(r"^([+-])(\d{4}[A-Z]{2})\s*$")


def read_game(path, max_ply):
    """(black_rate, white_rate, [usi moves up to max_ply], [position keys before each move]) or None."""
    rates, moves = {}, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = RATE.match(line)
            if m:
                rates[m.group(1)] = float(m.group(2))
                continue
            m = MOVE.match(line)
            if m and len(moves) < max_ply:
                moves.append((m.group(1), m.group(2)))
    if "black" not in rates or "white" not in rates or len(moves) < 10:
        return None
    b = cshogi.Board()
    usis, keys = [], []
    for sign, csa in moves:
        if (sign == "+") != (b.turn == cshogi.BLACK):
            return None
        mv = b.move_from_csa(sign + csa) if False else b.move_from_csa(csa)
        if not mv or not b.is_legal(mv):
            return None
        keys.append(bp.key(b.sfen()))
        usis.append(cshogi.move_to_usi(mv))
        b.push(mv)
    return rates["black"], rates["white"], usis, keys


def pick(options, seed, key):
    h = int.from_bytes(hashlib.sha256(f"{seed}|{key}".encode()).digest()[:8], "big")
    return options[h % len(options)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csa", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--min-rate", type=float, nargs="+", default=[3600, 3800, 4000])
    ap.add_argument("--max-ply", type=int, default=40)
    ap.add_argument("--lines", type=int, default=2000)
    ap.add_argument("--json")
    a = ap.parse_args()
    games, bad = [], 0
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(a.csa), "*", "*.csa"))):
        g = read_game(path, a.max_ply)
        if g is None:
            bad += 1
        else:
            games.append(g)
    rates = sorted(r for g in games for r in g[:2])
    print(f"FG_SCRIPTS games={len(games)} unreadable_or_short={bad} rating_quartiles="
          f"{[rates[int(len(rates) * q)] for q in (0.1, 0.25, 0.5, 0.75, 0.9)]}", flush=True)
    book = bp.load_book(a.book)
    board = cshogi.Board()
    out = {}
    for min_rate in a.min_rate:
        index = collections.defaultdict(list)          # position key -> moves played there by a strong mover
        both, first24 = 0, set()
        for br, wr, usis, keys in games:
            if br >= min_rate and wr >= min_rate:
                both += 1
                first24.add(tuple(usis[:24]))
            for i, (u, k) in enumerate(zip(usis, keys)):
                if (br if i % 2 == 0 else wr) >= min_rate:
                    index[k].append(u)
        res = {"games_both_strong": both, "distinct_first_24_plies": len(first24), "indexed_positions": len(index)}
        for me_black in (True, False):
            hits, ends, plies = [], collections.Counter(), []
            for seed in range(a.lines):
                board.reset()
                n = 0
                while True:
                    k = bp.key(board.sfen())
                    if (board.turn == cshogi.BLACK) == me_black:
                        e = bp.lookup(book, board)
                        if not e:
                            ends["out_of_book"] += 1
                            break
                        board.push_usi(max(e, key=lambda x: x[1])[0])
                        n += 1
                    else:
                        if k not in index:
                            ends["unscripted"] += 1
                            break
                        board.push_usi(pick(index[k], seed, k))
                    if board.move_number > a.max_ply:
                        ends["max_ply"] += 1
                        break
                hits.append(n)
                plies.append(board.move_number - 1)
            res["black" if me_black else "white"] = {
                "book_moves_median": st.median(hits), "book_moves_mean": round(st.mean(hits), 2),
                "book_moves_q25_q75": [sorted(hits)[len(hits) // 4], sorted(hits)[3 * len(hits) // 4]],
                "at_least_5": sum(h >= 5 for h in hits), "at_least_10": sum(h >= 10 for h in hits),
                "ends": dict(ends), "distinct_lines": len(set()) or None}
        out[str(int(min_rate))] = res
        print(f"FG_SCRIPTS min_rate={int(min_rate)} {json.dumps(res, ensure_ascii=False)}", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("FG_SCRIPTS_DONE")


if __name__ == "__main__":
    main()
