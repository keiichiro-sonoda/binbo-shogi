#!/usr/bin/env python3
"""Count the positions a small self-valued book would have to read (docs/book_mining_survey_2026-11-21.md, plan A,
step 1). No engine, no games: it only walks a public YaneuraOu-format book from the start position.

For one side ("me" = black or white): on my turn follow the book's best move only; on the opponent's turn follow every
book move whose value (from the mover's side) is at least the root's value from that side minus --margin. Stop at
--max-ply or where the book ends. Prints, per side: my-turn positions (the ones to read), opponent-turn positions,
leaves by reason, and the counts by ply. --out writes my-turn positions as "ply<TAB>sfen" (USI position strings).

    $VENV_PY experiments/book/count_tree.py --book ~/binbo-shogi-data/books/new_petabook233/user_book1.db
"""
import argparse
import collections
import sys
from pathlib import Path

import cshogi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_probe as bp  # noqa: E402


def walk(book, me_black, margin, max_ply):
    board = cshogi.Board()
    root = bp.lookup(book, board)
    v0 = max(v for _, v, _ in root)                      # black's value at the start position
    seen, mine, theirs = set(), {}, {}
    leaves = collections.Counter()
    stack = [(board.sfen(), 0)]
    while stack:
        sfen, ply = stack.pop()
        k = bp.key(sfen)
        if k in seen:
            continue
        seen.add(k)
        board.set_sfen(sfen)
        black_to_move = board.turn == cshogi.BLACK
        entry = bp.lookup(book, board)
        if not entry:
            leaves["out_of_book"] += 1
            continue
        my_turn = black_to_move == me_black
        (mine if my_turn else theirs)[k] = (ply, sfen)
        if ply >= max_ply:
            leaves["max_ply"] += 1
            continue
        if my_turn:
            moves = [max(entry, key=lambda e: e[1])[0]]
        else:
            floor = (v0 if black_to_move else -v0) - margin
            moves = [m for m, v, _ in entry if v >= floor]
            if not moves:
                leaves["opponent_all_below_floor"] += 1
        for m in moves:
            board.set_sfen(sfen)
            if board.push_usi(m) == 0:
                leaves["illegal_book_move"] += 1
                continue
            stack.append((board.sfen(), ply + 1))
    return v0, mine, theirs, leaves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True)
    ap.add_argument("--margin", type=int, default=30)
    ap.add_argument("--max-ply", type=int, nargs="+", default=[16, 20, 24])
    ap.add_argument("--out", help="directory for my-turn positions (one file per side, at the largest --max-ply)")
    a = ap.parse_args()
    book = bp.load_book(a.book)
    print(f"BOOK_COUNT book_positions={len(book)} margin={a.margin}", flush=True)
    for me_black in (True, False):
        side = "black" if me_black else "white"
        for max_ply in a.max_ply:
            v0, mine, theirs, leaves = walk(book, me_black, a.margin, max_ply)
            by_ply = collections.Counter(p for p, _ in mine.values())
            print(f"BOOK_COUNT side={side} max_ply={max_ply} root_value={v0} my_turn={len(mine)} "
                  f"opponent_turn={len(theirs)} leaves={dict(leaves)} my_turn_by_ply={dict(sorted(by_ply.items()))}",
                  flush=True)
        if a.out:
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            with open(out / f"my_turn_{side}_ply{max(a.max_ply)}_m{a.margin}.tsv", "w", encoding="utf-8") as f:
                for ply, sfen in sorted(mine.values()):
                    f.write(f"{ply}\t{sfen}\n")
    print("BOOK_COUNT_DONE")


if __name__ == "__main__":
    main()
