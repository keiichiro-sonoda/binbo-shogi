#!/usr/bin/env python3
"""How far our floodgate games stay inside a book (docs/book_mining_survey_2026-11-21.md, plan A, step 1). Reads only.

Two readings per game, both along the moves actually played:
  full:   my-turn positions found in the whole public book (IgnoreBookPly, FlippedBook), counted until the first
          my-turn position that is not in it;
  narrow: the same, but against the small tree count_tree.py walks for my side (my best move only, opponent moves
          within --margin of the root, up to --max-ply). A game leaves this tree as soon as I played another move than
          the book's best, so this is a lower bound on what a book-playing engine would get.
Prints medians and the seconds actually spent on the covered moves. The log reader is fg_log.py.

    $VENV_PY experiments/book/coverage_games.py --book ~/binbo-shogi-data/books/new_petabook233/user_book1.db
"""
import argparse
import glob
import json
import os
import statistics as st
import sys
from pathlib import Path

import cshogi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_probe as bp  # noqa: E402
import count_tree  # noqa: E402
import fg_log as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    logs = os.environ.get("LOGS_DIR") or os.path.expanduser("~/binbo-shogi-data/logs")
    ap.add_argument("--book", required=True)
    ap.add_argument("--logs-glob", default=os.path.join(logs, "fg_t*.log"))
    ap.add_argument("--margin", type=int, default=30)
    ap.add_argument("--max-ply", type=int, default=24)
    ap.add_argument("--json")
    a = ap.parse_args()
    book = bp.load_book(a.book)
    trees = {}
    for me_black in (True, False):
        _, mine, theirs, _ = count_tree.walk(book, me_black, a.margin, a.max_ply)
        trees[me_black] = set(mine) | set(theirs)
    rows = []
    board = cshogi.Board()
    for path in sorted(glob.glob(a.logs_glob)):
        if not R.RUN.search(path):
            continue
        for g in R.read_games(path):
            game = R.parse_game(g)
            if game["result"] == "?" or len(game["own"]) < R.MIN_OWN_MOVES or game["nonstd_start"]:
                continue
            rp = R.replay(game)
            if rp is None:
                continue
            sfens, usis = rp
            me_black = game["side"] == "+"
            used = {e["ply"]: e["used"] for e in game["own"]}     # ply (1-based) of my move -> seconds
            row = {"side": game["side"], "result": game["result"]}
            for name in ("full", "narrow"):
                n, secs, same_best, alive = 0, 0.0, 0, True
                for i, sfen in enumerate(sfens):
                    board.set_sfen(sfen)
                    my_turn = (board.turn == cshogi.BLACK) == me_black
                    if name == "narrow":
                        if bp.key(sfen) not in trees[me_black]:
                            break
                    elif my_turn and not bp.lookup(book, board):
                        break
                    if my_turn:
                        n += 1
                        secs += used.get(i + 1) or 0.0
                        best = max(bp.lookup(book, board), key=lambda e: e[1])[0]
                        same_best += usis[i] == best
                row[name] = {"my_moves": n, "seconds": round(secs, 1), "played_book_best": same_best}
            rows.append(row)
    out = {"games": len(rows)}
    for name in ("full", "narrow"):
        for side, label in (("+", "black"), ("-", "white"), (None, "all")):
            rs = [r[name] for r in rows if side is None or r["side"] == side]
            if not rs:
                continue
            n = [r["my_moves"] for r in rs]
            out[f"{name}_{label}"] = {
                "games": len(rs), "my_moves_median": st.median(n), "my_moves_mean": round(st.mean(n), 2),
                "at_least_5": sum(x >= 5 for x in n), "at_least_10": sum(x >= 10 for x in n),
                "zero": sum(x == 0 for x in n), "seconds_median": st.median(r["seconds"] for r in rs),
                "seconds_mean": round(st.mean(r["seconds"] for r in rs), 1),
                "played_book_best_share": round(sum(r["played_book_best"] for r in rs) / max(1, sum(n)), 3)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": out, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    print("BOOK_COVERAGE_DONE")


if __name__ == "__main__":
    main()
