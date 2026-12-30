#!/usr/bin/env python3
"""Choose the positions a book-following side meets against strong opponents (reports/book_plan_a.md §6, the reading step).

No engine, no games. Reads the public floodgate CSA records fetch_floodgate.py saved (untrusted text: parsed, never
executed; run with -I) and a public YaneuraOu-format book.

For one side ("me" = black or white), from the start position:
  my turn, position in the book      -> a "book" position; I play the book's best move (highest value, first on ties,
                                        the same rule as fg_scripts.py).
  my turn, position not in the book  -> an "exit" position (the first position I would have to think at); the line ends.
  opponent's turn                    -> every move a mover rated >= --min-rate played there at least --min-count times
                                        (the index of fg_scripts.py); no such move -> the line ends ("unscripted").
  the line also ends after --max-ply plies.
Each position gets `reach`: the share of lines that pass through it when the opponent picks among the followed moves in
proportion to how often they were played (1.0 at the start). Positions are keyed by board, side to move and hands (the
move number is ignored, as the book does). Lines that reach the same position after the same number of plies are
merged (their reaches add up). A line that comes to a position already met after FEWER plies ends there, whoever is to
move, and is not counted (so every position's reach is the sum of what flows into it from my positions one step
earlier, and those flows never go back). The first path found (shortest, then smallest in move order) is the one
written.

Output (--out, JSON lines, most-reached first within each side; the id is the rank):
  {"id": "b0001", "side": "black", "kind": "book"|"exit", "ply": <plies played before the position>, "reach": ...,
   "moves": [...USI from the start position...], "book": [[move, value, depth], ...] (book positions only),
   "from": [[id of my previous position on the way (null = the start of the game), the reach that comes from it], ...],
   "legal": <the number of legal moves there (the reader wants min(MultiPV, legal) lines from the engine)>}

    $VENV_PY -I experiments/book/read_plan.py --csa ~/binbo-shogi-data/public/floodgate_csa \
        --book ~/binbo-shogi-data/books/new_petabook233/user_book1.db --out <dir>/plan.jsonl
    $VENV_PY -I experiments/book/read_plan.py selftest
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import cshogi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_probe as bp  # noqa: E402
import fg_scripts  # noqa: E402


def build_index(games, min_rate):
    """position key -> Counter of the USI moves played there by a mover rated >= min_rate."""
    index = collections.defaultdict(collections.Counter)
    for br, wr, usis, keys in games:
        for i, (u, k) in enumerate(zip(usis, keys)):
            if (br if i % 2 == 0 else wr) >= min_rate:
                index[k][u] += 1
    return index


def book_best(entries):
    return max(entries, key=lambda x: x[1])[0]           # the first of the highest value, as fg_scripts.py


def walk(book, index, me_black, max_ply, min_count):
    """{key: record} for one side, breadth first (so the first path to a position is a shortest one). A record's
    "from" is {key of my previous position on the way (None = the start of the game): the reach that comes from it}."""
    found, ends, first = {}, collections.Counter(), {}
    layer = {bp.key(cshogi.Board().sfen()): ([], {None: 1.0})}   # key -> (moves, from) of the positions `ply` plies in
    for ply in range(max_ply + 1):
        nxt = {}

        def add(moves, mv, src):
            b = cshogi.Board()
            for m in moves + [mv]:
                b.push_usi(m)
            k = bp.key(b.sfen())
            if k in nxt:
                for parent, w in src.items():
                    nxt[k][1][parent] = nxt[k][1].get(parent, 0.0) + w
            else:
                nxt[k] = (moves + [mv], dict(src))

        for k in sorted(layer, key=lambda k: layer[k][0]):
            moves, src = layer[k]
            reach = sum(src.values())
            if k in first:                               # met before after fewer plies: the line ends, it is not counted
                ends["transposition"] += 1
                continue
            first[k] = ply
            b = cshogi.Board()
            for m in moves:
                b.push_usi(m)
            mine = (b.turn == cshogi.BLACK) == me_black
            if mine:
                e = bp.lookup(book, b)
                found[k] = {"kind": "book" if e else "exit", "ply": ply, "reach": reach, "moves": moves, "from": src,
                            "legal": len(list(b.legal_moves)),
                            **({"book": [list(x) for x in e]} if e else {})}
                if not e:
                    ends["out_of_book"] += 1
                elif ply == max_ply:
                    ends["max_ply"] += 1
                else:
                    add(moves, book_best(e), {k: reach})
            else:
                if ply == max_ply:
                    ends["max_ply"] += 1
                    continue
                opts = sorted((u, n) for u, n in index.get(k, {}).items() if n >= min_count)
                if not opts:
                    ends["unscripted"] += 1
                    continue
                total = sum(n for _, n in opts)
                for u, n in opts:
                    add(moves, u, {parent: w * n / total for parent, w in src.items()})
        layer = nxt
    return found, ends


def plan(games, book, min_rate, max_ply, min_count):
    index = build_index(games, min_rate)
    rows, stats = [], {"indexed_positions": len(index)}
    for side, me_black in (("black", True), ("white", False)):
        found, ends = walk(book, index, me_black, max_ply, min_count)
        order = sorted(found.items(), key=lambda kr: (-kr[1]["reach"], kr[1]["ply"], kr[1]["moves"]))
        ids = {k: f"{side[0]}{i + 1:05d}" for i, (k, _) in enumerate(order)}
        for k, r in order:
            src = sorted(((ids[q] if q is not None else None, w) for q, w in r["from"].items()),
                         key=lambda x: (x[0] is not None, x[0] or ""))
            rows.append({"id": ids[k], "side": side, **r, "reach": round(r["reach"], 9),
                         "from": [[q, round(w, 12)] for q, w in src]})
        order = [r for _, r in order]
        stats[side] = {"book": sum(r["kind"] == "book" for r in order), "exit": sum(r["kind"] == "exit" for r in order),
                       "ends": dict(ends),
                       "reach_exit_sum": round(sum(r["reach"] for r in order if r["kind"] == "exit"), 6),
                       "by_ply_band": {band: sum(lo <= r["ply"] <= hi for r in order)
                                       for band, (lo, hi) in (("0-12", (0, 12)), ("13-24", (13, 24)), ("25-", (25, 999)))}}
    return rows, stats


def load_games(csa, max_ply):
    games, bad = [], 0
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(csa), "*", "*.csa"))):
        g = fg_scripts.read_game(path, max_ply)
        if g is None:
            bad += 1
        else:
            games.append(g)
    return games, bad


def selftest():
    b = cshogi.Board()
    k0 = bp.key(b.sfen())
    b.push_usi("7g7f")
    k1 = bp.key(b.sfen())
    b.push_usi("3c3d")
    k2 = bp.key(b.sfen())
    b.pop()
    b.push_usi("8c8d")
    k3 = bp.key(b.sfen())
    # the book has the start position (best 7g7f) and the position after 7g7f 3c3d (best 2g2f); not the one after 8c8d
    book = {k0: [("2g2f", 10, 1), ("7g7f", 40, 1)], k2: [("2g2f", 30, 1)],
            k1: [("3c3d", -40, 1), ("8c8d", -45, 1)]}
    # strong movers played 3c3d three times and 8c8d once after 7g7f; a weak mover played 5a5b
    games = [(4000, 4000, ["7g7f", "3c3d"], [k0, k1])] * 3 + [(4000, 4000, ["7g7f", "8c8d"], [k0, k1]),
                                                              (4000, 1000, ["7g7f", "5a5b"], [k0, k1])]
    rows, stats = plan(games, book, 3600, 4, 1)
    black = {tuple(r["moves"]): r for r in rows if r["side"] == "black"}
    assert set(black) == {(), ("7g7f", "3c3d"), ("7g7f", "8c8d")}, sorted(black)
    assert black[()]["kind"] == "book" and black[()]["reach"] == 1.0 and black[()]["ply"] == 0
    assert black[("7g7f", "3c3d")]["kind"] == "book" and black[("7g7f", "3c3d")]["reach"] == 0.75
    assert black[("7g7f", "8c8d")]["kind"] == "exit" and black[("7g7f", "8c8d")]["reach"] == 0.25
    assert "book" not in black[("7g7f", "8c8d")] and black[("7g7f", "3c3d")]["book"] == [["2g2f", 30, 1]]
    assert [r["id"] for r in rows if r["side"] == "black"] == ["b00001", "b00002", "b00003"]
    assert stats["black"]["book"] == 2 and stats["black"]["exit"] == 1 and stats["black"]["reach_exit_sum"] == 0.25
    assert black[()]["from"] == [[None, 1.0]] and black[("7g7f", "3c3d")]["from"] == [["b00001", 0.75]]
    assert black[()]["legal"] == 30 and black[("7g7f", "3c3d")]["legal"] == len(list(_board(["7g7f", "3c3d"]).legal_moves))
    assert black[("7g7f", "8c8d")]["from"] == [["b00001", 0.25]]
    assert all(abs(sum(w for _, w in r["from"]) - r["reach"]) < 1e-9 for r in rows)
    # white: the start position is the opponent's (black's) turn; strong black movers played 7g7f only -> my position
    # after 7g7f is in the book (best 3c3d), then black is unscripted
    white = {tuple(r["moves"]): r for r in rows if r["side"] == "white"}
    assert set(white) == {("7g7f",)} and white[("7g7f",)]["kind"] == "book" and white[("7g7f",)]["reach"] == 1.0
    assert white[("7g7f",)]["from"] == [[None, 1.0]]
    assert stats["white"]["ends"] == {"unscripted": 1}
    # min_count drops the move played once: the exit disappears and the other line takes all the reach
    rows2, _ = plan(games, book, 3600, 4, 2)
    black2 = {tuple(r["moves"]): r for r in rows2 if r["side"] == "black"}
    assert set(black2) == {(), ("7g7f", "3c3d")} and black2[("7g7f", "3c3d")]["reach"] == 1.0
    # max_ply stops the walk: with 0 plies only the start position is met
    rows3, stats3 = plan(games, book, 3600, 0, 1)
    assert [tuple(r["moves"]) for r in rows3 if r["side"] == "black"] == [()] and stats3["black"]["ends"] == {"max_ply": 1}
    # a transposition adds its reach and is written once
    b = cshogi.Board()
    for m in ("7g7f", "3c3d", "2g2f", "8c8d"):
        b.push_usi(m)
    kt = bp.key(b.sfen())
    b = cshogi.Board()
    b.push_usi("7g7f")
    b.push_usi("3c3d")
    b.push_usi("2g2f")
    k5 = bp.key(b.sfen())
    games_t = [(4000, 4000, ["7g7f", "3c3d", "2g2f", "8c8d"], [k0, k1, k2, k5])] * 2
    rows4, _ = plan(games_t, book, 3600, 6, 1)
    b4 = [r for r in rows4 if r["side"] == "black" and bp.key(_board(r["moves"]).sfen()) == kt]
    assert len(b4) == 1 and b4[0]["kind"] == "exit" and b4[0]["reach"] == 1.0
    # two lines that come to the same position after the same number of plies are merged, each with its own source
    bm = cshogi.Board()
    for m in ("7g7f", "8c8d", "2g2f"):
        bm.push_usi(m)
    k6 = bp.key(bm.sfen())                                   # after 7g7f 8c8d 2g2f (the opponent's turn)
    book_m = dict(book)
    book_m[k3] = [("2g2f", 30, 1)]                           # now the position after 7g7f 8c8d is in the book too
    games_m = games_t + [(4000, 4000, ["7g7f", "8c8d", "2g2f", "3c3d"], [k0, k1, k3, k6])]
    rows6, _ = plan(games_m, book_m, 3600, 6, 1)
    b6 = {tuple(r["moves"]): r for r in rows6 if r["side"] == "black"}
    merged = [r for r in rows6 if r["side"] == "black" and r["ply"] == 4]
    assert len(merged) == 1 and merged[0]["reach"] == 1.0 and merged[0]["kind"] == "exit", merged
    src6 = dict(map(tuple, merged[0]["from"]))
    assert src6 == {b6[("7g7f", "3c3d")]["id"]: round(2 / 3, 12), b6[("7g7f", "8c8d")]["id"]: round(1 / 3, 12)}, src6
    # the opponent's position met again after more plies (the kings step out and back): it is not walked again
    bb = cshogi.Board()
    ks = []
    for m in ("5i5h", "5a5b", "5h5i", "5b5a"):
        ks.append(bp.key(bb.sfen()))
        bb.push_usi(m)
    assert bp.key(bb.sfen()) == ks[0]
    book_k = {ks[1]: [("5a5b", 0, 1)], ks[3]: [("5b5a", 0, 1)]}
    games_k = [(4000, 4000, ["5i5h", "5a5b", "5h5i", "5b5a"], ks)]
    rows5, stats5 = plan(games_k, book_k, 3600, 12, 1)
    assert [(r["ply"], r["reach"]) for r in rows5 if r["side"] == "white"] == [(1, 1.0), (3, 1.0)], rows5
    assert stats5["white"]["ends"] == {"transposition": 1}
    # the file round trip
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "plan.jsonl"
        write(out, rows, stats, {"min_rate": 3600})
        back = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
        assert back == rows and json.loads((Path(d) / "plan.json").read_text())["rows"] == len(rows)
        try:
            write(out, rows, stats, {})
            raise AssertionError("a second write ran")
        except SystemExit as e:
            assert "already" in str(e)
    print("READ_PLAN_SELFTEST ok")


def _board(moves):
    b = cshogi.Board()
    for m in moves:
        b.push_usi(m)
    return b


def write(out, rows, stats, args):
    out = Path(out)
    rec = out.with_suffix(".json")
    if out.exists() or rec.exists():
        raise SystemExit(f"{out} or {rec} already exists")
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    out.write_text(body, encoding="utf-8")
    rec.write_text(json.dumps({"rows": len(rows), "sha256": hashlib.sha256(body.encode()).hexdigest(), "args": args,
                               "stats": stats}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main():
    if sys.argv[1:2] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--csa", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--min-rate", type=float, default=3600)
    ap.add_argument("--max-ply", type=int, default=40)
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--out", help="plan.jsonl (its record goes next to it as .json); without it, only the counts")
    a = ap.parse_args()
    games, bad = load_games(a.csa, a.max_ply)
    print(f"READ_PLAN games={len(games)} unreadable_or_short={bad}", flush=True)
    book = bp.load_book(os.path.expanduser(a.book))
    rows, stats = plan(games, book, a.min_rate, a.max_ply, a.min_count)
    print(f"READ_PLAN rows={len(rows)} {json.dumps(stats, ensure_ascii=False)}", flush=True)
    if a.out:
        write(a.out, rows, stats, {"min_rate": a.min_rate, "max_ply": a.max_ply, "min_count": a.min_count,
                                   "games": len(games), "book": os.path.basename(a.book)})
    print("READ_PLAN_DONE")


if __name__ == "__main__":
    main()
