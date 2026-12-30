#!/usr/bin/env python3
"""The openings of the book match (reports/task300_book_match.md §3), from Task 288's list of the first 4 plies of strong
floodgate games: black's moves as the records play them, white's moves (plies 2 and 4) the moves the mined book plays.
A line's weight = P(black's 1st move) x P(black's 3rd move | black's 1st move, the book's 2nd move), both counted on the
records (the 3rd move's count is over the records that played the book's 2nd move, whatever their 4th move). White's
4th move is then the book's move at that position; lines whose 2nd or 4th-move position is not in the book are dropped
(their weight is written out). Weights are integers: round(SCALE x weight), lines that round to 0 dropped. Same inputs,
same bytes.

    $VENV_PY -I experiments/book_mine/match/filter_openings.py --pool <openings_fg3600_ply4.json> \
        --db <white_v1_book_final_v2/user_book2.db> --out <openings_book_white.json>
    $VENV_PY -I experiments/book_mine/match/filter_openings.py selftest
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import mine  # noqa: E402
import export_book  # noqa: E402

bp = mine.bp


SCALE = 1_000_000


def book_move(db, moves):
    b = mine.cshogi.Board()
    for m in moves:
        b.push_usi(m)
    e = db.get(bp.key(b.sfen()))
    return e[1] if e else None


def filtered(pool, db):
    first, third = {}, {}
    total = 0
    for line, n in pool["openings"]:
        m = line.split()
        total += n
        first[m[0]] = first.get(m[0], 0) + n
        third.setdefault((m[0], m[1]), {})
        third[(m[0], m[1])][m[2]] = third[(m[0], m[1])].get(m[2], 0) + n
    rows, dropped = {}, 0.0
    for m1, n1 in sorted(first.items()):
        p1 = n1 / total
        b2 = book_move(db, [m1])
        cond = third.get((m1, b2), {}) if b2 else {}
        if not cond:
            dropped += p1
            continue
        tot3 = sum(cond.values())
        for m3, n3 in sorted(cond.items()):
            w = p1 * n3 / tot3
            b4 = book_move(db, [m1, b2, m3])
            if b4 is None:
                dropped += w
                continue
            line = " ".join([m1, b2, m3, b4])
            rows[line] = rows.get(line, 0.0) + w
    out = [[line, round(SCALE * w)] for line, w in sorted(rows.items()) if round(SCALE * w) >= 1]
    dropped += sum(w for line, w in rows.items() if round(SCALE * w) < 1)
    return {"min_rate": pool["min_rate"], "plies": pool["plies"], "csa_files": pool["csa_files"],
            "games_read": pool["games_read"], "games": sum(n for _, n in out), "openings": out, "scale": SCALE,
            "weight_dropped": round(dropped, 6), "from_games": pool["games"], "from_openings": len(pool["openings"])}


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = json.loads(Path(os.path.expanduser(a.pool)).read_text(encoding="utf-8"))
    db = export_book.read_db(Path(os.path.expanduser(a.db)))
    d = filtered(pool, db)
    body = json.dumps(d, sort_keys=True) + "\n"
    out = Path(os.path.expanduser(a.out))
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, out)
    top = sorted(d["openings"], key=lambda x: -x[1])[:5]
    print(f"OPENINGS_FILTERED lines={len(d['openings'])} weight_dropped={d['weight_dropped']} "
          f"top={top} sha256={hashlib.sha256(body.encode()).hexdigest()} -> {out}")
    return 0


def selftest():
    res = mine._res
    t = mine.Tree("white", {}, tempo=0)
    t.add(res([], [("2g2f", 0)]))
    t.add(res(["2g2f"], [("8c8d", 0)]))
    t.add(res(["2g2f", "8c8d"], [("2f2e", 0), ("7g7f", 0)]))
    t.add(res(["2g2f", "8c8d", "2f2e"], [("8d8e", 0)]))
    t.add(res(["2g2f", "8c8d", "7g7f"], [("3c3d", 0)]))
    t.add(res(["7g7f"], [("3c3d", 0)]))
    db = export_book.parse_db(export_book.book_text(export_book.entries(t)[0]))
    pool = {"min_rate": 3600, "plies": 4, "csa_files": 1, "games_read": 10, "games": 10,
            "openings": [["2g2f 3c3d 7g7f 8c8d", 2], ["2g2f 8c8d 2f2e 3c3d", 1], ["2g2f 8c8d 2f2e 4a3b", 3],
                         ["2g2f 8c8d 7g7f 3c3d", 2], ["7g7f 3c3d 2g2f 8c8d", 2]]}
    d = filtered(pool, db)
    # 2g2f (8/10): the book's 2nd move is 8c8d; the records that played it go 2f2e (4) or 7g7f (2), whatever their 4th move;
    # the 4th move is the book's (8d8e after 2f2e, 3c3d after 7g7f). 7g7f (2/10): not in the book -> dropped
    assert d["openings"] == [["2g2f 8c8d 2f2e 8d8e", round(SCALE * 0.8 * 4 / 6)], ["2g2f 8c8d 7g7f 3c3d", round(SCALE * 0.8 * 2 / 6)]], d
    assert abs(d["weight_dropped"] - 0.2) < 1e-9
    # a line whose 4th-move position is not in the book is dropped (its weight counted), and so is one that rounds to 0
    pool2 = dict(pool, openings=pool["openings"] + [["2g2f 8c8d 6i7h 3c3d", 2]])        # after 6i7h the book has nothing
    d2 = filtered(pool2, db)
    assert [x[0] for x in d2["openings"]] == [x[0] for x in d["openings"]] and abs(d2["weight_dropped"] - (2 / 12 + 10 / 12 * 2 / 8)) < 1e-9, d2
    pool3 = dict(pool, openings=pool["openings"] + [["2g2f 8c8d 7g7f 3c3d", 3_000_000]])   # 2f2e's share rounds to almost 0
    d3 = filtered(pool3, db)
    assert len(d3["openings"]) == 2 and d3["openings"][0][1] >= 1
    pool4 = {**pool, "openings": [["2g2f 8c8d 2f2e 4a3b", 1], ["2g2f 8c8d 7g7f 3c3d", 10_000_000]]}
    d4 = filtered(pool4, db)
    assert [x[0] for x in d4["openings"]] == ["2g2f 8c8d 7g7f 3c3d"], d4    # 0.1 per million: rounds to 0, dropped
    with tempfile.TemporaryDirectory() as td:
        pf, dbf, of = Path(td) / "p.json", Path(td) / "user_book2.db", Path(td) / "o.json"
        pf.write_text(json.dumps(pool), encoding="utf-8")
        dbf.write_text(export_book.book_text(export_book.entries(t)[0]), encoding="utf-8")
        sys.argv = ["x", "--pool", str(pf), "--db", str(dbf), "--out", str(of)]
        main()
        first = of.read_bytes()
        main()
        assert of.read_bytes() == first and json.loads(first)["openings"] == d["openings"]
        sys.path.insert(0, str(HERE))
        import t300_match as M                              # the runner reads it (integer weights, sorted lines)
        M.load_pool(of, 4)
        assert [(" ".join(mv), n) for mv, n in M.POOL] == [tuple(x) for x in d["openings"]]
    print("FILTER_SELFTEST ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
