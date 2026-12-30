#!/usr/bin/env python3
"""The gap between the two kinds of value of mine.py, in more detail than `mine.py status` (reports/task300_book_mine.md
§1, §12): for every move whose child was read, (the child's first line, turned round) - (the parent's line of that
move), the engine's own numbers. By the parent's side and the line's rank, and for first lines by the parent's ply.

No engine, no network; reads a tree's results files (the first --first lines) and nothing else. Light (seconds).

    $VENV_PY -I experiments/book_mine/gaps_by_ply.py --tree ~/binbo-shogi-data/work/book_mine/white_v1 --first 2000
"""
import argparse
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mine  # noqa: E402


def pairs(tree):
    N = tree.nodes
    out = []                                        # (parent's kind, rank, parent's ply, gap), as Tree.describe counts
    for n in N.values():
        for rank, (m, v) in enumerate(n.raw):
            c = N.get(n.kids[m][0])
            if c is not None and c.ply == n.ply + 1 and abs(v) < mine.MATE - 1000 and abs(c.raw[0][1]) < mine.MATE - 1000:
                out.append(("own" if n.own else "opp", rank + 1, n.ply, -c.raw[0][1] - v))
    return out


def first_sum_line(rows):
    """Task 304 §2: the first lines' gaps summed as the engine's integers, so the check |t - 8| > 3 (t = -S / 2n) is made
    before any rounding: |S + 16 n| > 6 n."""
    first = [r[3] for r in rows if r[1] == 1]
    S, n = sum(first), len(first)
    return f"GAPS_FIRST_SUM S={S} n={n} t={-S / (2 * n)!r} off_by_more_than_3_from_8={abs(S + 16 * n) > 6 * n}"


def selftest():
    res = mine._res
    t = mine.Tree("white", {}, tempo=0)
    t.add(res([], [("2g2f", 10), ("7g7f", 5)]))
    t.add(res(["2g2f"], [("8c8d", -30)]))                  # gap = 30 - 10 = 20
    t.add(res(["7g7f"], [("3c3d", 17)]))                   # the parent's 2nd line: not counted
    t.add(res(["2g2f", "8c8d"], [("2f2e", 40)]))           # gap = -40 - (-30) = -10
    line = first_sum_line(pairs(t))
    assert line.startswith("GAPS_FIRST_SUM S=10 n=2 t=-2.5 off_by_more_than_3_from_8=True"), line
    # on the line: S = -16 n - 6 n is not "more than 3" (t = 11.0 exactly), one less is
    rows = [("own", 1, 0, -22)]
    assert first_sum_line(rows).endswith("off_by_more_than_3_from_8=False"), first_sum_line(rows)
    assert first_sum_line([("own", 1, 0, -23)]).endswith("=True")
    print("GAPS_SELFTEST ok")
    return 0


def show(name, xs):
    if len(xs) < 2:
        print(f"  {name}: n={len(xs)}")
        return
    print(f"  {name}: n={len(xs)} mean={st.mean(xs):.2f} median={st.median(xs):.1f} sd={st.stdev(xs):.1f} "
          f"se={st.stdev(xs) / len(xs) ** 0.5:.2f}")


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--first", type=int)
    ap.add_argument("--side", default="white")
    a = ap.parse_args()
    t = mine.Tree(a.side, {})
    took, torn = mine.load_results(Path(os.path.expanduser(a.tree)) / "results", t, first=a.first)
    rows = pairs(t)
    print(f"GAPS positions={took} torn={torn} pairs={len(rows)}")
    first = [r for r in rows if r[1] == 1]
    show("first lines, both sides", [r[3] for r in first])
    if first:
        print(f"  half of that mean, sign turned (what TEMPO is checked against): {-st.mean(r[3] for r in first) / 2:.2f}")
        print(first_sum_line(rows))
        xs = sorted(r[3] for r in first)
        k = len(xs) // 20
        show("first lines without the 5% at each end", xs[k:len(xs) - k])
    for kind in ("opp", "own"):
        for rank in (1, 2, 3, 4):
            show(f"{kind}{rank}", [r[3] for r in rows if r[0] == kind and r[1] == rank])
    print("first lines by the parent's ply")
    for lo, hi in ((0, 4), (5, 8), (9, 12), (13, 16), (17, 20), (21, 40)):
        show(f"ply {lo}-{hi}", [r[3] for r in first if lo <= r[2] <= hi])


if __name__ == "__main__":
    sys.exit(main())
