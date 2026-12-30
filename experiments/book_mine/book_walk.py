#!/usr/bin/env python3
"""Task 304 §5 and §2: follow the match's engines through their books, without an engine.

The engines' book choice (engines/yaneuraou/source/book/book.cpp 1590-1680, the match settings BookEvalDiff 0,
BookEvalBlackLimit 0, BookEvalWhiteLimit -140, FlippedBook true, IgnoreBookPly true): look the position up (if it is not
there, the position turned round, the moves turned back), keep the legal moves whose value is at least
max(best - 0, the side's limit), choose among them evenly. No playable move: the engine searches (the book ends there).

    base  both sides on the public book, from the openings (Task 288's first 4 plies, by their counts): for each opening
          the side and the ply where the book first ends (the exit e). Checked against exits_pubpub.json (§2).
    arm   black on the public book, white on the merged book; when black has no public-book move, black plays the mined
          tree's best move (Tree.best_move, the values as export_book makes them), and on the next black turn looks the
          public book up again. A line stops when white has no playable move, when black's position is neither in the
          public book nor in the tree, or at ply e + 10 (then it is "extended") / at ply 60 (the distribution walk).
          gate = extended weight / the weight of the openings whose base exit is on white's side (§5: 80%).
    games the 18 floodgate white games (a table not in the public repository): along each game, does the merged book
          play the game's white moves (ties split evenly), and at the game's exit position does it have a playable move;
          black's moves: among the tree's candidates, and read (§2 "同じ値の手", described only).

    $VENV_PY -I experiments/book_mine/book_walk.py base --public <user_book1.db> --openings <openings_fg3600_ply4.json> \
        --expect ~/binbo-shogi-data/work/book_exits/pubpub/exits_pubpub.json
    $VENV_PY -I experiments/book_mine/book_walk.py arm --public <user_book1.db> --merged <user_book3.db> \
        --openings <...> --tree <white_v2> --fg <fg_index.json> --max-ply 60 --out <walk.json>
    $VENV_PY -I experiments/book_mine/book_walk.py games --merged <user_book3.db> --tree <white_v2> --fg <fg_index.json> \
        --public <user_book1.db> --games <games.tsv> --max-ply 60 --out <games.json>
    $VENV_PY -I experiments/book_mine/book_walk.py selftest
No network. Reads the books by binary search (they are sorted by the position's text); the whole public book is loaded
only for the tree's values (as export_book.py does).
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mine  # noqa: E402

bp, cshogi, rp = mine.bp, mine.cshogi, mine.rp
SPECIAL = ("none", "None", "resign")
BLACK_LIMIT, WHITE_LIMIT, EXTEND, CAP = 0, -140, 10, 60


class SortedBook:
    """A YaneuraOu text book sorted by 'board side hands', looked up by binary search on the file."""

    def __init__(self, path):
        self.f = open(path, "rb")
        self.size = os.path.getsize(path)
        self.cache = {}

    @staticmethod
    def kof(line):
        return " ".join(line[5:].decode().split()[:3])

    def _next(self, pos):
        self.f.seek(pos)
        if pos:
            self.f.readline()
        while True:
            line = self.f.readline()
            if not line:
                return None
            if line.startswith(b"sfen "):
                return line

    def find(self, k):
        if k in self.cache:
            return self.cache[k]
        lo, hi = 0, self.size
        while hi - lo > 4096:
            mid = (lo + hi) // 2
            line = self._next(mid)
            if line is None or self.kof(line) >= k:
                hi = mid
            else:
                lo = mid
        self.f.seek(lo)
        if lo:
            self.f.readline()
        res = None
        while True:
            line = self.f.readline()
            if not line:
                break
            if line.startswith(b"sfen "):
                kk = self.kof(line)
                if kk == k:
                    res = []
                    while True:
                        m = self.f.readline()
                        if not m or m.startswith(b"sfen "):
                            break
                        t = m.split()
                        if t and not m.startswith((b"#", b"//")) and t[0].decode() not in SPECIAL:
                            # value, depth, count are optional in the engine's reader (0, 0, 1 when missing)
                            v = int(t[2]) if len(t) >= 3 else 0
                            c = int(t[4]) if len(t) >= 5 else 1
                            res.append((t[0].decode(), v, c))
                    break
                if kk > k:
                    break
        self.cache[k] = res
        return res

    def lookup(self, board):
        s = board.sfen()
        e = self.find(bp.key(s))
        if e is not None:
            return e
        e = self.find(bp.key(bp.flip_sfen(s)))
        return None if e is None else [(bp.flip_move(m), v, c) for m, v, c in e]


def playable(book, board, why=False):
    """The moves the engine chooses among (evenly), [] when it searches. The engine sorts a position's moves by count,
    then value, both from high to low (book.h BookMove::operator<), and takes the bound from the first one:
    max(first's value - BookEvalDiff 0, the side's limit). why=True: also 'no_book' / 'below_limit' when []."""
    e = book.lookup(board) or []
    legal = {cshogi.move_to_usi(x) for x in board.legal_moves}
    limit = BLACK_LIMIT if board.turn == cshogi.BLACK else WHITE_LIMIT
    e = sorted([(m, v, c) for m, v, c in e if m in legal], key=lambda x: (-x[2], -x[1]))
    if not e:
        return ([], "no_book") if why else []
    lim = max(e[0][1], limit)
    ms = [m for m, v, _ in e if v >= lim]
    return (ms, None if ms else "below_limit") if why else ms


def openings(path):
    op = json.loads(Path(os.path.expanduser(path)).read_text(encoding="utf-8"))["openings"]
    tot = sum(c for _, c in op)
    return [(seq.split(), Fraction(c, tot)) for seq, c in op]


def walk_base(public, ops):
    """{opening index: (side, ply, {exit key: weight within the opening})}; side/ply must be one per opening."""
    out = {}
    for i, (seq, _) in enumerate(ops):
        b = cshogi.Board()
        for m in seq:
            b.push_usi(m)
        layer, ply, ends = {bp.key(b.sfen()): [b, Fraction(1)]}, len(seq), collections.defaultdict(Fraction)
        while layer:
            nxt = {}
            for k, (bb, w) in layer.items():
                ms = playable(public, bb)
                if not ms:
                    ends[("white" if bb.turn == cshogi.WHITE else "black", ply, k)] += w
                    continue
                for m in ms:
                    nb = bb.copy()
                    nb.push_usi(m)
                    nk = bp.key(nb.sfen())
                    if nk in nxt:
                        nxt[nk][1] += w / len(ms)
                    else:
                        nxt[nk] = [nb, w / len(ms)]
            layer, ply = nxt, ply + 1
            if ply > 200:
                raise SystemExit(f"opening {i}: the public book goes on past ply 200")
        sides = {(s, p) for s, p, _ in ends}
        if len(sides) != 1:
            raise SystemExit(f"opening {i} ({' '.join(seq)}): the base ends at more than one (side, ply): {sorted(sides)}")
        (side, ply), = sides
        out[i] = (side, ply, {k: w for (_, _, k), w in ends.items()})
    return out


def black_tree_move(tree, V, board):
    n = tree.nodes.get(bp.key(board.sfen()))
    if n is None:
        return None
    try:
        return tree.best_move(n, V)[0]
    except ValueError:                       # no candidate with a value
        return None


def walk_arm(public, merged, tree, V, ops, base, stop_at):
    """For each opening: {(reason, ply, black used the tree): weight within the opening}; stop_at(e) is the ply the walk
    stops at ("reached"). Reasons: white_no_book, white_below_limit, black_not_in_tree, beyond_eval_limit (black's
    position is not in the tree because the white position before it is past |value| > EVAL_LIMIT, so not read on)."""
    out = {}
    for i, (seq, _) in enumerate(ops):
        e = base[i][1]
        cap = stop_at(e)
        b = cshogi.Board()
        for m in seq:
            b.push_usi(m)
        layer, ply, ends = {(bp.key(b.sfen()), False, None): [b, Fraction(1)]}, len(seq), collections.defaultdict(Fraction)
        while layer:
            nxt = {}
            for (k, used, prev), (bb, w) in layer.items():
                if ply >= cap:
                    ends[("reached", ply, used)] += w
                    continue
                if bb.turn == cshogi.WHITE:
                    ms, why = playable(merged, bb, why=True)
                    if not ms:
                        ends[("white_" + why, ply, used)] += w
                        continue
                    u2 = used
                else:
                    ms, u2 = playable(public, bb), used
                    if not ms:
                        m = black_tree_move(tree, V, bb)
                        if m is None:
                            pn = tree.nodes.get(prev) if prev else None
                            far = pn is not None and abs(V.get(prev, 0)) > mine.EVAL_LIMIT
                            ends[("beyond_eval_limit" if far else "black_not_in_tree", ply, used)] += w
                            continue
                        ms, u2 = [m], True
                for m in ms:
                    nb = bb.copy()
                    nb.push_usi(m)
                    nk = (bp.key(nb.sfen()), u2, k)
                    if nk in nxt:
                        nxt[nk][1] += w / len(ms)
                    else:
                        nxt[nk] = [nb, w / len(ms)]
            layer, ply = nxt, ply + 1
        out[i] = dict(ends)
    return out


def passes(num, den):
    return num / den >= Fraction(8, 10)


def gate(ops, base, arm):
    den = sum(w for i, (_, w) in enumerate(ops) if base[i][0] == "white")
    num = sum(w * sum(x for (r, _, _), x in arm[i].items() if r == "reached")
              for i, (_, w) in enumerate(ops) if base[i][0] == "white")
    return num, den


def results_sha(folder):
    return {p.name: rp.sha256(p) for p in sorted((folder / "results").glob("*.jsonl"))}


def check_final(folder, merged_path):
    """(the results files' sha256, the export's torn count or None), after refusing a tree a run holds, or (with
    merged_path) a chain that does not hold: the merged file is the one its .json names (sha256), the mined book is the
    one the merge read (sha256) and the one the export wrote (book_file_sha256), and the export was written from this
    tree's results files as they are now, all lines (not --first). Whether the tree's mining had ended is checked
    against the run record (report §11), from the sha256 and positions this tool writes out."""
    if (folder / "lock").exists():
        raise SystemExit(f"{folder} is held by a run (lock): the tree is not final")
    got = results_sha(folder)
    if not merged_path:
        return got, None
    merged_path = os.path.expanduser(merged_path)
    mj = json.loads(Path(merged_path + ".json").read_text(encoding="utf-8"))
    mined = os.path.expanduser(mj["mined"])
    ej = json.loads(Path(mined + ".json").read_text(encoding="utf-8"))
    if rp.sha256(merged_path) != mj["sha256"]:
        raise SystemExit("the merged book is not the file its .json was written for (merged again, or another file)")
    if not (rp.sha256(mined) == mj.get("mined_sha256") == ej["book_file_sha256"]):
        raise SystemExit("the mined book is not the one the merge read, or not the one the export wrote")
    if mj.get("mined_meta_sha256") != rp.sha256(mined + ".json") or not (isinstance(ej.get("torn"), int) and ej["torn"] >= 0) \
            or ej.get("mine_sha256") != rp.sha256(mine.__file__):
        raise SystemExit("the export's record is not the one the merge read (written again after the merge?)")
    if ej["results_sha256"] != got or Path(ej["tree"]).resolve() != folder.resolve():
        raise SystemExit("the tree's results files are not the ones the merged book was written from")
    if ej.get("first") is not None:
        raise SystemExit("the merged book was written from the first lines of the tree only")
    return got, ej


def load_tree(folder, fg_path, public_path, max_ply, merged_path=None):
    """The tree with its values made as export_book.py write makes them. With merged_path: refuse unless the tree is
    the one the merged book was written from (the results files' sha256 in the export's .json, reached through the
    merge's .json), not held by a run, with no torn line."""
    folder = Path(os.path.expanduser(folder))
    got, ej = check_final(folder, merged_path)
    export_torn = None if ej is None else ej["torn"]
    frozen = json.loads((folder / "run.json").read_text(encoding="utf-8"))["frozen"]
    fg, fg_sha = mine.load_fg(fg_path)
    if ej is not None:
        # the tree's values are made from the same inputs as the export's (and the merge's public book is this one)
        mj = json.loads(Path(os.path.expanduser(merged_path) + ".json").read_text(encoding="utf-8"))
        pub_sha = rp.sha256(os.path.expanduser(public_path))
        same = (fg_sha == ej.get("fg_sha256"), pub_sha == ej.get("book_sha256"), pub_sha == mj.get("public_sha256"),
                max_ply == ej["rule"]["max_ply"])
        if not all(same):
            raise SystemExit(f"the inputs are not the export's / merge's (fg, public for the export, public for the merge,"
                             f" max ply): {same}")
    book = bp.load_book(public_path)
    tree = mine.Tree(frozen["side"], fg, book, max_ply, tempo=mine.tempo_for(frozen["eval_sha256"]),
                     multipv=int(frozen["options"]["MultiPV"]), node_limit=frozen["nodes"])
    if ej is not None and tree.tempo != ej["rule"]["tempo"]:
        raise SystemExit(f"tempo {tree.tempo} now, {ej['rule']['tempo']} when the book was written")
    took, torn = mine.load_results(folder / "results", tree)
    # a torn last line a resumed run left is skipped here as by the miner and the export (mine.load_results); it must be
    # the same number the export skipped
    if export_torn is not None and torn != export_torn:
        raise SystemExit(f"{torn} torn line(s) now, {export_torn} when the book was written")
    return tree, tree.values(), {"results_sha256": got, "positions": took, "torn": torn}


def games(merged, public, tree, V, rows):
    """§2: along each floodgate white game. Move numbers count from 1 (the table's exit_ply is the number of the move at
    the exit; the table's moves stop one before it). At each white move: the merged book's playable moves; the game's
    move among them keeps 1/k of the weight and the rest diverges at that move number; the game's move not among them:
    all the rest diverges. At the exit position:
    a playable move -> covers, none -> ends at the exit. Where the merged book ends before the exit: ends_with_public
    (the public book has no move there either: the game was out of the book there) or ends_early. Black's moves are
    looked at along the whole game, also after the weight is gone. Black's moves, by move number: among the tree's candidates of
    the position before, and the position after in the tree."""
    out = []
    for r in rows:
        moves, e = r["moves"].split(), int(r["exit_ply"])
        b, w = cshogi.Board(), Fraction(1)
        kinds, out_of_book, black = collections.defaultdict(Fraction), [], []
        for ply, m in enumerate(moves):
            num = ply + 1
            if b.turn == cshogi.WHITE:
                ms = playable(merged, b)
                if not w:
                    pass                             # gone: only black's moves are looked at from here
                elif not ms:
                    # the merged book ends here; where the public book ends too, the game left the book here as well
                    both = not playable(public, b)
                    kinds[("ends_with_public" if both else "ends_early", num)] += w
                    if both:
                        out_of_book.append(num)
                    w = Fraction(0)
                elif m in ms:
                    if len(ms) > 1:
                        kinds[("diverges", num)] += w * (len(ms) - 1) / len(ms)
                    w = w / len(ms)
                else:
                    kinds[("diverges", num)] += w
                    w = Fraction(0)
            else:
                n = tree.nodes.get(bp.key(b.sfen()))
                nb = b.copy()
                nb.push_usi(m)
                black.append({"move": num, "in_cands": bool(n is not None and m in n.cands),
                              "after_read": bp.key(nb.sfen()) in tree.nodes})
            b.push_usi(m)
        if w:
            kinds[("covers" if b.turn == cshogi.WHITE and playable(merged, b) else "ends_at_exit", e)] += w
        out.append({"game": r["game"], "run": r["run"], "exit_ply": e, "out_of_book_in_game": out_of_book,
                    "kinds": {f"{k}@{n}": float(x) for (k, n), x in sorted(kinds.items())},
                    "black": black})
    return out


def write(path, d):
    path = Path(os.path.expanduser(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(d, indent=1, sort_keys=True) + "\n"
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)
    return hashlib.sha256(body.encode()).hexdigest()


def summary_base(ops, base):
    side = collections.defaultdict(Fraction)
    ex = collections.defaultdict(Fraction)
    for i, (_, w) in enumerate(ops):
        s, _, ks = base[i]
        side[s] += w
        for k, x in ks.items():
            ex[(s, k)] += w * x
    return side, ex


def cmd_base(a):
    public, ops = SortedBook(a.public), openings(a.openings)
    base = walk_base(public, ops)
    side, ex = summary_base(ops, base)
    nw = sum(1 for s, _ in ex if s == "white")
    print(f"WALK_BASE openings={len(ops)} white_weight={side['white']} ({float(side['white']):.6f}) white_exits={nw} "
          f"black_weight={float(side['black']):.6f}")
    if a.expect:
        want = json.loads(Path(os.path.expanduser(a.expect)).read_text(encoding="utf-8"))
        wmap = collections.defaultdict(float)
        for s, k, _, w in want:
            wmap[(s, k)] += w
        got = {k: float(v) for k, v in ex.items()}
        bad = [k for k in set(wmap) | set(got) if abs(wmap.get(k, 0) - got.get(k, 0)) > 1e-9]
        print(f"WALK_BASE_EXPECT {'ok' if not bad else 'DIFFERS'} exits={len(got)} expected={len(wmap)} differing={len(bad)}")
        return 0 if not bad else 4
    return 0


def cmd_arm(a):
    public, merged, ops = SortedBook(a.public), SortedBook(a.merged), openings(a.openings)
    base = walk_base(public, ops)
    tree, V, tinfo = load_tree(a.tree, a.fg, a.public, a.max_ply, a.merged)
    arm = walk_arm(public, merged, tree, V, ops, base, lambda e: e + EXTEND)
    num, den = gate(ops, base, arm)
    dist = walk_arm(public, merged, tree, V, ops, base, lambda e: CAP)
    reasons = collections.defaultdict(float)
    stop_plies = collections.defaultdict(float)
    for i, (_, w) in enumerate(ops):
        if base[i][0] != "white":
            continue
        for (r, p, used), x in dist[i].items():
            tag = f"{r}{'_after_black_tree_move' if used else ''}"
            reasons[tag] += float(w * x)
            stop_plies[f"{p}:{p - base[i][1]}:{tag}"] += float(w * x)
    d = {"gate": float(num / den), "extended_weight": float(num), "denominator": float(den),
         "denominator_exact": str(den), "passes_80": passes(num, den),
         "dist_reasons_white_openings": dict(reasons),
         "dist_stop_ply_minus_e_reason": dict(sorted(stop_plies.items())),
         "tree": str(a.tree), "tree_positions": len(tree.nodes), "tempo": tree.tempo, **tinfo,
         "merged_sha256": rp.sha256(os.path.expanduser(a.merged)), "public_sha256": rp.sha256(os.path.expanduser(a.public)),
         "openings_sha256": rp.sha256(os.path.expanduser(a.openings)),
         "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    sha = write(a.out, d)
    print(f"WALK_ARM gate={d['gate']:.4f} denominator={den} passes_80={d['passes_80']} "
          f"results_sha256={hashlib.sha256(json.dumps(tinfo['results_sha256'], sort_keys=True).encode()).hexdigest()[:16]} "
          f"sha256={sha[:16]} -> {a.out}")
    return 0


def cmd_games(a):
    merged, public = SortedBook(a.merged), SortedBook(a.public)
    tree, V, tinfo = load_tree(a.tree, a.fg, a.public, a.max_ply, a.merged)
    with open(a.games, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    out = games(merged, public, tree, V, rows)
    kinds = collections.defaultdict(float)
    for g in out:
        for k, x in g["kinds"].items():
            kinds[k.split("@")[0]] += x
    sha = write(a.out, {"games": out, "kinds": dict(kinds), **tinfo,
                        "merged_sha256": rp.sha256(os.path.expanduser(a.merged))})
    print(f"WALK_GAMES n={len(out)} {json.dumps({k: round(v, 3) for k, v in sorted(kinds.items())})} sha256={sha[:16]} -> {a.out}")
    return 0


def selftest():
    H = "#YANEURAOU-DB2016 1.00\n"

    def bookfile(d, name, entries):
        lines = [H]
        for sfen, mvs in sorted(entries.items(), key=lambda x: bp.key(x[0])):
            lines.append(f"sfen {sfen}\n")
            lines += [f"{x[0]} none {x[1]} 1 {x[2] if len(x) > 2 else 1}\n" for x in mvs]
        p = Path(d) / name
        p.write_text("".join(lines), encoding="utf-8")
        return SortedBook(p)

    def pos(moves):
        b = cshogi.Board()
        for m in moves:
            b.push_usi(m)
        return b.sfen()

    with tempfile.TemporaryDirectory() as d:
        # public: from 7g7f 3c3d (the opening), black 2g2f (+20) or 6i7h (+20, a tie), then white ends after 2g2f
        pub = {pos(["7g7f", "3c3d"]): [("2g2f", 20), ("6i7h", 20), ("1g1f", 5)],
               pos(["7g7f", "3c3d", "6i7h"]): [("4c4d", -10)],
               pos(["7g7f", "3c3d", "6i7h", "4c4d"]): [("5g5f", 30)]}
        P = bookfile(d, "pub.db", pub)
        assert sorted(playable(P, cshogi.Board(pos(["7g7f", "3c3d"])))) == ["2g2f", "6i7h"]
        ops = [(["7g7f", "3c3d"], Fraction(1))]
        try:
            walk_base(P, ops)
            raise AssertionError("two (side, ply) in one opening were accepted")
        except SystemExit:
            pass
        pub[pos(["7g7f"])] = [("3c3d", 0)]
        pub[pos(["7g7f", "3c3d", "2g2f"])] = [("8c8d", -20)]
        pub[pos(["7g7f", "3c3d", "2g2f", "8c8d"])] = [("2f2e", 10)]
        P = bookfile(d, "pub2.db", pub)
        base = walk_base(P, ops)
        assert base[0][0] == "white" and base[0][1] == 5, base                 # both lines: white to move at ply 5
        # the turned-round lookup: a white position found as the black one turned round
        b = cshogi.Board(pos(["7g7f"]))
        fl = cshogi.Board(bp.flip_sfen(b.sfen()) + " 1")
        P2 = bookfile(d, "flip.db", {fl.sfen(): [(bp.flip_move("3c3d"), 7)]})
        assert playable(P2, b) == ["3c3d"]
        # a white move below -140 is not played
        P3 = bookfile(d, "low.db", {pos(["7g7f"]): [("3c3d", -141)]})
        assert playable(P3, cshogi.Board(pos(["7g7f"]))) == []
        # the engine's order: by count, then value; the bound is the first one's value (count 9, value 10 first)
        P4 = bookfile(d, "count.db", {pos(["7g7f"]): [("8c8d", 20, 1), ("3c3d", 10, 9)]})
        assert sorted(playable(P4, cshogi.Board(pos(["7g7f"])))) == ["3c3d", "8c8d"]
        # special move strings are skipped (not an error), also in a turned-round entry
        P5 = bookfile(d, "none.db", {fl.sfen(): [("none", 50), (bp.flip_move("3c3d"), 7)]})
        assert playable(P5, b) == ["3c3d"]
        # why: no book / below the limit
        assert playable(P3, cshogi.Board(pos(["7g7f"])), why=True) == ([], "below_limit")
        assert playable(P, cshogi.Board(pos(["9g9f"])), why=True) == ([], "no_book")
        # arm: white on a merged book that goes on 1 ply more on the 2g2f line, then 2c2d after black's tree move
        L5 = ["7g7f", "3c3d", "2g2f", "8c8d", "2f2e"]
        mer = dict(pub)
        mer[pos(L5)] = [("8d8e", 0)]
        mer[pos(L5 + ["8d8e", "2e2d"])] = [("2c2d", 0)]
        M = bookfile(d, "mer.db", mer)
        P6 = bookfile(d, "pub6.db", dict(pub, **{pos(L5 + ["8d8e", "2e2d", "2c2d"]): [("2h2d", 100)]}))

        class NoTree:
            nodes = {}
        arm = walk_arm(P6, M, NoTree(), {}, ops, base, lambda e: e + 2)
        # 2g2f line (1/2): white 8d8e at 5, black at 6 has no public move and no tree -> stops at 6 (< 7)
        # 6i7h line (1/2): white has no book at 5
        assert arm[0] == {("black_not_in_tree", 6, False): Fraction(1, 2), ("white_no_book", 5, False): Fraction(1, 2)}, arm
        assert gate(ops, base, arm) == (0, 1)
        # with a tree: black's position at 6 is read (its best line 2e2d); white 2c2d (merged), black back on the
        # public book (2h2d), white has no book at 9
        t = mine.Tree("white", {}, tempo=0)
        t.add(mine._res(L5 + ["8d8e"], [("2e2d", 50), ("1g1f", 10)]))
        V = t.values()
        for cap, want in ((8, ("reached", 8, True)), (9, ("reached", 9, True)), (11, ("white_no_book", 9, True))):
            got = walk_arm(P6, M, t, V, ops, base, lambda e, c=cap: c)
            assert got[0] == {want: Fraction(1, 2), ("white_no_book", 5, False): Fraction(1, 2)}, (cap, got)
        # e + 10 is reached exactly / not: the gate counts only "reached"
        got = walk_arm(P6, M, t, V, ops, base, lambda e: e + 4)          # 9: reached
        assert gate(ops, base, got) == (Fraction(1, 2), 1)
        got = walk_arm(P6, M, t, V, ops, base, lambda e: e + 5)          # 10: white ends at 9 first
        assert gate(ops, base, got) == (0, 1)
        # games: move numbers from 1; a tie at move 2 keeps half on the game's move
        M2 = bookfile(d, "mer2.db", dict(mer, **{pos(["7g7f"]): [("3c3d", 0), ("8c8d", 0)]}))
        rows = [{"game": "1", "run": "x", "exit_ply": "6", "moves": "7g7f 3c3d 2g2f 8c8d 2f2e"},
                {"game": "2", "run": "x", "exit_ply": "6", "moves": "7g7f 3c3d 2g2f 4a3b 2f2e"}]
        g = games(M2, P, t, V, rows)
        assert g[0]["kinds"] == {"covers@6": 0.5, "diverges@2": 0.5}, g[0]
        assert g[1]["kinds"] == {"diverges@2": 0.5, "diverges@4": 0.5}, g[1]
        assert [x["move"] for x in g[0]["black"]] == [1, 3, 5]
        assert [x["move"] for x in g[1]["black"]] == [1, 3, 5]          # black looked at after white left too
        # both books end before the exit (the game was out of the book there): ends_with_public, not covers
        M3 = bookfile(d, "mer3.db", {k: v for k, v in mer.items() if k != pos(["7g7f", "3c3d", "2g2f"])})
        P7 = bookfile(d, "pub7.db", {k: v for k, v in pub.items() if k != pos(["7g7f", "3c3d", "2g2f"])})
        g = games(M3, P7, t, V, rows[:1])
        assert g[0]["kinds"] == {"ends_with_public@4": 1.0} and g[0]["out_of_book_in_game"] == [4], g[0]
        # the gate's line: 4/5 passes, just below does not
        assert passes(Fraction(4), Fraction(5)) and not passes(Fraction(4) - Fraction(1, 10 ** 9), Fraction(5))
        assert EXTEND == 10
        # the chain from the tree to the merged book
        tf = Path(d) / "tree"
        (tf / "results").mkdir(parents=True)
        (tf / "results" / "a.jsonl").write_text("x\n", encoding="utf-8")
        mined, merged = Path(d) / "m2.db", Path(d) / "user_book3.db"

        def chain():
            mined.write_text("mined\n", encoding="utf-8")
            merged.write_text("merged\n", encoding="utf-8")
            Path(str(mined) + ".json").write_text(json.dumps({"tree": str(tf), "first": None, "torn": 0,
                                                              "results_sha256": results_sha(tf),
                                                              "book_file_sha256": rp.sha256(mined),
                                                              "mine_sha256": rp.sha256(mine.__file__)}), encoding="utf-8")
            Path(str(merged) + ".json").write_text(json.dumps({"mined": str(mined), "sha256": rp.sha256(merged),
                                                              "mined_sha256": rp.sha256(mined),
                                                              "mined_meta_sha256": rp.sha256(str(mined) + ".json")}),
                                                  encoding="utf-8")
        chain()
        assert check_final(tf, str(merged))[0] == results_sha(tf)
        spoils = {"results": lambda: (tf / "results" / "a.jsonl").write_text("x\ny\n", encoding="utf-8"),
                  "lock": lambda: (tf / "lock").mkdir(),
                  "merged again": lambda: merged.write_text("merged 2\n", encoding="utf-8"),
                  "mined again": lambda: mined.write_text("mined 2\n", encoding="utf-8"),
                  "export record again": lambda: Path(str(mined) + ".json").write_text(
                      Path(str(mined) + ".json").read_text(encoding="utf-8").replace('"torn": 0', '"torn": 0 '),
                      encoding="utf-8"),
                  "torn null": lambda: (Path(str(mined) + ".json").write_text(
                      Path(str(mined) + ".json").read_text(encoding="utf-8").replace('"torn": 0', '"torn": null'),
                      encoding="utf-8"), Path(str(merged) + ".json").write_text(json.dumps(dict(
                          json.loads(Path(str(merged) + ".json").read_text(encoding="utf-8")),
                          mined_meta_sha256=rp.sha256(str(mined) + ".json"))), encoding="utf-8")),
                  "another mine.py": lambda: (Path(str(mined) + ".json").write_text(
                      Path(str(mined) + ".json").read_text(encoding="utf-8").replace(rp.sha256(mine.__file__), "0" * 64),
                      encoding="utf-8"), Path(str(merged) + ".json").write_text(json.dumps(dict(
                          json.loads(Path(str(merged) + ".json").read_text(encoding="utf-8")),
                          mined_meta_sha256=rp.sha256(str(mined) + ".json"))), encoding="utf-8"))}
        for name, spoil in spoils.items():
            (tf / "results" / "a.jsonl").write_text("x\n", encoding="utf-8")
            if (tf / "lock").exists():
                (tf / "lock").rmdir()
            chain()
            spoil()
            try:
                check_final(tf, str(merged))
                raise AssertionError(f"a chain that does not hold was accepted ({name})")
            except SystemExit:
                pass
        # a "//" line in a book is not a move
        P8 = bookfile(d, "cm.db", {fl.sfen(): [("//", 0), (bp.flip_move("3c3d"), 7)]})
        assert playable(P8, b) == ["3c3d"]
    print("BOOKWALK_SELFTEST ok")
    return 0


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base")
    b.add_argument("--public", required=True)
    b.add_argument("--openings", required=True)
    b.add_argument("--expect")
    r = sub.add_parser("arm")
    g = sub.add_parser("games")
    for p in (r, g):
        p.add_argument("--public", required=True)
        p.add_argument("--merged", required=True)
        p.add_argument("--tree", required=True)
        p.add_argument("--fg", required=True)
        p.add_argument("--max-ply", type=int, required=True)
        p.add_argument("--out", required=True)
    r.add_argument("--openings", required=True)
    g.add_argument("--games", required=True)
    a = ap.parse_args()
    return {"base": cmd_base, "arm": cmd_arm, "games": cmd_games}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
