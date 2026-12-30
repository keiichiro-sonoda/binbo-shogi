#!/usr/bin/env python3
"""Write a tree of mine.py as a YaneuraOu book file, and check that the engine plays it
(reports/task300_book_mine.md §7 (a), §9 (1)).

  write     the tree (the first --first result lines, or all) -> <out> (YANEURAOU-DB2016) and <out>.json (what it was
            made from: the results files' sha256, the rule's numbers, this tool's and mine.py's sha256, the counts).
            One entry per position of the book's side ("own") that a game can come to while our side plays the
            tree's best move and the opponent plays any move whose position was read:
                sfen <board> <side to move> <hands> <ply + 1>
                <best move> <the opponent's best reply by the tree, or none> <value> <depth> 1
            value  the tree's value of the move, from the side to move (TEMPO is already off, as in the tree).
            depth  plies the book still knows from here: 1 = only this move (the position after it is not in the
                   tree, or the tree stops there), 2 = this move and the opponent's best reply, 2 + (the depth of
                   the entry after that reply) when there is one. Positions count at whatever ply the tree read
                   them, as the engine looks them up (IgnoreBookPly). The engine's BookDepthLimit drops entries
                   below a limit.
            Not written: positions the tree stops at (|value| above mine.EVAL_LIMIT, ply mine.MAX_PLY and later),
            and with --unread-best skip the positions whose best move is one whose child was not read.
            The entries are sorted by their sfen text (BookOnTheFly needs that). Same tree, same bytes.
  check     start the engine with the book and ask it for a move in a sample of the entries, in the same positions
            turned round (the other side to move), and in positions after a book move (not entries). A book move
            comes back without a search (an info line says nodes 0 and none says more) and is the entry's move
            (turned round for a turned-round position) exactly when the position, or with --flipped true (the
            engine's FlippedBook) the turned-round position, is an entry whose value is at least the limit of the
            side to move (--white-limit / --black-limit) and whose depth is at least --depth-limit; otherwise the
            engine searches. Both with BookOnTheFly false and true. rc 1 when anything differs or an answer has
            no nodes. Light: one engine, one thread, a few thousand nodes for the positions it has to search.
            With FlippedBook true a book for one side also answers for the other side in turned-round positions
            (the same position by symmetry, e.g. after a lost tempo): use --flipped false to keep it to its side.
  selftest  no engine: a made-up tree, written, read back and compared.

    $VENV_PY -I experiments/book_mine/export_book.py write --tree <tree> --fg <fg_index.json> --book <public book> \
        --out <dir>/user_book2.db
    $VENV_PY -I experiments/book_mine/export_book.py check --db <dir>/user_book2.db

No network. The public book and the records are inputs of the tree's rule only (candidates, weights), as in mine.py;
nothing of them is copied into the output except moves the tree itself chose by its own values.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mine  # noqa: E402

bp, rp = mine.bp, mine.rp
HEADER = "#YANEURAOU-DB2016 1.00"
NAMES = ("standard_book.db", "yaneura_book1.db", "yaneura_book2.db", "yaneura_book3.db", "yaneura_book4.db",
         "user_book1.db", "user_book2.db", "user_book3.db")     # the engine's BookFile takes only these
DATA = Path(os.environ.get("DATA_ROOT", str(Path.home() / "binbo-shogi-data")))
ENGINE = DATA / "engines/yaneuraou_wide/wide-avx2"
EVAL_DIR = DATA / "eval_dirs/task294_fin_full-both-e10-fx"


def entries(tree, unread_best="write"):
    """([(key, ply, move, ponder, value, depth, child read)], counts) of the book the tree gives (see the top)."""
    N = tree.nodes
    V = tree.values()
    best = {k: tree.best_move(n, V)[0] for k, n in N.items()}

    def live(n):
        return n.ply < tree.max_ply and abs(V[n.key]) <= mine.EVAL_LIMIT

    # the positions a game can come to, by their key alone (the engine looks them up so: IgnoreBookPly), whatever
    # ply the tree read them at: our side plays the tree's best move, the opponent any move whose position was read
    seen, todo = set(), [mine.START_KEY] if mine.START_KEY in N else []
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        n = N[k]
        if not live(n):
            continue
        for m in ([best[k]] if n.own else n.cands):
            ck = n.kids[m][0]
            if ck in N and ck not in seen:
                todo.append(ck)
    own = [N[k] for k in sorted(seen) if N[k].own]
    counts = {"own_reached": len(own), "stopped": sum(not live(n) for n in own), "unread_best": 0, "skipped_unread": 0}
    chosen = {}
    for n in own:
        if not live(n):
            continue
        read = n.kids[best[n.key]][0] in N               # the book goes on there (at whatever ply it was read)
        counts["unread_best"] += not read
        if not read and unread_best == "skip":
            counts["skipped_unread"] += 1
            continue
        chosen[n.key] = n
    # The depth and the reply go by the position alone, as the engine looks an entry up (IgnoreBookPly): the position
    # after our move, and the entry after the opponent's reply, count at whatever ply the tree read them, and so does
    # "child read". (The value stays the tree's own: there only the position one ply on counts.)
    # A line that comes back to itself: every entry of the lap knows one lap, entries before it that much more.
    step = {}                                    # entry -> (plies it knows by itself, the reply, the entry after it)
    for k, n in chosen.items():
        c = N.get(n.kids[best[k]][0])
        if c is not None and live(c):
            k2 = c.kids[best[c.key]][0]
            step[k] = (2, best[c.key], k2 if k2 in chosen else None)
        else:
            step[k] = (1, "none", None)
    depth = {}
    for k0 in sorted(chosen):                    # every entry has one next entry at most: walk, then fill backwards
        path, k = [], k0
        while k is not None and k not in depth and k not in path:
            path.append(k)
            k = step[k][2]
        if k is not None and k not in depth:     # the line comes back to itself: one lap for every entry of the lap
            lap = path[path.index(k):]
            for x in lap:
                depth[x] = 2 * len(lap)
            path = path[:path.index(k)]
        for x in reversed(path):
            nxt = step[x][2]
            depth[x] = step[x][0] + (depth[nxt] if nxt is not None else 0)
    out = []
    for k in sorted(chosen):
        n, m = chosen[k], best[k]
        value = tree.move_value(n, m, V)
        assert isinstance(value, int) and value == V[k], (k, value)
        out.append((k, n.ply, m, step[k][1], value, depth[k], n.kids[m][0] in N))   # the book goes on there
    out.sort()
    counts["entries"] = len(out)
    return out, counts


def book_text(ents):
    lines = [HEADER]
    for key, ply, m, ponder, value, d, _ in ents:
        lines += [f"sfen {key} {ply + 1}", f"{m} {ponder} {value} {d} 1"]
    return "\n".join(lines) + "\n"


def read_db(path):
    """{key: (ply, move, value, depth)} of a file this tool wrote (one move per position)."""
    return parse_db(Path(path).read_text(encoding="utf-8"))


def parse_db(text):
    """read_db's parser. ValueError for a position without its move line, with two, or for a cut line."""
    out, cur = {}, None
    lines = text.split("\n")
    if lines[0] != HEADER or lines[-1] != "":
        raise ValueError("the header or the last line end is missing")
    for line in lines[1:-1]:
        t = line.split()
        if line.startswith("sfen "):
            if cur is not None and cur[0] not in out:
                raise ValueError(f"no move for {cur[0]}")
            if len(t) != 5:
                raise ValueError(f"a cut sfen line: {line}")
            cur = (" ".join(t[1:4]), int(t[4]))
            if cur[0] in out:
                raise ValueError(f"the position is there twice: {cur[0]}")
        else:
            if cur is None or cur[0] in out or len(t) != 5:
                raise ValueError(f"a move line that does not fit: {line}")
            out[cur[0]] = (cur[1], t[0], int(t[2]), int(t[3]))
    if cur is not None and cur[0] not in out:
        raise ValueError(f"no move for {cur[0]}")
    return out


def expect(db, key, flipped, depth_limit, white_limit, black_limit):
    """The move the engine must play from the book at the position `key` without a search, or None when it must
    search: the entry of the position itself, else (FlippedBook) the entry of the position turned round with its
    move turned round; used only when its value is at least the limit of the side to move and its depth at least
    the depth limit."""
    e, turn = db.get(key), False
    if e is None and flipped:
        e, turn = db.get(bp.key(bp.flip_sfen(key))), True
    if e is None:
        return None
    _, move, value, d = e
    if value < (white_limit if key.split()[1] == "w" else black_limit) or d < depth_limit:
        return None
    return bp.flip_move(move) if turn else move


def kind_of_answer(seen):
    """"book" when the engine answered without a search (an info line with nodes 0 and none above 0), "search" when an
    info line has nodes above 0, "unknown" when no info line gives nodes (never counted as a pass)."""
    nodes = []
    for x in seen:
        t = x.split()
        if t[:1] == ["info"] and t[1:2] != ["string"] and "nodes" in t[:-1]:
            v = t[t.index("nodes") + 1]
            if v.isdigit():
                nodes.append(int(v))
    if not nodes:
        return "unknown"
    return "search" if max(nodes) > 0 else "book"


def cmd_write(a):
    out = Path(os.path.expanduser(a.out))
    if out.name not in NAMES:
        raise SystemExit(f"the engine's BookFile takes only {', '.join(NAMES)}: name the file so")
    folder = Path(os.path.expanduser(a.tree))
    frozen = json.loads((folder / "run.json").read_text(encoding="utf-8"))["frozen"]
    fg, fg_sha = mine.load_fg(a.fg)
    book = bp.load_book(a.book) if a.book else None
    tree = mine.Tree(frozen["side"], fg, book, a.max_ply, tempo=mine.tempo_for(frozen["eval_sha256"]),
                     multipv=int(frozen["options"]["MultiPV"]), node_limit=frozen["nodes"])
    took, torn = mine.load_results(folder / "results", tree, first=a.first)
    ents, counts = entries(tree, a.unread_best)
    body = book_text(ents)
    by_ply, by_depth = {}, {}
    for _, ply, _, _, _, d, _ in ents:
        by_ply[ply] = by_ply.get(ply, 0) + 1
        by_depth[min(d, 20)] = by_depth.get(min(d, 20), 0) + 1
    meta = {"tree": str(folder), "positions": took, "torn": torn, "first": a.first, "side": frozen["side"],
            "results_sha256": {p.name: rp.sha256(p) for p in sorted((folder / "results").glob("*.jsonl"))},
            "eval_sha256": frozen["eval_sha256"], "nodes": frozen["nodes"], "rule": mine.rule() | {"max_ply": tree.max_ply, "tempo": tree.tempo},
            "fg_sha256": fg_sha, "book_sha256": rp.sha256(a.book) if a.book else None,
            "unread_best": a.unread_best, "counts": counts,
            "entries_by_ply": {str(k): by_ply[k] for k in sorted(by_ply)},
            "entries_by_depth_capped_20": {str(k): by_depth[k] for k in sorted(by_depth)},
            "tool_sha256": rp.sha256(__file__), "mine_sha256": rp.sha256(mine.__file__),
            "book_file_sha256": hashlib.sha256(body.encode()).hexdigest(), "made": time.strftime("%F %T")}
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, text in ((out, body), (out.with_name(out.name + ".json"), json.dumps(meta, indent=1, sort_keys=True) + "\n")):
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    print(f"BOOKOUT positions={took} entries={counts['entries']} own_reached={counts['own_reached']} "
          f"stopped={counts['stopped']} unread_best={counts['unread_best']} skipped_unread={counts['skipped_unread']} "
          f"tempo={tree.tempo} sha256={meta['book_file_sha256'][:16]} -> {out}")
    print("BOOKOUT by ply: " + " ".join(f"{k}:{v}" for k, v in meta["entries_by_ply"].items()))
    print("BOOKOUT by depth (20 = 20 or more): " + " ".join(f"{k}:{v}" for k, v in meta["entries_by_depth_capped_20"].items()))
    return 0


class Engine:
    """One engine process; ask() returns (best move, searched: an info line had nodes above 0)."""

    def __init__(self, path, options, limit_s):
        self.p = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, cwd=str(Path(path).parent))
        self.timer = threading.Timer(limit_s, self.p.kill)           # nothing here may hang
        self.timer.start()
        self.send("usi")
        self.until("usiok")
        for k, v in options.items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.until("readyok")
        self.send("usinewgame")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, word):
        seen = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"the engine ended before {word}")
            seen.append(line.rstrip("\n"))
            if seen[-1].split(" ")[0] == word:
                return seen

    def ask(self, key, ply, nodes):
        self.send(f"position sfen {key} {ply}")
        self.send(f"go nodes {nodes}")
        seen = self.until("bestmove")
        return seen[-1].split()[1], kind_of_answer(seen[:-1])

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()
        self.timer.cancel()


def probes(db, sample, outside):
    """The positions the engine is asked about: the sampled entries; the same positions turned round (the other
    side to move: the book answers there only with FlippedBook); positions after a book move (not entries)."""
    out = [(k, db[k][0]) for k in sample]
    out += [(bp.key(bp.flip_sfen(k)), db[k][0]) for k in sample if bp.key(bp.flip_sfen(k)) not in db]
    n = 0
    for k in sample:
        if n >= outside:
            break
        b = mine.cshogi.Board(k + " 1")
        b.push_usi(db[k][1])
        k2 = bp.key(b.sfen())
        if k2 not in db and list(b.legal_moves):
            out.append((k2, db[k][0] + 1))
            n += 1
    return out


def cmd_check(a):
    db_path = Path(os.path.expanduser(a.db)).resolve()
    db = read_db(db_path)
    if rp.sha256(a.engine) != mine.ENGINE_SHA or rp.sha256(Path(a.eval_dir) / "nn.bin") != mine.EVAL_SHA:
        raise SystemExit("the engine or the evaluation file is not the one the tree was read with")
    keys = sorted(db, key=lambda k: hashlib.sha256(k.encode()).hexdigest())
    asked = probes(db, keys if a.sample == 0 else keys[:a.sample], a.outside)
    flipped = a.flipped == "true"
    bad = 0
    for fly in ("false", "true"):
        opts = {"Threads": "1", "USI_Hash": "64", "EvalDir": str(a.eval_dir), "USI_Ponder": "false",
                "EnteringKingRule": "CSARule27", "MaxMovesToDraw": "512", "FV_SCALE": "16",
                "USI_OwnBook": "true", "BookDir": str(db_path.parent), "BookFile": db_path.name,
                "IgnoreBookPly": "true", "FlippedBook": a.flipped, "BookOnTheFly": fly, "BookMoves": "999",
                "BookEvalDiff": "0", "BookDepthLimit": str(a.depth_limit),
                "BookEvalBlackLimit": str(a.black_limit), "BookEvalWhiteLimit": str(a.white_limit)}
        e = Engine(a.engine, opts, a.limit_s)
        n = {"book": 0, "search": 0, "book_wrong_move": 0, "book_missing": 0, "book_unexpected": 0, "unknown": 0}
        via_flip = 0
        try:
            for k, ply in asked:
                want = expect(db, k, flipped, a.depth_limit, a.white_limit, a.black_limit)
                got, kind = e.ask(k, ply, a.nodes)
                if kind == "unknown":
                    n["unknown"] += 1
                elif want is None:
                    n["search" if kind == "search" else "book_unexpected"] += 1
                elif kind == "search":
                    n["book_missing"] += 1
                else:
                    n["book" if got == want else "book_wrong_move"] += 1
                    via_flip += k not in db
        finally:
            e.close()
        wrong = n["book_wrong_move"] + n["book_missing"] + n["book_unexpected"] + n["unknown"]
        bad += wrong
        print(f"BOOKCHECK on_the_fly={fly} flipped={a.flipped} depth_limit={a.depth_limit} white_limit={a.white_limit} "
              f"black_limit={a.black_limit} entries={len(db)} asked={len(asked)} "
              + " ".join(f"{k}={v}" for k, v in n.items()) + f" book_via_flip={via_flip} wrong={wrong}")
    print(f"BOOKCHECK_END db_sha256={rp.sha256(db_path)[:16]} rc={1 if bad else 0} {time.strftime('%F %T')}")
    return 1 if bad else 0


def selftest():
    res, T = mine._res, mine.TEMPO
    t = mine.Tree("white", {})
    t.add(res([], [("2g2f", 30), ("7g7f", 20), ("5i5h", 0)]))
    a = t.add(res(["2g2f"], [("8c8d", -20), ("3c3d", -40)]))
    t.add(res(["2g2f", "8c8d"], [("2f2e", 30), ("7g7f", 10)]))
    b = t.add(res(["2g2f", "8c8d", "2f2e"], [("8d8e", -32), ("4a3b", -60)]))
    c = t.add(res(["7g7f"], [("3c3d", 450), ("8c8d", 440)]))              # the tree stops here (above 400)
    # the kings go out and back: after 5b5a the position is the start position, which the tree read at ply 0
    d1 = t.add(res(["5i5h"], [("5a5b", -10)]))
    t.add(res(["5i5h", "5a5b"], [("5h5i", 10)]))
    d3 = t.add(res(["5i5h", "5a5b", "5h5i"], [("5b5a", -12)]))
    ents, counts = entries(t)
    # unread_best: only b (d3's 5b5a leads to the start position, which the book goes on from at its own ply)
    assert counts == {"own_reached": 5, "stopped": 1, "unread_best": 1, "skipped_unread": 0, "entries": 4}, counts
    by = {e[0]: e for e in ents}
    assert set(by) == {a.key, b.key, d1.key, d3.key} and c.key not in by
    # b: the best move's child was not read -> depth 1, no ponder, the line's value with TEMPO off
    assert by[b.key][1:] == (3, "8d8e", "none", -32 - T, 1, False), by[b.key]
    # a: 8c8d was read; the opponent's best reply by the tree is 2f2e (worth 32 + T to it against 10 - T), then b
    assert by[a.key][1:] == (1, "8c8d", "2f2e", -32 - T, 3, True), by[a.key]
    # d3: 5b5a leads to the start position (read at ply 0, not at ply 4): for the tree's value the child is not
    # read, but the engine finds the entry after the opponent's best move there (2g2f -> a) whatever the ply:
    # depth 2 + 3. d1 then knows 2 + 5
    assert by[d3.key][1:] == (3, "5b5a", "2g2f", -12 - T, 5, True), by[d3.key]
    assert by[d1.key][1:] == (1, "5a5b", "5h5i", -12 - T, 7, True), by[d1.key]
    assert [e[0] for e in ents] == sorted(by)
    ents2, counts2 = entries(t, "skip")
    assert counts2["skipped_unread"] == 1 and {e[0]: e[5] for e in ents2} == {a.key: 2, d1.key: 6, d3.key: 4}, ents2
    text = book_text(ents)
    assert text == book_text(entries(t)[0]) and text.startswith(HEADER + "\nsfen ")
    db = parse_db(text)
    assert db[a.key] == (2, "8c8d", -32 - T, 3) and db[b.key] == (4, "8d8e", -32 - T, 1) and len(db) == 4, db
    for cut in (text[:text.rindex("\n", 0, -1) + 1], text[:-1], text.replace(HEADER + "\n", ""),
                text + text.split("\n")[2] + "\n", text + text.split("\n")[1] + "\n"):
        # the last move line gone, no line end, no header, two moves, a position named again without a move
        try:
            parse_db(cut)
            raise AssertionError("a damaged file was read")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "user_book2.db"
        p.write_text(text, encoding="utf-8")
        assert read_db(p) == db
        pub = bp.load_book(str(p))                                # the reader of the public book reads it too
        assert pub[a.key] == [("8c8d", -32 - T, 3)] and len(pub) == 4
    # what the engine must do: the limits are those of the side to move; a turned-round position only with FlippedBook
    fa = bp.key(bp.flip_sfen(a.key))
    assert fa.split()[1] == "b" and fa not in db
    assert expect(db, a.key, True, 0, -140, 0) == "8c8d" and expect(db, a.key, False, 4, -140, 0) is None
    assert expect(db, a.key, False, 0, -20, 0) is None and expect(db, b.key, False, 2, -140, 0) is None
    assert expect(db, fa, False, 0, -140, -140) is None and expect(db, fa, True, 0, -140, -140) == bp.flip_move("8c8d")
    assert expect(db, fa, True, 0, -140, 0) is None                # black's limit, not white's
    asked = probes(db, sorted(db), 10)
    assert (fa, 2) in asked and (a.key, 2) in asked and len(asked) == 4 + 4 + 4, asked
    assert all(k not in db for k, _ in asked[4:])
    # a book answer needs an info line that says nodes 0; without any nodes it is not a pass
    assert kind_of_answer(["info depth 3 multipv 1 score cp -20 nodes 0 nps 0 time 0 pv 8c8d (100.00%)"]) == "book"
    assert kind_of_answer(["info depth 0 score cp -200 nodes 0 pv 3c3d (100.00%)",
                           "info depth 10 score cp -60 nodes 20001 nps 1 pv 8c8d"]) == "search"
    assert kind_of_answer([]) == "unknown" and kind_of_answer(["info string nodes"]) == "unknown"
    assert kind_of_answer(["info string nodes 0"]) == "unknown"
    # a line that comes back to itself: the kings go out and back and the opponent starts with 5i5h again. Both
    # entries know one lap (4 plies), whichever is looked at first
    t2 = mine.Tree("white", {})
    t2.add(res([], [("5i5h", 30)]))
    e1 = t2.add(res(["5i5h"], [("5a5b", -10)]))
    t2.add(res(["5i5h", "5a5b"], [("5h5i", 10)]))
    e3 = t2.add(res(["5i5h", "5a5b", "5h5i"], [("5b5a", -12)]))
    lap = {e[0]: (e[3], e[5]) for e in entries(t2)[0]}
    assert lap == {e1.key: ("5h5i", 4), e3.key: ("5i5h", 4)}, lap
    print("BOOKOUT_SELFTEST ok")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--tree", required=True)
    w.add_argument("--fg")
    w.add_argument("--book")
    w.add_argument("--first", type=int)
    w.add_argument("--out", required=True)
    w.add_argument("--unread-best", choices=("write", "skip"), default="write")
    w.add_argument("--max-ply", type=int, default=mine.MAX_PLY, help="the --max-ply the tree was mined with")
    c = sub.add_parser("check")
    c.add_argument("--db", required=True)
    c.add_argument("--engine", default=str(ENGINE))
    c.add_argument("--eval-dir", default=str(EVAL_DIR))
    c.add_argument("--sample", type=int, default=300)
    c.add_argument("--outside", type=int, default=30)
    c.add_argument("--nodes", type=int, default=2000)
    c.add_argument("--depth-limit", type=int, default=0)
    c.add_argument("--flipped", choices=("true", "false"), default="true")
    c.add_argument("--white-limit", type=int, default=-140)
    c.add_argument("--black-limit", type=int, default=0)
    c.add_argument("--limit-s", type=float, default=300)
    sub.add_parser("selftest")
    a = ap.parse_args()
    return {"write": cmd_write, "check": cmd_check}[a.cmd](a) if a.cmd != "selftest" else selftest()


if __name__ == "__main__":
    sys.exit(main())
