#!/usr/bin/env python3
"""Mine an opening book for one side with our own engine and evaluation (reports/task300_book_mine.md).

No games are played and nothing is judged. Positions are read one after another (one fresh single-thread engine per
position, `go nodes N` with MultiPV; the engine handling and the "last completed iteration" rule are the reviewed
ones of experiments/book/read_positions.py: imported unchanged, except that the engine is given the position itself
(`position sfen <board> <side> <hands> 1`) and not the moves that led to it, so that a reading depends on the
position alone and one result serves every move order that reaches it), and after every result the next positions
are chosen again from everything read so far. Every value in the tree is our own reading; the public book and the floodgate
records only say which moves to look at.

The tree (side = the side the book is for; "own" positions are that side's turn, "opp" the opponent's):
  value   V(position), from the side to move = the best of its candidate moves, where a move is worth -V(child) when
          the position after it was read, else the value of its MultiPV line (a candidate that is in no line and whose
          child was not read has no value yet). A position without legal moves is lost for the side to move.
          Every line value has TEMPO taken off first: a reading sees its own side to move better than the reading
          one ply later does (first lines: -28.0 and -27.7 over 24 and 17 pairs of the trial tree, plies 0-4; -16.3
          over the 1,055 pairs of the first 2,000 positions of white_v1, where it is about -26 at plies 0-4 and
          about -12 from ply 9 on), so a move whose child was read would lose about that much against a brother
          that was not. Half of it off every reading makes the two kinds of value agree on average. The results
          files keep the engine's own numbers.
  moves   own: the lines of our reading and the public book's best move. opp: the lines of our reading, the moves
          strong floodgate players played there (prep_fg.py) and the public book's best move and its runner-up within
          BOOK_DIFF.
  weight  own: 1 for the best move by value, ALT_W for the others within OWN_MARGIN of it (and for the public book's
          move while it has no value). opp: (times played on floodgate) + W_BOOK1 / W_BOOK2 for the public book's
          best / runner-up + W_OWN1 for our best line by value + W_OWN2 for our other lines within OPP_MARGIN of it,
          as shares of their sum.
  reach   1 at the start position; a position passes reach x weight to the position after each move. Nothing is
          passed on from a position whose |V| is above EVAL_LIMIT, from ply MAX_PLY, or along a move that leads back
          to a position first read at another ply.
  next    the unread positions that receive reach, most first (ties: the shorter path, then the path's text).

  run     the miner. One worker per CPU of --cpus. A result is one line appended (and synced) to
          <tree>/results/<run id>.jsonl; a start reads every results file, so the same command continues a stopped
          run. What the readings depend on (engine, evaluation file, nodes, engine options, side, the reading code)
          is frozen in <tree>/run.json at the first start and must be the same later; the rule that chooses positions and its
          inputs are written to each start's log and may differ between starts (they change the order, not a result).
          <tree>/STOP or SIGTERM: the engines are killed at once (their positions are read again by the next start)
          and the run ends (rc 3 / 143). A STOP that is still there stops the next start: remove it to continue.
          The run also ends (rc 0) when the tree holds --max-tree positions.
          Every start writes its own log <tree>/runs/<run id>.log, from MINE_TRY to MINE_END.
  status  counts of what a tree holds (no engine); --first N: of the tree as it was after its first N positions. With --fg (and --book, to have the opponent's weights exactly as
          the run has them) also: how the two kinds of value differ (child - parent, by the parent's side and the
          line's rank, in the engine's own numbers), the share of the read positions that lie on the paths of the
          best own moves only, and how many own moves a game stays in the tree when the opponent plays the moves of
          the floodgate index in proportion to how often they were played (the game leaves the tree at an opponent's
          position without indexed moves, at a move whose position was not read, beyond EVAL_LIMIT or MAX_PLY).
  selftest  a made-up engine; no network, no GPU, a few seconds.

On the Xeon (R=its data directory, the files of this directory and read_positions.py, book_probe.py copied flat into
$R/work/book_mine/code; BINBO_WORKER_DATA=$R gives the defaults of --engine and --eval-dir, BOOKMINE_PYLIB the directory
that holds cshogi when it is not installed):
    python3 -I $R/work/book_mine/code/mine.py run --tree $R/work/book_mine/white_v1 --cpus 1-27,29-55 \
        --fg $R/work/book_mine/inputs/fg_index.json --book $R/books/new_petabook233/user_book1.db
"""
import argparse
import collections
import hashlib
import inspect
import json
import os
import re
import signal
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _d in (os.environ.get("BOOKMINE_PYLIB", ""), HERE.parent / "book", HERE):
    if os.path.isdir(_d):                                 # (False, not an error, where the place cannot be looked at)
        sys.path.insert(0, str(_d))
import cshogi  # noqa: E402
import book_probe as bp  # noqa: E402
import read_positions as rp  # noqa: E402
from read_positions import last_complete, parse_info  # noqa: E402  (names the copied read_one uses)

R = Path(os.environ.get("BINBO_WORKER_DATA") or os.path.expanduser("~/binbo-shogi-data"))   # the data directory here
ENGINE = R / "engines/yaneuraou_wide/wide-avx2"                   # the Xeon's build of the judging frame
EVAL_DIR = R / "eval_dirs/task294_fin_full-both-e10-fx"           # the adopted evaluation (since 11/24)
ENGINE_SHA = "d18183f630c6fcf10a964fb483234d45f0a3dca8873363f112dfb722bb505942"
EVAL_SHA = "a04a28ca9b39c3c2cedcbd9256249d460b5527fce4b5a97693830bcb99659eb8"
# the evaluation files a tree may be read with (the tree's run.json freezes the one it was started with), and the TEMPO of
# each (report task300 §1, §12: 8 for task294; task304 §2: 8 for task299 until its own check at the first 2,000 positions)
EVAL_SHAS = {"task294_fin_full-both-e10-fx": EVAL_SHA,
             "task299_fin_dl15b-k175-x8-e8-fx": "1b1a8aff156019d451e76f9adba44e24ffdadf4d7b10b21194f6d358f0082b9d"}
TEMPO_BY_EVAL = {EVAL_SHA: 8, "1b1a8aff156019d451e76f9adba44e24ffdadf4d7b10b21194f6d358f0082b9d": 8}
EXIT_OWN_ALT = 0.3             # the "exits" stage (task304 §2): our best by the tree's values, beside the public book's move
NODES, MULTIPV, HASH_MB = 30_000_000, 4, 512
MATE = rp.MATE
TEMPO = 8                      # taken off every line value (half of what one more ply of reading takes off).
                               # 14 until the check at the first 2,000 positions (report §1, §7, §12): 8.15 there
MAX_PLY = 40                   # positions after more plies than this are not read
MAX_TREE = 20_000              # the run ends when the tree holds this many positions (report §7)
STAGES = ("wide", "book", "finish", "exits")   # which unread positions are read next (report §3; §14; task304 §2)
EVAL_LIMIT = 400               # nothing is read below a position whose value is further from 0 than this
OWN_MARGIN, ALT_W = 30, 0.05   # own side: the other moves this close to the best one get this weight
OPP_MARGIN = 30                # opponent: our other lines this close to our best line count as replies
BOOK_DIFF = 30                 # opponent: the public book's runner-up counts when it is this close to its best
W_BOOK1, W_BOOK2, W_OWN1, W_OWN2 = 3, 1, 2, 1
MIN_REACH = 1e-6               # the run ends when no unread position is reached more than this
LIMIT_S = 900                  # one position: longer than this is a failure (about 100 s are expected)
MAX_ERRORS = 20
REPLAN_S = 10                  # with positions still queued, the choice is made again at most this often
QUEUE = 2                      # positions queued per worker at one choice
POLL_S = 2.0
START_KEY = bp.key(cshogi.Board().sfen())
SIGNALLED = []


def tempo_for(eval_sha):
    """The TEMPO of the evaluation file a tree was read with (TEMPO for one not in the table: the selftest's fake)."""
    return TEMPO_BY_EVAL.get(eval_sha, TEMPO)


def rule():
    return {"tempo": TEMPO, "max_ply": MAX_PLY, "eval_limit": EVAL_LIMIT, "own_margin": OWN_MARGIN, "alt_w": ALT_W,
            "opp_margin": OPP_MARGIN, "book_diff": BOOK_DIFF, "w": [W_BOOK1, W_BOOK2, W_OWN1, W_OWN2],
            "min_reach": MIN_REACH}


def legal_usi(board):
    return {cshogi.move_to_usi(m) for m in board.legal_moves}


def row_id(key):
    return hashlib.sha1(key.encode()).hexdigest()[:16]


POSITION_OLD = '''            send("position startpos" + (" moves " + " ".join(row["moves"]) if row["moves"] else ""))
'''
POSITION_NEW = '''            send("position sfen " + row["key"] + " 1")
'''


class Reader(rp.Run):
    """rp.Run, except that read_one gives the engine the position itself (the row's key with the move number 1), not
    the moves from the start: no history, so a reading is a function of the position alone. The method below is
    rp.Run.read_one with that one line replaced (POSITION_OLD -> POSITION_NEW); the selftest compares the two texts."""

    def read_one(self, row, cpu):
        """The result dict, or None when the engine was killed for a pause or a stop; raises RuntimeError on a failure."""
        cfg = self.cfg
        try:
            p = subprocess.Popen(["taskset", "-c", str(cpu), str(cfg["engine"])], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                 cwd=str(Path(cfg["engine"]).parent))
        except OSError as e:
            with self.lock:
                self.starting -= 1
            raise RuntimeError(f"the engine did not start: {e}")
        with self.lock:
            self.starting -= 1
            if self.paused or self.stop:
                p.kill()
                p.wait()
                return None
            self.active[cpu] = (p, time.time(), row["id"])
        t0 = time.time()
        try:
            def send(x):
                p.stdin.write(x + "\n")
                p.stdin.flush()

            def until(word):
                lines = []
                for ln in p.stdout:
                    ln = ln.rstrip("\n")
                    lines.append(ln)
                    if ln.split(" ")[0] == word:
                        return lines
                return None

            send("usi")
            if until("usiok") is None:
                raise BrokenPipeError
            for k, v in cfg["options"].items():
                send(f"setoption name {k} value {v}")
            send("isready")
            if until("readyok") is None:
                raise BrokenPipeError
            send("usinewgame")
            send("position sfen " + row["key"] + " 1")
            send(f"go nodes {cfg['nodes']}")
            with self.lock:
                first, self.first_go = not self.first_go, True
            if first:
                self.log(f"BOOKREAD_FIRST_GO id={row['id']} cpu={cpu} {time.strftime('%F %T')}")
            out = until("bestmove")
            if out is None:
                raise BrokenPipeError
            send("quit")
        except (BrokenPipeError, OSError):
            p.kill()
            p.wait()
            with self.lock:
                self.active.pop(cpu, None)
                if self.paused or self.stop:
                    return None
            raise RuntimeError("the engine ended before bestmove")
        try:
            rc = p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rc = "no exit within 30 s of quit"
        with self.lock:
            self.active.pop(cpu, None)
            if (self.paused or self.stop) and rc != 0:
                return None
        if rc != 0:
            raise RuntimeError(f"the engine's exit was {rc}")
        infos = [d for d in map(parse_info, out) if d is not None]
        bm = out[-1].split()
        want = int(cfg["options"]["MultiPV"])
        block = last_complete(infos, cfg["nodes"], min(want, row.get("legal", want)))
        if len(bm) < 2 or block is None:
            raise RuntimeError(f"no completed iteration below the node limit (bestmove line {out[-1]!r})")
        final = max(d["nodes"] for d in infos)
        if final < cfg["nodes"] and block[0]["mate"] is None:
            raise RuntimeError(f"the search ended at {final} nodes, below the limit, without a mate")
        return {"id": row["id"], "moves": row["moves"], "side": row["side"], "kind": row["kind"], "ply": row["ply"],
                "reach": row["reach"], "bestmove": bm[1], "depth": block[0]["depth"], "block_nodes": block[0]["nodes"],
                "block_time_ms": block[0].get("time_ms"), "nodes": final,
                "lines": {str(d["multipv"]): {"seldepth": d.get("seldepth"), "cp": d["cp"], "mate": d["mate"],
                                              "pv": d["pv"][:12]} for d in block},
                "wall_s": round(time.time() - t0, 1), "cpu": cpu}


def reader_sha():
    """Names the code a reading depends on: read_positions.py and the method above."""
    h = hashlib.sha256(Path(rp.__file__).read_bytes())
    h.update(inspect.getsource(Reader.read_one).encode("utf-8"))
    return h.hexdigest()


class Node:
    __slots__ = ("key", "moves", "ply", "own", "lines", "raw", "line_val", "cands", "kids", "fg", "book1", "book2",
                 "depth")


class Tree:
    """Everything read so far: key -> Node. `fg` is prep_fg.py's index, `book` a book_probe book (or None)."""

    def __init__(self, side, fg=None, book=None, max_ply=MAX_PLY, tempo=TEMPO, multipv=None, node_limit=None,
                 stage="wide"):
        assert side in ("white", "black") and stage in STAGES
        self.stage = stage                         # only plan() looks at it: the values and describe() do not
        self.side, self.fg, self.book, self.max_ply, self.tempo = side, fg or {}, book, max_ply, tempo
        self.multipv = multipv                     # when given, a result must have min(multipv, legal moves) lines
        self.node_limit = node_limit               # when given, a result must have read that many nodes (or a mate)
        self.nodes = {}

    def adjusted(self, v):
        """A line's value with the side-to-move's optimism taken off (mate scores are left alone)."""
        return v - self.tempo if abs(v) < MATE - 1000 else v

    def is_own(self, ply):
        return (ply % 2 == 1) == (self.side == "white")

    def add(self, res):
        """make + put it into the tree."""
        n = self.make(res)
        self.nodes[n.key] = n
        return n

    def make(self, res):
        """Check a result against the rules of the game and the tree and return its Node (not yet in the tree).
        ValueError when it does not fit."""
        b = cshogi.Board()
        for m in res["moves"]:
            if m not in legal_usi(b):
                raise ValueError(f"the path has an illegal move {m}")
            b.push_usi(m)
        key = bp.key(b.sfen())
        if res.get("key") != key or res.get("id") != row_id(key):
            raise ValueError("the key or the id is not the one of the path's position")
        if key in self.nodes:
            raise ValueError("the position is already in the tree")
        legal = legal_usi(b)
        slots = sorted(res["lines"], key=int)
        if not slots or slots != [str(i + 1) for i in range(len(slots))]:
            raise ValueError("the lines are not numbered 1, 2, ...")
        raw = [(res["lines"][s]["pv"][0], rp.value(res["lines"][s])) for s in slots]
        if len({m for m, _ in raw}) != len(raw) or any(m not in legal for m, _ in raw):
            raise ValueError("a line starts with an illegal or repeated move")
        if self.multipv is not None and len(raw) != min(self.multipv, len(legal)):
            raise ValueError(f"{len(raw)} lines, not min(MultiPV, legal moves)")
        own = self.is_own(len(res["moves"]))
        if (res.get("ply"), res.get("side"), res.get("kind")) != (len(res["moves"]), self.side, "own" if own else "opp"):
            raise ValueError("ply, side or kind is not the one of the path")
        if not all(isinstance(res.get(k), int) and res[k] > 0 for k in ("depth", "nodes")) \
                or not all(isinstance(v, int) for _, v in raw):
            raise ValueError("depth, nodes or a value is missing")
        if self.node_limit is not None and res["nodes"] < self.node_limit and res["lines"]["1"].get("mate") is None:
            raise ValueError(f"{res['nodes']} nodes, below the limit, without a mate (the reader refuses that)")
        lines = [(m, self.adjusted(v)) for m, v in raw]
        n = Node()
        n.key, n.moves, n.ply, n.lines, n.depth = key, list(res["moves"]), len(res["moves"]), lines, res.get("depth")
        n.raw = raw
        n.own, n.line_val = own, dict(lines)
        entries = bp.lookup(self.book, b) if self.book is not None else None
        bk = [(m, v) for m, v, _ in entries or [] if m in legal]
        n.book1 = n.book2 = None
        if bk:
            n.book1, top = max(bk, key=lambda x: x[1])               # the first of the highest value
            rest = [(m, v) for m, v in bk if m != n.book1 and v >= top - BOOK_DIFF]
            if rest and not n.own:
                n.book2 = max(rest, key=lambda x: x[1])[0]
        n.fg = {} if n.own else {m: c for m, c in self.fg.get(key, {}).items() if m in legal}
        extra = sorted(({n.book1, n.book2} | set(n.fg)) - {None} - set(n.line_val))
        n.cands = [m for m, _ in lines] + extra
        n.kids = {}
        for m in n.cands:
            b.push_usi(m)
            n.kids[m] = (bp.key(b.sfen()), len(list(b.legal_moves)))
            b.pop()
        return n

    def move_value(self, n, m, V):
        """What move m is worth at n, from the side to move at n; None while nothing says."""
        ck, nleg = n.kids[m]
        if nleg == 0:
            return MATE - 1
        c = self.nodes.get(ck)
        if c is not None and c.ply == n.ply + 1:
            return -V[ck]
        return n.line_val.get(m)

    def best_move(self, n, V):
        """(the best candidate by value: the first of the highest, {move: value or None})."""
        mv = {m: self.move_value(n, m, V) for m in n.cands}
        return max((m for m in n.cands if mv[m] is not None), key=lambda m: mv[m]), mv

    def weights(self, n, V):
        """{move: weight} of the moves that are followed from n."""
        best, mv = self.best_move(n, V)
        if n.own:
            w = {best: 1.0}
            for m in n.cands:
                if m != best and (mv[m] is None or mv[m] >= mv[best] - OWN_MARGIN):
                    w[m] = ALT_W
            return w
        raw = {m: float(n.fg.get(m, 0)) for m in n.cands}
        if n.book1 is not None:
            raw[n.book1] += W_BOOK1
        if n.book2 is not None:
            raw[n.book2] += W_BOOK2
        ours = [m for m, _ in n.lines]
        best = max(ours, key=lambda m: mv[m])
        for m in ours:
            if m == best:
                raw[m] += W_OWN1
            elif mv[m] >= mv[best] - OPP_MARGIN:
                raw[m] += W_OWN2
        total = sum(raw.values())
        return {m: x / total for m, x in raw.items() if x > 0}

    def weights_book(self, n, V):
        """The "book" stage (report §14): as weights(), except that an opponent position the public book has a move
        for is followed along that book only (its best move W_BOOK1, its second W_BOOK2 when there is one)."""
        if n.own or n.book1 is None:
            return self.weights(n, V)
        raw = {n.book1: float(W_BOOK1)}
        if n.book2 is not None:
            raw[n.book2] = float(W_BOOK2)
        total = sum(raw.values())
        return {m: x / total for m, x in raw.items()}

    def weights_exits(self, n, V):
        """The "exits" stage (task304 §2): follow the public book's lines to where they end, then on as weights().
        An opponent position the public book has a move for: the records' counts + its best move W_BOOK1 + its second
        W_BOOK2 (our own lines are not added). Our position the public book has a move for: its move 1, our best by the
        tree's values EXIT_OWN_ALT more (when it is another move), candidates within OWN_MARGIN or without a value
        ALT_W each. Anywhere else: weights()."""
        if n.book1 is None:
            return self.weights(n, V)
        if n.own:
            best, mv = self.best_move(n, V)
            w = {n.book1: 1.0}
            if best != n.book1:
                w[best] = w.get(best, 0.0) + EXIT_OWN_ALT
            for m in n.cands:
                if m not in w and (mv[m] is None or mv[m] >= mv[best] - OWN_MARGIN):
                    w[m] = ALT_W
            return w
        raw = {m: float(c) for m, c in n.fg.items()}
        raw[n.book1] = raw.get(n.book1, 0.0) + W_BOOK1
        if n.book2 is not None:
            raw[n.book2] = raw.get(n.book2, 0.0) + W_BOOK2
        total = sum(raw.values())
        return {m: x / total for m, x in raw.items() if x > 0}

    def values(self):
        V = {}
        for n in sorted(self.nodes.values(), key=lambda n: -n.ply):       # deeper positions first
            V[n.key] = max(x for x in (self.move_value(n, m, V) for m in n.cands) if x is not None)
        return V

    def flow(self, V, weights):
        """({key: reach} of the read positions, {key: [reach, path, legal moves]} of the unread ones that are reached)
        when every position passes reach x weights(position)[move] on. The start position must have been read."""
        N = self.nodes
        reach, front = collections.defaultdict(float), {}
        reach[START_KEY] = 1.0
        for n in sorted(N.values(), key=lambda n: (n.ply, n.key)):
            r = reach.get(n.key, 0.0)
            if r <= 0.0 or n.ply >= self.max_ply or abs(V[n.key]) > EVAL_LIMIT:
                continue
            for m, w in weights(n).items():
                ck, nleg = n.kids[m]
                if nleg == 0:
                    continue
                c = N.get(ck)
                if c is not None:
                    if c.ply == n.ply + 1:
                        reach[ck] += r * w
                    continue
                path = n.moves + [m]
                f = front.get(ck)
                if f is None:
                    front[ck] = [r * w, path, nleg]
                else:
                    f[0] += r * w
                    if (len(path), path) < (len(f[1]), f[1]):
                        f[1] = path
        return dict(reach), front

    def plan(self):
        """(the unread positions that are reached, as rows, most-reached first; {key: reach} of the read ones)."""
        if START_KEY not in self.nodes:
            return [self.row(START_KEY, [], 1.0, len(list(cshogi.Board().legal_moves)))], {}
        V = self.values()
        if self.stage == "finish":
            return self.plan_finish(V)
        w = {"book": self.weights_book, "exits": self.weights_exits}.get(self.stage, self.weights)
        reach, front = self.flow(V, lambda n: w(n, V))
        rows = [self.row(k, p, r, nleg) for k, (r, p, nleg) in front.items()]
        rows.sort(key=lambda x: (-x["reach"], len(x["moves"]), x["moves"]))
        return rows, reach

    def plan_finish(self, V):
        """The "finish" stage (report §14). At every own position on the book's own paths (we play the tree's best
        move, the opponent as in weights(): the flow describe() counts as on_best_paths) that the tree goes on
        from, the positions after the candidates that were not read and that are the best move, within OWN_MARGIN
        of it, or without a value yet. A row's reach is that of the own position on those paths (the largest, when
        several lead to the same position), its path the smallest one. So the book's choice at such a position
        ends up as a choice between moves whose positions were all read."""
        N = self.nodes
        main, _ = self.flow(V, lambda n: {self.best_move(n, V)[0]: 1.0} if n.own else self.weights(n, V))
        found = {}
        for k, r in main.items():
            n = N[k]
            if r <= 0.0 or not n.own or n.ply >= self.max_ply or abs(V[k]) > EVAL_LIMIT:
                continue
            best, mv = self.best_move(n, V)
            for m in n.cands:
                ck, nleg = n.kids[m]
                if nleg == 0 or ck in N or (mv[m] is not None and mv[m] < mv[best] - OWN_MARGIN):
                    continue                              # a position read at another ply cannot be read again
                path = n.moves + [m]
                f = found.get(ck)
                if f is None:
                    found[ck] = [r, path, nleg]
                else:
                    f[0] = max(f[0], r)
                    if (len(path), path) < (len(f[1]), f[1]):
                        f[1] = path
        rows = [self.row(k, p, r, nleg) for k, (r, p, nleg) in found.items()]
        rows.sort(key=lambda x: (-x["reach"], len(x["moves"]), x["moves"]))
        return rows, main

    def describe(self):
        """What status prints beside the counts (see the module text): the gaps between the two kinds of value, the
        share of read positions on the best-own-move paths, the own moves a game stays in the tree."""
        N = self.nodes
        gaps = collections.defaultdict(list)          # (parent's side, rank) -> child - parent, the engine's numbers
        for n in N.values():
            for rank, (m, v) in enumerate(n.raw):
                c = N.get(n.kids[m][0])
                if c is not None and c.ply == n.ply + 1 and abs(v) < MATE - 1000 and abs(c.raw[0][1]) < MATE - 1000:
                    gaps[("own" if n.own else "opp", rank + 1)].append(-c.raw[0][1] - v)
        out = {"gaps": {f"{k[0]}{k[1]}": [len(x), round(st.mean(x), 1)] for k, x in sorted(gaps.items())}}
        if START_KEY not in N:
            return out
        V = self.values()
        main, _ = self.flow(V, lambda n: {self.best_move(n, V)[0]: 1.0} if n.own else self.weights(n, V))
        out["on_best_paths"] = sum(1 for x in main.values() if x > 0)

        def played(n):
            if n.own:
                return {self.best_move(n, V)[0]: 1.0}
            total = sum(n.fg.values())
            return {m: c / total for m, c in n.fg.items()}
        games, _ = self.flow(V, played)
        stay = collections.defaultdict(float)
        for k, x in games.items():
            if N[k].own and N[k].ply < self.max_ply and abs(V[k]) <= EVAL_LIMIT:
                stay[N[k].ply] += x
        out["stay_moves"] = sum(stay.values())          # not rounded: report §7 compares its growth with 0.5
        out["stay_by_ply"] = {p: round(stay[p], 3) for p in sorted(stay)}

        def by_book(n):                               # the opponent plays the public book and nothing else
            if n.own:
                return {self.best_move(n, V)[0]: 1.0}
            return self.weights_book(n, V) if n.book1 is not None else {}
        booked, _ = self.flow(V, by_book)
        out["stay_book_moves"] = sum(x for k, x in booked.items()
                                     if N[k].own and N[k].ply < self.max_ply and abs(V[k]) <= EVAL_LIMIT)
        return out

    def row(self, key, path, reach, nleg):
        return {"id": row_id(key), "key": key, "moves": path, "side": self.side,
                "kind": "own" if self.is_own(len(path)) else "opp", "ply": len(path), "reach": reach, "legal": nleg}


def load_results(folder, tree, log=None, first=None):
    """Put every result line of <folder>/*.jsonl into the tree (files in name order = the order of the starts, lines
    in the order they were written). A last line without its line end is what a kill left behind and is skipped;
    any other line that does not fit raises ValueError. With `first`, only that many lines are taken (the tree as
    it was after its first `first` positions). Returns (lines taken, torn lines skipped)."""
    took = torn = 0
    folder = Path(folder)
    for p in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
        body = p.read_bytes().decode("utf-8")
        parts = body.split("\n")
        if parts[-1] != "":
            torn += 1
            if log:
                log(f"MINE_TORN {p.name}: a last line without its end is skipped")
        for i, x in enumerate(parts[:-1]):
            if first is not None and took >= first:
                return took, torn
            try:
                tree.add(json.loads(x))
            except (ValueError, KeyError, TypeError, IndexError) as e:
                raise ValueError(f"{p} line {i + 1}: {e}")
            took += 1
    return took, torn


class Miner:
    def __init__(self, tree, out, cfg, cpus, log, sink, max_new=None, min_reach=MIN_REACH, max_tree=None):
        self.tree, self.out, self.cpus, self.log, self.sink = tree, Path(out), cpus, log, sink
        self.r = Reader([], out, cfg, cpus, log)          # the engine side: read_one, the active engines, kill_all
        self.broken = False                               # the results file could not be written: nothing more is
        self.lock = threading.Lock()                      # the tree, the queue and the results file
        self.queue, self.inflight, self.failed = [], {}, set()
        self.dirty, self.last_plan = True, 0.0
        self.max_new, self.min_reach, self.max_tree = max_new, min_reach, max_tree
        self.new = self.errors = 0
        self.front = self.plans = 0
        self.t0 = time.time()
        self.ended = None                                 # why no more positions are handed out
        self.left = None                                  # set when the run ends: see run()

    def replan(self):
        rows, _ = self.tree.plan()
        self.front = len(rows)
        self.queue = [x for x in rows if x["reach"] > self.min_reach and x["key"] not in self.inflight
                      and x["key"] not in self.failed][:QUEUE * len(self.cpus)]
        self.dirty, self.last_plan = False, time.time()
        self.plans += 1

    def take(self):
        """A row to read, "wait", or None (this worker ends)."""
        with self.lock:
            if self.r.stop or self.broken:
                return None
            full = self.max_tree is not None and len(self.tree.nodes) + len(self.inflight) >= self.max_tree
            if full or (self.max_new is not None and self.new + len(self.inflight) >= self.max_new):
                if not self.inflight:
                    self.ended = self.ended or ("cap" if full else "limit")
                    return None
                return "wait"
            if self.dirty and (not self.queue or time.time() - self.last_plan >= REPLAN_S):
                self.replan()
            while self.queue:
                row = self.queue.pop(0)
                k = row["key"]
                if k in self.inflight or k in self.tree.nodes or k in self.failed:
                    continue
                self.inflight[k] = row
                return row
            if not self.inflight and not self.dirty:
                self.ended = self.ended or "empty"
                return None
            return "wait"

    def worker(self, cpu):
        try:
            self.work(cpu)
        except Exception as e:                            # unforeseen: say so and end the run (rc 1)
            self.log(f"MINE_WORKER_DIED cpu={cpu} {type(e).__name__}: {e}")
            with self.lock:
                self.broken, self.ended = True, self.ended or "died"
            with self.r.lock:
                self.r.stop = True
            self.r.kill_all()

    def work(self, cpu):
        while True:
            row = self.take()
            if row is None:
                return
            if row == "wait":
                time.sleep(0.5)
                continue
            with self.r.lock:
                self.r.starting += 1
            try:
                res = self.r.read_one(row, cpu)
            except RuntimeError as e:
                self.fail(row, str(e))
                continue
            if res is None:                               # killed for a stop: the next start reads it again
                with self.lock:
                    self.inflight.pop(row["key"], None)
                continue
            res["key"], res["at"] = row["key"], time.strftime("%F %T")
            bad = n = total = None
            with self.lock:                               # checked, written and synced, then put into the tree
                self.inflight.pop(row["key"], None)
                if self.broken:
                    continue
                try:
                    node = self.tree.make(res)
                    self.sink(res)
                except ValueError as e:
                    bad = f"the result does not fit the tree: {e}"
                    too_many = self.failed_locked(row)
                except OSError as e:                      # nothing is appended after this (a cut line may be there;
                    self.broken, self.ended, bad = True, "write", e     # a whole one is a checked result)
                else:
                    self.tree.nodes[node.key] = node
                    self.new += 1
                    self.dirty = True
                    n, total = self.new, len(self.tree.nodes)
            if isinstance(bad, OSError):
                self.log(f"MINE_WRITE_FAILED id={row['id']} {bad}")
                with self.r.lock:
                    self.r.stop = True
                self.r.kill_all()
                return
            if bad:
                self.report_failure(row, bad, too_many)
                continue
            if n % 100 == 0:
                el = time.time() - self.t0
                self.log(f"MINE_PROGRESS new={n} tree={total} errors={self.errors} unread_reached={self.front} "
                         f"choices={self.plans} elapsed_h={el / 3600:.2f} per_h={n / el * 3600:.0f} "
                         f"ply={row['ply']} reach={row['reach']:.3g} {time.strftime('%F %T')}")

    def failed_locked(self, row):
        """With self.lock held: the position is given back and marked failed in one step (it is not handed out again
        in this run). True when that was one failure too many."""
        self.inflight.pop(row["key"], None)
        self.failed.add(row["key"])
        self.errors += 1
        self.dirty = True
        if self.errors >= MAX_ERRORS:
            self.ended = self.ended or "errors"
            return True
        return False

    def report_failure(self, row, why, too_many):
        try:
            rp.write_json(self.out / "errors" / f"{row['id']}.{int(time.time() * 1000)}.json",
                          {"id": row["id"], "key": row["key"], "moves": row["moves"], "error": why})
        except OSError as e:                              # the position is counted all the same
            self.log(f"MINE_ERROR_FILE_FAILED {e}")
        self.log(f"MINE_ERROR id={row['id']} ply={row['ply']} {why}")
        if too_many:
            with self.r.lock:
                self.r.stop = True
            self.r.kill_all()

    def fail(self, row, why):
        with self.lock:
            too_many = self.failed_locked(row)
        self.report_failure(row, why, too_many)

    def run(self, poll=None, limit_s=LIMIT_S):
        """1: the results file could not be written, a worker died, or a position failed (it is left unread; the run
        goes on until MAX_ERRORS of them) - also when a STOP or a signal came on top of it; else 3: stopped by the
        STOP file or a signal; else 0: no unread position is left above the reach limit, or --max-new or --max-tree
        was reached."""
        poll = POLL_S if poll is None else poll
        stopf, asked = self.out / "STOP", False
        threads = [threading.Thread(target=self.worker, args=(c,), daemon=True) for c in self.cpus]
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            if stopf.exists() or SIGNALLED:
                with self.r.lock:
                    asked = asked or not self.r.stop
                    self.r.stop = True
                self.r.kill_all()
            now = time.time()
            with self.r.lock:
                late = [(c, p, i) for c, (p, t, i) in self.r.active.items() if now - t > limit_s]
            for c, p, i in late:                          # the worker sees the pipe close and records the failure
                self.log(f"MINE_TIMEOUT id={i} cpu={c}")
                try:
                    p.kill()
                except OSError:
                    pass
            time.sleep(poll)
        # what is left on the final tree, by this start's stage: the unread positions the plan still holds above the
        # reach limit (the last replan may be older than the last positions read, and counts every row)
        self.left = sum(1 for x in self.tree.plan()[0]
                        if x["reach"] > self.min_reach and x["key"] not in self.failed)
        if self.ended in ("write", "died", "errors") or self.errors:
            return 1
        if asked:
            return 3
        return 0 if self.ended in ("empty", "limit", "cap") else 1


def load_fg(path):
    """(index, sha256) of prep_fg.py's file; ({}, None) without a path."""
    if not path:
        return {}, None
    body = Path(path).read_bytes()
    return json.loads(body.decode("utf-8"))["index"], hashlib.sha256(body).hexdigest()


def cmd_run(a, say=print, engine_sha=ENGINE_SHA, eval_sha=None):
    out = Path(a.tree)
    out.mkdir(parents=True, exist_ok=True)
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}.{os.getpid()}.{int(time.time() * 1000) % 1000:03d}"
    own = out / "runs" / f"{run_id}.log"
    own.parent.mkdir(exist_ok=True)

    def log(x):
        try:
            with open(own, "a", encoding="utf-8") as f:
                f.write(x + "\n")
        except OSError:
            pass
        say(x)
    log(f"MINE_TRY run={run_id} tree={out} side={a.side} cpus={a.cpus} nodes={a.nodes} multipv={a.multipv} "
        f"{time.strftime('%F %T')}")
    lockdir, locked, rc, sink_f = out / "lock", False, "error", None
    try:
        cpus = rp.parse_cpus(a.cpus)
        got = (rp.sha256(a.engine), rp.sha256(Path(a.eval_dir) / "nn.bin"))
        if got[0] != engine_sha or got[1] not in ({eval_sha} if eval_sha else set(EVAL_SHAS.values())):
            raise SystemExit("the engine or the evaluation file is not the registered one")
        frozen = {"side": a.side, "engine_sha256": got[0], "eval_sha256": got[1], "nodes": a.nodes,
                  "options": rp.options(a.eval_dir, a.hash, a.multipv), "reader_sha256": reader_sha()}
        try:
            lockdir.mkdir()
        except FileExistsError:
            raise SystemExit(f"{lockdir} exists: another run is on this tree (or one was killed: remove it by hand)")
        locked = True
        if (out / "STOP").exists():
            log(f"MINE_STOPPED the STOP file is there at the start: remove {out / 'STOP'} to continue")
            rc = 3
            return rc
        rec = out / "run.json"
        if rec.exists():
            if json.loads(rec.read_text(encoding="utf-8"))["frozen"] != frozen:
                raise SystemExit(f"{rec} was made with other settings; a continuation needs the same ones")
        else:
            rp.write_json(rec, {"frozen": frozen, "started": time.strftime("%F %T")})
        fg, fg_sha = load_fg(a.fg)
        book, book_sha = (bp.load_book(a.book), rp.sha256(a.book)) if a.book else (None, None)
        stage = getattr(a, "stage", "wide")
        tree = Tree(a.side, fg, book, a.max_ply, tempo=tempo_for(frozen["eval_sha256"]), multipv=a.multipv,
                    node_limit=a.nodes, stage=stage)
        try:
            have, torn = load_results(out / "results", tree, log)
        except ValueError as e:
            raise SystemExit(f"a results file does not fit: {e}")
        here = out / "results" / f"{run_id}.jsonl"
        here.parent.mkdir(exist_ok=True)
        sink_f = open(here, "a", encoding="utf-8")

        def sink(res):
            sink_f.write(json.dumps(res, ensure_ascii=False) + "\n")
            sink_f.flush()
            os.fsync(sink_f.fileno())
        log(f"MINE_START run={run_id} already={have} torn={torn} workers={len(cpus)} cpus={a.cpus} nodes={a.nodes} "
            f"multipv={a.multipv} hash_mb={a.hash} max_new={a.max_new} max_tree={a.max_tree} rule={json.dumps(rule() | {'max_ply': a.max_ply, 'stage': stage, 'tempo': tree.tempo})} "
            f"fg_sha256={(fg_sha or 'none')[:16]} fg_positions={len(fg)} book_sha256={(book_sha or 'none')[:16]} "
            f"book_positions={len(book) if book is not None else 0} code_sha256={rp.sha256(__file__)[:16]} "
            f"reader_sha256={frozen['reader_sha256'][:16]} up_since={rp.uptime_since().replace(' ', 'T')} "
            f"{time.strftime('%F %T')}")
        miner = Miner(tree, out, {"engine": a.engine, "options": frozen["options"], "nodes": a.nodes}, cpus, log,
                      sink, a.max_new, max_tree=a.max_tree)
        rc = miner.run()
        rc = 143 if rc == 3 and SIGNALLED else rc
        try:
            same = (rp.sha256(a.engine), rp.sha256(Path(a.eval_dir) / "nn.bin")) == got
        except OSError:
            same = False
        if not same:                                      # a failure, whatever else ended the run
            log("MINE_FILES_CHANGED the engine or the evaluation file is not the one of the start any more")
            rc = 1
        log(f"MINE_STOP_REASON run={run_id} why={miner.ended or ('stop' if rc in (3, 143) else 'unknown')} "
            f"new={miner.new} tree={len(tree.nodes)} errors={miner.errors} unread_reached={miner.front} left={miner.left} "
            f"{time.strftime('%F %T')}")
        return rc
    except SystemExit as e:
        rc = f"refused: {e}"
        raise
    finally:
        if sink_f is not None:
            try:
                sink_f.close()
            except OSError as e:                          # (after a failed write the close fails again)
                log(f"MINE_CLOSE_FAILED {e}")
                rc = 1 if rc in (0, 3, 143) else rc
        log(f"MINE_END run={run_id} rc={rc} {time.strftime('%F %T')}")
        if locked:
            lockdir.rmdir()


def cmd_status(a):
    out = Path(a.tree)
    fg, _ = load_fg(a.fg)
    frozen = json.loads((out / "run.json").read_text(encoding="utf-8"))["frozen"]
    tree = Tree(frozen["side"], fg, bp.load_book(a.book) if a.book else None, getattr(a, "max_ply", MAX_PLY),
                tempo=tempo_for(frozen["eval_sha256"]), multipv=int(frozen["options"]["MultiPV"]), node_limit=frozen["nodes"])
    have, torn = load_results(out / "results", tree, first=a.first)
    per_run = {p.name[:-6]: sum(1 for x in p.read_bytes().split(b"\n")[:-1])
               for p in sorted((out / "results").glob("*.jsonl"))}
    by_ply = collections.Counter(n.ply for n in tree.nodes.values())
    own = sum(n.own for n in tree.nodes.values())
    depths = [n.depth for n in tree.nodes.values() if n.depth is not None]
    errs = len(list((out / "errors").glob("*.json"))) if (out / "errors").is_dir() else 0
    runs = sorted((out / "runs").glob("*.log"))
    print(f"MINE_STATUS tree={out} first={a.first} positions={have} own={own} opp={have - own} torn={torn} error_files={errs} "
          f"starts={len(runs)} depth_median={st.median(depths) if depths else None} "
          f"lock={'yes' if (out / 'lock').exists() else 'no'} stop_file={'yes' if (out / 'STOP').exists() else 'no'} "
          f"deepest_ply={max(by_ply) if by_ply else None}")
    print("by ply: " + " ".join(f"{p}:{by_ply[p]}" for p in sorted(by_ply)))
    if a.fg:
        d = tree.describe()
        stay = d.get("stay_moves")
        print(f"MINE_DESCRIBE positions={have} on_best_paths={d.get('on_best_paths')} "
              f"stay_moves={stay if stay is None else format(stay, '.6f')} "
              f"stay_book_moves={format(d['stay_book_moves'], '.6f') if 'stay_book_moves' in d else None} tempo={tree.tempo} "
              f"gaps(n,mean)={json.dumps(d['gaps'])}")
        print(f"MINE_STAY_BY_PLY {json.dumps(d.get('stay_by_ply'))}")
    for p in runs:                                        # per start, one short line: what report §8 looks at
        text = p.read_text(encoding="utf-8").splitlines()
        marks = [x.split(" ")[0][5:] for x in text if x.startswith("MINE_") and x.split(" ")[0] not in
                 ("MINE_PROGRESS", "MINE_ERROR", "MINE_TORN", "MINE_TIMEOUT")]

        def field(mark, name):
            for x in text:
                if x.startswith(mark + " "):
                    m = re.search(rf" {name}=(\S+)", x)
                    if m:
                        return m.group(1)
            return "-"
        print(f"  start {p.name[:-4]}: result_lines={per_run.get(p.name[:-4], 0)} marks={','.join(marks)} "
              f"already={field('MINE_START', 'already')} new={field('MINE_STOP_REASON', 'new')} "
              f"why={field('MINE_STOP_REASON', 'why')} rc={field('MINE_END', 'rc')} "
              f"errors={sum(x.startswith('MINE_ERROR ') for x in text)} code={field('MINE_START', 'code_sha256')} "
              f"reader={field('MINE_START', 'reader_sha256')} up_since={field('MINE_START', 'up_since')}")
    return 0


# ---- selftest ----
FAKE = r'''#!__PY__ -I
import hashlib, sys
sys.path[:0] = __PATHS__
import cshogi
mpv, pos, mode = 1, "", "__MODE__"
START = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
for line in sys.stdin:
    line = line.strip()
    if line == "usi":
        print("id name fake\nusiok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("setoption name MultiPV value "):
        mpv = int(line.split()[-1])
    elif line.startswith("position sfen "):
        pos = line[len("position sfen "):]
    elif line.startswith("go"):
        if mode == "die" or (mode == "die2" and pos != START and pos.split()[1] == "b"):   # die2: from ply 2 on
            sys.exit(1)
        if mode == "slow":
            import time
            time.sleep(0.3)
        lim = int(line.split()[2])
        b = cshogi.Board(pos)
        key = " ".join(b.sfen().split()[:3])
        assert pos == key + " 1"
        h = lambda m: int(hashlib.sha256((key + m).encode()).hexdigest()[:6], 16) % 121 - 60
        top = sorted((cshogi.move_to_usi(m) for m in b.legal_moves), key=lambda m: (-h(m), m))[:mpv]
        for d, nodes, off in ((3, lim // 3, 1), (4, lim // 2, 0), (5, lim + 5, 9)):   # 5 is printed at the stop
            for i, m in enumerate(top):
                print(f"info depth {d} seldepth {d + 1} multipv {i + 1} score cp {h(m) - off} nodes {nodes} nps 1 "
                      f"time 1 pv {m}", flush=True)
        print("bestmove " + top[0], flush=True)
    elif line == "quit":
        break
'''


def _res(moves, lines):
    """A made-up result: lines = [(first move, cp), ...]."""
    b = cshogi.Board()
    for m in moves:
        b.push_usi(m)
    key = bp.key(b.sfen())
    return {"id": row_id(key), "key": key, "moves": list(moves), "depth": 9, "nodes": 1005, "ply": len(moves),
            "side": "white", "kind": "own" if len(moves) % 2 else "opp",
            "lines": {str(i + 1): {"cp": v, "mate": None, "pv": [m]} for i, (m, v) in enumerate(lines)}}


def _key(moves):
    b = cshogi.Board()
    for m in moves:
        b.push_usi(m)
    return bp.key(b.sfen())


def selftest(quick=False):
    """quick: the choice of positions and one short run with its continuation (for the push check, a few seconds)."""
    global MAX_ERRORS, POLL_S
    close = lambda x, y: abs(x - y) < 1e-12
    # ---- the choice of positions, on made-up readings (the book is for white: the start position is the opponent's)
    fg = {START_KEY: {"7g7f": 10, "2g2f": 5, "5i5c": 7}}                       # 5i5c is not legal: never followed
    t = Tree("white", fg, tempo=0)
    rows, reach = t.plan()
    assert [x["key"] for x in rows] == [START_KEY] and rows[0]["moves"] == [] and rows[0]["legal"] == 30 and not reach
    assert rows[0]["kind"] == "opp" and rows[0]["id"] == row_id(START_KEY)
    t.add(_res([], [("7g7f", 40), ("2g2f", 35), ("5g5f", -10), ("1g1f", -50)]))
    rows, reach = t.plan()
    # 7g7f: 10 games + our best line (2); 2g2f: 5 games + a line within 30 of it (1); the others get nothing
    assert [(x["moves"], x["kind"]) for x in rows] == [(["7g7f"], "own"), (["2g2f"], "own")]
    assert close(rows[0]["reach"], 12 / 18) and close(rows[1]["reach"], 6 / 18) and reach == {START_KEY: 1.0}
    assert t.values()[START_KEY] == 40
    # the position after 7g7f is read: white's best is worth 10 there, so 7g7f is worth -10 to black, 2g2f (35, still
    # only a line) becomes black's best, and 7g7f is no longer within 30 of it
    t.add(_res(["7g7f"], [("3c3d", 10), ("8c8d", 0), ("4c4d", -50), ("1c1d", -80)]))
    V = t.values()
    assert V[_key(["7g7f"])] == 10 and V[START_KEY] == 35
    rows, reach = t.plan()
    got = {tuple(x["moves"]): x["reach"] for x in rows}
    assert close(reach[_key(["7g7f"])], 10 / 17) and close(got[("2g2f",)], 7 / 17)
    # white's turn: the best move is followed in full, the one within 30 of it for ALT_W, the others not at all
    assert close(got[("7g7f", "3c3d")], 10 / 17) and close(got[("7g7f", "8c8d")], 10 / 17 * ALT_W) and len(got) == 3
    assert [x["moves"] for x in rows] == [["7g7f", "3c3d"], ["2g2f"], ["7g7f", "8c8d"]]
    # the position after 7g7f 3c3d turns out bad for white (black has +200 there): 8c8d (0) becomes white's move,
    # 3c3d (-200) is no longer near it; V(after 7g7f) = 0, so 7g7f is worth 0 to black
    t.add(_res(["7g7f", "3c3d"], [("2g2f", 200), ("6g6f", 150), ("5g5f", 100), ("1g1f", 0)]))
    V = t.values()
    assert V[_key(["7g7f"])] == 0 and V[START_KEY] == 35
    rows, reach = t.plan()
    got = {tuple(x["moves"]): x["reach"] for x in rows}
    assert close(got[("7g7f", "8c8d")], 10 / 17) and ("7g7f", "3c3d", "2g2f") not in got
    assert _key(["7g7f", "3c3d"]) not in reach                # read, but no longer on a followed path
    # a value beyond EVAL_LIMIT: nothing is followed from there
    t2 = Tree("white", fg, tempo=0)
    t2.add(_res([], [("7g7f", 40), ("2g2f", 35)]))
    t2.add(_res(["7g7f"], [("3c3d", 450), ("8c8d", 440)]))
    assert [x["moves"] for x in t2.plan()[0]] == [["2g2f"]] and t2.values()[START_KEY] == 35
    t2.add(_res(["2g2f"], [("3c3d", -450), ("8c8d", -460)]))      # now the start position itself is beyond the limit
    assert t2.plan()[0] == [] and t2.values()[START_KEY] == 450
    # two paths to one position: its reach is the sum, its path the smaller one; a public book adds its moves
    book = {START_KEY: [("2g2f", 50, 1), ("7g7f", 45, 1), ("5g5f", 0, 1)],
            _key(["7g7f"]): [("3c3d", 0, 1), ("8c8d", -5, 1)], _key(["2g2f"]): [("3c3d", 0, 1)]}
    t3 = Tree("white", {}, book, tempo=0)
    n = t3.add(_res([], [("7g7f", 40), ("2g2f", 35)]))
    assert (n.book1, n.book2) == ("2g2f", "7g7f") and n.cands == ["7g7f", "2g2f"]
    n = t3.add(_res(["7g7f"], [("8c8d", 0), ("4c4d", -40)]))
    assert n.book1 == "3c3d" and n.book2 is None and n.cands == ["8c8d", "4c4d", "3c3d"]   # own: the book's best only
    t3.add(_res(["2g2f"], [("3c3d", 0), ("4c4d", -40)]))
    t3.add(_res(["7g7f", "3c3d"], [("2g2f", 0), ("6g6f", -40)]))
    t3.add(_res(["2g2f", "3c3d"], [("7g7f", 0), ("6g6f", -40)]))
    rows, reach = t3.plan()
    # the start: 7g7f = our best (2) + the book's runner-up (1), 2g2f = within 30 (1) + the book's best (3)
    assert close(reach[_key(["7g7f"])], 3 / 7) and close(reach[_key(["2g2f"])], 4 / 7)
    # after 7g7f (white): 8c8d is the best by value (0); the book's 3c3d was read (child 0 -> worth 0): within 30
    assert close(reach[_key(["7g7f", "3c3d"])], 3 / 7 * ALT_W) and close(reach[_key(["2g2f", "3c3d"])], 4 / 7)
    # the "book" stage: an opponent position the public book has a move for is followed along the book only (3 : 1),
    # one it has none for as before; describe()'s stay_book_moves counts our moves while the opponent plays the book
    t3b = Tree("white", {}, book, tempo=0, stage="book")
    for n3 in t3.nodes.values():
        t3b.nodes[n3.key] = n3
    rows_b, reach_b = t3b.plan()
    assert close(reach_b[_key(["2g2f"])], 3 / 4) and close(reach_b[_key(["7g7f"])], 1 / 4)
    assert t3b.weights_book(t3.nodes[_key(["7g7f", "3c3d"])], t3.values()) == t3.weights(t3.nodes[_key(["7g7f", "3c3d"])], t3.values())
    assert t3.plan()[1] == reach and close(t3.describe()["stay_book_moves"], 1.0), t3.describe()   # 2g2f and 7g7f read
    # the "exits" stage: the opponent follows the records + the public book (no own lines); our side the public book's
    # move 1, our tree's best EXIT_OWN_ALT more, near candidates ALT_W; outside the public book as weights()
    te = Tree("white", {START_KEY: {"7g7f": 6, "2g2f": 2}}, book, tempo=0, stage="exits")
    ne = te.add(_res([], [("7g7f", 40), ("2g2f", 35)]))
    we = te.weights_exits(ne, te.values())
    assert close(we["7g7f"], (6 + 1) / 12) and close(we["2g2f"], (2 + 3) / 12) and set(we) == {"7g7f", "2g2f"}, we
    n2 = te.add(_res(["7g7f"], [("8c8d", 0), ("4c4d", -20), ("1c1d", -40)]))          # the book's move here: 3c3d
    we2 = te.weights_exits(n2, te.values())
    assert we2 == {"3c3d": 1.0, "8c8d": EXIT_OWN_ALT, "4c4d": ALT_W}, we2
    n3 = te.add(_res(["2g2f"], [("8c8d", 0), ("3c3d", -40)]))                         # the book's move is 3c3d
    assert te.weights_exits(n3, te.values()) == {"3c3d": 1.0, "8c8d": EXIT_OWN_ALT}          # 3c3d is 40 below: not near
    n4 = te.add(_res(["7g7f", "8c8d"], [("2g2f", 0)]))                                # not in the public book
    assert te.weights_exits(n4, te.values()) == te.weights(n4, te.values())
    assert tempo_for(EVAL_SHA) == 8 and tempo_for("x") == TEMPO and len(EVAL_SHAS) == 2
    # the "finish" stage: at an own position on the book's own paths, the unread candidates that are the best move,
    # within 30 of it, or (the public book's move outside our lines) without a value
    fbook = {_key(["2g2f"]): [("5a5b", 0, 1)]}
    tf = Tree("white", {}, fbook, tempo=0, stage="finish")
    tf.add(_res([], [("2g2f", 30)]))
    tf.add(_res(["2g2f"], [("8c8d", -20), ("3c3d", -40), ("4a3b", -90)]))
    rows_f, _ = tf.plan()
    assert [x["moves"][-1] for x in rows_f] == ["3c3d", "5a5b", "8c8d"] and all(x["reach"] == 1.0 for x in rows_f)
    tf.add(_res(["2g2f", "8c8d"], [("2f2e", 60)]))                # 8c8d read: worth -60 now, 3c3d (-40) is the best
    tf.add(_res(["2g2f", "5a5b"], [("2f2e", 300)]))               # the book's move read: far below
    assert [x["moves"] for x in tf.plan()[0]] == [["2g2f", "3c3d"]]
    # the end of a run: `left` is counted on the final tree, not taken from the last plan. The last candidate is read
    # just as the tree reaches its cap: the plan before it said 1 unread position, the final tree has none
    mf = Miner(tf, Path("/nonexistent/bookmine_selftest"), {}, [], lambda x: None, lambda r: None, max_tree=5)
    with mf.lock:
        mf.replan()
    assert mf.front == 1 and mf.left is None and len(tf.nodes) == 4
    tf.add(_res(["2g2f", "3c3d"], [("2f2e", 45)]))                # read: -45, still the best; nothing is left
    assert tf.plan()[0] == [] and tf.best_move(tf.nodes[_key(["2g2f"])], tf.values())[0] == "3c3d"
    assert mf.take() is None and mf.ended == "cap"                # 5 positions: the cap
    assert mf.run(poll=0.01) == 0 and (mf.front, mf.left) == (1, 0)
    tw = Tree("white", {}, fbook, tempo=0)                        # the same tree in the first stage goes on deeper
    for nf in tf.nodes.values():
        tw.nodes[nf.key] = nf
    assert [x["moves"] for x in tw.plan()[0]][0] == ["2g2f", "3c3d", "2f2e"]
    both = [x for x in rows if x["key"] == _key(["2g2f", "3c3d", "7g7f"])]
    assert len(both) == 1 and both[0]["moves"] == ["2g2f", "3c3d", "7g7f"]
    assert close(both[0]["reach"], 4 / 7 + 3 / 7 * ALT_W) and both[0]["kind"] == "own"
    # the two kinds of value: a reading sees its own side about 2 x TEMPO better than the reading one ply later
    # does. White has a (20) and b (10); after a, black's own reading says 2 x TEMPO - 20 for black (the same line,
    # 2 x TEMPO lower for white). Without the correction b would take over just because a was read; with it a stays
    assert TEMPO > 5                                  # else the case below would not tell the two apart
    for tempo, want in ((0, "8c8d"), (TEMPO, "3c3d")):
        t4 = Tree("white", {}, tempo=tempo)
        t4.add(_res([], [("7g7f", 0)]))
        n = t4.add(_res(["7g7f"], [("3c3d", 20), ("8c8d", 10)]))
        t4.add(_res(["7g7f", "3c3d"], [("2g2f", 2 * TEMPO - 20)]))
        V = t4.values()
        assert t4.best_move(n, V)[0] == want, (tempo, t4.best_move(n, V))
        assert V[n.key] == (10 if tempo == 0 else 20 - TEMPO) and n.raw == [("3c3d", 20), ("8c8d", 10)]
    d = t4.describe()
    assert d["gaps"] == {"opp1": [1, -20.0], "own1": [1, -2.0 * TEMPO]} and d["on_best_paths"] == 3
    assert d["stay_moves"] == 0 and Tree("white").adjusted(MATE - 5) == MATE - 5      # no indexed opponent's move
    d = t.describe()                 # t: the start, 7g7f (white's best there: 8c8d, not read), 7g7f 3c3d
    assert d["on_best_paths"] == 2 and close(d["stay_moves"], 10 / 15) and d["stay_by_ply"] == {1: round(10 / 15, 3)}
    # results that do not fit are refused
    ok = _res(["7g7f"], [("3c3d", 1), ("8c8d", 0)])
    Tree("white", multipv=2).add(ok)
    # the node limit: fewer nodes only with a mate in the first line (as the reader has it)
    Tree("white", multipv=2, node_limit=1000).add(ok)
    early = dict(ok, nodes=10, lines={"1": {"cp": None, "mate": 3, "pv": ["3c3d"]}, "2": ok["lines"]["2"]})
    Tree("white", multipv=2, node_limit=1000).add(early)
    try:
        Tree("white", multipv=2, node_limit=1000).add(dict(ok, nodes=999))
        raise AssertionError("a reading below the node limit was taken")
    except ValueError:
        pass
    for bad in (dict(_res([], [("7g7f", 1)]), key="x"), _res([], [("7g7f", 1), ("7g7f", 0)]),
                _res([], [("7g7g", 1)]), dict(ok, moves=["7g7g"]), dict(ok, ply=3), dict(ok, side="black"),
                dict(ok, kind="opp"), dict(ok, depth=None), {k: v for k, v in ok.items() if k != "nodes"},
                dict(ok, lines={"1": ok["lines"]["1"]}), dict(ok, lines={"1": ok["lines"]["1"], "3": ok["lines"]["2"]})):
        try:
            Tree("white", multipv=2).add(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    # the engine is given the position, not the moves; the rest of read_one is the reviewed text
    assert inspect.getsource(Reader.read_one) == inspect.getsource(rp.Run.read_one).replace(POSITION_OLD, POSITION_NEW)
    assert inspect.getsource(rp.Run.read_one).count(POSITION_OLD) == 1 and len(reader_sha()) == 64
    # ---- the miner, with a made-up engine
    cpus = sorted(os.sched_getaffinity(0))[-3:]
    paths = [p for p in sys.path if p]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        engs = {}
        for mode in ("ok", "die", "die2", "slow"):
            engs[mode] = tmp / f"engine_{mode}.py"
            engs[mode].write_text(FAKE.replace("__PY__", sys.executable).replace("__PATHS__", repr(paths))
                                  .replace("__MODE__", mode), encoding="utf-8")
            engs[mode].chmod(0o755)
        (tmp / "eval").mkdir()
        (tmp / "eval" / "nn.bin").write_bytes(b"x")
        ev = rp.sha256(tmp / "eval" / "nn.bin")
        fgf = tmp / "fg.json"
        fgf.write_text(json.dumps({"meta": {}, "index": fg}), encoding="utf-8")
        A = argparse.Namespace

        def args(tree, mode="ok", **kw):
            base = dict(tree=str(tmp / tree), side="white", cpus=",".join(map(str, cpus)), engine=str(engs[mode]),
                        eval_dir=str(tmp / "eval"), nodes=1000, multipv=3, hash=16, fg=str(fgf), book="",
                        max_ply=6, max_new=25, max_tree=None)
            return A(**(base | kw))

        def go(a, mode="ok"):
            logs = []
            try:
                return cmd_run(a, logs.append, rp.sha256(engs[mode]), ev), logs
            except SystemExit as e:
                return f"refused: {e}", logs
        # the results file cannot be written: nothing is put into the tree and nothing more is written; rc 1
        cfg = {"engine": str(engs["ok"]), "options": rp.options(tmp / "eval", 16, 3), "nodes": 1000}
        calls, logs = [], []

        def full_disk(res):
            calls.append(res["id"])
            raise OSError("no space left")
        tr = Tree("white", fg, None, 6, multipv=3)
        mm = Miner(tr, tmp / "x1", cfg, cpus, logs.append, full_disk)
        assert mm.run(poll=0.05) == 1 and mm.ended == "write" and not tr.nodes and len(calls) == 1 and not mm.inflight
        assert any(x.startswith("MINE_WRITE_FAILED id=") for x in logs)
        # ... also when a STOP comes on top of it: a failure is never reported as a planned stop
        (tmp / "x1b").mkdir()
        (tmp / "x1b" / "STOP").write_text("x", encoding="utf-8")
        tr, logs = Tree("white", fg, None, 6, multipv=3), []
        mm = Miner(tr, tmp / "x1b", cfg, cpus, logs.append, full_disk)
        mm.ended = "write"
        assert mm.run(poll=0.05) == 1
        # a result that does not fit: given back and marked failed in one step, so it is not handed out twice
        tr, logs = Tree("white", fg, None, 6, multipv=3), []
        made = []

        def unfit(res):
            made.append(res["key"])
            raise ValueError("made up")
        tr.make = unfit
        mm = Miner(tr, tmp / "x1c", cfg, cpus, logs.append, lambda res: None)
        assert mm.run(poll=0.05) == 1 and made == [START_KEY] and mm.failed == {START_KEY} and mm.errors == 1
        assert sum(x.startswith("MINE_ERROR ") for x in logs) == 1 and not mm.inflight
        # something unforeseen in a worker: the run ends (rc 1) instead of leaving the others waiting for its position
        tr, logs = Tree("white", fg, None, 6, multipv=3), []

        def boom(res):
            raise KeyError("unforeseen")
        tr.make = boom
        mm = Miner(tr, tmp / "x2", cfg, cpus, logs.append, lambda res: None)
        assert mm.run(poll=0.05) == 1 and mm.ended == "died" and any(x.startswith("MINE_WORKER_DIED") for x in logs)
        # the failure's own file cannot be written: the position is still given back and counted
        (tmp / "x3").mkdir()
        (tmp / "x3" / "errors").write_text("a file where the directory should be", encoding="utf-8")
        tr, logs = Tree("white", fg, None, 6, multipv=3), []
        mm = Miner(tr, tmp / "x3", dict(cfg, engine=str(engs["die"])), cpus, logs.append, lambda res: None)
        assert mm.run(poll=0.05) == 1 and mm.errors == 1 and not mm.inflight and mm.ended == "empty"
        assert any(x.startswith("MINE_ERROR_FILE_FAILED") for x in logs) and any(x.startswith("MINE_ERROR ") for x in logs)
        if quick:
            rc, logs = go(args("q", max_new=6))
            assert rc == 0 and any(x.startswith("MINE_STOP_REASON") and " why=limit new=6 " in x for x in logs), logs
            rc, logs = go(args("q", max_new=3))
            assert rc == 0 and any(x.startswith("MINE_START") and " already=6 torn=0 " in x for x in logs), logs
            tr = Tree("white", fg)
            assert load_results(tmp / "q/results", tr) == (9, 0) and not (tmp / "q/lock").exists()
            print("BOOKMINE_SELFTEST quick ok")
            return
        rc, logs = go(args("w"))
        assert rc == 0 and any(x.startswith("MINE_STOP_REASON") and " why=limit new=25 " in x for x in logs), logs
        assert not (tmp / "w/lock").exists() and logs[0].startswith("MINE_TRY") and logs[-1].startswith("MINE_END")
        assert sum(x.startswith("BOOKREAD_FIRST_GO") for x in logs) == 1
        files = sorted((tmp / "w/results").glob("*.jsonl"))
        recs = [json.loads(x) for x in files[0].read_text(encoding="utf-8").splitlines()]
        assert len(files) == 1 and len(recs) == 25 and len({x["key"] for x in recs}) == 25
        assert recs[0]["moves"] == [] and recs[0]["depth"] == 4 and recs[0]["nodes"] == 1005 and len(recs[0]["lines"]) == 3
        assert all(x["ply"] <= 6 and x["key"] == _key(x["moves"]) for x in recs)
        # the same command goes on: nothing is read twice
        rc, logs = go(args("w", max_new=20))
        assert rc == 0 and any(x.startswith("MINE_START") and " already=25 torn=0 " in x for x in logs), logs
        tr = Tree("white", fg)
        assert load_results(tmp / "w/results", tr) == (45, 0) and len(tr.nodes) == 45
        assert len(sorted((tmp / "w/runs").glob("*.log"))) == 2
        # a line cut by a kill is skipped; a broken line in the middle is refused
        last = sorted((tmp / "w/results").glob("*.jsonl"))[-1]
        whole = last.read_text(encoding="utf-8")
        last.write_text(whole + '{"id": "cut', encoding="utf-8")
        rc, logs = go(args("w", max_new=2))
        assert rc == 0 and any(" already=45 torn=1 " in x for x in logs) and any(x.startswith("MINE_TORN") for x in logs)
        last.write_text('{"id": "cut"}\n' + whole, encoding="utf-8")
        rc, logs = go(args("w", max_new=2))
        assert str(rc).startswith("refused: a results file does not fit") and not (tmp / "w/lock").exists(), rc
        last.write_text(whole, encoding="utf-8")
        # the cap on the tree: 47 are there, the run ends when it holds 50
        rc, logs = go(args("w", max_new=None, max_tree=50))
        assert rc == 0 and any(" why=cap new=3 tree=50 " in x for x in logs), (rc, logs)
        rc, logs = go(args("w", max_new=None, max_tree=50))
        assert rc == 0 and any(" why=cap new=0 tree=50 " in x for x in logs), (rc, logs)
        # the end line's `left` is counted on the final tree, by the start's stage, above the reach limit only
        tl = Tree("white", fg, max_ply=6)
        load_results(tmp / "w/results", tl)
        want_left = sum(1 for x in tl.plan()[0] if x["reach"] > MIN_REACH)
        assert want_left > 0 and any(f" left={want_left} " in x for x in logs if x.startswith("MINE_STOP_REASON")), logs
        # other settings, a second start on the same tree, a wrong engine: refused, with a log of their own
        rc, logs = go(args("w", nodes=2000))
        assert "other settings" in str(rc) and logs[-1].startswith("MINE_END") and "rc=refused" in logs[-1]
        (tmp / "w/lock").mkdir()
        rc, logs = go(args("w"))
        assert "another run" in str(rc) and (tmp / "w/lock").exists()
        (tmp / "w/lock").rmdir()
        rc, logs = go(args("w", engine=str(engs["die"])))
        assert "not the registered one" in str(rc)
        # a STOP file: at the start nothing is read; during a run the engines are killed and the run ends with 3
        (tmp / "w/STOP").write_text("x", encoding="utf-8")
        rc, logs = go(args("w"))
        assert rc == 3 and any(x.startswith("MINE_STOPPED") for x in logs) and not (tmp / "w/lock").exists()
        (tmp / "w/STOP").unlink()
        POLL_S = 0.05
        a = args("s", "slow", max_new=None, max_ply=8)

        def stop_soon():
            while not list((tmp / "s/results").glob("*.jsonl")) or \
                    sum(len(p.read_text(encoding="utf-8").splitlines()) for p in (tmp / "s/results").glob("*.jsonl")) < 6:
                time.sleep(0.05)
            (tmp / "s/STOP").write_text("x", encoding="utf-8")
        th = threading.Thread(target=stop_soon, daemon=True)
        th.start()
        rc, logs = go(a, "slow")
        th.join()
        assert rc == 3 and any(x.startswith("MINE_STOP_REASON") and " why=stop " in x for x in logs), (rc, logs)
        (tmp / "s/STOP").unlink()
        tr = Tree("white", fg)
        took, torn = load_results(tmp / "s/results", tr)
        assert took >= 6 and torn == 0
        rc, logs = go(args("s", "slow", max_new=5, max_ply=8), "slow")
        assert rc == 0 and any(f" already={took} " in x for x in logs)
        # an engine that dies: every position fails, the run gives up after MAX_ERRORS
        MAX_ERRORS = 3
        rc, logs = go(args("d", "die", max_new=None), "die")
        assert rc == 1 and sum(x.startswith("MINE_ERROR") for x in logs) == 1, (rc, logs)   # the start position
        assert any(" why=empty new=0 tree=0 errors=1 " in x for x in logs)
        rc, logs = go(args("d", "die", max_new=None), "die")           # the next start tries it again
        assert rc == 1 and len(list((tmp / "d/errors").glob("*.json"))) == 2
        rc, logs = go(args("d2", "die2", max_new=None), "die2")        # dies from the third ply on
        assert rc == 1 and any(" why=errors " in x for x in logs), (rc, logs)
        assert 3 <= sum(x.startswith("MINE_ERROR") for x in logs) <= 3 + len(cpus)
        tr = Tree("white", fg)
        assert load_results(tmp / "d2/results", tr)[0] >= 2 and max(n.ply for n in tr.nodes.values()) == 1
        # a small tree is read to its end: no unread position is left -> rc 0, why=empty
        rc, logs = go(args("e", max_new=None, max_ply=1))
        assert rc == 0 and any(" why=empty " in x for x in logs), (rc, logs)
        tr = Tree("white", fg, None, 1)
        load_results(tmp / "e/results", tr)
        assert tr.plan()[0] == [] and max(n.ply for n in tr.nodes.values()) == 1
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_status(A(tree=str(tmp / "w"), fg=str(fgf), book="", first=None))
            cmd_status(A(tree=str(tmp / "w"), fg=str(fgf), book="", first=30))
        assert "MINE_STATUS" in buf.getvalue() and " first=None positions=50 " in buf.getvalue(), buf.getvalue()
        assert "MINE_DESCRIBE positions=50 on_best_paths=" in buf.getvalue() and " first=30 positions=30 " in buf.getvalue()
        assert buf.getvalue().count(" marks=TRY,START,STOP_REASON,END ") >= 4 and " rc=0 " in buf.getvalue()
        tr = Tree("white", fg)                                     # the first lines are the tree as it was then
        assert load_results(tmp / "w/results", tr, first=25) == (25, 0) and len(tr.nodes) == 25
    print("BOOKMINE_SELFTEST ok")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tree", required=True)
    r.add_argument("--side", choices=("white", "black"), default="white")
    r.add_argument("--cpus", required=True, help="one worker per CPU, e.g. 1-27,29-55")
    r.add_argument("--engine", default=str(ENGINE))
    r.add_argument("--eval-dir", default=str(EVAL_DIR))
    r.add_argument("--nodes", type=int, default=NODES)
    r.add_argument("--multipv", type=int, default=MULTIPV)
    r.add_argument("--hash", type=int, default=HASH_MB)
    r.add_argument("--fg", default="", help="prep_fg.py's index")
    r.add_argument("--book", default="", help="a public YaneuraOu-format book (only its moves are used)")
    r.add_argument("--max-ply", type=int, default=MAX_PLY)
    r.add_argument("--max-new", type=int, default=None, help="end after this many new positions (a trial)")
    r.add_argument("--max-tree", type=int, default=MAX_TREE, help="end when the tree holds this many positions")
    r.add_argument("--stage", choices=STAGES, default="wide", help="which unread positions are read next")
    s = sub.add_parser("status")
    s.add_argument("--tree", required=True)
    s.add_argument("--fg", default="")
    s.add_argument("--book", default="")
    s.add_argument("--first", type=int, default=None, help="describe the tree of the first N result lines only")
    s.add_argument("--max-ply", type=int, default=MAX_PLY, help="the --max-ply the tree is mined with")
    sub.add_parser("selftest").add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.mode == "selftest":
        return selftest(a.quick)
    if a.mode == "status":
        return cmd_status(a)
    signal.signal(signal.SIGTERM, lambda *_: SIGNALLED.append(1))
    signal.signal(signal.SIGINT, lambda *_: SIGNALLED.append(1))
    rc = 1
    try:
        rc = cmd_run(a, lambda x: print(x, flush=True))
    finally:
        print(f"BOOKMINE_EXIT rc={rc} pid={os.getpid()} {time.strftime('%F %T')}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
