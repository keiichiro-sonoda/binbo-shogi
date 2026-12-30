#!/usr/bin/env python3
"""Read the planned book positions with our own engine and evaluation (reports/book_plan_a.md §6, the reading step).

  run      one engine process per position (fresh hash, so a result does not depend on order or on a resume), one
           worker per CPU of --cpus, `go nodes NODES` with MultiPV. The positions are read most-reached first.
           A result is one file <out>/pos/<id>.json, written by rename; a position that has its file (with the same
           id and moves as the plan) is skipped, so the same command continues a stopped run. Settings are frozen in
           <out>/run.json at the first start and must be the same on a continuation.
           What is kept of a search is its LAST COMPLETED ITERATION. The engine prints a block of MultiPV lines
           whenever one line of an iteration is finished (the first line's depth is the iteration's number) and, with
           PvInterval 0, always when the last line is. It looks at the node limit only every few hundred nodes, so
           an iteration can still end a little above the limit. Once the limit has stopped the search, no node is
           added any more, and what is printed then (the stopped iteration's lines, and a last re-print under the
           number of the finished iteration) can mix two iterations: those blocks carry the search's final node
           count and are never kept. Among the blocks printed while the search was alive (fewer nodes than the final
           count), the last one of iteration d is its completed one exactly when a block of a later iteration follows
           (any block, also one printed after the stop). It is kept when it also has every slot (MultiPV, or the
           number of legal moves when that is smaller: the plan says how many), one depth, no lowerbound/upperbound
           mark and different first moves; the deepest such iteration wins. When nothing proves that the last
           iteration was finished, the one before it is kept. A search that ended by itself below the node limit (a
           mate read out, MultiPV 1) ended right after an iteration, so there its last block is the completed one.
           Our move is the first line of the kept block.
           <out>/PAUSE or <out>/../PAUSE: the engines are killed at once (their positions go back to the queue);
           when none is left <out>/PAUSED is written with the PAUSE file's text (so the one who asked can tell this
           answer from an old one), and the workers wait until the PAUSE files are gone.
           <out>/STOP or SIGTERM: the same, then the run ends (rc 3 / 143). A STOP that is still there stops the next
           start before any engine is started: remove it to continue.
           Every start also writes its own log <out>/runs/<run id>.log (the same lines as stdout), from its first
           line BOOKREAD_TRY to its last BOOKREAD_END, also when it is refused before it reads anything (another
           run holds the directory, other settings, a wrong engine or plan).
  followup the positions of the next look (no engine): for the book positions where the book move is outside our
           lines or LOSS or more behind, the two positions after the book move and after our move (stage 2); for
           the candidates that came out of that and are reached often, the same two again for more nodes (stage 3).
           They are read with `run` like any plan (MultiPV 1) into their own directory.
  summary  tables from the results (no engine). What is counted is fixed in the report before the run. The line of
           the report (§6.4) is only said when all three looks are there in full.
  selftest a made-up engine; no network, no GPU, a few seconds.

No games are played and nothing is judged: the output is a description of the public book seen through our engine.

    W=~/binbo-shogi-data/work/book_a/read_20261123
    $VENV_PY experiments/book/read_positions.py run --plan $W/plan.jsonl --out $W/read --cpus 4-11,16-27
    $VENV_PY experiments/book/read_positions.py followup --plan $W/plan.jsonl --out $W/read --stage 2 --dest $W/plan2.jsonl
    $VENV_PY experiments/book/read_positions.py run --plan $W/plan2.jsonl --out $W/read2 --cpus 4-11,16-27 --multipv 1
    $VENV_PY experiments/book/read_positions.py followup --plan $W/plan.jsonl --out $W/read --children $W/plan2.jsonl $W/read2 \
        --stage 3 --dest $W/plan3.jsonl
    $VENV_PY experiments/book/read_positions.py run --plan $W/plan3.jsonl --out $W/read3 --cpus 4-11,16-27 --multipv 1 --nodes 400000000
    $VENV_PY experiments/book/read_positions.py summary --plan $W/plan.jsonl --out $W/read --children $W/plan2.jsonl $W/read2 \
        --children $W/plan3.jsonl $W/read3
"""
import argparse
import collections
import hashlib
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

HOME = Path.home()
ENGINE = HOME / "binbo-shogi-data/engines/yaneuraou_wide/wide-avxvnni-pgo"
EVAL_DIR = HOME / "binbo-shogi-data/eval_dirs/task279_fin_c64x4-fx"
ENGINE_SHA = "eedc9f65c7d710e1dfd8d29abf23bdfab03a7fc9f91bdcd3bfc7c1f52d56499c"
EVAL_SHA = "b63092f42f3837d0ce4d16bdc5b85b7f8e3d5820c204a656c87ea2482e77a1c7"
NODES, MULTIPV, HASH_MB = 100_000_000, 4, 768
DEEP_NODES = 400_000_000       # the third look
POLL_S = 2.0                   # how often the PAUSE / STOP files and the time limit are looked at
LIMIT_S = 3600                 # one position: longer than this is a failure (about 2 to 4 minutes are expected)
MAX_ERRORS = 20
MATE = 30000                   # a mate in n is counted as +-(MATE - n)
BAD = (-100, -200, -300)       # the lines of "our engine dislikes this position", from the side to move (= us)
LOSS = 100                     # the book move is this much worse than our best move -> a candidate to take out
PASS = 50                      # a loss of this much sends a position on to the next look (the deepest look decides)
LINE = 0.10                    # report §6.4: the share of lines that meet a candidate, mean of the two sides
DEEP_REACH = 0.01              # candidates reached at least this often get the deeper third look
BANDS = (("0-12", 0, 12), ("13-24", 13, 24), ("25-", 25, 10 ** 9))


def options(eval_dir, hash_mb, multipv):
    """The engine settings of our timed games (their generator is not in the public repository) without the clock, ponder and book ones; PvInterval 0
    makes the engine print the lines of every finished iteration."""
    return {"Threads": "1", "USI_Hash": str(hash_mb), "EvalDir": str(eval_dir), "USI_OwnBook": "false",
            "BookFile": "no_book", "EnteringKingRule": "CSARule27", "MaxMovesToDraw": "512", "FV_SCALE": "16",
            "USI_Ponder": "false", "MultiPV": str(multipv), "PvInterval": "0"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_cpus(text):
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    if len(set(out)) != len(out) or not out:
        raise SystemExit(f"--cpus {text!r}: empty or repeated")
    return out


INFO = re.compile(r"^info (?!string)")


def parse_info(line):
    """A search info line with a pv -> {multipv, depth, seldepth, cp, mate, bound, nodes, time_ms, pv}; else None."""
    if not INFO.match(line) or " pv " not in line + " ":
        return None
    t = line.split()
    out = {"multipv": 1, "bound": None, "cp": None, "mate": None}
    try:
        i = 1
        while i < len(t):
            k = t[i]
            if k == "pv":
                out["pv"] = t[i + 1:]
                break
            if k in ("depth", "seldepth", "multipv", "nodes", "time"):
                out["time_ms" if k == "time" else k] = int(t[i + 1])
                i += 2
            elif k == "score":
                kind, val = t[i + 1], t[i + 2]
                if kind == "cp":
                    out["cp"] = int(val)
                elif kind == "mate":
                    digits = val.lstrip("+-")
                    out["mate"] = (-1 if val.startswith("-") else 1) * (int(digits) if digits.isdigit() else 1)
                else:
                    return None
                i += 3
                if i < len(t) and t[i] in ("lowerbound", "upperbound"):
                    out["bound"] = t[i]
                    i += 1
            else:
                i += 2
    except (ValueError, IndexError):
        return None
    if "pv" not in out or not out["pv"] or "depth" not in out or "nodes" not in out \
            or (out["cp"] is None and out["mate"] is None):
        return None
    return out


def value(line):
    """Centipawns from the side to move; a mate in n is +-(MATE - n)."""
    if line["mate"] is not None:
        return (MATE - abs(line["mate"])) * (1 if line["mate"] > 0 else -1)
    return line["cp"]


def last_complete(infos, limit, k):
    """The last completed iteration among the parsed info lines (in output order), as the list of its lines in slot
    order; None if there is none. k is the number of lines a block must have. A block is a run of lines with multipv
    1, 2, ...; its iteration is the depth of its first line. See the module text for why this is the rule:
      - the search ended by itself below the limit (every line has nodes < limit): its last block is taken;
      - otherwise the blocks that carry the final node count were printed after the stop and are never taken; of the
        others, the last one of an iteration is taken when a block of a later iteration follows it (any block);
        the deepest such iteration wins;
      - the block taken must have k lines, one depth, no bound mark and k different first moves."""
    blocks, cur = [], []
    for d in infos:
        if d["multipv"] == 1:
            if cur:
                blocks.append(cur)
            cur = [d]
        elif cur and d["multipv"] == cur[-1]["multipv"] + 1:
            cur.append(d)
        else:
            cur = []                                     # a line out of order: not a block
    if cur:
        blocks.append(cur)

    def whole(b):
        return (len(b) == k and all(d["depth"] == b[0]["depth"] for d in b) and not any(d["bound"] for d in b)
                and len({d["pv"][0] for d in b}) == k)
    if not blocks:
        return None
    final = max(d["nodes"] for d in infos)
    if final < limit:                                    # the search ended by itself, right after an iteration
        return blocks[-1] if whole(blocks[-1]) else None
    last = {}                                            # iteration -> index of its last block printed before the stop
    for i, b in enumerate(blocks):
        if all(d["nodes"] < final for d in b):
            last[b[0]["depth"]] = i
    for depth in sorted(last, reverse=True):
        i = last[depth]
        if any(b[0]["depth"] > depth for b in blocks[i + 1:]) and whole(blocks[i]):
            return blocks[i]
    return None


def uptime_since():
    try:
        return subprocess.run(["uptime", "-s"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class Run:
    def __init__(self, rows, out, cfg, cpus, log=print):
        self.todo = collections.deque(rows)
        self.out, self.cfg, self.cpus, self.log = Path(out), cfg, cpus, log
        self.lock = threading.Lock()
        self.active = {}                       # cpu -> (Popen, started, row id)
        self.starting = 0                      # workers between taking a row and having its engine registered
        self.paused = self.stop = False
        self.done = self.errors = 0
        self.first_go = False
        self.total = len(rows)
        self.t0 = time.time()

    # ---- one position ----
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
            send("position startpos" + (" moves " + " ".join(row["moves"]) if row["moves"] else ""))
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

    def worker(self, cpu):
        while True:
            with self.lock:
                if self.stop:
                    return
                row = None if self.paused or not self.todo else self.todo.popleft()
                if row is not None:
                    self.starting += 1
                over = row is None and not self.paused and not self.todo and not self.active and not self.starting
            if row is None:
                if over:
                    return
                time.sleep(0.5)
                continue
            try:
                res = self.read_one(row, cpu)
            except RuntimeError as e:
                self.fail(row, str(e))
                continue
            if res is None:
                with self.lock:
                    self.todo.appendleft(row)
                continue
            write_json(self.out / "pos" / f"{row['id']}.json", res)
            with self.lock:
                self.done += 1
                n = self.done
            if n % 50 == 0 or n == self.total:
                el = time.time() - self.t0
                self.log(f"BOOKREAD_PROGRESS done={n}/{self.total} errors={self.errors} elapsed_h={el / 3600:.2f} "
                         f"eta_h={el / n * (self.total - n) / 3600:.2f}")

    def fail(self, row, why):
        write_json(self.out / "errors" / f"{row['id']}.{int(time.time() * 1000)}.json", {"id": row["id"], "error": why})
        with self.lock:
            self.errors += 1
            too_many = self.errors >= MAX_ERRORS
            if too_many:
                self.stop = True
        self.log(f"BOOKREAD_ERROR id={row['id']} {why}")
        if too_many:
            self.kill_all()

    def kill_all(self):
        with self.lock:
            procs = [p for p, _, _ in self.active.values()]
        for p in procs:
            try:
                p.kill()
            except OSError:
                pass

    def pause_asked(self):
        """None, or the text of the PAUSE file (the directory above first): the token PAUSED answers with."""
        for f in (self.out.parent / "PAUSE", self.out / "PAUSE"):
            try:
                return f.read_text(encoding="utf-8").strip()
            except OSError:
                pass
        return None

    def run(self, poll=None, limit_s=LIMIT_S):
        """Returns the exit code: 0 everything read, 1 failures left some unread, 3 stopped by the STOP file or a signal."""
        poll = POLL_S if poll is None else poll
        stopf, ack, by_file = self.out / "STOP", self.out / "PAUSED", False
        ack.unlink(missing_ok=True)                      # one left by a run that was killed answers nothing now
        if stopf.exists():
            self.log(f"BOOKREAD_STOPPED the STOP file is there at the start: remove {stopf} to continue")
            return 3
        self.paused = self.pause_asked() is not None     # a PAUSE that is already there holds the first engines too
        if self.paused:
            self.log(f"BOOKREAD_PAUSED done=0/{self.total} (PAUSE was there at the start) {time.strftime('%F %T')}")
        threads = [threading.Thread(target=self.worker, args=(c,), daemon=True) for c in self.cpus]
        for t in threads:
            t.start()
        try:
            while any(t.is_alive() for t in threads):
                token = self.pause_asked()
                if stopf.exists() or SIGNALLED:
                    with self.lock:
                        by_file = by_file or not self.stop
                        self.stop = True
                    self.kill_all()
                elif token is not None and not self.paused:
                    with self.lock:
                        self.paused = True
                    self.kill_all()
                    self.log(f"BOOKREAD_PAUSED done={self.done}/{self.total} {time.strftime('%F %T')}")
                elif token is None and self.paused:
                    ack.unlink(missing_ok=True)
                    with self.lock:
                        self.paused = False
                    self.log(f"BOOKREAD_RESUMED {time.strftime('%F %T')}")
                if self.paused and token is not None:
                    with self.lock:
                        quiet = not self.active and not self.starting
                    try:
                        told = ack.read_text(encoding="utf-8").strip()
                    except OSError:
                        told = None
                    if quiet and told != token:          # every engine is gone: answer the one who asked
                        tmp = ack.with_name("PAUSED.tmp")
                        tmp.write_text(token + "\n", encoding="utf-8")
                        os.replace(tmp, ack)
                now = time.time()
                with self.lock:
                    late = [(c, p, i) for c, (p, t, i) in self.active.items() if now - t > limit_s]
                for c, p, i in late:               # the worker sees the pipe close and records the failure
                    self.log(f"BOOKREAD_TIMEOUT id={i} cpu={c}")
                    try:
                        p.kill()
                    except OSError:
                        pass
                time.sleep(poll)
        finally:
            ack.unlink(missing_ok=True)
        if self.done == self.total:
            return 0
        return 3 if by_file else 1


SIGNALLED = []


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_plan(path):
    body = Path(path).read_bytes()
    rows = [json.loads(x) for x in body.decode("utf-8").splitlines() if x.strip()]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: repeated ids")
    return rows, hashlib.sha256(body).hexdigest()


def load_results(folder, rows):
    """{id: result} of a run directory's pos/, checked against the plan: every file must be a planned position, named
    by its id, and made from the same moves."""
    by_id = {r["id"]: r for r in rows}
    out = {}
    folder = Path(folder)
    for p in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        res = json.loads(p.read_text(encoding="utf-8"))
        rid = p.name[:-5]
        if rid not in by_id or res.get("id") != rid or res.get("moves") != by_id[rid]["moves"]:
            raise SystemExit(f"{p} is not the result of a planned position (id or moves differ)")
        out[rid] = res
    return out


def cmd_run(a, say=print, engine_sha=ENGINE_SHA, eval_sha=EVAL_SHA):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run_id = f"{os.getpid()}.{int(time.time() * 1000)}"  # (to the millisecond: one process can start twice a second)
    own = out / "runs" / f"{run_id}.log"                 # this start's own log: two starts never share one
    own.parent.mkdir(exist_ok=True)

    def log(x):
        with open(own, "a", encoding="utf-8") as f:
            f.write(x + "\n")
        say(x)
    log(f"BOOKREAD_TRY run={run_id} plan={a.plan} cpus={a.cpus} nodes={a.nodes} multipv={a.multipv} "
        f"{time.strftime('%F %T')}")
    lockdir, locked, rc = out / "lock", False, "error"
    try:
        rows, plan_sha = load_plan(a.plan)
        cpus = parse_cpus(a.cpus)
        got = (sha256(a.engine), sha256(Path(a.eval_dir) / "nn.bin"))
        if got != (engine_sha, eval_sha):
            raise SystemExit("the engine or the evaluation file is not the registered one")
        frozen = {"plan_sha256": plan_sha, "rows": len(rows), "engine_sha256": got[0], "eval_sha256": got[1],
                  "nodes": a.nodes, "options": options(a.eval_dir, a.hash, a.multipv)}
        try:
            lockdir.mkdir()
        except FileExistsError:
            raise SystemExit(f"{lockdir} exists: another run is on this directory (or one was killed: remove it by hand)")
        locked = True
        rec = out / "run.json"
        if rec.exists():
            if json.loads(rec.read_text(encoding="utf-8"))["frozen"] != frozen:
                raise SystemExit(f"{rec} was made with other settings; a continuation needs the same ones")
        else:
            write_json(rec, {"frozen": frozen, "started": time.strftime("%F %T"), "cpus": cpus})
        have = load_results(out / "pos", rows)
        todo = [r for r in rows if r["id"] not in have]
        todo.sort(key=lambda r: -r["reach"])                 # most-reached first, both sides mixed (stable)
        log(f"BOOKREAD_START run={run_id} plan={len(rows)} plan_sha256={plan_sha[:16]} already={len(have)} "
            f"todo={len(todo)} workers={len(cpus)} cpus={a.cpus} nodes={a.nodes} multipv={a.multipv} hash_mb={a.hash} "
            f"up_since={uptime_since().replace(' ', 'T')} {time.strftime('%F %T')}")
        run = Run(todo, out, {"engine": a.engine, "options": frozen["options"], "nodes": a.nodes}, cpus, log)
        rc = run.run() if todo else 0
        if rc == 0:
            log(f"BOOKREAD_DONE run={run_id} read={run.done} errors={run.errors} {time.strftime('%F %T')}")
        rc = 143 if SIGNALLED else rc
        return rc
    except SystemExit as e:
        rc = f"refused: {e}"
        raise
    finally:
        log(f"BOOKREAD_END run={run_id} rc={rc} {time.strftime('%F %T')}")
        if locked:
            lockdir.rmdir()


# ---- summary ----
def moves_of(res):
    """[(move, value)] of the lines of the completed iteration, best first (k different moves, one depth)."""
    return [(res["lines"][s]["pv"][0], value(res["lines"][s])) for s in sorted(res["lines"], key=int)]


def book_split(row):
    """(the move the plan follows = the first of the highest value, all the moves that share that value, the value)."""
    top = max(x[1] for x in row["book"])
    tied = [x[0] for x in row["book"] if x[1] == top]
    return tied[0], tied, top


def describe(row, res, child=None):
    """One position's numbers. Values are from the side to move, which is us.
    child: None, or (value after the book move, value after our move, stage, the two searches' depths) from the
    second / third look; those two values are from the opponent's side (it is the opponent's turn there). The two
    positions are read with the same node limit; their depths can differ and are written next to the loss."""
    mv = moves_of(res)
    names = [m for m, _ in mv]
    ours, v_ours = mv[0]
    d = {"id": row["id"], "side": row["side"], "kind": row["kind"], "ply": row["ply"], "reach": row["reach"],
         "ours": ours, "value": v_ours, "moves": row["moves"], "bestmove_differs": res["bestmove"] != ours,
         "from": row.get("from", [[None, row["reach"]]])}
    if row["kind"] != "book":
        return d
    first, tied, top = book_split(row)
    rank = names.index(first) + 1 if first in names else None
    d.update(book_move=first, book_value=top, book_tied=len(tied), agree=ours == first, agree_any=ours in tied,
             tie=ours in tied and ours != first, in_book_moves=ours in [x[0] for x in row["book"]], book_rank=rank,
             # first look: our value of the book move; outside our lines it is at most the last line's value
             loss1=v_ours - mv[rank - 1][1] if rank else None,
             loss1_at_least=None if rank else v_ours - mv[-1][1], loss2=None, stage=None, child_depths=None)
    # another book move of the top value that our lines hold within LOSS of our best: choosing among the tied moves
    # differently would be enough here (a note for the list; the line does not use it)
    val = dict(mv)
    d["tie_alt"] = any(m != first and m in val and v_ours - val[m] < LOSS for m in tied)
    # second look: the book move is outside our lines (its loss is unknown), or inside and PASS or more behind.
    # The candidate is decided by the deepest look the position has, never by the first.
    d["second"] = rank is None or d["loss1"] >= PASS
    if not d["second"]:
        d["candidate"] = False
    elif child is None:
        d["candidate"] = None                            # not looked at yet
    else:
        v_book, v_ours2, stage, depths = child
        d["loss2"], d["stage"], d["child_depths"] = v_book - v_ours2, stage, depths
        # loss2 = (-v_ours2) - (-v_book): our move's value minus the book move's, both for us
        d["candidate"] = d["loss2"] >= LOSS
    return d


def child_of(pid, children):
    """(value after the book move, value after our move, stage, [the two depths]) from the last look that has both
    positions; else None."""
    for stage in range(len(children), 0, -1):
        c = children[stage - 1]
        if pid + ".b" in c and pid + ".o" in c:
            b, o = c[pid + ".b"], c[pid + ".o"]
            return value(b["lines"]["1"]), value(o["lines"]["1"]), stage + 1, [b.get("depth"), o.get("depth")]
    return None


def wmean(pairs):
    w = sum(x for _, x in pairs)
    return sum(v * x for v, x in pairs) / w if w else None


def meet(ds, pick):
    """The share of one side's lines that meet at least one candidate while following the book (the denominator is
    all lines = 1). ds must be ALL of that side's positions; pick(d) says whether d counts as a candidate. Each
    position's "from" says how much of its reach comes from which of my earlier positions (or from the start of the
    game); what flows on from a position is the part of its reach that has not met a candidate yet, and nothing
    flows on from a candidate. The answer is the not-yet-met reach arriving at the candidates."""
    clean, total = {None: 1.0}, 0.0                      # id -> the share of that position's reach still unmet
    for d in sorted(ds, key=lambda d: (d["ply"], d["id"])):
        arriving = sum(w * clean[q] for q, w in d["from"])   # KeyError: a source that is not an earlier position
        reach = sum(w for _, w in d["from"])
        if pick(d):
            total += arriving
            clean[d["id"]] = 0.0
        else:
            clean[d["id"]] = arriving / reach if reach else 0.0
    return total


def share(ds, pred):
    """{n, reach_share}: how many of ds satisfy pred, and their share of ds's reach."""
    return {"n": sum(bool(pred(d)) for d in ds), "reach_share": round(wmean([(bool(pred(d)), d["reach"]) for d in ds]), 4)}


def table(ds):
    """Counts of one group of described positions (plain and reach-weighted)."""
    if not ds:
        return {"n": 0}
    vals = sorted(d["value"] for d in ds)
    out = {"n": len(ds), "reach_sum": round(sum(d["reach"] for d in ds), 6),
           "value_median": st.median(vals), "value_q25_q75": [vals[len(vals) // 4], vals[3 * len(vals) // 4]],
           "value_reach_mean": round(wmean([(d["value"], d["reach"]) for d in ds]), 1),
           "bestmove_differs": sum(d["bestmove_differs"] for d in ds)}
    for line in BAD:
        out[f"value_le_{-line}"] = share(ds, lambda d: d["value"] <= line)
    book = [d for d in ds if d["kind"] == "book"]
    if book:
        out["agree"] = share(book, lambda d: d["agree"])          # with the move the plan follows
        out["agree_any"] = share(book, lambda d: d["agree_any"])  # with any book move of the top value
        out["book_top_value_shared"] = share(book, lambda d: d["book_tied"] > 1)
        out["book_rank"] = {str(k): share(book, lambda d: d["book_rank"] == k) for k in (1, 2, 3, 4)}
        out["book_rank"]["outside"] = share(book, lambda d: d["book_rank"] is None)
        out["ours_among_book_moves"] = share(book, lambda d: d["in_book_moves"])
        out["second_look"] = share(book, lambda d: d["second"])
        # reach_share here is per book move played (the denominator is the reach of all book positions), not per game
        out["candidates"] = share(book, lambda d: d["candidate"])
        out["candidates_tie"] = share(book, lambda d: d["candidate"] and d["tie"])
        out["waiting_for_second_look"] = sum(d["candidate"] is None for d in book)
        diff = sorted(d["value"] - d["book_value"] for d in book)
        out["ours_minus_book_value"] = {"median": st.median(diff), "q25_q75": [diff[len(diff) // 4], diff[3 * len(diff) // 4]]}
    return out


def summarize(rows, results, children=(), full=False, third=()):
    """children: the results of the second and the third look, in order. full: all three looks are there in full
    (cmd_summary works it out from the plans); the line's verdict is only given then. third: the first-look ids
    the third look reads (known once the second look is in full): until both of its positions are read, such a
    position is not a candidate yet and not listed, whatever the second look said."""
    ds = [describe(r, results[r["id"]], child_of(r["id"], children)) for r in rows if r["id"] in results]
    for d in ds:
        if d["id"] in third and d.get("stage") != 3:
            d["candidate"], d["waits_for_third"] = None, True
    out = {"planned": len(rows), "read": len(ds), "tables": {}, "worst": {}, "take_out": []}
    used = [results[d["id"]] for d in ds]
    if used:                                             # what the kept iterations were worth
        out["search"] = {"depth_median": st.median(x["depth"] for x in used),
                         "block_nodes_median": st.median(x["block_nodes"] for x in used),
                         "depth_min": min(x["depth"] for x in used)}
    for side in ("black", "white"):
        for kind in ("book", "exit"):
            g = [d for d in ds if d["side"] == side and d["kind"] == kind]
            out["tables"][f"{side}/{kind}"] = table(g)
            for name, lo, hi in BANDS:
                out["tables"][f"{side}/{kind}/ply{name}"] = table([d for d in g if lo <= d["ply"] <= hi])
            out["worst"][f"{side}/{kind}"] = [
                {k: d[k] for k in ("id", "ply", "reach", "value", "ours", "moves")}
                for d in sorted(g, key=lambda d: (d["value"], d["id"]))[:50]]
    out["take_out"] = sorted(
        ({k: d[k] for k in ("id", "side", "ply", "reach", "value", "ours", "book_move", "book_rank", "tie", "tie_alt",
                            "loss1", "loss1_at_least", "loss2", "stage", "child_depths", "moves")}
         for d in ds if d["kind"] == "book" and d["candidate"]), key=lambda d: (-d["reach"], d["id"]))

    # the one number the report's line (§6.4) is read on: the share of lines that meet a candidate, mean of both sides
    def pick(ties=False):
        return lambda d: d["kind"] == "book" and bool(d["candidate"]) and (ties or not d["tie"])

    def to_second(d):                                    # decided by the first look alone, so it never changes later
        return d["kind"] == "book" and d["second"] and not d["tie"]
    line, raw = {"threshold": LINE}, None
    all_read = out["read"] == out["planned"]             # the flow needs every position of a side
    for name, f in (("meet", pick()), ("meet_with_ties", pick(ties=True)), ("meet_upper_after_first_look", to_second)):
        if not all_read:
            line[name] = None
            continue
        v = {s: meet([d for d in ds if d["side"] == s], f) for s in ("black", "white")}
        v["mean"] = (v["black"] + v["white"]) / 2
        raw = v["mean"] if name == "meet" else raw
        line[name] = {k: round(x, 6) for k, x in v.items()}
    line["waiting_for_second_look"] = sum(d["kind"] == "book" and d["candidate"] is None
                                          and not d.get("waits_for_third") for d in ds)
    line["waiting_for_third_look"] = sum(bool(d.get("waits_for_third")) for d in ds)
    line["complete"] = bool(all_read and line["waiting_for_second_look"] == 0
                            and line["waiting_for_third_look"] == 0 and full)
    line["over"] = (raw >= LINE) if line["complete"] else None        # compared before rounding
    line["stages_used"] = dict(collections.Counter(str(d["stage"]) for d in ds if d["kind"] == "book" and d["second"]))
    out["line"] = line
    return out


def checked(plan, out):
    """(rows, frozen settings) of a run directory, after checking it was made from this plan."""
    rows, plan_sha = load_plan(plan)
    frozen = json.loads((Path(out) / "run.json").read_text(encoding="utf-8"))["frozen"]
    if frozen["plan_sha256"] != plan_sha:
        raise SystemExit(f"{plan} is not the plan {out} was run on")
    return rows, frozen


def stage_settings(stage):
    """What a look's run.json must say (the node limit and MultiPV of report §6.2 / §6.3)."""
    return {"nodes": NODES if stage < 3 else DEEP_NODES, "MultiPV": str(MULTIPV if stage == 1 else 1)}


def check_stage(frozen, stage, where):
    want = stage_settings(stage)
    got = {"nodes": frozen["nodes"], "MultiPV": frozen["options"]["MultiPV"]}
    if got != want:
        raise SystemExit(f"{where} was run with {got}, but look {stage} is {want}")


def load_all(a):
    """(rows, frozen settings, results, [results of the later looks], whether all three looks are there in full,
    the first-look ids the third look reads).
    Every look is checked: its run directory against its plan, its settings against the look's, its results against
    its plan's positions, and a later look's plan against the positions followup_rows gives from the looks before
    it (so a plan made from other results, or given in the wrong place, is refused). A later look is only taken when
    the look before it is there in full."""
    if len(a.children or []) > 2:
        raise SystemExit("at most two --children (the second and the third look)")
    rows, frozen = checked(a.plan, a.out)
    check_stage(frozen, 1, a.out)
    results = load_results(Path(a.out) / "pos", rows)
    children, full = [], len(results) == len(rows)
    for n, (plan, folder) in enumerate(a.children or []):
        stage = n + 2
        crows, cfrozen = checked(plan, folder)
        check_stage(cfrozen, stage, folder)
        if not full:
            raise SystemExit(f"look {stage} was given, but the look before it is not there in full")
        want = followup_rows(rows, results, children, stage)
        if [(r["id"], r["moves"]) for r in crows] != [(r["id"], r["moves"]) for r in want]:
            raise SystemExit(f"{plan} is not the plan of look {stage} that follows from the looks before it")
        res = load_results(Path(folder) / "pos", crows)
        full = len(res) == len(crows)
        children.append(res)
    third = set()                                        # what the third look reads, once the second is in full
    if len(children) == 2 or (len(children) == 1 and full):
        third = {r["parent"] for r in followup_rows(rows, results, children[:1], 3)}
    return rows, frozen, results, children, full and len(children) == 2, third


def cmd_summary(a):
    rows, frozen, results, children, full, third = load_all(a)
    s = summarize(rows, results, children, full, third)
    s["frozen"] = frozen
    s["constants"] = {"LOSS": LOSS, "PASS": PASS, "LINE": LINE, "DEEP_REACH": DEEP_REACH, "BAD": list(BAD),
                      "NODES": NODES, "DEEP_NODES": DEEP_NODES, "MULTIPV": MULTIPV, "MATE": MATE}
    here = str(Path(__file__).resolve().parent)
    for key, cmd in (("commit", ["git", "-C", here, "rev-parse", "HEAD"]),
                     ("uncommitted", ["git", "-C", here, "status", "--porcelain", "--", "."])):
        try:
            s[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            s[key] = "unknown"
    dest = Path(a.json) if a.json else Path(a.out) / "summary.json"
    dest.write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"BOOKREAD_SUMMARY planned={s['planned']} read={s['read']} looks={1 + len(children)} all_looks_in_full={full} "
          f"plan_sha256={frozen['plan_sha256']} -> {dest}")
    print("line", json.dumps(s["line"], ensure_ascii=False))
    for k, t in s["tables"].items():
        if k.count("/") == 1:
            print(k, json.dumps(t, ensure_ascii=False))


def followup_rows(rows, results, children, stage, min_reach=DEEP_REACH):
    """The positions of the next look: after the book move (<id>.b) and after our move (<id>.o).
    stage 2: every book position whose book move is outside our lines or PASS or more behind in the first look.
    stage 3: the positions of the second look whose loss there is PASS or more (not the ties), reached at least
    min_reach."""
    out = []
    for r in rows:
        if r["kind"] != "book":
            continue
        d = describe(r, results[r["id"]], child_of(r["id"], children))
        take = d["second"] if stage == 2 else (d["loss2"] is not None and d["loss2"] >= PASS and not d["tie"]
                                               and r["reach"] >= min_reach)
        if take:
            for tag, mv in ((".b", d["book_move"]), (".o", d["ours"])):
                out.append({"id": r["id"] + tag, "parent": r["id"], "side": r["side"], "kind": "child",
                            "ply": r["ply"] + 1, "reach": r["reach"], "moves": r["moves"] + [mv]})
    return out


def cmd_followup(a):
    rows, _, results, children, _, _ = load_all(a)
    missing = [r["id"] for r in rows if r["id"] not in results]
    if missing:
        raise SystemExit(f"{len(missing)} planned positions are not read yet (first {missing[0]})")
    if len(children) != a.stage - 2:
        raise SystemExit(f"stage {a.stage} needs {a.stage - 2} --children")
    if a.stage == 3:
        waiting = [r["id"] for r in rows if r["kind"] == "book"
                   and describe(r, results[r["id"]], child_of(r["id"], children))["candidate"] is None]
        if waiting:
            raise SystemExit(f"{len(waiting)} positions still wait for the second look (first {waiting[0]})")
    out = followup_rows(rows, results, children, a.stage)
    dest = Path(a.dest)
    if dest.exists():
        raise SystemExit(f"{dest} already exists")
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    dest.write_text(body, encoding="utf-8")
    print(f"BOOKREAD_FOLLOWUP stage={a.stage} positions={len(out)} parents={len(out) // 2} "
          f"sha256={hashlib.sha256(body.encode()).hexdigest()} -> {dest}")


# ---- selftest ----
FAKE = r'''#!/usr/bin/env python3
import sys, time
pos, mpv = "", 2
for line in sys.stdin:
    line = line.strip()
    if line.startswith("setoption name MultiPV value "):
        mpv = int(line.split()[-1])
    if line == "usi":
        print("id name fake\nusiok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("position"):
        pos = line
    elif line.startswith("go"):
        if "9i9h" in pos:                      # a position this engine never finishes
            time.sleep(600)
        if "1i1h" in pos:                      # a position this engine dies at
            sys.exit(1)
        n = len(pos.split())
        lim = int(line.split()[2])
        if "4i4h" in pos:                      # a mate read out: the search ends by itself below the node limit
            print(f"info depth 3 seldepth 5 multipv 1 score cp {n} nodes 10 nps 1 time 10 pv 7g7f 3c3d", flush=True)
            mpv > 1 and print(f"info depth 3 seldepth 5 multipv 2 score cp {n - 50} nodes 10 nps 1 time 10 pv 2g2f 8c8d", flush=True)
            print("info depth 4 seldepth 6 multipv 1 score mate 3 nodes 20 nps 1 time 20 pv 7g7f 3c3d 2g2f", flush=True)
            mpv > 1 and print("info depth 4 seldepth 6 multipv 2 score cp 5 nodes 20 nps 1 time 20 pv 2g2f 8c8d", flush=True)
            print("bestmove 7g7f", flush=True)
            continue
        p = lambda d, k, cp, nodes, pv, b="": k <= mpv and print(
            f"info depth {d} seldepth {d + 2} multipv {k} score cp {cp}{b} nodes {nodes} nps 1 hashfull 0 time {nodes} pv {pv}",
            flush=True)
        print("info string hello pv not a line", flush=True)
        big = 29000 if "3i3h" in pos else 0
        p(3, 1, n, 10, "7g7f 3c3d"); p(3, 2, n - 50, 10, "2g2f 8c8d")           # iteration 3, complete
        p(4, 1, n + 7, 20, "2g2f 8c8d 2f2e"); p(3, 2, n - 50, 20, "7g7f 3c3d")  # iteration 4 after its first line
        p(4, 1, n + 7, 25, "2g2f 8c8d 2f2e"); p(4, 2, n - 99, 25, "5i5h 5a5b")  # looks whole, but is not the last
        p(4, 1, n + 7 + big, 30, "2g2f 8c8d 2f2e"); p(4, 2, n - 45, 30, "7g7f 3c3d")  # iteration 4, complete
        fin = lim - 5 if "3i3h" in pos else lim + 5    # 3i3h: a search that ends below the node limit
        p(5, 1, n + 500, fin, "7g7f 3c3d"); p(5, 2, n + 400, fin, "2g2f 8c8d")   # printed at the node limit
        print("bestmove 7g7f ponder 3c3d", flush=True)
        if "2i2h" in pos:                      # a position after which this engine exits badly
            sys.exit(42)
    elif line == "quit":
        break
'''


def selftest():
    global NODES, DEEP_NODES, MULTIPV, POLL_S
    POLL_S = 0.05
    d = parse_info("info depth 39 seldepth 59 multipv 2 score cp -113 nodes 114 nps 8 hashfull 572 time 13880 pv 8c8d 7g7f")
    assert d == {"multipv": 2, "bound": None, "cp": -113, "mate": None, "depth": 39, "seldepth": 59, "nodes": 114,
                 "time_ms": 13880, "pv": ["8c8d", "7g7f"]}, d
    assert parse_info("info depth 5 score mate -4 nodes 1 pv 5a5b")["mate"] == -4
    assert parse_info("info depth 5 score mate 3 nodes 1 pv 5a5b")["mate"] == 3 and value({"mate": 3, "cp": None}) == MATE - 3
    assert parse_info("info depth 5 score mate + nodes 1 pv 5a5b")["mate"] == 1
    assert value({"mate": -4, "cp": None}) == -(MATE - 4) and value({"mate": None, "cp": 12}) == 12
    assert parse_info("info depth 5 score cp 10 upperbound nodes 1 pv 5a5b")["bound"] == "upperbound"
    assert parse_info("info string book pv 5a5b") is None and parse_info("info depth 3 score cp 1 nodes 5") is None
    assert parse_info("info depth 3 score cp 1 pv 5a5b") is None                 # no node count: not usable
    assert parse_info("bestmove 7g7f") is None and parse_cpus("4-6,9") == [4, 5, 6, 9]
    # the last completed iteration (the node limit is 100; the search's final node count is the largest one printed)
    L = lambda d, k, cp, nodes, mv, bound=None: {"multipv": k, "depth": d, "cp": cp, "mate": None, "bound": bound,
                                                 "nodes": nodes, "pv": [mv]}
    lc = lambda infos, k=2: last_complete(infos, 100, k)
    full3 = [L(3, 1, 10, 50, "a"), L(3, 2, 5, 50, "b")]
    full4 = [L(4, 1, 12, 80, "b"), L(4, 2, 6, 80, "a")]
    stop5 = [L(5, 1, 99, 104, "a"), L(4, 2, 6, 104, "b")]                         # iteration 5, printed at the stop
    again4 = [L(4, 1, 99, 104, "a"), L(4, 2, 98, 104, "c")]                       # the last re-print, under number 4
    assert lc(full3 + full4 + stop5) == full4
    # the engine's last re-print carries the finished iteration's number but the stopped search's values: it does
    # not push the finished block out; alone (the stop's own print was held back) it proves nothing
    assert lc(full3 + full4 + stop5 + again4) == full4 and lc(full3 + full4 + again4) == full3
    # the limit is only looked at now and then: iteration 4 may be finished a little above it, before the stop.
    # Its last block is still the completed one; the whole-looking block in its middle is never taken instead
    mid4 = [L(4, 1, 12, 70, "b"), L(4, 2, -90, 70, "c")]
    over4 = [L(4, 1, 12, 101, "b"), L(4, 2, 6, 101, "a")]
    assert lc(full3 + mid4 + over4 + stop5) == over4 and lc(full3 + mid4 + over4 + stop5 + again4) == over4
    assert lc(full3 + mid4 + full4 + stop5) == full4
    # the search stops inside iteration 4: what is printed then carries the final node count
    assert lc(full3 + mid4 + [L(4, 1, 12, 104, "b"), L(4, 2, 6, 104, "a")]) == full3
    assert lc(full3 + [L(4, 1, 12, 80, "b"), L(3, 2, 5, 80, "a")] + stop5) == full3    # mixed depths
    assert lc(full3 + [L(4, 1, 12, 80, "b"), L(4, 2, 6, 80, "a", "lowerbound")] + stop5) == full3
    assert lc(full3 + [L(4, 1, 12, 80, "b"), L(4, 2, 6, 80, "b")] + stop5) == full3    # one move twice
    assert lc(full3 + [L(4, 1, 12, 80, "b")] + stop5) == full3                         # a slot missing
    assert lc([L(4, 1, 12, 100, "b")]) is None and lc([]) is None
    # a search that ended by itself below the limit ended right after an iteration: its last block is the one
    assert lc(full3 + full4) == full4 and lc(full3) == full3
    assert lc(full3 + [L(4, 1, 12, 80, "b")]) is None and lc([L(4, 2, 6, 80, "a"), L(4, 1, 12, 80, "b")]) is None
    # the number of lines is what the caller says (MultiPV, or the legal moves when fewer), not what was printed
    three = [L(3, 1, 10, 50, "a"), L(3, 2, 5, 50, "b"), L(3, 3, 1, 50, "c")]
    stop3 = [L(4, 1, 9, 100, "a"), L(3, 2, 5, 100, "b"), L(3, 3, 1, 100, "c")]
    assert lc(three + stop3, 3) == three and lc(three + stop3, 4) is None and lc(full3 + stop5, 3) is None
    one = [L(7, 1, 1, 5, "a"), L(8, 1, 2, 6, "b", "upperbound"), L(8, 1, 3, 7, "c")]                    # MultiPV 1
    assert lc(one, 1) == [L(8, 1, 3, 7, "c")]
    assert lc(one + [L(9, 1, 4, 100, "c")], 1) == [L(8, 1, 3, 7, "c")]
    assert lc(one[:2] + [L(9, 1, 4, 100, "c")], 1) == [L(7, 1, 1, 5, "a")]                              # 8 ends on a bound
    cpus = sorted(os.sched_getaffinity(0))[:3]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        eng = tmp / "engine.py"
        eng.write_text(FAKE, encoding="utf-8")
        eng.chmod(0o755)
        (tmp / "eval").mkdir()
        (tmp / "eval" / "nn.bin").write_bytes(b"x")
        shas = (sha256(eng), sha256(tmp / "eval" / "nn.bin"))
        rows = [{"id": f"b{i:05d}", "side": "black", "kind": "book" if i % 2 else "exit", "ply": 2 * i,
                 "reach": 1.0 / i, "moves": ["7g7f", "3c3d"] * i,
                 **({"book": [["7g7f", 40, 1], ["2g2f", 60, 1]]} if i % 2 else {})} for i in range(1, 8)]
        plan = tmp / "plan.jsonl"
        plan.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        logs = []
        A = argparse.Namespace
        a = A(plan=str(plan), out=str(tmp / "w/read"), cpus=",".join(map(str, cpus)), engine=str(eng),
              eval_dir=str(tmp / "eval"), nodes=1000, hash=16, multipv=2)
        assert cmd_run(a, logs.append, *shas) == 0
        got = load_results(tmp / "w/read/pos", rows)
        assert set(got) == {r["id"] for r in rows} and not (tmp / "w/read/lock").exists()
        assert not (tmp / "w/read/PAUSED").exists()
        r1 = got["b00001"]                                         # "position startpos moves 7g7f 3c3d" = 5 words
        # the kept block is the last one of iteration 4 (nodes 30): not the whole-looking one before it (nodes 25),
        # and not the block printed at the node limit; the bestmove of that last block is not used
        assert r1["bestmove"] == "7g7f" and r1["depth"] == 4 and r1["block_nodes"] == 30 and r1["nodes"] == 1005
        assert r1["lines"] == {"1": {"seldepth": 6, "cp": 12, "mate": None, "pv": ["2g2f", "8c8d", "2f2e"]},
                               "2": {"seldepth": 6, "cp": -40, "mate": None, "pv": ["7g7f", "3c3d"]}}, r1["lines"]
        assert r1["moves"] == ["7g7f", "3c3d"] and r1["cpu"] in cpus
        start = [x for x in logs if x.startswith("BOOKREAD_START")]
        assert len(start) == 1 and " plan=7 " in start[0] and " already=0 todo=7 " in start[0] and " cpus=" in start[0]
        assert " up_since=" in start[0] and f" plan_sha256={sha256(plan)[:16]} " in start[0]
        assert sum(x.startswith("BOOKREAD_FIRST_GO") for x in logs) == 1
        assert any(x.startswith("BOOKREAD_DONE") and " read=7 errors=0" in x for x in logs)
        own = list((tmp / "w/read/runs").glob("*.log"))             # the start's own log has the same lines
        assert len(own) == 1 and own[0].read_text().splitlines() == logs and logs[-1].startswith("BOOKREAD_END ")
        assert " rc=0 " in logs[-1] and own[0].stem in start[0]
        assert moves_of(r1) == [("2g2f", 12), ("7g7f", -40)]
        de = describe(rows[0], r1)
        assert de["agree"] and de["agree_any"] and de["book_rank"] == 1 and de["loss1"] == 0 and de["book_move"] == "2g2f"
        assert not de["second"] and de["candidate"] is False and not de["tie"] and de["book_tied"] == 1
        assert de["bestmove_differs"] and de["ours"] == "2g2f" and de["from"] == [[None, 1.0]] and not de["tie_alt"]
        # a book move outside our lines: the first look only bounds the loss, so the position goes to the second look
        far = {"bestmove": "5i5h", "depth": 9, "block_nodes": 7, "lines": {"1": {"cp": 80, "mate": None, "pv": ["5i5h"]},
                                                                         "2": {"cp": 60, "mate": None, "pv": ["7g7f"]}}}
        row_far = dict(rows[0], book=[["2g2f", 60, 1], ["7g7f", 10, 1]])
        df = describe(row_far, far)
        assert not df["agree"] and df["book_rank"] is None and df["loss1"] is None and df["loss1_at_least"] == 20
        assert not df["in_book_moves"] and df["second"] and df["candidate"] is None and df["loss2"] is None
        assert not df["bestmove_differs"]
        # the second look: after the book move the opponent has +150, after ours +30 -> the book move is 120 behind
        df2 = describe(row_far, far, (150, 30, 2, [21, 23]))
        assert df2["loss2"] == 120 and df2["candidate"] is True and df2["stage"] == 2 and df2["child_depths"] == [21, 23]
        assert describe(row_far, far, (129, 30, 2, [1, 1]))["candidate"] is False     # 99 behind is not a candidate
        assert describe(row_far, far, (130, 30, 3, [1, 1]))["candidate"] is True      # 100 is
        # inside our lines: less than PASS behind -> no second look; PASS or more -> second look, which decides alone
        row_2nd = dict(rows[0], book=[["7g7f", 60, 1]])
        d2 = describe(row_2nd, far)
        assert d2["book_rank"] == 2 and d2["loss1"] == 20 and not d2["second"] and d2["candidate"] is False
        near = lambda cp: dict(far, lines={"1": far["lines"]["1"], "2": dict(far["lines"]["2"], cp=cp)})
        assert not describe(row_2nd, near(31))["second"]                               # 49 behind
        d3 = describe(row_2nd, near(30))                                               # 50 behind: on to the second look
        assert d3["loss1"] == 50 and d3["second"] and d3["candidate"] is None
        assert describe(row_2nd, near(30), (130, 30, 2, [1, 1]))["candidate"] is True  # the second look says 100
        assert describe(row_2nd, near(-40), (129, 30, 2, [1, 1]))["candidate"] is False  # 120 at first, 99 at second
        # the book's top value shared by two moves: the plan follows the first; ours being the other one is a tie
        row_tie = dict(rows[0], book=[["2g2f", 44, 1], ["5i5h", 44, 1], ["7g7f", 10, 1]])
        dt = describe(row_tie, far, (200, 0, 2, [1, 1]))
        assert dt["book_move"] == "2g2f" and dt["book_tied"] == 2 and not dt["agree"] and dt["agree_any"] and dt["tie"]
        assert dt["candidate"] is True and dt["tie_alt"]
        # ours is outside the tied moves, but another tied move is within LOSS of ours in our lines: tie_alt, not tie
        row_alt = dict(rows[0], book=[["2g2f", 44, 1], ["7g7f", 44, 1]])
        da = describe(row_alt, far, (200, 0, 2, [1, 1]))
        assert not da["tie"] and da["tie_alt"] and da["candidate"] is True
        assert not describe(row_alt, near(-40), (200, 0, 2, [1, 1]))["tie_alt"]        # that move is 120 behind
        # child_of: the last look that has both children wins
        ch = lambda cp: {"depth": 5, "lines": {"1": {"cp": cp, "mate": None, "pv": ["x"]}}}
        look2 = {"b00001.b": ch(150), "b00001.o": ch(30), "b00003.b": ch(0)}
        look3 = {"b00001.b": ch(40), "b00001.o": ch(30)}
        assert child_of("b00001", [look2]) == (150, 30, 2, [5, 5])
        assert child_of("b00001", [look2, look3]) == (40, 30, 3, [5, 5])
        assert child_of("b00003", [look2]) is None and child_of("b00005", [look2, look3]) is None
        # a continuation reads nothing again, and other settings are refused
        logs.clear()
        assert cmd_run(a, logs.append, *shas) == 0 and any(" already=7 todo=0 " in x for x in logs)
        assert len(list((tmp / "w/read/runs").glob("*.log"))) == 2 or own[0].read_text().count("BOOKREAD_START") == 2
        try:
            cmd_run(A(**{**vars(a), "nodes": 2000}), logs.append, *shas)
            raise AssertionError("other settings were accepted")
        except SystemExit as e:
            assert "other settings" in str(e) and not (tmp / "w/read/lock").exists()
        assert any(x.startswith("BOOKREAD_END ") and "refused" in x for x in logs)
        try:
            cmd_run(a, logs.append, "0" * 64, shas[1])
            raise AssertionError("another engine was accepted")
        except SystemExit as e:
            assert "registered" in str(e)
        (tmp / "w/read/lock").mkdir()                            # another run holds the directory
        n_logs = len(list((tmp / "w/read/runs").glob("*.log")))
        time.sleep(0.01)
        try:
            cmd_run(a, logs.append, *shas)
            raise AssertionError("a second run on the directory was accepted")
        except SystemExit as e:
            assert "another run" in str(e) and (tmp / "w/read/lock").exists()
        (tmp / "w/read/lock").rmdir()
        refused = sorted((tmp / "w/read/runs").glob("*.log"), key=lambda q: q.stat().st_mtime)
        said = refused[-1].read_text().splitlines()
        assert len(refused) == n_logs + 1 and len(said) == 2 and said[0].startswith("BOOKREAD_TRY ")
        assert said[1].startswith("BOOKREAD_END ") and "rc=refused" in said[1] and "another run" in said[1]
        # a start that is refused before it reads anything (a wrong engine, a missing plan) leaves its log too
        for kw, word in (({}, "registered"), ({"plan": str(tmp / "no_plan.jsonl")}, "")):
            time.sleep(0.01)
            try:
                cmd_run(A(**{**vars(a), **kw}), logs.append, *(("0" * 64, shas[1]) if not kw else shas))
                raise AssertionError("a wrong start was accepted")
            except (SystemExit, OSError) as e:
                assert word in str(e)
            newest = max((tmp / "w/read/runs").glob("*.log"), key=lambda q: q.stat().st_mtime).read_text().splitlines()
            assert newest[0].startswith("BOOKREAD_TRY ") and newest[-1].startswith("BOOKREAD_END ") and len(newest) == 2
        assert not (tmp / "w/read/lock").exists()
        # a result file that is not the planned position's (another id inside, or other moves) is refused
        keep = (tmp / "w/read/pos/b00002.json").read_text()
        (tmp / "w/read/pos/b00002.json").write_text((tmp / "w/read/pos/b00004.json").read_text())
        for f in (lambda: cmd_run(a, logs.append, *shas), lambda: load_results(tmp / "w/read/pos", rows)):
            try:
                f()
                raise AssertionError("a mixed-up result was accepted")
            except SystemExit as e:
                assert "not the result of a planned position" in str(e)
        (tmp / "w/read/pos/b00002.json").write_text(keep)
        (tmp / "w/read/pos/zzz.json").write_text(keep)
        try:
            load_results(tmp / "w/read/pos", rows)
            raise AssertionError("an unplanned result was accepted")
        except SystemExit:
            (tmp / "w/read/pos/zzz.json").unlink()
        # the summary of the made-up run: every book position agrees, nothing waits, the line is 0
        s = summarize(rows, got, (), True)
        assert s["planned"] == 7 and s["read"] == 7
        tb = s["tables"]["black/book"]
        assert tb["n"] == 4 and tb["agree"] == {"n": 4, "reach_share": 1.0} and tb["book_rank"]["1"]["n"] == 4
        assert tb["agree_any"]["n"] == 4 and tb["second_look"]["n"] == 0 and tb["candidates"]["n"] == 0
        assert tb["bestmove_differs"] == 4 and tb["ours_among_book_moves"] == {"n": 4, "reach_share": 1.0}
        assert s["tables"]["black/exit"]["n"] == 3 and "agree" not in s["tables"]["black/exit"]
        assert s["tables"]["white/book"] == {"n": 0} and s["take_out"] == []
        assert s["tables"]["black/book/ply0-12"]["n"] == 3 and s["tables"]["black/book/ply13-24"]["n"] == 1
        assert s["line"]["meet"] == {"black": 0.0, "white": 0.0, "mean": 0.0} and s["line"]["complete"]
        assert s["line"]["over"] is False and s["line"]["threshold"] == LINE
        assert summarize(rows, got)["line"]["over"] is None          # the later looks are not known to be in full
        part = summarize(rows, {k: v for k, v in got.items() if k != "b00007"}, (), True)["line"]
        assert part["meet"] is None and part["over"] is None and not part["complete"]   # a position is not read yet
        # the line: lines that meet a candidate. P0 (reach 1) -> P1 (0.6) -> P2 (0.3); P3 (0.4) is on another branch;
        # P4 (0.5) is where a part of P1's lines (0.2) and a part of P3's (0.3) come together
        mk = lambda i, moves, src, side="black": {"id": i, "side": side, "kind": "book", "ply": len(moves),
                                                  "reach": sum(w for _, w in src), "moves": moves, "from": src,
                                                  "book": [["2g2f", 60, 1]]}
        tree = [mk("b00001", [], [[None, 1.0]]), mk("b00002", ["a", "b"], [["b00001", 0.6]]),
                mk("b00003", ["a", "b", "c", "d"], [["b00002", 0.3]]), mk("b00004", ["a", "e"], [["b00001", 0.4]]),
                mk("b00005", ["a", "b", "c", "f"], [["b00002", 0.2], ["b00004", 0.3]]),
                mk("w00001", ["a"], [[None, 1.0]], "white")]
        res_t = {r["id"]: far for r in tree}                     # every position waits for the second look
        s0 = summarize(tree, res_t, (), True)
        assert s0["line"]["waiting_for_second_look"] == 6 and s0["line"]["over"] is None and not s0["line"]["complete"]
        assert s0["line"]["meet"]["mean"] == 0.0
        assert s0["line"]["meet_upper_after_first_look"] == {"black": 1.0, "white": 1.0, "mean": 1.0}
        cand, fine, mid = (ch(150), ch(30)), (ch(30), ch(30)), (ch(90), ch(30))

        def look(which, between=()):
            return {f"{i}{tag}": (cand if i in which else mid if i in between else fine)[k]
                    for i in res_t for k, tag in enumerate((".b", ".o"))}

        def line_of(which, **kw):
            return summarize(tree, res_t, [look(which)], True, **kw)["line"]["meet"]
        # P1 and P2 are candidates: P2 lies behind P1, so the lines that meet one are P1's 0.6
        s1 = summarize(tree, res_t, [look({"b00002", "b00003"})], True)
        assert s1["line"]["meet"] == {"black": 0.6, "white": 0.0, "mean": 0.3} and s1["line"]["over"] is True
        # the upper end after the first look is made of the first look alone: later looks do not change it
        assert s1["line"]["meet_upper_after_first_look"] == s0["line"]["meet_upper_after_first_look"]
        assert [x["id"] for x in s1["take_out"]] == ["b00002", "b00003"] and s1["line"]["stages_used"] == {"2": 6}
        assert s1["tables"]["black/book"]["candidates"] == {"n": 2, "reach_share": round(0.9 / 2.8, 4)}
        assert s1["tables"]["black/book"]["book_rank"]["outside"] == {"n": 5, "reach_share": 1.0}
        # P2 and P3 are on different branches: their reaches add up; the white side has its own share
        assert line_of({"b00003", "b00004", "w00001"}) == {"black": 0.7, "white": 1.0, "mean": 0.85}
        # the merged position: only what has not met a candidate on its way counts
        assert line_of({"b00005"})["black"] == 0.5                       # nothing before it: all of its reach
        assert line_of({"b00002", "b00005"})["black"] == 0.9             # P1's 0.6, and P4's 0.3 that came through P3
        assert line_of({"b00004", "b00005"})["black"] == 0.6             # P3's 0.4, and P4's 0.2 that came through P1
        assert line_of({"b00003", "b00005"})["black"] == 0.8             # side by side under P1 and P3
        assert line_of({r["id"] for r in tree})["black"] == 1.0          # never more than all the lines
        assert abs(line_of({"b00002", "b00003", "b00004", "b00005"})["black"] - 1.0) < 1e-12
        # the line is compared before rounding: a mean just under the threshold is under
        tree_e = [mk("b00001", [], [[None, 2 * LINE - 2e-9]])]
        assert summarize(tree_e, {"b00001": far}, [look({"b00001"})], True)["line"]["over"] is False
        tree_e = [mk("b00001", [], [[None, 2 * LINE]])]
        assert summarize(tree_e, {"b00001": far}, [look({"b00001"})], True)["line"]["over"] is True
        # the third look overrides the second for the positions it has
        l3 = {k: v for k, v in look(set()).items() if k.startswith("b00002")}
        s3 = summarize(tree, res_t, [look({"b00002", "b00003"}), l3], True)
        assert s3["line"]["meet"]["black"] == 0.3 and s3["line"]["stages_used"] == {"2": 5, "3": 1}
        # a tie candidate is listed but not counted on the line (and is counted in meet_with_ties)
        tree_t = [dict(tree[0], book=[["2g2f", 44, 1], ["5i5h", 44, 1]])] + tree[1:]
        s4 = summarize(tree_t, res_t, [look({"b00001"})], True)
        assert s4["line"]["meet"]["black"] == 0.0 and s4["line"]["meet_with_ties"]["black"] == 1.0
        assert s4["take_out"][0]["tie"] is True and s4["tables"]["black/book"]["candidates_tie"]["n"] == 1
        only = summarize([tree_t[0]], {"b00001": far})["line"]["meet_upper_after_first_look"]
        assert only["black"] == 0.0 and s0["line"]["meet_upper_after_first_look"]["black"] == 1.0   # a tie is not in it
        # a position the third look reads is no candidate, and not listed, until both of its positions are read
        l2 = look({"b00002", "b00003"})
        h3 = {k: v for k, v in look(set()).items() if k == "b00002.b"}       # only one of the two is read
        sp = summarize(tree, res_t, [l2, h3], False, {"b00002"})
        assert [x["id"] for x in sp["take_out"]] == ["b00003"] and sp["line"]["waiting_for_third_look"] == 1
        assert sp["tables"]["black/book"]["candidates"]["n"] == 1 and sp["line"]["over"] is None
        assert sp["line"]["meet"]["black"] == 0.3 and sp["line"]["waiting_for_second_look"] == 0
        assert not summarize(tree, res_t, [l2, h3], True, {"b00002"})["line"]["complete"]
        sq = summarize(tree, res_t, [l2, l3], True, {"b00002"})              # both read: the third look decides
        assert sq["line"]["waiting_for_third_look"] == 0 and sq["line"]["complete"] and sq["take_out"][0]["id"] == "b00003"
        # the next looks' positions: stage 2 = everything that waits; stage 3 = a loss of PASS or more at the second
        # look (candidates or not), reached enough, not a tie
        f2 = followup_rows(tree, res_t, [], 2)
        assert [x["id"] for x in f2][:2] == ["b00001.b", "b00001.o"] and len(f2) == 12
        assert f2[0]["moves"] == ["2g2f"] and f2[1]["moves"] == ["5i5h"] and f2[2]["moves"] == ["a", "b", "2g2f"]
        assert f2[0]["parent"] == "b00001" and f2[0]["kind"] == "child" and f2[0]["ply"] == 1 and f2[0]["reach"] == 1.0
        f3 = followup_rows(tree, res_t, [look({"b00002", "b00003"}, {"b00001"})], 3, min_reach=0.5)
        assert [x["id"] for x in f3] == ["b00001.b", "b00001.o", "b00002.b", "b00002.o"]     # 60 and 120; b00003 is 0.3
        assert followup_rows(tree_t, res_t, [look({"b00001"})], 3, min_reach=0.5) == []     # a tie
        assert followup_rows(tree, res_t, [], 3) == []           # nothing has a second look yet
        # the three looks end to end with the commands (made-up engine; the looks' settings are checked)
        NODES, DEEP_NODES, MULTIPV = 1000, 2000, 2
        erows = [dict(rows[0], id="b00001", **{"from": [[None, 1.0]]}),
                 dict(rows[0], id="b00002", moves=["7g7f", "3c3d", "2g2f", "8c8d"], reach=0.5, ply=4,
                      book=[["5i5h", 60, 1]], **{"from": [["b00001", 0.5]]})]
        ew = tmp / "e"
        ew.mkdir()
        (ew / "plan.jsonl").write_text("".join(json.dumps(r) + "\n" for r in erows), encoding="utf-8")
        ea = lambda **kw: A(**{**vars(a), "plan": str(ew / "plan.jsonl"), "out": str(ew / "read"), **kw})
        fa = lambda stage, dest, ch=None: A(plan=str(ew / "plan.jsonl"), out=str(ew / "read"), children=ch, stage=stage,
                                            dest=str(ew / dest), json=None)
        c2, c3 = [str(ew / "plan2.jsonl"), str(ew / "read2")], [str(ew / "plan3.jsonl"), str(ew / "read3")]
        assert cmd_run(ea(), logs.append, *shas) == 0
        import contextlib, io, shutil
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_followup(fa(2, "plan2.jsonl"))
        p2 = [json.loads(x) for x in (ew / "plan2.jsonl").read_text().splitlines()]
        assert [(r["id"], r["moves"][-1]) for r in p2] == [("b00002.b", "5i5h"), ("b00002.o", "2g2f")]
        try:
            cmd_followup(fa(2, "plan2.jsonl"))
            raise AssertionError("a plan was overwritten")
        except SystemExit as e:
            assert "already exists" in str(e)
        run2 = lambda **kw: cmd_run(ea(plan=c2[0], out=c2[1], **kw), logs.append, *shas)
        assert run2(multipv=2) == 0                              # the second look with the wrong MultiPV ...
        for f in (lambda: cmd_summary(fa(None, "", [c2])), lambda: cmd_followup(fa(3, "plan3.jsonl", [c2]))):
            try:
                f()
                raise AssertionError("a look with other settings was accepted")
            except SystemExit as e:
                assert "but look 2 is" in str(e)                 # ... is refused when it is used
        shutil.rmtree(ew / "read2")
        assert run2(multipv=1) == 0
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_summary(fa(None, "", [c2]))                      # the third look is missing: no verdict yet
            mid_s = json.loads((ew / "read/summary.json").read_text())
            cmd_followup(fa(3, "plan3.jsonl", [c2]))             # both children say the same: nothing for look 3
        assert mid_s["line"]["over"] is None and not mid_s["line"]["complete"] and mid_s["line"]["meet"]["mean"] == 0.0
        assert mid_s["constants"]["PASS"] == PASS and mid_s["constants"]["LOSS"] == LOSS
        assert "commit" in mid_s and "uncommitted" in mid_s
        assert (ew / "plan3.jsonl").read_text() == ""
        assert cmd_run(ea(plan=c3[0], out=c3[1], multipv=1, nodes=2000), logs.append, *shas) == 0
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_summary(fa(None, "", [c2, c3]))
        end_s = json.loads((ew / "read/summary.json").read_text())
        assert end_s["line"]["complete"] and end_s["line"]["over"] is False and end_s["line"]["stages_used"] == {"2": 1}
        for bad in ([c3, c2], [c2, c3, c3]):                     # the looks in the wrong order, or too many
            try:
                cmd_summary(fa(None, "", bad))
                raise AssertionError("looks in the wrong order were accepted")
            except SystemExit as e:
                assert "look 2" in str(e) or "at most two" in str(e)
        (ew / "read2/pos/b00002.o.json").unlink()                # a position of the second look is missing
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_summary(fa(None, "", [c2]))
        gone = json.loads((ew / "read/summary.json").read_text())["line"]
        assert gone["over"] is None and not gone["complete"] and gone["waiting_for_second_look"] == 1
        for f in (lambda: cmd_summary(fa(None, "", [c2, c3])),   # the third look on top of an incomplete second
                  lambda: cmd_followup(fa(3, "plan3b.jsonl", [c2]))):
            try:
                f()
                raise AssertionError("an incomplete second look was accepted")
            except SystemExit as e:
                assert "not there in full" in str(e) or "still wait" in str(e)
        NODES, DEEP_NODES, MULTIPV = 100_000_000, 400_000_000, 4
        # PAUSE (in the directory above) kills a running engine, puts its position back and answers in PAUSED with
        # the PAUSE file's text; removing it resumes; STOP ends the run, and stops the next start too
        rows2 = [dict(rows[0], id="b00009", moves=["9i9h"]), dict(rows[1], id="b00010")]
        out2 = tmp / "w2/read"
        out2.mkdir(parents=True)
        logs.clear()
        cfg = {"engine": str(eng), "options": options(tmp / "eval", 16, 2), "nodes": 1000}
        run = Run(list(rows2), out2, cfg, cpus[:2], logs.append)
        th = threading.Thread(target=lambda: logs.append(("rc", run.run(poll=0.1))))
        th.start()
        t0 = time.time()
        while not (out2 / "pos/b00010.json").exists() and time.time() - t0 < 20:
            time.sleep(0.05)
        (tmp / "w2/PAUSE").write_text("ask-1\n")
        while not (out2 / "PAUSED").exists() and time.time() - t0 < 20:
            time.sleep(0.05)
        assert (out2 / "PAUSED").read_text() == "ask-1\n"
        assert run.paused and not run.active and [r["id"] for r in run.todo] == ["b00009"], (run.active, run.todo)
        (tmp / "w2/PAUSE").write_text("ask-2\n")                  # asked again: answered again
        while (out2 / "PAUSED").read_text() != "ask-2\n" and time.time() - t0 < 20:
            time.sleep(0.05)
        (tmp / "w2/PAUSE").unlink()
        while (run.paused or (out2 / "PAUSED").exists()) and time.time() - t0 < 20:
            time.sleep(0.05)
        assert not (out2 / "PAUSED").exists()
        (out2 / "STOP").write_text("")
        th.join(20)
        assert ("rc", 3) in logs and any(str(x).startswith("BOOKREAD_PAUSED") for x in logs)
        assert any(str(x).startswith("BOOKREAD_RESUMED") for x in logs) and not (out2 / "pos/b00009.json").exists()
        logs.clear()
        again = Run([dict(rows[1], id="b00010")], out2, cfg, cpus[:1], logs.append)
        assert again.run(poll=0.1) == 3 and not again.first_go and any("BOOKREAD_STOPPED" in str(x) for x in logs)
        # a PAUSE that is there before the start: no engine is started until it is gone, and a PAUSED left by a run
        # that was killed is not taken for this run's answer
        out5 = tmp / "w5/read"
        out5.mkdir(parents=True)
        (out5 / "PAUSE").write_text("new\n")
        (out5 / "PAUSED").write_text("old\n")
        logs.clear()
        run5 = Run([dict(rows[1], id="b00020")], out5, cfg, cpus[:1], logs.append)
        th = threading.Thread(target=lambda: logs.append(("rc", run5.run(poll=0.1))))
        th.start()
        t0 = time.time()
        def text_or_none(f):                              # the run removes an old PAUSED at its start: it may go
            try:                                          # between a check that it is there and the read
                return f.read_text()
            except FileNotFoundError:
                return None
        while text_or_none(out5 / "PAUSED") != "new\n" and time.time() - t0 < 20:
            time.sleep(0.02)
        assert text_or_none(out5 / "PAUSED") == "new\n" and not run5.first_go and not (out5 / "pos").exists()
        (out5 / "PAUSE").unlink()
        th.join(20)
        assert ("rc", 0) in logs and (out5 / "pos/b00020.json").exists()
        # a position the engine dies at, and one after which it exits badly, are failures; the others are still read
        rows3 = [dict(rows[0], id="b00011", moves=["1i1h"]), dict(rows[1], id="b00012"),
                 dict(rows[1], id="b00014", moves=["2i2h"])]
        out3 = tmp / "w3/read"
        logs.clear()
        run3 = Run(list(rows3), out3, cfg, cpus[:2], logs.append)
        assert run3.run(poll=0.1) == 1 and run3.errors == 2 and (out3 / "pos/b00012.json").exists()
        assert len(list((out3 / "errors").glob("b00011.*.json"))) == 1 and not (out3 / "pos/b00014.json").exists()
        assert any("BOOKREAD_ERROR id=b00014 the engine's exit was 42" in str(x) for x in logs)
        # an engine that cannot be started is a failure with the position's id
        logs.clear()
        run6 = Run([dict(rows[1], id="b00030")], tmp / "w6/read", dict(cfg, engine=str(tmp / "no_such_engine")), cpus[:1],
                   logs.append)
        assert run6.run(poll=0.1) == 1 and run6.errors == 1 and any("BOOKREAD_ERROR id=b00030" in str(x) for x in logs)
        # a search that ends below the node limit is a failure even when its value is huge (only a mate line may)
        logs.clear()
        run7 = Run([dict(rows[1], id="b00031", moves=["3i3h"])], tmp / "w7/read", cfg, cpus[:1], logs.append)
        assert run7.run(poll=0.1) == 1 and any("below the limit" in str(x) for x in logs)
        assert not (tmp / "w7/read/pos").exists()
        # a mate read out: the search ends by itself below the node limit, and its last iteration is kept
        logs.clear()
        run8 = Run([dict(rows[1], id="b00032", moves=["4i4h"])], tmp / "w8/read", cfg, cpus[:1], logs.append)
        assert run8.run(poll=0.05) == 0
        r8 = json.loads((tmp / "w8/read/pos/b00032.json").read_text())
        assert r8["lines"]["1"]["mate"] == 3 and r8["depth"] == 4 and r8["nodes"] == 20 and r8["block_nodes"] == 20
        # the plan says how many lines a block has (the legal moves when fewer than MultiPV): one that the engine's
        # blocks do not have is a failure
        logs.clear()
        run9 = Run([dict(rows[1], id="b00033", legal=1)], tmp / "w9/read", cfg, cpus[:1], logs.append)
        assert run9.run(poll=0.05) == 1 and any("no completed iteration" in str(x) for x in logs)
        run9b = Run([dict(rows[1], id="b00034", legal=7)], tmp / "w9b/read", cfg, cpus[:1], logs.append)
        assert run9b.run(poll=0.05) == 0                         # more legal moves than MultiPV: MultiPV lines
        # a position over the time limit is killed and recorded as a failure
        logs.clear()
        run4 = Run([dict(rows[0], id="b00013", moves=["9i9h"])], tmp / "w4/read", cfg, cpus[:1], logs.append)
        assert run4.run(poll=0.1, limit_s=0.5) == 1 and run4.errors == 1
        assert any(str(x).startswith("BOOKREAD_TIMEOUT id=b00013") for x in logs)
    print("BOOKREAD_SELFTEST ok")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--plan", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--cpus", required=True, help="one worker per CPU, e.g. 4-11,16-27")
    r.add_argument("--engine", default=str(ENGINE))
    r.add_argument("--eval-dir", default=str(EVAL_DIR))
    r.add_argument("--nodes", type=int, default=NODES)
    r.add_argument("--multipv", type=int, default=MULTIPV)
    r.add_argument("--hash", type=int, default=HASH_MB)
    s = sub.add_parser("summary")
    f = sub.add_parser("followup")
    for x in (s, f):
        x.add_argument("--plan", required=True)
        x.add_argument("--out", required=True)
        x.add_argument("--children", nargs=2, action="append", metavar=("PLAN", "DIR"),
                       help="a later look's plan and run directory, in order (second look, then third)")
    s.add_argument("--json")
    f.add_argument("--stage", type=int, choices=(2, 3), required=True)
    f.add_argument("--dest", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.mode == "selftest":
        return selftest()
    if a.mode == "summary":
        return cmd_summary(a)
    if a.mode == "followup":
        return cmd_followup(a)
    signal.signal(signal.SIGTERM, lambda *_: SIGNALLED.append(1))
    signal.signal(signal.SIGINT, lambda *_: SIGNALLED.append(1))
    rc = 1
    try:
        rc = cmd_run(a, lambda x: print(x, flush=True))
    finally:
        print(f"BOOKREAD_EXIT rc={rc} pid={os.getpid()} {time.strftime('%F %T')}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
