"""The laptop NPU engine made fit for clock games (floodgate-300-10F): the same PUCT search and net code as puct_engine.py,
plus time control, stop, setoption, gameover and checked position moves. puct_engine.py is left as it was (its sha256 is in
the match records of reports/npu_k2_distill.md and reports/npu_bignet.md).

usage: python fg_engine.py --model X_xint8.onnx --vhead X_vhead.npz --ep npu --pack 4 --pack-m 2 --pipeline 1
                           [--cache-dir D --cache-key K] [--expect-model SHA256 --expect-vhead SHA256] [--log FILE]
USI: usi, isready, usinewgame, setoption (known: MarginMs, ReserveMs, MovesToGo, MinThinkMs, IncUse, MaxThinkMs; others
     are ignored),
     position (startpos | sfen ...) [moves ...], go (btime wtime binc winc byoyomi | infinite | ponder | nodes N),
     stop, ponderhit, gameover, quit.
stdout carries USI only and is flushed after every line. Diagnostics go to --log (a file), never to stderr: a bridge that
does not read stderr could block the engine once the pipe is full.

Time (per move, from the moment the "go" line was read):
  margin = min(MarginMs, (remaining + byoyomi) / 2)
  usable = remaining - margin                          (the increment is not counted on: on the server it comes after the move)
  target = max(0, usable - ReserveMs) / MovesToGo + IncUse% * inc + byoyomi
  With 300 s + 10 s the first move gets (300 - 1.5 - 30) / 35 + 8 = 15.7 s, and the clock settles well above ReserveMs
  (each move takes about 8 s + rounding of the 10 s added), so a network delay of a few seconds does not lose on time.
  budget = clamp(target, MinThinkMs, min(MaxThinkMs, usable + byoyomi))     and never above usable + byoyomi
The net (and the NPU) is loaded and warmed up at the first isready, so the first move does not pay the start-up.
A move list in "position" is applied only while every move matches a legal move of the current position (USI string);
on a mismatch the rest is dropped, a line goes to the log, and later "go" still answers a legal move of the position kept.
"""

import argparse
import hashlib
import math
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cshogi
import numpy as np
import onnxruntime as ort
from cshogi import dlshogi

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ep", default="npu")
ap.add_argument("--pack", type=int, default=4)
ap.add_argument("--pack-m", type=int, default=2, help="indicator channels of the packed model")
ap.add_argument("--vhead", default="", help="npz with v2/v3 of the value head when the packed graph stops at v1")
ap.add_argument("--batch", type=int, default=0)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--cache-dir", default="")
ap.add_argument("--cache-key", default="puct")
ap.add_argument("--cpuct", type=float, default=1.5)
ap.add_argument("--fpu", type=float, default=0.2)
ap.add_argument("--resign", type=float, default=0.02)
ap.add_argument("--pipeline", type=int, default=1)
ap.add_argument("--name", default="npu-k2")
ap.add_argument("--expect-model", default="", help="sha256 the model file must have (checked at the first isready)")
ap.add_argument("--expect-vhead", default="")
ap.add_argument("--blank-slots-after-warmup", action="store_true",
                help="packed net: after the warm-up search at isready, blank all slots again (as fresh), so a game starts "
                     "from empty slots like the FukauraOu NPU build (default: the warm-up boards stay, as before)")
ap.add_argument("--log", default="", help="append one line per move here (time budget, used, nodes)")
args = ap.parse_args()

G = args.pack
B = args.batch or (G * G if G else 1)
INSTALL = os.environ.get("RYZEN_AI_INSTALLATION_PATH", r"C:\Program Files\RyzenAI\1.7.0")
XCLBIN = os.path.join(INSTALL, "voe-4.0-win_amd64", "xclbins", "phoenix", "4x4.xclbin")
DRAW = 0.5
CPUCT, FPU = args.cpuct, args.fpu
if args.pipeline:
    sys.setswitchinterval(float(os.environ.get("PUCT_SWITCH", "0.0001")))  # see puct_engine.py

OPT = {"MarginMs": 1500, "ReserveMs": 30000, "MovesToGo": 35, "MinThinkMs": 200, "IncUse": 80, "MaxThinkMs": 60000}
OPT_RANGE = {"MarginMs": (0, 60000), "ReserveMs": (0, 600000), "MovesToGo": (1, 200), "MinThinkMs": (0, 60000), "IncUse": (0, 100), "MaxThinkMs": (100, 600000)}

LABEL = np.full((2, 65536), -1, dtype=np.int32)


def labels_of(legal, turn):
    m16 = np.array(legal, dtype=np.int64) & 0xFFFF
    lab = LABEL[turn][m16]
    if lab.min() < 0:
        for j in np.nonzero(lab < 0)[0]:
            LABEL[turn][m16[j]] = dlshogi.make_move_label(legal[j], turn)
        lab = LABEL[turn][m16]
    return lab


OUT_LOCK = threading.Lock()


def out(s):
    with OUT_LOCK:
        sys.stdout.write(s + "\n")
        sys.stdout.flush()


def log(s):
    if args.log:
        try:
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + s + "\n")
        except OSError:
            pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Net:
    def __init__(self):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if args.threads:
            so.intra_op_num_threads = args.threads
        if args.ep == "npu":
            self.sess = ort.InferenceSession(args.model, sess_options=so, providers=["VitisAIExecutionProvider"], provider_options=[{
                "target": "X1", "xlnx_enable_py3_round": 0, "xclbin": XCLBIN,
                "cache_dir": args.cache_dir or os.path.join(os.path.dirname(args.model), "vaip_cache"),
                "cache_key": args.cache_key, "enable_cache_file_io_in_mem": 0,
            }])
        elif args.ep == "dml":
            self.sess = ort.InferenceSession(args.model, sess_options=so, providers=["DmlExecutionProvider"])
        else:
            self.sess = ort.InferenceSession(args.model, sess_options=so, providers=["CPUExecutionProvider"])
        self.f1 = [np.zeros((B, dlshogi.FEATURES1_NUM, 9, 9), dtype=np.float32) for _ in range(2)]
        self.f2 = [np.zeros((B, dlshogi.FEATURES2_NUM, 9, 9), dtype=np.float32) for _ in range(2)]
        self.vh = None
        if G:
            self.S = 10 * G - 1
            self.blank()
            if args.vhead:
                z = np.load(args.vhead)
                self.vh = (z["v2_weight"].T.copy(), z["v2_bias"], z["v3_weight"].T.copy(), z["v3_bias"])
        else:
            self.x = np.zeros((1, 119, 9, 9), dtype=np.float32)
        self.t_run = self.t_prep = 0.0
        self.calls = self.evals = 0

    def blank(self):
        """packed net: all slots empty, indicator channels set on the border cells"""
        self.x = np.zeros((1, 119 + args.pack_m, self.S, self.S), dtype=np.float32)
        for r in range(self.S):
            for c in range(self.S):
                if r % 10 == 9 or c % 10 == 9:
                    self.x[0, 119:, r, c] = 64.0  # K0 of pack_build.py

    def run(self, n, buf):
        """Evaluate the first n positions of feature buffer buf. Returns (policy [n, 2187], value logit [n])."""
        t0 = time.perf_counter()
        f1, f2 = self.f1[buf], self.f2[buf]
        pol = np.empty((n, 2187), dtype=np.float32)
        val = np.empty(n, dtype=np.float32)
        t_run = 0.0
        x = self.x
        if G:
            for s in range(0, n, G * G):
                m = min(G * G, n - s)
                for k in range(m):
                    r, c = divmod(k, G)
                    x[0, :62, r * 10 : r * 10 + 9, c * 10 : c * 10 + 9] = f1[s + k]
                    x[0, 62:119, r * 10 : r * 10 + 9, c * 10 : c * 10 + 9] = f2[s + k]
                t1 = time.perf_counter()
                p, v = self.sess.run(None, {"input": x})
                t_run += time.perf_counter() - t1
                self.calls += 1
                for k in range(m):
                    r, c = divmod(k, G)
                    pol[s + k] = p[0, :, r * 10 : r * 10 + 9, c * 10 : c * 10 + 9].reshape(-1)
                if self.vh is None:
                    for k in range(m):
                        val[s + k] = v[0, 0, k // G, k % G]
                else:
                    h = np.stack([v[0, :, (k // G) * 10 : (k // G) * 10 + 9, (k % G) * 10 : (k % G) * 10 + 9].reshape(-1) for k in range(m)])
                    h = np.maximum(h @ self.vh[0] + self.vh[1], 0.0)
                    val[s : s + m] = (h @ self.vh[2] + self.vh[3]).reshape(-1)
        else:
            for k in range(n):
                x[0, :62] = f1[k]
                x[0, 62:] = f2[k]
                t1 = time.perf_counter()
                p, v = self.sess.run(None, {"input": x})
                t_run += time.perf_counter() - t1
                self.calls += 1
                pol[k] = p[0]
                val[k] = v[0, 0]
        self.evals += n
        self.t_run += t_run
        self.t_prep += time.perf_counter() - t0 - t_run
        return pol, val


class Node:
    __slots__ = ("moves", "P", "N", "W", "Q", "U", "children", "sumN", "v", "fpu", "terminal", "pending", "turn")

    def __init__(self, turn):
        self.moves = None
        self.sumN = 0
        self.v = 0.5
        self.terminal = None
        self.pending = False
        self.turn = turn


def terminal_value(board, legal):
    """Value for the side to move if this position is decided without the net, else None.
    cshogi's is_draw() fires on the first repetition: a repeated position counts as a draw, and a repetition reached by
    perpetual check counts as a loss for the checking side (REPETITION_WIN / LOSE), as the rules say for the fourth."""
    d = board.is_draw()
    if d == cshogi.REPETITION_DRAW:
        return DRAW
    if d == cshogi.REPETITION_WIN or d == cshogi.REPETITION_SUPERIOR:
        return 1.0
    if d == cshogi.REPETITION_LOSE or d == cshogi.REPETITION_INFERIOR:
        return 0.0
    if not legal:
        return 0.0
    if board.is_nyugyoku():
        return 1.0
    if not board.is_check() and board.mate_move_in_1ply():
        return 1.0
    return None


def expand(node, legal, pol_row, val_logit):
    z = pol_row[labels_of(legal, node.turn)]
    z = np.exp(z - z.max())
    z /= z.sum()
    order = np.argsort(-z)
    node.moves = [legal[i] for i in order]
    node.P = P = z[order]
    n = len(legal)
    node.N = np.zeros(n, dtype=np.float32)
    node.W = np.zeros(n, dtype=np.float32)
    node.v = v = 1.0 / (1.0 + math.exp(-float(val_logit)))
    node.fpu = fpu = max(0.0, v - FPU)
    node.Q = np.full(n, fpu, dtype=np.float32)
    node.U = P.copy()
    node.children = [None] * n
    node.pending = False


def backup(path, v):
    for node, i in reversed(path):
        v = 1.0 - v
        w = node.W[i] + v
        node.W[i] = w
        node.Q[i] = w / node.N[i]


def discard(path):
    for node, i in path:
        n = node.N[i] - 1.0
        node.N[i] = n
        node.Q[i] = node.W[i] / n if n > 0 else node.fpu
        node.U[i] = node.P[i] / (1.0 + n)
        node.sumN -= 1


class Search:
    def __init__(self, net):
        self.net = net
        self.board = cshogi.Board()
        self.pool = ThreadPoolExecutor(max_workers=1) if args.pipeline else None

    def gather(self, root, buf, want):
        board, f1, f2 = self.board, self.net.f1[buf], self.net.f2[buf]
        items, done, tries = [], 0, 0
        sqrt = math.sqrt
        while len(items) + done < want and tries < 2 * B:
            tries += 1
            node, path = root, []
            while True:
                i = int((node.Q + (CPUCT * sqrt(node.sumN + 1)) * node.U).argmax())
                n = node.N[i] + 1.0
                node.N[i] = n
                node.Q[i] = node.W[i] / n
                node.U[i] = node.P[i] / (1.0 + n)
                node.sumN += 1
                path.append((node, i))
                board.push(node.moves[i])
                child = node.children[i]
                if child is None:
                    child = node.children[i] = Node(board.turn)
                    lg = list(board.legal_moves)
                    tv = terminal_value(board, lg)
                    if tv is not None:
                        child.terminal = tv
                        backup(path, tv)
                        done += 1
                    else:
                        child.pending = True
                        k = len(items)
                        board._dlshogi_make_input_features(f1[k], f2[k])
                        items.append((child, lg, path))
                    break
                if child.terminal is not None:
                    backup(path, child.terminal)
                    done += 1
                    break
                if child.pending:
                    discard(path)
                    break
                node = child
            for _ in path:
                board.pop()
        return items, done

    @staticmethod
    def apply(items, res):
        pol, val = res
        for k, (node, lg, path) in enumerate(items):
            expand(node, lg, pol[k], val[k])
            backup(path, node.v)
        return len(items)

    def go(self, clock, max_nodes, stop):
        """clock(): True when the time is up (re-read every batch, so ponderhit can set a deadline). stop: Event."""
        net, board = self.net, self.board
        t_start = time.perf_counter()
        if board.is_nyugyoku():
            return "win", {}
        legal = list(board.legal_moves)
        if not legal:
            return "resign", {}
        root = Node(board.turn)
        board._dlshogi_make_input_features(net.f1[0][0], net.f2[0][0])
        pol, val = net.run(1, 0)
        expand(root, legal, pol[0], val[0])
        sims = 0
        inflight = None
        buf = 0
        while True:
            pending = len(inflight[1]) if inflight else 0
            halt = stop.is_set() or clock() or (max_nodes and sims + pending >= max_nodes) or len(root.moves) == 1
            items, done = ([], 0) if halt else self.gather(root, buf, B if not max_nodes else min(B, max_nodes - sims - pending))
            sims += done
            if inflight:
                res = inflight[0].result()
                prev = inflight[1]
                inflight = (self.pool.submit(net.run, len(items), buf), items) if items else None
                if items:
                    buf ^= 1
                    items = []
                sims += self.apply(prev, res)
            if items:
                if self.pool:
                    inflight = (self.pool.submit(net.run, len(items), buf), items)
                    buf ^= 1
                else:
                    sims += self.apply(items, net.run(len(items), buf))
            if halt and not inflight:
                break
        best = int((root.N + 1e-3 * root.P).argmax())
        q = float(root.W[best] / root.N[best]) if root.N[best] > 0 else root.v
        el = time.perf_counter() - t_start
        pv, node = [], root
        while node is not None and node.moves is not None and len(pv) < 8:
            i = int(node.N.argmax())
            if node.N[i] == 0:
                break
            pv.append(cshogi.move_to_usi(node.moves[i]))
            node = node.children[i]
        stat = {"sims": sims, "sec": el, "q": q, "pv": pv}
        if q < args.resign and sims >= 64:
            return "resign", stat
        return cshogi.move_to_usi(root.moves[best]), stat


def budget_ms(tok, side_black):
    """Think time in ms for one move from the go tokens, or None for no limit (infinite / ponder before ponderhit)."""
    v = {}
    for k in range(1, len(tok) - 1):
        if tok[k] in ("btime", "wtime", "binc", "winc", "byoyomi", "nodes", "movetime"):
            try:
                v[tok[k]] = int(tok[k + 1])
            except ValueError:
                pass
    if "movetime" in v:
        return max(0, v["movetime"] - OPT["MarginMs"]), v
    rem = v.get("btime" if side_black else "wtime")
    inc = v.get("binc" if side_black else "winc", 0)
    byo = v.get("byoyomi", 0)
    if rem is None and not byo:
        return None, v
    rem = rem or 0
    margin = min(OPT["MarginMs"], (rem + byo) // 2)  # with little time left (or byoyomi only) keep half instead
    usable = rem - margin
    hard = usable + byo
    target = max(0, usable - OPT["ReserveMs"]) / OPT["MovesToGo"] + inc * OPT["IncUse"] / 100.0 + byo
    b = min(max(target, OPT["MinThinkMs"]), OPT["MaxThinkMs"], hard)
    return max(0, int(b)), v


class Reader(threading.Thread):
    """Reads stdin. stop / quit / ponderhit act at once (the search runs on the main thread); every line is queued."""

    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.ponderhit_at = None

    def run(self):
        for line in sys.stdin:
            t = time.perf_counter()
            w = line.split()
            if w and w[0] in ("stop", "quit"):
                self.stop.set()
            elif w and w[0] == "ponderhit":
                self.ponderhit_at = t
            self.q.put((line, t))
        self.stop.set()
        self.q.put((None, time.perf_counter()))


def set_position(board, t):
    """Apply 'position ...' with every move checked against the legal moves (USI string match)."""
    if len(t) < 2:
        return
    i = 1
    if t[1] == "startpos":
        board.reset()
        i = 2
    elif t[1] == "sfen":
        j = t.index("moves") if "moves" in t else len(t)
        try:
            board.set_sfen(" ".join(t[2:j]))
        except Exception as e:  # noqa: BLE001 (a bad sfen: keep the start position and say so in the log)
            log(f"BAD_SFEN {' '.join(t[2:j])} {e!r}")
            board.reset()
        i = j
    else:
        log(f"BAD_POSITION {' '.join(t)}")
        return
    if i < len(t) and t[i] == "moves":
        for m in t[i + 1 :]:
            legal = {cshogi.move_to_usi(x): x for x in board.legal_moves}
            if m not in legal:
                log(f"ILLEGAL_IN_POSITION {m} at ply {board.move_number} (rest dropped)")
                break
            board.push(legal[m])


def main():
    net = search = None
    board_ready = cshogi.Board()
    rd = Reader()
    rd.start()
    pondering = False
    while True:
        line, t_recv = rd.q.get()
        if line is None:
            break
        t = line.split()
        if not t:
            continue
        c = t[0]
        if c == "usi":
            out(f"id name {args.name}")
            out("id author binbo-shogi")
            for k, (lo, hi) in OPT_RANGE.items():
                out(f"option name {k} type spin default {OPT[k]} min {lo} max {hi}")
            out("usiok")
        elif c == "setoption":
            if "name" in t:
                ni = t.index("name")
                vi = t.index("value") if "value" in t else len(t)
                name = " ".join(t[ni + 1 : vi])
                val = " ".join(t[vi + 1 :])
                if name in OPT:
                    try:
                        lo, hi = OPT_RANGE[name]
                        OPT[name] = min(hi, max(lo, int(val)))
                    except ValueError:
                        log(f"BAD_OPTION {name}={val}")
                # unknown options (USI_Hash, USI_Ponder, ...) are ignored
        elif c == "isready":
            if net is None:
                for path, want in ((args.model, args.expect_model), (args.vhead, args.expect_vhead)):
                    if want and path:
                        got = sha256(path)
                        if got != want.lower():
                            log(f"SHA256_MISMATCH {path} got={got} want={want}")
                            out(f"info string SHA256_MISMATCH {os.path.basename(path)}")
                            sys.exit(3)
                t0 = time.perf_counter()
                net = Net()
                search = Search(net)
                search.board.reset()
                search.go(lambda: False, max(4 * B, 2), threading.Event())  # warm up (the first NPU calls load the graph)
                if G and args.blank_slots_after_warmup:
                    net.blank()
                log(f"READY model={os.path.basename(args.model)} ep={args.ep} load+warmup={time.perf_counter() - t0:.2f}s")
                search.board = board_ready
            out("readyok")
        elif c == "usinewgame":
            board_ready.reset()
        elif c == "position":
            set_position(board_ready, t)
        elif c == "go":
            if search is None:  # go before isready (a bridge should not do this): load now, the clock is already running
                net = Net()
                search = Search(net)
                search.board = board_ready
            side_black = board_ready.turn == cshogi.BLACK
            pondering = "ponder" in t
            b, v = budget_ms(t, side_black)
            if "infinite" in t:
                b = None
            nodes = v.get("nodes", 0)
            rd.ponderhit_at = None
            deadline = [math.inf if (b is None or pondering) else t_recv + b / 1000.0]

            def clock(deadline=deadline, b=b):
                if pondering and rd.ponderhit_at is not None and deadline[0] == math.inf and b is not None:
                    deadline[0] = rd.ponderhit_at + b / 1000.0
                return time.perf_counter() >= deadline[0]

            mv, st = search.go(clock, nodes, rd.stop)
            used = time.perf_counter() - t_recv
            if st:
                cp = int(max(-9999, min(9999, -600.0 * math.log(1.0 / max(1e-6, min(1 - 1e-6, st["q"])) - 1.0))))
                out(f"info nodes {st['sims']} time {int(used * 1000)} score cp {cp} pv {' '.join(st['pv'])}")
            out(f"bestmove {mv}")
            log(f"MOVE ply={board_ready.move_number} side={'b' if side_black else 'w'} budget_ms={b} used_ms={used * 1000:.0f} "
                f"nodes={st.get('sims', 0) if st else 0} rem={v.get('btime' if side_black else 'wtime')} move={mv}")
            pondering = False
        elif c == "stop":
            rd.stop.clear()  # the search (if any) has already ended; a late stop must not cut the next one
        elif c == "ponderhit":
            pass  # handled by the reader while searching
        elif c == "gameover":
            log(f"GAMEOVER {' '.join(t[1:])}")
        elif c == "quit":
            break
    if search and search.pool:
        search.pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
