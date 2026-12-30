"""Play games between two USI engines on this laptop, one game at a time (the NPU is one device).

usage: python match.py --config engines.json --a NAME --b NAME --openings openings.txt --games N --out games.jsonl
                       [--first 0] [--max-ply 320] [--tag T]
       python match.py --make-openings N --model fp32.onnx --openings openings.txt [--plies 12] [--seed 1]

engines.json: {"NAME": {"cmd": [...], "cwd": "...", "options": {"USI option": value}, "go": "byoyomi 500" | "nodes 800"}}
  In cmd, "{py}" is replaced by this Python and "{here}" by this folder.
Openings: one line per opening, "startpos moves ..." (made by sampling the fp32 net's policy; kept if the value head
calls it roughly even). Every opening is played twice with colours swapped. Game i uses opening (first + i) // 2.

The runner keeps its own cshogi board: a move that is not legal loses, "bestmove win" is checked with the declaration
rule, fourfold repetition is a draw (perpetual check loses), and max-ply is a draw. Results go to --out (one JSON per
game) and a summary line MATCH_RESULT is printed after every game.
"""

import argparse
import json
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time

import cshogi
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Engine:
    def __init__(self, name, spec):
        self.name, self.spec = name, spec
        cmd = [c.replace("{py}", sys.executable).replace("{here}", HERE) for c in spec["cmd"]]
        self.p = subprocess.Popen(cmd, cwd=spec.get("cwd") or None, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        self.send("usi")
        self.wait("usiok", 60)
        for k, v in spec.get("options", {}).items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.wait("readyok", 600)

    def _reader(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait(self, token, timeout):
        """Read lines until one starts with token. Returns (that line, lines before it)."""
        seen = []
        end = time.time() + timeout
        while True:
            try:
                line = self.q.get(timeout=max(0.1, end - time.time()))
            except queue.Empty:
                raise RuntimeError(f"{self.name}: timeout waiting for {token}")
            if line is None:
                raise RuntimeError(f"{self.name}: engine exited while waiting for {token}")
            if line.startswith(token):
                return line, seen
            seen.append(line)

    def go(self, position):
        self.send(position)
        g = self.spec["go"]
        self.send("go btime 0 wtime 0 " + g if g.startswith("byoyomi") else "go " + g)
        t0 = time.perf_counter()
        line, seen = self.wait("bestmove", 600)
        dt = time.perf_counter() - t0
        info = {}
        for s in seen:
            t = s.split()
            if s.startswith("info string STAT"):
                for kv in t[3:]:
                    if "=" in kv and not kv.startswith("top="):
                        k, v = kv.split("=", 1)
                        try:
                            info[k] = float(v)
                        except ValueError:
                            pass
            elif s.startswith("info") and "score" in t:
                i = t.index("score")
                info["score"] = (t[i + 1], t[i + 2])
                if "nodes" in t:
                    info["nodes"] = float(t[t.index("nodes") + 1])
                if "nps" in t:
                    info["nps_usi"] = float(t[t.index("nps") + 1])
        info["wall"] = dt  # measured by the runner (the engine's own "sec" must not replace it)
        return line.split()[1], info

    def quit(self):
        try:
            self.send("quit")
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def play(opening, black, white, max_ply):
    """Returns (result for black, reason, plies, per-side stats, final sfen).
    Repetition is counted here (cshogi's is_draw() already fires on the second occurrence, which is right for a
    search but not for the rules): the fourth occurrence ends the game, as a loss for a side that gave check on
    every one of its moves since the first of those four occurrences, else as a draw.
    A move that took longer than 1.5 x byoyomi + 0.05 s loses on time."""
    board = cshogi.Board()
    t = opening.split()
    moves = []
    occ = {}  # position key -> list of (number of moves played when it occurred)
    checks = []  # per move played: (mover, gave check)

    def note():
        occ.setdefault(board.zobrist_hash(), []).append(len(checks))

    def play_move(m):
        mover = board.turn
        board.push_usi(m)
        moves.append(m)
        checks.append((mover, board.is_check()))
        note()

    note()
    for m in t[2:]:
        play_move(m)
    eng = [black, white]
    stats = [{"moves": 0, "sec": 0.0, "nodes": 0.0, "t_run": 0.0, "t_prep": 0.0, "t_wait": 0.0, "t_tree": 0.0, "max_sec": 0.0, "slow": 0} for _ in range(2)]
    for e in eng:
        e.send("usinewgame")
    result, reason = None, ""
    while True:
        side = board.turn  # 0 = black
        if not list(board.legal_moves):
            result, reason = float(side == 1), "no_legal_moves"
            break
        hits = occ[board.zobrist_hash()]
        if len(hits) >= 4:
            span = checks[hits[-4]:]
            loser = next((s for s in (0, 1) if any(mv == s for mv, _ in span) and all(c for mv, c in span if mv == s)), None)
            result, reason = (0.5, "repetition") if loser is None else (float(loser == 1), "perpetual_check")
            break
        if board.move_number > max_ply:
            result, reason = 0.5, "max_ply"
            break
        mv, info = eng[side].go("position startpos moves " + " ".join(moves) if moves else "position startpos")
        st = stats[side]
        st["moves"] += 1
        st["sec"] += info["wall"]
        st["max_sec"] = max(st["max_sec"], info["wall"])
        st["nodes"] += info.get("sims", info.get("nodes", 0.0))
        for k in ("t_run", "t_prep", "t_wait", "t_tree"):
            st[k] += info.get(k, 0.0)
        g = eng[side].spec["go"].split()
        if g[0] == "byoyomi" and int(g[1]) < 30000:
            lim = int(g[1]) / 1000.0
            if info["wall"] > 1.1 * lim:
                st["slow"] += 1
            if info["wall"] > 1.5 * lim + 0.05:
                result, reason = float(side == 1), "time"
                break
        if mv == "resign":
            result, reason = float(side == 1), "resign"
            break
        if mv == "win":
            ok = board.is_nyugyoku()
            result, reason = (float(side == 0), "declaration") if ok else (float(side == 1), "bad_declaration")
            break
        legal = {cshogi.move_to_usi(m) for m in board.legal_moves}
        if mv not in legal:
            result, reason = float(side == 1), f"illegal:{mv}"
            break
        play_move(mv)
    return result, reason, len(moves), stats, board.sfen()


def elo(p):
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    return -400.0 * math.log10(1.0 / p - 1.0)


def summary(rows, a):
    """Score of engine a. The unit is an opening (its two games with colours swapped); only complete pairs enter
    the interval. The interval resamples openings; when that gives no spread (e.g. every pair won) it falls back to
    the distribution-free bound sqrt(ln(40) / (2 * pairs)), so a sweep is never reported as certain."""
    sc = [r["score_a"] for r in rows]
    n = len(sc)
    w, d, l = sum(x == 1.0 for x in sc), sum(x == 0.5 for x in sc), sum(x == 0.0 for x in sc)
    by = {}
    for r in rows:
        by.setdefault(r["opening"], []).append(r["score_a"])
    pairs = [sum(v) / 2 for v in by.values() if len(v) == 2]
    p = sum(sc) / n
    txt = f"n={n} W{w} D{d} L{l} score={100 * p:.1f}% elo={elo(p):+.0f}"
    if len(pairs) < 2:
        return txt + " [pairs < 2, no interval]"
    pp = sum(pairs) / len(pairs)
    rng = random.Random(1)
    boots = sorted(sum(rng.choice(pairs) for _ in pairs) / len(pairs) for _ in range(2000))
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    eps = math.sqrt(math.log(40) / (2 * len(pairs)))
    if hi - lo < 1e-9 or pp in (0.0, 1.0):
        lo, hi = max(0.0, pp - eps), min(1.0, pp + eps)
    return txt + f" pairs={len(pairs)} [{elo(lo):+.0f}, {elo(hi):+.0f}]"


def make_openings(a):
    import onnxruntime as ort
    from cshogi import dlshogi

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(a.model, sess_options=so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(a.seed)
    f1 = np.zeros((1, dlshogi.FEATURES1_NUM, 9, 9), dtype=np.float32)
    f2 = np.zeros((1, dlshogi.FEATURES2_NUM, 9, 9), dtype=np.float32)

    def net(board):
        dlshogi.make_input_features(board, f1[0], f2[0])
        p, v = sess.run(None, {"input": np.concatenate([f1, f2], axis=1)})
        return p[0], 1.0 / (1.0 + math.exp(-float(v[0, 0])))

    seen, lines, tries = set(), [], 0
    while len(lines) < a.make_openings and tries < 50 * a.make_openings:
        tries += 1
        board = cshogi.Board()
        ms = []
        for _ in range(a.plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            p, _ = net(board)
            z = p[[dlshogi.make_move_label(m, board.turn) for m in legal]].astype(np.float64)
            z = np.exp(z - z.max())
            z /= z.sum()
            m = legal[int(rng.choice(len(legal), p=z))]
            ms.append(cshogi.move_to_usi(m))
            board.push(m)
        if len(ms) < a.plies or not list(board.legal_moves) or board.is_check():
            continue
        _, v = net(board)
        key = board.sfen().rsplit(" ", 1)[0]
        if abs(v - 0.5) > 0.12 or key in seen:
            continue
        seen.add(key)
        lines.append("startpos moves " + " ".join(ms))
    with open(a.openings, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"OPENINGS {len(lines)} written to {a.openings} (tries {tries})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--openings", required=True)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--max-ply", type=int, default=320)
    ap.add_argument("--out")
    ap.add_argument("--tag", default="")
    ap.add_argument("--make-openings", type=int, default=0)
    ap.add_argument("--model")
    ap.add_argument("--plies", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sealed", action="store_true",
                    help="print no scores while playing (only GAME <n> done); the scores go to --out only (K2, 2026-11-29)")
    ap.add_argument("--summarize", default="", help="a finished --out file: check games first..first+games-1 are all there "
                    "exactly once with tag --tag, then print MATCH_RESULT (exit 2 if not)")
    a = ap.parse_args()
    if a.make_openings:
        make_openings(a)
        return
    if a.summarize:
        rows = [json.loads(x) for x in open(a.summarize, encoding="utf-8") if x.strip()]
        rows = [r for r in rows if r["tag"] == a.tag]
        got = sorted(r["game"] for r in rows)
        if got != list(range(a.first, a.first + a.games)):
            print(f"MATCH_INCOMPLETE {a.tag} have={len(got)} want={a.games} (no result printed)", flush=True)
            sys.exit(2)
        print(f"MATCH_RESULT {a.tag} {rows[0]['a']} vs {rows[0]['b']}: {summary(rows, rows[0]['a'])}", flush=True)
        return
    cfg = json.load(open(a.config, encoding="utf-8"))
    openings = [s.strip() for s in open(a.openings, encoding="utf-8") if s.strip()]
    ea, eb = Engine(a.a, cfg[a.a]), Engine(a.b, cfg[a.b])
    print(f"MATCH_START {a.tag} a={a.a} [{cfg[a.a]['go']}] b={a.b} [{cfg[a.b]['go']}] games={a.games}", flush=True)
    rows = []
    try:
        for i in range(a.games):
            g = a.first + i
            op = g // 2
            a_black = g % 2 == 0
            black, white = (ea, eb) if a_black else (eb, ea)
            t0 = time.time()
            res, reason, plies, stats, sfen = play(openings[op % len(openings)], black, white, a.max_ply)
            score_a = res if a_black else 1.0 - res
            sa, sb = (stats[0], stats[1]) if a_black else (stats[1], stats[0])
            row = {"tag": a.tag, "game": g, "opening": op, "a": a.a, "b": a.b, "a_black": a_black, "score_a": score_a,
                   "reason": reason, "plies": plies, "wall": round(time.time() - t0, 1), "stat_a": sa, "stat_b": sb, "final": sfen}
            rows.append(row)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            def nps(s):
                return s["nodes"] / s["sec"] if s["sec"] > 0 else 0

            def split(s):
                return "/".join(f"{100 * s[k] / s['sec']:.0f}" for k in ("t_run", "t_wait", "t_tree")) if s["sec"] > 0 else "-"

            if a.sealed:
                print(f"GAME {g} done", flush=True)     # nothing else: the move times would tell a loss on time
                continue
            print(f"GAME {g} op={op} a_black={int(a_black)} score_a={score_a} {reason} plies={plies} wall={row['wall']}s "
                  f"nps_a={nps(sa):.0f} nps_b={nps(sb):.0f} maxsec_a={sa['max_sec']:.2f} maxsec_b={sb['max_sec']:.2f} slow_a={sa['slow']} slow_b={sb['slow']} "
                  f"split_a(net/wait/tree)={split(sa)} split_b={split(sb)}", flush=True)
            print(f"MATCH_RESULT {a.tag} {a.a} vs {a.b}: {summary(rows, a.a)}", flush=True)
        print(f"MATCH_PLAYED {a.tag} games={len(rows)}", flush=True)
    finally:
        ea.quit()
        eb.quit()


if __name__ == "__main__":
    main()
