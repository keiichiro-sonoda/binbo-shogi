#!/usr/bin/env python3
"""Task 344 (reports/task344_two_settings_clock.md): 1 組 = 同じ出だしで先後を入れ替えた 2 局を, 持ち時間 + 加算で指す進行役 (ポンダーなし)。

  clock_pair.py --bin <エンジン> --eval <評価関数の場所> --seed S --base-ms 60000 --inc-ms 2000 --a-opt K=V … --b-opt K=V …
  clock_pair.py selftest        偽のエンジンで約 5 秒

標準出力に, 頭 (設定), 1 局 1 行の記録 (21 列), status=ok を出す。a = 腕, b = 相手。1 局目は a が先手。
- 時計: 手番の側に position と go を送る直前から bestmove の行を受けるまでを消費とする。go で送る残りは「この手の加算を足す前の残り」。
  指したら 残り = 残り + 加算 − 消費。消費が 残り + 加算 を越えたら時間切れ負け (Task 333 の進行役と同じ)。
- 出だし: 種から決まる乱数の 6 手 (時計を動かさない。同じ局面の繰り返しは無い)。
- 裁定 (合法手なし, 千日手, 連続王手, 宣言勝ち, 512 手) は experiments/clock/clock_match.py の Rules。
- エンジンの異常 (起動しない, 落ちる, 非合法手, 不正な宣言) は終了コード 3 で, その組の記録は使えない。
依存: 標準ライブラリと cshogi。
"""
import argparse
import os
from pathlib import Path
import queue
import random
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clock"))
import cshogi                                   # noqa: E402
import clock_match as CM                        # noqa: E402

PLIES, MAX_PLIES = 6, 512


class Fault(Exception):
    pass


class Clock:
    """[先手, 後手] の残り (ミリ秒)。"""
    def __init__(self, base, inc):
        self.left, self.inc, self.low = [float(base)] * 2, inc, [float(base)] * 2

    def go(self):
        return f"go btime {int(self.left[0])} wtime {int(self.left[1])} binc {self.inc} winc {self.inc}"

    def limit(self, side):
        return self.left[side] + self.inc

    def spend(self, side, ms):
        """時間内なら True。low = 指した時点で, 締め切りまで余っていた時間の最小。"""
        self.low[side] = min(self.low[side], self.limit(side) - ms)
        self.left[side] = self.limit(side) - ms
        return self.left[side] >= 0


class Engine:
    def __init__(self, argv, options, eval_dir=None):
        self.q = queue.Queue()
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self.read, daemon=True).start()
        self.send("usi")
        offered = {m[1] for x in self.wait("usiok", 60)[1] for m in [re.match(r"option name (\S+) type", x)] if m}
        for k, v in [*([("EvalDir", eval_dir)] if eval_dir else []), *options]:
            if k not in offered:
                raise Fault(f"unknown option {k}")
            self.send(f"setoption name {k} value {v}")

    def read(self):
        for raw in self.p.stdout:
            self.q.put((time.monotonic_ns(), raw.strip()))
        self.q.put((time.monotonic_ns(), None))

    def send(self, line):
        try:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
        except OSError as e:
            raise Fault("engine stdin closed") from e

    def wait(self, word, seconds, start=None):
        """word で始まる行まで。(受けた時刻, それまでの行 + その行)。締め切りは行を受けた時刻で見る。過ぎたら TimeoutError。"""
        start = start or time.monotonic_ns()
        end, lines = start + int(seconds * 1e9), []
        while True:
            try:
                stamp, line = self.q.get(timeout=max(0.0, (end - time.monotonic_ns()) / 1e9) + 0.5)      # 0.5 秒は, 受けた行が届くまでの猶予
            except queue.Empty:
                raise TimeoutError(word) from None
            if line is None:
                raise Fault("engine exited")
            if stamp > end:
                raise TimeoutError(word)
            lines.append(line)
            if line.startswith(word):
                return stamp, lines

    def new_game(self):
        self.send("isready")
        self.wait("readyok", 120)
        self.send("usinewgame")

    def close(self):
        try:
            self.send("quit")
            self.p.wait(5)
        except (Fault, subprocess.TimeoutExpired):
            self.p.kill()
            self.p.wait()


def make_opening(seed):
    rng = random.Random(seed)
    while True:
        rules, moves = CM.Rules(), []
        for _ in range(PLIES):
            legal = sorted(cshogi.move_to_usi(m) for m in rules.board.legal_moves)
            if not legal:
                break
            moves.append(rng.choice(legal))
            rules.push(moves[-1])
        if len(moves) == PLIES and list(rules.board.legal_moves) and all(len(v) == 1 for v in rules.seen.values()):
            return moves


def reads(lines):
    """最後の info の (深さ, ノード数)。"""
    for x in reversed(lines):
        d, n = re.search(r"\bdepth (\d+)", x), re.search(r"\bnodes (\d+)", x)
        if x.startswith("info ") and d and n:
            return int(d[1]), int(n[1])
    return 0, 0


def play(engines, opening, base, inc):
    """engines = [先手, 後手]。(勝った側か −1, 理由, 手数, 時計, 側ごとの [(深さ, ノード, ミリ秒)])"""
    rules, moves, clock, log = CM.Rules(), list(opening), Clock(base, inc), [[], []]
    for m in opening:
        rules.push(m)
    for e in engines:
        e.new_game()
    done = lambda w, why: (w, why, len(moves), clock, log)
    while True:
        side = rules.board.turn
        if not list(rules.board.legal_moves):
            return done(1 - side, "no_legal_moves")
        if len(moves) >= MAX_PLIES:
            return done(-1, "max_plies")
        e = engines[side]
        start = time.monotonic_ns()
        try:
            e.send("position startpos moves " + " ".join(moves))
            e.send(clock.go())
            stamp, lines = e.wait("bestmove", clock.limit(side) / 1000, start)
        except TimeoutError:
            clock.spend(side, clock.limit(side) + 1)
            return done(1 - side, "time_forfeit")
        ms = (stamp - start) / 1e6
        log[side].append((*reads(lines), ms))
        if not clock.spend(side, ms):
            return done(1 - side, "time_forfeit")
        move = lines[-1].split()[1]
        if move == "win":
            if not rules.declaration(clock.left[side]):
                raise Fault("invalid declaration")
            return done(side, "declaration")
        if move == "resign":
            return done(1 - side, "resign")
        try:
            end = rules.push(move)
        except ValueError as x:
            raise Fault(str(x)) from x
        moves.append(move)
        if end:
            return done(*end)


def run(argv_a, argv_b, opt_a, opt_b, seed, base, inc, out, eval_dir=None):
    opening = make_opening(seed)
    show = lambda o: ",".join(f"{k}:{v}" for k, v in o)
    out(f"clock-pair seed={seed} games=2 opening_plies={PLIES} max_plies={MAX_PLIES} base_ms={base} inc_ms={inc} ponder=no")
    out(f"a=[{show(opt_a)}] b=[{show(opt_b)}]")
    es = []
    try:
        es.append(Engine(argv_a, opt_a, eval_dir))
        es.append(Engine(argv_b, opt_b, eval_dir))
        for g, a_side in ((1, 0), (2, 1)):
            t = time.monotonic()
            winner, why, plies, clock, log = play(es if a_side == 0 else es[::-1], opening, base, inc)
            row = [g, "white" if a_side else "black", seed, "draw" if winner < 0 else "win" if winner == a_side else "loss", why, plies, round((time.monotonic() - t) * 1000, 1)]
            for s in (a_side, 1 - a_side):
                n = len(log[s])
                row += [n, *(round(sum(x[k] for x in log[s]) / max(n, 1), 3) for k in (0, 1, 2))]
            for s in (a_side, 1 - a_side):                # 締め切りまでの余りの最小, 終わりの残り
                row += [round(clock.low[s], 1), round(clock.left[s], 1)]
            out("\t".join(map(str, [*row, "-", " ".join(opening)])))
    finally:
        for e in es:
            e.close()
    out("status=ok")


FAKE = r'''
import sys, time, random; import cshogi
delay, bad, n = float(sys.argv[1]), sys.argv[2], 0
for line in sys.stdin:
    t = line.split()
    if t[0] == "usi": print("option name Threads type spin default 1 min 1 max 9\nusiok", flush=True)
    elif t[0] == "isready": print("readyok", flush=True)
    elif t[0] == "position":
        b = cshogi.Board()
        for m in t[3:]: b.push_usi(m)
    elif t[0] == "go":
        n += 1; time.sleep(delay)
        if bad == "die" and n == 3: sys.exit(1)
        ms = sorted(cshogi.move_to_usi(m) for m in b.legal_moves)
        print("info depth 7 nodes %d" % int(t[2 if b.turn == 0 else 4]), flush=True)
        print("bestmove " + ("1a1a" if bad == "illegal" and n == 3 else random.Random(len(ms) + n).choice(ms)), flush=True)
    elif t[0] == "quit": break
'''


def selftest():
    c = Clock(1000, 200)
    assert c.go() == "go btime 1000 wtime 1000 binc 200 winc 200" and c.limit(0) == 1200       # 送る残りは加算の前, 締め切りは加算のあと
    assert c.spend(0, 300) and c.left == [900, 1000] and c.go().startswith("go btime 900 wtime 1000 ") and c.low == [900, 1000]
    assert c.spend(1, 1200) and c.left[1] == 0 and c.low[1] == 0 and c.go().startswith("go btime 900 wtime 0 ")     # ちょうどは時間内
    assert c.spend(1, 150) and c.left[1] == 50 and not c.spend(1, 251) and c.left[1] < 0 and c.left[0] == 900
    ops = [make_opening(s) for s in range(300)]
    assert ops == [make_opening(s) for s in range(300)] and all(len(o) == PLIES for o in ops) and len({tuple(o) for o in ops}) > 295
    assert reads(["info depth 3 nodes 10", "info depth 5 seldepth 9 nodes 77 pv x", "info string depth", "bestmove 7g7f"]) == (5, 77)
    e = lambda d, bad="ok": [sys.executable, "-B", "-c", FAKE, str(d), bad]
    one = [("Threads", 1)]

    def go(a, b, base, inc, seed=5):
        o = []
        run(a, b, one, one, seed, base, inc, o.append)
        assert o[0].startswith(f"clock-pair seed={seed} games=2 ") and o[1] == "a=[Threads:1] b=[Threads:1]" and o[-1] == "status=ok"
        return [x.split("\t") for x in o[2:-1]]
    global MAX_PLIES
    MAX_PLIES = 40
    r = go(e(0.002), e(0.002), 300, 60)
    assert [x[1] for x in r] == ["black", "white"] and all(len(x) == 21 for x in r) and r[0][20] == r[1][20] and all(x[4] == "max_plies" and x[3] == "draw" for x in r), r
    for x in r:                                          # 時計の合計: 終わりの残り = 300 + 60 × 手 − 消費
        for m, ms, left in ((7, 10, 16), (11, 14, 18)):
            assert int(x[m]) == 17 and abs(300 + 60 * int(x[m]) - int(x[m]) * float(x[ms]) - float(x[left])) < 1, x
        assert float(x[8]) == 7 and 300 < float(x[9]) < 1300
    r = go(e(0.002), e(0.13), 100, 60)                   # 遅い相手 b は時間切れ: どちらの色でも腕の勝ち
    assert [(x[3], x[4]) for x in r] == [("win", "time_forfeit")] * 2 and all(float(x[18]) < 0 <= float(x[16]) for x in r), r
    r = go(e(0.13), e(0.002), 100, 60)
    assert [(x[3], x[4]) for x in r] == [("loss", "time_forfeit")] * 2, r
    for bad in ("die", "illegal"):
        try:
            go(e(0.002), e(0.002, bad), 300, 60)
            raise AssertionError(bad)
        except Fault:
            pass
    print("CLOCK_PAIR_SELFTEST_OK")


def main():
    if sys.argv[1:] == ["selftest"]:
        selftest()
        return
    ap = argparse.ArgumentParser()
    for k in ("--bin", "--eval"):
        ap.add_argument(k, required=True)
    for k in ("--seed", "--base-ms", "--inc-ms"):
        ap.add_argument(k, type=int, required=True)
    kv = lambda x: tuple(x.split("=", 1))
    for k in ("--a-opt", "--b-opt"):
        ap.add_argument(k, type=kv, action="append", default=[])
    a = ap.parse_args()
    # 記録の頭には EvalDir を書かない (置き場は機械で違う)。指紋は呼ぶ側の道具が照らす
    try:
        run([a.bin], [a.bin], a.a_opt, a.b_opt, a.seed, a.base_ms, a.inc_ms, lambda x: print(x, flush=True), a.eval)
    except (Fault, TimeoutError) as x:
        print(f"status=fault {x}", flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
