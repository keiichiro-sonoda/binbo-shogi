#!/usr/bin/env python3
"""USI エンジンの前に挟む中継: 序盤の手だけ, やねうら王の SlowMover (目安の思考時間の倍率, 百分率) を下げる (Task 284, 試験用)。

  usi_opening_slowmover_proxy.py --plies 40 --opening 50 --normal 100 -- <エンジンの実行ファイル> [引数...]
    これから読む手が対局の --plies 手目まで (平手の初手が 1 手目) なら `setoption name SlowMover value <opening>` を,
    それより後なら `<normal>` を, `go` (go ponder も) の直前に送る。値が前に送ったものと同じなら送らない。
    ほかの行は 1 行ずつそのまま中継する。持ち時間 (btime / wtime / binc / winc) は書き換えない。

なぜ go の直前か: やねうら王は setoption を受けると読みが終わるのを待ってから値を替え, 時間配分は go のたびに
その時点の SlowMover を読む (timeman.cpp の init_, usi.cpp の setoption。手元の版 9.41git で確かめた)。
GUI や bridge は, 前の読みを stop で止めて bestmove を受けてから次の position / go を送るので, go の直前は読みが止まっている。
先読み (go ponder) の局面は相手の予想手まで進んでいるので, そのとき数える手数は「自分が次に指す手」の手数になる。
ponderhit では時間配分はやり直されないので, go ponder のときの値がそのまま使われる。

手数の数え方: `position startpos moves ...` は 手の数 + 1。`position sfen <盤> <手番> <持ち駒> <手数> moves ...` は
sfen の手数 + 手の数 (sfen の手数が省かれていたら 1 とみなす)。

stdout は子の USI 出力だけ。この中継の記録は stderr (--verbose のときだけ 1 回の切り替えごとに 1 行)。
エンジンの本体は変えない (この中継は USI の行を足すだけで, エンジンのコードは含まない)。

  usi_opening_slowmover_proxy.py --selftest
"""
import argparse
import os
import signal
import subprocess
import sys
import threading

NO_TM = ("infinite", "mate", "nodes", "depth", "movetime", "rtime")


def root_ply(position_line):
    """position の行から, これから読む手の手数 (平手の初手 = 1) を返す。読めなければ None。"""
    t = position_line.split()
    if t[:2] == ["position", "startpos"]:
        base, rest = 1, t[2:]
    elif t[:2] == ["position", "sfen"] and len(t) >= 5:
        rest = t[5:]
        base = 1
        if rest and rest[0] != "moves":
            try:
                base = int(rest[0])
            except ValueError:
                return None
            rest = rest[1:]
    else:
        return None
    if rest and rest[0] != "moves":
        return None
    return base + max(0, len(rest) - 1)


class Rule:
    """中継の状態と決まり。feed(行) は, エンジンへ送る行のリストを返す (元の行を含む)。"""

    def __init__(self, plies, opening, normal):
        self.plies, self.opening, self.normal = plies, opening, normal
        self.position = None
        self.sent = None      # 最後に送った SlowMover の値 (まだなら None)
        self.switches = []    # (手数, 値) の記録 (selftest と --verbose 用)

    def feed(self, line):
        s = line.strip()
        if s.startswith("position "):
            self.position = s
            return [line]
        if s == "usinewgame":
            self.position = None
            return [line]
        if s.startswith("setoption name SlowMover "):
            # 外からの SlowMover の設定は, 次の go で必ず送り直して上書きする (どちらが効くかを曖昧にしない)
            self.sent = None
            return [line]
        t = s.split()
        if t[:1] == ["go"] and not any(x in t for x in NO_TM):
            ply = root_ply(self.position) if self.position else None
            if ply is None:
                return [line]   # 局面が分からないときは何もしない (エンジンの今の値のまま)
            value = self.opening if ply <= self.plies else self.normal
            if value != self.sent:
                self.sent = value
                self.switches.append((ply, value))
                return [f"setoption name SlowMover value {value}", line]
        return [line]


def selftest():
    assert root_ply("position startpos") == 1
    assert root_ply("position startpos moves 7g7f") == 2
    assert root_ply("position startpos moves 7g7f 3c3d 2g2f") == 4
    sf = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL"
    assert root_ply(f"position sfen {sf} b - 1") == 1
    assert root_ply(f"position sfen {sf} w - 5 moves 5a5b 5h5i") == 7
    assert root_ply(f"position sfen {sf} b - moves 7g7f") == 2
    assert root_ply("position foo") is None and root_ply("position startpos junk") is None
    go = "go btime 300000 wtime 300000 binc 10000 winc 10000"
    r = Rule(40, 50, 100)
    assert r.feed("usinewgame") == ["usinewgame"]
    assert r.feed(go) == [go]                                   # 局面なし: 何もしない
    pos = lambda n: "position startpos moves " + " ".join(["x"] * n) if n else "position startpos"
    assert r.feed(pos(0)) == [pos(0)]
    assert r.feed(go) == ["setoption name SlowMover value 50", go]   # 1 手目
    r.feed(pos(2)); assert r.feed(go) == [go]                        # 3 手目: 同じ値は送らない
    r.feed(pos(39)); assert r.feed("go ponder " + go[3:]) == ["go ponder " + go[3:]]   # 40 手目 (先読み): まだ序盤
    r.feed(pos(40)); assert r.feed(go) == ["setoption name SlowMover value 100", go]   # 41 手目
    r.feed(pos(41)); assert r.feed("go ponder " + go[3:]) == ["go ponder " + go[3:]]
    assert r.feed("ponderhit") == ["ponderhit"] and r.feed("stop") == ["stop"]
    assert r.feed("go infinite") == ["go infinite"] and r.feed("go mate 1000") == ["go mate 1000"]
    assert r.switches == [(1, 50), (41, 100)]
    # 次の対局: usinewgame のあと, 序盤の値に戻す
    r.feed("usinewgame"); r.feed(pos(1)); assert r.feed(go) == ["setoption name SlowMover value 50", go]
    # 外から SlowMover を設定されたら, 次の go で送り直す
    r.feed("setoption name SlowMover value 70"); r.feed(pos(3)); assert r.feed(go) == ["setoption name SlowMover value 50", go]
    # 何も変えない設定 (既定の側): 最初に 1 回だけ 100 を送る
    b = Rule(40, 100, 100)
    b.feed(pos(0)); assert b.feed(go) == ["setoption name SlowMover value 100", go]
    b.feed(pos(60)); assert b.feed(go) == [go]
    # 端から端まで: 受けた行をそのまま返す子を挟み, 順序と中身を見る
    child = [sys.executable, "-c", "import sys\nfor l in sys.stdin:\n    print('got ' + l.strip(), flush=True)"]
    p = subprocess.Popen([sys.executable, __file__, "--plies", "2", "--opening", "30", "--normal", "100", "--"] + child,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    feed = ["usi", "usinewgame", pos(0), go, pos(2), go, "stop", "quit"]
    out, _ = p.communicate("\n".join(feed) + "\n", timeout=20)
    want = ["usi", "usinewgame", pos(0), "setoption name SlowMover value 30", go, pos(2),
            "setoption name SlowMover value 100", go, "stop", "quit"]
    assert out.split("\n")[:-1] == ["got " + w for w in want], out
    assert p.returncode == 0
    # SIGTERM で止めると, 子も止まる (子は自分の PID を書いてから待ち続ける)
    child = [sys.executable, "-c", "import os, sys, time\nprint(os.getpid(), flush=True)\ntime.sleep(60)"]
    p = subprocess.Popen([sys.executable, __file__, "--"] + child, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    pid = int(p.stdout.readline())
    p.terminate()
    assert p.wait(timeout=20) == 143
    import time
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("子が残った")
    # 子が勝手に終わったら (落ちたら), 親からの入力が開いたままでも中継は終わる
    child = [sys.executable, "-c", "import sys\nsys.stdin.readline()\nprint('bye', flush=True)\nsys.exit(3)"]
    p = subprocess.Popen([sys.executable, __file__, "--"] + child, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    p.stdin.write("usi\n"); p.stdin.flush()
    assert p.stdout.readline() == "bye\n" and p.stdout.readline() == ""      # 出力が閉じる
    assert p.wait(timeout=20) == 3
    print("usi_opening_slowmover_proxy selftest OK")


def main():
    if sys.argv[1:2] == ["--selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--plies", type=int, default=40, help="対局のこの手数までを序盤とする (平手の初手 = 1)")
    ap.add_argument("--opening", type=int, default=50, help="序盤の SlowMover")
    ap.add_argument("--normal", type=int, default=100, help="そのあとの SlowMover")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("engine", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.engine[1:] if a.engine[:1] == ["--"] else a.engine
    if not cmd or a.plies < 0 or not (1 <= a.opening <= 1000 and 1 <= a.normal <= 1000):
        ap.error("エンジンのコマンドと, 0 以上の手数, 1〜1000 の SlowMover が要る")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    rule = Rule(a.plies, a.opening, a.normal)

    closing = threading.Event()     # 親からの入力が終わって, 片付けに入った印

    def from_engine():
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        if not closing.is_set():
            # 親がまだ話しかけてくるのに子 (エンジン) が終わった: 落ちたということ。この中継もすぐ終わって,
            # 親に「エンジンが終わった」ことを伝える (終わらないと, 親は返事を待ち続けて時間切れと見分けられない)
            try:
                rc = p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rc = 1
            print(f"usi_opening_slowmover_proxy: エンジンが終わった (rc={rc})。中継も終わる", file=sys.stderr, flush=True)
            try:
                sys.stdout.flush()
            except OSError:
                pass
            os._exit(rc if 0 < rc < 256 else 1)

    th = threading.Thread(target=from_engine, daemon=True)
    th.start()

    def on_term(_signum, _frame):
        # 止められたら, 子のエンジンを止めてから終わる (エンジンを残さない)
        closing.set()
        try:
            p.terminate()
            p.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            p.kill()
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_term)
    try:
        for line in sys.stdin:
            n = len(rule.switches)
            try:
                for o in rule.feed(line):
                    p.stdin.write(o if o.endswith("\n") else o + "\n")
                p.stdin.flush()
            except BrokenPipeError:
                break
            if a.verbose and len(rule.switches) > n:
                print(f"usi_opening_slowmover_proxy: {rule.switches[-1][0]} 手目から SlowMover {rule.switches[-1][1]}",
                      file=sys.stderr, flush=True)
            if line.strip() == "quit":
                break
    except KeyboardInterrupt:
        pass
    closing.set()
    try:
        p.stdin.close()
    except OSError:
        pass
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    th.join(timeout=5)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
