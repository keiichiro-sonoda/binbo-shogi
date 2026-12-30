#!/usr/bin/env python3
"""一覧 (TSV。欄は id, p_nodes, qr_nodes, game_move, moves) の局面を, USI エンジンに決めた局面数だけ読ませる (Task 301)。

流した道具の公開用の写し (コードは同じで, この説明文だけが違う。なので sha256 は報告に書いたものと違う)。

Dell のノート (Windows の Python, 標準ライブラリだけ) で, detach.py で切り離して流す。Linux でも動く (回帰テスト)。
1 局面につき, この順で 1 回ずつ読ませる (毎回エンジンを立て直すので, 置換表は空から始まる):
  P  指す前の局面 (一覧の p_nodes 局面)
  Q  実戦の手を指したあと (qr_nodes 局面)
  R  P が最後に選んだ手が実戦の手と違えば, その手を指したあと (qr_nodes 局面)。同じなら読まない
局面は `position startpos moves ...` で渡す (千日手の履歴が入る)。読みは `go nodes N`。
設定は floodgate・本番と同じ (CSARule27, 512 手, FV_SCALE 16) で, 定跡なし, MultiPV 1。読みの途中の行は間引かない (PvInterval 0)。

記録 (<out>/<id>_<P|Q|R>.log): 1 行 = "<go からの経過秒>\\t<エンジンの行>"。こちらが送った行は "> " を頭に付ける。
最後の行が PROBE_RUN_DONE なら, その回は終わっている。
エンジンが決めた局面数に届く前に上限の秒数 (局面数 ÷ MIN_NPS + 60) を過ぎたら stop を送り, その回は失敗にする
(PROBE_RUN_DONE を書かない。記録は .fail<k> に名前を変えて残り, 続きから流すと読み直す)。
エンジンが自分で早く bestmove を返した回 (詰みを読み切った, など) は終わった扱いで, RUN_DONE に short=1 が付く。

標準出力 (detach.py のログに入る印):
  RUNNER_FILE sha256=<…> <名前>          エンジン, nn.bin, 一覧, この道具
  RUNNER_START positions= threads= hash= no_start_after= only= mem_avail_mb= <時刻>
  RUN_SKIP <id>_<k> nodes=<記録の最後の局面数> <時刻>   もう終わっている回 (続きから)
  RUN_START <id>_<k> nodes= mem_avail_mb= <時刻>
  RUN_DONE <id>_<k> rc=0 nodes=<実際> nps= wall_s= timeout=0 short=<0|1> <時刻>
  RUN_FAIL <id>_<k> <理由> <時刻>          その回は終わっていない (記録は .fail<k> に名前を変えて残す)
  R_NONE <id>                             P が実戦の手のままだった (R は読まない)
  RUNNER_STOP_STARTING not_started=<回の数の下限> <時刻>   締め切りを過ぎたので, 新しい回を起こさない
  RUNNER_DONE ok= skip= fail= positions_done= positions_left= wall_s= <時刻>
終了コード: 失敗した回が無く, 一覧の局面を全部読み終えたら 0。締め切りで残したら 3。失敗があれば 1。

  <PY> regret_runner.py --engine wide-win-avx2.exe --evaldir eval\\task294_fin_full-both-e10-fx \\
      --plan task301_plan.tsv --out out\\task301 --no-start-after "2026-11-26 06:00"
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# PvInterval=0: 読みの途中の行を時間で間引かない。`go nodes` では既定の 300 ミリ秒の間引きが効き, 行の有無が機械の速さで
# 変わる (reports/dell_engine.md)。集計は「対局と同じ局面数まで読んだ時点の行」を使うので, 間引くと値が変わりうる
# (レビュー 3 回目, コードと実行の観点)。前の読み直し (go infinite) では間引きは効いていなかった。読みそのものは変わらない
OPTIONS_FIXED = [("USI_OwnBook", "false"), ("BookFile", "no_book"), ("EnteringKingRule", "CSARule27"),
                 ("MaxMovesToDraw", 512), ("FV_SCALE", 16), ("MultiPV", 1), ("PvInterval", 0)]
MIN_NPS = 1_000_000         # これより遅ければ異常とみなして stop を送る (Dell の 12 スレッドは 400 万〜700 万)
TS = "%Y-%m-%d %H:%M:%S"


def now() -> str:
    return time.strftime(TS)


def say(s: str) -> None:
    print(s, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mem_avail_mb() -> int:
    """空きメモリ (MB)。読めなければ -1。"""
    try:
        if os.name == "nt":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return int(m.ullAvailPhys // (1 << 20))
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) // 1024
    except Exception:
        pass
    return -1


def done_nodes(path: Path) -> int:
    """終わっている回 (最後の行が PROBE_RUN_DONE) なら, 記録の最後の読みの行の局面数 (無ければ 0)。終わっていなければ -1。"""
    if not path.exists():
        return -1
    last, nodes = "", 0
    with open(path, errors="replace") as f:
        for ln in f:
            if not ln.strip():
                continue
            last = ln.rstrip("\n")
            t = last.split("\t", 1)[-1].split()
            if t and t[0] == "info" and "nodes" in t and "score" in t:
                try:
                    nodes = int(t[t.index("nodes") + 1])
                except (ValueError, IndexError):
                    pass
    return nodes if last.split("\t", 1)[-1] == "PROBE_RUN_DONE" else -1


def last_bestmove(path: Path) -> str:
    best = ""
    with open(path, errors="replace") as f:
        for ln in f:
            t = ln.rstrip("\n").split("\t", 1)
            if len(t) == 2 and t[1].startswith("bestmove "):
                best = t[1].split()[1]
    return best


def keep_aside(path: Path, tag: str) -> None:
    k = 1
    while Path(f"{path}.{tag}{k}").exists():
        k += 1
    path.rename(f"{path}.{tag}{k}")


def probe(a, pos: str, nodes: int, out: Path) -> tuple[int, float, int]:
    """1 回読ませる。返すのは (実際の局面数, かかった秒, 上限の秒数で止めたか)。失敗は RuntimeError。"""
    engine = Path(a.engine).resolve()
    limit = a.test_limit_s or (nodes / MIN_NPS + 60)
    p = None
    f = open(out, "w", encoding="utf-8", newline="\n")
    try:
        t0 = [None]
        ev = {k: threading.Event() for k in ("usiok", "readyok", "bestmove")}
        lock = threading.Lock()
        last_nodes = [0]
        p = subprocess.Popen([str(engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             cwd=str(engine.parent))

        def log(s: str) -> None:
            with lock:
                f.write(f"{time.time() - t0[0] if t0[0] else -1.0:9.3f}\t{s}\n")
                f.flush()

        def reader() -> None:
            for raw in p.stdout:
                ln = raw.decode("utf-8", "replace").rstrip("\r\n")
                log(ln)
                t = ln.split()
                if not t:
                    continue
                if t[0] == "info" and "nodes" in t and "score" in t:
                    try:
                        last_nodes[0] = int(t[t.index("nodes") + 1])
                    except (ValueError, IndexError):
                        pass
                if t[0] in ev:
                    ev[t[0]].set()

        th = threading.Thread(target=reader, daemon=True)
        th.start()

        def send(s: str) -> None:
            log("> " + s)
            p.stdin.write((s + "\n").encode())
            p.stdin.flush()

        def wait(name: str, secs: float) -> bool:
            """印を待つ。来たら True, 秒数を過ぎたら False。エンジンが先に終わっていたら失敗にする (待ち続けない)。"""
            end = time.time() + secs
            while not ev[name].wait(min(0.2, max(0.0, end - time.time()))):
                if p.poll() is not None:
                    th.join(5)                  # 残りの出力を読み切ってから見直す
                    if ev[name].is_set():
                        return True
                    raise RuntimeError(f"{name} の前にエンジンが終わった (終了コード {p.returncode})")
                if time.time() >= end:
                    return False
            return True

        def need(name: str, secs: float) -> None:
            if not wait(name, secs):
                raise RuntimeError(f"{name} が {secs:.0f} 秒たっても来ない")

        send("usi")
        need("usiok", 60)
        for k, v in [("Threads", a.threads), ("USI_Hash", a.hash), ("EvalDir", str(Path(a.evaldir).resolve()))] \
                + OPTIONS_FIXED:
            send(f"setoption name {k} value {v}")
        send("isready")
        need("readyok", 600)
        send("usinewgame")
        send(pos)
        t0[0] = time.time()
        send(f"go nodes {nodes}")
        timeout = 0
        if not wait("bestmove", limit):
            timeout = 1
            send("stop")
            need("bestmove", 120)
        wall = time.time() - t0[0]
        send("quit")
        try:
            rc = p.wait(60)
        except subprocess.TimeoutExpired:
            raise RuntimeError("quit のあと 60 秒たってもエンジンが終わらない") from None
        th.join(30)
        if th.is_alive():
            raise RuntimeError("エンジンの出力が閉じない")
        if rc != 0:
            raise RuntimeError(f"エンジンの終了コードが {rc}")
        if timeout:
            log("PROBE_NODE_TIMEOUT")
            raise RuntimeError(f"上限の {limit:.0f} 秒を過ぎたので止めた (読んだ局面数 {last_nodes[0]})")
        log("PROBE_RUN_DONE")
        return last_nodes[0], wall, timeout
    finally:
        if p is not None and p.poll() is None:
            p.kill()
            p.wait()
        f.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--evaldir", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--hash", type=int, default=2048)
    ap.add_argument("--no-start-after", default="", help='"YYYY-MM-DD HH:MM[:SS]": この時刻からは新しい回を起こさない')
    ap.add_argument("--only", type=int, default=0, help="一覧の頭からこの数の局面だけ (短い試し)")
    ap.add_argument("--nodes-override", type=int, default=0,
                    help="短い試し: P をこの局面数, Q・R をその半分にする。--out の名前は _smoke で終わること")
    ap.add_argument("--test-limit-s", type=float, default=0, help="回帰テスト用: 1 回の上限の秒数")
    a = ap.parse_args()

    out = Path(a.out)
    if bool(a.nodes_override) != out.name.endswith("_smoke"):
        say("RUNNER_BAD_ARGS --nodes-override は _smoke で終わる場所でだけ, _smoke の場所には --nodes-override が要る")
        return 2
    deadline = None
    if a.no_start_after:
        s = a.no_start_after if a.no_start_after.count(":") == 2 else a.no_start_after + ":00"
        deadline = time.mktime(time.strptime(s, TS))
    rows = list(csv.DictReader(open(a.plan, encoding="utf-8"), delimiter="\t"))
    if a.only:
        rows = rows[:a.only]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        say("RUNNER_BAD_PLAN 一覧が空か, id が重なっている")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    for path in (Path(a.engine), Path(a.evaldir) / "nn.bin", Path(a.plan), Path(__file__)):
        say(f"RUNNER_FILE sha256={sha256(path)} {path.name}")
    say(f"RUNNER_START positions={len(rows)} threads={a.threads} hash={a.hash} "
        f"no_start_after={a.no_start_after or '-'} only={a.only} nodes_override={a.nodes_override} "
        f"mem_avail_mb={mem_avail_mb()} {now()}")
    t_all = time.time()
    n = {"ok": 0, "skip": 0, "fail": 0}
    done_pos, stopped = 0, False

    def run(name: str, pos: str, nodes: int) -> bool:
        """終わっていれば True。締め切りで起こさなかったら StopIteration。"""
        path = out / f"{name}.log"
        have = done_nodes(path)
        if have >= 0:
            n["skip"] += 1
            say(f"RUN_SKIP {name} nodes={have} {now()}")
            return True
        if deadline is not None and time.time() >= deadline:
            raise StopIteration
        if path.exists():
            keep_aside(path, "old")
        say(f"RUN_START {name} nodes={nodes} mem_avail_mb={mem_avail_mb()} {now()}")
        try:
            got, wall, timeout = probe(a, pos, nodes, path)
        except Exception as e:  # noqa: BLE001  (どの失敗でも, その回を残して次の局面へ)
            n["fail"] += 1
            if path.exists():
                keep_aside(path, "fail")
            say(f"RUN_FAIL {name} {type(e).__name__}: {e} {now()}")
            return False
        n["ok"] += 1
        say(f"RUN_DONE {name} rc=0 nodes={got} nps={got / wall if wall > 0 else 0:.0f} wall_s={wall:.0f} "
            f"timeout={timeout} short={int(got < nodes)} {now()}")
        return True

    for i, r in enumerate(rows):
        pn = a.nodes_override or int(r["p_nodes"])
        qn = a.nodes_override // 2 if a.nodes_override else int(r["qr_nodes"])
        base = "position startpos" + (" moves " + r["moves"] if r["moves"] else "")
        sep = " " if r["moves"] else " moves "
        try:
            if not run(f"{r['id']}_P", base, pn):
                continue
            if not run(f"{r['id']}_Q", base + sep + r["game_move"], qn):
                continue
            best = last_bestmove(out / f"{r['id']}_P.log")
            if best in ("", "resign", "win", r["game_move"]):
                say(f"R_NONE {r['id']}")
            elif not run(f"{r['id']}_R", base + sep + best, qn):
                continue
        except StopIteration:
            stopped = True
            say(f"RUNNER_STOP_STARTING not_started={len(rows) - i} {now()}")
            break
        done_pos += 1
    left = len(rows) - done_pos
    say(f"RUNNER_DONE ok={n['ok']} skip={n['skip']} fail={n['fail']} positions_done={done_pos} positions_left={left} "
        f"wall_s={time.time() - t_all:.0f} {now()}")
    if n["fail"]:
        return 1
    return 3 if (stopped or left) else 0


if __name__ == "__main__":
    sys.exit(main())
