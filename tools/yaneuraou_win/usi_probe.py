#!/usr/bin/env python3
"""USI エンジンに決まった局面を決まったノード数で読ませ, 結果を 1 局面 1 行の JSON に書く。

母艦 (Linux) と Dell のノート (Windows) で同じファイルを使う (標準ライブラリだけ)。
同じ結果の確かめ (bestmove・評価値・ノード数・途中の読み筋の列) と, 速さの測定に使う。

  python3 usi_probe.py --engine <実行ファイル> --eval-dir <nn.bin のあるフォルダ> \
      --positions <局面のファイル> --nodes 100000 --out <出力.jsonl> [--threads 1] [--hash 256] [--cpu 6]

局面のファイル: 1 行に 1 局面。USI の `position` の後ろをそのまま書く (`sfen …` か `startpos moves …`)。
`#` で始まる行と空行は飛ばす。1 局面ごとに isready (置換表を消す) → usinewgame → position → go nodes。
--cpu は Linux でだけ効く (taskset)。Windows では --affinity-mask (16 進, 例 0x100) で 1 つのプロセスの CPU を決められる。
出力の info_sha は, 途中の info の (depth, seldepth, score, nodes, pv) の列の指紋 (時間と nps は入れない)。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time


def parse_info(line: str) -> dict:
    t = line.split()
    d: dict = {}
    i = 1
    while i < len(t):
        k = t[i]
        if k in ("depth", "seldepth", "nodes", "time", "nps", "hashfull", "multipv") and i + 1 < len(t):
            try:
                d[k] = int(t[i + 1])
            except ValueError:
                d[k] = t[i + 1]
            i += 2
        elif k == "score" and i + 2 < len(t):
            s = f"{t[i + 1]} {t[i + 2]}"
            i += 3
            if i < len(t) and t[i] in ("lowerbound", "upperbound"):
                s += " " + t[i]
                i += 1
            d["score"] = s
        elif k == "pv":
            d["pv"] = " ".join(t[i + 1:])
            break
        else:
            i += 1
    return d


class Engine:
    def __init__(self, cmd: list[str], cwd: str | None, affinity_mask: int | None = None):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1, cwd=cwd)
        if affinity_mask is not None and os.name == "nt":
            import ctypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            if not k32.SetProcessAffinityMask(int(self.p._handle), affinity_mask):
                raise RuntimeError(f"SetProcessAffinityMask failed: {ctypes.get_last_error()}")
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        for line in self.p.stdout:
            self.q.put(line.rstrip("\r\n"))
        self.q.put(None)

    def send(self, text: str) -> None:
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()

    def read_until(self, pred, timeout: float) -> list[str]:
        out = []
        while True:
            try:
                line = self.q.get(timeout=timeout)
            except queue.Empty:
                raise RuntimeError(f"no output for {timeout} s; last lines: {out[-3:]}")
            if line is None:
                raise RuntimeError(f"engine exited rc={self.p.wait()}; last lines: {out[-5:]}")
            out.append(line)
            if pred(line):
                return out

    def quit(self) -> int:
        try:
            self.send("quit")
        except OSError:
            pass
        try:
            return self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()          # 自分が起こした子だけ
            return self.p.wait()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--nodes", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--cpu", default="", help="Linux: taskset -c に渡す")
    ap.add_argument("--affinity-mask", default="", help="Windows: プロセスの CPU のマスク (16 進)")
    ap.add_argument("--limit", type=int, default=0, help="先頭の何局面だけ読むか (0 = 全部)")
    ap.add_argument("--repeat", type=int, default=1, help="局面の並びを何回繰り返すか (速さの測定用)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--opt", action="append", default=[], metavar="Name=Value",
                    help="preset のあとに送る setoption (何個でも)。例: --opt PvInterval=0 (途中の info を時間で間引かない)")
    ap.add_argument("--preset", choices=("probe", "judge"), default="probe",
                    help="probe: 定跡なし・FV_SCALE 16 (候補のエンジンの確かめ)。judge: 判定の対局の進行役が送る設定と同じ "
                         "(USI_OwnBook false, Threads, MinimumThinkingTime 0, NetworkDelay 0, NetworkDelay2 0, USI_Hash。"
                         "FV_SCALE と BookFile は送らない = エンジンと評価関数の既定)")
    a = ap.parse_args()

    with open(a.positions, encoding="utf-8") as f:
        positions = [s.strip() for s in f if s.strip() and not s.startswith("#")]
    if a.limit:
        positions = positions[:a.limit]
    engine_path = os.path.abspath(a.engine)
    eval_dir = os.path.abspath(a.eval_dir)
    cmd = [engine_path]
    if a.cpu and os.name != "nt":
        cmd = ["taskset", "-c", a.cpu] + cmd
    mask = int(a.affinity_mask, 16) if a.affinity_mask else None
    # エンジンの作業フォルダは出力の隣 (エンジンが書く小さなファイルをソースや評価関数のフォルダに置かない)
    run_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "run")
    os.makedirs(run_dir, exist_ok=True)

    e = Engine(cmd, run_dir, mask)
    e.send("usi")
    usi = e.read_until(lambda l: l == "usiok", 30)
    idname = next((l[8:] for l in usi if l.startswith("id name ")), "")
    if a.preset == "judge":
        options = {"EvalDir": eval_dir, "USI_OwnBook": "false", "Threads": a.threads, "MinimumThinkingTime": 0,
                   "NetworkDelay": 0, "NetworkDelay2": 0, "USI_Hash": a.hash}
    else:
        options = {"Threads": a.threads, "USI_Hash": a.hash, "EvalDir": eval_dir, "USI_OwnBook": "false",
                   "BookFile": "no_book", "FV_SCALE": 16, "PvInterval": 0}
    for kv in a.opt:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            raise SystemExit(f"--opt expects Name=Value, got {kv}")
        options[k] = v
    for k, v in options.items():
        e.send(f"setoption name {k} value {v}")
    e.send("isready")
    e.read_until(lambda l: l == "readyok", 300)

    head = dict(kind="header", tag=a.tag, preset=a.preset, engine=os.path.basename(engine_path), engine_sha256=sha256_file(engine_path),
                nn_sha256=sha256_file(os.path.join(eval_dir, "nn.bin")), id_name=idname, options={k: str(v) for k, v in options.items() if k != "EvalDir"},
                nodes=a.nodes, n_positions=len(positions), positions_sha256=sha256_file(a.positions),
                cpu=a.cpu, affinity_mask=a.affinity_mask, platform=sys.platform, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    total_nodes = 0
    total_ms = 0
    t_all = time.perf_counter()
    with open(a.out, "w", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(head) + "\n")
        for rep in range(a.repeat):
            for idx, pos in enumerate(positions):
                e.send("isready")
                e.read_until(lambda l: l == "readyok", 300)
                e.send("usinewgame")
                e.send(f"position {pos}")
                t0 = time.perf_counter()
                e.send(f"go nodes {a.nodes}")
                lines = e.read_until(lambda l: l.startswith("bestmove"), 1800)
                wall = time.perf_counter() - t0
                infos = [parse_info(l) for l in lines if l.startswith("info ") and " pv " in l + " "]
                last = infos[-1] if infos else {}
                seq = [[i.get(k) for k in ("depth", "seldepth", "score", "nodes", "pv")] for i in infos]
                rec = dict(kind="pos", rep=rep, idx=idx, position=pos, bestmove=lines[-1].split()[1],
                           score=last.get("score"), nodes=last.get("nodes"), depth=last.get("depth"),
                           time_ms=last.get("time"), wall_s=round(wall, 4), n_info=len(infos),
                           info_sha=hashlib.sha256(json.dumps(seq).encode()).hexdigest()[:16])
                out.write(json.dumps(rec) + "\n")
                out.flush()
                total_nodes += last.get("nodes") or 0
                total_ms += last.get("time") or 0
        wall_all = time.perf_counter() - t_all
        rc = e.quit()
        tail = dict(kind="footer", total_nodes=total_nodes, total_engine_ms=total_ms, wall_s=round(wall_all, 3),
                    nps_engine=round(total_nodes * 1000 / total_ms) if total_ms else None,
                    nps_wall=round(total_nodes / wall_all), engine_rc=rc, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        out.write(json.dumps(tail) + "\n")
    print(f"PROBE_DONE tag={a.tag} positions={len(positions)}x{a.repeat} nodes={total_nodes} "
          f"nps_engine={tail['nps_engine']} nps_wall={tail['nps_wall']} rc={rc} out={a.out}")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
