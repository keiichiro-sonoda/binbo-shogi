#!/usr/bin/env python3
"""USI のエンジンの前に挟んで, 対局の進行役が送った局面とエンジンが返した指し手をファイルに写す。

  python3 usi_tee.py --log <ファイル> -- <エンジンのコマンド> [引数 ...]

標準入力をそのままエンジンへ, エンジンの標準出力をそのまま標準出力へ流す (1 行ずつ, すぐ flush)。
ログには `P <position の行>` と `B <bestmove の行>` を出た順に足していく。対局の指し直しを 1 手ごとに比べるのに使う
(同じ対局なら, 2 つのログはバイト単位で同じになる)。時間や nps の入る info の行は写さない。
エンジンのコマンドには `ssh <ノートの ssh の名前> <実行ファイル>` も書ける (母艦の進行役から Dell のエンジンをつなぐ形)。
--cwd を付けるとエンジンをそのフォルダで起こす (進行役はエンジンを実行ファイルのフォルダで起こすので, それに合わせる)。
標準ライブラリだけ。Linux でも Windows でも動く。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--cwd", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        raise SystemExit("need an engine command after --")

    # バイト列のまま流す (Windows で改行が \r\n に変わらないように)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=a.cwd, bufsize=0)
    log = open(a.log, "a", encoding="utf-8", newline="\n", buffering=1)
    lock = threading.Lock()

    def note(tag: str, line: bytes) -> None:
        with lock:
            log.write(f"{tag} {line.decode('utf-8', 'replace').strip()}\n")

    def down() -> None:                       # 進行役 → エンジン
        try:
            for line in iter(sys.stdin.buffer.readline, b""):
                if line.startswith(b"position"):
                    note("P", line)
                p.stdin.write(line)
                p.stdin.flush()
        except (OSError, ValueError):
            pass
        try:
            p.stdin.close()                   # 進行役が閉じたら, エンジンにも終わりを伝える
        except OSError:
            pass

    threading.Thread(target=down, daemon=True).start()
    out = sys.stdout.buffer
    try:
        for line in iter(p.stdout.readline, b""):   # エンジン → 進行役
            line = line.replace(b"\r", b"")
            if line.startswith(b"bestmove"):
                note("B", line)
            out.write(line)
            out.flush()
    except (OSError, ValueError):
        pass
    rc = p.wait()
    log.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
