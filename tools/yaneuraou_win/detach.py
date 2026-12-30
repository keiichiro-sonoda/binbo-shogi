#!/usr/bin/env python3
"""Windows (Dell のノート) で, SSH を切っても続く仕事を起こす。管理者の権限もパスワードも要らない。

  python detach.py --log <ログ> [--cwd <フォルダ>] -- <コマンド> [引数 ...]     起こす (すぐ戻る)
  python detach.py --info                                                        今の SSH のジョブの印を見る

しくみ: Windows の sshd は, SSH の中で始めたプロセスを 1 つのジョブに入れ, 接続が切れるとジョブごと止める
(KILL_ON_JOB_CLOSE)。ただしこのジョブは「抜けてよい」印 (BREAKAWAY_OK) を持っているので,
CREATE_BREAKAWAY_FROM_JOB を付けて起こしたプロセスはジョブの外に出て, 接続が切れても続く
(2026-11-24 に Dell で確かめた。記録は reports/dell_engine.md §6)。WMI やタスク スケジューラは使わない。

起こすのは見張り役 (この同じファイルを --child で) で, 見張り役がコマンドを実行し, 出力をログに書く。
ログの最初に `DETACHED_START pid=<見張り役の PID> …`, 終わりに `DETACHED_DONE rc=<終了コード> …` を書く
(待つ側は, プロセスではなくこの印を見る)。PID は <ログ>.pid にも書く。
止めるとき: `taskkill /PID <PID> /T /F` (PID で止める。/T で子も止まる)。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

CREATE_BREAKAWAY_FROM_JOB = 0x01000000
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000


def job_info() -> dict:
    import ctypes
    import ctypes.wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = w.HANDLE
    k.IsProcessInJob.argtypes = [w.HANDLE, w.HANDLE, ctypes.POINTER(w.BOOL)]
    inj = w.BOOL()
    k.IsProcessInJob(k.GetCurrentProcess(), None, ctypes.byref(inj))

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]

    class Ext(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    e = Ext()
    k.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]
    ok = bool(k.QueryInformationJobObject(None, 9, ctypes.byref(e), ctypes.sizeof(e), None)) if inj.value else False
    f = e.Basic.LimitFlags
    return dict(in_job=bool(inj.value), query_ok=ok, limit_flags=hex(f), breakaway_ok=bool(f & 0x800),
                silent_breakaway_ok=bool(f & 0x1000), kill_on_job_close=bool(f & 0x2000))


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def child(log: str, cwd: str | None, cmd: list[str]) -> int:
    with open(log, "a", encoding="utf-8", buffering=1) as f:
        f.write(f"DETACHED_START pid={os.getpid()} {now()} cmd={cmd}\n")
        try:
            rc = subprocess.call(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, cwd=cwd)
        except Exception as ex:                      # 起こせなかったときも印を残す
            f.write(f"DETACHED_ERROR {ex!r}\n")
            rc = 127
        f.write(f"DETACHED_DONE rc={rc} {now()}\n")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="")
    ap.add_argument("--cwd", default=None)
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--child", action="store_true", help="(内部用) 見張り役として動く")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd

    if os.name != "nt":
        raise SystemExit("detach.py is for Windows (on Linux use setsid/nohup)")
    if a.info:
        print("JOB_INFO", job_info())
        return 0
    if not a.log or not cmd:
        raise SystemExit("need --log and a command after --")
    log = os.path.abspath(a.log)
    if a.child:
        return child(log, a.cwd, cmd)

    os.makedirs(os.path.dirname(log), exist_ok=True)
    args = [sys.executable, os.path.abspath(__file__), "--child", "--log", log]
    if a.cwd:
        args += ["--cwd", a.cwd]
    args += ["--"] + cmd
    flags = CREATE_BREAKAWAY_FROM_JOB | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    try:
        p = subprocess.Popen(args, creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, close_fds=True)
    except OSError as ex:
        print(f"DETACH_FAILED {ex!r} job={job_info()}")
        return 1
    with open(log + ".pid", "w", encoding="utf-8") as f:
        f.write(f"{p.pid}\n")
    print(f"DETACHED pid={p.pid} log={log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
