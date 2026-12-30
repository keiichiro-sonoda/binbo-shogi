"""Label PackedSfenValue positions with a policy target for the NPU CNN experiment (experiments/npu_cnn/).

The public Suisho5 depth-9 data has move == 0 for every position (checked on c000, c001 and shuffled.bin, 2026-11-14),
so the policy target is made here: YaneuraOu with the adopted eval (task260_fin_c64x2-lrdecay) at a fixed shallow
depth picks a move for each position. One engine per worker, 1 thread each, each worker pinned to one CPU.

Output (per worker, every --flush positions): <out>/part_w<k>_<n>.npz with
  idx    int64  position index in the PSV file
  label  int16  dlshogi move label (cshogi.dlshogi.make_move_label), -1 when the engine had no move (resign / win)
  move16 uint16 cshogi move16 of the chosen move (0 when none)
  score  int16  the recorded Suisho5 score (side to move)
  ms     int32  wall milliseconds of the search for this position
Stops cleanly before --deadline (epoch seconds), keeping the parts already written.
--idx-file picks the positions from a list (the label-depth check; its record is not published); --multipv k also
writes mpv_label (k dlshogi labels, -1 when missing) and mpv_cp (k scores, mate = +-30000, -99999 when missing).

  source scripts/env.sh
  "$VENV_PY" -B experiments/npu_cnn/label_moves.py --psv $DATA/public/suisho5_chunks/suisho5_c000.bin \
      --start 0 --count 10000000 --depth 7 --cpus 4-11,16-27 --out ~/binbo-shogi-data/work/npu_cnn/labels_c000_d7
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time

import cshogi
import numpy as np
from cshogi import dlshogi

ENGINE = os.path.expanduser("~/binbo-shogi-data/engines/yaneuraou_wide/wide-avxvnni-pgo")
EVAL = os.path.expanduser("~/binbo-shogi-data/eval_dirs/task260_fin_c64x2-lrdecay")


def parse_cpus(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _die_with_parent(worker_pid):
    """Returns the function run in the engine process before exec: the kernel sends the engine SIGKILL when the worker
    that started it ends (alarm, terminate or crash), so a stuck engine cannot outlive its worker (PR_SET_PDEATHSIG = 1).
    If the worker already ended between fork and prctl, no signal would come, so the engine process exits itself."""
    def run():
        import ctypes
        if ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL) != 0 or os.getppid() != worker_pid:
            os._exit(1)
    return run


class Engine:
    def __init__(self, depth, hash_mb=64, multipv=1):
        self.p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                                  cwd=os.path.dirname(ENGINE), preexec_fn=_die_with_parent(os.getpid()))
        self.depth, self.multipv = depth, multipv
        self.send("usi")
        self.until("usiok")
        for o in (f"EvalDir value {EVAL}", "Threads value 1", f"USI_Hash value {hash_mb}", f"MultiPV value {multipv}", "BookFile value no_book",
                  "NetworkDelay value 0", "NetworkDelay2 value 0", "MinimumThinkingTime value 0"):
            self.send("setoption name " + o)
        self.send("isready")
        self.until("readyok")
        self.send("usinewgame")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def until(self, tok):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            if line.startswith(tok):
                return line

    def best(self, sfen):
        return self.search(sfen)[0]

    def search(self, sfen):
        """Returns (bestmove, [(move, score_cp_or_None) for multipv 1..k from the last info lines])."""
        self.send("position sfen " + sfen)
        self.send(f"go depth {self.depth}")
        pv = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            if line.startswith("bestmove"):
                return line.split()[1], [pv.get(k, (None, None)) for k in range(1, self.multipv + 1)]
            t = line.split()
            if t[:1] == ["info"] and "pv" in t and "lowerbound" not in t and "upperbound" not in t:
                k = int(t[t.index("multipv") + 1]) if "multipv" in t else 1
                sc = None
                if "score" in t and t[t.index("score") + 1] == "cp":
                    sc = int(t[t.index("score") + 2])
                elif "score" in t and t[t.index("score") + 1] == "mate":
                    m = t[t.index("score") + 2].lstrip("+")
                    sc = 30000 if not m.startswith("-") else -30000
                pv[k] = (t[t.index("pv") + 1], sc)

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def to_label(board, mv):
    if mv and mv not in ("resign", "win"):
        m = board.move_from_usi(mv)
        if m and board.is_legal(m):
            return dlshogi.make_move_label(m, board.turn), cshogi.move16(m)
    return -1, 0


def worker(k, cpu, args, lo, hi):
    os.sched_setaffinity(0, {cpu})
    # Watchdog: an engine that stays alive but stops answering would block readline() for ever. SIGALRM's default
    # action ends this worker (non-zero exit code); the parent then stops the others, and the engine sees EOF and quits.
    signal.alarm(args.stall)
    eng = Engine(args.depth, args.hash, args.multipv)
    pos = np.load(args.idx_file) if args.idx_file else None
    board = cshogi.Board()
    recs = np.memmap(args.psv, dtype=cshogi.PackedSfenValue, mode="r")
    buf = []
    part = 0
    t0 = time.time()

    def flush():
        nonlocal buf, part
        if not buf:
            return
        a = np.array(buf, dtype=np.int64)
        tmp = os.path.join(args.out, f".part_w{k:02d}_{part:04d}.npz")
        extra = {}
        if args.multipv > 1:
            extra = {"mpv_label": a[:, 5:5 + args.multipv].astype(np.int16), "mpv_cp": a[:, 5 + args.multipv:].astype(np.int32)}
        np.savez(tmp, idx=a[:, 0], label=a[:, 1].astype(np.int16), move16=a[:, 2].astype(np.uint16),
                 score=a[:, 3].astype(np.int16), ms=a[:, 4].astype(np.int32), **extra)
        os.replace(tmp, os.path.join(args.out, f"part_w{k:02d}_{part:04d}.npz"))
        part += 1
        buf = []

    for j in range(lo, hi):
        if time.time() > args.deadline:
            print(f"W{k} DEADLINE at {j}", flush=True)
            break
        i = int(pos[j]) if pos is not None else j
        r = recs[i]
        board.set_psfen(r["sfen"])
        ts = time.time()
        signal.alarm(args.stall)
        mv, pvs = eng.search(board.sfen())
        signal.alarm(0)
        label, m16 = to_label(board, mv)
        row = [i, label, m16, int(r["score"]), int((time.time() - ts) * 1000)]
        if args.multipv > 1:
            row += [to_label(board, m)[0] for m, _ in pvs] + [(-99999 if c is None else c) for _, c in pvs]
        buf.append(tuple(row))
        if len(buf) >= args.flush:
            flush()
            done = j + 1 - lo
            print(f"W{k} {done}/{hi - lo} {done / (time.time() - t0):.0f} pos/s", flush=True)
    flush()
    signal.alarm(0)
    eng.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psv", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--cpus", default="4-11,16-27")
    ap.add_argument("--flush", type=int, default=50000)
    ap.add_argument("--deadline", type=float, default=float("inf"), help="epoch seconds; workers stop before this")
    ap.add_argument("--idx-file", help=".npy of PSV indices; --start/--count then index into this list")
    ap.add_argument("--hash", type=int, default=64, help="USI_Hash in MB per engine")
    ap.add_argument("--multipv", type=int, default=1, help=">1 also writes mpv_label / mpv_cp (last info line per pv)")
    ap.add_argument("--stall", type=int, default=300, help="seconds without an engine answer before a worker gives up")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cpus = parse_cpus(args.cpus)
    n = len(cpus)
    edges = [args.start + args.count * j // n for j in range(n + 1)]
    procs = [mp.Process(target=worker, args=(k, cpus[k], args, edges[k], edges[k + 1])) for k in range(n)]
    for p in procs:
        p.start()
    rc = 0
    while any(p.is_alive() for p in procs):
        time.sleep(2)
        if any(p.exitcode not in (None, 0) for p in procs):  # one worker failed: do not wait hours for the rest
            for p in procs:
                if p.is_alive():
                    p.terminate()
            break
    for p in procs:
        p.join()
        rc |= p.exitcode != 0
    print(f"LABEL_DONE rc={int(rc)}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
