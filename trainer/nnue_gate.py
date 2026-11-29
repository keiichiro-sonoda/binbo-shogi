"""Task 149: fail-closed 0cp gate: source BNNQ, written nn.bin, real engine.

Task 269: a stacked BNNQ (BNQ3) is gated the same way. The written eval directory gets nn.bin with one
Network block per stack plus progress.bin, both Python forwards pick each position's stack from the board
(trainer.progress), and the engine must be a build that reads the stacks and progress.bin."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess

import cshogi
import numpy as np

from trainer import kp, progress, yane_nnue, yane_to_binbo
from trainer.binbo_to_yane import parse_bnnq, write_nn_bin
from trainer.qat_eval import int_eval


def source_views(q):
    """Task 149: source-numbered tensors; never use the writer's scatter here. One view per stack."""
    fd, h1, h2 = q["fd"], q["hidden"], q["hidden2"]
    emb = q["emb"].reshape(q["total"], fd)
    return [{**q, **layers, "emb": emb, "w0": layers["w0"].reshape(h1, 2 * fd), "w1": layers["w1"].reshape(h2, h1)}
            for layers in (q["layers"] if q["stacks"] > 1 else [q])]


def python_evals(from_bnnq, template, written, sfens):
    """Write nn.bin (and progress.bin when stacked) and evaluate ``sfens`` twice in exact integers:
    from the source BNNQ and from the written file. Returns (source cp, written cp, positions per stack)."""
    write_nn_bin(from_bnnq, template, str(written))
    q = parse_bnnq(from_bnnq)
    views = source_views(q)
    p = yane_nnue.parse(str(written))
    boards = [cshogi.Board(s) for s in sfens]
    if q["stacks"] == 1:
        stack = np.zeros(len(boards), dtype=np.int64)
        yane_to_binbo._attach_int_views(p)
        dst = [yane_to_binbo.yane_forward_int(p, b) for b in boards]
    else:
        # the file placed for the engine, not the bytes in memory: this is what the engine will read
        coef, thr = progress.load(str(Path(written).with_name("progress.bin")))
        if len(thr) + 1 != q["stacks"]:
            raise ValueError(f"progress.bin is for {len(thr) + 1} stacks, the BNNQ has {q['stacks']}")
        stack = np.array([int(progress.bucket_of(progress.z_from_board(b, coef), thr)) for b in boards])
        dst = [yane_to_binbo.yane_forward_int_stacked(p, b, coef, thr) for b in boards]
    src = [int_eval(views[k], *kp.canonical_shared_halves(b), q["fd"], q["weight_scale_bits"], q["fv_scale"])
           for k, b in zip(stack, boards)]
    return np.array(src), np.array(dst), np.bincount(stack, minlength=q["stacks"])


def engine_evals(engine, eval_dir, sfens, log):
    """Task 149: sequential protocol commands, bounded runtime, Threads=1."""
    commands = ["usi", "setoption name Threads value 1", "setoption name USI_Hash value 64",
                "setoption name BookFile value no_book",
                "setoption name USI_OwnBook value false",
                f"setoption name EvalDir value {Path(eval_dir).resolve()}",
                "setoption name FV_SCALE value 16", "isready"]
    for sfen in sfens:
        commands.extend((f"position sfen {sfen}", "e"))
    commands.append("quit")
    result = subprocess.run([str(Path(engine).resolve())], input="\n".join(commands) + "\n",
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    Path(log).write_text(result.stdout)
    result.check_returncode()
    if "readyok" not in result.stdout or re.search(r"error|mismatch|failed|No such option", result.stdout, re.I):
        raise RuntimeError(f"engine load/protocol failed; see {log}")
    return np.array([int(v) for v in re.findall(r"^eval = (-?\d+)\s*$", result.stdout, re.M)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-bnnq", required=True)
    ap.add_argument("--engine", required=True, help="architecture-specific engine binary")
    ap.add_argument("--template")
    ap.add_argument("--positions", default="tools/parity_positions.sfen")
    ap.add_argument("--work-dir", required=True, help="persistent output directory for nn.bin and logs")
    ap.add_argument("--stack0-only", action="store_true",
                    help="stacked nets whose progress file puts every position in stack 0 (Task 269's control)")
    args = ap.parse_args()
    work = Path(args.work_dir)
    (work / "eval").mkdir(parents=True, exist_ok=True)
    sfens = [s.strip() for s in Path(args.positions).read_text().splitlines() if s.strip()]
    if not sfens:
        raise ValueError("empty position set")
    written = work / "eval/nn.bin"
    src, dst, per_stack = python_evals(args.from_bnnq, args.template, written, sfens)
    eng = engine_evals(args.engine, written.parent, sfens, work / "engine.log")
    np.savetxt(work / "source_cp.txt", src, fmt="%d")
    np.savetxt(work / "written_cp.txt", dst, fmt="%d")
    np.savetxt(work / "engine_cp.txt", eng, fmt="%d")
    if eng.shape != src.shape:
        raise RuntimeError(f"RED: engine count {len(eng)} != positions {len(src)}")
    green = True
    if args.stack0_only:     # Task 269 stage 2's control: its progress file puts every position in stack 0
        green = len(per_stack) > 1 and int(per_stack[0]) == len(sfens) and not per_stack[1:].any()
        print(f"positions per stack: {per_stack.tolist()} -> "
              f"{'only stack 0 has positions' if green else 'RED (expected every position in stack 0)'}")
    elif len(per_stack) > 1:   # Task 269: a stack no position falls in would pass unchecked
        green = bool(per_stack.all())
        print(f"positions per stack: {per_stack.tolist()} -> "
              f"{'all stacks have positions' if green else 'RED (a stack has no position; use a wider --positions set)'}")
    for name, values in (("source BNNQ", src), ("written nn.bin", dst)):
        exact = int(np.count_nonzero(values == eng))
        good = exact == len(sfens)
        green &= good
        print(f"{name} vs engine: exact={exact}/{len(sfens)} "
              f"max|d|={int(np.abs(values-eng).max())} -> {'GREEN(0cp)' if good else 'RED'}")
    return 0 if green else 1


if __name__ == "__main__":
    raise SystemExit(main())
