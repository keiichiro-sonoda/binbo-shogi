#!/usr/bin/env python3
"""Task 305: make test nets of the new shapes from a HalfKP 512x2-8-96 nn.bin, and gate the writers on the real
engines (820940e, unmodified, experiments/net_shape/build.sh). No training, no GPU.

  convert_gate.py make --src <eval dir with nn.bin> --out <dir>       writes <out>/{hp1024,hm512}/nn.bin
  convert_gate.py gate --out <dir> --builds <build dir> [--n 300]   engine eval == Python int forward

The nets (they are for the writers' gate and a rough nps measurement, not for play):
  hp1024: HalfKP 1024x2-8-96. FT columns 0..511 are the source's, 512..1023 a copy of them; the first affine's
          weights on the copy are 0. So it evaluates EXACTLY like the source (gate: engine 1024 == engine 512 ==
          Python), and the copy columns are as often non-zero as the source's (the sparse first layer sees twice
          the work, as a real 1024 net would roughly do).
  hm512:  HalfKA_hm2 512x2-8-96. Row (k, p) for k on files 1-5 and a non-king piece p = the source's HalfKP row
          (k, p); the f_king plane rows get small seeded random values (so a wrong king index shows in the gate).
          Positions where both perspectives' kings stand on files 1-5 then differ from the source only by the
          king rows; the gate compares the engine with the Python int forward on rows from trainer/halfka_hm
          (YaneuraOu's index rule re-written in Python) on every position.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
from pathlib import Path

import cshogi
import numpy as np

from trainer import halfka_hm as hm
from trainer import yane_index_map as ym
from trainer import yane_nnue as yn
from trainer import yane_nnue_shapes as ys


def load_src(eval_dir: Path):
    p = yn.parse(str(eval_dir / "nn.bin"))
    if p["fd"] != 512 or "layers" not in p:
        raise SystemExit("the source must be a single-stack HalfKP 512x2-8-96 nn.bin")
    ft_w = p["ft_w"].reshape(yn.KIN, 512)
    layers = [dict(bias=L["bias"], weight=L["weight"].reshape(L["out"], L["pin"])[:, :L["in_real"]])
              for L in p["layers"]]
    return p, ft_w, layers


def make(args) -> int:
    src = Path(args.src)
    p, ft_w, layers = load_src(src)
    out = Path(args.out)
    # hp1024
    spec = ys.architecture("halfkp", 1024, 8, 96)
    w1024 = np.concatenate([ft_w, ft_w], axis=1)
    b1024 = np.concatenate([p["ft_bias"], p["ft_bias"]])
    w0 = layers[0]["weight"]                        # [8, 1024] = own 512 | opp 512
    w0n = np.zeros((8, 2048), dtype=np.int8)
    w0n[:, 0:512] = w0[:, 0:512]                    # own, source columns
    w0n[:, 1024:1536] = w0[:, 512:1024]             # opp, source columns
    l1024 = [dict(bias=layers[0]["bias"], weight=w0n), layers[1], layers[2]]
    (out / "hp1024").mkdir(parents=True, exist_ok=True)
    n = ys.write(str(out / "hp1024" / "nn.bin"), ys.assemble(spec, b1024, w1024, l1024))
    print(f"MADE hp1024 {n} B")
    # hm512
    spec = ys.architecture("halfkahm2", 512, 8, 96)
    whm = np.zeros((hm.HM_DIM, 512), dtype=np.int16)
    for k in range(hm.HM_KINGS):
        whm[k * hm.E_KING:k * hm.E_KING + yn.FE_END] = ft_w[k * yn.FE_END:(k + 1) * yn.FE_END]
    rng = np.random.default_rng(args.seed)
    for k in range(hm.HM_KINGS):
        base = k * hm.E_KING + hm.F_KING
        whm[base:base + hm.SQ_NB] = rng.integers(-20, 21, size=(hm.SQ_NB, 512), dtype=np.int16)
    (out / "hm512").mkdir(parents=True, exist_ok=True)
    n = ys.write(str(out / "hm512" / "nn.bin"), ys.assemble(spec, p["ft_bias"], whm, layers))
    print(f"MADE hm512 {n} B")
    (out / "made.json").write_text(json.dumps(dict(src=str(src), seed=args.seed), indent=1))
    return 0


def engine_evals(engine: Path, eval_dir: Path, sfens, log: Path):
    commands = ["usi", "setoption name Threads value 1", "setoption name USI_Hash value 16",
                "setoption name BookFile value no_book", f"setoption name EvalDir value {eval_dir.resolve()}",
                "setoption name FV_SCALE value 16", "isready"]
    for s in sfens:
        commands += [f"position sfen {s}", "e"]
    commands.append("quit")
    r = subprocess.run(["taskset", "-c", "24-27", "nice", "-n", "19", str(engine)], input="\n".join(commands) + "\n",
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    log.write_text(r.stdout)
    if r.returncode != 0 or "readyok" not in r.stdout or re.search(r"error|mismatch|failed|No such option",
                                                                    r.stdout, re.I):
        raise SystemExit(f"engine load/protocol failed: {log}")
    v = [int(x) for x in re.findall(r"^eval = (-?\d+)\s*$", r.stdout, re.M)]
    if len(v) != len(sfens):
        raise SystemExit(f"{len(v)} evals for {len(sfens)} positions: {log}")
    return v


def positions(n: int, seed: int):
    rng = random.Random(seed)
    out = list(ym.TEST_SFENS)
    while len(out) < n:
        b = cshogi.Board()
        for _ in range(rng.randrange(0, 180)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if list(b.legal_moves) and not b.is_check():
            out.append(b.sfen())
    return out


def gate(args) -> int:
    out, builds = Path(args.out), Path(args.builds)
    sfens = positions(args.n, args.seed)
    src_eval = engine_evals(builds / "halfkp_512x2_8_96-linux-avx2", Path(args.src), sfens, out / "gate_src.log")
    e1024 = engine_evals(builds / "halfkp_1024x2_8_96-linux-avx2", out / "hp1024", sfens, out / "gate_hp1024.log")
    ehm = engine_evals(builds / "halfkahm2_512x2_8_96-linux-avx2", out / "hm512", sfens, out / "gate_hm512.log")
    spec = ys.architecture("halfkahm2", 512, 8, 96)
    net = ys.parse(str(out / "hm512" / "nn.bin"), spec)
    py_hm = [ys.int_forward(net, *hm.yane_active_hm(cshogi.Board(s))) for s in sfens]
    spec_p = ys.architecture("halfkp", 1024, 8, 96)
    net_p = ys.parse(str(out / "hp1024" / "nn.bin"), spec_p)
    py_1024 = []
    for s in sfens:
        a, b = ym.yane_active(cshogi.Board(s))
        py_1024.append(ys.int_forward(net_p, sorted(a), sorted(b)))
    bad_1024 = sum(x != y or x != z for x, y, z in zip(e1024, src_eval, py_1024))
    bad_hm = sum(x != y for x, y in zip(ehm, py_hm))
    both_left = [i for i, s in enumerate(sfens)
                 if all(k < 45 for k in (cshogi.Board(s).king_square(cshogi.Board(s).turn),
                                          80 - cshogi.Board(s).king_square(1 - cshogi.Board(s).turn)))]
    res = dict(n=len(sfens), hp1024_mismatch=bad_1024, hm512_mismatch=bad_hm, hm512_both_left=len(both_left),
               hm_differs_from_src=sum(ehm[i] != src_eval[i] for i in range(len(sfens))),
               nonzero_evals=sum(v != 0 for v in ehm))
    (out / "gate.json").write_text(json.dumps(res, indent=1))
    print(("GATE_OK " if bad_1024 == 0 and bad_hm == 0 else "GATE_NG ") + json.dumps(res))
    return 0 if bad_1024 == 0 and bad_hm == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--src", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=305)
    g = sub.add_parser("gate")
    g.add_argument("--src", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--builds", required=True)
    g.add_argument("--n", type=int, default=300)
    g.add_argument("--seed", type=int, default=3050)
    args = ap.parse_args()
    return make(args) if args.cmd == "make" else gate(args)


if __name__ == "__main__":
    raise SystemExit(main())
