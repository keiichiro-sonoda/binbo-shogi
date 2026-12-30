#!/usr/bin/env python3
"""Reorder the feature-transformer outputs of an SFNN 1536 nn.bin (YaneuraOu SFNNwoPSQT, no retraining).

The SFNN copy of nps_perm.py (reports/nps_perm.md; this one: reports/nps_perm.md section 10). What differs from
HalfKP 512x2:
- The FT output of one perspective is the pairwise product of the two halves of the 1536 accumulator:
  ft[j] = clamp(acc[j]) * clamp(acc[j + 768]) // 512, j < 768 (trainer/yane_sfnn.py, USE_ELEMENT_WISE_MULTIPLY).
  So a permutation pi of the 768 outputs moves the accumulator neurons j and j + 768 together: new neuron j is old
  pi[j], new neuron 768 + j is old 768 + pi[j] (FT bias and the FT weight columns).
- The first affine layer (fc_0, 1536 -> 16, AffineTransformSparseInputExplicit, blocks of 4 input bytes skipped when
  all zero) exists once per layer stack (9 stacks): in every stack the input columns p * 768 + j (p = side to move,
  other) are permuted by the same pi. fc_1, fc_2 and the rest of the file are untouched.
The network function is unchanged (integer sums in another order; FT neurons are independent). The file is read and
written with trainer/yane_sfnn.py (parse / write; read only here, the trainer is not changed).

The permutation search (sort / greedy / greedy_refine) and the block counting are nps_perm.py's, with FD = 768.

Subcommands
  acts   : FT outputs of N PSV positions -> zero mask (.npy) and SFENs
  perm   : choose a permutation from a zero mask
  score  : count non-zero blocks of a mask under a permutation
  apply  : write a permuted copy of nn.bin (and check it with the integer forward on --check-sfens positions)
  broken : write a deliberately broken copy (FT permuted, fc_0 not) for the negative control
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "nps_perm"))

import nps_perm as base  # noqa: E402
from trainer import yane_sfnn  # noqa: E402

HALF = 768           # FT outputs per perspective (1536 / 2)
BLOCK = 4


def _set_fd():
    base.FD = HALF   # the search functions read the module constant


def activations(nnbin: str, psv: str, lo: int, n: int):
    """uint8 FT outputs, shape (2n, 768): row 2i = side to move, 2i+1 = the other side (yane_sfnn.ft_output)."""
    from trainer.halfka_hm import yane_active_hm
    net = yane_sfnn.parse(nnbin)
    if net["fd"] != 2 * HALF:
        raise ValueError(f"fd {net['fd']} is not {2 * HALF}")
    out = np.empty((2 * n, HALF), dtype=np.uint8)
    sfens = []
    for i, b in enumerate(base.psv_boards(psv, lo, n)):
        stm, nstm = yane_active_hm(b)
        for k, rows in enumerate((stm, nstm)):
            out[2 * i + k] = yane_sfnn.ft_output(net, rows)
        sfens.append(b.sfen())
    return out, sfens


def permute(net: dict, perm: np.ndarray, fc0: bool = True) -> dict:
    assert sorted(perm.tolist()) == list(range(HALF))
    cols = np.concatenate([perm, HALF + perm])           # accumulator neurons j and j + 768 move together
    out = dict(fd=net["fd"], ft_bias=net["ft_bias"][cols].copy(),
               ft_w=np.ascontiguousarray(net["ft_w"][:, cols]), stacks=[])
    for s in net["stacks"]:
        t = {k: v.copy() for k, v in s.items()}
        if fc0:
            t["w0"] = np.ascontiguousarray(s["w0"][:, cols])   # fc_0 inputs: stm 0..767, other 768..1535
        out["stacks"].append(t)
    return out


def forward_all(net: dict, sfens: list[str]) -> list[int]:
    import cshogi
    from trainer.halfka_hm import yane_active_hm
    b = cshogi.Board()
    res = []
    for s in sfens:
        b.set_sfen(s)
        stm, nstm = yane_active_hm(b)
        stack = yane_sfnn.stack_index(b.king_square(b.turn), b.king_square(1 - b.turn), b.turn == cshogi.BLACK)
        res.append(yane_sfnn.int_forward(net, stm, nstm, stack))
    return res


def selftest() -> None:
    """A small random SFNN-shaped net: the permuted copy gives the same integer forward; the broken one does not."""
    rng = np.random.default_rng(5)
    fd = 2 * HALF
    net = dict(fd=fd, ft_bias=rng.integers(-20, 60, fd).astype(np.int16),
               ft_w=rng.integers(-30, 30, (yane_sfnn.DIMS, fd)).astype(np.int16),
               stacks=yane_sfnn.random_stacks(rng, fd))
    perm = rng.permutation(HALF)
    sfens = ["lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
             "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 3"]
    a = forward_all(net, sfens)
    assert forward_all(permute(net, perm), sfens) == a
    assert forward_all(permute(net, perm, fc0=False), sfens) != a
    x = np.zeros((4, HALF), dtype=bool)
    _set_fd()
    assert base.nnz_blocks(x, np.arange(HALF)).tolist() == [HALF // BLOCK] * 4
    print("NPS_PERM_SFNN_SELFTEST ok", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("acts")
    a.add_argument("--nn", required=True)
    a.add_argument("--psv", required=True)
    a.add_argument("--lo", type=int, required=True)
    a.add_argument("--n", type=int, required=True)
    a.add_argument("--out", required=True, help="prefix: writes <out>.zero.npy and <out>.sfen")
    p = sub.add_parser("perm")
    p.add_argument("--zero", required=True)
    p.add_argument("--method", choices=["identity", "sort", "greedy", "greedy_refine"], required=True)
    p.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--zero", required=True)
    s.add_argument("--perm", required=True)
    w = sub.add_parser("apply")
    w.add_argument("--src", required=True)
    w.add_argument("--perm", required=True)
    w.add_argument("--dst", required=True)
    w.add_argument("--check-sfens", required=True, help="positions for the integer-forward check of the copy")
    w.add_argument("--check-n", type=int, default=500)
    k = sub.add_parser("broken")
    k.add_argument("--src", required=True)
    k.add_argument("--perm", required=True)
    k.add_argument("--dst", required=True)
    sub.add_parser("selftest")
    args = ap.parse_args()
    _set_fd()

    if args.cmd == "selftest":
        selftest()
    elif args.cmd == "acts":
        acts, sfens = activations(args.nn, args.psv, args.lo, args.n)
        zero = acts == 0
        np.save(args.out + ".zero.npy", zero)
        Path(args.out + ".sfen").write_text("".join(f"{x}\n" for x in sfens))
        print(json.dumps({"samples": int(zero.shape[0]), "zero_rate": float(zero.mean()),
                          "dead_neurons": int(zero.all(axis=0).sum()),
                          "never_zero": int((~zero).all(axis=0).sum()),
                          "nnz_blocks_identity": float(base.nnz_blocks(zero, np.arange(HALF)).mean()),
                          "of": HALF // BLOCK}))
    elif args.cmd == "perm":
        zero = np.load(args.zero)
        perm = {"identity": lambda z: np.arange(HALF), "sort": base.perm_sort, "greedy": base.perm_greedy,
                "greedy_refine": lambda z: base.perm_refine(z, base.perm_greedy(z))}[args.method](zero)
        assert sorted(perm.tolist()) == list(range(HALF))
        np.save(args.out, perm)
        print(json.dumps({"method": args.method,
                          "nnz_blocks_identity": float(base.nnz_blocks(zero, np.arange(HALF)).mean()),
                          "nnz_blocks_perm": float(base.nnz_blocks(zero, perm).mean()), "of": HALF // BLOCK}))
    elif args.cmd == "score":
        zero = np.load(args.zero)
        perm = np.load(args.perm)
        print(json.dumps({"nnz_blocks_mean": float(base.nnz_blocks(zero, perm).mean()), "of": HALF // BLOCK,
                          "identity": float(base.nnz_blocks(zero, np.arange(HALF)).mean())}))
    elif args.cmd in ("apply", "broken"):
        src_sha = base.sha256(args.src)
        net = yane_sfnn.parse(args.src)
        new = permute(net, np.load(args.perm), fc0=args.cmd == "apply")
        yane_sfnn.write(args.dst, new)
        back = yane_sfnn.parse(args.dst)                     # the written file reads back as the permuted net
        assert np.array_equal(back["ft_bias"], new["ft_bias"]) and np.array_equal(back["ft_w"], new["ft_w"])
        assert all(np.array_equal(x[k], y[k]) for x, y in zip(back["stacks"], new["stacks"]) for k in x)
        res = {"src": args.src, "src_sha256": src_sha, "dst": args.dst, "dst_sha256": base.sha256(args.dst),
               "src_unchanged": base.sha256(args.src) == src_sha}
        if args.cmd == "apply":
            sfens = [x.strip() for x in Path(args.check_sfens).read_text().splitlines() if x.strip()][:args.check_n]
            a_, b_ = forward_all(net, sfens), forward_all(back, sfens)
            res.update(forward_checked=len(sfens), forward_equal=sum(x == y for x, y in zip(a_, b_)))
            if res["forward_equal"] != len(sfens):
                raise SystemExit(f"NPS_PERM_SFNN_FORWARD_DIFFER {json.dumps(res)}")
        print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
