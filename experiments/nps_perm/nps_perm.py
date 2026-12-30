#!/usr/bin/env python3
"""Reorder the feature-transformer outputs of a HalfKP 512x2 nn.bin (no retraining).

Why: YaneuraOu's AffineTransformSparseInput (the 1024 -> 8 layer) skips every
4-output block of the FT output that is all zero (find_nnz in
source/eval/nnue/layers/affine_transform_sparse_input.h). Grouping neurons that
tend to be zero together into the same block of 4 leaves more blocks skippable.
The network function is unchanged: the same permutation is applied to the FT
bias, the FT weight columns, and the matching input columns of the first affine
layer in both halves (stm 0..511, nstm 512..1023).

Idea from the "ftperm" step of the Stockfish trainer (nnue-pytorch, GPL-3.0):
only the idea was borrowed (group neurons whose zeros coincide); this code is
written from scratch.

Subcommands
  acts   : FT activations of N PSV positions -> zero mask (.npy, packed)
  perm   : choose a permutation from a zero mask, report blocks before/after
  apply  : write a permuted copy of nn.bin
  score  : count non-zero blocks of a mask under a permutation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

FD = 512
KIN = 81 * 1548
BLOCK = 4
H1 = 8
PSV_REC = 40


# ---------------------------------------------------------------- nn.bin bytes
def layout(buf: bytes) -> dict:
    """Byte offsets of the pieces we permute; asserts the exact 512x2-8-96 accounting."""
    version, khash, n = struct.unpack_from("<III", buf, 0)
    arch = buf[12:12 + n].decode()
    if "[125388->512x2]" not in arch or "AffineTransformSparseInput[8<-1024]" not in arch:
        raise ValueError(f"unexpected architecture: {arch}")
    o = 12 + n
    ft_hash_off = o
    ft_bias = o + 4
    ft_w = ft_bias + FD * 2
    net = ft_w + FD * KIN * 2
    l1_bias = net + 4
    l1_w = l1_bias + H1 * 4
    l2 = l1_w + H1 * 1024
    end = l2 + 96 * 4 + 96 * 32 + 1 * 4 + 1 * 96
    if end != len(buf):
        raise ValueError(f"byte accounting off: {end} != {len(buf)}")
    return {"arch": arch, "ft_hash": ft_hash_off, "ft_bias": ft_bias, "ft_w": ft_w,
            "l1_w": l1_w, "l2": l2}


def load(path: str):
    buf = Path(path).read_bytes()
    L = layout(buf)
    bias = np.frombuffer(buf, "<i2", FD, L["ft_bias"])
    w = np.frombuffer(buf, "<i2", FD * KIN, L["ft_w"]).reshape(KIN, FD)
    return buf, L, bias, w


def apply_perm(src: str, dst: str, perm: np.ndarray) -> None:
    buf, L, bias, w = load(src)
    assert sorted(perm.tolist()) == list(range(FD))
    out = bytearray(buf)
    out[L["ft_bias"]:L["ft_w"]] = bias[perm].astype("<i2").tobytes()
    out[L["ft_w"]:L["ft_w"] + FD * KIN * 2] = np.ascontiguousarray(w[:, perm]).astype("<i2").tobytes()
    l1 = np.frombuffer(buf, "<i1", H1 * 1024, L["l1_w"]).reshape(H1, 1024)
    cols = np.concatenate([perm, FD + perm])
    out[L["l1_w"]:L["l2"]] = np.ascontiguousarray(l1[:, cols]).astype("<i1").tobytes()
    assert len(out) == len(buf) and out[L["l2"]:] == buf[L["l2"]:] and out[:L["ft_bias"]] == buf[:L["ft_bias"]]
    Path(dst).write_bytes(bytes(out))


# ---------------------------------------------------------------- activations
def psv_boards(path: str, lo: int, n: int):
    import cshogi
    raw = np.fromfile(path, dtype=np.uint8, count=n * PSV_REC, offset=lo * PSV_REC).reshape(n, PSV_REC)
    b = cshogi.Board()
    for r in raw:
        b.set_psfen(np.ascontiguousarray(r[:32]))
        yield b


def activations(nnbin: str, psv: str, lo: int, n: int) -> tuple[np.ndarray, list[str]]:
    """uint8 FT outputs, shape (2n, 512): row 2i = side to move, 2i+1 = the other side.
    Same arithmetic as the engine: bias + sum of active rows (int16 wraps never occur in
    practice; computed in int32 and clamped to [0, 127] like packs_epi16 + max_epi8)."""
    from trainer.yane_index_map import yane_active
    _, _, bias, w = load(nnbin)
    bias32 = bias.astype(np.int32)
    out = np.empty((2 * n, FD), dtype=np.uint8)
    sfens = []
    for i, b in enumerate(psv_boards(psv, lo, n)):
        stm, nstm = yane_active(b)
        for k, s in enumerate((stm, nstm)):
            acc = bias32 + w[np.fromiter(s, dtype=np.int64)].astype(np.int32).sum(axis=0)
            out[2 * i + k] = np.clip(acc, 0, 127)
        sfens.append(b.sfen())
    return out, sfens


# ---------------------------------------------------------------- permutation
def nnz_blocks(zero: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Per sample (one perspective): number of non-zero 4-blocks out of 128."""
    z = zero[:, perm].reshape(zero.shape[0], FD // BLOCK, BLOCK).all(axis=2)
    return (FD // BLOCK) - z.sum(axis=1)


def perm_sort(zero: np.ndarray) -> np.ndarray:
    """Most-often-zero neurons first (ties by index)."""
    rate = zero.mean(axis=0)
    return np.lexsort((np.arange(FD), -rate))


def perm_greedy(zero: np.ndarray) -> np.ndarray:
    """Build blocks one by one: seed = most-often-zero unused neuron, then add the
    unused neuron that keeps the block all-zero on the most samples."""
    Z = zero.astype(np.float32)
    left = np.ones(FD, dtype=bool)
    rate = zero.mean(axis=0)
    perm = []
    for _ in range(FD // BLOCK):
        seed = int(np.argmax(np.where(left, rate, -1.0)))
        block = [seed]
        left[seed] = False
        mask = Z[:, seed]
        for _ in range(BLOCK - 1):
            joint = mask @ Z  # samples where block-so-far and candidate are all zero
            joint[~left] = -1.0
            j = int(np.argmax(joint))
            block.append(j)
            left[j] = False
            mask = mask * Z[:, j]
        perm.extend(block)
    return np.array(perm, dtype=np.int64)


def perm_refine(zero: np.ndarray, perm: np.ndarray, rounds: int = 3) -> np.ndarray:
    """Local search: swap two neurons between blocks when the number of all-zero
    (block, sample) pairs goes up. First-improvement over all pairs, a few rounds."""
    perm = perm.copy().reshape(FD // BLOCK, BLOCK)
    Zb = np.packbits(zero.T, axis=1)  # (512, bytes)
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.int64)

    def bmask(cols):
        m = Zb[cols[0]].copy()
        for c in cols[1:]:
            m &= Zb[c]
        return m

    def cnt(m):
        return int(pop[m].sum())

    nb = FD // BLOCK
    for r in range(rounds):
        improved = 0
        for a in range(nb):
            for b in range(a + 1, nb):
                base = cnt(bmask(perm[a])) + cnt(bmask(perm[b]))
                best = (0, None)
                for i in range(BLOCK):
                    ra = bmask(np.delete(perm[a], i))
                    for j in range(BLOCK):
                        rb = bmask(np.delete(perm[b], j))
                        g = cnt(ra & Zb[perm[b][j]]) + cnt(rb & Zb[perm[a][i]]) - base
                        if g > best[0]:
                            best = (g, (i, j))
                if best[1] is not None:
                    i, j = best[1]
                    perm[a][i], perm[b][j] = perm[b][j], perm[a][i]
                    improved += 1
        print(f"refine round {r}: swaps {improved}", file=sys.stderr, flush=True)
        if improved == 0:
            break
    return perm.reshape(-1)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    args = ap.parse_args()

    if args.cmd == "acts":
        acts, sfens = activations(args.nn, args.psv, args.lo, args.n)
        np.save(args.out + ".zero.npy", acts == 0)
        Path(args.out + ".sfen").write_text("".join(f"{x}\n" for x in sfens))
        zero = acts == 0
        print(json.dumps({"samples": int(zero.shape[0]), "zero_rate": float(zero.mean()),
                          "dead_neurons": int(zero.all(axis=0).sum()),
                          "never_zero": int((~zero).all(axis=0).sum()),
                          "nnz_blocks_identity": float(nnz_blocks(zero, np.arange(FD)).mean())}))
    elif args.cmd == "perm":
        zero = np.load(args.zero)
        perm = {"identity": lambda z: np.arange(FD), "sort": perm_sort, "greedy": perm_greedy,
                "greedy_refine": lambda z: perm_refine(z, perm_greedy(z))}[args.method](zero)
        assert sorted(perm.tolist()) == list(range(FD))
        np.save(args.out, perm)
        print(json.dumps({"method": args.method,
                          "nnz_blocks_identity": float(nnz_blocks(zero, np.arange(FD)).mean()),
                          "nnz_blocks_perm": float(nnz_blocks(zero, perm).mean())}))
    elif args.cmd == "score":
        zero = np.load(args.zero)
        perm = np.load(args.perm)
        nb = nnz_blocks(zero, perm)
        print(json.dumps({"nnz_blocks_mean": float(nb.mean()), "of": FD // BLOCK,
                          "identity": float(nnz_blocks(zero, np.arange(FD)).mean())}))
    elif args.cmd == "apply":
        apply_perm(args.src, args.dst, np.load(args.perm))
        print(json.dumps({"src": args.src, "src_sha256": sha256(args.src),
                          "dst": args.dst, "dst_sha256": sha256(args.dst)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
