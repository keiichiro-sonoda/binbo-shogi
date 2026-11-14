#!/usr/bin/env python3
"""進行度 (対局の進み具合, 0〜1) と, 後ろの層の組の番号 (Task 269, reports/task269_progress_buckets.md)。

進行度 = sigmoid(z)。z は, 手番の側から見た HalfKP の特徴の係数の和と, 相手の側から見た分の和を足したもの。
係数は やねうら王の HalfKP の番号 (玉の位置 81 × 駒 1,548 = 125,388) ごとに 1 つで, 両方の向きで同じ表を使う
(なので手番を入れ替えても同じ値になる)。

組の番号は整数だけで決める。学習器とエンジンで 1 局面も食い違わないようにするため:
    z_int = Σ coef[i]                      coef は int32 (係数 × 2^16 を丸めたもの)
    組    = (z_int >= thresholds[k] である k の数)
    thresholds は N-1 個の昇順の整数で, ファイルに書いてある。作り方は 2 通り:
      等分   round(logit((k + 1) / N) × 2^16)   (進行度 0〜1 を N 等分。thresholds())
      等量   手本にする局面の集まりで, どの組にも同じ数の局面が入るように切る (quantile_thresholds())

ファイル progress.bin (little endian):
    "BPRG" (4 バイト), version u32 = 1, n_stacks u32, n_coef u32 (= 125388),
    thresholds int32 × (n_stacks - 1), coef int32 × n_coef

  python -m trainer.progress selftest            # 盤から直に数えた z と, 学習器の番号から数えた z が合うか
  python -m trainer.progress info <progress.bin>
"""
from __future__ import annotations

import math
import struct
import sys

import numpy as np

MAGIC = b"BPRG"
VERSION = 1
N_COEF = 81 * 1548          # やねうら王の HalfKP の入力の数
Q = 1 << 16                 # 係数の固定小数点


def thresholds(n_stacks: int) -> np.ndarray:
    """進行度を n_stacks 等分する境目を, z の整数の目盛りで。"""
    if n_stacks < 1:
        raise ValueError("n_stacks must be positive")
    return np.array([round(math.log((k + 1) / (n_stacks - k - 1)) * Q) for k in range(n_stacks - 1)],
                    dtype=np.int32)


def quantile_thresholds(z: np.ndarray, n_stacks: int) -> np.ndarray:
    """手本の局面の z (整数) を, 数が等しくなるように n_stacks 組に切る境目。"""
    z = np.sort(np.asarray(z, dtype=np.int64))
    cut = [int(z[(len(z) * (k + 1)) // n_stacks]) for k in range(n_stacks - 1)]
    thr = np.array(cut, dtype=np.int64)
    if np.any(np.diff(thr) <= 0) or np.abs(thr).max() >= 1 << 31:
        raise ValueError(f"quantile thresholds are not strictly ascending int32: {cut}")
    return thr.astype(np.int32)


def save(path: str, coef: np.ndarray, n_stacks: int, thr: np.ndarray | None = None) -> None:
    """thr を渡さなければ等分の境目。渡すなら昇順の int32 が n_stacks - 1 個。"""
    coef = np.asarray(coef)
    if coef.dtype != np.int32 or coef.shape != (N_COEF,):
        raise ValueError(f"coef must be int32[{N_COEF}], got {coef.dtype}{coef.shape}")
    thr = thresholds(n_stacks) if thr is None else np.asarray(thr)
    if thr.dtype != np.int32 or thr.shape != (n_stacks - 1,) or np.any(np.diff(thr.astype(np.int64)) <= 0):
        raise ValueError("thr must be strictly ascending int32[n_stacks - 1]")
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<III", VERSION, n_stacks, N_COEF))
        f.write(thr.astype("<i4").tobytes())
        f.write(coef.astype("<i4").tobytes())


def load(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(coef int32[125388], thresholds int32[n_stacks - 1])。形が違えば止まる。"""
    buf = open(path, "rb").read()
    if buf[:4] != MAGIC:
        raise ValueError(f"{path}: not a progress file")
    version, n_stacks, n_coef = struct.unpack_from("<III", buf, 4)
    if version != VERSION or n_coef != N_COEF or n_stacks < 1:
        raise ValueError(f"{path}: version {version}, n_stacks {n_stacks}, n_coef {n_coef}")
    want = 16 + 4 * (n_stacks - 1) + 4 * n_coef
    if len(buf) != want:
        raise ValueError(f"{path}: {len(buf)} bytes, expected {want}")
    thr = np.frombuffer(buf, dtype="<i4", count=n_stacks - 1, offset=16).astype(np.int32)
    coef = np.frombuffer(buf, dtype="<i4", count=n_coef, offset=16 + 4 * (n_stacks - 1)).astype(np.int32)
    if np.any(np.diff(thr.astype(np.int64)) <= 0):
        raise ValueError(f"{path}: thresholds are not strictly ascending")
    return coef, thr


def bucket_of(z, thr: np.ndarray):
    """z (整数, 配列でもよい) → 組の番号 0 .. n_stacks-1。"""
    return np.searchsorted(thr, z, side="right")


def z_from_board(board, coef: np.ndarray) -> int:
    """盤から直に (やねうら王の番号で) 数えた z。エンジンと同じ数え方の手本。"""
    from trainer import yane_index_map as ym
    stm, other = ym.yane_active(board)
    return int(sum(int(coef[i]) for i in stm) + sum(int(coef[i]) for i in other))


def binbo_table(coef: np.ndarray) -> np.ndarray:
    """学習器の特徴の番号 (binbo の canonical shared) → 係数。やねうら王に席のない番号 (手番の 2 行) と
    PAD の行 (番号 CANONICAL_SHARED_TOTAL) は 0。長さ CANONICAL_SHARED_TOTAL + 1 の int64。"""
    from trainer import kp
    from trainer import yane_index_map as ym
    remap = ym.build_remap()                    # [VIEW_DIM] -> やねうら王の番号 (席がなければ負)
    table = np.zeros(kp.CANONICAL_SHARED_TOTAL + 1, dtype=np.int64)
    ok = remap >= 0
    table[:kp.VIEW_DIM][ok] = coef[remap[ok]]
    return table


def z_torch(own_flat, own_off, opp_flat, opp_off, table):
    """学習器の 1 回分の局面 (EmbeddingBag の形: 番号の列と, 局面ごとの始まり) → z (int64, 局面ごと)。
    table は binbo_table() を torch の int64 にしたもの。"""
    import torch
    n = own_off.numel()

    def half(flat, off):
        ends = torch.cat([off[1:], off.new_tensor([flat.numel()])])
        seg = torch.repeat_interleave(torch.arange(n, device=flat.device), ends - off)
        return torch.zeros(n, dtype=torch.int64, device=flat.device).index_add_(0, seg, table[flat])
    return half(own_flat, own_off) + half(opp_flat, opp_off)


def bucket_torch(own_flat, own_off, opp_flat, opp_off, table, thr):
    """局面ごとの組の番号 (int64)。thr は thresholds を torch の int64 にしたもの。"""
    import torch
    return torch.bucketize(z_torch(own_flat, own_off, opp_flat, opp_off, table), thr, right=True)


def selftest() -> int:
    """乱数の係数で, 盤から直に数えた z と, 学習器の番号 (own / opp) から数えた z が合うことを確かめる。"""
    import random

    import cshogi
    import torch

    from trainer import kp
    rng = np.random.default_rng(269)
    coef = rng.integers(-(1 << 18), 1 << 18, size=N_COEF, dtype=np.int32)
    thr = thresholds(8)
    table = torch.as_tensor(binbo_table(coef))
    thr_t = torch.as_tensor(thr.astype(np.int64))
    random.seed(269)
    boards, own_flat, own_off, opp_flat, opp_off, want = 0, [], [], [], [], []
    for _game in range(200):
        board = cshogi.Board()
        for _ply in range(random.randint(0, 160)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(random.choice(moves))
        own, opp = kp.canonical_shared_halves(board)
        own_off.append(len(own_flat))
        opp_off.append(len(opp_flat))
        own_flat += own
        opp_flat += opp
        want.append(z_from_board(board, coef))
        boards += 1
    lt = lambda x: torch.as_tensor(x, dtype=torch.long)
    got = z_torch(lt(own_flat), lt(own_off), lt(opp_flat), lt(opp_off), table)
    bad = int((got != lt(want)).sum())
    b_np = bucket_of(np.array(want), thr)
    b_t = bucket_torch(lt(own_flat), lt(own_off), lt(opp_flat), lt(opp_off), table, thr_t).numpy()
    bad_b = int((b_np != b_t).sum())
    print(f"PROGRESS_SELFTEST boards={boards} z_mismatch={bad} bucket_mismatch={bad_b} "
          f"buckets_seen={sorted(set(b_np.tolist()))}")
    return 0 if bad == 0 and bad_b == 0 else 1


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        return selftest()
    if len(sys.argv) == 3 and sys.argv[1] == "info":
        coef, thr = load(sys.argv[2])
        print(f"n_stacks={len(thr) + 1} thresholds={thr.tolist()} coef min={coef.min()} max={coef.max()} "
              f"nonzero={int((coef != 0).sum())}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
