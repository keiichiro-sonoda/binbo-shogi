#!/usr/bin/env python3
"""進行度の係数を, 自己対局の生の記録から学習する (Task 269, reports/task269_progress_buckets.md §4.1)。

当てるもの: その局面が 1 局の何割の所か (手数 ÷ その対局の手数)。
式: 進行度 = sigmoid(z), z = やねうら王の HalfKP の番号 (両方の向き, 合わせて 76 個) の係数の和。
切片は, どの局面も番号がちょうど 76 個あるので, 全部の係数に 切片 ÷ 76 を足して畳み込む。
できあがりは trainer/progress.py の形 (int32, 係数 × 2^16) で書く。

  python -m trainer.fit_progress extract --games <dir> --out <npz の置き場所> [--limit 40000] [--procs 8]
  python -m trainer.fit_progress fit --data <置き場所> --out progress.bin [--stacks 8]
  python -m trainer.fit_progress report --data <置き場所> --progress progress.bin

対局は game_<番号>.json (experiments/alphazero/t153_selfplay_gen.py の形: moves と rows[sfen, ply])。
学習用と検証用は対局の単位で分ける (番号を 10 で割った余りが 9 の対局が検証用)。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from trainer import progress as P

ACTIVE = 76     # 玉 2 つを除く 38 駒 × 2 つの向き


def _one_game(path: str):
    import cshogi

    from trainer import yane_index_map as ym
    g = json.load(open(path))
    n = len(g["moves"])
    idx, y, ply = [], [], []
    board = cshogi.Board()
    for r in g["rows"]:
        board.set_sfen(r["sfen"])
        stm, other = ym.yane_active(board)
        a = sorted(stm) + sorted(other)
        if len(a) != ACTIVE:
            raise ValueError(f"{path} ply {r['ply']}: {len(a)} active indices")
        idx.append(a)
        y.append(r["ply"] / n)
        ply.append(r["ply"])
    gid = g["game_id"]
    return (np.asarray(idx, dtype=np.int32).reshape(-1, ACTIVE), np.asarray(y, dtype=np.float32),
            np.full(len(y), gid, dtype=np.int32), np.asarray(ply, dtype=np.int16), n)


def cmd_extract(a):
    import multiprocessing as mp
    files = sorted(str(p) for p in Path(a.games).glob("game_*.json"))[:a.limit]
    if not files:
        sys.exit("no games")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with mp.Pool(a.procs) as pool:
        parts = pool.map(_one_game, files, chunksize=64)
    idx = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    gid = np.concatenate([p[2] for p in parts])
    ply = np.concatenate([p[3] for p in parts])
    lens = np.asarray([p[4] for p in parts], dtype=np.int32)
    np.save(out / "idx.npy", idx)
    np.save(out / "y.npy", y)
    np.save(out / "gid.npy", gid)
    np.save(out / "ply.npy", ply)
    np.save(out / "game_len.npy", lens)
    print(f"FIT_PROGRESS_EXTRACT games={len(files)} positions={len(y)} mean_len={lens.mean():.1f} "
          f"mean_y={y.mean():.3f} out={out}")


def _load(data):
    d = Path(data)
    idx = np.load(d / "idx.npy", mmap_mode="r")
    y, gid, ply = np.load(d / "y.npy"), np.load(d / "gid.npy"), np.load(d / "ply.npy")
    val = gid % 10 == 9
    return idx, y, gid, ply, val


def cmd_fit(a):
    import torch
    torch.manual_seed(269)
    torch.set_num_threads(a.threads)
    idx, y, gid, _ply, val = _load(a.data)
    tr = np.flatnonzero(~val)
    va = np.flatnonzero(val)
    xi = torch.as_tensor(np.asarray(idx), dtype=torch.long)
    yt = torch.as_tensor(y)
    w = torch.zeros(P.N_COEF, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=a.lr)

    def z_of(rows):
        return w[xi[rows]].sum(dim=1) + b

    def mse(rows):
        with torch.no_grad():
            tot = 0.0
            for k in range(0, len(rows), 1 << 18):
                r = rows[k:k + (1 << 18)]
                tot += float(((torch.sigmoid(z_of(r)) - yt[r]) ** 2).sum())
            return tot / len(rows)
    rng = np.random.default_rng(269)
    print(f"FIT_PROGRESS train={len(tr)} val={len(va)} games_train={len(np.unique(gid[tr]))} "
          f"games_val={len(np.unique(gid[va]))} var_y_val={float(np.var(y[va])):.5f}")
    for ep in range(a.epochs):
        perm = rng.permutation(tr)
        for k in range(0, len(perm), a.batch):
            r = torch.as_tensor(perm[k:k + a.batch])
            loss = ((torch.sigmoid(z_of(r)) - yt[r]) ** 2).mean() + a.l2 * (w ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"  epoch {ep + 1}: train_mse {mse(tr):.5f} val_mse {mse(va):.5f}", flush=True)
    coef = (w.detach() + b.detach() / ACTIVE).numpy().astype(np.float64)
    q = np.round(coef * P.Q).astype(np.int64)
    if np.abs(q).max() >= 1 << 30:
        sys.exit("coefficient out of int32 range")
    P.save(a.out, q.astype(np.int32), a.stacks)
    print(f"FIT_PROGRESS_DONE out={a.out} stacks={a.stacks} |coef| max={np.abs(q).max()} "
          f"nonzero={int((q != 0).sum())} of {P.N_COEF}")


def cmd_report(a):
    idx, y, gid, ply, val = _load(a.data)
    coef, thr = P.load(a.progress)
    n = len(thr) + 1
    rows = np.flatnonzero(val)
    z = coef[np.asarray(idx[rows])].astype(np.int64).sum(axis=1)       # 整数の決まり (エンジンと同じ)
    p = 1.0 / (1.0 + np.exp(-z / P.Q))
    yy = y[rows]
    b = P.bucket_of(z, thr)
    print(f"検証用: {len(rows)} 局面, {len(np.unique(gid[rows]))} 局")
    print(f"  当たり具合: 2 乗誤差 {np.mean((p - yy) ** 2):.5f} (いつも平均を答えると {np.var(yy):.5f}), "
          f"相関 {np.corrcoef(p, yy)[0, 1]:.4f}, 絶対誤差の平均 {np.mean(np.abs(p - yy)):.4f}")
    print("  組ごと: 局面の割合 / その組の局面の「手数 ÷ 対局の長さ」の平均 / 手数の中央値")
    for k in range(n):
        m = b == k
        if m.any():
            print(f"    組 {k}: {m.mean() * 100:5.1f}%  {yy[m].mean():.3f}  {int(np.median(ply[rows][m]))}")
        else:
            print(f"    組 {k}:   0.0%")
    # 同じ対局の中で, 組が戻る (小さくなる) 割合と, 1 局あたりの組の変わる回数
    order = np.lexsort((ply[rows], gid[rows]))
    g, bb = gid[rows][order], b[order]
    same = g[1:] == g[:-1]
    d = (bb[1:] - bb[:-1])[same]
    games = len(np.unique(g))
    print(f"  同じ対局の中の続く 2 局面: 組が上がる {np.mean(d > 0) * 100:.1f}%, 同じ {np.mean(d == 0) * 100:.1f}%, "
          f"戻る {np.mean(d < 0) * 100:.1f}% (1 局あたり 変わる {np.sum(d != 0) / games:.1f} 回, 戻る {np.sum(d < 0) / games:.1f} 回)")


def _psv_part(job):
    import cshogi

    from trainer import yane_index_map as ym
    path, rows = job
    mm = np.memmap(path, dtype=cshogi.PackedSfenValue, mode="r")
    board = cshogi.Board()
    idx = np.empty((len(rows), ACTIVE), dtype=np.int32)
    ply = np.empty(len(rows), dtype=np.int32)
    for k, r in enumerate(rows):
        board.set_psfen(mm[r]["sfen"])
        stm, other = ym.yane_active(board)
        idx[k] = sorted(stm) + sorted(other)
        ply[k] = mm[r]["gamePly"]
    return idx, ply


def cmd_sample_psv(a):
    """PSV (公開データのチャンク) から局面を無作為に取り, 番号と手数を書く。"""
    import multiprocessing as mp

    import cshogi
    n = os.path.getsize(a.psv) // np.dtype(cshogi.PackedSfenValue).itemsize
    rows = np.sort(np.random.default_rng(a.seed).choice(n, size=a.n, replace=False))
    with mp.Pool(a.procs) as pool:
        parts = pool.map(_psv_part, [(a.psv, part) for part in np.array_split(rows, a.procs * 8)])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "idx.npy", np.concatenate([p[0] for p in parts]))
    np.save(out / "ply.npy", np.concatenate([p[1] for p in parts]))
    print(f"FIT_PROGRESS_SAMPLE psv={a.psv} rows={n} sampled={a.n} out={out}")


def cmd_requantile(a):
    """係数はそのままで, 境目だけを, 手本の局面 (sample-psv の出力) で等量になるように決め直して書く。"""
    coef, thr = P.load(a.progress)
    n = len(thr) + 1
    idx = np.load(Path(a.ref) / "idx.npy")
    z = coef[idx].astype(np.int64).sum(axis=1)
    new = P.quantile_thresholds(z, n)
    P.save(a.out, coef, n, new)
    b = P.bucket_of(z, new)
    print(f"FIT_PROGRESS_REQUANTILE ref={a.ref} n={len(z)} thresholds={new.tolist()} "
          f"share={[round(float(np.mean(b == k)) * 100, 1) for k in range(n)]} out={a.out}")


def cmd_dist(a):
    """手本の局面での, 組ごとの割合と手数。"""
    coef, thr = P.load(a.progress)
    n = len(thr) + 1
    idx, ply = np.load(Path(a.ref) / "idx.npy"), np.load(Path(a.ref) / "ply.npy")
    z = coef[idx].astype(np.int64).sum(axis=1)
    b = P.bucket_of(z, thr)
    print(f"{a.ref}: {len(z)} 局面, 手数の中央値 {int(np.median(ply))} (5% 点 {int(np.percentile(ply, 5))}, 95% 点 {int(np.percentile(ply, 95))})")
    for k in range(n):
        m = b == k
        print(f"    組 {k}: {m.mean() * 100:5.1f}%" + (f"  手数の中央値 {int(np.median(ply[m]))}" if m.any() else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--games", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--limit", type=int, default=40000)
    e.add_argument("--procs", type=int, default=8)
    e.set_defaults(func=cmd_extract)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--stacks", type=int, default=8)
    f.add_argument("--epochs", type=int, default=6)
    f.add_argument("--batch", type=int, default=65536)
    f.add_argument("--lr", type=float, default=0.01)
    f.add_argument("--l2", type=float, default=0.0)
    f.add_argument("--threads", type=int, default=8)
    f.set_defaults(func=cmd_fit)
    r = sub.add_parser("report")
    r.add_argument("--data", required=True)
    r.add_argument("--progress", required=True)
    r.set_defaults(func=cmd_report)
    s = sub.add_parser("sample-psv")
    s.add_argument("--psv", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=300000)
    s.add_argument("--seed", type=int, default=269)
    s.add_argument("--procs", type=int, default=8)
    s.set_defaults(func=cmd_sample_psv)
    q = sub.add_parser("requantile")
    q.add_argument("--progress", required=True)
    q.add_argument("--ref", required=True)
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_requantile)
    d = sub.add_parser("dist")
    d.add_argument("--progress", required=True)
    d.add_argument("--ref", required=True)
    d.set_defaults(func=cmd_dist)
    a = ap.parse_args()
    a.func(a)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    raise SystemExit(main())
