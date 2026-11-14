#!/usr/bin/env python3
"""Task 249: 最初の隠れ層のユニットが何に反応しているかを, 局面を見て仮説を立て, 盤面の関数で確かめる道具。

データは t249_internals.py neuron_dump の書き出し (work/task249/neurons_<モデル>.npz と _sfens.txt, 10 万局面)。
局面 0〜29,999 を開発用 (見て仮説を作る), 50,000〜99,999 を試験用 (最後に 1 回だけ) に分ける。

  python t249_neuron_eval.py show <ユニット> <top|bottom|zero|random> [件数]   # 開発用の局面を盤の図で出す
  python t249_neuron_eval.py stats <ユニット>                                  # ユニットの値の分布と, 評価値・手数との相関
  python t249_neuron_eval.py score <ユニット> <述語の .py> [--final]            # 述語 feature(board)->float の順位相関
述語のファイルは `def feature(board: cshogi.Board) -> float` を持つ。board は手番の側から見るとは限らない
(board.turn で手番が分かる)。値は開発用で測り, --final を付けたときだけ試験用でも測る。
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import cshogi
import numpy as np

DATA = Path(os.environ.get("BINBO_DATA", Path.home() / "binbo-shogi-data"))
MODEL = os.environ.get("T249_MODEL", "task219_F512")
WORK2 = DATA / "work/task249"
DEV, TEST = slice(0, 30_000), slice(50_000, 100_000)


def load():
    # T249_TARGET=ft なら FT のユニット (ft_cards で選んだ順の番号) の値, ft:_causal なら ft_cards_units の _causal の組
    tgt = os.environ.get("T249_TARGET", "")
    z = np.load(WORK2 / (f"ft_{MODEL}{tgt[3:]}.npz" if tgt.startswith("ft") else f"neurons_{MODEL}.npz"))
    sfens = (WORK2 / f"neurons_{MODEL}_sfens.txt").read_text().split("\n")[:-1]
    return z, sfens


def avgrank(x):
    """同じ値には平均の順位を付ける (03:30 に直した: 前は argsort の順で, 同じ値に別々の順位を付けていた)。"""
    x = np.asarray(x, dtype=float)
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def rankcorr(a, b):
    return float(np.corrcoef(avgrank(a), avgrank(b))[0, 1])


def rank_partial(a, b, c):
    """a と b の順位相関から, c (評価値) の順位で説明できる分を両方から除いた偏相関。"""
    ra, rb, rc = avgrank(a), avgrank(b), avgrank(c)
    res = lambda v: v - np.polyval(np.polyfit(rc, v, 1), rc)  # noqa: E731
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def core(sfen):
    return " ".join(sfen.split()[:3])  # 手数を除いた局面


def test_index(sfens):
    """試験用から, 開発用にも同じ局面がある行を除く (Codex の点検 03:27: 試験用の 2.7% が開発用と重なっていた)。"""
    dev = {core(s) for s in sfens[DEV]}
    return np.array([i for i in range(TEST.start, TEST.stop) if core(sfens[i]) not in dev])


def show(unit, which, n=8):
    z, sfens = load()
    pre = z["l1_pre"][DEV, unit]
    idx = np.arange(DEV.stop)
    rng = np.random.default_rng(unit)
    if which == "top":
        sel = idx[np.argsort(-pre)][:n]
    elif which == "bottom":
        sel = idx[np.argsort(pre)][:n]
    elif which == "zero":
        cand = idx[(pre <= 0) & (pre > -20)]
        sel = rng.choice(cand, min(n, len(cand)), replace=False)
    else:
        sel = rng.choice(idx, n, replace=False)
    for i in sel:
        b = cshogi.Board(sfens[i])
        print(f"--- pos {i}: unit{unit} pre={int(z['l1_pre'][i, unit])} clipped={int(z['l1'][i, unit])} "
              f"eval(手番側)={int(z['out_cp'][i])} 水匠5={int(z['score'][i])} 手数={int(z['ply'][i])} "
              f"手番={'先手' if b.turn == cshogi.BLACK else '後手'}")
        print(b.to_bod())


def stats(unit):
    z, _ = load()
    pre, cl = z["l1_pre"][DEV, unit], z["l1"][DEV, unit]
    print(f"unit{unit}: pre quantiles {np.percentile(pre, [1, 10, 50, 90, 99]).astype(int).tolist()}, "
          f"zero {np.mean(cl == 0):.2f}, sat127 {np.mean(cl == 127):.2f}")
    for k in ("out_cp", "score", "ply"):
        print(f"  rank corr with {k}: {rankcorr(pre, z[k][DEV]):+.3f}; with |{k}|: {rankcorr(pre, np.abs(z[k][DEV])):+.3f}")
    l1 = z["l1_pre"][DEV]
    print("  rank corr with other units: " + " ".join(f"u{j}={rankcorr(pre, l1[:, j]):+.2f}"
                                                     for j in range(l1.shape[1]) if j != unit))


def score(unit, path, final=False):
    spec = importlib.util.spec_from_file_location("pred", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    z, sfens = load()
    sets = [("dev", np.arange(DEV.start, DEV.stop))] + ([("test", test_index(sfens))] if final else [])
    for name, sl in sets:
        f = np.array([mod.feature(cshogi.Board(sfens[i])) for i in sl], dtype=float)
        pre = z["l1_pre"][sl, unit]
        ev = z["out_cp"][sl]
        # 偏相関: 述語とユニットの両方から, 評価値の順位で説明できる分を除く (述語が評価値の言い換えでないか)
        print(f"unit{unit} {name}: rank corr {rankcorr(f, pre):+.3f} (n={len(f)}), "
              f"partial vs eval {rank_partial(f, pre, ev):+.3f}, eval alone {rankcorr(ev, pre):+.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "show":
        show(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    elif cmd == "stats":
        stats(int(sys.argv[2]))
    elif cmd == "score":
        score(int(sys.argv[2]), sys.argv[3], "--final" in sys.argv)
    else:
        raise SystemExit(__doc__)
