#!/usr/bin/env python3
"""Task 249: 「後のモデルが前のモデルより何を分かるようになったか」の事例帳 (LLM が盤を読み, 述語で確かめる)。

関所の試しの 10 万局面 (t249_internals.py neuron_dump の sfen) で, 2 つのモデルと水匠5 本体の評価を出し,
局面ごとの「前 → 後で水匠5 にどれだけ近づいたか」(勝率空間の差の絶対値の減り) を点数にする。
局面 0〜29,999 を開発用, 50,000〜99,999 を試験用 (最後に 1 回だけ) に分ける。

  python t249_casebook.py dump <前のモデル> <後のモデル>        # work/task249/case_<前>_<後>.npz を作る
  python t249_casebook.py show <前> <後> <top|bottom|random> [件数] # 開発用の局面を盤の図で出す
  python t249_casebook.py score <前> <後> <述語の .py> [--final]   # 述語 feature(board)->float と点数の順位相関
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cshogi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t248_piece_values as t248  # noqa: E402
import t249_internals as u  # noqa: E402

DEV, TEST = slice(0, 30_000), slice(50_000, 100_000)


def path(a, b):
    return u.WORK2 / f"case_{a}_{b}.npz"


def dump(a, b, n=100_000):
    fs, fn = np.load(u.WORK2 / "probe_f_stm.npy")[:n], np.load(u.WORK2 / "probe_f_non.npy")[:n]
    ev = {k: t248.forward(t248.load_net(k), fs, fn) for k in (a, b, u.REF)}
    ref = u.wr(ev[u.REF])
    gain = np.abs(u.wr(ev[a]) - ref) - np.abs(u.wr(ev[b]) - ref)   # 正: 後のモデルの方が水匠5 に近い
    np.savez_compressed(path(a, b), before=ev[a], after=ev[b], ref=ev[u.REF], gain=gain)
    print(f"T249_CASE_DUMP {a} -> {b}: mean gain {gain.mean():+.4f}, share improved {np.mean(gain > 0):.3f}")


def load(a, b):
    z = np.load(path(a, b))
    sfens = (u.WORK2 / "neurons_task219_F512_sfens.txt").read_text().split("\n")[:-1]
    return z, sfens


from t249_neuron_eval import rankcorr, test_index  # noqa: E402  (同じ値に平均の順位, 試験用の重なりを除く)


def show(a, b, which, n=8):
    z, sfens = load(a, b)
    g = z["gain"][DEV]
    idx = np.arange(DEV.stop)
    sel = {"top": idx[np.argsort(-g)][:n], "bottom": idx[np.argsort(g)][:n]}.get(
        which, np.random.default_rng(0).choice(idx, n, replace=False))
    for i in sel:
        brd = cshogi.Board(sfens[i])
        print(f"--- pos {i}: gain={z['gain'][i]:+.3f} 前({a})={int(z['before'][i])} 後({b})={int(z['after'][i])} "
              f"水匠5={int(z['ref'][i])} (cp, 手番側) 手番={'先手' if brd.turn == cshogi.BLACK else '後手'}")
        print(brd.to_bod())


def score(a, b, pred, final=False):
    spec = importlib.util.spec_from_file_location("pred", pred)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    z, sfens = load(a, b)
    sets = [("dev", np.arange(DEV.start, DEV.stop))] + ([("test", test_index(sfens))] if final else [])
    for name, sl in sets:
        f = np.array([mod.feature(cshogi.Board(sfens[i])) for i in sl], dtype=float)
        g = z["gain"][sl]
        top = g >= np.percentile(g, 95)
        print(f"{a}->{b} {name}: rank corr with gain {rankcorr(f, g):+.3f}; "
              f"mean feature in top-5% gain {f[top].mean():+.3f} vs rest {f[~top].mean():+.3f} (n={len(f)})")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "dump":
        dump(sys.argv[2], sys.argv[3])
    elif cmd == "show":
        show(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 8)
    elif cmd == "score":
        score(sys.argv[2], sys.argv[3], sys.argv[4], "--final" in sys.argv)
    else:
        raise SystemExit(__doc__)
