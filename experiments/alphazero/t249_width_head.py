#!/usr/bin/env python3
"""Task 249: 取った ÷ 取られたの大駒の非対称は, FT の幅 (F512 の 512 / F204 の 256) と頭の形 (8-96 / 32-32) のどちらから来るか
(事前の書き付けは夜の日誌 (公開していない), 結果は reports/task249_internals.md)。

関所の試し (t249_internals.py probe, 4 節) と同じやり方で, FT を固定して頭だけを学び直し (同じ seed・同じ手順なので同じ頭になる),
駒の数を保つ 696,552 の変化 (t249_internals.py positions2) に通して, 取った得と取られた損の中央値の比を出す。

  python t249_width_head.py     # logs/task249_width_head.json

t249_internals.py と t248_piece_values.py は Task 247 の判定まで変えない (7.2 の凍らせた版) ので, ここでは読むだけ。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t248_piece_values as t248  # noqa: E402
import t249_internals as u  # noqa: E402

OUT = t248.DATA / "logs/task249_width_head.json"
FTS = ["task219_F512", "task205_F204"]
SHAPES = {"8-96": (8, 96), "32-32": (32, 32)}
SEEDS = (1, 2, 3)
KINDS = ["P", "L", "N", "S", "G", "B", "R"]


def clipped(p, f_stm, f_non):
    a_s, a_n, _, _, _ = u.activations(p, f_stm, f_non)
    return np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.uint8)


def train_head(X, target, h1, h2, seed, epochs=4):
    """t249_internals.probe と同じ頭と同じ手順。"""
    torch.manual_seed(seed)
    net = torch.nn.ModuleList([torch.nn.Linear(X.shape[1], h1), torch.nn.Linear(h1, h2), torch.nn.Linear(h2, 1)])

    def fwd(xb):
        h = torch.clamp(net[0](xb.float() / 127), 0, 1)
        return net[2](torch.clamp(net[1](h), 0, 1)).squeeze(1), h

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(target.astype(np.float32))
    for _ in range(epochs):
        perm = torch.randperm(u.N_TRAIN, generator=g)
        for s in range(0, u.N_TRAIN, 1024):
            idx = perm[s:s + 1024]
            logit, _ = fwd(Xt[idx])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yt[idx])
            opt.zero_grad(), loss.backward(), opt.step()
    return fwd


def cp_of(fwd, X, batch=65536):
    out = np.empty(len(X))
    with torch.no_grad():
        for s in range(0, len(X), batch):
            out[s:s + batch] = fwd(torch.from_numpy(X[s:s + batch]))[0].numpy() * 600.0
    return out


def ratios(e, M):
    v = u.gain(e, M)
    rec = {}
    for k in KINDS:
        cap = (M["op"] == "toother") & (M["kind"] == k) & ~M["own"]
        lost = (M["op"] == "toother") & (M["kind"] == k) & M["own"]
        rec[k] = {"capture": float(np.median(v[cap])), "lost": float(np.median(v[lost])),
                  "ratio": float(np.median(v[cap]) / np.median(v[lost]))}
    return rec


def main():
    torch.set_num_threads(6)
    pf_stm, pf_non = np.load(u.WORK2 / "probe_f_stm.npy"), np.load(u.WORK2 / "probe_f_non.npy")
    target = 1 / (1 + np.exp(-np.load(u.WORK2 / "probe_score.npy") / 600.0))
    vf_stm, vf_non, M = u.load2()
    rec = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for name in FTS:
        p = t248.load_net(name)
        X, XV = clipped(p, pf_stm, pf_non), clipped(p, vf_stm, vf_non)
        te = slice(u.N_TRAIN, u.N_TRAIN + u.N_TEST)
        for shape, (h1, h2) in SHAPES.items():
            for seed in SEEDS:
                t0 = time.time()
                fwd = train_head(X, target, h1, h2, seed)
                with torch.no_grad():
                    _, h = fwd(torch.from_numpy(X[te]))
                dead = int(((h > 0).float().mean(dim=0) == 0).sum())
                r = ratios(cp_of(fwd, XV), M)
                rec[f"{name}|{shape}|{seed}"] = {"dead_l1_test": dead, "kinds": r}
                OUT.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
                print(f"T249_WH {name} {shape} seed{seed} dead {dead} " + " ".join(
                    f"{k}={r[k]['ratio']:.2f}" for k in KINDS) + f" sec={time.time() - t0:.0f}", flush=True)
    print("T249_WH_DONE", flush=True)


if __name__ == "__main__":
    main()
