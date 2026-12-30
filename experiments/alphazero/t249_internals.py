#!/usr/bin/env python3
"""Task 249 (寄り道の続き, 11/4 の夜): 評価関数の中を, Task 248 の局面と取り除きで見る。

Task 248 の局面と特徴 (work/task248) と整数の推論 (t248_piece_values.forward) を使う。
  python t249_internals.py asym <モデル...>   # 自分と相手の駒の非対称を, 経路 (手番側 / 相手側の accumulator) に分ける
結果は logs/task249_<名前>.json に足していく。記録は reports/task249_internals.md。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t248_piece_values as t248  # noqa: E402

LOGS = t248.DATA / "logs"
KINDS = ["P", "L", "N", "S", "G", "B", "R"]


def ablation_index():
    meta = json.loads((t248.WORK / "meta.json").read_text())
    root = {m[0]: i for i, m in enumerate(meta) if m[1] == -1}
    abl = [m for m in meta if m[1] != -1]
    return {"root": np.array(sorted(root.values())),
            "base": np.array([root[m[0]] for m in abl]), "abl": np.array([m[1] for m in abl]),
            "where": np.array([m[2] for m in abl]), "kind": np.array([m[3] for m in abl]),
            "own": np.array([m[4] for m in abl], dtype=bool),
            "dr": np.array([m[5] for m in abl]), "dc": np.array([m[6] for m in abl])}


def load_features():
    return np.load(t248.WORK / "f_stm.npy"), np.load(t248.WORK / "f_non.npy")


def save(name, key, rec):
    path = LOGS / f"task249_{name}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = rec
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))


def asym(names):
    """取り除きの効果を, 手番側の accumulator だけに入れた場合と相手側だけに入れた場合に分ける。

    自分の駒は, 手番側から見ると味方の特徴, 相手側から見ると敵の特徴。相手の駒はその逆。
    total は両方に入れた普通の取り除き (Task 248 と同じ)。
    """
    f_stm, f_non = load_features()
    A = ablation_index()
    sel = (A["where"] == "board") & np.isin(A["kind"], KINDS)
    b, a, kind, own = A["base"][sel], A["abl"][sel], A["kind"][sel], A["own"][sel]
    for name in names:
        t0 = time.time()
        p = t248.load_net(name)
        e = t248.forward(p, f_stm, f_non)
        e_stm = t248.forward(p, f_stm[a], f_non[b])  # 手番側だけが駒の消えた局面を見る
        e_non = t248.forward(p, f_stm[b], f_non[a])  # 相手側だけ
        sign = np.where(own, 1, -1)
        vals = {"total": sign * (e[b] - e[a]), "stm_path": sign * (e[b] - e_stm),
                "non_path": sign * (e[b] - e_non)}
        rec = {}
        for k in KINDS:
            for side, m_side in (("own", own), ("opp", ~own)):
                m = (kind == k) & m_side
                rec[f"{k}:{side}"] = {"n": int(m.sum()),
                                      **{f"{path}_median": float(np.median(v[m])) for path, v in vals.items()}}
            rec[f"{k}:ratio_opp_own"] = rec[f"{k}:opp"]["total_median"] / rec[f"{k}:own"]["total_median"]
        big = [np.log(rec[f"{k}:ratio_opp_own"]) for k in ("S", "G", "B", "R")]
        rec["big_ratio_geomean"] = float(np.exp(np.mean(big)))
        save("asym", name, rec)
        print(f"T249_ASYM {name} big_ratio={rec['big_ratio_geomean']:.3f} "
              + " ".join(f"{k}={rec[f'{k}:ratio_opp_own']:.2f}" for k in ("S", "G", "B", "R"))
              + f" sec={time.time() - t0:.0f}", flush=True)


WORK2 = t248.DATA / "work/task249"


def moves(sfen):
    """駒の数 38 を保つ変化の列: (sfen, 種類 (tohand / toother / handswap), 駒, 手番の側の駒か, 自玉からの差, 手番の向きの升)。

    tohand: 盤上の駒を, その持ち主の持ち駒にする (成駒は戻す)。toother: 盤上の駒を相手の持ち駒にする (取られた形)。
    handswap: 持ち駒 1 枚を相手の持ち駒にする。どれも玉以外の駒は 38 枚のまま。
    """
    grid, turn, counts = t248.parse_sfen(sfen)
    own_upper = turn == "b"
    for r in range(9):
        for c in range(9):
            if grid[r][c] == ("K" if own_upper else "k"):
                kr, kc = r, c
    out = []
    for r in range(9):
        for c in range(9):
            tok = grid[r][c]
            if tok is None or tok.upper() == "K":
                continue
            upper = tok[-1].isupper()
            own = upper == own_upper
            rel = (r - kr, c - kc) if own_upper else (kr - r, kc - c)
            sq = (r, c) if own_upper else (8 - r, 8 - c)
            base = tok[-1]
            for op, to_upper in (("tohand", upper), ("toother", not upper)):
                g2 = [row[:] for row in grid]
                g2[r][c] = None
                c2 = dict(counts)
                h = base.upper() if to_upper else base.lower()
                c2[h] = c2.get(h, 0) + 1
                out.append((t248.make_sfen(g2, turn, c2), op, tok.upper(), own, rel, sq))
    for ch, n in counts.items():
        if n:
            c2 = dict(counts)
            c2[ch] = n - 1
            other = ch.lower() if ch.isupper() else ch.upper()
            c2[other] = c2.get(other, 0) + 1
            out.append((t248.make_sfen(grid, turn, c2), "handswap", ch.upper(), ch.isupper() == own_upper,
                        (99, 99), (99, 99)))
    return out


def positions2():
    """Task 248 と同じ 1 万局面に, 駒の数を保つ変化をかけた局面と特徴を作る。"""
    WORK2.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = t248.load_positions()
    fs, fn, meta = [], [], []
    skipped = 0
    for pi, s in enumerate(base):
        st, nt = t248.features(s)
        fs.append(st), fn.append(nt)
        root = len(fs) - 1
        meta.append((pi, root, -1, "", "", 0, 0, 0, 0, 0))
        for s2, op, kind, own, rel, sq in moves(s):
            if not t248.quiet(s2):
                skipped += 1
                continue
            st, nt = t248.features(s2)
            assert st[-1] != t248.PAD and nt[-1] != t248.PAD  # 38 個そろっている
            fs.append(st), fn.append(nt)
            meta.append((pi, root, len(fs) - 1, op, kind, int(own), *rel, *sq))
    np.save(WORK2 / "f_stm.npy", np.array(fs, dtype=np.int32))
    np.save(WORK2 / "f_non.npy", np.array(fn, dtype=np.int32))
    (WORK2 / "meta.json").write_text(json.dumps(meta))
    print(f"T249_POSITIONS2 base={len(base)} boards={len(fs)} skipped_check={skipped} sec={time.time() - t0:.0f}")


def load2():
    f_stm, f_non = np.load(WORK2 / "f_stm.npy"), np.load(WORK2 / "f_non.npy")
    meta = [m for m in json.loads((WORK2 / "meta.json").read_text()) if m[2] != -1]
    cols = list(zip(*meta))
    M = {"pos": np.array(cols[0]), "base": np.array(cols[1]), "var": np.array(cols[2]), "op": np.array(cols[3]),
         "kind": np.array(cols[4]), "own": np.array(cols[5], dtype=bool), "dr": np.array(cols[6]),
         "dc": np.array(cols[7]), "r": np.array(cols[8]), "c": np.array(cols[9])}
    return f_stm, f_non, M


def gauge_net(p, cval):
    """全部の特徴の重みに c を足し, バイアスから 38c を引く (合法な局面の評価は変わらない)。"""
    fd = len(p["ft_bias"])
    q = dict(p)
    q["ft_w"] = (p["ft_w"].astype(np.int32).reshape(-1, fd) + cval).ravel()
    q["ft_bias"] = p["ft_bias"].astype(np.int32) - 38 * cval
    return q


def gain(e, M):
    """手番の側から見た変化の値。自分の駒を動かす変化は 元 − 後 (失う値), 相手の駒は 後 − 元 (得る値)。"""
    d = e[M["var"]] - e[M["base"]]
    return np.where(M["own"], -d, d)


def gauge():
    f_stm, f_non, M = load2()
    p = t248.load_net("task219_F512")
    vals = [gain(t248.forward(q, f_stm, f_non), M) for q in (p, gauge_net(p, -8), gauge_net(p, 8))]
    same = [int((vals[0] == v).sum()) for v in vals[1:]]
    print(f"T249_GAUGE F512 values identical under c=-8: {same[0]}/{len(vals[0])}, c=+8: {same[1]}/{len(vals[0])}")
    return 0 if all(s == len(vals[0]) for s in same) else 1


def swap(names):
    """取った (相手の駒 → 自分の持ち駒), 取られた (自分の駒 → 相手の持ち駒), その場所の値 (自分の駒 → 自分の持ち駒)。"""
    f_stm, f_non, M = load2()
    for name in names:
        t0 = time.time()
        v = gain(t248.forward(t248.load_net(name), f_stm, f_non), M).astype(float)
        rec = {}
        for op in ("toother", "tohand", "handswap"):
            for k in sorted(set(M["kind"][M["op"] == op])):
                for side, ms in (("own", M["own"]), ("opp", ~M["own"])):
                    m = (M["op"] == op) & (M["kind"] == k) & ms
                    if m.sum() >= 30:
                        rec[f"{op}:{k}:{side}"] = {"n": int(m.sum()), "median": float(np.median(v[m])),
                                                   "mean": float(v[m].mean())}
        save("swap", name, rec)
        cap = {k: rec.get(f"toother:{k}:opp", {}).get("median") for k in KINDS}
        lost = {k: rec.get(f"toother:{k}:own", {}).get("median") for k in KINDS}
        print(f"T249_SWAP {name} capture " + " ".join(f"{k}={cap[k]:.0f}" for k in KINDS)
              + " | lost " + " ".join(f"{k}={lost[k]:.0f}" for k in KINDS) + f" sec={time.time() - t0:.0f}", flush=True)


def activations(p, f_stm, f_non, batch=1024):
    """t248.forward と同じ整数の計算で, 途中の値も返す (FT の 2 つの半分 (クリップ前), L1, L2, 出力)。"""
    fd = len(p["ft_bias"])
    ftw = np.vstack([p["ft_w"].astype(np.int32).reshape(t248.yn.KIN, fd), np.zeros((1, fd), np.int32)])
    ftb = p["ft_bias"].astype(np.int32)
    w0, b0 = p["_w0"].astype(np.float64), p["_b0"]
    w1, b1 = p["_w1"].astype(np.float64), p["_b1"]
    w2, b2 = p["_w2"].astype(np.float64), p["_b2"]
    h1n = int(np.count_nonzero(np.abs(p["_w1"]).sum(axis=0)))  # 8-96 は L1 を 32 まで 0 で埋めている
    acc_s, acc_n, l1, l2, out = [], [], [], [], []
    for s in range(0, len(f_stm), batch):
        a_s = ftw[f_stm[s:s + batch]].sum(axis=1) + ftb
        a_n = ftw[f_non[s:s + batch]].sum(axis=1) + ftb
        x = np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.float64)
        o0 = np.rint(x @ w0.T).astype(np.int64) + b0
        x1 = np.clip(o0 >> 6, 0, 127)
        x1p = np.pad(x1, ((0, 0), (0, w1.shape[1] - x1.shape[1]))).astype(np.float64)
        o1 = np.rint(x1p @ w1.T).astype(np.int64) + b1
        x2 = np.clip(o1 >> 6, 0, 127)
        x2p = np.pad(x2, ((0, 0), (0, w2.shape[1] - x2.shape[1]))).astype(np.float64)
        o2 = np.rint(x2p @ w2.T).astype(np.int64)[:, 0] + b2[0]
        acc_s.append(a_s), acc_n.append(a_n), l1.append(x1[:, :h1n]), l2.append(x2), out.append(o2)
    return (np.concatenate(acc_s), np.concatenate(acc_n), np.concatenate(l1), np.concatenate(l2),
            np.concatenate(out))


def units(names):
    """1 万の元の局面で, 層ごとの死んだ (いつも 0) と張り付いた (いつも 127) ユニットを数える。"""
    f_stm, f_non = load_features()
    roots = ablation_index()["root"]
    for name in names:
        a_s, a_n, l1, l2, _ = activations(t248.load_net(name), f_stm[roots], f_non[roots])
        rec = {}
        for layer, x in (("ft_stm", a_s), ("ft_non", a_n), ("l1", l1), ("l2", l2)):
            zero, sat = (x <= 0).mean(axis=0), (x >= 127).mean(axis=0)
            rec[layer] = {"units": int(x.shape[1]), "dead": int((zero == 1).sum()),
                          "always_sat": int((sat == 1).sum()), "mean_zero": float(zero.mean()),
                          "mean_sat": float(sat.mean()), "near_dead_99": int((zero >= 0.99).sum()),
                          "per_unit_zero": [round(float(z), 4) for z in zero] if layer == "l1" else None}
        save("units", name, rec)
        print(f"T249_UNITS {name} " + " ".join(
            f"{k}: dead {v['dead']}/{v['units']} (≥99% 0: {v['near_dead_99']}) zero {v['mean_zero']:.2f} sat {v['mean_sat']:.3f}"
            for k, v in rec.items()), flush=True)


PROBE_ROWS = (30_000_000, 30_700_000)
N_TRAIN, N_TEST = 400_000, 100_000
HEADS = {"7-96": (7, 96), "8-96": (8, 96), "16-96": (16, 96), "32-32": (32, 32)}


def probe_data():
    """関所の試しのデータ: チャンク 20 の行 3,000 万〜 (王手なし, 水匠5 の評価値の絶対値 3,000 未満) の最初の 50 万。"""
    import cshogi
    raw = np.memmap(t248.CHUNK, dtype=cshogi.PackedSfenValue, mode="r")
    b = cshogi.Board()
    fs, fn, score = [], [], []
    t0 = time.time()
    for i in range(*PROBE_ROWS):
        sc = int(raw[i]["score"])
        if abs(sc) >= 3000:
            continue
        b.set_psfen(raw[i]["sfen"])
        if b.is_check():
            continue
        st, nt = t248.ym.yane_active(b)
        fs.append(sorted(st)), fn.append(sorted(nt)), score.append(sc)
        if len(score) == N_TRAIN + N_TEST:
            break
    assert len(score) == N_TRAIN + N_TEST, len(score)
    WORK2.mkdir(parents=True, exist_ok=True)
    np.save(WORK2 / "probe_f_stm.npy", np.array(fs, dtype=np.int32))
    np.save(WORK2 / "probe_f_non.npy", np.array(fn, dtype=np.int32))
    np.save(WORK2 / "probe_score.npy", np.array(score, dtype=np.int32))
    print(f"T249_PROBE_DATA n={len(score)} last_row={i} sec={time.time() - t0:.0f}")


def probe(names, seeds=(1, 2, 3), epochs=4):
    """FT を固定して頭だけを学習し直し, 試験の損失 (勝率空間の BCE) を比べる。"""
    import torch
    torch.set_num_threads(6)
    f_stm, f_non = np.load(WORK2 / "probe_f_stm.npy"), np.load(WORK2 / "probe_f_non.npy")
    target = 1 / (1 + np.exp(-np.load(WORK2 / "probe_score.npy") / 600.0))
    tr, te = slice(0, N_TRAIN), slice(N_TRAIN, N_TRAIN + N_TEST)

    def bce(prob, y):
        prob = np.clip(prob, 1e-7, 1 - 1e-7)
        return float(-(y * np.log(prob) + (1 - y) * np.log(1 - prob)).mean())

    for name in names:
        t0 = time.time()
        p = t248.load_net(name)
        a_s, a_n, l1, _, out = activations(p, f_stm, f_non)
        X = np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.uint8)
        own_cp = np.sign(out) * (np.abs(out) // t248.y2b.FV_SCALE)
        rec = {"own_test_loss": bce(1 / (1 + np.exp(-own_cp[te] / 600.0)), target[te]),
               "own_l1_dead_test": int(((l1[te] > 0).mean(axis=0) == 0).sum())}
        Xt = torch.from_numpy(X)
        yt = torch.from_numpy(target.astype(np.float32))
        for head, (h1, h2) in HEADS.items():
            losses, dead = [], []
            for seed in seeds:
                torch.manual_seed(seed)
                net = torch.nn.ModuleList([torch.nn.Linear(X.shape[1], h1), torch.nn.Linear(h1, h2),
                                           torch.nn.Linear(h2, 1)])

                def fwd(xb):
                    h = torch.clamp(net[0](xb.float() / 127), 0, 1)
                    return net[2](torch.clamp(net[1](h), 0, 1)).squeeze(1), h

                opt = torch.optim.Adam(net.parameters(), lr=1e-3)
                g = torch.Generator().manual_seed(seed)
                for _ in range(epochs):
                    perm = torch.randperm(N_TRAIN, generator=g)
                    for s in range(0, N_TRAIN, 1024):
                        idx = perm[s:s + 1024]
                        logit, _ = fwd(Xt[idx])
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yt[idx])
                        opt.zero_grad(), loss.backward(), opt.step()
                with torch.no_grad():
                    logit, h = fwd(Xt[te])
                    losses.append(bce(torch.sigmoid(logit).numpy(), target[te]))
                    dead.append(int(((h > 0).float().mean(dim=0) == 0).sum()))
            rec[head] = {"test_loss": losses, "mean": float(np.mean(losses)), "sd": float(np.std(losses, ddof=1)),
                         "dead_l1": dead}
            print(f"T249_PROBE {name} {head} loss {np.mean(losses):.6f} ± {np.std(losses, ddof=1):.6f} "
                  f"dead {dead}", flush=True)
        save("probe", name, rec)
        print(f"T249_PROBE {name} own {rec['own_test_loss']:.6f} sec={time.time() - t0:.0f}", flush=True)


def deadunits(name="task219_F512", seeds=(1, 2, 3), epochs=4):
    """死ぬユニットの模型 (日誌 02:42 の事前の書き付け): FT を固定して 8-96 の頭を 4 通りの手当てで学び直す。"""
    import torch
    torch.set_num_threads(6)
    f_stm, f_non = np.load(WORK2 / "probe_f_stm.npy"), np.load(WORK2 / "probe_f_non.npy")
    target = 1 / (1 + np.exp(-np.load(WORK2 / "probe_score.npy") / 600.0))
    te = slice(N_TRAIN, N_TRAIN + N_TEST)
    p = t248.load_net(name)
    a_s, a_n, _, _, _ = activations(p, f_stm, f_non)
    Xt = torch.from_numpy(np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.uint8))
    del a_s, a_n
    yt = torch.from_numpy(target.astype(np.float32))
    variants = {"base": dict(lr=1e-3), "lr3e-4": dict(lr=3e-4), "bias+0.5": dict(lr=1e-3, bias=0.5),
                "redo": dict(lr=1e-3, redo=200)}
    rec = {}
    for vname, cfg in variants.items():
        losses, dead, revived = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            net = torch.nn.ModuleList([torch.nn.Linear(Xt.shape[1], 8), torch.nn.Linear(8, 96), torch.nn.Linear(96, 1)])
            if "bias" in cfg:
                torch.nn.init.constant_(net[0].bias, cfg["bias"])
            fresh = torch.nn.Linear(Xt.shape[1], 8)

            def fwd(xb):
                h = torch.clamp(net[0](xb.float() / 127), 0, 1)
                return net[2](torch.clamp(net[1](h), 0, 1)).squeeze(1), h

            opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
            g = torch.Generator().manual_seed(seed)
            step, nrev = 0, 0
            for _ in range(epochs):
                perm = torch.randperm(N_TRAIN, generator=g)
                for s in range(0, N_TRAIN, 1024):
                    logit, h = fwd(Xt[perm[s:s + 1024]])
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yt[perm[s:s + 1024]])
                    opt.zero_grad(), loss.backward(), opt.step()
                    step += 1
                    if cfg.get("redo") and step % cfg["redo"] == 0:
                        dead_now = ((h > 0).float().mean(dim=0) == 0).nonzero().flatten()
                        if len(dead_now):
                            with torch.no_grad():
                                fresh.reset_parameters()
                                net[0].weight[dead_now] = fresh.weight[dead_now]
                                net[0].bias[dead_now] = fresh.bias[dead_now]
                                net[1].weight[:, dead_now] = 0
                            for prm in (net[0].weight, net[0].bias, net[1].weight):  # Adam の記憶も消す
                                st = opt.state.get(prm)
                                if st:
                                    st["exp_avg"].zero_(), st["exp_avg_sq"].zero_()
                            nrev += len(dead_now)
            with torch.no_grad():
                logit, h = fwd(Xt[te])
                prob = np.clip(torch.sigmoid(logit).numpy(), 1e-7, 1 - 1e-7)
                y = target[te]
                losses.append(float(-(y * np.log(prob) + (1 - y) * np.log(1 - prob)).mean()))
                dead.append(int(((h > 0).float().mean(dim=0) == 0).sum()))
                revived.append(nrev)
        rec[vname] = {"test_loss": losses, "mean": float(np.mean(losses)), "sd": float(np.std(losses, ddof=1)),
                      "dead_end": dead, "revived": revived}
        print(f"T249_DEAD {vname} loss {np.mean(losses):.6f} ± {np.std(losses, ddof=1):.6f} dead {dead} "
              f"revived {revived}", flush=True)
    save("deadunits", name, rec)


def buckets(name="task219_F512", seeds=(1, 2, 3), epochs=4):
    """段階で頭を分ける模型 (日誌 02:45 の事前の書き付け): 持ち駒の枚数の 4 分位で 4 つの 8-96 の頭を学ぶ。"""
    import torch
    torch.set_num_threads(6)
    f_stm, f_non = np.load(WORK2 / "probe_f_stm.npy"), np.load(WORK2 / "probe_f_non.npy")
    target = 1 / (1 + np.exp(-np.load(WORK2 / "probe_score.npy") / 600.0))
    # 持ち駒の特徴は FE_END ごとの 90 未満 (やねうら王の HalfKP の並び), 埋め草 (PAD) は数えない
    real = f_stm != t248.PAD
    hand = ((f_stm % t248.ym.FE_END < 90) & real).sum(axis=1)
    edges = np.percentile(hand[:N_TRAIN], [25, 50, 75])
    bucket = np.searchsorted(edges, hand, side="right")
    p = t248.load_net(name)
    a_s, a_n, _, _, _ = activations(p, f_stm, f_non)
    Xt = torch.from_numpy(np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.uint8))
    del a_s, a_n
    yt = torch.from_numpy(target.astype(np.float32))
    tr_idx, te_idx = np.arange(N_TRAIN), np.arange(N_TRAIN, N_TRAIN + N_TEST)

    def train_head(h1, h2, idx, seed):
        torch.manual_seed(seed)
        net = torch.nn.ModuleList([torch.nn.Linear(Xt.shape[1], h1), torch.nn.Linear(h1, h2), torch.nn.Linear(h2, 1)])
        torch.nn.init.constant_(net[0].bias, 0.5)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(seed)
        idx_t = torch.from_numpy(idx)
        for _ in range(epochs):
            perm = idx_t[torch.randperm(len(idx), generator=g)]
            for s in range(0, len(perm), 1024):
                b = perm[s:s + 1024]
                h = torch.clamp(net[0](Xt[b].float() / 127), 0, 1)
                logit = net[2](torch.clamp(net[1](h), 0, 1)).squeeze(1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yt[b])
                opt.zero_grad(), loss.backward(), opt.step()
        return net

    def predict(net, idx):
        with torch.no_grad():
            b = torch.from_numpy(idx)
            h = torch.clamp(net[0](Xt[b].float() / 127), 0, 1)
            return torch.sigmoid(net[2](torch.clamp(net[1](h), 0, 1)).squeeze(1)).numpy()

    def bce(prob, y):
        prob = np.clip(prob, 1e-7, 1 - 1e-7)
        return float(-(y * np.log(prob) + (1 - y) * np.log(1 - prob)).mean())

    rec = {"edges": edges.tolist(), "bucket_share_test": np.bincount(bucket[te_idx], minlength=4).tolist()}
    for vname in ("bucketed_8-96", "single_32-32"):
        losses = []
        for seed in seeds:
            prob = np.empty(N_TEST)
            if vname == "bucketed_8-96":
                for k in range(4):
                    net = train_head(8, 96, tr_idx[bucket[tr_idx] == k], seed)
                    m = bucket[te_idx] == k
                    prob[m] = predict(net, te_idx[m])
            else:
                prob[:] = predict(train_head(32, 32, tr_idx, seed), te_idx)
            losses.append(bce(prob, target[te_idx]))
        rec[vname] = {"test_loss": losses, "mean": float(np.mean(losses)), "sd": float(np.std(losses, ddof=1))}
        print(f"T249_BUCKET {vname} loss {np.mean(losses):.6f} ± {np.std(losses, ddof=1):.6f} {[round(x, 6) for x in losses]}",
              flush=True)
    save("buckets", name, rec)


FT_PIECES = [("歩", 90), ("香", 252), ("桂", 414), ("銀", 576), ("金・成駒", 738), ("角", 900), ("馬", 1062),
             ("飛", 1224), ("竜", 1386)]


def ft_cards(name="task219_F512", top=12, n=100_000, units=None, tag=""):
    """FT (最初の線形の層) のユニットの「札」: 重みそのものを駒と升の表にして書き出す (LLM に読ませる)。

    重みは「自玉の升 × 駒 × 升」ごとの整数。1 つのユニットの値 (クリップ前) は, 局面にある駒の重みの和 + バイアス。
    出力への効き (L1 への重みの大きさ × 1 万局面での値の SD) の大きい順に top 個を選ぶ。
    """
    p = t248.load_net(name)
    fd = len(p["ft_bias"])
    W = p["ft_w"].astype(np.int32).reshape(t248.yn.KIN, fd)
    f_stm, f_non = load_features()
    roots = ablation_index()["root"]
    a_s, a_n, _, _, _ = activations(p, f_stm[roots], f_non[roots])
    w0 = np.abs(p["_w0"].astype(np.float64))
    imp = (np.clip(a_s, 0, 127).std(axis=0) * np.linalg.norm(w0[:, :fd], axis=0)
           + np.clip(a_n, 0, 127).std(axis=0) * np.linalg.norm(w0[:, fd:], axis=0))
    units = [int(j) for j in np.argsort(-imp)[:top]] if units is None else list(units)
    # 自玉の升の多いもの (手番の側から見た升, 1 万局面)
    ksq = (np.array([f[0] for f in f_stm[roots]]) // t248.ym.FE_END)
    common_k = [int(k) for k in np.bincount(ksq, minlength=81).argsort()[::-1][:2]]

    def sqname(sq):
        return f"{sq // 9 + 1}{'一二三四五六七八九'[sq % 9]}"

    def grid(k, base, j):
        v = W[t248.ym.FE_END * k + base + np.arange(81), j]
        rows = ["      9    8    7    6    5    4    3    2    1"]
        for r in range(9):
            rows.append(f"  {'一二三四五六七八九'[r]} " + " ".join(f"{int(v[(8 - c) * 9 + r]):4d}" for c in range(9)))
        return "\n".join(rows)

    out = WORK2 / f"ft_cards_{name}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    for rank, j in enumerate(units):
        x = a_s[:, j]
        lines = [f"# FT unit {j} of {name} (出力への効きの順位 {rank + 1})",
                 f"バイアス {int(p['ft_bias'][j])}; 1 万局面での値 (手番の側, クリップ前): 0 以下 {np.mean(x <= 0):.2f}, "
                 f"127 以上 {np.mean(x >= 127):.2f}, 中央値 {int(np.median(x))}",
                 "表の数字は, 自玉がその升にいるとき, その駒がその升にあると値に足される重み (手番の側を先手の向き, 上が相手の陣)。"]
        flat = W[:, j]
        for label, order in (("いちばん大きく足す特徴", np.argsort(-flat)[:8]), ("いちばん大きく引く特徴", np.argsort(flat)[:8])):
            lines.append(f"## {label} (自玉の升, 駒, 升, 重み)")
            for idx in order:
                k, rest = divmod(int(idx), t248.ym.FE_END)
                desc = f"持ち駒 (並びの番号 {rest})" if rest < 90 else None
                if desc is None:
                    for nm, b in FT_PIECES:
                        for side, off in (("自分の", 0), ("相手の", 81)):
                            if b + off <= rest < b + off + 81:
                                desc = f"{side}{nm} {sqname(rest - b - off)}"
                lines.append(f"  自玉 {sqname(k)}: {desc}: {int(flat[idx])}")
        for k in common_k:
            var = []
            for nm, b in FT_PIECES:
                for side, off in (("自分の", 0), ("相手の", 81)):
                    var.append((float(W[t248.ym.FE_END * k + b + off + np.arange(81), j].std()), side + nm, b + off))
            lines.append(f"## 自玉が {sqname(k)} のとき, 重みの散らばりの大きい駒 4 つの表")
            for _, lab, base in sorted(var, reverse=True)[:4]:
                lines.append(f"### {lab}")
                lines.append(grid(k, base, j))
        (out / f"unit{rank:02d}_ft{j}.txt").write_text("\n".join(lines) + "\n")
    # 10 万局面での値 (読み解きの道具 t249_neuron_eval.py で T249_TARGET=ft にして使う)
    pf_stm, pf_non = np.load(WORK2 / "probe_f_stm.npy")[:n], np.load(WORK2 / "probe_f_non.npy")[:n]
    ps, _, _, _, out_raw = activations(p, pf_stm, pf_non)
    z = np.load(WORK2 / f"neurons_{name}.npz")
    np.savez_compressed(WORK2 / f"ft_{name}{tag}.npz", l1_pre=ps[:, units], l1=np.clip(ps[:, units], 0, 127),
                        out_cp=z["out_cp"], score=z["score"], ply=z["ply"], units=np.array(units))
    print(f"T249_FT_CARDS {name} units (by importance) {units}; common own-king squares {[sqname(k) for k in common_k]}")


def ft_ablate(name="task219_F512", top=12):
    """FT のユニットを 1 つずつ平均に置き換え (両視点), 試験の 10 万局面での水匠5 の depth 9 への BCE の悪化を測る。

    ft_cards の「値の散らばり × 重み」の順位は, 値が大きく動く段階のユニットを上に出しやすい。こちらは当てはまりへの効き。
    """
    f_stm = np.load(WORK2 / "probe_f_stm.npy")[N_TRAIN:]
    f_non = np.load(WORK2 / "probe_f_non.npy")[N_TRAIN:]
    y = wr(np.load(WORK2 / "probe_score.npy")[N_TRAIN:])
    p = t248.load_net(name)
    fd = len(p["ft_bias"])
    a_s, a_n, _, _, _ = activations(p, f_stm, f_non)
    X = np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.float64)
    del a_s, a_n
    w0, b0 = p["_w0"].astype(np.float64), p["_b0"]
    w1, b1 = p["_w1"].astype(np.float64), p["_b1"]
    w2, b2 = p["_w2"].astype(np.float64), p["_b2"]
    fv = p.get("_fv", t248.y2b.FV_SCALE)
    pre0 = X @ w0.T

    def head(pre):
        x1 = np.clip((np.rint(pre).astype(np.int64) + b0) >> 6, 0, 127)
        x1 = np.pad(x1, ((0, 0), (0, w1.shape[1] - x1.shape[1]))).astype(np.float64)
        x2 = np.clip((np.rint(x1 @ w1.T).astype(np.int64) + b1) >> 6, 0, 127)
        x2 = np.pad(x2, ((0, 0), (0, w2.shape[1] - x2.shape[1]))).astype(np.float64)
        o2 = np.rint(x2 @ w2.T).astype(np.int64)[:, 0] + b2[0]
        return np.sign(o2) * (np.abs(o2) // fv)

    def bce(cp):
        q = np.clip(wr(cp), 1e-7, 1 - 1e-7)
        return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())

    base_cp = head(pre0)
    base = bce(base_cp)
    mean = X.mean(axis=0)
    rows = []
    for j in range(fd):
        d = np.zeros_like(pre0)
        for c in (j, j + fd):  # 同じユニットの 2 つの視点
            d += np.outer(mean[c] - X[:, c], w0[:, c])
        cp = head(pre0 + d)
        rows.append((bce(cp) - base, float(np.sqrt(np.mean((cp - base_cp) ** 2))), j))
    rows.sort(reverse=True)
    rec = {"base_bce": base, "top": [{"unit": j, "d_bce": dl, "rms_cp": rc} for dl, rc, j in rows[:top]],
           "all_d_bce": {str(j): dl for dl, _, j in rows}}
    save("ft_ablate", name, rec)
    print(f"T249_FT_ABLATE {name} base_bce {base:.6f}; top units by d_bce: "
          + ", ".join(f"{j} (+{dl:.5f}, rms {rc:.0f}cp)" for dl, rc, j in rows[:top]))
    print(f"T249_FT_ABLATE units with |d_bce| < 1e-5: {sum(1 for dl, _, _ in rows if abs(dl) < 1e-5)} / {fd}, "
          f"negative d_bce: {sum(1 for dl, _, _ in rows if dl < 0)}, min {min(dl for dl, _, _ in rows):+.2e}")


def scale_match(names):
    """7.3 の再現: 関所の試しの試験の 10 万局面で, モデルの評価値に倍率 a を掛けて水匠5 本体との勝率空間の差を最小にする。

    a は 0.30〜1.30 を 0.005 刻み。全局面で合わせた値と, 前半 5 万で a を決めて後半 5 万で測った値の両方を出す。
    """
    f_stm = np.load(WORK2 / "probe_f_stm.npy")[N_TRAIN:]
    f_non = np.load(WORK2 / "probe_f_non.npy")[N_TRAIN:]
    ref = wr(t248.forward(t248.load_net(REF), f_stm, f_non))
    scales = np.linspace(0.30, 1.30, 201)
    half = len(ref) // 2
    for name in names:
        e = t248.forward(t248.load_net(name), f_stm, f_non).astype(float)
        m_all = np.array([np.mean((wr(e * a) - ref) ** 2) for a in scales])
        m_first = np.array([np.mean((wr(e[:half] * a) - ref[:half]) ** 2) for a in scales])
        a_first = scales[int(np.argmin(m_first))]
        rec = {"raw_msd": float(np.mean((wr(e) - ref) ** 2)), "matched_msd": float(m_all.min()),
               "best_scale": float(scales[int(np.argmin(m_all))]),
               "matched_msd_split": float(np.mean((wr(e[half:] * a_first) - ref[half:]) ** 2)),
               "median_abs_cp": float(np.median(np.abs(e)))}
        save("scalematch", name, rec)
        print(f"T249_SCALE {name} raw {rec['raw_msd']*1e3:.3f} matched {rec['matched_msd']*1e3:.3f} "
              f"split {rec['matched_msd_split']*1e3:.3f} a {rec['best_scale']:.3f} |cp| {rec['median_abs_cp']:.0f}",
              flush=True)


def neuron_dump(name="task219_F512", n=100_000):
    """関所の試しのデータの最初の n 局面について, 局面 (sfen) と中の値を書き出す (ユニットの読み解き用)。"""
    import cshogi
    raw = np.memmap(t248.CHUNK, dtype=cshogi.PackedSfenValue, mode="r")
    b = cshogi.Board()
    sfens, ply = [], []
    for i in range(*PROBE_ROWS):
        if abs(int(raw[i]["score"])) >= 3000:
            continue
        b.set_psfen(raw[i]["sfen"])
        if b.is_check():
            continue
        sfens.append(b.sfen()), ply.append(int(raw[i]["gamePly"]))
        if len(sfens) == n:
            break
    f_stm, f_non = np.load(WORK2 / "probe_f_stm.npy")[:n], np.load(WORK2 / "probe_f_non.npy")[:n]
    p = t248.load_net(name)
    a_s, a_n, l1, l2, out = activations(p, f_stm, f_non)
    x = np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.float64)
    pre1 = (np.rint(x @ p["_w0"].astype(np.float64).T).astype(np.int64) + p["_b0"])[:, :l1.shape[1]] >> 6
    np.savez_compressed(WORK2 / f"neurons_{name}.npz", l1=l1, l1_pre=pre1, l2=l2,
                        out_cp=np.sign(out) * (np.abs(out) // t248.y2b.FV_SCALE),
                        score=np.load(WORK2 / "probe_score.npy")[:n], ply=np.array(ply))
    (WORK2 / f"neurons_{name}_sfens.txt").write_text("\n".join(sfens) + "\n")
    print(f"T249_NEURON_DUMP {name} n={n} l1_units={l1.shape[1]}")


PLACE_KINDS = ["P", "L", "N", "S", "G", "B", "R"]


def placement(names, min_n=30):
    """その場所の値: 自分の盤上の駒を自分の持ち駒に戻すと, 評価がどれだけ下がるか (元 − 後)。

    升ごと (手番の側を先手の向きにそろえた盤) と玉からの位置ごとに平均し, 駒の種類だけで説明できる分に対して
    升 (または玉からの位置) がどれだけ説明を足すか (分散の割合) を出す。
    """
    f_stm, f_non, M = load2()
    sel = (M["op"] == "tohand") & M["own"] & np.isin(M["kind"], PLACE_KINDS)
    kind, r, c, dr, dc = M["kind"][sel], M["r"][sel], M["c"][sel], M["dr"][sel], M["dc"][sel]
    for name in names:
        e = t248.forward(t248.load_net(name), f_stm, f_non)
        v = (e[M["base"]] - e[M["var"]])[sel].astype(float)
        rec = {}
        tot = v.var()
        kind_mean = {k: v[kind == k].mean() for k in PLACE_KINDS}
        res_kind = v - np.array([kind_mean[k] for k in kind])
        for label, keys in (("square", r * 9 + c), ("king_rel", (dr + 9) * 19 + (dc + 9))):
            cell = kind.astype(object) + ":" + keys.astype(str)
            u, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
            means = np.bincount(inv, weights=v) / cnt
            fit = np.where(cnt[inv] >= min_n, means[inv], np.array([kind_mean[k] for k in kind]))
            rec[f"r2_kind"] = float(1 - res_kind.var() / tot)
            rec[f"r2_kind_{label}"] = float(1 - (v - fit).var() / tot)
        for k in PLACE_KINDS:
            m = kind == k
            sq = r[m] * 9 + c[m]
            cnt = np.bincount(sq, minlength=81)
            mean = np.bincount(sq, weights=v[m], minlength=81) / np.maximum(cnt, 1)
            ok = cnt >= min_n
            rec[f"{k}:median"] = float(np.median(v[m]))
            rec[f"{k}:square_sd"] = float(np.sqrt(np.average((mean[ok] - np.average(mean[ok], weights=cnt[ok])) ** 2,
                                                             weights=cnt[ok])))
            rec[f"{k}:map"] = [round(float(x), 1) if o else None for x, o in zip(mean, ok)]
        save("placement", name, rec)
        print(f"T249_PLACE {name} r2 kind {rec['r2_kind']:.3f} +square {rec['r2_kind_square']:.3f} "
              f"+king_rel {rec['r2_kind_king_rel']:.3f} | median "
              + " ".join(f"{k}={rec[k + ':median']:.0f}" for k in PLACE_KINDS)
              + " | square_sd " + " ".join(f"{k}={rec[k + ':square_sd']:.0f}" for k in PLACE_KINDS), flush=True)


def snapshot(model_dir):
    """学習中の train_state.pt (書き出しは os.replace で原子的) から重みを取り, 書き出して最初の隠れ層の生き死にを測る。

    Task 247 の学習には触らない (読むだけ)。設定は同じ形の Task 247 の土台 (lrdecay) の model_config.json を使う。
    """
    import shutil
    import subprocess
    import torch
    from trainer.binbo_to_yane import write_nn_bin
    model_dir = Path(model_dir)
    st = torch.load(model_dir / "train_state.pt", map_location="cpu", weights_only=False)
    upd, saved = int(st["updates"]), float(st["saved_at"])
    snap = WORK2 / "snap" / f"{model_dir.name}_{upd}"
    snap.mkdir(parents=True, exist_ok=True)
    torch.save(st["model"], snap / "nnue_final.pt")
    del st
    shutil.copy(t248.DATA / "models/task247_base_lrdecay/model_config.json", snap / "model_config.json")
    repo = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-B", "-m", "trainer.export_nnue", str(snap), "--weights", "nnue_final.pt",
                    "--out", str(snap / "nnue_final.bnnq")], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    write_nn_bin(str(snap / "nnue_final.bnnq"), None, str(snap / "nn.bin"))
    p = t248.yn.parse(str(snap / "nn.bin"))
    t248.y2b._attach_int_views(p)
    f_stm, f_non = load_features()
    roots = ablation_index()["root"]
    a_s, a_n, l1, _, _ = activations(p, f_stm[roots], f_non[roots])
    x = np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.float64)
    pre = (np.rint(x @ p["_w0"].astype(np.float64).T).astype(np.int64) + p["_b0"])[:, :l1.shape[1]]
    rec = {"updates": upd, "saved_at": saved, "l1_zero": [round(float(z), 4) for z in (l1 == 0).mean(axis=0)],
           "l1_sat": [round(float(z), 4) for z in (l1 == 127).mean(axis=0)],
           "l1_max_pre": [int(v) for v in pre.max(axis=0)],
           "ft_dead": int(((a_s > 0).mean(axis=0) == 0).sum())}
    save("snapshots", f"{model_dir.name}@{upd}", rec)
    for f in ("nnue_final.pt", "nnue_final.bnnq", "nn.bin", "model_config.json"):  # 1 回 600MB を超えるので, 測ったら消す
        (snap / f).unlink()
    snap.rmdir()
    print(f"T249_SNAP {model_dir.name} updates={upd} l1_zero={rec['l1_zero']} l1_sat={rec['l1_sat']} "
          f"max_pre={rec['l1_max_pre']}", flush=True)


ARMS9 = ["task199_D2w_lazy", "task200_D16w_lazy", "task205_F204", "task207_C", "task208_F208", "task209_WSD",
         "task210_FW", "task213_FD", "task214_FU"]
REF = "suisho5_local"


def wr(cp):
    return 1 / (1 + np.exp(-np.asarray(cp, dtype=float) / 600.0))


def proxy(names):
    """対局なしの代理の指標 3 つ (事前の書き付けは夜の日誌 (公開していない), 結果は reports/task249_internals.md, Elo は見ない)。"""
    f_stm, f_non, M = load2()
    pf_stm = np.load(WORK2 / "probe_f_stm.npy")[N_TRAIN:]
    pf_non = np.load(WORK2 / "probe_f_non.npy")[N_TRAIN:]
    y = wr(np.load(WORK2 / "probe_score.npy")[N_TRAIN:])
    roots = np.unique(M["base"])
    ref = t248.forward(t248.load_net(REF), f_stm, f_non)
    d_ref = wr(ref[M["var"]]) - wr(ref[M["base"]])
    ref_probe = t248.forward(t248.load_net(REF), pf_stm, pf_non)
    for name in names:
        p = t248.load_net(name)
        e = t248.forward(p, f_stm, f_non)
        d = wr(e[M["var"]]) - wr(e[M["base"]])
        e_probe = t248.forward(p, pf_stm, pf_non)
        prob = np.clip(wr(e_probe), 1e-7, 1 - 1e-7)
        rec = {"main_cf_msd": float(np.mean((d - d_ref) ** 2)),
               "base1_bce": float(-(y * np.log(prob) + (1 - y) * np.log(1 - prob)).mean()),
               "base2_static_msd": float(np.mean((wr(e[roots]) - wr(ref[roots])) ** 2)),
               # 02:16 に足した (開発用の探り): 関所の試しの試験の 10 万局面 (互角に絞らない) での同じもの
               "static100k_msd": float(np.mean((wr(e_probe) - wr(ref_probe)) ** 2))}
        save("proxy", name, rec)
        print(f"T249_PROXY {name} main {rec['main_cf_msd']:.6e} bce {rec['base1_bce']:.6f} "
              f"static {rec['base2_static_msd']:.6e} static100k {rec['static100k_msd']:.6e}", flush=True)


def t247_arms():
    import t247_factorial as t247
    return t247, [t247.fin_name(c, e) for c, e in t247.ARMS]


def confirm247():
    """Task 247 の 16 腕で代理と対局を並べる (記述だけ, 判定語なし: reports/task249_internals.md の 7.2)。

    task247_results.json (Task 247 の判定) ができてから回す。代理の値は, それより前に同じコードで計算しておく。
    """
    t247, names = t247_arms()
    prox = json.loads((LOGS / "task249_proxy.json").read_text())
    missing = [n for n in names if n not in prox]
    if missing:
        raise SystemExit(f"T249_CONFIRM: proxy not computed for {missing}")
    res = json.loads((LOGS / "task247_results.json").read_text())
    elo = np.array([res["arms"][n]["elo"] for n in names])
    rng = np.random.default_rng(20261104)

    from t249_neuron_eval import rankcorr as spearman  # 同じ値に平均の順位

    # 腕ごとの対局だけの SE (1,200 対の bootstrap, 全腕で同じ序盤を引く)
    scores = t247.arm_scores()
    idx = rng.integers(0, t247.PAIRS, size=(2000, t247.PAIRS))
    import t240_frame_carryover as t240
    boot = np.array([[t240.elo(scores[k][i].mean()) for k in t247.ARMS] for i in idx])
    se = boot.std(axis=0)
    true_var = max(float(elo.var(ddof=1) - np.mean(se ** 2)), 0.0)
    out = {"arms": names, "elo": elo.tolist(), "arm_se": se.tolist(),
           "noise_ceiling_rho": float(np.sqrt(true_var / (true_var + np.mean(se ** 2)))) if true_var else 0.0}
    cells = sorted({c for c, _ in t247.ARMS})
    for key in ("base2_static_msd", "main_cf_msd", "base1_bce", "static100k_msd"):
        v = np.array([prox[n][key] for n in names])
        rho = spearman(v, elo)
        perm = np.array([spearman(v, rng.permutation(elo)) for _ in range(10000)])
        # 土台 8 本ごとの 2 腕の平均 (記述)
        vb = np.array([np.mean([prox[t247.fin_name(c, e)][key] for e in t247.EPOCHS]) for c in cells])
        eb = np.array([np.mean([res["arms"][t247.fin_name(c, e)]["elo"] for e in t247.EPOCHS]) for c in cells])
        # 仕上げの周で分けた順位相関 (2 周の 8 腕と 1 周の 8 腕の中で取って平均; 7.2 の主に見る数字)
        strata = [np.array([e == ep for _, e in t247.ARMS]) for ep in t247.EPOCHS]
        strat = float(np.mean([spearman(v[m], elo[m]) for m in strata]))
        perm_s = []
        for _ in range(10000):
            el = elo.copy()
            for m in strata:
                el[m] = rng.permutation(el[m])
            perm_s.append(np.mean([spearman(v[m], el[m]) for m in strata]))
        out[key] = {"stratified_spearman": strat, "stratified_p_one_sided": float(np.mean(np.array(perm_s) <= strat)),
                    "spearman": rho, "p_one_sided": float(np.mean(perm <= rho)),
                    "pearson": float(np.corrcoef(v, elo)[0, 1]), "base_level_spearman_8": spearman(vb, eb)}
        # 因子の効果: 代理を符号反転 (小さいほど強い) した値に Task 247 と同じ対比をかける
        y = {(c, e): -prox[t247.fin_name(c, e)][key] for c, e in t247.ARMS}
        ef = t247.effects(y)
        out[key]["proxy_effects_sign"] = {**{x: float(np.sign(ef["E"][x])) for x in ("D", "W", "R")},
                                          "F": float(np.sign(ef["F"])), "WxF": float(np.sign(ef["FX"]["W"]))}
    # 判定語は出さない (7.2: 範囲の外, 要因計画の構造, 作者の判断待ち)
    out["note"] = "descriptive only (reports/task249_internals.md 7.2)"
    out["game_effects"] = {k: v.get("est") for k, v in res.get("effects", {}).items()}
    (LOGS / "task249_confirm247.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for key in ("base2_static_msd", "main_cf_msd", "base1_bce", "static100k_msd"):
        o = out[key]
        print(f"T249_CONFIRM {key} stratified {o['stratified_spearman']:+.3f} (p {o['stratified_p_one_sided']:.4f}) "
              f"spearman {o['spearman']:+.3f} p_one_sided {o['p_one_sided']:.4f} "
              f"pearson {o['pearson']:+.3f} base8 {o['base_level_spearman_8']:+.3f} effect_signs {o['proxy_effects_sign']}")
    print(f"T249_CONFIRM noise_ceiling_rho {out['noise_ceiling_rho']:.2f} (descriptive only) game_effects {out['game_effects']}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "confirm247":
        confirm247()
    elif cmd == "snapshot":
        snapshot(sys.argv[2])
    elif cmd == "deadunits":
        deadunits(*sys.argv[2:3])
    elif cmd == "buckets":
        buckets(*sys.argv[2:3])
    elif cmd == "ft_cards":
        ft_cards(*sys.argv[2:3])
    elif cmd == "scale_match":
        scale_match(sys.argv[2:] or ARMS9)
    elif cmd == "ft_cards_units":   # 例: ft_cards_units task219_F512 _causal 503 68 489
        ft_cards(sys.argv[2], units=[int(v) for v in sys.argv[4:]], tag=sys.argv[3])
    elif cmd == "ft_ablate":
        ft_ablate(*sys.argv[2:3])
    elif cmd == "proxy247":
        proxy([n for n in t247_arms()[1] if (t248.EVAL_DIRS / n / "nn.bin").exists()])
    elif cmd == "proxy":
        proxy(sys.argv[2:] or ARMS9)
    elif cmd == "placement":
        placement(sys.argv[2:])
    elif cmd == "neuron_dump":
        neuron_dump(*sys.argv[2:3])
    elif cmd == "probe_data":
        probe_data()
    elif cmd == "probe":
        probe(sys.argv[2:])
    elif cmd == "units":
        units(sys.argv[2:])
    elif cmd == "asym":
        asym(sys.argv[2:])
    elif cmd == "positions2":
        positions2()
    elif cmd == "gauge":
        raise SystemExit(gauge())
    elif cmd == "swap":
        swap(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
