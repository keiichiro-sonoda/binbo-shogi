#!/usr/bin/env python3
"""Task 248 (寄り道): 評価関数から駒の価値と, 玉の近くの金銀の地図を取り出す。

局面から駒を 1 枚取り除いて評価値がどれだけ動くかを, 1 万局面で平均する
(やり方は reports/task248_piece_values.md, 測る前に固定)。評価はエンジンの `e` と同じ
整数の計算を, 多くの局面にまとめてかける (check で 1 局面ずつの計算とエンジンに照らす)。

  python t248_piece_values.py positions   # 局面と取り除いた局面の特徴を作る (work/task248)
  python t248_piece_values.py check       # まとめた計算 = yane_forward_int = エンジン の確かめ
  python t248_piece_values.py measure     # 全モデルの値と集計 (logs/task248_piece_values.json)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cshogi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trainer import yane_index_map as ym  # noqa: E402
from trainer import yane_nnue as yn  # noqa: E402
from trainer import yane_to_binbo as y2b  # noqa: E402
from trainer.nnue_gate import engine_evals  # noqa: E402

DATA = Path(os.environ.get("BINBO_DATA", Path.home() / "binbo-shogi-data"))
CHUNK = DATA / "public/suisho5_chunks/suisho5_c020.bin"
EVAL_DIRS = DATA / "eval_dirs"
WORK = DATA / "work/task248"
OUT = DATA / "logs/task248_piece_values.json"
N_POS, STRIDE, SCORE_MAX = 10000, 1009, 300
ZERO = ["g000", "g001", "g002", "g003", "g005", "g010", "g020", "g030", "g040", "g054", "g073", "g100", "g130"]
MODELS = [f"task228_base_{g}" for g in ZERO] + [
    "task129_student_64m_qsrel_e12", "task145_suisho5_student_final", "task205_F204", "task219_F512"]
MAP_MODELS = ["task219_F512", "task228_base_g130", "task129_student_64m_qsrel_e12"]
ENGINES = {"task205_F204": DATA / "engines/yaneuraou_fast/YaneuraOu-avxvnni-pgo",
           "task219_F512": DATA / "engines/yaneuraou_wide/wide-avxvnni-pgo"}
BOARD_KINDS = ["P", "L", "N", "S", "G", "B", "R", "+P", "+L", "+N", "+S", "+B", "+R"]
HAND_KINDS = ["R", "B", "G", "S", "N", "L", "P"]
MAX_F = 38  # 玉以外の駒は 38 枚
PAD = yn.KIN  # 足した 0 の行


def parse_sfen(sfen):
    board, turn, hand, _ = sfen.split()
    grid = []
    for row in board.split("/"):
        cells, promo = [], False
        for ch in row:
            if ch.isdigit():
                cells += [None] * int(ch)
            elif ch == "+":
                promo = True
            else:
                cells.append(("+" if promo else "") + ch)
                promo = False
        grid.append(cells)
    counts = {}
    if hand != "-":
        n = ""
        for ch in hand:
            if ch.isdigit():
                n += ch
            else:
                counts[ch] = counts.get(ch, 0) + int(n or 1)
                n = ""
    return grid, turn, counts


def make_sfen(grid, turn, counts):
    rows = []
    for cells in grid:
        s, run = "", 0
        for c in cells:
            if c is None:
                run += 1
            else:
                s += (str(run) if run else "") + c
                run = 0
        rows.append(s + (str(run) if run else ""))
    hand = ""
    for ch in HAND_KINDS + [k.lower() for k in HAND_KINDS]:
        n = counts.get(ch, 0)
        hand += (str(n) if n > 1 else "") + ch if n else ""
    return f"{'/'.join(rows)} {turn} {hand or '-'} 1"


def quiet(sfen):
    """どちらの玉にも王手がかかっていない。"""
    if cshogi.Board(sfen).is_check():
        return False
    parts = sfen.split()
    parts[1] = "w" if parts[1] == "b" else "b"
    return not cshogi.Board(" ".join(parts)).is_check()


def features(sfen):
    stm, non = ym.yane_active(cshogi.Board(sfen))
    pad = lambda s: sorted(s) + [PAD] * (MAX_F - len(s))  # noqa: E731
    return pad(stm), pad(non)


def load_positions():
    raw = np.memmap(CHUNK, dtype=cshogi.PackedSfenValue, mode="r")
    b, out = cshogi.Board(), []
    for i in range(0, len(raw), STRIDE):
        if abs(int(raw[i]["score"])) > SCORE_MAX:
            continue
        b.set_psfen(raw[i]["sfen"])
        if b.is_check():
            continue
        out.append(b.sfen())
        if len(out) == N_POS:
            return out
    raise SystemExit(f"only {len(out)} positions")


def ablations(sfen):
    """(消したあとの sfen, 盤/持ち駒, 種類, 自分か, 自玉からの (段の差, 筋の差)) の列。"""
    grid, turn, counts = parse_sfen(sfen)
    own_upper = turn == "b"
    kr = kc = None
    for r in range(9):
        for c in range(9):
            if grid[r][c] == ("K" if own_upper else "k"):
                kr, kc = r, c
    out = []
    for r in range(9):
        for c in range(9):
            t = grid[r][c]
            if t is None or t.upper() == "K":
                continue
            own = t[-1].isupper() == own_upper
            rel = (r - kr, c - kc) if own_upper else (kr - r, kc - c)
            g2 = [row[:] for row in grid]
            g2[r][c] = None
            out.append((make_sfen(g2, turn, counts), "board", t.upper(), own, rel))
    for ch, n in counts.items():
        if n:
            c2 = dict(counts)
            c2[ch] = n - 1
            out.append((make_sfen(grid, turn, c2), "hand", ch.upper(), ch.isupper() == own_upper, None))
    return out


def positions():
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = load_positions()
    sfens, meta, fs, fn = [], [], [], []
    skipped = 0
    for pi, s in enumerate(base):
        st, nt = features(s)
        sfens.append(s), fs.append(st), fn.append(nt)
        meta.append((pi, -1, "", "", 0, 0, 0))
        for s2, where, kind, own, rel in ablations(s):
            if not quiet(s2):
                skipped += 1
                continue
            st, nt = features(s2)
            sfens.append(s2), fs.append(st), fn.append(nt)
            meta.append((pi, len(sfens) - 1, where, kind, int(own), *(rel or (99, 99))))
    np.save(WORK / "f_stm.npy", np.array(fs, dtype=np.int32))
    np.save(WORK / "f_non.npy", np.array(fn, dtype=np.int32))
    (WORK / "sfens.txt").write_text("\n".join(sfens) + "\n")
    (WORK / "meta.json").write_text(json.dumps(meta))
    print(f"T248_POSITIONS base={len(base)} boards={len(sfens)} skipped_check={skipped} "
          f"sec={time.time() - t0:.0f}")


# 物差しの tanuki- Háo (Task 249 で参照に使う)。水匠5 本体 (suisho5_local) は FV_SCALE 24 で動かす (Task 171)
EXTRA_NETS = {"tanuki_hao": DATA / "engines/yaneuraou/eval/nn.bin"}
FV = {"suisho5_local": 24}


def load_net(name):
    # Xeon の保管から戻した世代 (g002・g003・g005・g073) は work/task248/nets に置く (sha256 は 10/31 の記録と一致)
    path = EXTRA_NETS.get(name, EVAL_DIRS / name / "nn.bin")
    if not path.exists():
        path = WORK / "nets" / name / "nn.bin"
    p = yn.parse(str(path))
    y2b._attach_int_views(p)
    p["_fv"] = FV.get(name, y2b.FV_SCALE)
    return p


def forward(p, f_stm, f_non, batch=1024):
    """yane_forward_int を多くの局面にまとめてかける (同じ整数の計算)。"""
    fd = len(p["ft_bias"])
    ftw = np.vstack([p["ft_w"].astype(np.int32).reshape(yn.KIN, fd), np.zeros((1, fd), np.int32)])
    ftb = p["ft_bias"].astype(np.int32)
    w0, b0 = p["_w0"].astype(np.float64), p["_b0"]
    w1, b1 = p["_w1"].astype(np.float64), p["_b1"]
    w2, b2 = p["_w2"].astype(np.float64), p["_b2"]
    out = np.empty(len(f_stm), dtype=np.int64)
    for s in range(0, len(f_stm), batch):
        a_s = ftw[f_stm[s:s + batch]].sum(axis=1) + ftb
        a_n = ftw[f_non[s:s + batch]].sum(axis=1) + ftb
        x = np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.float64)
        # 値は 2^53 より十分小さいので float64 の積は整数として正確
        o0 = np.rint(x @ w0.T).astype(np.int64) + b0
        x1 = np.clip(o0 >> 6, 0, 127)
        x1 = np.pad(x1, ((0, 0), (0, w1.shape[1] - x1.shape[1]))).astype(np.float64)
        o1 = np.rint(x1 @ w1.T).astype(np.int64) + b1
        x2 = np.clip(o1 >> 6, 0, 127)
        x2 = np.pad(x2, ((0, 0), (0, w2.shape[1] - x2.shape[1]))).astype(np.float64)
        o2 = np.rint(x2 @ w2.T).astype(np.int64)[:, 0] + b2[0]
        out[s:s + batch] = np.sign(o2) * (np.abs(o2) // p.get("_fv", y2b.FV_SCALE))
    return out


def check():
    f_stm, f_non = np.load(WORK / "f_stm.npy"), np.load(WORK / "f_non.npy")
    sfens = (WORK / "sfens.txt").read_text().split("\n")[:-1]
    rng = np.random.default_rng(20261104)
    idx = np.sort(rng.choice(len(sfens), 2000, replace=False))
    ok = True
    for name in ["task228_base_g001", "task228_base_g130", "task205_F204", "task219_F512"]:
        p = load_net(name)
        mine = forward(p, f_stm[idx], f_non[idx])
        ref = np.array([y2b.yane_forward_int(p, cshogi.Board(sfens[i])) for i in idx])
        same = int((mine == ref).sum())
        ok &= same == len(idx)
        print(f"T248_CHECK {name} batch==yane_forward_int {same}/{len(idx)} max|d|={int(np.abs(mine - ref).max())}")
        if name in ENGINES:
            sub = idx[:200]
            eng = engine_evals(ENGINES[name], EVAL_DIRS / name, [sfens[i] for i in sub],
                               WORK / f"engine_{name}.log")
            same = int((mine[:200] == eng).sum()) if eng.shape == (200,) else -1
            ok &= same == 200
            print(f"T248_CHECK {name} batch==engine e {same}/200")
    print("T248_CHECK", "GREEN" if ok else "RED")
    return 0 if ok else 1


def measure():
    f_stm, f_non = np.load(WORK / "f_stm.npy"), np.load(WORK / "f_non.npy")
    meta = json.loads((WORK / "meta.json").read_text())
    root = {m[0]: i for i, m in enumerate(meta) if m[1] == -1}
    abl = [m for m in meta if m[1] != -1]
    base_i = np.array([root[m[0]] for m in abl])
    abl_i = np.array([m[1] for m in abl])
    where = np.array([m[2] for m in abl])
    kind = np.array([m[3] for m in abl])
    own = np.array([m[4] for m in abl], dtype=bool)
    dr = np.array([m[5] for m in abl])
    dc = np.array([m[6] for m in abl])
    result = {"n_positions": len(root), "n_ablations": len(abl), "models": {}}
    for name in MODELS:
        t0 = time.time()
        e = forward(load_net(name), f_stm, f_non)
        v = np.where(own, e[base_i] - e[abl_i], e[abl_i] - e[base_i]).astype(float)
        rec = {"root_eval_median_abs": float(np.median(np.abs(e[list(root.values())])))}
        for w, kinds in (("board", BOARD_KINDS), ("hand", HAND_KINDS)):
            for k in kinds:
                m = (where == w) & (kind == k)
                if not m.any():
                    continue
                rec[f"{w}:{k}"] = {
                    "n": int(m.sum()), "median": float(np.median(v[m])), "mean": float(v[m].mean()),
                    "own_median": float(np.median(v[m & own])) if (m & own).any() else None,
                    "opp_median": float(np.median(v[m & ~own])) if (m & ~own).any() else None}
        pawn = rec["board:P"]["median"]
        for key in list(rec):
            if ":" in key:
                rec[key]["per_pawn"] = rec[key]["median"] / pawn if pawn else None
        if name in MAP_MODELS:
            maps = {}
            for k in ("G", "S"):
                grid = {}
                for a in range(-2, 3):
                    for b in range(-2, 3):
                        m = (where == "board") & (kind == k) & own & (dr == a) & (dc == b)
                        if m.sum() >= 50:
                            grid[f"{a},{b}"] = {"n": int(m.sum()), "mean": float(v[m].mean())}
                maps[k] = grid
            rec["king_map"] = maps
        result["models"][name] = rec
        print(f"T248_MEASURED {name} pawn={pawn:.0f} sec={time.time() - t0:.0f}", flush=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"T248_DONE {OUT}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "positions":
        positions()
    elif cmd == "check":
        raise SystemExit(check())
    elif cmd == "measure":
        raise SystemExit(measure())
    else:
        raise SystemExit(__doc__)
