#!/usr/bin/env python3
"""Task 249: 対局なしの代理の 2 つ目 — 手の選び損ね (Codex の案 10, 事前の書き付けは夜の日誌 (公開していない), 結果は reports/task249_internals.md)。

Task 236 の局面 (F204 の仕上げの自己対局から 2,995) で, 候補手 (Task 235 の探索の設定と深い探索が選んだ手) が 2 つ以上
ある局面だけを使う。候補手の子局面を各モデルで静的に評価し, 手番の側から見ていちばん良い手を選ぶ。
選んだ手の後悔 = 候補手の中の深い探索 (F512, 640 万ノード) の勝率の最大 − 選んだ手の勝率 (勝率の点, 同点の手は平均)。
手の選びは評価値の倍率を変えても変わらない (X18b で代理の力を説明した評価値の大きさを, 作りから避ける)。

  python t249_movechoice.py children            # 子局面の特徴を work/task249/mc_*.npy に作る (モデルは使わない)
  python t249_movechoice.py measure <name...>   # モデルごとの平均の後悔 (logs/task249_movechoice.json)
  python t249_movechoice.py summary             # 事前の線との突き合わせ (logs/task249_movechoice_summary.json)

t249_internals.py と t248_piece_values.py は Task 247 の判定まで変えない (7.2 の凍らせた版) ので, ここでは読むだけ。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cshogi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t236_proxy as t236  # noqa: E402
import t248_piece_values as t248  # noqa: E402

DATA, LOGS, WORK236, _ = t236.paths()
WORK = DATA / "work/task249"
OUT = LOGS / "task249_movechoice.json"
BOOT, BOOT_SEED = 2000, 20491104


def children():
    pos = t236.positions(WORK236)
    cand, root = t236.chosen(WORK236, len(pos))
    sets, odd = t236.move_sets(cand, root, len(pos))
    keep, decided = t236.kept(sets, root)
    child = t236.load(WORK236 / "children", "oracle_child_", [f"{i}|{m}" for i in keep for m in sets[i]])
    use = [i for i in keep if len(sets[i]) >= 2]
    rows, fs, fn = [], [], []
    for i in use:
        for m in sets[i]:
            b = cshogi.Board(pos[i][2])
            b.push_usi(m)
            s, n = t248.features(b.sfen())
            fs.append(s)
            fn.append(n)
            rows.append((i, m, 1.0 - t236.wr(child[f"{i}|{m}"])))
    np.save(WORK / "mc_f_stm.npy", np.array(fs, dtype=np.int32))
    np.save(WORK / "mc_f_non.npy", np.array(fn, dtype=np.int32))
    (WORK / "mc_rows.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"T249_MC_CHILDREN positions {len(pos)}, resign/win {len(odd)}, decided {len(decided)}, kept {len(keep)}, "
          f"with >= 2 candidates {len(use)}, children {len(rows)}", flush=True)


def load_rows():
    rows = json.loads((WORK / "mc_rows.json").read_text(encoding="utf-8"))
    pidx = np.array([r[0] for r in rows])
    oracle = np.array([r[2] for r in rows])
    groups = [np.flatnonzero(pidx == i) for i in np.unique(pidx)]
    return oracle, groups


def regret(e, oracle, groups):
    """局面ごとの後悔 (勝率の点)。e は子局面の評価 (子の手番から, cp)。"""
    out = np.empty(len(groups))
    for k, g in enumerate(groups):
        mine = -e[g]
        chosen = g[mine == mine.max()]
        out[k] = (oracle[g].max() - oracle[chosen].mean()) * 100.0
    return out


def measure(names):
    f_stm, f_non = np.load(WORK / "mc_f_stm.npy"), np.load(WORK / "mc_f_non.npy")
    oracle, groups = load_rows()
    rec = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for name in names:
        e = t248.forward(t248.load_net(name), f_stm, f_non)
        r = regret(e, oracle, groups)
        np.save(WORK / f"mc_regret_{name}.npy", r)
        rec[name] = {"mean_regret": float(r.mean()), "share_best": float(np.mean(r == 0)), "n_pos": len(r),
                     "median_abs_child_cp": float(np.median(np.abs(e)))}
        OUT.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
        print(f"T249_MC {name} mean_regret {r.mean():.4f} share_best {np.mean(r == 0):.4f} n {len(r)}", flush=True)


def paired_sd(a, b):
    """2 つのモデルの平均の後悔の差の, 局面を引き直した bootstrap の SD。"""
    ra, rb = np.load(WORK / f"mc_regret_{a}.npy"), np.load(WORK / f"mc_regret_{b}.npy")
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(ra), size=(BOOT, len(ra)))
    return float((ra[idx] - rb[idx]).mean(axis=1).std(ddof=1))


# 答え (docs/known_answers.md): ① 開発用・持ち越しなしの 9 腕の Elo と, Task 216 の今の判定 (R203) の「モデル − F204」
ELO9 = {"task213_FD": 137.6, "task210_FW": 136.7, "task208_F208": 127.3, "task214_FU": 126.0, "task205_F204": 124.6,
        "task209_WSD": 102.6, "task200_D16w_lazy": 79.8, "task207_C": 77.6, "task199_D2w_lazy": 24.3}
T216 = {"task199_D2w_lazy": -115.1, "task200_D16w_lazy": -57.7, "task214_U": -54.6, "task207_C": -54.4,
        "task207_W07": -49.6, "task214_UD": -35.8, "task211_D16d": -29.0, "task209_WSD": -22.8, "task202_D16_new": -22.5,
        "task211_F": -19.9, "task208_F208": -13.9, "task215_F1": -12.4, "task210_FC": -9.2, "task213_FDd": -3.6,
        "task215_F1d": -0.6, "task213_FD": -0.4, "task214_FU": 1.0, "task214_FUD": 3.1, "task210_FW": 6.6,
        "task205_F204": 0.0}
FIN12 = ["task205_F204", "task202_D16_new", "task211_F", "task208_F208", "task215_F1", "task210_FC", "task213_FDd",
         "task215_F1d", "task213_FD", "task214_FU", "task214_FUD", "task210_FW"]   # 事前の書き付けの仕上げ済み 12
FIN5 = ["task205_F204", "task208_F208", "task210_FW", "task213_FD", "task214_FU"]  # 9 腕の仕上げ済み


def summary():
    from t249_neuron_eval import rankcorr  # 同じ値に平均の順位
    r = json.loads(OUT.read_text(encoding="utf-8"))
    sm = json.loads((LOGS / "task249_scalematch.json").read_text(encoding="utf-8"))

    def rc(keys, ans):
        return rankcorr([r[k]["mean_regret"] for k in keys], [ans[k] for k in keys])
    out = {"A_9arms": rc(list(ELO9), ELO9), "B_fin12": rc(FIN12, T216), "all20": rc(list(T216), T216),
           "pre8": rc([k for k in T216 if k not in FIN12], T216), "fin5_of_9": rc(FIN5, ELO9),
           "cmp_median_abs_cp_9": rankcorr([sm[k]["median_abs_cp"] for k in ELO9], list(ELO9.values())),
           "cmp_finished_9": rankcorr([float(k in FIN5) for k in ELO9], list(ELO9.values())),
           "cmp_share_best_9": rankcorr([-r[k]["share_best"] for k in ELO9], list(ELO9.values())),
           "spread_sd_9": float(np.std([r[k]["mean_regret"] for k in ELO9], ddof=1))}
    out["boot_sd_vs_F204"] = {k: paired_sd(k, "task205_F204") for k in ELO9 if k != "task205_F204"}
    out["boot_sd_median"] = float(np.median(list(out["boot_sd_vs_F204"].values())))
    out["F512_minus_F204_regret"] = r["task219_F512"]["mean_regret"] - r["task205_F204"]["mean_regret"]
    out["F512_vs_F204_sd"] = paired_sd("task219_F512", "task205_F204")
    out["fin12"] = FIN12
    (LOGS / "task249_movechoice_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, round(v, 4) if isinstance(v, float) else v, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "children":
        children()
    elif cmd == "measure":
        measure(sys.argv[2:])
    elif cmd == "summary":
        summary()
    else:
        raise SystemExit(__doc__)
