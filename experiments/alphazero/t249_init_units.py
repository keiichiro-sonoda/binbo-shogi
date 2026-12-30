#!/usr/bin/env python3
"""Task 249: 最初の隠れ層のユニットは, 学習の初期値のときにもう動かないか (事前の書き付けは夜の日誌 (公開していない), 結果は reports/task249_internals.md)。

学習器と同じ順で torch.manual_seed(seed) のあとに QATSharedNNUE を作り (train_nnue.py の 567 行と 909 行の間に
torch の乱数を使う処理はない), 初期値の重みを書き出して, 1 万の元の局面で最初の隠れ層の各ユニットが 0 の割合を測る。

  python t249_init_units.py <幅> <seed> [<幅> <seed> ...]   # logs/task249_init_units.json
  python t249_init_units.py dir <学習の出力のディレクトリ> <名前>   # その nnue_final.pt (幅 512) を同じように測る

t249_internals.py と t248_piece_values.py は Task 247 の判定まで変えない (7.2 の凍らせた版) ので, ここでは読むだけ。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t248_piece_values as t248  # noqa: E402
import t249_internals as u  # noqa: E402
from trainer import kp  # noqa: E402
from trainer.binbo_to_yane import build_collapse_map, write_nn_bin  # noqa: E402
from trainer.nnue import QATSharedNNUE  # noqa: E402

OUT = t248.DATA / "logs/task249_init_units.json"
CONFIG = {512: "task247_base_lrdecay", 256: "task225_base_h8-96"}   # 同じ形の model_config.json


def init_l1(fd, seed):
    torch.manual_seed(seed)
    model = QATSharedNNUE(total_features=kp.CANONICAL_SHARED_TOTAL, feature_dim=fd, hidden_dim=8, dropout=0.0,
                          fake_quant=True, scale_cp=600.0, tie_collapse_map=build_collapse_map(vm=False),
                          factorize=True, sparse_ft=True, hidden_dim2=96, lazy_ft_adam=True)
    return measure_state(model.state_dict(), fd, f"init_{fd}_{seed}")


def measure_state(state, fd, tag):
    snap = u.WORK2 / "snap" / tag
    snap.mkdir(parents=True, exist_ok=True)
    torch.save(state, snap / "nnue_final.pt")
    shutil.copy(t248.DATA / "models" / CONFIG[fd] / "model_config.json", snap / "model_config.json")
    repo = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-B", "-m", "trainer.export_nnue", str(snap), "--weights", "nnue_final.pt",
                    "--out", str(snap / "nnue_final.bnnq")], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    write_nn_bin(str(snap / "nnue_final.bnnq"), None, str(snap / "nn.bin"))
    p = t248.yn.parse(str(snap / "nn.bin"))
    t248.y2b._attach_int_views(p)
    f_stm, f_non = u.load_features()
    roots = u.ablation_index()["root"]
    a_s, a_n, l1, _, _ = u.activations(p, f_stm[roots], f_non[roots])
    x = np.concatenate([np.clip(a_s, 0, 127), np.clip(a_n, 0, 127)], axis=1).astype(np.float64)
    pre = (np.rint(x @ p["_w0"].astype(np.float64).T).astype(np.int64) + p["_b0"])[:, :l1.shape[1]]
    for f in ("nnue_final.pt", "nnue_final.bnnq", "nn.bin", "model_config.json"):
        (snap / f).unlink()
    snap.rmdir()
    return {"l1_zero": [round(float(z), 4) for z in (l1 == 0).mean(axis=0)],
            "l1_mean": [round(float(v), 2) for v in l1.mean(axis=0)],
            "pre_median": [int(v) for v in np.median(pre, axis=0)],
            "pre_max": [int(v) for v in pre.max(axis=0)]}


if __name__ == "__main__":
    args = sys.argv[1:]
    rec = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    if args[:1] == ["dir"] and len(args) == 3:
        st = torch.load(Path(args[1]) / "nnue_final.pt", map_location="cpu", weights_only=False)
        r = measure_state(st, 512, f"dir_{args[2]}")
        rec[args[2]] = r
        OUT.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
        print(f"T249_INIT {args[2]} l1_zero={r['l1_zero']} pre_median={r['pre_median']} pre_max={r['pre_max']}",
              flush=True)
        raise SystemExit(0)
    if not args or len(args) % 2:
        raise SystemExit(__doc__)
    for fd, seed in zip(args[::2], args[1::2]):
        r = init_l1(int(fd), int(seed))
        rec[f"{fd}_{seed}"] = r
        OUT.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
        print(f"T249_INIT fd={fd} seed={seed} l1_zero={r['l1_zero']} pre_median={r['pre_median']} "
              f"pre_max={r['pre_max']}", flush=True)
