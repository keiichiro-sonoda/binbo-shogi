#!/usr/bin/env python3
"""Task 216b: a direct match against F204 at nodes / 8 as a cheap judgment, checked against the full judgment
(reports/task216_fast_judge.md, addendum 216b).

Each model plays task205_F204 head to head on set s280 (8 chunks x 100 games, both colours of every opening), both at
12,500 nodes with USI_Hash 64 MB, on the Xeon. TSVs: h2hL8s280_<model>_vsF204_c<i>_seed<s>_n100.tsv.

    python t216b_h2h.py play [MODEL ...]      (default: the 14 models below)
    python t216b_h2h.py analyze
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t216_analyze as t216a  # noqa: E402
import xeon_frame  # noqa: E402
from t103_absolute import elo_from_score  # noqa: E402

REF = "task205_F204"
MODELS = ["task214_FU", "task214_FUD", "task213_FD", "task215_F1d", "task213_FDd", "task210_FW", "task210_FC",
          "task215_F1", "task211_F", "task208_F208", "task202_D16_new", "task209_WSD", "task200_D16w_lazy", "task214_U"]
SET = "s280"
NODES = std_frame.NODES // 8


def tsvs(logs, name):
    return [logs / f"h2hL8{SET}_{name}_vsF204_c{i:02d}_seed{s}_n{std_frame.CHUNK}.tsv"
            for i, s in enumerate(std_frame.SEED_SETS[SET])]


def chunk_list(name):
    _repo, data, logs, _binbo, yane, _anchors = std_frame.paths()
    return [(["yane-vs-yane-ex", "--a-bin", yane, "--a-eval", data / "eval_dirs" / name, "--a-opt", "USI_Hash=64",
              "--a-nodes", NODES, "--b-bin", yane, "--b-eval", data / "eval_dirs" / REF, "--b-opt", "USI_Hash=64",
              "--b-nodes", NODES, "--seed", s, "--games", std_frame.CHUNK, "--opening-plies", "6", "--max-plies",
              "320"], t) for s, t in zip(std_frame.SEED_SETS[SET], tsvs(logs, name))]


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "play"
    _repo, _data, logs, *_ = std_frame.paths()
    if cmd == "play":
        names = sys.argv[2:] or MODELS
        xeon_frame.GB_PER_GAME = 0.6
        xeon_frame.run_remote(names + [REF], [c for n in names for c in chunk_list(n)], 48, f"t216b_h2h_{len(names)}m")
        print("T216B_PLAY_DONE", flush=True)
        return
    full = t216a.load(logs, REF, std_frame.FV_DEFAULT, 1)[0]
    rows = []
    for name in MODELS:
        if not all(t106.complete(t) for t in tsvs(logs, name)):
            continue
        h, bad = t106.combine(tsvs(logs, name), std_frame.CHUNK)
        p = np.array([r["score"] for r in h]).reshape(-1, 2).mean(axis=1)   # pentanomial pairs: both colours
        point = elo_from_score(p.mean())
        g = 400.0 / (np.log(10) * p.mean() * (1 - p.mean()))
        se = float(np.std(p, ddof=1) * g / np.sqrt(len(p)))
        mf = t216a.load(logs, name, std_frame.FV_DEFAULT, 1)[0]
        ef_all, sf_all = t216a.elo_delta(mf, full)
        rows.append(dict(model=name, h2h=float(point), h2h_se=se, full=ef_all, full_se=sf_all, bad=bad))
    f = np.array([r["full"] for r in rows])
    h = np.array([r["h2h"] for r in rows])
    k = float(np.polyfit(f, h, 1)[0])
    near = np.array([-25 <= x <= 10 for x in f])
    sd_h = np.mean([r["h2h_se"] * np.sqrt(800) for r in rows])
    sd_f = np.mean([r["full_se"] * np.sqrt(2400) for r in rows])
    out = dict(k=k, spearman_all=t216a.spearman(f, h), spearman_near=t216a.spearman(f[near], h[near]),
               pair_sd_h2h=float(sd_h), pair_sd_full=float(sd_f),
               pairs_for_same_resolution_ratio=float((sd_h / k) ** 2 / sd_f ** 2), rows=rows)
    (logs / "task216b_results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"T216B k={k:.2f} rho={out['spearman_all']:.3f} rho_near={out['spearman_near']:.3f} "
          f"pair_sd h2h={sd_h:.0f} full={sd_f:.0f} pairs_ratio={out['pairs_for_same_resolution_ratio']:.2f}", flush=True)
    for r in sorted(rows, key=lambda r: r["full"]):
        print(f"  {r['model']:20s} full {r['full']:+6.1f}  h2h {r['h2h']:+6.1f} ±{1.96 * r['h2h_se']:.1f}", flush=True)


if __name__ == "__main__":
    main()
