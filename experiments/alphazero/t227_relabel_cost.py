#!/usr/bin/env python3
"""Task 227: what relabelling the public data with F204 at 100k nodes costs (reports/task227_relabel_cost.md).

The groundwork for docs/PROJECT_MAP.md §6 row 5 (T14, T15, T03): before planning a 1M-row relabel, time it on the
first rows of the public data (c000 = train_first64m.bin, shuffled, so a prefix is a random sample) and see how far
the new labels move from Suisho5's depth-9 ones. The engine client and score policy are Task 146's (Threads 1, fixed
hash, usinewgame + isready once per 25-row part, internal Value units, mate +/-32000); positions are decoded straight
from the PSV records with cshogi because the 64M cache's index file was deleted (caches/.../DELETED_INDICES.txt).
Local runs go on the E-cores at nice 19, at most 4 engines (AGENTS.md).

    taskset -c 16-27 nice -n 19 python t227_relabel_cost.py [rows=10000] [procs=4]
    python t227_relabel_cost.py outcome [rows=10000]    which labels predict the games' results better (descriptive)
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import cshogi  # noqa: E402
import numpy as np  # noqa: E402

import std_frame  # noqa: E402
import t146_self_relabel as t146  # noqa: E402

DATA = t146.DATA
PSV = DATA / "public/nodchip_suisho5_depth9/train_first64m.bin"
ENGINE = DATA / "engines/yaneuraou_fast/YaneuraOu-avxvnni-pgo"   # the production build: the fastest one here
EVAL = DATA / "eval_dirs/task205_F204"
NODES, HASH_MB, PART = 100_000, 16, 25
OUT = DATA / "work/task227"

_ENGINE = None


def cfg():
    return {"engine": str(ENGINE), "options": dict(t146.OPTIONS, USI_Hash=HASH_MB, EvalDir=str(EVAL)),
            "limit": {"nodes": NODES}, "timeout": 120, "node_cap": None}


def part(job):
    """Label one part on this worker's engine (reset first); returns per-row arrays and the part's seconds."""
    global _ENGINE
    start, sfens = job
    if _ENGINE is None:
        _ENGINE = t146.Engine(cfg())
    t0 = time.monotonic()
    _ENGINE.reset()
    out = []
    for sfen in sfens:
        score, depth, nodes, mate, _raw, move = _ENGINE.search(sfen)
        board = cshogi.Board(sfen)
        if move not in ("resign", "win"):
            t146.require(move in {cshogi.move_to_usi(m) for m in board.legal_moves}, f"illegal bestmove {move}: {sfen}")
        out.append((score, depth, nodes, mate))
    return start, out, time.monotonic() - t0, os.getpid()


def xeon_estimate():
    """F204's median nps in the Xeon's judge games (20 at once) -> positions/s of one process at NODES (no resets)."""
    try:
        import t219_wide as w

        _repo, _data, logs, *_ = std_frame.paths()
        fr = w.frames(logs, "task205_F204", fields=True)
        nps = np.median([float(g["cand_avg_nodes"]) / float(g["cand_avg_ms"]) * 1000 for s in fr for a in fr[s]
                         for g in fr[s][a]])
        return dict(judge_nps_median=float(nps), positions_s_per_process=float(nps) / NODES)
    except Exception as e:   # descriptive only
        return dict(error=str(e))


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def auc(s, y):
    """P(score of a won position > score of a lost one), ties counted half."""
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = int(y.sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def logloss(s, y):
    """Log loss of sigmoid(a * s / 600 + b) with a, b fitted (Newton): the labels' scale and offset do not count."""
    x = np.vstack([s / 600, np.ones_like(s)]).T
    w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ w))
        w -= np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-9 * np.eye(2), x.T @ (p - y))
    p = np.clip(1 / (1 + np.exp(-x @ w)), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), w.tolist()


def outcome(rows):
    """Old (Suisho5 depth 9) vs new (F204 100k nodes) labels as predictors of the game result stored in the PSV
    (side to move won = 1); clamped to +-2000, AUC and fitted log loss, bootstrap CI of the AUC difference."""
    z = np.load(OUT / f"cost_{rows}_n{NODES}.npz")
    recs = np.fromfile(PSV, dtype=cshogi.PackedSfenValue, count=rows)
    t146.require(np.array_equal(recs["score"], z["old"]), "the PSV prefix does not match the stored labels")
    new, old, res = z["score"].astype(float), z["old"].astype(float), recs["game_result"].astype(int)
    t146.require(not np.any(res == 0), "draws in the sample: handle them first")
    rng = np.random.default_rng(227)
    out = {}
    for label, mask in (("all", np.ones(rows, bool)),
                        ("both within +-2000", (np.abs(old) < 2000) & (np.abs(new) < 2000))):
        y = (res[mask] == 1).astype(float)
        so, sn = np.clip(old[mask], -2000, 2000), np.clip(new[mask], -2000, 2000)
        r = dict(n=int(mask.sum()), auc_old=auc(so, y), auc_new=auc(sn, y))
        r["logloss_old"], r["fit_old"] = logloss(so, y)
        r["logloss_new"], r["fit_new"] = logloss(sn, y)
        boot = []
        for _ in range(300):
            b = rng.integers(0, len(y), len(y))
            boot.append(auc(sn[b], y[b]) - auc(so[b], y[b]))
        r["auc_new_minus_old"] = r["auc_new"] - r["auc_old"]
        r["auc_diff_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        out[label] = r
        print(f"T227_OUTCOME {label} n={r['n']} AUC old {r['auc_old']:.4f} new {r['auc_new']:.4f} "
              f"(new - old {r['auc_new_minus_old']:+.4f} [{r['auc_diff_ci95'][0]:+.4f}, {r['auc_diff_ci95'][1]:+.4f}]) "
              f"logloss old {r['logloss_old']:.4f} new {r['logloss_new']:.4f}", flush=True)
    (OUT / f"outcome_{rows}_n{NODES}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "outcome":
        outcome(int(sys.argv[2]) if len(sys.argv) > 2 else 10_000)
        return
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    recs = np.fromfile(PSV, dtype=cshogi.PackedSfenValue, count=rows)
    board = cshogi.Board()
    sfens = []
    for r in recs:
        board.set_psfen(r["sfen"])
        sfens.append(board.sfen())
    jobs = [(i, sfens[i:i + PART]) for i in range(0, rows, PART)]
    print(f"T227 rows={rows} procs={procs} nodes={NODES} engine={ENGINE.name} eval={EVAL.name}", flush=True)
    t0 = time.monotonic()
    got, busy = {}, {}
    with mp.get_context("spawn").Pool(procs) as pool:
        for n, (start, res, secs, pid) in enumerate(pool.imap_unordered(part, jobs), 1):
            got[start] = res
            b = busy.setdefault(pid, [0, 0.0])
            b[0] += len(res)
            b[1] += secs
            if n % 40 == 0:
                print(f"T227 progress {n * PART}/{rows} {n * PART / (time.monotonic() - t0):.1f} pos/s", flush=True)
    elapsed = time.monotonic() - t0
    lab = np.array([x for s in sorted(got) for x in got[s]], dtype=np.int64)
    score, depth, nodes, mate = lab[:, 0], lab[:, 1], lab[:, 2], lab[:, 3].astype(bool)
    old = recs["score"].astype(np.int64)
    rate = rows / elapsed
    per_proc = float(np.mean([b[0] / b[1] for b in busy.values()]))
    clip = 2000
    res = dict(
        task=227, rows=rows, procs=procs, nodes_limit=NODES, hash_mb=HASH_MB, part_rows=PART, engine=str(ENGINE),
        engine_sha256=t146.digest(ENGINE), eval_sha256=t146.digest(EVAL / "nn.bin"), psv=str(PSV),
        elapsed_s=elapsed, positions_s_total=rate, positions_s_per_process_active=per_proc,
        depth_quantiles_0_25_50_75_100=np.percentile(depth, [0, 25, 50, 75, 100]).tolist(),
        mean_nodes=float(nodes.mean()), mate_fraction=float(mate.mean()),
        vs_suisho5_d9=dict(corr_clamped=corr(np.clip(score, -clip, clip), np.clip(old, -clip, clip)),
                           sign_agree=float(np.mean(np.sign(score) == np.sign(old))),
                           median_abs_delta_clamped=float(np.median(np.abs(np.clip(score, -clip, clip)
                                                                           - np.clip(old, -clip, clip)))),
                           mean_new_minus_old_clamped=float(np.mean(np.clip(score, -clip, clip)
                                                                    - np.clip(old, -clip, clip)))),
        hours_1m_here={str(p): 1e6 / (per_proc * p) / 3600 for p in (4, 12)},
        xeon=xeon_estimate(),
        note="hours_1m_here['12'] is linear from the measured 4-process rate (not measured); the Xeon line is from "
             "judge-game nps, not a relabel run",
        when=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if "positions_s_per_process" in res["xeon"]:
        res["xeon"]["hours_1m_20procs"] = 1e6 / (res["xeon"]["positions_s_per_process"] * 20) / 3600
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"cost_{rows}_n{NODES}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez(OUT / f"cost_{rows}_n{NODES}.npz", score=score, depth=depth, nodes=nodes, mate=mate, old=old)
    print(json.dumps({k: res[k] for k in ("elapsed_s", "positions_s_total", "positions_s_per_process_active",
                                          "depth_quantiles_0_25_50_75_100", "mate_fraction", "vs_suisho5_d9",
                                          "hours_1m_here", "xeon")}, indent=1), flush=True)
    print("T227_DONE", flush=True)


if __name__ == "__main__":
    main()
