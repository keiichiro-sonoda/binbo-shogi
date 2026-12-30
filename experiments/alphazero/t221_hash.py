#!/usr/bin/env python3
"""Task 221: the full judgment's nodes with a small hash, so more games fit on the Xeon (reports/task221_hash.md).

The full frames (std_frame) use the engines' default 1 GiB hash, so a game needs ~2.5 GB and the Xeon plays only 20 at
once. At 100k nodes per move a 128 MB table should rarely fill. F204 replays set s280 (both anchors, 1,600 games) with
USI_Hash 128 on both sides and 44 games at once; the games are compared one by one with the default-hash games.

    python t221_hash.py play
    python t221_hash.py analyze
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import xeon_frame  # noqa: E402
from t103_absolute import elo_from_score  # noqa: E402

NAME = "task205_F204"
SET = "s280"
HASH_MB = 128
PARALLEL = 44
PREFIX = f"H{HASH_MB}{SET}"
TAG = "t221_hash"
DEFAULT_SEC_PER_GAME = 0.903   # Task 216: task215_F1's full frames, 4,335 s of the Xeon for 4,800 games (20 at once)


def tsvs(logs, prefix):
    seeds = std_frame.SEED_SETS[SET]
    return {a: std_frame.tsv_names(logs, NAME, a, std_frame.FV_DEFAULT, seeds, prefix, n)
            for a, n in std_frame.ANCHORS_TASK203.items()}


def chunk_list():
    _repo, data, logs, _binbo, yane, anchors = std_frame.paths()
    out = []
    for anchor, nodes in std_frame.ANCHORS_TASK203.items():
        bin_b, eval_b = anchors[anchor]
        for s, tsv in zip(std_frame.SEED_SETS[SET], tsvs(logs, PREFIX)[anchor]):
            out.append((["yane-vs-yane-ex", "--a-bin", yane, "--a-eval", data / "eval_dirs" / NAME,
                         "--a-opt", f"USI_Hash={HASH_MB}", "--a-nodes", std_frame.NODES, "--b-bin", bin_b,
                         "--b-eval", eval_b, "--b-opt", f"USI_Hash={HASH_MB}", "--b-nodes", nodes, "--seed", s,
                         "--games", std_frame.CHUNK, "--opening-plies", "6", "--max-plies", "320"], tsv))
    return out


def raw_rows(paths):
    """Every game row of the TSVs with all columns (t106's loader keeps only result fields)."""
    out = []
    for path in paths:
        lines = path.read_text(encoding="utf-8").splitlines()
        head = next(i for i, l in enumerate(lines) if l.startswith("game\t"))
        cols = lines[head].split("\t")
        out += [dict(zip(cols, l.split("\t"))) for l in lines[head + 1:] if l and l[0].isdigit()]
    return out


def job_seconds():
    """Wall seconds of the Xeon job: chunks.sh written -> DONE written."""
    job = f"{xeon_frame.REMOTE}/jobs/{TAG}"
    out = subprocess.run(["ssh", xeon_frame.HOST, f"stat -c %Y {job}/chunks.sh {job}/DONE"], check=True,
                         capture_output=True, text=True).stdout.split()
    return int(out[1]) - int(out[0])


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "play"
    _repo, _data, logs, *_ = std_frame.paths()
    if cmd == "play":
        xeon_frame.GB_PER_GAME = 0.7   # two engines with a 128 MB hash and a ~64 MB net each
        xeon_frame.run_remote([NAME], chunk_list(), PARALLEL, TAG)
        print("T221_PLAY_DONE", flush=True)
        return
    new, old = tsvs(logs, PREFIX), tsvs(logs, SET)
    same, n, ds, scores = 0, 0, [], {"new": [], "old": []}
    keys = ("result", "reason", "plies", "cand_avg_nodes", "base_avg_nodes")
    for anchor in std_frame.ANCHORS_TASK203:
        rn, _ = t106.combine(new[anchor], std_frame.CHUNK)
        ro, _ = t106.combine(old[anchor], std_frame.CHUNK)
        an, ao = raw_rows(new[anchor]), raw_rows(old[anchor])
        assert len(rn) == len(ro) == len(an) == len(ao) == 800, (anchor, len(rn), len(ro), len(an), len(ao))
        for a, b in zip(an, ao):
            assert a["opening"] == b["opening"] and a["cand_color"] == b["cand_color"]
            n += 1
            same += all(a[k] == b[k] for k in keys)
        pn = np.array([r["score"] for r in rn]).reshape(-1, 2).mean(axis=1)
        po = np.array([r["score"] for r in ro]).reshape(-1, 2).mean(axis=1)
        ds.append(pn - po)
        scores["new"].append(pn)
        scores["old"].append(po)
    d = np.concatenate(ds)
    pn, po = np.concatenate(scores["new"]), np.concatenate(scores["old"])
    secs = job_seconds()
    sec_per_game = secs / n
    ratio = DEFAULT_SEC_PER_GAME / sec_per_game
    diff_elo = float(elo_from_score(pn.mean()) - elo_from_score(po.mean()))
    g = 400.0 / (np.log(10) * po.mean() * (1 - po.mean()))
    se_elo = float(np.std(d, ddof=1) / np.sqrt(len(d)) * g)
    identical = same / n
    if abs(diff_elo) > 2 * se_elo:
        verdict = "HASH_MATTERS"
    elif ratio < 1.3:
        verdict = "NOT_FASTER"
    elif identical >= 0.95:
        verdict = "SAME_GAMES"
    else:
        verdict = "FASTER_DIFFERENT_GAMES"
    out = dict(games=n, identical=identical, job_secs=secs, sec_per_game=sec_per_game, throughput_ratio=ratio,
               f204_score_new=float(pn.mean()), f204_score_old=float(po.mean()), diff_elo=diff_elo, diff_se=se_elo,
               verdict=verdict)
    (logs / "task221_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"T221 {verdict} identical={identical:.3f} throughput x{ratio:.2f} ({sec_per_game:.3f} s/game) "
          f"F204 hash{HASH_MB} - default = {diff_elo:+.1f} +- {1.96 * se_elo:.1f}", flush=True)


if __name__ == "__main__":
    main()
