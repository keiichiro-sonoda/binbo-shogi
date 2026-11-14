#!/usr/bin/env python3
"""Task 261 §1: describe one self-play generation (descriptive only, decides nothing).

Usage: t261_describe.py <games_dir> [--procs N]
Prints one JSON line: games, end reasons, winners (black score), game length, and the number of
distinct positions (board + side to move + hands) after 20 and 40 plies among the games that reached them.
Reads the task153-selfplay-v1 records written by t153_selfplay_gen.py (moves from the start position).
"""
import argparse
import json
import os
import statistics
import sys
from collections import Counter
from multiprocessing import Pool

import cshogi

PLIES = (20, 40)


def one(path):
    with open(path, encoding="utf-8") as f:
        g = json.load(f)
    assert g["format"] == "task153-selfplay-v1", path
    board, keys = cshogi.Board(), {}
    for i, mv in enumerate(g["moves"]):
        if i in PLIES:
            keys[i] = " ".join(board.sfen().split()[:3])
        board.push_usi(mv)
    n = len(g["moves"])
    if n in PLIES:
        keys[n] = " ".join(board.sfen().split()[:3])
    return n, g["winner"], g["reason"], len(g["random_plies"]), keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    paths = sorted(os.path.join(a.games, p) for p in os.listdir(a.games) if p.startswith("game_") and p.endswith(".json"))
    with Pool(a.procs) as pool:
        res = pool.map(one, paths, chunksize=256)
    lengths = sorted(r[0] for r in res)
    winners = Counter(r[1] for r in res)
    reasons = Counter(r[2] for r in res)
    distinct = {}
    for k in PLIES:
        seen = [r[4][k] for r in res if k in r[4]]
        distinct[k] = dict(reached=len(seen), distinct=len(set(seen)), ratio=round(len(set(seen)) / max(1, len(seen)), 4))
    games = len(res)
    q = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))]
    out = dict(games_dir=a.games, games=games, reasons=dict(reasons.most_common()),
               black_wins=winners[0], white_wins=winners[1], draws=winners[-1],
               black_score=round((winners[0] + 0.5 * winners[-1]) / games, 4),
               length=dict(mean=round(statistics.fmean(lengths), 2), median=statistics.median(lengths),
                           p10=q(0.10), p90=q(0.90), max=lengths[-1]),
               random_plies_mean=round(statistics.fmean(r[3] for r in res), 3),
               distinct_after=distinct)
    print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
