#!/usr/bin/env python3
"""Task 228 (docs/PROJECT_MAP.md X03b): grow an NNUE from a seeded random init with nothing but its own search
(reports/task228_zero.md).

gen 0 is the trainer's seeded random init (the trainer run with 0 epochs: no update touches the weights). Generation k:
  1. self-play of gen k-1 against itself (t153: GAMES games, NODES nodes per move, random opening plies 6-16, no eval
     adjudication: games end by mate, declaration, repetition or MAX_PLY)
  2. quiescence leaves with gen k-1 (t153 qs), cache with HOLDOUT of the games as validation (t153 assemble, no
     shared public validation)
  3. train from gen k-1 on generation k's games only: wdl objective, lambda 0.5 (half search value, half game result),
     the base recipe's flags otherwise, LR, EPOCHS
  4. export + 0cp gate, then gen k vs gen k-1 at NODES (descriptive; MATCH_GAMES games)
No existing evaluation function enters any step: the nn.bin template only supplies YaneuraOu's header hashes, and the
public cache read by the 0-epoch init run contributes nothing to the weights.

    taskset -c 0-11,16-27 nice -n 19 python t228_zero.py run 2026-10-30T10:00   (stops at the deadline; resumable)
    python t228_zero.py smoke                                                    (tool check in work/task228_smoke)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
from t098_pipeline import load_yane_tsv  # noqa: E402
from t147_self_relabel_train import export  # noqa: E402

TAG = "task228"
NODES = 10_000
GAMES = 4_000            # per generation (fixed in the report before the run)
MAX_PLY = 320
HOLDOUT = 0.05
LR, EPOCHS, BATCH = "3e-4", 2, 1024   # v1 (gens 1-10); v2 below
# v2 (from gen 12, the author 10/30 01:15: change course when it stalls; Codex + a subagent consulted): each generation
# trains 1 epoch on the train rows of the last WINDOW generations (validation = the newest generation's held-out games)
# with a per-generation warmup + cosine LR (Adam restarts every generation); the peak halves after two generations in a
# row whose training made validation worse than the untrained (previous-generation) weights. Every generation also plays
# a frozen generation (parent-vs-child Elo inflates and must not be summed), and every 5th an older one.
V2_FROM = 12
V2_PEAK_LR, V2_EPOCHS, WINDOW = 1e-4, 1, 8
V2_SCHEDULE = ["--lr-schedule", "cosine-updates", "--lr-warmup-updates", "100", "--lr-min-frac", "0.1"]
ANCHOR_GEN, ANCHOR_CHUNK_GAMES = 10, 20        # 480 games every generation
OLD_GEN, OLD_EVERY = 5, 5                      # 240 games every 5th generation
# v3 (03:45, growth on the external yardstick slowed from ~+28 to ~+8 Elo per generation and the halving kept shrinking
# the LR; Codex consulted again): the peak LR fixed at V3_PEAK_LR (no more halving: the test favours the untrained net),
# the frozen opponent moved up to gen 20 (gen 10 was at 0.91), and the matches (parent and frozen) only every
# V3_MATCH_EVERY-th generation so the time goes to self-play. Self-play nodes stay at NODES for now (V3_NODES).
V3_FROM = 32
V3_NODES = 10_000        # self-play only; every match stays at NODES
V3_PEAK_LR = 2.5e-5
V3_ANCHOR_GEN, V3_MATCH_EVERY = 20, 4
# v4 (05:00, the rule written down with v3): from gen 32 to gen 44 the external yardstick stayed flat (tanuki- 3,000
# nodes -285 ... -245, 1,000 nodes +137 ... +108) and so did the frozen gen 20 (+243 ... +249), so self-play searches
# V4_NODES per move from V4_FROM on. Everything else (LR, window, matches at NODES) stays as in v3.
V4_FROM = 45
V4_NODES = 20_000
# v5 (06:50, gen 54 missed the v4 rule; Codex and a subagent consulted a third time): the net memorizes its own games
# (train loss 0.043 against 0.061 on the newest held-out games, ~57 rows share one result, ~32k games in the window), so
# the limit is the number of independent games, not the search depth. Self-play V5_NODES x V5_GAMES (about 2x the
# games per hour), window V5_WINDOW, and the update count capped at V5_MAX_STEPS (as many as v4) on a different random
# subsample of the window every generation (trainer seed INIT_SEED + k), so each row is reused about half as often.
# LR and matches (NODES) as in v3. V5_PARENT: the parent of gen V5_FROM when the offline A/B at g054 picked a retrain.
V5_FROM = 56
V5_NODES, V5_GAMES = 5_000, 8_000
V5_WINDOW, V5_MAX_STEPS = 10, 1_800
V5_PARENT = None
V5_RETRAIN = None        # (epochs, peak LR) of the A/B arm when it won; then no update cap
# v6 (10/30 11:50, the day run; Codex and a subagent consulted a fourth time): tanuki- 3,000 nodes flat around -95 from
# gen 66 to 82 and training made the newest held-out games worse in 10 of 13 generations from gen 70. Growth stopped
# when the window became all-v5 (the games in it stopped growing), so the window doubles to V6_WINDOW (the kept caches
# of gens 66-73 come back from keep_all) at the same update count: each row is drawn half as often per generation and
# a generation sees twice the games. Self-play, LR and matches as in v5.
# v7 (the fallback written down with v6, off until the rule in the report says so): 2,500 nodes x 16,000 games, window
# 10 (Codex's plan: twice the fresh games per generation, each row used about half as often over its life).
V6_FROM, V6_WINDOW = 85, 20
V7_FROM = None
V7_NODES, V7_GAMES, V7_WINDOW = 2_500, 16_000, 10
INIT_SEED = 20260621     # the trainer's default seed
MATCH_GAMES_PER_CHUNK = 10
PROCS = 24               # CPUs 0-11 and 16-27 (the author, 10/30: at night the P-cores may be used too)
TRAIN_CPUS = "12-15"
NET = ["--qat", "--qat-tie", "--feature-dim", "256", "--hidden-dim", "32", "--scale-cp", "600", "--factorize",
       "--augment-mirror", "--fast", "--lazy-ft-adam"]


def name(k, smoke=False):
    """docs/MODELS.md §1: every generation is a base from scratch (role base, g = generation); the smoke run is chk."""
    return f"{TAG}_{'chk' if smoke else 'base'}_g{k:03d}"


def gen0(py, data, logs, repo, env, smoke):
    """The seeded random init, exported. The trainer needs a cache to start; with --epochs 0 it only initializes."""
    nm = name(0, smoke)
    out = data / "models" / nm
    if not (out / "nnue_final.pt").exists():
        out.mkdir(parents=True, exist_ok=True)
        pub = data / "caches/public_suisho5_val7m"
        t106.run([py, "-m", "trainer.train_nnue", pub, "--out", out, *NET, "--batch", BATCH, "--lr", LR,
                  "--objective", "wdl", "--wdl-lambda", "0.5", "--mirror-cache", data / t129.MIRROR_CACHE,
                  "--epochs", "0", "--seed", INIT_SEED, "--limit-train", "4096",
                  "--compact-cache", data / "caches/public_suisho5_val7m_compact"], logs / f"{nm}.log", cwd=repo, env=env)
    bad = export(nm, out, "nnue_final.pt", data, logs, py, repo, env)
    if bad:
        raise RuntimeError(f"export gate failed: {bad}")


def generation(k, py, data, logs, repo, env, work_root, games, smoke):
    prev, nm = name(k - 1, smoke), name(k, smoke)
    v5 = not smoke and k >= V5_FROM
    if v5 and k == V5_FROM and V5_PARENT:
        prev = V5_PARENT
    v6 = not smoke and k >= V6_FROM
    v7 = v6 and V7_FROM is not None and k >= V7_FROM
    if v5:
        games = V7_GAMES if v7 else V5_GAMES
    window = V7_WINDOW if v7 else V6_WINDOW if v6 else V5_WINDOW if v5 else WINDOW
    ev = data / "eval_dirs" / prev
    work = work_root / f"g{k:03d}"
    cache, comp = work / "cache", work / "cache_compact"
    gen = repo / "experiments/alphazero/t153_selfplay_gen.py"
    v2, v3 = not smoke and k >= V2_FROM, not smoke and k >= V3_FROM
    v4 = not smoke and k >= V4_FROM
    nodes, anchor_gen = ((V7_NODES if v7 else V5_NODES if v5 else V4_NODES if v4 else V3_NODES, V3_ANCHOR_GEN) if v3
                         else (NODES, ANCHOR_GEN))
    t0 = time.time()
    if not (cache / "meta.json").exists():
        t106.run([py, "-B", gen, "gen", "--games", games, "--depth", "99", "--nodes-cap", nodes, "--procs", PROCS,
                  "--out", work, "--eval-limit", "32000", "--max-ply", MAX_PLY, "--eval-dir", ev,
                  "--seed", 22_800_000 + k], logs / f"{nm}_gen.log", cwd=repo, env=env)
        t106.run([py, "-B", gen, "qs", "--work", work, "--procs", PROCS, "--eval-dir", ev],
                 logs / f"{nm}_qs.log", cwd=repo, env=env)
        t106.run([py, "-B", gen, "assemble", "--work", work, "--out", cache, "--holdout-fraction", HOLDOUT],
                 logs / f"{nm}_assemble.log", cwd=repo, env=env)
    if not (comp / "compact.json").exists():
        t106.run([py, "-B", "-m", "trainer.compact_cache", cache, comp], logs / f"{nm}_compact.log", cwd=repo, env=env)
    state_path = work_root / "lr_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else dict(peak=V2_PEAK_LR, fails=0)
    if v3:
        state["peak"] = V3_PEAK_LR
    lr, epochs = (f"{state['peak']:g}", V2_EPOCHS) if v2 else (LR, EPOCHS)
    if v5 and V5_RETRAIN:
        epochs, lr = V5_RETRAIN[0], f"{V5_RETRAIN[1]:g}"
    sched = V2_SCHEDULE if v2 else []
    keep(work_root, k, cache)
    if v2:
        cache, comp = window_cache(work_root, k, window, full=v6), work_root / "win" / f"g{k:03d}_compact"
        if not (comp / "compact.json").exists():
            t106.run([py, "-B", "-m", "trainer.compact_cache", cache, comp], logs / f"{nm}_wcompact.log", cwd=repo,
                     env=env)
    t_data = time.time() - t0
    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    out = data / "models" / nm
    if not (out / "history.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        t106.run(["taskset", "-c", TRAIN_CPUS, py, "-m", "trainer.train_nnue", cache, "--out", out, *NET,
                  "--batch", BATCH, "--lr", lr, *sched, "--epochs", epochs, "--objective", "wdl", "--wdl-lambda", "0.5",
                  "--mirror-cache", data / t129.MIRROR_CACHE, "--init-weights",
                  data / "models" / prev / "nnue_final.pt", "--eval-npy", cache / "labels",
                  "--limit-train", meta["n_train"], "--compact-cache", comp,
                  *(["--max-steps", V5_MAX_STEPS, "--seed", INIT_SEED + k] if v5 and not V5_RETRAIN else [])], logs / f"{nm}.log", cwd=repo,
                 env=env)
        (out / "nnue_best.pt").unlink(missing_ok=True)
        (out / "train_state.pt").unlink(missing_ok=True)
    bad = export(nm, out, "nnue_final.pt", data, logs, py, repo, env)
    if bad:
        raise RuntimeError(f"export gate failed: {bad}")
    t_train = time.time() - t0 - t_data
    play = not v3 or k % V3_MATCH_EVERY == 0
    match = h2h(nm, prev, k, data, logs, repo, env, smoke) if play else None
    anchor = (h2h(nm, name(anchor_gen), k, data, logs, repo, env, smoke, chunk_games=ANCHOR_CHUNK_GAMES, seed0=22_820_000)
              if v2 and play else None)
    older = (h2h(nm, name(OLD_GEN), k, data, logs, repo, env, smoke, seed0=22_830_000)
             if v2 and not v3 and k % OLD_EVERY == 0 else None)
    h = json.loads((out / "history.json").read_text(encoding="utf-8"))
    worse = h["history"][-1]["val_loss"] > h["init_val_loss"]
    if v2 and not v3:
        state["fails"] = state["fails"] + 1 if worse else 0
        if state["fails"] >= 2:
            state.update(peak=state["peak"] / 2, fails=0)
            print(f"T228_LR_HALVED peak={state['peak']:g} after gen {k}", flush=True)
    if v2:
        state_path.write_text(json.dumps(state), encoding="utf-8")
    hist = json.loads((out / "history.json").read_text(encoding="utf-8"))["history"]
    played = [json.loads(g.read_text(encoding="utf-8")) for g in (work / "games").glob("game_*.json")]
    reasons = dict(end_reasons=dict(Counter(g["reason"] for g in played)),
                   mean_plies=sum(len(g["moves"]) for g in played) / max(1, len(played)),
                   black_win=sum(g["winner"] == 0 for g in played) / max(1, len(played)))
    row = dict(gen=k, name=nm, recipe="v7" if v7 else "v6" if v6 else "v5" if v5 else "v4" if v4 else "v3" if v3 else "v2" if v2 else "v1", selfplay_nodes=nodes, parent=prev, anchor_gen=anchor_gen, lr=lr, epochs=epochs, window=meta.get("window"),
               anchor=anchor, older=older, init_val_loss=h["init_val_loss"], train_made_val_worse=worse, games=games, n_train=meta["n_train"], n_val=meta.get("n_val"),
               counts=meta.get("counts"), val_loss=[h["val_loss"] for h in hist], data_s=t_data, train_s=t_train,
               total_s=time.time() - t0, match=match, when=datetime.now().isoformat(timespec="seconds"), **reasons)
    # the games / leaves are rebuilt by a rerun of this generation only; keep the cache of the last two generations
    for d in (work / "games", work / "qs"):
        shutil.rmtree(d, ignore_errors=True)
    old = work_root / f"g{k - 2:03d}"
    for d in (old / "cache", old / "cache_compact", work_root / "win" / f"g{k - 1:03d}",
              work_root / "win" / f"g{k - 1:03d}_compact", work_root / "keep" / f"g{k - window - 1:03d}"):
        shutil.rmtree(d, ignore_errors=True)
    return row


def keep(work_root, k, cache):
    """Hard links of generation k's cache under keep/ (the window reads them after the working copy is gone)."""
    dst = work_root / "keep" / f"g{k:03d}" / "cache"
    if not (dst / "meta.json").exists():
        shutil.rmtree(dst, ignore_errors=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-al", str(cache), str(dst)], check=True)


def window_cache(work_root, k, window=WINDOW, full=False):
    """One cache dir: the train rows of the kept generations k-window+1..k, and generation k's validation games.
    full: every generation of the window must be kept (v6 on; the older ones are linked back from keep_all by hand)."""
    out = work_root / "win" / f"g{k:03d}"
    if (out / "meta.json").exists():
        return out
    gens = [j for j in range(max(1, k - window + 1), k + 1) if (work_root / "keep" / f"g{j:03d}/cache/meta.json").exists()]
    if k not in gens:
        raise RuntimeError(f"generation {k} cache missing from keep/")
    if full and len(gens) != window:
        raise RuntimeError(f"window of generation {k} incomplete: {gens}")
    src = [work_root / "keep" / f"g{j:03d}" / "cache" for j in gens]
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "labels").mkdir(parents=True)
    for key in ("indices", "evals", "wdl", "game_ids", "plies"):
        np.save(tmp / f"train_{key}.npy", np.concatenate([np.load(s / f"train_{key}.npy") for s in src]))
        shutil.copy2(src[-1] / f"val_{key}.npy", tmp / f"val_{key}.npy")
    np.save(tmp / "labels/train_dlshogi_evals.npy",
            np.concatenate([np.load(s / "labels/train_dlshogi_evals.npy") for s in src]))
    shutil.copy2(src[-1] / "labels/val_dlshogi_evals.npy", tmp / "labels/val_dlshogi_evals.npy")
    meta = json.loads((src[-1] / "meta.json").read_text(encoding="utf-8"))
    n = sum(json.loads((s / "meta.json").read_text(encoding="utf-8"))["n_train"] for s in src)
    meta.update(n_train=n, window=gens, window_note="train rows of these generations' kept caches; val = the last one's")
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    lm = json.loads((src[-1] / "labels/meta.json").read_text(encoding="utf-8"))
    lm.update(train=n, cache=str(out))
    (tmp / "labels/meta.json").write_text(json.dumps(lm, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    return out


def h2h(a, b, k, data, logs, repo, env, smoke, chunk_games=MATCH_GAMES_PER_CHUNK, seed0=22_810_000):
    """a vs b at NODES each, PROCS chunks of chunk_games games (colours alternate)."""
    _repo, _data, _logs, binbo, yane, _anchors = std_frame.paths()
    chunks = 2 if smoke else PROCS
    tsvs = [logs / f"{TAG}_h2h_{a}_vs_{b}_c{i:02d}.tsv" for i in range(chunks)]
    cmds = [[binbo, "yane-vs-yane-ex", "--a-bin", yane, "--a-eval", data / "eval_dirs" / a, "--a-opt", "USI_Hash=16",
             "--a-nodes", NODES, "--b-bin", yane, "--b-eval", data / "eval_dirs" / b, "--b-opt", "USI_Hash=16",
             "--b-nodes", NODES, "--seed", seed0 + 100 * k + i, "--games", chunk_games,
             "--opening-plies", "6", "--max-plies", str(MAX_PLY)] for i in range(chunks)]
    procs = []
    for cmd, tsv in zip(cmds, tsvs):
        if t106.complete(tsv):
            continue
        handle = open(tsv, "w", encoding="utf-8")
        procs.append((subprocess.Popen([str(c) for c in cmd], cwd=repo, env=env, stdout=handle,
                                       stderr=subprocess.STDOUT), handle, tsv))
    for p, handle, tsv in procs:
        rc = p.wait()
        handle.close()
        if rc != 0:
            raise RuntimeError(f"match failed rc={rc}: {tsv}")
    rows = [r for t in tsvs for r in load_yane_tsv(t)]
    n = len(rows)
    w = sum(r["score"] == 1.0 for r in rows)
    d = sum(r["score"] == 0.5 for r in rows)
    s = (w + 0.5 * d) / n
    sd = math.sqrt(sum((r["score"] - s) ** 2 for r in rows) / max(1, n - 1) / n)

    def elo(p):
        p = min(max(p, 0.5 / n), 1 - 0.5 / n)
        return -400 * math.log10(1 / p - 1)

    res = dict(games=n, w=w, d=d, l=n - w - d, score=s, elo=elo(s), ci95=[elo(s - 1.96 * sd), elo(s + 1.96 * sd)])
    print(f"T228_H2H {a} vs {b}: +{w} ={d} -{n - w - d} score {s:.3f} elo {res['elo']:+.0f} "
          f"[{res['ci95'][0]:+.0f}, {res['ci95'][1]:+.0f}]", flush=True)
    return res


def watchdog(deadline):
    """Hard stop at the deadline: the whole process group (self-play engines, trainer, matches)."""
    time.sleep(max(0.0, deadline - time.time()))
    print(f"T228_DEADLINE {datetime.now():%F %T}: stopping the process group", flush=True)
    os.killpg(0, signal.SIGTERM)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    smoke = cmd == "smoke"
    if not smoke:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                               cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    work_root = data / "work" / (f"{TAG}_smoke" if smoke else TAG)
    work_root.mkdir(parents=True, exist_ok=True)
    gen0(py, data, logs, repo, env, smoke)
    if smoke:
        print(json.dumps(generation(1, py, data, logs, repo, env, work_root, 48, True), indent=1), flush=True)
        print("T228_SMOKE_DONE", flush=True)
        return
    deadline = datetime.fromisoformat(sys.argv[2]).timestamp()
    if os.getpgrp() != os.getpid():
        raise RuntimeError("run under setsid: the deadline stops the whole process group")
    threading.Thread(target=watchdog, args=(deadline,), daemon=True).start()
    path = logs / f"{TAG}_gens.jsonl"
    done = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    k = len(done) + 1
    last = done[-1]["total_s"] if done else None
    while True:
        if last is not None and time.time() + 1.2 * last > deadline:
            print(f"T228_STOP before gen {k}: the last generation took {last / 60:.0f} min", flush=True)
            break
        if (data / "run/DISK_LOW").exists() or shutil.disk_usage(data).free < 15e9:
            print(f"T228_STOP before gen {k}: disk", flush=True)
            break
        row = generation(k, py, data, logs, repo, env, work_root, GAMES, False)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"T228_GEN {k} rows={row['n_train']} val_loss={row['val_loss'][-1]:.5f} "
              f"min={row['total_s'] / 60:.1f} h2h={(row['match'] or {}).get('elo', float('nan')):+.0f} "
              f"vs_g{row['anchor_gen']:03d}={(row['anchor'] or {}).get('elo', float('nan')):+.0f} worse={row['train_made_val_worse']}", flush=True)
        last, k = row["total_s"], k + 1
    print("T228_DONE", flush=True)


if __name__ == "__main__":
    main()
