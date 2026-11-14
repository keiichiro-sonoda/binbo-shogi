#!/usr/bin/env python3
"""Task 194 (v2, 10/26 07:40): more fresh public data, trained in win-rate space (reports/task194_scale.md).

v1 required Task 190 to select a large batch; it did not (KEEP_1024), so the arms use batch 1024, lr 6e-5 (S2's
recipe) and Task 193's win-rate objective (--objective wdl --wdl-lambda 1.0: +14.8 [+1.5, +28.1] over cp at batch
16384). Data: the Suisho5 public training archive cut into 63.95M-record PSV chunks (Task 192, chunk k = records
[k*N, (k+1)*N); chunks 0/1 are the files of Tasks 145/188), read directly (Task 191, --psv-chunks). Constant lr, final
weights, Factorizer, mirror, QAT, --fast; val = the first 200,000 records of the Suisho5 validation file.
Arms (fixed before running), in this order:
  D2w    chunks 0-1  (127.9M)  x 12 epochs = 1.53e9 samples  (S2's data and passes; only the objective differs)
  D8w    chunks 0-7  (511.6M)  x 3         = 1.53e9
  D16w   chunks 0-15 (1023.2M) x 2         = 2.05e9          (descriptive: more data and a little more compute;
         if the first archive volume yields fewer than 16 complete chunks, all of them, still 2 epochs)
Judged raw with the Task 186 yardsticks, pooled 3 sets; each arm goes to whichever of the Xeon / this machine is free.
Rules: D2w - task188_S2 (cp): WDL_HELPS if the 95% CI low > 0 (else WDL_NOT_SHOWN). D8w - D2w: SCALE_HELPS if the
95% CI low > 0 (else SCALE_NOT_SHOWN). Descriptive: every arm - task188_S2, D16w - D8w.
Disk: chunks are pulled from the Xeon only while the data disk keeps >= 20 GB free after the copy and no DISK_LOW flag
is set (scripts/monitor/disk_guard.py); the decoder scratch goes to BINBO_STREAM_SCRATCH if set.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
import xeon_frame  # noqa: E402
from t147_self_relabel_train import export  # noqa: E402

TAG = "task194"
N, REC = 63_950_000, 40
ARMS = {"D2w": (2, 12), "D8w": (8, 3), "D16w": (16, 2)}
S2 = "task188_S2"
BATCH, LR = 1024, "6e-5"
OBJECTIVE = ["--objective", "wdl", "--wdl-lambda", "1.0"]
REMOTE_CHUNKS = f"{xeon_frame.REMOTE}/public/suisho5_chunks"   # under the worker's data directory
MIN_FREE = 20 << 30
LOCAL_PARALLEL = 4   # leave CPU room on the author's desktop (10/26); ~2.45 GB per game
E_CORES = set(range(16, 28))   # the 14700KF's E-cores; P-cores 0-11 stay free, 12-15 are the trainer's


def chunk_dir(data):
    return data / "public/suisho5_chunks"


def remote_table():
    """Complete chunks on the Xeon; waits until Task 192 has written its table (chunks.tsv comes last)."""
    while True:
        got = xeon_frame.ssh(f"cat {REMOTE_CHUNKS}/chunks.tsv", check=False, capture=True)
        if got.returncode == 0:
            rows = [line.split("\t") for line in got.stdout.strip().splitlines()[1:]]
            return {int(r[0]): r[2] for r in rows if int(r[1]) == N}
        print("T194_WAIT for Task 192's chunk table on the Xeon", flush=True)
        time.sleep(600)


def ensure_chunks(data, k, table, ids=None):
    """Local chunk files 0..k-1, or the chunks `ids` (Task 233: 16-31 only); 0/1 link to the Task 145/188 files, the
    rest are pulled from the Xeon, sha256-checked."""
    d = chunk_dir(data)
    d.mkdir(parents=True, exist_ok=True)
    pub = data / "public/nodchip_suisho5_depth9"
    for i, name in ((0, "train_first64m.bin"), (1, "train_second64m.bin")):
        if not (d / f"suisho5_c{i:03d}.bin").exists():
            (d / f"suisho5_c{i:03d}.bin").symlink_to(pub / name)
    ids = list(range(k)) if ids is None else list(ids)
    for i in ids:
        path = d / f"suisho5_c{i:03d}.bin"
        if path.exists():
            continue
        if i not in table:
            raise RuntimeError(f"chunk {i} is not on the Xeon")
        while (data / "run/DISK_LOW").exists() or shutil.disk_usage(d).free < MIN_FREE + N * REC:
            print(f"T194_DISK_WAIT chunk {i} free={shutil.disk_usage(d).free >> 30}GB", flush=True)
            time.sleep(300)
        tmp = path.with_suffix(".part")
        subprocess.run(["rsync", "-a", f"{xeon_frame.HOST}:{REMOTE_CHUNKS}/suisho5_c{i:03d}.bin", str(tmp)], check=True)
        h = hashlib.sha256()
        with open(tmp, "rb") as f:
            for block in iter(lambda: f.read(64 << 20), b""):
                h.update(block)
        if h.hexdigest() != table[i]:
            tmp.unlink()
            raise RuntimeError(f"chunk {i}: sha256 mismatch after the copy")
        os.replace(tmp, path)
        print(f"T194_CHUNK {i} pulled sha256={table[i][:16]}", flush=True)
    return [d / f"suisho5_c{i:03d}.bin" for i in ids]


def train(py, data, logs, repo, env, name, paths, epochs, batch, lr):
    out = data / "models" / name
    if not (out / "history.json").exists():
        while (data / "run/DISK_LOW").exists():
            print(f"T194_DISK_WAIT before training {name}", flush=True)
            time.sleep(300)
        out.mkdir(parents=True, exist_ok=True)
        print(f"=== T194 STAGE train {name} ({len(paths)} chunks x {epochs} epochs) ===", flush=True)
        val = data / "public/nodchip_suisho5_depth9/shuffled.bin"
        t106.run([py, "-m", "trainer.train_nnue", "--out", out, "--psv-chunks", ",".join(map(str, paths)),
                  "--val-psv", f"{val}:0:200000", "--val-every-chunks", str(max(1, len(paths) // 2)),
                  "--qat", "--qat-tie", "--feature-dim", "256", "--hidden-dim", "32", "--batch", str(batch),
                  "--scale-cp", "600", "--lr", lr, "--epochs", str(epochs), *OBJECTIVE, "--factorize", "--augment-mirror",
                  "--mirror-cache", data / t129.MIRROR_CACHE, "--fast", "--checkpoint-minutes", "10", "--resume"],
                 logs / f"{name}.log", cwd=repo, env=env)
        (out / "train_state.pt").unlink(missing_ok=True)   # the resume state is only needed while training
    failures = export(name, out, "nnue_final.pt", data, logs, py, repo, env)
    if failures:
        raise RuntimeError(f"export gate failed: {failures}")


def xeon_reachable():
    try:
        return subprocess.run(["ssh", "-o", "ConnectTimeout=15", "-o", "BatchMode=yes", xeon_frame.HOST, "true"],
                              capture_output=True, timeout=60).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def judge_workers(todo, got, errors, local=True):
    """Two workers share the queue: the Xeon (takes an arm only while it is reachable and its job lock is free) and
    this machine. The author (10/26): the Xeon is not always available, so keep judging here possible, but leave the
    CPU room - at most LOCAL_PARALLEL games, only on the E-cores, at the lowest priority (the worker thread's affinity
    and nice value pass to the games it starts; games play fixed nodes, so this never changes a result)."""
    def xeon():
        while True:
            if not xeon_reachable() or xeon_frame.ssh(f"test -d {xeon_frame.REMOTE}/jobs/.busy", check=False,
                                                      capture=True).returncode == 0:
                if done.is_set() and todo.empty():
                    return
                time.sleep(120)
                continue
            try:
                name = todo.get_nowait()
            except queue.Empty:
                if done.is_set():
                    return
                time.sleep(60)
                continue
            try:
                got[name] = xeon_frame.remote_measure_sets(name)
            except Exception as exc:  # noqa: BLE001
                errors.append((name, exc))

    def local_worker():
        cores = E_CORES & os.sched_getaffinity(0)
        if cores:
            os.sched_setaffinity(0, cores)
        os.nice(19)
        std_frame.t106.PARALLEL = LOCAL_PARALLEL
        while True:
            # the Xeon is ~3x faster: take an arm here only while the Xeon is busy or unreachable (10/26)
            if xeon_reachable() and xeon_frame.ssh(f"test -d {xeon_frame.REMOTE}/jobs/.busy", check=False,
                                                   capture=True).returncode != 0:
                if done.is_set() and todo.empty():
                    return
                time.sleep(120)
                continue
            try:
                name = todo.get(timeout=60)
            except queue.Empty:
                if done.is_set():
                    return
                continue
            try:
                got[name] = std_frame.measure_sets(name)
            except Exception as exc:  # noqa: BLE001
                errors.append((name, exc))

    done = threading.Event()
    threads = [threading.Thread(target=xeon, daemon=True)]
    if local:
        threads.append(threading.Thread(target=local_worker, daemon=True))
    for t in threads:
        t.start()
    return done, threads


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    batch, lr = BATCH, LR
    env = dict(os.environ, PYTHONPATH=str(repo))
    table = {}
    print(f"T194_RECIPE batch {batch} lr {lr} {' '.join(OBJECTIVE)}", flush=True)
    todo, got, errors = queue.Queue(), {}, []
    done, threads = judge_workers(todo, got, errors)
    try:
        for arm in list(ARMS):
            name = f"{TAG}_{arm}"
            if ARMS[arm][0] > 2 and not table:
                table = remote_table()
                ARMS["D16w"] = (min(16, len(table)), 2)
                print(f"T194_TABLE Xeon chunks {sorted(table)}; D16w uses {ARMS['D16w'][0]}", flush=True)
            k, epochs = ARMS[arm]
            paths = ensure_chunks(data, k, table)
            train(py, data, logs, repo, env, name, paths, epochs, batch, lr)
            todo.put(name)
    finally:
        done.set()
    for t in threads:
        t.join()
    if errors or set(got) != {f"{TAG}_{a}" for a in ARMS}:
        raise RuntimeError(f"judging failed: {errors}")
    s2, failures = xeon_frame.remote_measure_sets(S2)
    failures = list(failures)
    res = {a: got[f"{TAG}_{a}"][0] for a in ARMS}
    for a in ARMS:
        failures += got[f"{TAG}_{a}"][1]
    results = {}
    for label, cand, base in (("D2w-S2", "D2w", None), ("D8w-D2w", "D8w", "D2w"), ("D8w-S2", "D8w", None),
                              ("D16w-D8w", "D16w", "D8w"), ("D16w-S2", "D16w", None)):
        total, per, per_set, bad = std_frame.delta_sets(res[cand], s2 if base is None else res[base], label)
        failures += bad
        results[label] = {"pooled": total, "per_anchor": per, "per_set": per_set}
        print(f"T194_DELTA {label} pooled={total['delta_elo']:+.2f} ci={[round(v, 2) for v in total['ci95']]} "
              + " ".join(f"{a}={d['delta_elo']:+.1f}" for a, d in per.items()), flush=True)
    objective = "WDL_HELPS" if results["D2w-S2"]["pooled"]["ci95"][0] > 0 else "WDL_NOT_SHOWN"
    scale = "SCALE_HELPS" if results["D8w-D2w"]["pooled"]["ci95"][0] > 0 else "SCALE_NOT_SHOWN"
    verdict = "INVALID" if failures else f"{objective} {scale}"
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "recipe": [batch, lr, OBJECTIVE],
                                                          "results": results, "failures": failures},
                                                         indent=1, default=str), encoding="utf-8")
    print(f"T194_VERDICT {verdict} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
