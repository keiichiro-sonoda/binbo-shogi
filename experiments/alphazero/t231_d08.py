#!/usr/bin/env python3
"""Task 231 (D08): drop decided positions (|score| > 2000 cp) from the 256 base (reports/task231_d08_drop_decided.md).

Every base flag as task200_D16w_lazy (t219_wide.base_args, chunks 0-15 x 4 ranges, 2 epochs) plus
--psv-max-abs-cp 2000 (trainer, Task 231); the F204 finish unchanged (t202_finish.train). Arms:
    s1  task231_base_drop2000cp    / task231_fin_drop2000cp       filter, the default trainer seed (= D16w_lazy, F204)
    n2  task231_base_s2            / task231_fin_s2               no filter, trainer seed 2 (base and finish)
    s2  task231_base_drop2000cp_s2 / task231_fin_drop2000cp_s2    filter, trainer seed 2
Judging plays on this PC (the author, 10/30 night: CPU 0-11 and 16-27 at nice 19; games play fixed nodes, so the
machine never changes a result), as many games as memory allows.

    python t231_d08.py speed          ABBA on one 16M-row range (no filter / filter / filter / no filter); exits 3
                                      (NO_SPEEDUP, the task ends) unless the filter trains >= 1.2x faster
    python t231_d08.py precheck       kept rows per range of chunks 0-15 and the expected updates
    python t231_d08.py base ARM       train and export ARM's base;  finish ARM: the F204 finish on it
    python t231_d08.py l8 s1          cheap judgment (local); fin - F204 <= -30 ends the task
    python t231_d08.py full ARM       full judgment (local, 3 sets x 2 anchors x 800 = 4,800 games)
    python t231_d08.py decide1        stage 1 classification and whether stage 2 runs
    python t231_d08.py decide2        stage 2: per-seed differences, their mean and the adoption rule
"""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t229_prod_ratio as t229  # noqa: E402
from t103_absolute import BOOTSTRAP_SAMPLES, PAIRED_SEED, elo_from_score  # noqa: E402
from t147_self_relabel_train import export  # noqa: E402
from t194_scale import ensure_chunks  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task231"
MAX_ABS = 2000
FILTER = ["--psv-max-abs-cp", str(MAX_ABS)]
SEED2 = 20260622                     # the trainer's default (D16w_lazy, F204) is 20260621
ARMS = {"s1": (f"{TAG}_base_drop2000cp", f"{TAG}_fin_drop2000cp", FILTER, []),
        "n2": (f"{TAG}_base_s2", f"{TAG}_fin_s2", ["--seed", str(SEED2)], ["--seed", str(SEED2)]),
        "s2": (f"{TAG}_base_drop2000cp_s2", f"{TAG}_fin_drop2000cp_s2", [*FILTER, "--seed", str(SEED2)],
               ["--seed", str(SEED2)])}
REF, REF_BASE = "task205_F204", "task200_D16w_lazy"
DROP_L8 = -30.0                      # docs/evaluation_protocol.md
MIN_SPEEDUP = 1.2
STAGE2_STOP_UPPER = -10.0            # stage 1 CI upper below this ends the task
MARGIN, SEED_FLOOR = -10.0, -15.0    # stage 2 adoption
LOCAL_CPUS = set(range(0, 12)) | set(range(16, 28))
GB_PER_GAME = {1: 2.6, 8: 0.6}


def specs(data):
    return ranges(ensure_chunks(data, 16, {}), 4)


def dirty_guard(repo):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")


def speed(data, logs, py, repo, env):
    spec = ranges([ensure_chunks(data, 3, {})[2]], 4)[:1]   # chunk 2's first 15,987,500 rows (as Tasks 219, 225, 226)
    runs = []
    for i, filt in enumerate((False, True, True, False)):
        out = data / "work" / TAG / "speed" / f"{i}_{'drop' if filt else 'all'}"
        load = os.getloadavg()[0]
        wall = None
        if not (out / "history.json").exists():
            wall = w.run_train(py, logs, repo, env, out, w.base_args(data, spec, 1, FILTER if filt else []),
                               f"{TAG}_speed_{i}")
        hist = json.loads((out / "history.json").read_text(encoding="utf-8"))
        runs.append(dict(run=i, filter=filt, train_secs=hist["history"][-1]["train_secs"], wall_secs=wall,
                         updates=hist.get("updates"), load1_before=load, load1_after=os.getloadavg()[0]))
        print(f"T231_SPEED {runs[-1]}", flush=True)
    med = lambda f: statistics.median(r["train_secs"] for r in runs if r["filter"] == f)
    speedup = med(False) / med(True)
    res = dict(runs=runs, speedup=speedup, min_speedup=MIN_SPEEDUP, go=speedup >= MIN_SPEEDUP)
    (logs / f"{TAG}_speed.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"T231_SPEEDUP {speedup:.2f}x ({'GO' if res['go'] else 'NO_SPEEDUP'}, needs >= {MIN_SPEEDUP})", flush=True)
    if not res["go"]:
        raise SystemExit(3)


def precheck(data, logs):
    """Kept rows (|score| <= MAX_ABS, int32 abs) per range, read from the PSV score field (bytes 32-33)."""
    out, block = [], 4_000_000
    for spec in specs(data):
        path, lo, hi = spec.rsplit(":", 2)
        lo, hi = int(lo), int(hi)
        kept = 0
        with open(path, "rb") as f:
            mm = np.memmap(f, dtype=np.uint8, mode="r").reshape(-1, 40)
            for a in range(lo, hi, block):
                b = min(hi, a + block)
                score = np.ascontiguousarray(mm[a:b, 32:34]).view("<i2").ravel().astype(np.int32)
                kept += int((np.abs(score) <= MAX_ABS).sum())
            del mm
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)   # do not leave 41 GB in the page cache
        out.append(dict(spec=spec, rows=hi - lo, kept=kept, frac=kept / (hi - lo), updates=math.ceil(kept / 1024)))
        print(f"T231_PRECHECK {Path(path).name}:{lo}:{hi} kept {kept:,}/{hi - lo:,} = {kept / (hi - lo):.4f}", flush=True)
    rows, kept = sum(r["rows"] for r in out), sum(r["kept"] for r in out)
    res = dict(max_abs_cp=MAX_ABS, ranges=out, rows=rows, kept=kept, frac=kept / rows,
               expected_updates_2_epochs=2 * sum(r["updates"] for r in out),
               full_updates_2_epochs=2 * sum(math.ceil(r["rows"] / 1024) for r in out))
    (logs / f"{TAG}_precheck.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"T231_PRECHECK_TOTAL kept {kept:,}/{rows:,} = {kept / rows:.4f}; updates {res['expected_updates_2_epochs']:,} "
          f"(no filter {res['full_updates_2_epochs']:,})", flush=True)


def base(arm, data, logs, py, repo, env):
    name, _, extra, _ = ARMS[arm]
    out = data / "models" / name
    if not (out / "history.json").exists():
        secs = w.run_train(py, logs, repo, env, out, w.base_args(data, specs(data), 2, extra), name)
        print(f"T231_BASE_TRAINED {arm} wall_h={secs / 3600:.2f}", flush=True)
    hist = json.loads((out / "history.json").read_text(encoding="utf-8"))
    if "--psv-max-abs-cp" in extra:
        want = json.loads((logs / f"{TAG}_precheck.json").read_text(encoding="utf-8"))["expected_updates_2_epochs"]
        if hist.get("updates") != want:
            raise RuntimeError(f"{name}: {hist.get('updates')} updates, the precheck expects {want}")
    failures = export(name, out, "nnue_final.pt", data, logs, py, repo, env)
    if failures:
        raise RuntimeError(f"export gate failed: {failures}")
    print(f"T231_BASE_DONE {arm} updates={hist.get('updates')}", flush=True)


def play_local(names, div):
    """Local judging: CPU 0-11 and 16-27 at nice 19, as many games at once as available memory allows."""
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    os.sched_setaffinity(0, LOCAL_CPUS & os.sched_getaffinity(0) or os.sched_getaffinity(0))
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    avail_gb = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 2 ** 20
    t106.PARALLEL = max(1, min(len(LOCAL_CPUS) - 4, int((avail_gb - 4) / GB_PER_GAME[div])))
    chunks = [c for n in names for c in w.chunk_list(n, div, engine=yane)]
    print(f"T231_PLAY {names} div={div} parallel={t106.PARALLEL} (MemAvailable {avail_gb:.1f} GB)", flush=True)
    t106.run_chunks([[binbo, *c] for c, _ in chunks], [t for _, t in chunks], dict(os.environ), repo)


def frames(logs, name, prefix, div):
    """{set: {anchor: rows}}; stops on illegal / engine-failure / error games or a frame that is not 800 games
    (t229.checked_frames, Codex review 10/30)."""
    return t229.checked_frames(logs, name, prefix, which={a: n // div for a, n in std_frame.ANCHORS_TASK203.items()})


def delta(logs, a, b, prefix, div, label):
    total, per, _ps, bad = std_frame.delta_sets(frames(logs, a, prefix, div), frames(logs, b, prefix, div), label)
    if bad:
        raise RuntimeError(f"{label}: arms do not pair: {bad}")
    print(f"T231_DELTA {label} {total['delta_elo']:+.1f} [{total['ci95'][0]:+.1f}, {total['ci95'][1]:+.1f}] "
          + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items()), flush=True)
    return dict(pooled=total, per_anchor=per)


def pairs(logs, name):
    fr = frames(logs, name, "", 1)
    rows = [r for s in std_frame.SEED_SETS for a in std_frame.ANCHORS_TASK203 for r in fr[s][a]]
    return np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1), [(r["opening"], r["color"]) for r in rows]


def joint(logs):
    """Stage 2: d1 = fin_drop2000cp - F204 (seed 1), d2 = fin_drop2000cp_s2 - fin_s2 (seed 2), on the same openings;
    the mean of the two and one bootstrap over shared opening pairs (fixed seed) for d1, d2 and their mean."""
    (p1, k1), (q1, l1) = pairs(logs, ARMS["s1"][1]), pairs(logs, REF)
    (p2, k2), (q2, l2) = pairs(logs, ARMS["s2"][1]), pairs(logs, ARMS["n2"][1])
    if not (k1 == l1 == k2 == l2):
        raise RuntimeError("the four frames do not share openings and colours")
    elo = lambda s: 400.0 * np.log10(s / (1 - s))
    point = [elo_from_score(p1.mean()) - elo_from_score(q1.mean()), elo_from_score(p2.mean()) - elo_from_score(q2.mean())]
    rng = np.random.default_rng(PAIRED_SEED)
    n, ds = len(p1), []
    for start in range(0, BOOTSTRAP_SAMPLES, 5_000):
        idx = rng.integers(0, n, size=(min(5_000, BOOTSTRAP_SAMPLES - start), n))
        c = lambda v: np.clip(v[idx].mean(axis=1), 1e-9, 1 - 1e-9)
        d1, d2 = elo(c(p1)) - elo(c(q1)), elo(c(p2)) - elo(c(q2))
        ds.append(np.stack([d1, d2, (d1 + d2) / 2]))
    ds = np.concatenate(ds, axis=1)
    ci = [[float(x) for x in np.percentile(ds[i], [2.5, 97.5])] for i in range(3)]
    return dict(d1=dict(point=point[0], ci95=ci[0]), d2=dict(point=point[1], ci95=ci[1]),
                mean=dict(point=sum(point) / 2, ci95=ci[2]), n_pairs=n, bootstrap_seed=PAIRED_SEED)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    env = dict(os.environ, PYTHONPATH=str(repo))
    cmd, arm = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    if cmd in ("speed", "base", "finish"):
        dirty_guard(repo)
    if cmd == "speed":
        speed(data, logs, py, repo, env)
    elif cmd == "precheck":
        precheck(data, logs)
    elif cmd == "base":
        base(arm, data, logs, py, repo, env)
    elif cmd == "finish":
        from t202_finish import train

        b, f, _, fextra = ARMS[arm]
        train(py, data, logs, repo, env, f, data / "work/task205/F204.json", b, fextra)
        print(f"T231_FINISH_DONE {arm}", flush=True)
    elif cmd == "l8":
        b, f, _, _ = ARMS[arm]
        play_local([f, b], 8)
        res = {"fin-F204 L8": delta(logs, f, REF, "L8", 8, f"{f} - F204 L8"),
               "base-D16w_lazy L8": delta(logs, b, REF_BASE, "L8", 8, f"{b} - D16w_lazy L8")}
        point = res["fin-F204 L8"]["pooled"]["delta_elo"]
        res["l8_rule"] = "DROP" if point <= DROP_L8 else "GO"
        (logs / f"{TAG}_l8_{arm}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"T231_L8_RULE {arm} {res['l8_rule']} ({point:+.1f}, drop at <= {DROP_L8})", flush=True)
        if res["l8_rule"] == "DROP":
            raise SystemExit(4)
    elif cmd == "full":
        play_local([ARMS[arm][1]], 1)
        print(f"T231_FULL_DONE {arm}", flush=True)
    elif cmd == "decide1":
        f = ARMS["s1"][1]
        res = {"main": delta(logs, f, REF, "", 1, f"{f} - F204")}
        lo, hi = res["main"]["pooled"]["ci95"]
        res["class"] = "BETTER" if lo > 0 else "WORSE" if hi < 0 else "NOT_SHOWN"
        res["stage2"] = "STOP" if hi < STAGE2_STOP_UPPER else "RUN"
        for k in ("speed", "precheck"):
            res[k] = json.loads((logs / f"{TAG}_{k}.json").read_text(encoding="utf-8"))
        res["precheck"].pop("ranges")
        (logs / f"{TAG}_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"T231_STAGE1 {res['class']} stage2={res['stage2']}", flush=True)
        if res["stage2"] == "STOP":
            raise SystemExit(5)
    elif cmd == "decide2":
        res = joint(logs)
        sp = json.loads((logs / f"{TAG}_speed.json").read_text(encoding="utf-8"))
        ok = (sp["go"] and res["mean"]["ci95"][0] > MARGIN
              and min(res["d1"]["point"], res["d2"]["point"]) >= SEED_FLOOR)
        res["adopt"] = "ADOPT_DROP2000" if ok else "NOT_ADOPTED"
        res["speedup"] = sp["speedup"]
        (logs / f"{TAG}_results2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"T231_STAGE2 d1 {res['d1']['point']:+.1f} {res['d1']['ci95']} d2 {res['d2']['point']:+.1f} "
              f"{res['d2']['ci95']} mean {res['mean']['point']:+.1f} {res['mean']['ci95']} -> {res['adopt']}", flush=True)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
