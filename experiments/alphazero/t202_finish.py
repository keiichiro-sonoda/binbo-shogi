#!/usr/bin/env python3
"""Task 202: finish the new bases (lazy Adam, win-rate objective) and compare with the adopted eval
(reports/task202_finish.md).

Starts when Task 200's D16w_lazy has finished training (the GPU is free; the author asked not to add heavy work next to
it). Every arm continues from its base's weights like the S_MR / S2_MR finish (lr 1e-5, 2 epochs, batch 1024,
Factorizer, mirror, QAT, --fast), and, matching the bases, with --lazy-ft-adam and --objective wdl --wdl-lambda 1.0.
Arms (fixed before running):
  D8_old   = task200_D8w_lazy  + MR.json (old self-play B1 task154 + B2 task159 games, 30% result premixed, + P = the
             Suisho5 validation 7.24M; the finish of S_MR / S2_MR, 27.35M rows)
  D16_old  = task200_D16w_lazy + MR.json
  D16_new  = task200_D16w_lazy + Task 196's self-play (task188_S2_MR vs itself, 9.77M rows, 30% result premixed the
             same way) + P (17.0M rows; fewer self-play rows than MR - a confound, noted)
Judged with the Task 186 yardsticks, pooled 3 sets. Rules: the best arm (point estimate vs task188_S2_MR) whose 95% CI
low vs task188_S2_MR is > 0 goes to confirmation on conf202 (spaced_set(20302000)) with the routine anchors and micro;
both pooled point estimates positive -> ADOPT_CANDIDATE (adoption is the author's call). Descriptive: each arm - its
base, D16_new - D16_old, D16_old - D8_old.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
from t147_self_relabel_train import export  # noqa: E402
from t172_build import dump, part_record, premix  # noqa: E402
import xeon_frame  # noqa: E402
from t179_refinish import parallel  # noqa: E402
from t194_scale import judge_workers  # noqa: E402
from trainer.multi_cache import FORMAT_MULTI, Manifest  # noqa: E402

TAG = "task202"
ADOPTED = "task188_S2_MR"
BASES = {"D8_old": "task200_D8w_lazy", "D16_old": "task200_D16w_lazy", "D16_new": "task200_D16w_lazy"}
CONF = {"conf202": std_frame.spaced_set(20302000)}


def build(data, work):
    """F_new's manifest: Task 196's self-play (premixed like Tasks 172/187) + P from MR.json."""
    path = work / "F_new.json"
    if path.exists():
        return path
    cache = data / "work/task196/cache"
    raw = np.load(cache / "train_evals.npy", mmap_mode="r")
    wdl = np.load(cache / "train_wdl.npy", mmap_mode="r")
    labels = work / "B196_result30.npy"
    if not labels.exists():
        out = np.lib.format.open_memmap(work / "B196_result30.tmp.npy", mode="w+", dtype=np.int16, shape=raw.shape)
        for start in range(0, len(raw), 65536):
            out[start:start + 65536] = premix(raw[start:start + 65536], wdl[start:start + 65536])
        out.flush()
        del out
        os.replace(work / "B196_result30.tmp.npy", labels)
    mr = json.loads((data / "work/task182/MR.json").read_text(encoding="utf-8"))
    p = mr["parts"][2]
    b = part_record(cache, data / "work/task196/cache_compact", labels, len(raw), "train", None, 0)
    dump(path, dict(format=FORMAT_MULTI, rows=b["rows"] + p["rows"], parts=[b, dict(p, offset=b["rows"])],
                    val=mr["val"], arm="F_new",
                    provenance="B196: task188_S2_MR selfplay (Task 196), 30% result premixed; P: Suisho5 validation 7.24M",
                    result_lambda_cli=1, result_mix=0.3))
    Manifest(path)
    return path


def train(py, data, logs, repo, env, name, manifest, base, extra=()):
    out = data / "models" / name
    if not (out / "history.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        print(f"=== T202 STAGE train {name} ===", flush=True)
        val_cache = json.loads(Path(manifest).read_text(encoding="utf-8"))["val"]["cache"]
        t106.run([py, "-m", "trainer.train_nnue", val_cache, "--out", out, "--manifest", manifest, "--qat", "--qat-tie",
                  "--feature-dim", "256", "--hidden-dim", "32", "--batch", "1024", "--scale-cp", "600", "--factorize",
                  "--augment-mirror", "--mirror-cache", data / t129.MIRROR_CACHE, "--fast", "--lazy-ft-adam",
                  "--objective", "wdl", "--wdl-lambda", "1.0", "--checkpoint-minutes", "10", "--resume",
                  "--lr", "1e-5", "--epochs", "2", "--init-weights", data / "models" / base / "nnue_final.pt", *extra],
                 logs / f"{name}.log", cwd=repo, env=env)
    (out / "train_state.pt").unlink(missing_ok=True)
    failures = export(name, out, "nnue_final.pt", data, logs, py, repo, env)
    if failures:
        raise RuntimeError(f"export gate failed: {failures}")


def delta(a, b, label):
    total, per, _ps, bad = std_frame.delta_sets(a, b, label)
    print(f"T202_DELTA {label} pooled={total['delta_elo']:+.2f} ci={[round(v, 2) for v in total['ci95']]} "
          + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items()), flush=True)
    return {"pooled": total, "per_anchor": per}, bad


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    work = data / "work" / TAG
    work.mkdir(parents=True, exist_ok=True)
    d16 = data / "models/task200_D16w_lazy"
    while not (d16 / "history.json").exists() or subprocess.run(
            ["pgrep", "-f", f"out {d16} --psv"], capture_output=True).returncode == 0:
        time.sleep(300)
    mr = data / "work/task182/MR.json"
    arms = {"D8_old": mr, "D16_old": mr, "D16_new": build(data, work)}
    todo, got, errors = queue.Queue(), {}, []
    done, threads = judge_workers(todo, got, errors)
    try:
        for arm, manifest in arms.items():
            train(py, data, logs, repo, env, f"{TAG}_{arm}", manifest, BASES[arm])
            todo.put(f"{TAG}_{arm}")
    finally:
        done.set()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"judging failed: {errors}")
    names = {a: f"{TAG}_{a}" for a in arms}
    adopted, failures = xeon_frame.remote_measure_sets(ADOPTED)   # complete frame: nothing to play
    failures = list(failures)
    bases = {}
    for b in set(BASES.values()):
        bases[b], bad = xeon_frame.remote_measure_sets(b)
        failures += bad
    res = {a: got[n][0] for a, n in names.items()}
    for n in names.values():
        failures += got[n][1]
    results = {}
    for a in arms:
        results[f"{a}-adopted"], bad = delta(res[a], adopted, f"{a} - {ADOPTED}")
        failures += bad
        results[f"{a}-base"], bad = delta(res[a], bases[BASES[a]], f"{a} - {BASES[a]}")
        failures += bad
    for x, y in (("D16_new", "D16_old"), ("D16_old", "D8_old")):
        results[f"{x}-{y}"], bad = delta(res[x], res[y], f"{x} - {y}")
        failures += bad
    best = max(arms, key=lambda a: results[f"{a}-adopted"]["pooled"]["delta_elo"])
    verdict = "INVALID" if failures else "NO_BETTER"
    if not failures and results[f"{best}-adopted"]["pooled"]["ci95"][0] > 0:
        conf = {}
        for which, label in ((None, "routine"), (std_frame.CONFIRM_ANCHORS_TASK203, "micro")):
            # both sides on the new set, on the Xeon (its lock serialises the two frames)
            pair = parallel({"cand": lambda w=which: xeon_frame.remote_measure_sets(names[best], sets=CONF, which=w),
                             "base": lambda w=which: xeon_frame.remote_measure_sets(ADOPTED, sets=CONF, which=w)})
            (cc, b1), (cb, b2) = pair["cand"], pair["base"]
            ct, cper, _ps, b3 = std_frame.delta_sets(cc, cb, f"confirm {label} ({names[best]} - {ADOPTED})")
            failures += b1 + b2 + b3
            conf[label] = {"pooled": ct, "per_anchor": cper}
            print(f"T202_CONFIRM {label} pooled={ct['delta_elo']:+.2f} ci={[round(v, 2) for v in ct['ci95']]}", flush=True)
        results["confirm"] = conf
        ok = all(conf[k]["pooled"]["delta_elo"] > 0 for k in conf)
        verdict = "INVALID" if failures else ("ADOPT_CANDIDATE " + best if ok else "NOT_CONFIRMED " + best)
    (logs / f"{TAG}_results.json").write_text(json.dumps({"verdict": verdict, "best": best, "results": results,
                                                          "failures": failures}, indent=1, default=str),
                                             encoding="utf-8")
    print(f"T202_VERDICT {verdict} failures={failures}", flush=True)


if __name__ == "__main__":
    main()
