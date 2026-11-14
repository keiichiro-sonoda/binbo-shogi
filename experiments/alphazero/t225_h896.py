#!/usr/bin/env python3
"""Task 225: the 256 net with only the hidden layers changed, 256x2-8-96 (reports/task225_h896.md).

Task 219 changed the width and the hidden layers at once (256x2-32-32 -> 512x2-8-96); this arm keeps the width.
Names follow docs/MODELS.md §1.

    python t225_h896.py build     YaneuraOu (Task 198's source) for halfkp_256x2_8_96, AVX2, on E-cores at nice 19;
                                  copied to engines/yaneuraou_h896/h896-avx2 and to the Xeon
    python t225_h896.py check     task225_chk_h8-96: chunk 2's first 16M-row range, 1 epoch; export + 0cp gate
    python t225_h896.py base      task225_base_h8-96: D16w_lazy's data and flags, only --hidden-dim 8 --hidden-dim2 96
    python t225_h896.py finish    task225_fin_h8-96: the F204 finish on it
    python t225_h896.py l8        cheap judgment of both; drops the arm at fin - F204 <= -30, else queues `full`
    python t225_h896.py full      full judgment at equal nodes; at equal time too if the speed ratio is off 1 by > 3%
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
import t219_wide as w  # noqa: E402
from t194_scale import ensure_chunks  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task225"
ARCH = ["--feature-dim", "256", "--hidden-dim", "8", "--hidden-dim2", "96"]
EDITION = "YANEURAOU_ENGINE_NNUE_halfkp_256x2_8_96"
CHECK, BASE, FINISHED = f"{TAG}_chk_h8-96", f"{TAG}_base_h8-96", f"{TAG}_fin_h8-96"
ENGINE = "engines/yaneuraou_h896/h896-avx2"
REF = "task205_F204"
DROP_L8 = -30.0          # docs/evaluation_protocol.md (2026-10-29)
SAME_SPEED = (0.97, 1.03)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(data, logs):
    import xeon_frame

    work = data / "work" / TAG
    src = work / "source"
    if not src.exists():
        shutil.copytree(data / "engines/yaneuraou/source", src, symlinks=True)
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMPDIR=str(work / "tmp"))
    for target in ("clean", "normal"):
        with open(logs / f"{TAG}_build_{target}.log", "w", encoding="utf-8") as log:
            subprocess.run(["taskset", "-c", "16-27", "nice", "-n", "19", "make", "-j8", target, "COMPILER=g++",
                            "TARGET_CPU=AVX2", "PYTHON=python3", f"YANEURAOU_EDITION={EDITION}"],
                           cwd=src, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    out = data / ENGINE
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "YaneuraOu-by-gcc", out)
    digest = sha256(out)
    (work / "engine.json").write_text(json.dumps(dict(engine=str(out), sha256=digest, edition=EDITION,
                                                      target="AVX2"), indent=1), encoding="utf-8")
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./{ENGINE}", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/"],
                   check=True)
    print(f"T225_BUILD_DONE {out} sha256={digest}", flush=True)


def export(name, data, logs, py, repo, env):
    return w.export_wide(name, data / "models" / name, data, logs, py, repo, env, engine=ENGINE, tag=TAG)


def judge(names, div, label):
    import xeon_frame

    repo, data, *_ = std_frame.paths()
    xeon_frame.GB_PER_GAME = 2.6 if div == 1 else 0.6
    chunks = [c for n in names for c in w.chunk_list(n, div, engine=data / ENGINE)]
    xeon_frame.run_remote(names, chunks, 20 if div == 1 else 48, f"{TAG}_{label}_{'+'.join(names)}")


def delta(logs, a, b, tag, div, label, a_prefix=None):
    total, per, _ps, bad = std_frame.delta_sets(w.frames(logs, a, a_prefix if a_prefix is not None else tag, div=div),
                                                w.frames(logs, b, tag, div=div), label)
    lo, hi = total["ci95"]
    print(f"T225_DELTA {label} {total['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}] "
          + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items()), flush=True)
    return dict(pooled=total, per_anchor=per, bad=bad)


def verdict(d):
    lo, hi = d["pooled"]["ci95"]
    return "HELPS" if lo > 0 else "HURTS" if hi < 0 else "NOT_SHOWN"


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd in ("check", "base", "finish"):
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                               cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
        if not (data / ENGINE).exists():
            raise RuntimeError(f"build the engine first: {data / ENGINE}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    if cmd == "build":
        build(data, logs)
    elif cmd == "check":
        out = data / "models" / CHECK
        if not (out / "history.json").exists():
            spec = ranges([ensure_chunks(data, 3, {})[2]], 4)[:1]   # chunk 2, first 15,987,500 rows (as Task 219)
            secs = w.run_train(py, logs, repo, env, out, w.base_args(data, spec, 1, ARCH), CHECK)
            hist = json.loads((out / "history.json").read_text(encoding="utf-8"))
            print(f"T225_CHECK wall_s={secs:.0f} val_loss={hist['history'][-1]['val_loss']:.6f} "
                  f"(task219_check_w256 / w512 for comparison)", flush=True)
        export(CHECK, data, logs, py, repo, env)
        print("T225_CHECK_DONE", flush=True)
    elif cmd == "base":
        out = data / "models" / BASE
        if not (out / "history.json").exists():
            specs = ranges(ensure_chunks(data, 16, {}), 4)
            secs = w.run_train(py, logs, repo, env, out, w.base_args(data, specs, 2, ARCH), BASE)
            print(f"T225_BASE_TRAINED wall_h={secs / 3600:.2f}", flush=True)
        export(BASE, data, logs, py, repo, env)
        print("T225_BASE_DONE", flush=True)
    elif cmd == "finish":
        out = data / "models" / FINISHED
        manifest = data / "work/task205/F204.json"
        if not (out / "history.json").exists():
            val_cache = json.loads(manifest.read_text(encoding="utf-8"))["val"]["cache"]
            w.run_train(py, logs, repo, env, out,
                        [val_cache, "--manifest", manifest, "--qat", "--qat-tie", *ARCH, "--batch", "1024",
                         "--scale-cp", "600", "--factorize", "--augment-mirror", "--mirror-cache",
                         data / t129.MIRROR_CACHE, "--fast", "--lazy-ft-adam", "--objective", "wdl", "--wdl-lambda",
                         "1.0", "--checkpoint-minutes", "10", "--resume", "--lr", "1e-5", "--epochs", "2",
                         "--init-weights", data / "models" / BASE / "nnue_final.pt"], FINISHED)
        export(FINISHED, data, logs, py, repo, env)
        print("T225_FINISH_DONE", flush=True)
    elif cmd == "l8":
        judge([FINISHED, BASE], 8, "L8")
        res = {"fin-F204 L8": delta(logs, FINISHED, REF, "L8", 8, "fin_h8-96 - F204 L8"),
               "base-D16w_lazy L8": delta(logs, BASE, "task200_D16w_lazy", "L8", 8, "base_h8-96 - D16w_lazy L8")}
        point = res["fin-F204 L8"]["pooled"]["delta_elo"]
        res["l8_rule"] = "DROP" if point <= DROP_L8 else "GO"
        (logs / "task225_l8_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"T225_L8_RULE {res['l8_rule']} ({point:+.1f}, drop at <= {DROP_L8})", flush=True)
        if res["l8_rule"] == "GO":
            job = data / "work/queue/xeon/pending/106_t225_full.sh"
            job.write_text("set -e\n$VENV_PY experiments/alphazero/t225_h896.py full\n", encoding="utf-8")
            print(f"T225_FULL_QUEUED {job.name}", flush=True)
    elif cmd == "full":
        import numpy as np

        judge([FINISHED], 1, "L1")
        res = {"main fin-F204 same nodes": delta(logs, FINISHED, REF, "", 1, "fin_h8-96 - F204 (same nodes)")}

        def nps(fr):
            return np.array([float(g["cand_avg_nodes"]) / float(g["cand_avg_ms"]) for s in fr for a in fr[s]
                             for g in fr[s][a]])

        r = float(np.median(nps(w.frames(logs, FINISHED, fields=True))) /
                  np.median(nps(w.frames(logs, REF, fields=True))))
        res["speed_ratio_xeon"] = r
        print(f"T225_SPEED r={r:.3f} (h8-96 / F204, Xeon, same nodes frames)", flush=True)
        if not SAME_SPEED[0] <= r <= SAME_SPEED[1]:
            import xeon_frame

            nodes = int(round(std_frame.NODES * r / 1000.0)) * 1000
            tag = f"E{nodes // 1000}k"
            xeon_frame.GB_PER_GAME = 2.6
            xeon_frame.run_remote([FINISHED], w.chunk_list(FINISHED, 1, cand_nodes=nodes, prefix_tag=tag,
                                                           engine=data / ENGINE), 20, f"{TAG}_{tag}_{FINISHED}")
            res["equal time"] = delta(logs, FINISHED, REF, "", 1, f"fin_h8-96@{nodes} - F204 (equal time)",
                                      a_prefix=tag)
            res["equal time nodes"] = nodes
        res["verdict same nodes"] = verdict(res["main fin-F204 same nodes"])
        if "equal time" in res:
            res["verdict equal time"] = verdict(res["equal time"])
        (logs / "task225_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"T225_VERDICT same nodes {res['verdict same nodes']}"
              + (f", equal time {res['verdict equal time']}" if "verdict equal time" in res else ""), flush=True)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
