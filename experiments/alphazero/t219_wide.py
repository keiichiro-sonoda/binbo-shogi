#!/usr/bin/env python3
"""Task 219: the 512x2-8-96 net on the same data and recipe as task200_D16w_lazy / F204 (reports/task219_wide.md;
Codex r8 rank 1, prepared in Task 198).

    python t219_wide.py check     short GPU check: one 16M-row range, 1 epoch, 256 and 512 back to back (speed,
                                  memory), then the 512 export through the template-free 0cp gate on the wide engine
    python t219_wide.py base      task219_D16w512: chunks 0-15 x 2 epochs from scratch, every flag as D16w_lazy except
                                  --feature-dim 512 --hidden-dim 8 --hidden-dim2 96
    python t219_wide.py finish    task219_F512: the F204 finish (work/task205/F204.json, lr 1e-5, 2 epochs) on it
Judging uses the wide engine build of Task 198 (AVX2 on the Xeon; the same nodes and best moves as the PGO build,
Task 198 search_consistency.json) through `chunk_list` below; the TSV names carry the eval name.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
from t194_scale import ensure_chunks  # noqa: E402
from t199_lazy import COMMON, ranges  # noqa: E402

TAG = "task219"
WIDE = ["--feature-dim", "512", "--hidden-dim", "8", "--hidden-dim2", "96"]
BASE = f"{TAG}_D16w512"
FINISHED = f"{TAG}_F512"
ENGINE_LOCAL = "engines/yaneuraou_wide/wide-avxvnni-pgo"   # Task 198 sha256 eedc9f65...
ENGINE_XEON = "engines/yaneuraou_wide/wide-avx2"            # Task 198 sha256 d18183f6...
R_LOCAL_TASK198 = 0.785   # Task 198: wide PGO / production 256 nps, 8 threads, 200 positions at 100k nodes (local)


def export_wide(name, model_dir, data, logs, py, repo, env, engine=ENGINE_LOCAL, tag=TAG):
    """BNNQ -> template-free nn.bin + 0cp gate on the wide engine (Task 198's path); copies nn.bin to eval_dirs.
    engine / tag: another architecture's engine build and work dir (Task 225)."""
    bnnq = model_dir / "nnue_final.bnnq"
    eval_dir = data / "eval_dirs" / name
    gate_dir = data / "work" / tag / f"gate_{name}"
    if not (eval_dir / "nn.bin").exists():
        t106.run([py, "-m", "trainer.export_nnue", model_dir, "--weights", "nnue_final.pt", "--out", bnnq],
                 logs / f"{name}_export.log", cwd=repo, env=env)
        t106.run(["bash", "scripts/nnue_gate.sh", "--from-bnnq", bnnq, "--engine", data / engine,
                  "--work-dir", gate_dir], logs / f"{name}_0cp.log", cwd=repo, env=env)
        text = (logs / f"{name}_0cp.log").read_text(encoding="utf-8")
        if "RED" in text or text.count("GREEN") < 2:
            raise RuntimeError(f"{name}: 0cp gate RED")
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "nn.bin").write_bytes((gate_dir / "eval/nn.bin").read_bytes())
    return eval_dir


def run_train(py, logs, repo, env, out, args, log_name):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    t106.run([py, "-m", "trainer.train_nnue", "--out", out, *args], logs / f"{log_name}.log", cwd=repo, env=env)
    (out / "train_state.pt").unlink(missing_ok=True)
    return time.time() - t0


def base_args(data, specs, epochs, extra):
    val = data / "public/nodchip_suisho5_depth9/shuffled.bin"
    return ["--psv-chunks", ",".join(specs), "--val-psv", f"{val}:0:200000",
            "--val-every-chunks", str(max(1, len(specs) // 2)), "--epochs", str(epochs),
            "--mirror-cache", data / t129.MIRROR_CACHE, *COMMON, "--lazy-ft-adam", *extra]


def chunk_list(name, div=1, sets=None, which=None, cand_nodes=None, prefix_tag=None, engine=None):
    """(command, local tsv) pairs like std_frame / t216_lowfi, with the wide engine as the candidate's binary.
    cand_nodes / prefix_tag: Task 222's equal-time frames (candidate at other nodes, TSVs `{prefix_tag}{set}_...`).
    which: anchor nodes (Task 224's 4x frames); engine: the candidate's binary (default the wide AVX2 build)."""
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    cand_nodes = cand_nodes or std_frame.NODES // div
    sets = sets or std_frame.SEED_SETS
    which = which or std_frame.ANCHORS_TASK203
    small = [] if div == 1 else ["--a-opt", "USI_Hash=64"]
    small_b = [] if div == 1 else ["--b-opt", "USI_Hash=64"]
    out = []
    for set_name, seeds in sets.items():
        for anchor, nodes in which.items():
            bin_b, eval_b = anchors[anchor]
            prefix = (prefix_tag or ("" if div == 1 else f"L{div}")) + set_name
            for s, tsv in zip(seeds, std_frame.tsv_names(logs, name, anchor, std_frame.FV_DEFAULT, seeds, prefix,
                                                         nodes // div)):
                out.append((["yane-vs-yane-ex", "--a-bin", engine or data / ENGINE_XEON,
                             "--a-eval", data / "eval_dirs" / name,
                             *small, "--a-nodes", cand_nodes, "--b-bin", bin_b, "--b-eval", eval_b,
                             *small_b, "--b-nodes", nodes // div, "--seed", s, "--games", std_frame.CHUNK,
                             "--opening-plies", "6", "--max-plies", "320"], tsv))
    return out


def frames(logs, name, prefix_tag="", fields=False, div=1, which=None):
    """{set: {anchor: rows}} of complete frames (t106 rows, or every TSV column with fields=True)."""
    import t221_hash
    out = {}
    for set_name, seeds in std_frame.SEED_SETS.items():
        for anchor, nodes in (which or std_frame.ANCHORS_TASK203).items():
            paths = std_frame.tsv_names(logs, name, anchor, std_frame.FV_DEFAULT, seeds, prefix_tag + set_name,
                                        nodes // div)
            if not all(t106.complete(t) for t in paths):
                raise RuntimeError(f"{name} {prefix_tag}{set_name} {anchor}: frames incomplete")
            rows = t221_hash.raw_rows(paths) if fields else t106.combine(paths, std_frame.CHUNK)[0]
            out.setdefault(set_name, {})[anchor] = rows
    return out


def decide(logs):
    """Task 219's verdict (main: F512 - F204 on the full frames) and the reference comparisons; returns the point."""
    res = {}
    for label, a, b, tag, div in (("main F512-F204 full", FINISHED, "task205_F204", "", 1),
                                  ("F512-F204 L8", FINISHED, "task205_F204", "L8", 8),
                                  ("D16w512-D16w_lazy L8", BASE, "task200_D16w_lazy", "L8", 8)):
        try:
            total, per, _ps, bad = std_frame.delta_sets(frames(logs, a, tag, div=div), frames(logs, b, tag, div=div),
                                                        label)
        except RuntimeError as e:
            print(f"T219_SKIP {label}: {e}", flush=True)
            continue
        res[label] = dict(pooled=total, per_anchor=per, bad=bad)
        lo, hi = total["ci95"]
        print(f"T219_DELTA {label} {total['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}]", flush=True)
    main = res["main F512-F204 full"]["pooled"]
    lo, hi = main["ci95"]
    verdict = "HELPS" if lo > 0 else "HURTS" if hi < 0 else "NOT_SHOWN"
    res["verdict"] = verdict
    (logs / "task219_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"T219_VERDICT {verdict} (same nodes; not an adoption candidate before the equal-time check)", flush=True)
    return main["delta_elo"]


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd in ("check", "base", "finish"):
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                               cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    if cmd == "check":
        paths = ensure_chunks(data, 3, {})
        spec = ranges([paths[2]], 4)[:1]   # chunk 2, first 15,987,500 rows
        res = {}
        for label, extra in (("w256", []), ("w512", WIDE)):
            name = f"{TAG}_check_{label}"
            out = data / "models" / name
            secs = run_train(py, logs, repo, env, out, base_args(data, spec, 1, extra), name)
            hist = json.loads((out / "history.json").read_text(encoding="utf-8"))
            res[label] = {"wall_s": round(secs, 1), "train_s": hist["history"][-1].get("train_secs"),
                          "val_loss": hist["history"][-1]["val_loss"]}
            print(f"T219_CHECK {label} {res[label]}", flush=True)
        export_wide(f"{TAG}_check_w512", data / "models" / f"{TAG}_check_w512", data, logs, py, repo, env)
        print(f"T219_CHECK_DONE {json.dumps(res)}", flush=True)
    elif cmd == "base":
        out = data / "models" / BASE
        if not (out / "history.json").exists():
            specs = ranges(ensure_chunks(data, 16, {}), 4)
            secs = run_train(py, logs, repo, env, out, base_args(data, specs, 2, WIDE), BASE)
            print(f"T219_BASE_TRAINED wall_h={secs / 3600:.2f}", flush=True)
        export_wide(BASE, out, data, logs, py, repo, env)
        print("T219_BASE_DONE", flush=True)
    elif cmd == "finish":
        out = data / "models" / FINISHED
        manifest = data / "work/task205/F204.json"
        if not (out / "history.json").exists():
            val_cache = json.loads(manifest.read_text(encoding="utf-8"))["val"]["cache"]
            run_train(py, logs, repo, env, out,
                      [val_cache, "--manifest", manifest, "--qat", "--qat-tie", *WIDE, "--batch", "1024",
                       "--scale-cp", "600", "--factorize", "--augment-mirror", "--mirror-cache",
                       data / t129.MIRROR_CACHE, "--fast", "--lazy-ft-adam", "--objective", "wdl", "--wdl-lambda",
                       "1.0", "--checkpoint-minutes", "10", "--resume", "--lr", "1e-5", "--epochs", "2",
                       "--init-weights", data / "models" / BASE / "nnue_final.pt"], FINISHED)
        export_wide(FINISHED, out, data, logs, py, repo, env)
        print("T219_FINISH_DONE", flush=True)
    elif cmd == "midpoint":   # the base's weights at the end of epoch 1, from a copy of its train_state.pt (参考)
        import shutil
        import torch
        name = f"{BASE}_e1"
        out = data / "models" / name
        if not (out / "nnue_final.pt").exists():
            copy = data / "work" / TAG / "train_state_e1.pt"
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(data / "models" / BASE / "train_state.pt", copy)
            state = torch.load(copy, map_location="cpu", weights_only=False)
            if state["epoch"] != 2 or state["cursor"] != 0:
                raise RuntimeError(f"not the end of epoch 1: epoch={state['epoch']} cursor={state['cursor']}")
            out.mkdir(parents=True, exist_ok=True)
            torch.save(state["model"], out / "nnue_final.pt")
            shutil.copy(data / "models" / f"{TAG}_check_w512" / "model_config.json", out / "model_config.json")
            copy.unlink()
        export_wide(name, out, data, logs, py, repo, env)
        print(f"T219_MIDPOINT_DONE {name}", flush=True)
    elif cmd == "decide":   # verdict; exit 0 if the point estimate is positive (then Task 222 runs), else 3
        sys.exit(0 if decide(logs) > 0 else 3)
    elif cmd == "equaltime":   # Task 222 (reports/task222_equal_time.md): FINISHED at nodes x speed ratio
        import numpy as np
        import t221_hash
        import xeon_frame

        wide, ref = frames(logs, FINISHED, fields=True), frames(logs, "task205_F204", fields=True)
        def nps(fr):   # the candidate's nodes per second in every game of the frames (same Xeon load: 20 at once)
            return np.array([float(g["cand_avg_nodes"]) / float(g["cand_avg_ms"]) for s in fr for a in fr[s]
                             for g in fr[s][a]])

        ratios = nps(wide)
        r_xeon = float(np.median(ratios) / np.median(nps(ref)))
        r = min(r_xeon, R_LOCAL_TASK198)
        nodes = int(round(std_frame.NODES * r / 1000.0)) * 1000
        tag = f"E{nodes // 1000}k"
        (logs / "task222_ratio.json").write_text(json.dumps(dict(r_xeon=r_xeon, r_local_task198=R_LOCAL_TASK198,
                                                                 r=r, nodes=nodes, games=len(ratios)), indent=1))
        print(f"T222_RATIO r_xeon={r_xeon:.3f} r_local={R_LOCAL_TASK198} -> nodes {nodes}", flush=True)
        xeon_frame.GB_PER_GAME = 2.6
        xeon_frame.run_remote([FINISHED], chunk_list(FINISHED, 1, cand_nodes=nodes, prefix_tag=tag), 20,
                              f"task222_{tag}_{FINISHED}")
        total, per, _ps, bad = std_frame.delta_sets(frames(logs, FINISHED, tag), frames(logs, "task205_F204"),
                                                    f"{FINISHED}@{nodes} - F204@{std_frame.NODES}")
        lo, hi = total["ci95"]
        verdict = "HELPS_AT_EQUAL_TIME" if lo > 0 else "HURTS_AT_EQUAL_TIME" if hi < 0 else "NOT_SHOWN"
        (logs / "task222_results.json").write_text(json.dumps(dict(nodes=nodes, r=r, pooled=total, per_anchor=per,
                                                                   bad=bad, verdict=verdict), indent=1, default=str))
        print(f"T222 {verdict} {total['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}] nodes={nodes}", flush=True)
    elif cmd == "equaltime_l8":   # Task 222 参考: the same at nodes / 8 (F512 at 12,500 x R_LOCAL vs F204's L8 frames)
        import xeon_frame
        nodes = int(round(std_frame.NODES // 8 * R_LOCAL_TASK198 / 100.0)) * 100
        xeon_frame.GB_PER_GAME = 0.6
        xeon_frame.run_remote([FINISHED], chunk_list(FINISHED, 8, cand_nodes=nodes, prefix_tag="EL8"), 48,
                              f"task222_EL8_{FINISHED}")
        total, per, _ps, bad = std_frame.delta_sets(frames(logs, FINISHED, "EL8", div=8),
                                                    frames(logs, "task205_F204", "L8", div=8), "EL8")
        lo, hi = total["ci95"]
        (logs / "task222_l8_results.json").write_text(json.dumps(dict(nodes=nodes, pooled=total, per_anchor=per,
                                                                      bad=bad), indent=1, default=str))
        print(f"T222_L8 F512@{nodes} - F204@{std_frame.NODES // 8} = {total['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}] "
              + " ".join(f"{k}={d['delta_elo']:+.1f}" for k, d in per.items()), flush=True)
    elif cmd == "judge":   # judge DIV NAME [NAME ...]: the full frames (DIV 1) or the cheap judgment on the Xeon
        import xeon_frame
        div, names = int(sys.argv[2]), sys.argv[3:]
        xeon_frame.GB_PER_GAME = 2.6 if div == 1 else 0.6
        chunks = [c for n in names for c in chunk_list(n, div)]
        xeon_frame.run_remote(names, chunks, 20 if div == 1 else 48, f"{TAG}_L{div}_{'+'.join(names)}")
        print(f"T219_JUDGE_DONE div={div} {' '.join(names)}", flush=True)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
