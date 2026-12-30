#!/usr/bin/env python3
"""Task 233: the 512 base on unseen chunks 16-31 for one epoch (reports/task233_wide_new_data.md; B17 / D07).

The other arm of Codex r10's pair. Task 223 continued task219_D16w512 for one epoch over the same chunks 0-15; this
continues the same weights for one epoch over chunks 16-31, with everything else as Task 223: the same 64 ranges per
16 chunks (4 per chunk), constant lr 6e-5, Adam restarted, seed 20260621 -> task233_D16w512_new, then the F204 finish
-> task233_F512_new. Main comparison: F512_new - F512_more (Task 223's finished arm) on the routine frames; both are
512 nets, so the same nodes are the same time.

    python t233_wide_new.py fetch     chunks 16-31 from the Xeon (sha256 against docs/suisho5_chunks.tsv)
    python t233_wide_new.py train     both stages (skips what exists); the update count must equal Task 223's
    python t233_wide_new.py enqueue   the judge job for the Xeon queue (after train)
    python t233_wide_new.py artifacts the Xeon's binaries and evals must still have the hashes recorded below
    python t233_wide_new.py gate      L8 rule: exit 4 if F512_new - F204 <= -30 at L8 (dropped, no full frames)
    python t233_wide_new.py decide    NEW_DATA_HELPS / NEW_DATA_HURTS / NOT_SHOWN on the main comparison
    python t233_wide_new.py selftest  the comparison code on Task 223's frames must give its recorded numbers
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t129_qs_relabel_64m as t129  # noqa: E402
import t194_scale  # noqa: E402
import t219_wide as w  # noqa: E402
from t199_lazy import ranges  # noqa: E402

BASE = "task233_D16w512_new"
FINISHED = "task233_F512_new"
CTRL_BASE, CTRL = "task223_D16w512_more", "task223_F512_more"
ADOPTED = "task205_F204"
CHUNKS = range(16, 32)
L8_DROP = -30.0
QUEUE_JOB = "160_t233.sh"
# The Xeon's judging artifacts, hashed on 10/31 21:05; every mtime predates Task 223's judge (10/29 12:00-13:30), so the
# control frames were played with these same files (the wide build's hash is also Task 198's record)
ARTIFACTS = {
    "bin/binbo-shogi": "47082f3763a0b46914a52972852ac1818aa24649b3dc658f5f0184c7cc723449",
    "engines/yaneuraou_wide/wide-avx2": "d18183f630c6fcf10a964fb483234d45f0a3dca8873363f112dfb722bb505942",
    "engines/yaneuraou/source/YaneuraOu-by-gcc": "0831b1c1925c4e7577fdd3cecc2ac3234f724686b44c4d495a678c969fd186b7",
    "engines/yaneuraou/eval/nn.bin": "1141d275bceec911156801f27303dc9ff5beb24f4f59144cc069306c59e80782",
    "engines/aobannue/AobaNNUE/source/YaneuraOu-by-gcc":
        "a5cfc237c2bc2160a729a495e5e88cc89c1909e8483d9e031a59b5ec6449871b",
    "engines/aobannue/AobaNNUE/eval/nn.bin": "f8ee839ae8c08537036f23345dd5ed0416958b22425476fc60177942903219b5",
    "eval_dirs/task223_F512_more/nn.bin": "c1d2a7ce44779b38611e5bd70c8cd38778523931be8679b3ccd8780ffefa9ed9",
    "eval_dirs/task205_F204/nn.bin": "62377ade538ebd08f18954d0767347a56c4c6422e5f143f5af95c49eb48d6ad0",
}


def compare(logs, a, b, tag="", div=1):
    total, per, _ps, bad = std_frame.delta_sets(w.frames(logs, a, tag, div=div), w.frames(logs, b, tag, div=div),
                                                f"{a}-{b} {tag or 'full'}")
    if bad:
        raise SystemExit(f"{a} - {b} {tag}: frames do not pair: {bad[:5]}")
    return dict(pooled=total, per_anchor=per)


def same_setup(logs, a, b):
    """Every full-frame TSV of `a` and `b` must carry the same header (binaries, anchors, seed, plies, USI options, go
    commands) apart from the candidate's eval dir: the pairing check that delta_sets (openings, colours) does not do."""
    diffs = 0
    for set_name, seeds in std_frame.SEED_SETS.items():
        for anchor, nodes in std_frame.ANCHORS_TASK203.items():
            for pa, pb in zip(*(std_frame.tsv_names(logs, n, anchor, std_frame.FV_DEFAULT, seeds, set_name, nodes)
                                for n in (a, b))):
                ha, hb = (p.read_text(encoding="utf-8").splitlines()[:2] for p in (pa, pb))
                if [h.replace(f"eval_dirs/{a} ", "eval_dirs/<cand> ") for h in ha] != \
                        [h.replace(f"eval_dirs/{b} ", "eval_dirs/<cand> ") for h in hb]:
                    diffs += 1
                    print(f"T233_SETUP_DIFF {pa.name} vs {pb.name}:\n  {ha}\n  {hb}", flush=True)
    if diffs:
        raise SystemExit(f"{a} vs {b}: {diffs} frames were not played with the same setup")


def check_artifacts():
    import xeon_frame
    got = xeon_frame.ssh(f"cd {xeon_frame.REMOTE} && sha256sum {' '.join(ARTIFACTS)}", check=False, capture=True)
    have = dict(reversed(line.split()) for line in got.stdout.strip().splitlines())
    bad = {p: have.get(p) for p, sha in ARTIFACTS.items() if have.get(p) != sha}
    if got.returncode != 0 or bad:
        raise SystemExit(f"T233_ARTIFACTS_CHANGED {bad} rc={got.returncode}")
    print(f"T233_ARTIFACTS_OK {len(ARTIFACTS)} files on the Xeon as on 10/31", flush=True)


def fmt(d):
    lo, hi = d["pooled"]["ci95"]
    return (f"{d['pooled']['delta_elo']:+.1f} [{lo:+.1f}, {hi:+.1f}] "
            + " ".join(f"{k}={v['delta_elo']:+.1f}" for k, v in d["per_anchor"].items()))


def fetch(repo, data):
    want = {}
    for line in (repo / "docs/suisho5_chunks.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        i, rows, sha = line.split("\t")[:3]
        if int(i) in CHUNKS:
            if int(rows) != t194_scale.N:
                raise SystemExit(f"chunk {i} is not complete in docs/suisho5_chunks.tsv")
            want[int(i)] = sha
    table = t194_scale.remote_table()
    if sorted(want) != list(CHUNKS) or any(table.get(i) != sha for i, sha in want.items()):
        raise SystemExit("the Xeon's chunk table does not match docs/suisho5_chunks.tsv for chunks 16-31")
    d = t194_scale.chunk_dir(data)
    before = [i for i in CHUNKS if (d / f"suisho5_c{i:03d}.bin").exists()]   # ensure_chunks trusts these as they are
    paths = t194_scale.ensure_chunks(data, 0, table, ids=CHUNKS)
    for i in before:
        h = hashlib.sha256()
        with open(d / f"suisho5_c{i:03d}.bin", "rb") as f:
            for block in iter(lambda: f.read(64 << 20), b""):
                h.update(block)
        if h.hexdigest() != want[i]:
            raise SystemExit(f"local chunk {i} does not match docs/suisho5_chunks.tsv; delete it and fetch again")
    stamp = {p.name: dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns,
                          sha256=want[int(p.name[9:12])]) for p in paths}
    (data / "work/task233").mkdir(parents=True, exist_ok=True)
    (data / "work/task233/chunks.json").write_text(json.dumps(stamp, indent=1), encoding="utf-8")
    print(f"T233_FETCH_DONE {len(paths)} chunks {paths[0].name}..{paths[-1].name} (re-checked {len(before)})",
          flush=True)
    return paths


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / BASE
    if not (out / "history.json").exists():
        chunk_paths = [t194_scale.chunk_dir(data) / f"suisho5_c{i:03d}.bin" for i in CHUNKS]
        stamp_file = data / "work/task233/chunks.json"
        stamp = json.loads(stamp_file.read_text(encoding="utf-8")) if stamp_file.exists() else {}
        changed = [p.name for p in chunk_paths if not p.exists() or p.name not in stamp
                   or (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"], stamp[p.name]["mtime_ns"])]
        if changed:
            raise RuntimeError(f"chunks not as fetch verified them (run fetch): {changed}")
        init = data / "models" / w.BASE / "nnue_final.pt"
        secs = w.run_train(py, logs, repo, env, out, w.base_args(data, ranges(chunk_paths, 4), 1,
                                                                   [*w.WIDE, "--init-weights", init]), BASE)
        print(f"T233_BASE_TRAINED wall_h={secs / 3600:.2f}", flush=True)
    mine, ctrl = (json.loads((data / "models" / n / "history.json").read_text(encoding="utf-8"))
                  for n in (BASE, CTRL_BASE))
    same = ("n_train", "updates", "epochs", "batch_size", "lr")
    if any(mine[k] != ctrl[k] for k in same):
        raise RuntimeError(f"not Task 223's schedule: {[(k, mine[k], ctrl[k]) for k in same if mine[k] != ctrl[k]]}")
    w.export_wide(BASE, out, data, logs, py, repo, env)
    fin = data / "models" / FINISHED
    manifest = data / "work/task205/F204.json"
    if not (fin / "history.json").exists():
        val_cache = json.loads(manifest.read_text(encoding="utf-8"))["val"]["cache"]
        w.run_train(py, logs, repo, env, fin,
                    [val_cache, "--manifest", manifest, "--qat", "--qat-tie", *w.WIDE, "--batch", "1024",
                     "--scale-cp", "600", "--factorize", "--augment-mirror", "--mirror-cache",
                     data / t129.MIRROR_CACHE, "--fast", "--lazy-ft-adam", "--objective", "wdl", "--wdl-lambda",
                     "1.0", "--checkpoint-minutes", "10", "--resume", "--lr", "1e-5", "--epochs", "2",
                     "--init-weights", out / "nnue_final.pt"], FINISHED)
    w.export_wide(FINISHED, fin, data, logs, py, repo, env)
    print("T233_TRAIN_DONE", flush=True)


def enqueue(data):
    if not (data / "eval_dirs" / FINISHED / "nn.bin").exists():
        raise SystemExit(f"{FINISHED} has no nn.bin yet")
    q = data / "work/queue/xeon"
    if any((q / d / QUEUE_JOB).exists() for d in ("pending", "running", "done")):
        print(f"T233_ENQUEUE already there: {QUEUE_JOB}", flush=True)
        return
    job = q / "pending" / QUEUE_JOB
    tmp = job.with_suffix(".tmp")   # the runner only takes *.sh
    tmp.write_text("set -e\n"
                   f"test -f $HOME/binbo-shogi-data/eval_dirs/{FINISHED}/nn.bin\n"
                   "$VENV_PY experiments/alphazero/t233_wide_new.py artifacts\n"
                   f"$VENV_PY experiments/alphazero/t219_wide.py judge 8 {FINISHED} {BASE}\n"
                   "$VENV_PY experiments/alphazero/t233_wide_new.py gate\n"
                   f"$VENV_PY experiments/alphazero/t219_wide.py judge 1 {FINISHED}\n"
                   "$VENV_PY experiments/alphazero/t233_wide_new.py decide\n", encoding="utf-8")
    os.replace(tmp, job)
    print(f"T233_ENQUEUED {job}", flush=True)


def gate(logs):
    """docs/evaluation_protocol.md's L8 rule: the finished candidate against the adopted eval at the same nodes."""
    rule = compare(logs, FINISHED, ADOPTED, "L8", 8)
    res = {"L8 F512_new-F204 (rule)": rule,
           "L8 F512_new-F512_more": compare(logs, FINISHED, CTRL, "L8", 8),
           "L8 D16w512_new-D16w512_more": compare(logs, BASE, CTRL_BASE, "L8", 8)}
    (logs / "task233_l8.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for k, v in res.items():
        print(f"T233_L8 {k} {fmt(v)}", flush=True)
    if rule["pooled"]["delta_elo"] <= L8_DROP:
        print(f"T233_VERDICT DROPPED_AT_L8 (F512_new - F204 at L8 {rule['pooled']['delta_elo']:+.1f} <= {L8_DROP})",
              flush=True)
        sys.exit(4)


def decide(logs):
    same_setup(logs, FINISHED, CTRL)
    main_res = compare(logs, FINISHED, CTRL)
    res = {"main F512_new-F512_more": main_res,
           "F512_new-F512 (Task 219)": compare(logs, FINISHED, w.FINISHED),
           "F512_new-F204 (same nodes, not equal time)": compare(logs, FINISHED, ADOPTED)}
    lo, hi = main_res["pooled"]["ci95"]
    verdict = "NEW_DATA_HELPS" if lo > 0 else "NEW_DATA_HURTS" if hi < 0 else "NOT_SHOWN"
    res["verdict"] = verdict
    (logs / "task233_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for k, v in res.items():
        if k != "verdict":
            print(f"T233_DELTA {k} {fmt(v)}", flush=True)
    print(f"T233_VERDICT {verdict} (main: F512_new - F512_more, CI low > 0 helps, high < 0 hurts)", flush=True)


def selftest(logs):
    """Task 223's recorded numbers: main -6.5 [-21.8, +8.7] (tanuki +6.2 / aoba -20.2), L8 base +9.8, L8 finished +5.8."""
    got = [compare(logs, CTRL, w.FINISHED), compare(logs, CTRL_BASE, w.BASE, "L8", 8),
           compare(logs, CTRL, w.FINISHED, "L8", 8)]
    want = [(-6.5, -21.8, 8.7), (9.8, -7.0, 26.6), (5.8, -13.0, 24.4)]
    for g, (d, lo, hi) in zip(got, want):
        p = g["pooled"]
        print(f"T233_SELFTEST {fmt(g)}", flush=True)
        if (round(p["delta_elo"], 1), round(p["ci95"][0], 1), round(p["ci95"][1], 1)) != (d, lo, hi):
            raise SystemExit(f"T233_SELFTEST_FAIL expected {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    same_setup(logs, CTRL, w.FINISHED)   # Task 223 and Task 219's finished frames: same setup but the eval
    print("T233_SELFTEST_OK", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "fetch":
        fetch(repo, data)
    elif cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "enqueue":
        enqueue(data)
    elif cmd == "artifacts":
        check_artifacts()
    elif cmd == "gate":
        gate(logs)
    elif cmd == "decide":
        decide(logs)
    elif cmd == "selftest":
        selftest(logs)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
