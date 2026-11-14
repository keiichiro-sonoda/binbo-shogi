#!/usr/bin/env python3
"""Task 242: the 512 base from scratch on chunks 0-31 for two epochs (reports/task242_wide_c0-31.md; B17).

F512's base (task219_D16w512) was trained from scratch on chunks 0-15 for two epochs (64 ranges, 4 per chunk,
constant lr 6e-5, the default seed 20260621). This trains the same recipe on chunks 0-31 for two epochs (128 ranges,
in chunk order every epoch) -> task242_base_c0-31, then the F204 finish -> task242_fin_c0-31. Only the data differs.
Main comparison: fin_c0-31 - F512 (task219_F512) on the routine frames; both are 512 nets, so the same nodes are
the same time. Chunks 2-15 live on the author's external drive (the data disk is short; the author's choice, 11/2).

    python t242_wide_c32.py fetch     chunks 2-15 from the Xeon to the external drive; every chunk sha256-checked
    python t242_wide_c32.py train     both stages (skips what exists); the schedule must be twice task219_D16w512's
    python t242_wide_c32.py enqueue   the judge job for the Xeon queue (after train)
    python t242_wide_c32.py judge D N.. t219_wide's judge behind Task 239's resume guards (used by the queue job)
    python t242_wide_c32.py artifacts the Xeon's engines and evals must still have the hashes recorded below
    python t242_wide_c32.py gate      L8 rule: exit 4 if fin_c0-31 - F512 (the adopted eval) <= -30 at L8
    python t242_wide_c32.py decide    STRONGER_THAN_F512 / WEAKER_THAN_F512 / NOT_SHOWN on the main comparison,
                                      read only if Task 240's first games show the swapped Xeon build replays
    python t242_wide_c32.py selftest  the comparison code on Task 233's frames must give its recorded numbers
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
import t106_filter as t106  # noqa: E402
import t194_scale  # noqa: E402
import t219_wide as w  # noqa: E402
import t233_wide_new as t233  # noqa: E402
from t199_lazy import ranges  # noqa: E402

BASE = "task242_base_c0-31"
FINISHED = "task242_fin_c0-31"
CTRL_BASE, CTRL = w.BASE, w.FINISHED          # task219_D16w512 (chunks 0-15 x 2), task219_F512 (adopted, 11/2)
OLD_ADOPTED = "task205_F204"                  # the adopted eval until 11/2 (descriptive only)
CHUNKS = range(0, 32)
EXTERNAL = range(2, 16)                       # on the external drive; 0-1 are links, 16-31 are on the data disk
EXT_DIR = Path(os.environ.get("BINBO_EXT_CHUNKS", "/nonexistent/suisho5_chunks"))   # the chunk directory on the external drive
L8_DROP = -30.0
QUEUE_JOB = "220_t242.sh"
WORK = "work/task242"
# The Xeon's judging artifacts as Task 233 recorded them (10/31), but bin/binbo-shogi: it was replaced on 11/2 10:04 by
# the build with --isready-each-game (6891a7e8; without the flag it replays Task 235's 12.5k chunk and Task 235's 100k
# A/A chunk with the same results, plies and node counts, reports/task238_carryover.md, reports/task239_more_params.md)
ARTIFACTS = {**{k: v for k, v in t233.ARTIFACTS.items() if k != "bin/binbo-shogi"
                and not k.startswith("eval_dirs/task223")},
             "bin/binbo-shogi": "6891a7e82b89f0401e88bf9e5e05350f08429df4d9cd5d4346f7b428602390ba"}


def chunk_path(data, i):
    return (EXT_DIR if i in EXTERNAL else t194_scale.chunk_dir(data)) / f"suisho5_c{i:03d}.bin"


def table(repo):
    want = {}
    for line in (repo / "docs/suisho5_chunks.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        i, rows, sha = line.split("\t")[:3]
        if int(i) in CHUNKS:
            if int(rows) != t194_scale.N:
                raise SystemExit(f"chunk {i} is not complete in docs/suisho5_chunks.tsv")
            want[int(i)] = sha
    if sorted(want) != list(CHUNKS):
        raise SystemExit("docs/suisho5_chunks.tsv lacks some of chunks 0-31")
    return want


def sha256(p, flush=False):
    """sha256 read from the device: with flush, the file is fsync'ed first; every block is dropped from the page cache
    before and after it is read (posix_fadvise), so the hash is of what the medium holds, not of cached pages."""
    if flush:
        with open(p, "r+b") as f:
            os.fsync(f.fileno())
    h = hashlib.sha256()
    with open(p, "rb") as f:
        fd = f.fileno()
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        offset = 0
        for block in iter(lambda: f.read(64 << 20), b""):
            h.update(block)
            os.posix_fadvise(fd, offset, len(block), os.POSIX_FADV_DONTNEED)
            offset += len(block)
    return h.hexdigest()


def fetch(repo, data):
    """Chunks 2-15 from the Xeon's SSD to the external drive (rsync, then sha256); chunks 0-1 and 16-31 re-hashed."""
    want = table(repo)
    remote = t194_scale.remote_table()
    if any(remote.get(i) != want[i] for i in EXTERNAL):
        raise SystemExit("the Xeon's chunk table does not match docs/suisho5_chunks.tsv for chunks 2-15")
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    import xeon_frame
    for i in EXTERNAL:
        p = chunk_path(data, i)
        if p.exists() and p.stat().st_size == t194_scale.N * t194_scale.REC and sha256(p) == want[i]:
            continue
        tmp = p.with_suffix(".part")
        subprocess.run(["rsync", "-a", "--inplace", f"{xeon_frame.HOST}:{t194_scale.REMOTE_CHUNKS}/{p.name}", str(tmp)],
                       check=True)
        if sha256(tmp, flush=True) != want[i]:
            tmp.unlink()
            raise SystemExit(f"chunk {i}: sha256 differs after the copy")
        os.replace(tmp, p)
        print(f"T242_FETCH {p}", flush=True)
    stamp = {}
    for i in CHUNKS:
        p = chunk_path(data, i)
        if sha256(p) != want[i]:
            raise SystemExit(f"chunk {i} ({p}) does not match docs/suisho5_chunks.tsv")
        st = p.stat()
        stamp[p.name] = dict(path=str(p), size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=want[i])
    (data / WORK).mkdir(parents=True, exist_ok=True)
    (data / WORK / "chunks.json").write_text(json.dumps(stamp, indent=1), encoding="utf-8")
    print(f"T242_FETCH_DONE {len(stamp)} chunks verified (external {EXTERNAL.start}-{EXTERNAL.stop - 1})", flush=True)


def check_trained_hashes(history, want_sha, paths):
    """The trainer records every source file resolved (chunks 0-1 are links to the Task 145/188 files) with its own
    sha256; each expected chunk must appear exactly as its resolved path with the table's sha256, and nothing else."""
    seen = {}
    for c in history["chunks"]:
        seen.setdefault(c["source"]["path"], c["source"]["sha256"])
    want = {str(Path(p).resolve()): want_sha[i] for i, p in paths.items()}
    bad = sorted(k for k in set(seen) | set(want) if seen.get(k) != want.get(k))
    if bad:
        raise RuntimeError(f"the trainer's chunk hashes do not match docs/suisho5_chunks.tsv: {bad[:3]} ({len(bad)})")


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    env = dict(os.environ, PYTHONPATH=str(repo))
    out = data / "models" / BASE
    if not (out / "history.json").exists():
        paths = [chunk_path(data, i) for i in CHUNKS]
        stamp_file = data / WORK / "chunks.json"
        stamp = json.loads(stamp_file.read_text(encoding="utf-8")) if stamp_file.exists() else {}
        changed = [p.name for p in paths if not p.exists() or p.name not in stamp
                   or (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"], stamp[p.name]["mtime_ns"])]
        if changed:
            raise RuntimeError(f"chunks not as fetch verified them (run fetch): {changed}")
        secs = w.run_train(py, logs, repo, env, out, w.base_args(data, ranges(paths, 4), 2, w.WIDE), BASE)
        print(f"T242_BASE_TRAINED wall_h={secs / 3600:.2f}", flush=True)
    mine, ctrl = (json.loads((data / "models" / n / "history.json").read_text(encoding="utf-8"))
                  for n in (BASE, CTRL_BASE))
    check_trained_hashes(mine, table(repo), {i: chunk_path(data, i) for i in CHUNKS})
    want = dict(n_train=2 * ctrl["n_train"], updates=2 * ctrl["updates"], epochs=ctrl["epochs"],
                batch_size=ctrl["batch_size"], lr=ctrl["lr"])
    if any(mine[k] != v for k, v in want.items()):
        raise RuntimeError(f"not twice task219_D16w512's data with its schedule: "
                           f"{[(k, mine[k], v) for k, v in want.items() if mine[k] != v]}")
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
    fh, ch = (json.loads((data / "models" / n / "history.json").read_text(encoding="utf-8"))
              for n in (FINISHED, CTRL))
    same = ("n_train", "updates", "epochs", "batch_size", "lr")
    if any(fh[k] != ch[k] for k in same):
        raise RuntimeError(f"not F512's finish: {[(k, fh[k], ch[k]) for k in same if fh[k] != ch[k]]}")
    w.export_wide(FINISHED, fin, data, logs, py, repo, env)
    print("T242_TRAIN_DONE", flush=True)


def enqueue(data):
    if not (data / "eval_dirs" / FINISHED / "nn.bin").exists():
        raise SystemExit(f"{FINISHED} has no nn.bin yet")
    q = data / "work/queue/xeon"
    if any((q / d / QUEUE_JOB).exists() for d in ("pending", "running", "done")):
        print(f"T242_ENQUEUE already there: {QUEUE_JOB}", flush=True)
        return
    job = q / "pending" / QUEUE_JOB
    tmp = job.with_suffix(".tmp")   # the runner only takes *.sh
    tmp.write_text("set -e\n"
                   f"test -f $HOME/binbo-shogi-data/eval_dirs/{FINISHED}/nn.bin\n"
                   "$VENV_PY experiments/alphazero/t242_wide_c32.py artifacts\n"
                   f"$VENV_PY experiments/alphazero/t242_wide_c32.py judge 8 {FINISHED} {BASE}\n"
                   "$VENV_PY experiments/alphazero/t242_wide_c32.py gate\n"
                   f"$VENV_PY experiments/alphazero/t242_wide_c32.py judge 1 {FINISHED}\n"
                   "$VENV_PY experiments/alphazero/t242_wide_c32.py decide\n", encoding="utf-8")
    os.replace(tmp, job)
    print(f"T242_ENQUEUED {job}", flush=True)


def judge(div, names):
    """t219_wide's judge (same frames, tag, parallel and memory per game) behind Task 239's guards: stop if an earlier
    job of the same tag has no DONE or the Xeon is unreachable, and import the chunks it finished before sending."""
    import xeon_frame
    _repo, data, logs, *_ = std_frame.paths()
    xeon_frame.GB_PER_GAME = 2.6 if div == 1 else 0.6
    cl = [c for n in names for c in w.chunk_list(n, div)]
    tag = f"{w.TAG}_L{div}_{'+'.join(names)}"
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    rc = xeon_frame.ssh(f"if test -f {job}/chunks.sh && ! test -f {job}/DONE; then exit 10; fi", check=False).returncode
    if rc == 10:
        raise SystemExit(f"T242_XEON_JOB_LEFT {job} has no DONE (reports/task239_more_params.md 止まったとき)")
    if rc != 0:
        raise SystemExit(f"T242_XEON_UNREACHABLE rc={rc} while checking {job}")
    todo = {t.name: t for _, t in cl if not t106.complete(t)}
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T242_XEON_UNREACHABLE rc={r.returncode} while listing finished chunks")
    there = [x for x in r.stdout.split() if x in todo]
    stage = data / "work/xeon/import" / tag
    stage.mkdir(parents=True, exist_ok=True)
    if there:
        subprocess.run(["rsync", "-a", "--files-from=-", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/logs/", f"{stage}/"],
                       input="\n".join(there) + "\n", text=True, check=True)
    n = 0
    with open(logs / "xeon_frames.tsv", "a", encoding="utf-8") as manifest:
        for name in there:
            got = stage / name
            if "status=ok" in got.read_text(encoding="utf-8") and t106.complete(got):
                todo[name].write_bytes(got.read_bytes())
                manifest.write(f"{name}\t{xeon_frame.HOST}\tpre_import\n")
                n += 1
    print(f"T242_PRE_IMPORT {tag}: {n} finished chunks imported, {len(todo) - n} to play", flush=True)
    xeon_frame.run_remote(names, cl, 20 if div == 1 else 48, tag)
    print(f"T242_JUDGE_DONE div={div} {' '.join(names)}", flush=True)


def check_artifacts():
    import xeon_frame
    got = xeon_frame.ssh(f"cd {xeon_frame.REMOTE} && sha256sum {' '.join(ARTIFACTS)}", check=False, capture=True)
    have = dict(reversed(line.split()) for line in got.stdout.strip().splitlines())
    bad = {p: have.get(p) for p, sha in ARTIFACTS.items() if have.get(p) != sha}
    if got.returncode != 0 or bad:
        raise SystemExit(f"T242_ARTIFACTS_CHANGED {bad} rc={got.returncode}")
    print(f"T242_ARTIFACTS_OK {len(ARTIFACTS)} files on the Xeon", flush=True)


def gate(logs):
    """docs/evaluation_protocol.md's L8 rule against the adopted eval, F512 since 11/2 (reviewer-stats)."""
    rule = t233.compare(logs, FINISHED, CTRL, "L8", 8)
    res = {"L8 fin_c0-31-F512 (rule)": rule,
           "L8 fin_c0-31-F204": t233.compare(logs, FINISHED, OLD_ADOPTED, "L8", 8),
           "L8 base_c0-31-D16w512": t233.compare(logs, BASE, CTRL_BASE, "L8", 8)}
    (logs / "task242_l8.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for k, v in res.items():
        print(f"T242_L8 {k} {t233.fmt(v)}", flush=True)
    if rule["pooled"]["delta_elo"] <= L8_DROP:
        print(f"T242_VERDICT DROPPED_AT_L8 (fin_c0-31 - F512 at L8 {rule['pooled']['delta_elo']:+.1f} <= {L8_DROP})",
              flush=True)
        sys.exit(4)


def build_check():
    """F512's frames were played with the Xeon's old bin/binbo-shogi, fin_c0-31's with the new one. Task 240 (queued
    before this job) replays the routine frame with the new build; every chunk's first game carries nothing over, so
    it must equal the old build's. Stop unless its 96 chunks are complete and all first games match."""
    import t240_frame_carryover as t240
    missing = [t.name for n in (t240.A, t240.B) for _, t in t240.fresh_chunks(n) if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T242_BUILD_CHECK_MISSING: Task 240 has {len(missing)} chunks missing; decide is not read")
    bad = t240.first_games()
    if bad:
        raise SystemExit(f"T242_BUILD_CHECK_FAIL: {bad} of Task 240's first games differ; decide is not read")
    print("T242_BUILD_CHECK_OK 96 first games of the routine frame equal with the new Xeon build", flush=True)


def decide(logs):
    build_check()
    t233.same_setup(logs, FINISHED, CTRL)
    main_res = t233.compare(logs, FINISHED, CTRL)
    res = {"main fin_c0-31-F512": main_res,
           "fin_c0-31-F512_new (Task 233)": t233.compare(logs, FINISHED, t233.FINISHED),
           "fin_c0-31-F204 (same nodes, not equal time)": t233.compare(logs, FINISHED, OLD_ADOPTED)}
    lo, hi = main_res["pooled"]["ci95"]
    verdict = "STRONGER_THAN_F512" if lo > 0 else "WEAKER_THAN_F512" if hi < 0 else "NOT_SHOWN"
    res["verdict"] = verdict
    (logs / "task242_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for k, v in res.items():
        if k != "verdict":
            print(f"T242_DELTA {k} {t233.fmt(v)}", flush=True)
    print(f"T242_VERDICT {verdict} (main: fin_c0-31 - F512, one model each, CI low > 0 stronger, high < 0 weaker)",
          flush=True)


def _repo_root():
    return std_frame.paths()[0]


def selftest(logs):
    """Task 233's recorded comparisons through this module's helpers: F512_new - F512_more +19.9 [+4.6, +35.3] and
    F512_new - F512 +13.4 [-2.1, +28.8] (the latter is this task's main comparison shape)."""
    got = [t233.compare(logs, t233.FINISHED, t233.CTRL), t233.compare(logs, t233.FINISHED, CTRL)]
    want = [(19.9, 4.6, 35.3), (13.4, -2.1, 28.8)]
    for g, (d, lo, hi) in zip(got, want):
        p = g["pooled"]
        print(f"T242_SELFTEST {t233.fmt(g)}", flush=True)
        if (round(p["delta_elo"], 1), round(p["ci95"][0], 1), round(p["ci95"][1], 1)) != (d, lo, hi):
            raise SystemExit(f"T242_SELFTEST_FAIL expected {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    t233.same_setup(logs, t233.FINISHED, CTRL)
    _repo, data, *_ = std_frame.paths()
    paths = [chunk_path(data, i) for i in CHUNKS]
    specs = ranges(paths, 4)
    assert len(specs) == 128 and specs[:4] == ranges([paths[0]], 4) and all(str(EXT_DIR) in s for s in specs[8:64])
    rec = json.loads((data / "models" / CTRL_BASE / "history.json").read_text(encoding="utf-8"))
    local = {i: t194_scale.chunk_dir(data) / f"suisho5_c{i:03d}.bin" for i in range(16)}
    check_trained_hashes(rec, table(_repo_root()), local)   # F512's base: 16 chunks, 0-1 through their links
    try:
        check_trained_hashes(rec, table(_repo_root()), {i: chunk_path(data, i) for i in CHUNKS})
        raise AssertionError("a record of 16 chunks must not pass as 32")
    except RuntimeError:
        pass
    print("T242_SELFTEST_OK", flush=True)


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
    elif cmd == "judge":
        judge(int(sys.argv[2]), sys.argv[3:])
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
