#!/usr/bin/env python3
"""Play standard-frame chunks on the idle Xeon (the worker, reached over ssh) and bring the TSVs home.

Node-fixed games reproduce across machines (checked 2026-10-24: chunks of the adopted eval replayed on the Xeon
match the 14700KF records game for game, depth and nodes included), so a chunk played there is the same chunk.
`remote_measure_sets` mirrors `std_frame.measure_sets`: same commands, same TSV names; only chunks that are not
complete locally are sent. Each TSV is written under a temporary name on the Xeon and renamed when its process
exits 0, then copied back into LOGS_DIR, where `std_frame.measure_sets` reuses it. The TSV header keeps the Xeon
paths (provenance); every imported file is also listed in logs/xeon_frames.tsv.

    python xeon_frame.py EVAL [EVAL ...] [--sets s280,s281,s282 | --confirm BASE] [--micro] [--parallel 20]
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import std_frame  # noqa: E402



def _worker():
    """BINBO_WORKER_*: the environment, else the lines NAME=value of $DATA_ROOT/worker.env (kept outside git), if any."""
    f = Path(os.environ.get("DATA_ROOT") or Path.home() / "binbo-shogi-data") / "worker.env"
    lines = f.read_text(encoding="utf-8").splitlines() if f.is_file() else []
    return dict(x.strip().split("=", 1) for x in lines if x.startswith("BINBO_WORKER_") and "=" in x) | {
        k: v for k, v in os.environ.items() if k.startswith("BINBO_WORKER_") and v}


HOST = _worker().get("BINBO_WORKER_HOST", "xeon-worker")   # ssh の接続先の別名 (~/.ssh/config で定義する)
REMOTE = _worker().get("BINBO_WORKER_DATA", "")   # mirrors DATA_ROOT: the absolute data directory on the worker
PARALLEL = 20   # 2 engines x ~1.23 GB resident each (default 1 GiB hash) = ~2.45 GB per game; the Xeon has 62 GB
GB_PER_GAME = DEFAULT_GB_PER_GAME = 2.6
# 11/21 (reports/judge_speed_hash128.md): with USI_Hash=128 on both engines a game needs ~0.78 GB, and 40 games at once
# play 1.42x the games per hour of the default (20 at once, 1 GiB hash). Opt-in only: a caller passes its chunks through
# with_hash(), takes the parallelism from hash_setup(mb) and reads the records with measure_sets_hash().
HASH_PARALLEL = {128: 40}
HASH_GB_PER_GAME = {128: 0.9}


def ssh(cmd, check=True, capture=False):
    if not REMOTE:
        sys.exit("xeon_frame: set BINBO_WORKER_HOST to the ssh alias of the worker and BINBO_WORKER_DATA to the "
                 "absolute data directory on it")
    return subprocess.run(["ssh", HOST, cmd], check=check, text=True, capture_output=capture)


def remote_path(path, data):
    return f"{REMOTE}/{Path(path).relative_to(data)}"


def chunk_list(eval_name, sets, which, fv, hash_mb=None):
    """(command, local tsv) pairs exactly as std_frame.measure_sets builds them."""
    repo, data, logs, binbo, yane, anchors = std_frame.paths()
    eval_dir = data / "eval_dirs" / eval_name
    fv_opt = [] if fv == std_frame.FV_DEFAULT else ["--a-opt", f"FV_SCALE={fv}"]
    out = []
    for set_name, seeds in sets.items():
        for anchor, nodes in which.items():
            bin_b, eval_b = anchors[anchor]
            for s, tsv in zip(seeds, std_frame.tsv_names(logs, eval_name, anchor, fv, seeds, set_name, nodes,
                                                          hash_mb)):
                cmd = ["yane-vs-yane-ex", "--a-bin", yane, "--a-eval", eval_dir, *fv_opt, "--a-nodes", std_frame.NODES,
                       "--b-bin", bin_b, "--b-eval", eval_b, "--b-nodes", nodes, "--seed", s, "--games",
                       std_frame.CHUNK, "--opening-plies", "6", "--max-plies", "320"]
                out.append((cmd, tsv))
    return out


def with_hash(chunks, mb, remote_check=True):
    """The same chunks with USI_Hash=mb on both engines. The hash size changes the games (not the node budget), so
    records of different sizes must never be read as one arm: every tsv's set prefix (the part before the first "_")
    has to carry h<mb>, e.g. sets named t288h128_cf820. Raises otherwise."""
    if mb not in HASH_PARALLEL:
        raise ValueError(f"USI_Hash={mb} has not been measured (reports/judge_speed_hash128.md)")
    out = []
    for cmd, tsv in chunks:
        if std_frame.hash_mark(tsv.name) != mb:
            raise ValueError(f"{tsv.name}: the set prefix must end in h{mb}")
        if any(opt_name(a, "=") == "usi_hash" for a in cmd):
            raise ValueError(f"{tsv.name}: USI_Hash is already set")
        out.append(([*cmd, "--a-opt", f"USI_Hash={mb}", "--b-opt", f"USI_Hash={mb}"], tsv))
    check_hash([tsv for _, tsv in out], mb)   # a finished record under this name played with another size: stop
    found = local_option_files(out)   # an eval directory is copied to the Xeon as it is
    if found:
        raise RuntimeError(f"option files here would be copied to the Xeon or override the engines' options: {found}")
    if remote_check:   # False only for offline self-tests; chunks that will be played keep the default
        found = remote_option_files(out)
        if found:
            raise RuntimeError(f"option files on the Xeon would override the engines' options: {found}")
    return out


def opt_name(text, sep):
    """An option's name as the engine matches it (caseless, surrounding blanks ignored); "" when `text` has no sep."""
    text = str(text)
    return text.split(sep, 1)[0].strip().lower() if sep in text else ""


def remote_option_files(chunks):
    """engine_options.txt / eval_options.txt the engines would read at isready on the Xeon (they override what the
    command line sets, and the record's header would still say what was sent). Returns the paths that exist.
    with_hash() calls it before the games; an experiment's post-run check calls it again after them (a file put there
    while the job waited would not show in any log)."""
    data = std_frame.paths()[1]
    dirs = {REMOTE}
    for cmd, _ in chunks:
        for flag, name in (("--a-bin", None), ("--b-bin", None), ("--a-eval", "eval"), ("--b-eval", "eval")):
            path = Path(str(cmd[cmd.index(flag) + 1]))
            path = Path(remote_path(path, data)) if str(path).startswith(str(data)) else path
            dirs.add(str(path if name else path.parent))
    names = " ".join(shlex.quote(f"{d}/{f}") for d in sorted(dirs) for f in ("engine_options.txt", "eval_options.txt"))
    r = ssh(f"ls -d {names} 2>/dev/null; echo OPTION_FILES_CHECKED", check=True, capture=True)
    lines = r.stdout.split()
    if lines[-1:] != ["OPTION_FILES_CHECKED"]:
        raise RuntimeError("could not check option files on the Xeon")
    return lines[:-1]


def local_option_files(chunks):
    """The same two files next to the local engines and in the local eval directories (run_remote / remote_run rsync
    eval directories to the Xeon after with_hash() has looked there). Returns the paths that exist."""
    dirs = set()
    for cmd, _ in chunks:
        for flag, is_dir in (("--a-bin", False), ("--b-bin", False), ("--a-eval", True), ("--b-eval", True)):
            path = Path(str(cmd[cmd.index(flag) + 1]))
            dirs.add(path if is_dir else path.parent)
    return sorted(str(d / f) for d in dirs for f in ("engine_options.txt", "eval_options.txt") if (d / f).exists())


def hash_of(tsv):
    """(a, b) USI_Hash in MB as the record's header states them (extra_a=[...] extra_b=[...]); None = the default."""
    head = tsv.read_text(encoding="utf-8").split("\n", 3)[:3]
    line = next((x for x in head if x.startswith("yane_options=")), None)
    if line is None:
        raise ValueError(f"{tsv.name}: no yane_options header")
    sides = []
    for key in ("extra_a=[", "extra_b=["):
        if key not in line:
            raise ValueError(f"{tsv.name}: no {key}...] in the header")
        opts = line.split(key, 1)[1].split("]", 1)[0]
        vals = [o.split(":", 1)[1].strip() for o in opts.split(",") if opt_name(o, ":") == "usi_hash"]
        if len(vals) > 1:
            raise ValueError(f"{tsv.name}: USI_Hash set twice")
        sides.append(int(vals[0]) if vals else None)
    return tuple(sides)


def check_hash(tsvs, mb):
    """Every finished record was played with USI_Hash=mb on both engines. Raises otherwise. An unfinished file (a
    write cut short) is not checked: it is replayed and overwritten, and measure_sets_hash refuses it as incomplete."""
    for tsv in tsvs:
        if std_frame.t106.complete(tsv) and hash_of(tsv) != (mb, mb):
            raise ValueError(f"{tsv.name}: played with USI_Hash {hash_of(tsv)}, not {mb} on both sides")


def hash_setup(mb):
    """Set the memory estimate for USI_Hash=mb games and return how many to play at once (one call, so a caller
    cannot take the 40 without the smaller estimate and wait for memory the Xeon does not have). hash_setup(None)
    puts the default-hash estimate back; call it before default-hash games in the same process."""
    global GB_PER_GAME
    GB_PER_GAME = DEFAULT_GB_PER_GAME if mb is None else HASH_GB_PER_GAME[mb]
    return PARALLEL if mb is None else HASH_PARALLEL[mb]


def measure_sets_hash(eval_name, mb, sets, which, fv=std_frame.FV_DEFAULT):
    """What std_frame.measure_sets returns ({set: {anchor: rows}}, failures), for records played through with_hash().
    It never plays and never falls back to default sets or anchors: every chunk named by `sets` x `which` must be
    complete and state USI_Hash=mb on both sides, and exactly those files are combined."""
    if not sets or not which or any(not seeds for seeds in sets.values()):
        raise ValueError("sets and which must be given and non-empty")
    logs = std_frame.paths()[2]
    out, failures = {}, []
    for set_name, seeds in sets.items():
        for anchor, nodes in which.items():
            names = std_frame.tsv_names(logs, eval_name, anchor, fv, seeds, set_name, nodes, mb)
            short = [n.name for n in names if not std_frame.t106.complete(n)]
            if short:
                raise RuntimeError(f"{len(short)} chunks are not complete: {short[:3]} ...")
            check_hash(names, mb)
            rows, bad = std_frame.t106.combine(names, std_frame.CHUNK)
            out.setdefault(set_name, {})[anchor] = rows
            failures += bad
    return out, failures


def free_kb():
    try:
        return int(ssh("awk '/MemAvailable/ {print $2}' /proc/meminfo", capture=True).stdout)
    except (subprocess.CalledProcessError, ValueError):   # a network blip is not a full Xeon
        return 0


def play(job, script, parallel, tag, head, n):
    need_kb = int((parallel * GB_PER_GAME + 4) * 1024 ** 2)
    while free_kb() < need_kb:
        print(f"XEON_FRAME {tag}: waiting for {need_kb >> 20} GB free on the Xeon", flush=True)
        time.sleep(120)
    ssh(f"mkdir -p {job} {REMOTE}/logs && rm -f {job}/DONE")
    subprocess.run(["ssh", HOST, f"cat > {job}/chunks.sh"], input=script, text=True, check=True)
    # setsid -f: a plain `nohup ... &` keeps the ssh session open until the job ends (checked on the Xeon)
    driver = (f"cd {job} && setsid -f bash -c 'xargs -P {parallel} -d \"\\n\" -I CMD bash -c CMD < chunks.sh "
              f"> xargs.log 2>&1; echo $? > DONE' > /dev/null 2>&1 < /dev/null")
    ssh(driver)
    print(f"XEON_FRAME {tag}: {n} chunks sent (HEAD {head}, parallel {parallel})", flush=True)
    while ssh(f"test -f {job}/DONE", check=False).returncode != 0:
        time.sleep(60)


def run_remote(eval_names, chunks, parallel, tag):
    """Send the missing chunks to the Xeon, wait, and import the finished TSVs."""
    repo, data, logs, *_ = std_frame.paths()
    if all(std_frame.t106.complete(t) for _, t in chunks):
        print(f"XEON_FRAME {tag}: nothing to play", flush=True)
        return
    # One frame job at a time (each fills the Xeon's memory): take the lock, then also wait for free memory.
    # The missing chunks are counted and imported while holding it, so a job never replays what the job
    # before it is still playing or importing (Task 187).
    while ssh(f"mkdir -p {REMOTE}/jobs && mkdir {REMOTE}/jobs/.busy", check=False, capture=True).returncode != 0:
        print(f"XEON_FRAME {tag}: waiting for the Xeon lock", flush=True)
        time.sleep(120)
    missing = []
    try:
        todo = [(c, t) for c, t in chunks if not std_frame.t106.complete(t)]
        if not todo:
            print(f"XEON_FRAME {tag}: nothing to play", flush=True)
            return
        if len(todo) < parallel:   # a chunk is one process playing its games in order (Task 221 measured 16, not 44)
            print(f"XEON_FRAME {tag}: WARNING only {len(todo)} chunks, so at most {len(todo)} games at once "
                  f"(parallel {parallel})", flush=True)
        for name in eval_names:
            subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{name}", f"{HOST}:{REMOTE}/"], check=True)
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True,
                              capture_output=True).stdout.strip()
        job = f"{REMOTE}/jobs/{tag}"
        lines = []
        for cmd, tsv in todo:
            args = [f"{REMOTE}/bin/binbo-shogi"] + [remote_path(a, data) if str(a).startswith(str(data)) else str(a)
                                                    for a in cmd]
            out = f"{REMOTE}/logs/{tsv.name}"
            lines.append(f"cd {REMOTE} && {shlex.join(args)} > {out}.part 2>&1 && mv {out}.part {out}")
        play(job, "\n".join(lines) + "\n", parallel, tag, head, len(todo))
        stage = data / "work/xeon/import" / tag
        stage.mkdir(parents=True, exist_ok=True)
        names = [t.name for _, t in todo]
        subprocess.run(["rsync", "-a", "--files-from=-", f"{HOST}:{REMOTE}/logs/", f"{stage}/"],
                       input="\n".join(names) + "\n", text=True, check=False)
        rc = ssh(f"cat {job}/DONE", check=False, capture=True).stdout.strip()
        imported = 0
        with open(logs / "xeon_frames.tsv", "a", encoding="utf-8") as manifest:
            for _, tsv in todo:
                got = stage / tsv.name
                if got.exists() and "status=ok" in got.read_text(encoding="utf-8") and std_frame.t106.complete(got):
                    if not std_frame.t106.complete(tsv):
                        tsv.write_bytes(got.read_bytes())
                        manifest.write(f"{tsv.name}\t{HOST}\tHEAD={head}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                        imported += 1
                else:
                    missing.append(tsv.name)
        print(f"XEON_FRAME {tag}: xargs rc={rc} imported={imported} missing={len(missing)}", flush=True)
    finally:
        ssh(f"rmdir {REMOTE}/jobs/.busy", check=False)
    if missing:
        raise RuntimeError(f"Xeon chunks did not finish: {missing[:5]} ...")


def remote_measure_sets(eval_name, sets=None, which=None, fv=std_frame.FV_DEFAULT, parallel=PARALLEL, tag=None):
    """Play `eval_name`'s missing chunks on the Xeon, then return std_frame.measure_sets (all reused locally)."""
    sets = sets or std_frame.SEED_SETS
    which = which or std_frame.ANCHORS_TASK203
    tag = tag or f"{eval_name}_{'_'.join(sets)}_{'_'.join(which)}"
    run_remote([eval_name], chunk_list(eval_name, sets, which, fv), parallel, tag)
    return std_frame.measure_sets(eval_name, fv=fv, sets=sets, which=which)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+")
    ap.add_argument("--confirm", type=int, help="fresh confirmation set from this base seed (std_frame.spaced_set)")
    ap.add_argument("--micro", action="store_true", help="the micro confirmation anchor instead of the routine two")
    ap.add_argument("--prefix", default=None, help="set name for --confirm (default conf<base>)")
    ap.add_argument("--parallel", type=int, default=PARALLEL)
    args = ap.parse_args()
    sets = ({args.prefix or f"conf{args.confirm}": std_frame.spaced_set(args.confirm)} if args.confirm
            else std_frame.SEED_SETS)
    which = std_frame.CONFIRM_ANCHORS_TASK203 if args.micro else std_frame.ANCHORS_TASK203
    chunks = [c for name in args.evals for c in chunk_list(name, sets, which, std_frame.FV_DEFAULT)]
    run_remote(args.evals, chunks, args.parallel, f"{'+'.join(args.evals)}_{'_'.join(sets)}_{'_'.join(which)}")


if __name__ == "__main__":
    main()
