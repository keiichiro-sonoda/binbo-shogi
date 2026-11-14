#!/usr/bin/env python3
"""Task 261 (reports/task261_selfplay_adopted.md): the adopted eval's own self-play, as material for the next finish.
Data only: no training and no judging here (the finish test is pre-registered separately once the base is decided).

  preflight  checks only (eval, engine and code on the Xeon, disk, lock), changes nothing but the eval copy
  xeon       Task 204/208's recipe on the Xeon (t153_selfplay_gen.py gen: 150,000 games, depth 9, to mate, 48
             processes, then qs with the same eval), with the wide engine (wide-avx2) and the adopted eval instead.
             Takes the Xeon's shared lock jobs/.busy with an owner file (Task 250's helper). The owner is written
             here before the lock is taken, so a rerun recognises its own lock (Codex R1 3). Only the shell that
             wins `mkdir START.d` runs the generation, writes DONE and then frees the lock, so a resent launch never
             starts a second one (Codex R1 1); a local abort before the start frees the lock only after winning
             the same START.d itself (a cancel), never while a generation may run (Codex R1 2). Only one local
             `xeon` runs at a time (flock on work/task261/xeon.lock), so the owner is made once (Codex R2 2); a lock
             taken after the generation ended or was cancelled is freed at once (Codex R2 1). Waits for DONE.
  home       brings the games home, assembles and compacts them (as Task 208), checks and prints the counts.
             Runs outside the Xeon queue (the queue job starts it with scripts/detached.sh).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import std_frame  # noqa: E402
import t250_confirm256 as t250  # noqa: E402
import xeon_frame  # noqa: E402

TAG = "task261"
EVAL = "task247_fin_c0-31-lrdecay"                      # the adopted eval (11/7)
ENGINE = "engines/yaneuraou_wide/wide-avx2"             # the Xeon's wide build, as the judging frame (Task 198)
ENGINE_SHA = "d18183f630c6fcf10a964fb483234d45f0a3dca8873363f112dfb722bb505942"
SEED = 20272610                                         # Tasks 196/204/208 used 20271960/20272040/20272080
GAMES, DEPTH, PROCS = 150000, 9, 48
GEN_ARGS = ["--eval-limit", "32000", "--max-ply", "320", "--nodes-cap", "10000000"]   # as Tasks 204 and 208
CODE = ["experiments/alphazero/t153_selfplay_gen.py", "experiments/alphazero/qs_replace.py",
        "experiments/alphazero/t146_self_relabel.py", "trainer/kp.py", "trainer/mirror.py", "trainer/__init__.py"]
R = xeon_frame.REMOTE                                   # <worker home>/binbo-work/data
RROOT = R.rsplit("/", 1)[0]                              # <worker home>/binbo-work
RREPO = f"{RROOT}/repo"
W = f"{R}/work/{TAG}"
MIN_FREE_XEON_GB = 20                                   # Task 204's games + qs took 6.5 GB
MIN_FREE_HOME_GB = 20                                   # games + qs (~7 GB) + cache (~3 GB) + compact (~2 GB) + margin


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def remote(cmd):
    """stdout of cmd on the Xeon; a failure to answer is retried (Task 250's helper), a failing cmd is an error."""
    r = t250._ssh(xeon_frame, cmd)
    while r is None or r.returncode == 255:
        print(f"T261_NO_ANSWER {cmd[:60]!r}; trying again in 60 s", flush=True)
        time.sleep(60)
        r = t250._ssh(xeon_frame, cmd)
    if r.returncode != 0:
        raise SystemExit(f"T261_REMOTE_FAIL rc={r.returncode} {cmd[:80]!r}: {r.stderr.strip()[:300]}")
    return r.stdout


def free_gb(path):
    return shutil.disk_usage(path).free / 2**30


def owner_for(data):
    """One owner name per task, written before the lock is taken (Codex R1 3). Called only under the local flock."""
    path = data / "work" / TAG / "owner.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"owner.txt.{os.getpid()}.tmp")
        tmp.write_text(f"owner_{TAG}_{secrets.token_hex(6)}\n")
        os.replace(tmp, path)
    return path.read_text().strip()


def remote_state():
    """DONE (the generation ended, rc in the file), START (someone won START.d), CANCELLED (a local cancel won it)."""
    return set(remote(f"test -e {W}/DONE && echo DONE; test -d {W}/START.d && echo START; "
                      f"test -e {W}/START.d/CANCELLED && echo CANCELLED; true").split())


def cancel():
    """Take START.d ourselves. True when a cancel holds it (no generation can ever start, so the lock may be freed);
    False when the remote shell won it (it runs, and frees the lock itself after DONE). A resend is harmless."""
    out = remote(f"mkdir -p {W}; if mkdir {W}/START.d 2>/dev/null; then touch {W}/START.d/CANCELLED; fi; "
                 f"test -e {W}/START.d/CANCELLED && echo CANCELLED; true")
    return "CANCELLED" in out


def release(owner):
    """Task 250's release with a per-call guard directory: only the shell that takes .rel_<owner>_<nonce> removes
    anything, so a resend after a lost reply never acts twice, and a later call with the same owner is not blocked
    by an earlier call's guard."""
    jobs, rel = f"{R}/jobs", f"{R}/jobs/.rel_{owner}_{secrets.token_hex(4)}"
    while "MINE" in remote(f"if mkdir {rel} 2>/dev/null; then if test -e {jobs}/.busy/{owner}; then "
                           f"rm -f {jobs}/.busy/{owner} && rmdir {jobs}/.busy; fi; fi; "
                           f"test -e {jobs}/.busy/{owner} && echo MINE; true"):
        time.sleep(60)


def preflight(data, repo):
    """Everything the generation depends on, before the lock is taken."""
    local_eval = data / "eval_dirs" / EVAL
    want_eval = sha256(local_eval / "nn.bin")
    if (local_eval / "eval_options.txt").exists():
        raise SystemExit("T261_PREFLIGHT eval_options.txt would override the fixed options")
    subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{EVAL}", f"{xeon_frame.HOST}:{R}/"], check=True)
    out = remote(f"sha256sum {R}/eval_dirs/{EVAL}/nn.bin {R}/{ENGINE}; test ! -e {R}/eval_dirs/{EVAL}/eval_options.txt"
                 f" && echo NO_OPTIONS; df -BG --output=avail {R} | tail -1; "
                 f"cd {RREPO} && md5sum {' '.join(CODE)}")
    lines = out.splitlines()
    bad = []
    if lines[0].split()[0] != want_eval:
        bad.append("eval nn.bin differs on the Xeon")
    if lines[1].split()[0] != ENGINE_SHA:
        bad.append("engine sha256")
    if lines[2] != "NO_OPTIONS":
        bad.append("eval_options.txt on the Xeon")
    if int(lines[3].strip().rstrip("G")) < MIN_FREE_XEON_GB:
        bad.append(f"Xeon free {lines[3].strip()} < {MIN_FREE_XEON_GB}G")
    local_md5 = subprocess.run(["md5sum", *CODE], cwd=repo, text=True, capture_output=True, check=True).stdout.split("\n")
    if [l.split()[0] for l in lines[4:4 + len(CODE)]] != [l.split()[0] for l in local_md5[:len(CODE)]]:
        bad.append("generator code differs between here and the Xeon repo copy")
    if bad:
        raise SystemExit("T261_PREFLIGHT_FAIL " + "; ".join(bad))
    state = remote_state()
    print(f"T261_PREFLIGHT_OK eval={want_eval[:12]} engine={ENGINE_SHA[:12]} xeon_free={lines[3].strip()} "
          f"state={sorted(state) or ['new']}", flush=True)
    return state


def body(owner):
    """The remote shell. It runs only if it wins `mkdir START.d` (a resent launch or a cancel loses and does nothing):
    RUN, gen && qs (both with the wide engine), DONE (written atomically), then the lock is freed while this run's
    owner file is in it."""
    env = (f"export DATA_ROOT={R} PYTHONPATH={RREPO}:{RROOT}/pylib YANE={R}/{ENGINE} "
           f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1")
    gen = f"python3 -B {RREPO}/experiments/alphazero/t153_selfplay_gen.py"
    common = f"--engine {R}/{ENGINE} --eval-dir {R}/eval_dirs/{EVAL}"
    return (f"if mkdir {W}/START.d 2>/dev/null; then echo {owner} $(date '+%F_%T') > {W}/START.d/RUN; "
            f"{env}; cd {RREPO}; "
            f"({gen} gen --games {GAMES} --depth {DEPTH} --procs {PROCS} --out {W} {' '.join(GEN_ARGS)} {common} "
            f"--seed {SEED} > {W}/gen.log 2>&1 && {gen} qs --work {W} --procs {PROCS} {common} > {W}/qs.log 2>&1); "
            f"echo $? > {W}/DONE.tmp && mv {W}/DONE.tmp {W}/DONE; "
            f"if test -e {R}/jobs/.busy/{owner}; then rm -f {R}/jobs/.busy/{owner} && rmdir {R}/jobs/.busy; fi; fi")


CANCELLED_HELP = ("an earlier launch was cancelled before it started; check the Xeon, then remove "
                  f"{W}/START.d and the local work/{TAG}/owner.txt by hand before a rerun")


def xeon(data, repo):
    guard = data / "work" / TAG / "xeon.lock"
    guard.parent.mkdir(parents=True, exist_ok=True)
    held = open(guard, "w")
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("T261_BUSY: another local `xeon` run of this task is active")
    state = preflight(data, repo)
    if "CANCELLED" in state:
        raise SystemExit("T261_CANCELLED " + CANCELLED_HELP)
    if "START" not in state:
        owner = owner_for(data)
        t250.acquire(xeon_frame, owner)   # returns at once if the lock already holds this owner (an earlier run)
        print(f"T261_LOCK {owner} {time.strftime('%F %T')}", flush=True)
        state = remote_state()            # again under the lock (Codex R1 1)
        if state & {"DONE", "CANCELLED"}:
            # the generation ended (its shell frees its own lock after DONE) or can never start: no generation can
            # run under this lock, so free it now (Codex R2 1)
            release(owner)
            print(f"T261_FREED_LATE_LOCK state={sorted(state)}", flush=True)
            if "CANCELLED" in state:
                raise SystemExit("T261_CANCELLED " + CANCELLED_HELP)
        elif "START" not in state:
            try:
                remote(f"mkdir -p {W} && setsid -f bash -c {shlex.quote(body(owner))} > /dev/null 2>&1 < /dev/null")
                for _ in range(12):
                    time.sleep(10)
                    if "START" in remote_state():
                        break
                else:
                    raise RuntimeError("no START.d within 120 s")
            except BaseException as e:
                if cancel():
                    release(owner)
                    print(f"T261_CANCELLED_AND_FREED {e!r}", flush=True)
                else:
                    print(f"T261_STARTED_ANYWAY {e!r}: the generation runs and frees the lock itself; rerun to wait",
                          flush=True)
                raise
        print(f"T261_LAUNCH_STEP_DONE {time.strftime('%F %T')} state={sorted(remote_state())} games={GAMES} "
              f"depth={DEPTH} procs={PROCS} seed={SEED}", flush=True)
    else:
        print("T261_ALREADY_STARTED: waiting for the running or finished generation (no second launch)", flush=True)
    if "CANCELLED" in remote_state():
        raise SystemExit("T261_CANCELLED " + CANCELLED_HELP)
    while True:
        out = remote(f"cat {W}/DONE 2>/dev/null; tail -1 {W}/gen.log 2>/dev/null; true").splitlines()
        if out and out[0].strip().isdigit():
            rc = int(out[0])
            break
        print(f"T261_WAIT {time.strftime('%F %T')} {out[-1][:120] if out else ''}", flush=True)
        time.sleep(300)
    print(f"T261_XEON_DONE rc={rc} {time.strftime('%F %T')}", flush=True)
    if rc != 0:
        raise SystemExit(2)


def home(data, repo, py):
    local = data / "work" / TAG
    if remote(f"cat {W}/DONE").strip() != "0":
        raise SystemExit("T261_HOME: the Xeon generation has not finished with rc 0")
    have = free_gb(data)
    if have < MIN_FREE_HOME_GB or (data / "run/DISK_LOW").exists():
        raise SystemExit(f"T261_DISK_STOP free={have:.1f}GB: not bringing the data home")
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", f"{xeon_frame.HOST}:{W}/", f"{local}/"], check=True)
    last = json.loads((local / "last_gen.json").read_text(encoding="utf-8"))
    cfg = json.loads((local / "manifest.json").read_text(encoding="utf-8"))["config"]
    bad = []
    if last["new_games"] + last["reused_games"] != GAMES:
        bad.append(f"games {last}")
    if cfg["seed"] != SEED or cfg["engine"]["engine_sha256"] != ENGINE_SHA or \
            cfg["engine"]["eval_sha256"] != sha256(data / "eval_dirs" / EVAL / "nn.bin"):
        bad.append("manifest seed/engine/eval")
    if bad:
        raise SystemExit("T261_HOME_FAIL " + "; ".join(bad))
    env = dict(os.environ, PYTHONPATH=str(repo))
    gen = [py, "-B", str(HERE / "t153_selfplay_gen.py")]
    if not (local / "cache").exists():   # assemble publishes the cache atomically (tmp dir + rename)
        subprocess.run([*gen, "assemble", "--work", local, "--out", local / "cache"], cwd=repo, env=env, check=True)
    compact = local / "cache_compact"
    if compact.exists() and not (compact / "compact.json").exists():   # an interrupted compact (Codex R1 4)
        shutil.rmtree(compact)
    if not compact.exists():
        subprocess.run([py, "-B", "-m", "trainer.compact_cache", local / "cache", local / "cache_compact"],
                       cwd=repo, env=env, check=True)
    meta = json.loads((local / "cache/meta.json").read_text(encoding="utf-8"))
    print(f"T261_DATA_READY n_train={meta['n_train']} counts={meta.get('counts')} outcomes={last['outcomes']} "
          f"seconds={last['seconds']:.0f} {time.strftime('%F %T')}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("preflight", "xeon", "home"))
    a = p.parse_args()
    repo, data, *_ = std_frame.paths()
    if a.cmd == "preflight":
        preflight(data, repo)
    elif a.cmd == "xeon":
        xeon(data, repo)
    else:
        home(data, repo, sys.executable)


if __name__ == "__main__":
    main()
