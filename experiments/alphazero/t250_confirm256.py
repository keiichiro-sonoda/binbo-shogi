#!/usr/bin/env python3
"""Task 250: type 1's first confirmation answers without carryover (width 256), and L8 checked on them once
(reports/task250_confirm256.md).

Task 246 found L8 USABLE on nine dev arms (k 0.87 [0.74, 0.99]). The rule (docs/known_answers.md, 11/2) is to
confirm a cheap method once on answers it was never shaped on. The author chose (11/4 19:00, "256で準備して") to make
them for width 256, the dev arms' width. The arms are every 256x2-32-32 model of the public-data family made in Task
221 or later, plus F204 replayed on the new openings, chosen by that rule and not by any value. Each plays the answer
frame (R203, 100k nodes, no carryover) and L8 (1/8 nodes, no carryover) on three sets never played before.

    python t250_confirm256.py preflight
    python t250_confirm256.py xeon <arm>     one arm on the Xeon: the answer frame (parallel 20), then L8 (parallel 48)
    python t250_confirm256.py enqueue        one Xeon queue job per arm, named after Task 247's so those go first
    python t250_confirm256.py decide         the nine arms' answers; L8 on them; the comparison with Task 246's slope
    python t250_confirm256.py selftest       arms against themselves, a swap, names, power
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t216_lowfi as t216  # noqa: E402
import t240_frame_carryover as t240  # noqa: E402
import t243_fresh_answers as t243  # noqa: E402
import t244_lowfi_fresh as t244  # noqa: E402
import t246_more_arms as t246  # noqa: E402

# every 256x2-32-32 model of the public-data family from Task 221 on (eval_dirs, nn.bin 64,217,066 bytes), then F204
ARMS = ["task205_F204", "task226_fin_b4096", "task226_base_b4096", "task231_fin_drop2000cp",
        "task231_base_drop2000cp", "task231_fin_s2", "task231_base_s2", "task231_fin_drop2000cp_s2",
        "task231_base_drop2000cp_s2"]
NN_BYTES = 64_217_066
# predicted F204-relative values, for the power simulation only (never for a verdict): R203 with carryover for the
# finishes (Task 226 / 231), L8 with carryover for the bases (base - D16w_lazy, plus D16w_lazy - F204 = -44.8 fresh)
PRED = {"task205_F204": 0.0, "task226_fin_b4096": -9.8, "task226_base_b4096": 6.6 - 44.8,
        "task231_fin_drop2000cp": -11.3, "task231_base_drop2000cp": -89.1 - 44.8, "task231_fin_s2": -14.6,
        "task231_base_s2": -44.8, "task231_fin_drop2000cp_s2": -14.6 + 2.9, "task231_base_drop2000cp_s2": -89.1 - 44.8}
SETS = {f"cf{b // 1000 % 1000}": std_frame.spaced_set(b) for b in (20360000, 20361000, 20362000)}
PREFIX = "t250_"
PAIRS = [(a, b) for i, a in enumerate(ARMS) for b in ARMS[i + 1:]]   # 36
N_OPEN = 2400                                                         # 3 sets x 2 yardsticks x 8 chunks x 50
BOOT, BOOT_SEED = 10000, 20501104
CHI2_7_95 = 14.067   # 9 arms less the mean and the slope
K_MIN = t244.K_MIN   # 0.5
# the two bases of one recipe (decided positions dropped, two seeds) carry ~72% of k's weight and sit beyond the dev
# range: named here before any game, never chosen by value; k without them is a description in every outcome
FAR = ["task231_base_drop2000cp", "task231_base_drop2000cp_s2"]


def answer_chunks(name):
    import xeon_frame
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in xeon_frame.chunk_list(name, SETS, std_frame.ANCHORS_TASK203, std_frame.FV_DEFAULT)]


def cheap_chunks(name):
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in t216.chunk_list(name, std_frame.FV_DEFAULT, 8, sets=SETS)]


def all_names():
    return [t.name for n in ARMS for _, t in answer_chunks(n) + cheap_chunks(n)]


def fresh_check(logs, remote_names=()):
    """The new sets' openings: no overlap with each other, the routine sets, or any TSV in logs (or on the Xeon,
    remote_names) but this task's own (Task 245's check; a chunk with seed s draws openings s .. s + n/2 - 1)."""
    own = set(all_names())
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(b > c for (_, b), (c, _) in zip(mine, mine[1:])):
        raise SystemExit("T250: the sets' chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for ss in std_frame.SEED_SETS.values() for u in ss):
        raise SystemExit("T250: the sets overlap a routine seed set")
    import re
    other = []
    for name in [p.name for p in logs.glob("*.tsv")] + list(remote_names):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", name)
        if m and name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(name)
    if other:
        raise SystemExit(f"T250: the sets' openings were played before: {other[:3]}")


def preflight():
    import xeon_frame
    _repo, data, logs, *_ = std_frame.paths()
    for n in ARMS:
        p = data / "eval_dirs" / n / "nn.bin"
        if not p.exists() or p.stat().st_size != NN_BYTES:
            raise SystemExit(f"T250: eval_dirs/{n}/nn.bin is missing or not 256x2-32-32 ({NN_BYTES} bytes)")
    names = all_names()
    if len(names) != 9 * 96 or len(set(names)) != len(names) or not all(x.startswith(PREFIX) for x in names):
        raise SystemExit("T250: chunk names are not 864 unique t250_ names (9 arms x (48 answer + 48 L8))")
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '*.tsv' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T250_XEON_UNREACHABLE rc={r.returncode} while listing the Xeon's TSVs")
    fresh_check(logs, r.stdout.split())   # gpt-6.1-sol (1st round): TSVs that live only on the Xeon count too
    got = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/bin/binbo-shogi", capture=True).stdout.split()[0]
    if got != t240.XEON_BINBO_SHA:
        raise SystemExit(f"T250: Xeon bin/binbo-shogi is {got[:12]}, not {t240.XEON_BINBO_SHA[:12]}")
    done = sum(t106.complete(t) for n in ARMS for _, t in answer_chunks(n) + cheap_chunks(n))
    print(f"T250_PREFLIGHT ok arms={len(ARMS)} chunks={len(names)} complete={done} xeon_binbo={got[:12]}", flush=True)


# this Task's remote jobs keep per-run markers (driver_body): a run may be playing while it has START_<n>.d and no
# DONE_<n> (a cancel writes its DONE_<n> after taking START_<n>.d); other tags keep xeon_frame's chunks.sh / DONE
RUNNING_SH = ("for s in {job}/START_*.d; do test -d \"$s\" || continue; n=${{s##*/START_}}; n=${{n%.d}}; "
              "test -f {job}/DONE_$n || echo RUNNING; done")


def pre_import(xeon_frame, cl, tag):   # Task 245's / 247's (reviewed there), for t250_ names
    """Before playing: stop if an earlier job of this tag has no DONE (still running, or died without one), then
    import the chunks it finished, so a restart neither shares a running job's files nor replays finished chunks."""
    import subprocess
    import time
    _repo, data, logs, *_ = std_frame.paths()
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    rc = xeon_frame.ssh(f"{RUNNING_SH.format(job=job)} | grep -q RUNNING && exit 10; true", check=False).returncode
    if rc == 10:
        raise SystemExit(f"T250_XEON_JOB_LEFT {job} has a START_<n>.d without DONE_<n>: wait for it, or check on the "
                         f"Xeon that no chunk of it runs (ps), then write that DONE_<n> by hand and rerun "
                         f"(reports/task250_confirm256.md 止まったとき)")
    if rc != 0:
        raise SystemExit(f"T250_XEON_UNREACHABLE rc={rc} while checking {job}; rerun when ssh works")
    stage = data / "work/xeon/import" / tag
    stage.mkdir(parents=True, exist_ok=True)
    todo = {t.name: t for _, t in cl if not t106.complete(t)}
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name '{PREFIX}*.tsv' -printf '%f\\n'", check=False,
                       capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T250_XEON_UNREACHABLE rc={r.returncode} while listing finished chunks")
    there = [x for x in r.stdout.split() if x in todo]
    if there:
        subprocess.run(["rsync", "-a", "--files-from=-", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/logs/", f"{stage}/"],
                       input="\n".join(there) + "\n", text=True, check=True)
    n = 0
    with open(logs / "xeon_frames.tsv", "a", encoding="utf-8") as manifest:
        for name in there:
            t, got = todo[name], stage / name
            if got.exists() and "status=ok" in got.read_text(encoding="utf-8") and t106.complete(got):
                t.write_bytes(got.read_bytes())
                manifest.write(f"{t.name}\t{xeon_frame.HOST}\tpre_import\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                n += 1
    print(f"T250_PRE_IMPORT {tag}: {n} finished chunks imported, {len(todo) - n} to play", flush=True)


def xeon(arm):
    """gpt-6.1-sol (1st round): xeon_frame.run_remote frees the Xeon's shared lock (jobs/.busy) in a `finally`, so a
    KeyboardInterrupt would free it while the remote job still plays, and Task 247's next job could start on top.
    Here SIGINT is ignored, so only signals that skip `finally` (TERM, HUP, KILL) stop this process: the lock stays,
    later jobs wait, and the remedy is by hand (reports/task250_confirm256.md 止まったとき). The shared code is not
    changed while Task 247 runs. Before playing, any job of any tag on the Xeon without DONE stops this one. The
    games go through remote_run, which holds the lock until the remote job is known to have ended."""
    import signal
    import xeon_frame
    if arm not in ARMS:
        raise SystemExit(f"T250: {arm} is not an arm")
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    preflight()
    rc = xeon_frame.ssh(f"for d in {xeon_frame.REMOTE}/jobs/*/; do case $d in */task250_*) "
                        f"{RUNNING_SH.format(job='$d')} | grep -q RUNNING && echo $d;; *) test -f $d/chunks.sh && "
                        f"! test -f $d/DONE && echo $d;; esac; done; true", check=False, capture=True)
    if rc.returncode != 0 or rc.stdout.strip():
        raise SystemExit(f"T250_XEON_JOB_LEFT rc={rc.returncode} jobs without DONE: {rc.stdout.split()[:3]} "
                         f"(reports/task250_confirm256.md 止まったとき)")
    a, b = answer_chunks(arm), cheap_chunks(arm)
    pre_import(xeon_frame, a, f"task250_{arm}_answer")
    remote_run(xeon_frame, arm, a, xeon_frame.PARALLEL, f"task250_{arm}_answer")
    xeon_frame.GB_PER_GAME = 0.6   # Task 216: two engines with a 64 MB hash
    pre_import(xeon_frame, b, f"task250_{arm}_l8")
    remote_run(xeon_frame, arm, b, 48, f"task250_{arm}_l8")
    missing = [t.name for _, t in a + b if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T250_MISSING {arm}: {len(missing)} chunks after the Xeon jobs, e.g. {missing[:2]}")
    print(f"T250_ARM_DONE {arm}", flush=True)


def _ssh(xeon_frame, cmd):
    """xeon_frame.ssh that also turns a failure to start ssh (OSError) into "no answer" (None)."""
    try:
        return xeon_frame.ssh(cmd, check=False, capture=True)
    except OSError as e:
        print(f"T250_SSH_OSERROR {e!r}", flush=True)
        return None


def _answer(xeon_frame, cmd, what):
    """Run cmd until ssh answers (rc 0); return its stdout. No answer is retried every 60 s, never taken as one."""
    import time
    while True:
        r = _ssh(xeon_frame, cmd)
        if r is not None and r.returncode == 0:
            return r.stdout
        print(f"T250_NO_ANSWER {what}; trying again in 60 s", flush=True)
        time.sleep(60)


def acquire(xeon_frame, owner):
    """Take the Xeon's shared lock jobs/.busy (the one xeon_frame.run_remote waits on) with an owner file inside,
    named per call (tag + a random nonce), so a lost reply cannot hide whose lock it is, two calls of one tag are
    told apart, and the shared `rmdir .busy` of another job cannot free it (gpt-6.1-sol, 4th and 5th rounds)."""
    import time
    jobs = f"{xeon_frame.REMOTE}/jobs"
    while True:
        out = _answer(xeon_frame, f"mkdir -p {jobs}; if mkdir {jobs}/.busy 2>/dev/null; then touch "
                                  f"{jobs}/.busy/{owner}; fi; test -e {jobs}/.busy/{owner} && echo MINE; true",
                      f"taking the lock as {owner}")
        if "MINE" in out:
            return
        print(f"T250_LOCK_WAIT {owner}: the Xeon lock is held by another job; trying again in 120 s", flush=True)
        time.sleep(120)


def release(xeon_frame, owner):
    """Free the lock only while this call's owner file is in it, so a resend after a lost reply never removes a
    lock another job took meanwhile (gpt-6.1-sol, 5th round); stop once an answer shows the owner file gone."""
    import time
    jobs = f"{xeon_frame.REMOTE}/jobs"
    # only the shell that takes jobs/.rel_<owner> removes anything, so a stalled first try and its resend never both
    # act (gpt-6.1-sol, 6th round); the lock stays while the owner file is there, and an empty .busy blocks everyone
    while "MINE" in _answer(xeon_frame, f"if mkdir {jobs}/.rel_{owner} 2>/dev/null; then if test -e {jobs}/.busy/{owner}; "
                                        f"then rm -f {jobs}/.busy/{owner} && rmdir {jobs}/.busy; fi; fi; "
                                        f"test -e {jobs}/.busy/{owner} && echo MINE; true", f"freeing the lock of {owner}"):
        time.sleep(60)


def driver_body(nonce, parallel):
    """The remote job's shell (run by `setsid -f bash -c '<this>'` in the job directory). It starts only if it wins
    `mkdir START_<nonce>.d` (a cancel takes the same directory, so a late start after a cancel never plays), runs
    xargs in its own process group, and writes DONE_<nonce> only when no process of that group is left, so a killed
    xargs with live chunk processes is not taken for an ended job (gpt-6.1-sol, 5th round; tested locally 11/4
    19:40). Every marker is per run (6th round): a stalled cancel of an old run can only write its own DONE."""
    return (f"if mkdir START_{nonce}.d 2>/dev/null; then echo $$ > LAUNCHED_{nonce}; "
            f"setsid xargs -P {parallel} -d \"\\n\" -I CMD bash -c CMD < chunks.sh > xargs.log 2>&1 & x=$!; wait $x; "
            f"rc=$?; while kill -0 -- -$x 2>/dev/null; do sleep 5; done; echo $rc > DONE_{nonce}; fi")


def remote_run(xeon_frame, arm, chunks, parallel, tag):
    """xeon_frame.run_remote and play, with the lock held until the remote job is known to have ended
    (gpt-6.1-sol, 1st to 5th rounds: the shared run_remote frees the lock in a `finally`, so an exception or a dead
    process could leave the Xeon playing with the lock free, and the queue's next job would play on top).
    - Lock: jobs/.busy with an owner file per call (acquire / release).
    - The remote job starts only by winning START_<nonce>.d and writes DONE only when its process group is empty
      (driver_body). On an exception this call cancels by taking the same directory: if the cancel wins, it
      writes DONE (`not_launched`) at once; if the start won, it waits for DONE (no answer counts as running).
      Then it frees the lock and raises. The queue job fails; enqueue the arm again (pre_import takes what
      finished).
    - If this process dies anywhere, the lock stays with its owner file and later jobs wait (remedy by hand,
      reports/task250_confirm256.md 止まったとき).
    The shared xeon_frame.py is not changed while Task 247 runs."""
    import shlex
    import subprocess
    import time
    import uuid
    repo, data, logs, *_ = std_frame.paths()
    if all(t106.complete(t) for _, t in chunks):
        print(f"T250_REMOTE {tag}: nothing to play", flush=True)
        return
    nonce = uuid.uuid4().hex[:12]
    owner = f"owner_{tag}_{nonce}"
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    acquire(xeon_frame, owner)
    try:
        todo = [(c, t) for c, t in chunks if not t106.complete(t)]
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{arm}", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/"],
                       check=True)
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True,
                              capture_output=True).stdout.strip()
        lines = []
        for cmd, tsv in todo:
            args = [f"{xeon_frame.REMOTE}/bin/binbo-shogi"] + [
                xeon_frame.remote_path(x, data) if str(x).startswith(str(data)) else str(x) for x in cmd]
            out = f"{xeon_frame.REMOTE}/logs/{tsv.name}"
            lines.append(f"cd {xeon_frame.REMOTE} && {shlex.join(args)} > {out}.part 2>&1 && mv {out}.part {out}")
        need_kb = int((parallel * xeon_frame.GB_PER_GAME + 4) * 1024 ** 2)
        while xeon_frame.free_kb() < need_kb:
            print(f"T250_REMOTE {tag}: waiting for {need_kb >> 20} GB free on the Xeon", flush=True)
            time.sleep(120)
        xeon_frame.ssh(f"mkdir -p {job} {xeon_frame.REMOTE}/logs")
        subprocess.run(["ssh", xeon_frame.HOST, f"cat > {job}/chunks.sh"], input="\n".join(lines) + "\n", text=True,
                       check=True)
        xeon_frame.ssh(f"cd {job} && setsid -f bash -c {shlex.quote(driver_body(nonce, parallel))} "
                       f"> /dev/null 2>&1 < /dev/null")
        print(f"T250_REMOTE {tag}: {len(todo)} chunks sent (HEAD {head}, parallel {parallel}, run {nonce})", flush=True)
        while "DONE" not in _answer(xeon_frame, f"test -f {job}/DONE_{nonce} && echo DONE; true", f"polling {tag}"):
            time.sleep(60)
        stage = data / "work/xeon/import" / tag
        stage.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", "--files-from=-", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/logs/", f"{stage}/"],
                       input="\n".join(t.name for _, t in todo) + "\n", text=True, check=False)
        rc = _answer(xeon_frame, f"cat {job}/DONE_{nonce}", f"reading {tag}'s DONE").strip()
        imported, missing = 0, []
        with open(logs / "xeon_frames.tsv", "a", encoding="utf-8") as manifest:
            for _, tsv in todo:
                got = stage / tsv.name
                if got.exists() and "status=ok" in got.read_text(encoding="utf-8") and t106.complete(got):
                    if not t106.complete(tsv):
                        tsv.write_bytes(got.read_bytes())
                        manifest.write(f"{tsv.name}\t{xeon_frame.HOST}\tHEAD={head}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
                        imported += 1
                else:
                    missing.append(tsv.name)
        print(f"T250_REMOTE {tag}: xargs rc={rc} imported={imported} missing={len(missing)}", flush=True)
    except Exception as e:   # noqa: BLE001 - keep the lock until the remote job is known to have ended
        print(f"T250_REMOTE_ERROR {tag}: {e!r}; cancelling run {nonce}, holding the lock until it has ended", flush=True)
        cancel = (f"mkdir -p {job} && cd {job} && if mkdir START_{nonce}.d 2>/dev/null; then echo not_launched > "
                  f"DONE_{nonce}; fi; test -f DONE_{nonce} && echo ENDED; true")
        while "ENDED" not in _answer(xeon_frame, cancel, f"cancelling or waiting for {tag}"):
            time.sleep(60)
        release(xeon_frame, owner)
        raise
    release(xeon_frame, owner)
    if missing:
        raise SystemExit(f"T250_MISSING {tag}: {len(missing)} chunks did not finish, e.g. {missing[:3]}")


def enqueue():
    """One job per arm, named 240_t250_<i>_<arm>.sh: the queue takes names in order, so a pending Task 247 job
    (235_t247_*) always goes first and waits at most one arm (about an hour)."""
    _repo, data, *_ = std_frame.paths()
    q = data / "work/queue/xeon"
    for i, n in enumerate(ARMS):
        name = f"240_t250_{i}_{n}.sh"
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T250_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")   # gpt-6.1-sol (1st round): the runner takes *.sh only, so write, then rename
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t250_confirm256.py xeon {n}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T250_ENQUEUED {job}", flush=True)


# ---------------------------------------------------------------- the analysis

def tier(am, cm, idx, time_ratio, k_dev):
    """Task 246's tier rule on the nine confirmation arms (no out-of-sample part: none of them shaped anything), and
    the slope against Task 246's dev slope."""
    pa, ba = t244.arm_boot(am, idx)
    pc, bc = t244.arm_boot(cm, idx)
    x, y = np.array([pa[n] for n in ARMS]), np.array([pc[n] for n in ARMS])
    xb, yb = np.array([ba[n] for n in ARMS]), np.array([bc[n] for n in ARMS])
    sa, sc = xb.std(axis=1), yb.std(axis=1)
    kb = t244.slope(xb, yb)
    k = float(t244.slope(x, y))
    r = (y - y.mean()) - k * (x - x.mean())
    v = sc ** 2 + k ** 2 * sa ** 2
    chi2 = float((r ** 2 / v).sum())
    k_ci = t240.ci(kb)
    rule = "BIASED" if chi2 > CHI2_7_95 else ("USABLE" if k_ci[0] >= K_MIN else "FLAT")
    # the slope against the dev one: the confirmation draws give k's SD here; Task 246's CI gives the dev SD
    sd_c = float(np.std(kb))
    sd_d = (k_dev["ci"][1] - k_dev["ci"][0]) / (2 * 1.96)
    sd_diff = float(np.hypot(sd_c, sd_d))
    z = (k - k_dev["k"]) / sd_diff
    if rule != "USABLE":
        verdict = f"NOT_CONFIRMED_{rule}"
    else:
        verdict = "CONFIRMED" if abs(z) <= 1.96 else "SLOPE_SHIFT"
    rms = lambda s: float(np.sqrt(np.mean(np.square(s))))
    base = time_ratio * (rms(sc) / rms(sa)) ** 2
    # descriptive (reviewer-stats, 1st round): k without the two FAR bases, and its SD over the same draws
    keep = [i for i, n in enumerate(ARMS) if n not in FAR]
    k_near_b = t244.slope(xb[keep], yb[keep])
    j = dict(k=k, k_ci=k_ci, k_sd=sd_c, chi2=chi2, rule=rule, k_dev=k_dev["k"], k_dev_sd=sd_d, slope_z=float(z),
             k_minus_dev=float(k - k_dev["k"]), k_minus_dev_ci=[float(k - k_dev["k"] - 1.96 * sd_diff),
                                                                float(k - k_dev["k"] + 1.96 * sd_diff)],
             k_without_far=float(t244.slope(x[keep], y[keep])), k_without_far_sd=float(np.std(k_near_b)),
             verdict=verdict, residual=dict(zip(ARMS, r.tolist())), residual_z=dict(zip(ARMS, (r / v ** 0.5).tolist())),
             time_ratio=time_ratio, cost_ratio=float(base / k ** 2) if k > 0 else None,
             cost_ratio_ci=t244.cost_ci(base, k_ci),
             k_leave_one_out={n: float(t244.slope(np.delete(x, i), np.delete(y, i))) for i, n in enumerate(ARMS)},
             arms={n: dict(answer=pa[n], cheap=pc[n], per_opening_corr=float(np.corrcoef(am[n], cm[n])[0, 1]))
                   for n in ARMS})
    j["pairs"] = {}
    for a, b in PAIRS:
        lo, hi = t240.ci(ba[a] - ba[b])
        clo, chi = t240.ci(bc[a] - bc[b])
        j["pairs"][f"{a} - {b}"] = dict(answer=pa[a] - pa[b], cheap=pc[a] - pc[b], answer_label=t243.label(lo, hi),
                                        cheap_ci=[clo, chi], cheap_label=t243.label(clo, chi))
    return j


def decide():
    _repo, _data, logs, *_ = std_frame.paths()
    missing = [t.name for n in ARMS for _, t in answer_chunks(n) + cheap_chunks(n) if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T250_INCOMPLETE: {len(missing)} chunks missing, e.g. {missing[:2]}")
    idx = np.random.default_rng(BOOT_SEED).integers(0, N_OPEN, size=(BOOT, N_OPEN))
    am = {n: t240.pair_scores(answer_chunks(n)) for n in ARMS}
    if any(len(v) != N_OPEN for v in am.values()):
        raise SystemExit(f"T250: {sorted({len(v) for v in am.values()})} openings, expected {N_OPEN} each")
    pa, ba = t244.arm_boot(am, idx)
    arms = {n: dict(elo=pa[n], ci=t240.ci(ba[n]), sd=float(np.std(ba[n]))) for n in ARMS}
    pairs = {}
    for a, b in PAIRS:
        lo, hi = t240.ci(ba[a] - ba[b])
        pairs[f"{a} - {b}"] = dict(point=pa[a] - pa[b], ci=[lo, hi], sd=float(np.std(ba[a] - ba[b])),
                                   label=t243.label(lo, hi))
    for n in ARMS:
        print(f"T250_ARM {n} {arms[n]['elo']:+.1f} {[round(v, 1) for v in arms[n]['ci']]} sd={arms[n]['sd']:.1f}",
              flush=True)
    for k, r in pairs.items():
        print(f"T250_ANSWER {k} {r['point']:+.1f} {[round(v, 1) for v in r['ci']]} {r['label']}", flush=True)
    t246r = json.loads((logs / "task246_results.json").read_text(encoding="utf-8"))["tiers"]["L8"]
    t244r = json.loads((logs / "task244_results.json").read_text(encoding="utf-8"))["tiers"]["L8"]
    cm = {n: t246.padded_scores(cheap_chunks(n)) for n in ARMS}
    keep = np.all([np.isfinite(v) for v in cm.values()], axis=0)
    if keep.all():   # the pre-registered path
        j = tier(am, cm, idx, t244r["time_ratio"], dict(k=t246r["k"], ci=t246r["k_ci"]))
    else:            # an SPRT-stopped chunk: drop its missing pairs from every arm, answer and L8 alike, redraw
        m = int(keep.sum())
        print(f"T250_SHORT L8: {N_OPEN - m} opening pairs dropped from all arms (answer and L8), {m} left", flush=True)
        idx_d = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        j = tier({n: v[keep] for n, v in am.items()}, {n: v[keep] for n, v in cm.items()}, idx_d,
                 t244r["time_ratio"], dict(k=t246r["k"], ci=t246r["k_ci"]))
        j["dropped_pairs"] = N_OPEN - m
    print("T250_L8_ARMS " + " ".join(f"{n}={j['arms'][n]['cheap']:+.1f}(z {j['residual_z'][n]:+.2f})" for n in ARMS),
          flush=True)
    print("T250_L8_LOO " + " ".join(f"{n}={v:.2f}" for n, v in j["k_leave_one_out"].items()), flush=True)
    print(f"T250_L8_WITHOUT_FAR k={j['k_without_far']:.2f} sd={j['k_without_far_sd']:.2f} (7 arms, descriptive)",
          flush=True)
    print(f"T250_VERDICT L8 {j['verdict']} rule={j['rule']} k={j['k']:.2f} {[round(v, 2) for v in j['k_ci']]} "
          f"chi2={j['chi2']:.2f} (line {CHI2_7_95}) k_dev={j['k_dev']:.2f} slope_z={j['slope_z']:+.2f} "
          f"k-k_dev={j['k_minus_dev']:+.2f} {[round(v, 2) for v in j['k_minus_dev_ci']]} "
          f"cost_ratio={j['cost_ratio']} {[round(v, 3) for v in j['cost_ratio_ci']]}", flush=True)
    res = dict(arms=arms, pairs=pairs, l8=j)
    (logs / "task250_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def power(sims=20000, seed=13):
    """The verdict's rates when the truth is PRED (F204-relative, finishes from R203 with carryover, bases from L8
    with carryover) and each arm's answer SD is 7.2 / sqrt(2) ~ 5.1 (4,800 games), L8's 1.2 x that (Task 244).
    Slope CI by the normal approximation. The dev slope is drawn too, from N(Task 246's 0.871, its SD 0.066), around
    the case's own k for the "same slope" rows (reviewer-stats, 1st round: a fixed k_dev with SD_dev in z's
    denominator overstates CONFIRMED). The true dev slope is 0.871 in the other rows."""
    x0 = np.array([PRED[n] for n in ARMS])
    sa = np.full(len(ARMS), 5.1)
    sc = 1.2 * sa
    _repo, _data, logs, *_ = std_frame.paths()
    t246r = json.loads((logs / "task246_results.json").read_text(encoding="utf-8"))["tiers"]["L8"]
    k_dev, sd_d = t246r["k"], (t246r["k_ci"][1] - t246r["k_ci"][0]) / (2 * 1.96)
    one = lambda name: np.array([n == name for n in ARMS], dtype=float)
    far = np.array([PRED[n] < -100 for n in ARMS], dtype=float)
    near = np.array([PRED[n] > -20 for n in ARMS], dtype=float)
    cases = {"k=0.87, no bias (same as dev)": (0.87, 0 * x0), "k=1.0, no bias (same as dev)": (1.0, 0 * x0),
             "k=1.0, no bias": (1.0, 0 * x0), "k=0.7, no bias": (0.7, 0 * x0),
             "k=0.6, no bias": (0.6, 0 * x0), "k=0.4, no bias": (0.4, 0 * x0),
             "k=0.87, F204 -16": (0.87, -16 * one("task205_F204")),
             "k=0.87, both far arms +30 (shrunk more)": (0.87, 30 * far),
             "k=0.87, near arms scrambled by SD 10": (0.87, None)}
    rng = np.random.default_rng(seed)
    out = {}
    for name, (k, bias) in cases.items():
        x = x0[:, None] + rng.normal(0, 1, (len(ARMS), sims)) * sa[:, None]
        bb = bias[:, None] if bias is not None else near[:, None] * rng.normal(0, 10, (len(ARMS), sims))
        y = k * x0[:, None] + bb + rng.normal(0, 1, (len(ARMS), sims)) * sc[:, None]
        kd = rng.normal(k if name.endswith("(same as dev)") else k_dev, sd_d, sims)
        cnt = {}
        for s_ in range(sims):
            kk = float(t244.slope(x[:, s_], y[:, s_]))
            xc = x[:, s_] - x[:, s_].mean()
            se = float(np.sqrt((xc ** 2 * (sc ** 2 + kk ** 2 * sa ** 2)).sum()) / (xc ** 2).sum())
            r = (y[:, s_] - y[:, s_].mean()) - kk * xc
            chi2 = float((r ** 2 / (sc ** 2 + kk ** 2 * sa ** 2)).sum())
            rule = "BIASED" if chi2 > CHI2_7_95 else ("USABLE" if kk - 1.96 * se >= K_MIN else "FLAT")
            if rule != "USABLE":
                v = f"NOT_CONFIRMED_{rule}"
            else:
                v = "CONFIRMED" if abs(kk - kd[s_]) / np.hypot(se, sd_d) <= 1.96 else "SLOPE_SHIFT"
            cnt[v] = cnt.get(v, 0) + 1
        out[name] = {k2: v / sims for k2, v in sorted(cnt.items())}
        print(f"T250_POWER {name}: " + " ".join(f"{k2}={v:.3f}" for k2, v in out[name].items()), flush=True)
    xc = x0 - x0.mean()
    print(f"T250_POWER spread: sum of squares {float((xc ** 2).sum()):.0f} (Task 246's nine arms: 11,341 from their "
          f"answers, 13,574 in its pre-registration); "
          f"k SE at k=0.87 about {float(np.sqrt((xc ** 2 * (sc ** 2 + 0.87 ** 2 * sa ** 2)).sum()) / (xc ** 2).sum()):.3f}",
          flush=True)
    return out


def selftest():
    rng = np.random.default_rng(1)
    am = {n: np.clip(rng.normal(0.6 + PRED[n] / 1000, 0.3, N_OPEN), 0, 1) for n in ARMS}
    idx = np.random.default_rng(BOOT_SEED).integers(0, N_OPEN, size=(2000, N_OPEN))
    j = tier(am, {n: v.copy() for n, v in am.items()}, idx, 0.12, dict(k=1.0, ci=[0.9, 1.1]))
    assert j["verdict"] == "CONFIRMED" and abs(j["k"] - 1) < 1e-9 and j["chi2"] < 1e-9, j["verdict"]
    j1 = tier(am, {n: v.copy() for n, v in am.items()}, idx, 0.12, dict(k=0.5, ci=[0.45, 0.55]))
    assert j1["verdict"] == "SLOPE_SHIFT", j1["verdict"]
    sw = dict(am)
    sw["task205_F204"], sw["task231_base_drop2000cp"] = am["task231_base_drop2000cp"], am["task205_F204"]
    j2 = tier(am, sw, idx, 0.12, dict(k=1.0, ci=[0.9, 1.1]))
    assert j2["verdict"].startswith("NOT_CONFIRMED"), j2["verdict"]
    print(f"T250_SELFTEST arms against themselves: {j['verdict']}; against a slope of 0.5: {j1['verdict']}; "
          f"F204 and a far arm swapped: {j2['verdict']} (k {j2['k']:.2f}, chi2 {j2['chi2']:.1f})", flush=True)
    names = all_names()
    assert len(names) == 864 and len(set(names)) == 864 and all(x.startswith(PREFIX) for x in names)
    assert all(c[-2:] == ["--isready-each-game", "1"] for n in ARMS for c, _ in answer_chunks(n) + cheap_chunks(n))
    assert len(PAIRS) == 36 and len(SETS) == 3 and all(len(s) == 8 for s in SETS.values())
    a0, c0 = answer_chunks(ARMS[0])[0][0], cheap_chunks(ARMS[0])[0][0]
    an = lambda c, f: c[c.index(f) + 1]
    assert int(an(a0, "--a-nodes")) == std_frame.NODES and int(an(c0, "--a-nodes")) == std_frame.NODES // 8
    print(f"T250_SELFTEST names: 864 unique t250_ chunks (432 answer + 432 L8), every one without carryover; "
          f"answer {an(a0, '--a-nodes')} nodes, L8 {an(c0, '--a-nodes')}", flush=True)
    power()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "xeon" and len(sys.argv) == 3:
        xeon(sys.argv[2])
    elif cmd == "enqueue":
        enqueue()
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
