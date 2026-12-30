#!/usr/bin/env python3
"""Task 245: Task 242's fin_c0-31 against F512 on a never-played opening set (reports/task245_confirm_c0-31.md).

Task 242 gave fin_c0-31 - F512 = +26.8 [+11.0, +42.4] on the routine sets s280-s282 (STRONGER_THAN_F512, with
carryover). docs/evaluation_protocol.md's confirmation before adoption: both arms anew on one fresh set, tanuki- 56k /
AobaNNUE 20k 800 games each plus micro 22k 800 games; ADOPT_CANDIDATE if the routine point (both yardsticks pooled)
and the micro point are both > 0. Played without carryover (`--isready-each-game 1`, the author's 11/2 decision);
F512 is replayed the same way on the same set. One Xeon job (48 chunks).

    python t245_confirm_c0-31.py preflight   fresh set, seeds, chunk counts, the flag; sends nothing
    python t245_confirm_c0-31.py judge       preflight, then both arms on the Xeon
    python t245_confirm_c0-31.py decide      ADOPT_CANDIDATE / NOT_CONFIRMED (+ descriptive CIs)
    python t245_confirm_c0-31.py selftest    Task 234's arithmetic on Task 242's routine frames (+26.8 [+11.0, +42.4])
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t219_wide as w  # noqa: E402
import t234_new_vs_f512 as t234  # noqa: E402

NEW = "task242_fin_c0-31"
OLD = "task219_F512"
SETS = {"conf245fresh": std_frame.spaced_set(20345000)}
ANCHORS = {**std_frame.ANCHORS_TASK203, **std_frame.CONFIRM_ANCHORS_TASK203}   # tanuki 56k, aoba 20k, micro 22k
ROUTINE = tuple(std_frame.ANCHORS_TASK203)
GAMES = std_frame.CHUNK * sum(len(s) for s in SETS.values()) * len(ANCHORS)   # 2,400 per arm
TAG = "task245_confirm_c0-31"


def chunks(name):
    return [([*c, "--isready-each-game", "1"], t) for c, t in w.chunk_list(name, 1, sets=SETS, which=ANCHORS,
                                                                           prefix_tag="")]


def preflight(data, logs):
    for name in (NEW, OLD):
        if not (data / "eval_dirs" / name / "nn.bin").exists():
            raise SystemExit(f"missing eval_dirs/{name}/nn.bin")
    new, old = chunks(NEW), chunks(OLD)
    names = [t.name for _, t in new + old]
    if len(new) != len(old) or len(names) != len(set(names)) or len(names) != 2 * GAMES // std_frame.CHUNK:
        raise SystemExit(f"unexpected chunk lists: {len(new)} + {len(old)}, {len(set(names))} distinct names")
    if not all(c[-2:] == ["--isready-each-game", "1"] for c, _ in new + old):
        raise SystemExit("a chunk lacks --isready-each-game 1")
    seed = lambda c: c[c.index("--seed") + 1]
    if [seed(c) for c, _ in new] != [seed(c) for c, _ in old]:
        raise SystemExit("the two arms do not use the same seeds")
    # fresh (Task 232/234's check): a chunk with seed s draws its openings from s .. s + n/2 - 1
    mine = sorted((s, s + std_frame.CHUNK // 2) for ss in SETS.values() for s in ss)
    if any(b > c for (_, b), (c, _) in zip(mine, mine[1:])):
        raise SystemExit("conf245 chunks overlap each other")
    overlaps = lambda lo, hi: any(lo < b and a < hi for a, b in mine)
    if any(overlaps(u, u + std_frame.CHUNK // 2) for ss in std_frame.SEED_SETS.values() for u in ss):
        raise SystemExit("conf245 overlaps a routine seed set")
    own = set(names)
    other = []
    for p in logs.glob("*.tsv"):
        m = re.search(r"_seed(\d+)_n(\d+)\.tsv$", p.name)
        if m and p.name not in own and overlaps(int(m[1]), int(m[1]) + max(1, int(m[2]) // 2)):
            other.append(p.name)
    if other:
        raise SystemExit(f"conf245 openings were played before: {other[:3]}")
    print(f"T245_PREFLIGHT ok sets={list(SETS)} seeds={mine[0][0]}..{mine[-1][0]} anchors={ANCHORS} "
          f"chunks={len(names)} fresh=--isready-each-game 1", flush=True)
    return new, old


def pre_import(xeon_frame, cl, tag):   # Task 243's (reviewed there), for conf245fresh_ names (gpt-6.1-sol, 1st round)
    """Before playing: stop if an earlier job of this tag has no DONE (still running, or died without one), then
    import the chunks it finished, so a restart neither shares a running job's files nor replays finished chunks."""
    _repo, data, logs, *_ = std_frame.paths()
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    rc = xeon_frame.ssh(f"if test -f {job}/chunks.sh && ! test -f {job}/DONE; then exit 10; fi", check=False).returncode
    if rc == 10:
        raise SystemExit(f"T245_XEON_JOB_LEFT {job} has no DONE: wait for it, or check on the Xeon that no chunk of it "
                         f"runs (ps), then write DONE by hand and rerun (reports/task245_confirm_c0-31.md 止まったとき)")
    if rc != 0:   # 255 = ssh failed: do not take an unreachable Xeon for one without a leftover job
        raise SystemExit(f"T245_XEON_UNREACHABLE rc={rc} while checking {job}; rerun when ssh works")
    stage = data / "work/xeon/import" / tag
    stage.mkdir(parents=True, exist_ok=True)
    todo = {t.name: t for _, t in cl if not t106.complete(t)}
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name 'conf245fresh_*.tsv' -printf '%f\\n'",
                       check=False, capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T245_XEON_UNREACHABLE rc={r.returncode} while listing finished chunks")
    there = [x for x in r.stdout.split() if x in todo]
    if there:   # only names that exist on the Xeon, so any rsync failure is a real one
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
    print(f"T245_PRE_IMPORT {tag}: {n} finished chunks imported, {len(todo) - n} to play", flush=True)


def verdict_of(routine, micro):
    """docs/evaluation_protocol.md, confirmation before adoption: both point estimates > 0."""
    return "ADOPT_CANDIDATE" if routine["delta_elo"] > 0 and micro["delta_elo"] > 0 else "NOT_CONFIRMED"


def decide(logs):
    c = t234.checked_frames(logs, NEW, SETS, ANCHORS)
    b = t234.checked_frames(logs, OLD, SETS, ANCHORS)
    if any(sum(len(r) for s in x.values() for r in s.values()) != GAMES for x in (c, b)):
        raise SystemExit(f"expected {GAMES} games per arm")
    routine, per, _ps = t234.compare(t234.pick(c, ROUTINE), t234.pick(b, ROUTINE), "conf245fresh routine")
    micro, _pm, _ms = t234.compare(t234.pick(c, ("micro",)), t234.pick(b, ("micro",)), "conf245fresh micro")
    all3, _p3, _s3 = t234.compare(c, b, "conf245fresh all anchors")
    verdict = verdict_of(routine, micro)
    strict = "CI_LOW_ABOVE_0" if routine["ci95"][0] > 0 else "CI_LOW_NOT_ABOVE_0"   # Task 234's rule, descriptive
    res = dict(sets=SETS, anchors=ANCHORS, routine=dict(pooled=routine, per_anchor=per), micro=micro,
               all_anchors=all3, verdict=verdict, task234_rule_descriptive=strict)
    (logs / "task245_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    fmt = lambda d: f"{d['delta_elo']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]"
    print(f"T245_DELTA fin_c0-31 - F512 routine {fmt(routine)} "
          + " ".join(f"{k}={v['delta_elo']:+.1f}" for k, v in per.items())
          + f"; micro {fmt(micro)}; all anchors {fmt(all3)}", flush=True)
    print(f"T245_VERDICT {verdict} (routine point {routine['delta_elo']:+.1f}, micro point {micro['delta_elo']:+.1f}; "
          f"descriptive: {strict})", flush=True)
    return res


def selftest(logs):
    """The same arithmetic on Task 242's routine frames must give its recorded +26.8 [+11.0, +42.4]."""
    c = t234.checked_frames(logs, NEW, std_frame.SEED_SETS, std_frame.ANCHORS_TASK203)
    b = t234.checked_frames(logs, OLD, std_frame.SEED_SETS, std_frame.ANCHORS_TASK203)
    total, _per, _ps = t234.compare(c, b, "selftest s280-s282")
    got = (round(total["delta_elo"], 1), round(total["ci95"][0], 1), round(total["ci95"][1], 1))
    if got != (26.8, 11.0, 42.4):
        raise SystemExit(f"selftest: got {got}, expected (26.8, 11.0, 42.4)")
    assert verdict_of({"delta_elo": 0.1}, {"delta_elo": 0.1}) == "ADOPT_CANDIDATE"
    assert verdict_of({"delta_elo": 0.1}, {"delta_elo": -0.1}) == "NOT_CONFIRMED"
    assert verdict_of({"delta_elo": -0.1}, {"delta_elo": 5}) == "NOT_CONFIRMED"
    print(f"T245_SELFTEST ok {got}; verdict_of both > 0 -> ADOPT_CANDIDATE, either <= 0 -> NOT_CONFIRMED", flush=True)


def main():
    repo, data, logs, *_ = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("preflight", "judge"):
        new, old = preflight(data, logs)
        if cmd == "judge":
            import xeon_frame
            import t240_frame_carryover as t240

            got = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/bin/binbo-shogi", capture=True).stdout.split()[0]
            if got != t240.XEON_BINBO_SHA:   # the build with --isready-each-game (Task 240's, checked by Task 242)
                raise SystemExit(f"Xeon bin/binbo-shogi is {got[:12]}, not {t240.XEON_BINBO_SHA[:12]}")
            pre_import(xeon_frame, new + old, TAG)
            xeon_frame.run_remote([NEW, OLD], new + old, xeon_frame.PARALLEL, TAG)
            print("T245_JUDGE_DONE", flush=True)
    elif cmd == "decide":
        decide(logs)
    elif cmd == "selftest":
        selftest(logs)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
