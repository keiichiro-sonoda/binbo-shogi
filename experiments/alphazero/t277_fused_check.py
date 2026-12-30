#!/usr/bin/env python3
"""Task 277: is a base made with Task 276's fast trainer path as strong as the same recipe made with the old path?
(reports/task277_fused_check.md)

    E3_s1, E3_s2   Task 274's three-epoch small bases + finish, --lazy-ft-kernel (trained and played: 192.9, 205.0)
    FU_s1          the same recipe and seed as E3_s1, --fused-ft --checkpoint-on-timer --chunk-ahead
    FU_s2          the same for E3_s2's seed: made ONLY if stage 1 says SECOND_SEED (report section 3)

The finish and the export use the arm's own flags too. The frame is Task 274's (2,400 opening pairs per arm, the
same openings); the reading is a guard against a broken path, not an equivalence proof (report section 3).

    python t277_fused_check.py train FU_s1|FU_s2     the base, its finish and the exports
    python t277_fused_check.py enqueue FU_s1|FU_s2   one Xeon queue job: that arm's games, then its stage's reading
    python t277_fused_check.py games FU_s1|FU_s2     (queue job) the arm's 48 chunks on the Xeon
    python t277_fused_check.py decide 1|2            the stage's reading (written once)
    python t277_fused_check.py selftest              names, arguments, the reading on made-up numbers (no GPU)
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t247_factorial as t247  # noqa: E402
import t258_data4x as t258  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t274_three_epochs as t274  # noqa: E402

TAG = "task277"
WORK = "work/task277"
PREFIX = "t277_"
FLAGS = ["--fused-ft", "--checkpoint-on-timer", "--chunk-ahead"]
# "fx": the path after the 14:2x fix (the bag sums and clamp edges with the tensor path's bits); the first run of
# FU_s1 (names e3-fused-s1) was stopped in its first epoch and is void (report section 6)
NEW = {f"FU_{s}": dict(seed=s, base=f"{TAG}_base_e3-fx-{s}", fin=f"{TAG}_fin_e3-fx-{s}") for s in ("s1", "s2")}
REFS = {"E3_s1": t274.fin_name("s1"), "E3_s2": t274.fin_name("s2")}
ARMS = {**REFS, **{k: v["fin"] for k, v in NEW.items()}}
GUARD = -15.0                # report section 3
VAL_BAND = 1.0e-4            # ... each epoch's base validation loss against the same seed's E3 base
FREE_GIB = 10.0              # a base's peak on disk is about 4.75 GiB (decoded chunk, two states, weights, exports);
                             # the disk guard stops writers under 5 GiB free
BOOT, BOOT_SEED = 10000, 20771117
RESULTS = {1: "task277_results.json", 2: "task277_stage2.json"}
JOBS = {"FU_s1": ("395_t277_FU_s1.sh", ("games FU_s1", "decide 1")),
        "FU_s2": ("396_t277_FU_s2.sh", ("games FU_s2", "decide 2"))}


def ctrl(arm):
    """The same seed's Task 274 base and finish."""
    return t274.base_name(NEW[arm]["seed"]), t274.fin_name(NEW[arm]["seed"])


def swap(args, flags):
    """Task 274's command with its one --lazy-ft-kernel (the last argument) replaced by this arm's flags."""
    a = list(args)
    if a[-1] != t272.KERNEL or [str(x) for x in a].count(t272.KERNEL) != 1:
        raise RuntimeError("the control command does not end in one --lazy-ft-kernel")
    return a[:-1] + list(flags)


def base_args(data, arm):
    return swap(t274.base_args(data, NEW[arm]["seed"]), FLAGS)


def fin_args(data, arm):
    a = t272.replace_one(t274.fin_args(data, NEW[arm]["seed"]), "--init-weights",
                         data / "models" / NEW[arm]["base"] / "nnue_final.pt")
    return swap(a, FLAGS)


def same_identity(mine, control, skip):
    """run_identity: the control's plus fused_ft (lazy_ft_kernel, checkpoint_on_timer and chunk_ahead are not in it)."""
    a, b = dict(mine["run_identity"]), dict(control["run_identity"])
    extra = {k: a.pop(k, None) for k in ("fused_ft", "ft_state_half")}
    bad = [k for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)]
    if extra != {"fused_ft": True, "ft_state_half": None}:
        bad.append(f"path keys {extra}")
    return bad


def check_base(data, repo, arm):
    name = NEW[arm]["base"]
    mine, control = t258.history(data, name), t258.history(data, ctrl(arm)[0])
    t242.check_trained_hashes(mine, t242.table(repo), {i: t242.chunk_path(data, i) for i in t272.CHUNKS})
    bad = same_identity(mine, control, ("out",))
    if mine["run_identity"]["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    bad += [f"top {k}" for k in ("batch_size", "n_train", "lr", "epochs", "updates") if mine[k] != control[k]]
    if mine.get("planned_updates") != mine["updates"]:
        bad.append("planned_updates")
    if bad:
        raise RuntimeError(f"{name} is not {ctrl(arm)[0]}'s recipe on the fused path: {bad}")


def check_finish(data, arm):
    name = NEW[arm]["fin"]
    mine, ref = t258.history(data, name), t258.history(data, ctrl(arm)[1])
    bad = same_identity(mine, ref, ("out", "init_weights"))
    if mine["run_identity"]["init_weights"] != str(data / "models" / NEW[arm]["base"] / "nnue_final.pt"):
        bad.append("init_weights")
    bad += [f"top {k}" for k in ("epochs", "updates", "batch_size", "lr", "n_train") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{name} is not {ctrl(arm)[1]}'s finish on {NEW[arm]['base']}: {bad}")


@contextlib.contextmanager
def as_t277():
    """Run t272's export / games helpers for this task's files (its work directory and TSV prefix)."""
    old = (t272.WORK, t272.PREFIX)
    t272.WORK, t272.PREFIX = WORK, PREFIX
    try:
        yield
    finally:
        t272.WORK, t272.PREFIX = old


def val_losses(data, name):
    return [e["val_loss"] for e in t258.history(data, name)["history"]]


def check_not_diverged(logs, arm):
    """The first chunk's train_loss below 2 x the control's (the same seed and data order: a broken-run guard)."""
    h, ref = t272.first_chunk_loss(logs, NEW[arm]["base"]), t272.first_chunk_loss(logs, ctrl(arm)[0])
    ok = math.isfinite(h) and h < t272.DIVERGED * ref
    print(f"T277_DIVERGENCE_CHECK {arm} first={h:.6f} ctrl_first={ref:.6f} -> {'ok' if ok else 'STOP'}", flush=True)
    if not ok:
        raise RuntimeError(f"T277: {arm} looks broken; stop and report")


def train(repo, data, logs, py, arm):
    import shutil
    if arm == "FU_s2" and os.environ.get("T278_REGISTERED") != "1":   # Task 278 makes FU_s2 under its own registration
        first = t272.read_json(logs, RESULTS[1])
        if first is None or first["verdict"] != "SECOND_SEED":
            raise SystemExit("T277: FU_s2 is made only when stage 1 says SECOND_SEED (report section 3)")
    free = shutil.disk_usage(data).free / 2 ** 30
    if free < FREE_GIB and not t247.trained(data / "models" / NEW[arm]["fin"]):
        raise SystemExit(f"T277_DISK free {free:.1f} GiB < {FREE_GIB}: free space before training (report section 4)")
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    stamp = json.loads((data / t272.WORK / "chunks.json").read_text(encoding="utf-8"))     # Task 272's verify (11/12)
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    base, fin = NEW[arm]["base"], NEW[arm]["fin"]
    out = data / "models" / base
    if not t247.trained(out):
        changed = [p.name for p in (t242.chunk_path(data, i) for i in t272.CHUNKS) if not p.exists()
                   or p.name not in stamp
                   or (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"], stamp[p.name]["mtime_ns"])]
        if changed:
            raise RuntimeError(f"chunks not as Task 272's verify hashed them: {changed}")
        secs = w.run_train(py, logs, repo, env, out, base_args(data, arm), base)
        print(f"T277_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, base)
    check_base(data, repo, arm)
    check_not_diverged(logs, arm)
    print(f"T277_BASE_VAL {arm} {['%.6f' % v for v in val_losses(data, base)]} "
          f"control {['%.6f' % v for v in val_losses(data, ctrl(arm)[0])]}", flush=True)
    with as_t277():
        t272.export(base, out, data, logs, py, repo, env)
    fout = data / "models" / fin
    if not t247.trained(fout):
        secs = w.run_train(py, logs, repo, env, fout, fin_args(data, arm), fin)
        print(f"T277_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
    t272.check_finite(data, fin)
    check_finish(data, arm)
    with as_t277():
        t272.export(fin, fout, data, logs, py, repo, env)
    print(f"T277_TRAIN_DONE {arm}", flush=True)


# ---------------------------------------------------------------- games and the reading (report section 3)
def chunks_of(role):
    if role in REFS:
        return t274.chunks_of(REFS[role])
    with as_t277():
        return t272.check_pairs(NEW[role]["fin"])[0]


def games(arm):
    _repo, data, *_ = std_frame.paths()
    fin = NEW[arm]["fin"]
    with as_t277():
        if not (data / WORK / "exports.json").exists() or not t272.exported_ok(data, fin):
            raise SystemExit(f"T277_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
        t272.xeon(fin)                # its remote job is named task272_<fin>_answer; <fin> starts with task277_
    print(f"T277_GAMES_DONE {arm}", flush=True)


def val_ok(mine, control):
    """Every epoch's base validation loss within VAL_BAND of the same seed's E3 base."""
    return len(mine) == len(control) and all(abs(a - b) <= VAL_BAND for a, b in zip(mine, control))


def reading_from(p, b, val, stage):
    """p: each arm's Elo against the anchors; b: its bootstrap draws (the same opening pairs for every arm);
    val: {arm: (the fused base's per-epoch validation losses, its E3 base's)}. Report section 3.
    Stage 1: d = FU_s1 - E3_s1. Loss off the band -> LOOK_INTO; d >= GUARD -> GUARD_OK; else SECOND_SEED.
    Stage 2: the mean of (FU_s1 - E3_s1) and (FU_s2 - E3_s2) against GUARD, and FU_s2's losses."""
    import numpy as np
    seeds = ["s1"] if stage == 1 else ["s1", "s2"]
    out = dict(stage=stage, elo={k: round(float(v), 2) for k, v in p.items()}, per_seed={})
    for s in seeds:
        d = b[f"FU_{s}"] - b[f"E3_{s}"]
        mine, control = val[f"FU_{s}"]
        out["per_seed"][s] = dict(d=round(float(p[f"FU_{s}"] - p[f"E3_{s}"]), 2),
                                  lo=round(float(np.percentile(d, 2.5)), 2), hi=round(float(np.percentile(d, 97.5)), 2),
                                  val=list(mine), val_control=list(control), val_ok=val_ok(mine, control))
    mean_d = float(np.mean([out["per_seed"][s]["d"] for s in seeds]))
    losses = all(out["per_seed"][s]["val_ok"] for s in seeds)
    out["d"] = round(mean_d, 2)
    out["seed_gap"] = round(float(p["E3_s2"] - p["E3_s1"]), 2)
    out["verdict"] = ("LOOK_INTO" if not losses else "GUARD_OK" if mean_d >= GUARD
                      else "SECOND_SEED" if stage == 1 else "LOOK_INTO")
    return out


def load_scores(roles):
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: chunks_of(r) for r in roles}
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != len(roles) * t272.N_CHUNKS:
        raise SystemExit(f"T277: the arms' files are not {len(roles)} x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T277_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for cl in arms.values():
        t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        raise SystemExit(f"T277: pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())


def decide(logs, stage):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        _repo, data, *_ = std_frame.paths()
        if stage == 2:
            first = t272.read_json(logs, RESULTS[1])
            if first is None or first["verdict"] != "SECOND_SEED":
                raise SystemExit("T277: stage 2 is read only after stage 1 said SECOND_SEED")
        roles = ["E3_s1", "E3_s2", "FU_s1"] + (["FU_s2"] if stage == 2 else [])
        sc, m = load_scores(roles)
        idx = np.random.default_rng(BOOT_SEED + stage).integers(0, m, size=(BOOT, m))
        val = {a: (val_losses(data, NEW[a]["base"]), val_losses(data, ctrl(a)[0])) for a in roles if a in NEW}
        res = dict(task=TAG, arms_played={r: ARMS[r] for r in roles}, pairs=m, dropped=t272.N_PAIRS - m, boot=BOOT,
                   stage1=None if stage == 1 else {k: first[k] for k in ("d", "verdict", "pairs", "per_seed")},
                   boot_seed=BOOT_SEED + stage, guard=GUARD, val_band=VAL_BAND,
                   **reading_from(*t257.g.t244.arm_boot(sc, idx), val, stage), at=time.strftime("%F %T"),
                   note="d = fused - E3 of the same seed (the same data order and openings; the range is the games' "
                        "only: one d has SD about 8.0 from the games and about 11 with the training noise). "
                        "GUARD_OK: every epoch's base validation loss within 1e-4 of the E3 base's and d >= -15 "
                        "(stage 2: the two seeds' mean). A guard against a broken path, not a proof of equal "
                        "strength: with the two stages a path that is 10 Elo weaker passes about 82% of the time, 20 "
                        "weaker about 40%, 30 weaker about 10%. The evidence that the path is the same training is "
                        "the float64 oracle test and the loss band.")
        t272.write_once(logs, RESULTS[stage], res)
        for s, r in res["per_seed"].items():
            print(f"T277_SEED {s} d={r['d']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] val={['%.6f' % v for v in r['val']]} "
                  f"control={['%.6f' % v for v in r['val_control']]} val_ok={r['val_ok']}", flush=True)
        print(f"T277_RESULT stage={stage} {res['verdict']} d={res['d']:+.1f} seed_gap={res['seed_gap']:+.1f} pairs={m}",
              flush=True)
    t272.locked(logs, RESULTS[stage], body)


def enqueue(data, arm):
    """The arm's queue job (its games, then its stage's reading). Left alone if pending, running or done with rc 0;
    a failed record is moved aside and the job is queued again (as t274.enqueue)."""
    q = data / "work/queue/xeon"
    name, cmds = JOBS[arm]
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T277_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T277_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T277_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T277: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"$VENV_PY experiments/alphazero/t277_fused_check.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T277_ENQUEUED {job}", flush=True)


def selftest(data):
    import numpy as np
    assert ARMS == {"E3_s1": "task274_fin_e3-s1", "E3_s2": "task274_fin_e3-s2",
                    "FU_s1": "task277_fin_e3-fx-s1", "FU_s2": "task277_fin_e3-fx-s2"}
    for arm, spec in NEW.items():
        s = spec["seed"]
        ctrl_b, ctrl_f = [str(x) for x in t274.base_args(data, s)], [str(x) for x in t274.fin_args(data, s)]
        a, f = [str(x) for x in base_args(data, arm)], [str(x) for x in fin_args(data, arm)]
        assert a[:-3] == ctrl_b[:-1] and a[-3:] == FLAGS and t272.KERNEL not in a and "--ft-state-half" not in a
        assert a[a.index("--seed") + 1] == str(t272.SEEDS[s]) and a[a.index("--epochs") + 1] == "3"
        assert f[-3:] == FLAGS and t272.KERNEL not in f and len(f) == len(ctrl_f) + 2
        assert {ctrl_f[i - 1] for i, (x, y) in enumerate(zip(ctrl_f[:-1], f[:-3])) if x != y} == {"--init-weights"}
        assert f[f.index("--init-weights") + 1] == str(data / "models" / spec["base"] / "nnue_final.pt")
        assert ctrl(arm) == (f"task274_base_e3-{s}", f"task274_fin_e3-{s}")
        h = t258.history(data, ctrl(arm)[0])
        assert h["run_identity"]["seed"] == t272.SEEDS[s] and h["epochs"] == 3 and h["updates"] == 2997696
        assert "lazy_ft_kernel" not in h["run_identity"]
        mine = dict(run_identity={**h["run_identity"], "out": "x", "fused_ft": True})
        assert same_identity(mine, h, ("out",)) == []
        mine["run_identity"]["lr"] = 1.0
        assert same_identity(mine, h, ("out",)) == ["lr"]
        mine["run_identity"].update(lr=h["run_identity"]["lr"], ft_state_half=True)
        assert same_identity(mine, h, ("out",)) != []
    c1, c2 = [0.016569, 0.015877, 0.015459], [0.016552, 0.015850, 0.015477]
    flat = lambda p, val, stage: reading_from(p, {k: np.full(40, v) for k, v in p.items()}, val, stage)
    p = dict(E3_s1=192.9, E3_s2=205.0, FU_s1=190.0, FU_s2=199.0)
    good = {"FU_s1": ([0.016600, 0.015900, 0.015470], c1), "FU_s2": ([0.016560, 0.015860, 0.015480], c2)}
    r = flat(p, good, 1)
    assert (r["verdict"], r["d"], r["seed_gap"], list(r["per_seed"])) == ("GUARD_OK", -2.9, 12.1, ["s1"]), r
    assert flat(dict(p, FU_s1=177.0), good, 1)["verdict"] == "SECOND_SEED"
    off = dict(good, FU_s1=([0.016569, 0.016000, 0.015459], c1))                      # the second epoch is off the band
    assert flat(p, off, 1)["verdict"] == "LOOK_INTO" and flat(dict(p, FU_s1=177.0), off, 1)["verdict"] == "LOOK_INTO"
    r = flat(dict(p, FU_s1=177.0, FU_s2=199.0), good, 2)                              # (-15.9 - 6.0) / 2 = -10.95
    assert (r["verdict"], r["d"]) == ("GUARD_OK", -10.95), r
    assert flat(dict(p, FU_s1=177.0, FU_s2=188.0), good, 2)["verdict"] == "LOOK_INTO"  # (-15.9 - 17.0) / 2
    assert flat(dict(p, FU_s1=177.0), dict(good, FU_s2=([0.0166, 0.0159, 0.0158], c2)), 2)["verdict"] == "LOOK_INTO"
    assert not val_ok([0.0165, 0.0158], c1)
    import t106_filter as t106
    lists = {r_: chunks_of(r_) for r_ in ARMS}
    assert len({t.name for cl in lists.values() for _, t in cl}) == 4 * t272.N_CHUNKS
    assert all(t106.complete(t) for r_ in REFS for _, t in lists[r_])
    assert all(t.name.startswith(PREFIX) and ARMS[r_] in t.name for r_ in NEW for _, t in lists[r_])
    assert t272.WORK == "work/task272" and t272.PREFIX == "t272_"
    assert sorted(n for n, _ in JOBS.values()) == ["395_t277_FU_s1.sh", "396_t277_FU_s2.sh"]
    print("T277_SELFTEST ok")


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    if (cmd in ("train", "enqueue", "games") and arg not in NEW) or (cmd == "decide" and arg not in ("1", "2")):
        raise SystemExit(__doc__)
    if cmd == "train":
        train(repo, data, logs, py, arg)
    elif cmd == "enqueue":
        enqueue(data, arg)
    elif cmd == "games":
        games(arg)
    elif cmd == "decide":
        decide(logs, int(arg))
    elif cmd == "selftest":
        selftest(data)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
