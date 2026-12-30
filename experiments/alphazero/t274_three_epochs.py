#!/usr/bin/env python3
"""Task 274: the current two-epoch base recipe trained for THREE epochs (everything else the same).
(reports/task274_three_epochs.md; the question Task 272/273 left: training length matters, the starting lr does not.)

    R2  2 epochs  seed 20260622 = task247_base_lrdecay, seed 20272002 = task272_base_e2-s2 (both played)
    E3  3 epochs  the same two seeds, new: task274_base_e3-s1 / -s2

The lr still falls linearly to 1% over all updates (--lr-decay-frac 1), so E3's schedule is R2's stretched by 1.5x.
Everything else is Task 273's: the same finish, export, frame (2,400 pairs per arm), reading and helpers (t272, t273).

    python t274_three_epochs.py train      the two new bases, their finishes and exports
    python t274_three_epochs.py enqueue    one Xeon queue job: games of the exported new arms, then decide
    python t274_three_epochs.py games      (queue job) the new arms' 48 chunks each on the Xeon
    python t274_three_epochs.py decide     the reading (written once)
    python t274_three_epochs.py selftest   names, arguments, the reading on made-up numbers (no GPU)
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
import t273_lr2x_two_epochs as t273  # noqa: E402

TAG = "task274"
WORK = "work/task274"
PREFIX = "t274_"
SEEDS = t272.SEEDS                                  # s1 20260622, s2 20272002
EPOCHS = 3
R2 = t273.R2
ARMS = {"R2_s1": R2["s1"][1], "R2_s2": R2["s2"][1],
        "E3_s1": f"{TAG}_fin_e3-s1", "E3_s2": f"{TAG}_fin_e3-s2"}
NEW = [ARMS["E3_s1"], ARMS["E3_s2"]]
SIGMA_FLOOR = t272.SIGMA_FLOOR                      # 5.4
BOOT, BOOT_SEED = 10000, 20741116
RESULTS = "task274_results.json"
JOB = ("380_t274_games.sh", ("games", "decide"))


def base_name(s):
    return f"{TAG}_base_e3-{s}"


def fin_name(s):
    return f"{TAG}_fin_e3-{s}"


def base_args(data, s):
    """The R2 command of the same seed (t272.base_args("e2", s), kernel flag included) with only --epochs changed."""
    return t272.replace_one(t272.base_args(data, "e2", s), "--epochs", str(EPOCHS))


def fin_args(data, s):
    a = t272.replace_one(t247.fin_args(data, t272.CELL, 2), "--seed", str(SEEDS[s]))
    return [*t272.replace_one(a, "--init-weights", data / "models" / base_name(s) / "nnue_final.pt"), t272.KERNEL]


def check_base(data, repo, s):
    """Only the output and the number of epochs (and so the update count) may differ from the R2 base of the seed."""
    name = base_name(s)
    mine, ctrl = t258.history(data, name), t258.history(data, R2[s][0])
    t242.check_trained_hashes(mine, t242.table(repo), {i: t242.chunk_path(data, i) for i in t272.CHUNKS})
    a, b = mine["run_identity"], ctrl["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ("out", "epochs") and a.get(k) != b.get(k)]
    if (a.get("seed"), a.get("epochs"), b.get("epochs"), a.get("lr")) != (SEEDS[s], EPOCHS, 2, 6e-5):
        bad.append(f"seed/epochs/lr {a.get('seed')}/{a.get('epochs')}/{a.get('lr')} (control epochs {b.get('epochs')})")
    if a["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    for k in ("batch_size", "n_train", "lr"):
        if mine[k] != ctrl[k]:
            bad.append(f"top {k}")
    if mine["epochs"] != EPOCHS or mine.get("planned_updates") != mine["updates"]:
        bad.append(f"top epochs / planned_updates {mine['epochs']} {mine.get('planned_updates')}")
    if abs(mine["updates"] * 2 - ctrl["updates"] * EPOCHS) > EPOCHS:          # 1.5x the updates (rounding per epoch)
        bad.append(f"top updates {mine['updates']} vs control {ctrl['updates']}")
    if bad:
        raise RuntimeError(f"{name} is not {R2[s][0]}'s recipe with {EPOCHS} epochs: {bad}")


def check_finish(data, s):
    name = fin_name(s)
    mine, ref = t258.history(data, name), t258.history(data, R2[s][1])
    a, b = mine["run_identity"], ref["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ("out", "init_weights") and a.get(k) != b.get(k)]
    if a["seed"] != SEEDS[s] or a["init_weights"] != str(data / "models" / base_name(s) / "nnue_final.pt"):
        bad.append(f"seed/init_weights {a['seed']} {a['init_weights']}")
    bad += [f"top {k}" for k in ("epochs", "updates", "batch_size", "lr", "n_train") if mine[k] != ref[k]]
    if bad:
        raise RuntimeError(f"{name} is not {R2[s][1]}'s finish on {base_name(s)}: {bad}")


@contextlib.contextmanager
def as_t274():
    """Run t272's export / games helpers for this task's files (its work directory and TSV prefix)."""
    old = (t272.WORK, t272.PREFIX)
    t272.WORK, t272.PREFIX = WORK, PREFIX
    try:
        yield
    finally:
        t272.WORK, t272.PREFIX = old


def check_not_diverged(logs, s):
    """Report section 4: the first chunk's train_loss below 2 x the current recipe's (0.030592). The lr is the same,
    so this only guards against a broken run."""
    h, ref = t272.first_chunk_loss(logs, base_name(s)), t272.first_chunk_loss(logs, t272.CTRL_BASE)
    ok = abs(ref - 0.030592335) < 1e-9 and math.isfinite(h) and h < t272.DIVERGED * ref
    print(f"T274_DIVERGENCE_CHECK {s} first={h:.6f} ref_first={ref:.6f} -> {'ok' if ok else 'STOP'}", flush=True)
    if not ok:
        raise RuntimeError(f"T274: E3 {s} looks broken (report section 4); stop and report")


def train(repo, data, logs, py):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")
    if hashlib.sha256((repo / "target/release/binbo-shogi").read_bytes()).hexdigest() != t247.DECODER_SHA:
        raise RuntimeError("target/release/binbo-shogi (the PSV decoder) is not Task 242's build")
    stamp = json.loads((data / t272.WORK / "chunks.json").read_text(encoding="utf-8"))     # Task 272's verify (11/12)
    env = dict(os.environ, PYTHONPATH=str(repo))
    (data / WORK).mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        base, fin = base_name(s), fin_name(s)
        out = data / "models" / base
        if not t247.trained(out):
            changed = [p.name for p in (t242.chunk_path(data, i) for i in t272.CHUNKS) if not p.exists()
                       or p.name not in stamp
                       or (p.stat().st_size, p.stat().st_mtime_ns) != (stamp[p.name]["size"], stamp[p.name]["mtime_ns"])]
            if changed:
                raise RuntimeError(f"chunks not as Task 272's verify hashed them: {changed}")
            secs = w.run_train(py, logs, repo, env, out, base_args(data, s), base)
            print(f"T274_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
        t272.check_finite(data, base)
        check_base(data, repo, s)
        check_not_diverged(logs, s)
        with as_t274():
            t272.export(base, out, data, logs, py, repo, env)
        fout = data / "models" / fin
        if not t247.trained(fout):
            secs = w.run_train(py, logs, repo, env, fout, fin_args(data, s), fin)
            print(f"T274_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
        t272.check_finite(data, fin)
        check_finish(data, s)
        with as_t274():
            t272.export(fin, fout, data, logs, py, repo, env)
    print("T274_TRAIN_DONE", flush=True)


# ---------------------------------------------------------------- games and the reading (report section 2)
def chunks_of(fin):
    """An arm's 48 (command, tsv) pairs: the reference arm's own, Task 272's R2 seed 2 (t272_ files), or a new arm."""
    if fin == t272.REF:
        return t272.ref_chunks()
    if fin == R2["s2"][1]:
        return t272.check_pairs(fin)[0]
    if fin not in NEW:
        raise SystemExit(f"T274: {fin} is not an arm of this task")
    with as_t274():
        return t272.check_pairs(fin)[0]


def games():
    """Every exported new arm that is not played yet; an arm that is not exported yet stops the job (requeue)."""
    _repo, data, *_ = std_frame.paths()
    for fin in NEW:
        with as_t274():
            if not (data / WORK / "exports.json").exists() or not t272.exported_ok(data, fin):
                raise SystemExit(f"T274_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
            t272.xeon(fin)            # its remote job is named task272_<fin>_answer; <fin> starts with task274_
    print("T274_GAMES_DONE", flush=True)


def reading_from(p, b):
    """Task 273's reading with the arm names E3 / R2: D = mean over the two seeds of (E3 - R2), SE^2 = games^2 +
    sigma^2, sigma = max(5.4, measured from the 2 x 2 interaction, 1 dof)."""
    ren = lambda t: {k.replace("E3_", "H2_"): v for k, v in t.items()}
    r = t273.reading_from(ren(p), ren(b))
    r["verdict"] = {"STRONGER": "E3_HELPS", "WEAKER": "E3_HURTS", "NOT_SHOWN": "NOT_SHOWN"}[r["word"]]
    r["elo"] = {k: round(float(v), 2) for k, v in p.items()}
    return r


def load_scores():
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: chunks_of(fin) for r, fin in ARMS.items()}
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != 4 * t272.N_CHUNKS:
        raise SystemExit("T274: the four arms' files are not 4 x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T274_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for r, cl in arms.items():
        if ARMS[r] != t272.REF:
            t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        raise SystemExit(f"T274: pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
    keep = np.logical_and.reduce([np.isfinite(v) for v in sc.values()])
    return {r: v[keep] for r, v in sc.items()}, int(keep.sum())


def decide(logs):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        sc, m = load_scores()
        idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        res = dict(task=TAG, arms=ARMS, pairs=m, dropped=t272.N_PAIRS - m, boot=BOOT, boot_seed=BOOT_SEED,
                   **reading_from(*t257.g.t244.arm_boot(sc, idx)), at=time.strftime("%F %T"),
                   note="D = mean over two seeds of (3 epochs) - (2 epochs), lr 6e-5 falling to 1% over all updates, "
                        "finished, 2,400 pairs per arm. E3_HELPS: low end > 0 (then the adopted size, separately "
                        "registered); E3_HURTS: high end < 0; else NOT_SHOWN: stop, add no seeds or games. With "
                        "sigma from 1 dof the false-positive rate is above 2.5% (report section 2).")
        t272.write_once(logs, RESULTS, res)
        print(f"T274_RESULT {res['verdict']} D={res['d']:+.1f} [{res['lo']:+.1f}, {res['hi']:+.1f}] "
              f"per_seed={res['per_seed']} se={res['se']} sigma={res['sigma']} pairs={m}", flush=True)
    t272.locked(logs, RESULTS, body)


def enqueue(data):
    """The one queue job (games, then decide). Left alone if pending, running or done with rc 0; a failed record is
    moved aside and the job is queued again (as t272.enqueue)."""
    q = data / "work/queue/xeon"
    name, cmds = JOB
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T274_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T274_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T274_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T274: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"$VENV_PY experiments/alphazero/t274_three_epochs.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T274_ENQUEUED {job}", flush=True)


def selftest(data):
    import numpy as np
    assert ARMS == {"R2_s1": "task247_fin_lrdecay", "R2_s2": "task272_fin_e2-s2",
                    "E3_s1": "task274_fin_e3-s1", "E3_s2": "task274_fin_e3-s2"}
    for s, seed in SEEDS.items():
        r2 = [str(x) for x in t272.base_args(data, "e2", s)]
        a = [str(x) for x in base_args(data, s)]
        assert len(a) == len(r2) and a[-1] == t272.KERNEL
        assert {r2[i - 1]: (x, y) for i, (x, y) in enumerate(zip(r2, a)) if x != y} == {"--epochs": ("2", "3")}
        assert a[a.index("--seed") + 1] == str(seed) and a[a.index("--lr") + 1] == "6e-5"
        f = [str(x) for x in fin_args(data, s)]
        g = [str(x) for x in t272.fin_args(data, "e2", s)]
        assert len(f) == len(g) and {g[i - 1] for i, (x, y) in enumerate(zip(g, f)) if x != y} == {"--init-weights"}
        assert f[f.index("--init-weights") + 1] == str(data / "models" / base_name(s) / "nnue_final.pt")
        h = t258.history(data, R2[s][0])
        assert h["run_identity"]["seed"] == seed and h["lr"] == 6e-5 and h["epochs"] == 2
    flat = lambda t: reading_from(t, {k: np.full(30, v) for k, v in t.items()})
    r = flat(dict(R2_s1=170.0, R2_s2=180.0, E3_s1=190.0, E3_s2=200.0))
    assert (r["d"], r["sigma"], r["se"], r["verdict"], r["per_seed"]) == (20.0, 5.4, 5.4, "E3_HELPS", [20.0, 20.0]), r
    assert set(r["elo"]) == {"R2_s1", "R2_s2", "E3_s1", "E3_s2"}
    r = flat(dict(R2_s1=170.0, R2_s2=170.0, E3_s1=200.0, E3_s2=160.0))
    assert r["d"] == 10.0 and r["sigma"] == 20.0 and r["verdict"] == "NOT_SHOWN", r
    r = flat(dict(R2_s1=170.0, R2_s2=180.0, E3_s1=150.0, E3_s2=160.0))
    assert r["verdict"] == "E3_HURTS" and r["hi"] < 0
    import t106_filter as t106
    lists = {r_: chunks_of(fin) for r_, fin in ARMS.items()}
    assert len({t.name for cl in lists.values() for _, t in cl}) == 4 * t272.N_CHUNKS
    assert all(t106.complete(t) for r_ in ("R2_s1", "R2_s2") for _, t in lists[r_])
    assert all(t.name.startswith(PREFIX) and ARMS[r_] in t.name for r_ in ("E3_s1", "E3_s2") for _, t in lists[r_])
    assert t272.WORK == "work/task272" and t272.PREFIX == "t272_"                  # as_t274 restored them
    print("T274_SELFTEST ok")


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        train(repo, data, logs, py)
    elif cmd == "enqueue":
        enqueue(data)
    elif cmd == "games":
        games()
    elif cmd == "decide":
        decide(logs)
    elif cmd == "selftest":
        selftest(data)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
