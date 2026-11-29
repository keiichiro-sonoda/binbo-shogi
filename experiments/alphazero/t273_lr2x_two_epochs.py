#!/usr/bin/env python3
"""Task 273: the current two-epoch base recipe with ONLY the starting learning rate doubled (6e-5 -> 1.2e-4).
(reports/task273_lr2x_two_epochs.md; the question Task 272's B left open.)

    R2  2 epochs, lr 6e-5    seed 20260622 = task247_base_lrdecay, seed 20272002 = task272_base_e2-s2 (both exist)
    H2  2 epochs, lr 1.2e-4  the same two seeds, new: task273_base_e2-lr2x-s1 / -s2

Everything else is Task 272's: the same finish, export, frame (2,400 pairs per arm) and helpers (t272_lr_half).

    python t273_lr2x_two_epochs.py train      the two new bases, their finishes and exports
    python t273_lr2x_two_epochs.py enqueue    one Xeon queue job: games of the exported new arms, then decide
    python t273_lr2x_two_epochs.py games      (queue job) the new arms' 48 chunks each on the Xeon
    python t273_lr2x_two_epochs.py decide     the reading (written once)
    python t273_lr2x_two_epochs.py selftest   names, arguments, the reading on made-up numbers (no GPU)
"""

from __future__ import annotations

import contextlib
import hashlib
import json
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
from t199_lazy import ranges  # noqa: E402

TAG = "task273"
WORK = "work/task273"
PREFIX = "t273_"
SEEDS = t272.SEEDS                                  # s1 20260622, s2 20272002
LR, LR_F = "1.2e-4", 1.2e-4
R2 = {"s1": (t272.CTRL_BASE, t272.REF), "s2": (t272.base_name("e2", "s2"), t272.fin_name("e2", "s2"))}
ARMS = {"R2_s1": R2["s1"][1], "R2_s2": R2["s2"][1],
        "H2_s1": f"{TAG}_fin_e2-lr2x-s1", "H2_s2": f"{TAG}_fin_e2-lr2x-s2"}
NEW = [ARMS["H2_s1"], ARMS["H2_s2"]]
SIGMA_FLOOR = t272.SIGMA_FLOOR                      # 5.4
BOOT, BOOT_SEED = 10000, 20731113
RESULTS = "task273_results.json"
JOB = ("370_t273_games.sh", ("games", "decide"))


def base_name(s):
    return f"{TAG}_base_e2-lr2x-{s}"


def fin_name(s):
    return f"{TAG}_fin_e2-lr2x-{s}"


def base_args(data, s):
    """The R2 command of the same seed (t272.base_args("e2", s), kernel flag included) with only --lr changed."""
    return t272.replace_one(t272.base_args(data, "e2", s), "--lr", LR)


def fin_args(data, s):
    a = t272.replace_one(t247.fin_args(data, t272.CELL, 2), "--seed", str(SEEDS[s]))
    return [*t272.replace_one(a, "--init-weights", data / "models" / base_name(s) / "nnue_final.pt"), t272.KERNEL]


def check_base(data, repo, s):
    """Only the output and the starting lr may differ from the R2 base of the same seed."""
    name = base_name(s)
    mine, ctrl = t258.history(data, name), t258.history(data, R2[s][0])
    t242.check_trained_hashes(mine, t242.table(repo), {i: t242.chunk_path(data, i) for i in t272.CHUNKS})
    a, b = mine["run_identity"], ctrl["run_identity"]
    bad = [k for k in sorted(set(a) | set(b)) if k not in ("out", "lr") and a.get(k) != b.get(k)]
    if (a.get("seed"), a.get("epochs"), a.get("lr"), b.get("lr")) != (SEEDS[s], 2, LR_F, 6e-5):
        bad.append(f"seed/epochs/lr {a.get('seed')}/{a.get('epochs')}/{a.get('lr')} (control lr {b.get('lr')})")
    if a["decoder_stamp"]["sha256"] != t247.DECODER_SHA:
        bad.append("decoder_stamp")
    for k in ("epochs", "batch_size", "n_train", "updates"):
        if mine[k] != ctrl[k]:
            bad.append(f"top {k}")
    if mine["lr"] != LR_F or mine.get("planned_updates") != mine["updates"]:
        bad.append(f"top lr / planned_updates {mine['lr']} {mine.get('planned_updates')}")
    if bad:
        raise RuntimeError(f"{name} is not {R2[s][0]}'s recipe with lr {LR}: {bad}")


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
def as_t273():
    """Run t272's export / games helpers for this task's files (its work directory and TSV prefix)."""
    old = (t272.WORK, t272.PREFIX)
    t272.WORK, t272.PREFIX = WORK, PREFIX
    try:
        yield
    finally:
        t272.WORK, t272.PREFIX = old


def check_not_diverged(logs, s):
    """Report section 4: the first chunk's train_loss below 2 x the current recipe's (0.030592), right after the
    base is trained (check_finite has passed) and before its export and finish."""
    h, ref = t272.first_chunk_loss(logs, base_name(s)), t272.first_chunk_loss(logs, t272.CTRL_BASE)
    ok = abs(ref - 0.030592335) < 1e-9 and h == h and h < t272.DIVERGED * ref
    print(f"T273_DIVERGENCE_CHECK {s} first={h:.6f} ref_first={ref:.6f} -> {'ok' if ok else 'STOP'}", flush=True)
    if not ok:
        raise RuntimeError(f"T273: H2 {s} looks diverged (report section 4: LR2X_HURTS, unstable); stop and report")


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
            print(f"T273_BASE_TRAINED {base} wall_h={secs / 3600:.2f} {time.strftime('%F %T')}", flush=True)
        t272.check_finite(data, base)
        check_base(data, repo, s)
        check_not_diverged(logs, s)
        with as_t273():
            t272.export(base, out, data, logs, py, repo, env)
        fout = data / "models" / fin
        if not t247.trained(fout):
            secs = w.run_train(py, logs, repo, env, fout, fin_args(data, s), fin)
            print(f"T273_FIN_TRAINED {fin} wall_min={secs / 60:.1f} {time.strftime('%F %T')}", flush=True)
        t272.check_finite(data, fin)
        check_finish(data, s)
        with as_t273():
            t272.export(fin, fout, data, logs, py, repo, env)
    print("T273_TRAIN_DONE", flush=True)


# ---------------------------------------------------------------- games and the reading (report section 2)
def chunks_of(fin):
    """An arm's 48 (command, tsv) pairs: the reference arm's own, Task 272's R2 seed 2 (t272_ files), or a new arm."""
    if fin == t272.REF:
        return t272.ref_chunks()
    if fin == R2["s2"][1]:
        return t272.check_pairs(fin)[0]
    if fin not in NEW:
        raise SystemExit(f"T273: {fin} is not an arm of this task")
    with as_t273():
        return t272.check_pairs(fin)[0]


def games():
    """Every exported new arm that is not played yet; an arm that is not exported yet stops the job (requeue)."""
    _repo, data, *_ = std_frame.paths()
    for fin in NEW:
        with as_t273():
            if not t272.exported_ok(data, fin):
                raise SystemExit(f"T273_WAIT_TRAINING eval_dirs/{fin} is not exported yet; requeue later")
            t272.xeon(fin)            # its remote job is named task272_<fin>_answer; <fin> starts with task273_
    print("T273_GAMES_DONE", flush=True)


def reading_from(p, b):
    """D = mean over the two seeds of (H2 - R2), +- 1.96 SE, SE^2 = games^2 + sigma^2, sigma = max(5.4, measured);
    measured^2 = the arm x seed interaction mean square of the 2 x 2 table (1 dof) minus the same mean square of
    the bootstrap deviations. Var(D)'s training part is 4 sigma^2 / 4 = sigma^2."""
    import numpy as np
    e = np.array([[p[f"{a}_{s}"] for s in SEEDS] for a in ("R2", "H2")], dtype=float)
    eb = np.array([[b[f"{a}_{s}"] for s in SEEDS] for a in ("R2", "H2")], dtype=float)
    ms = float(t272.interaction_ss(e))                                   # 1 dof
    games_ms = float(np.mean(t272.interaction_ss(eb - e[:, :, None])))
    measured = float(np.sqrt(max(0.0, ms - games_ms)))
    sigma = max(SIGMA_FLOOR, measured)
    per = e[1] - e[0]
    d = float(per.mean())
    se_games = float(np.std((eb[1] - eb[0]).mean(axis=0)))
    se = float(np.hypot(se_games, sigma))
    wd = t272.word(d, se)
    return dict(d=round(d, 2), per_seed=[round(float(v), 2) for v in per], se_games=round(se_games, 2),
                sigma_measured=round(measured, 2), sigma_floor=SIGMA_FLOOR, sigma=round(sigma, 2), se=round(se, 2),
                lo=round(d - 1.96 * se, 1), hi=round(d + 1.96 * se, 1), word=wd,
                verdict={"STRONGER": "LR2X_HELPS", "WEAKER": "LR2X_HURTS", "NOT_SHOWN": "NOT_SHOWN"}[wd],
                interaction_ms=round(ms, 2), interaction_games_ms=round(games_ms, 2),
                elo={k: round(float(v), 2) for k, v in p.items()})


def load_scores():
    import numpy as np
    import t106_filter as t106
    import t246_more_arms as t246
    theirs = t272.ref_chunks()
    arms = {r: chunks_of(fin) for r, fin in ARMS.items()}
    names = [t.name for cl in arms.values() for _, t in cl]
    if len(set(names)) != 4 * t272.N_CHUNKS:
        raise SystemExit("T273: the four arms' files are not 4 x 48 distinct files")
    missing = [t.name for cl in arms.values() for _, t in cl if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T273_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    for r, cl in arms.items():
        if ARMS[r] != t272.REF:
            t258.same_openings(cl, theirs)
    sc = {r: t246.padded_scores(cl) for r, cl in arms.items()}
    if any(len(v) != t272.N_PAIRS for v in sc.values()):
        raise SystemExit(f"T273: pairs {[len(v) for v in sc.values()]}, expected {t272.N_PAIRS}")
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
                   note="D = mean over two seeds of (2 epochs at lr 1.2e-4) - (2 epochs at lr 6e-5), finished, 2,400 "
                        "pairs per arm. LR2X_HELPS: low end > 0 (then confirm at the adopted size, separately "
                        "registered); LR2X_HURTS: high end < 0; else NOT_SHOWN: stop, add no seeds or games. With "
                        "sigma from 1 dof the false-positive rate is above 2.5% (report section 2).")
        t272.write_once(logs, RESULTS, res)
        print(f"T273_RESULT {res['verdict']} D={res['d']:+.1f} [{res['lo']:+.1f}, {res['hi']:+.1f}] "
              f"per_seed={res['per_seed']} se={res['se']} sigma={res['sigma']} pairs={m}", flush=True)
    t272.locked(logs, RESULTS, body)


def enqueue(data):
    """The one queue job (games, then decide). Left alone if pending, running or done with rc 0; a failed record is
    moved aside and the job is queued again (as t272.enqueue)."""
    q = data / "work/queue/xeon"
    name, cmds = JOB
    if any((q / d / name).exists() for d in ("pending", "running")):
        print(f"T273_ENQUEUE already queued: {name}", flush=True)
        return
    rc_file = q / "done" / (name + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T273_ENQUEUE already done: {name}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / name):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T273_ENQUEUE moved the failed record of {name} aside ({stamp})", flush=True)
    elif (q / "done" / name).exists():
        raise SystemExit(f"T273: done/{name} exists without its .rc; look before queueing again")
    job = q / "pending" / name
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n" + "".join(f"$VENV_PY experiments/alphazero/t273_lr2x_two_epochs.py {c}\n" for c in cmds),
                   encoding="utf-8")
    os.replace(tmp, job)
    print(f"T273_ENQUEUED {job}", flush=True)


def selftest(data):
    import numpy as np
    assert ARMS == {"R2_s1": "task247_fin_lrdecay", "R2_s2": "task272_fin_e2-s2",
                    "H2_s1": "task273_fin_e2-lr2x-s1", "H2_s2": "task273_fin_e2-lr2x-s2"}
    for s, seed in SEEDS.items():
        r2 = [str(x) for x in t272.base_args(data, "e2", s)]
        a = [str(x) for x in base_args(data, s)]
        assert len(a) == len(r2) and a[-1] == t272.KERNEL
        assert {r2[i - 1]: (x, y) for i, (x, y) in enumerate(zip(r2, a)) if x != y} == {"--lr": ("6e-5", "1.2e-4")}
        assert a[a.index("--seed") + 1] == str(seed) and a[a.index("--epochs") + 1] == "2"
        f = [str(x) for x in fin_args(data, s)]
        g = [str(x) for x in t272.fin_args(data, "e2", s)]
        assert len(f) == len(g) and {g[i - 1] for i, (x, y) in enumerate(zip(g, f)) if x != y} == {"--init-weights"}
        assert f[f.index("--init-weights") + 1] == str(data / "models" / base_name(s) / "nnue_final.pt")
        assert t258.history(data, R2[s][0])["run_identity"]["seed"] == seed       # the R2 bases are these seeds
        assert t258.history(data, R2[s][0])["lr"] == 6e-5 and t258.history(data, R2[s][0])["epochs"] == 2
    # the reading: exact numbers without games noise, then with known deviations
    flat = lambda t: reading_from(t, {k: np.full(30, v) for k, v in t.items()})
    r = flat(dict(R2_s1=170.0, R2_s2=180.0, H2_s1=190.0, H2_s2=200.0))             # no interaction: floor
    assert (r["d"], r["sigma"], r["se"], r["verdict"], r["per_seed"]) == (20.0, 5.4, 5.4, "LR2X_HELPS", [20.0, 20.0]), r
    r = flat(dict(R2_s1=170.0, R2_s2=170.0, H2_s1=200.0, H2_s2=160.0))             # d = 30, -10: interaction SS 400
    assert r["d"] == 10.0 and r["sigma_measured"] == 20.0 == r["sigma"] == r["se"] and r["verdict"] == "NOT_SHOWN", r
    r = flat(dict(R2_s1=170.0, R2_s2=180.0, H2_s1=150.0, H2_s2=160.0))
    assert r["verdict"] == "LR2X_HURTS" and r["hi"] < 0
    rg = np.random.default_rng(3)
    point = dict(R2_s1=172.0, R2_s2=179.0, H2_s1=205.0, H2_s2=176.0)
    dev = {k: rg.normal(0, 6.0, size=4000) for k in point}
    r = reading_from(point, {k: point[k] + dev[k] for k in point})
    dd = lambda t: (t["H2_s1"] - t["R2_s1"]) - (t["H2_s2"] - t["R2_s2"])           # the 2 x 2 interaction, another way
    want_ms, want_games = float(dd(point)) ** 2 / 4, float(np.mean(dd(dev) ** 2)) / 4
    assert abs(r["interaction_ms"] - want_ms) < 0.006 and abs(r["interaction_games_ms"] - want_games) < 0.006, r
    want_sigma = max(5.4, float(np.sqrt(max(0.0, want_ms - want_games))))
    g2 = float(np.var((dev["H2_s1"] - dev["R2_s1"] + dev["H2_s2"] - dev["R2_s2"]) / 2))
    assert want_sigma > 5.4 and abs(r["sigma"] - want_sigma) < 0.006 and abs(r["se"] - np.sqrt(g2 + want_sigma ** 2)) < 0.011
    assert abs(r["d"] - 15.0) < 1e-9 and 5.5 < r["se_games"] < 6.5 and 30.0 < want_games < 42.0
    # the real files: 4 x 48 distinct TSVs, the two R2 arms complete, the new arms' commands differ only in the eval
    import t106_filter as t106
    lists = {r_: chunks_of(fin) for r_, fin in ARMS.items()}
    assert len({t.name for cl in lists.values() for _, t in cl}) == 4 * t272.N_CHUNKS
    assert all(t106.complete(t) for r_ in ("R2_s1", "R2_s2") for _, t in lists[r_])
    assert all(t.name.startswith(PREFIX) and ARMS[r_] in t.name for r_ in ("H2_s1", "H2_s2") for _, t in lists[r_])
    assert all(t.name.startswith("t272_") for _, t in lists["R2_s2"])
    assert t272.WORK == "work/task272" and t272.PREFIX == "t272_"                  # as_t273 restored them
    print("T273_SELFTEST ok")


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
