#!/usr/bin/env python3
"""Task 278: the second seed of the fused-path guard, read by its own rule (reports/task278_fused_second.md).

Task 277 said LOOK_INTO on a loss band that turned out narrower than the reference path's own rounding spread.
This task trains Task 277's FU_s2 arm (the same code, names and games as registered there) and reads it by a rule
registered before the run: the games decide; the base's validation loss is only a gross tripwire.

    python t278_fused_second.py selftest
    python t278_fused_second.py enqueue      one Xeon queue job: FU_s2's games (Task 277's), then this reading
    python t278_fused_second.py decide       (queue job) logs/task278_results.json, written once
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import std_frame  # noqa: E402
import t272_lr_half as t272  # noqa: E402
import t277_fused_check as t277  # noqa: E402

TAG = "task278"
ARM = "FU_s2"
GUARD = -15.0                 # d2 = FU_s2 - E3_s2 at or above this -> GUARD_OK
TRIPWIRE = 2.5e-4             # any epoch's base validation loss this far ABOVE E3_s2's -> LOOK_INTO whatever the games say
TRAIN_LINE = 4.5e-5           # mean over epoch 1's chunks 1..32 of (FU_s2 - E3_s2 train loss) above this -> LOOK_INTO
TRAIN_CHUNKS = 32             # ... (the same seed and data order; a rounding-only copy gave +1.7e-5..+2.9e-5 per 8
                              # chunks, the run with the clamp-edge fault +5.3e-5..+6.7e-5; report section 3)
BOOT, BOOT_SEED = 10000, 20781117
RESULT = "task278_results.json"
JOB = "397_t278_FU_s2.sh"


def train_gap(logs, mine, control):
    """Mean over epoch 1's chunks 1..TRAIN_CHUNKS of (mine - control) train loss, from the two bases' training logs."""
    import re

    def first_epoch(name):
        out = {}
        for line in (logs / f"{name}.log").read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"epoch=1 chunk=(\d+)/64 rows=\d+ train_loss=([0-9.eE+-]+)$", line.strip())
            if m:
                out[int(m[1])] = float(m[2])          # a resumed run prints a chunk again: the last line counts
        return out
    a, c = first_epoch(mine), first_epoch(control)
    want = range(1, TRAIN_CHUNKS + 1)
    if any(k not in a or k not in c for k in want):
        raise SystemExit(f"T278: epoch 1 chunks 1..{TRAIN_CHUNKS} are not all in the logs of {mine} and {control}")
    return sum(a[k] - c[k] for k in want) / TRAIN_CHUNKS


def reading_from(p, b, mine, control, gap):
    """p: each arm's Elo against the anchors; b: its bootstrap draws; mine / control: the fused / E3 seed-2 base's
    per-epoch validation losses; gap: train_gap. Report section 3."""
    import numpy as np
    out = dict(elo={k: round(float(v), 2) for k, v in p.items()}, per_seed={})
    for s in ("s1", "s2"):
        d = b[f"FU_{s}"] - b[f"E3_{s}"]
        out["per_seed"][s] = dict(d=round(float(p[f"FU_{s}"] - p[f"E3_{s}"]), 2),
                                  lo=round(float(np.percentile(d, 2.5)), 2), hi=round(float(np.percentile(d, 97.5)), 2))
    out["d2"] = out["per_seed"]["s2"]["d"]
    out["mean_d"] = round((out["per_seed"]["s1"]["d"] + out["per_seed"]["s2"]["d"]) / 2, 2)   # descriptive (s1 was seen)
    out["seed_gap"] = round(float(p["E3_s2"] - p["E3_s1"]), 2)
    out["val"], out["val_control"] = list(mine), list(control)
    out["val_excess"] = [round(a - c, 7) for a, c in zip(mine, control)]
    out["train_gap"] = round(gap, 8)
    tripped = len(mine) != len(control) or any(a - c > TRIPWIRE for a, c in zip(mine, control)) or gap > TRAIN_LINE
    out["verdict"] = "LOOK_INTO" if tripped or out["d2"] < GUARD else "GUARD_OK"
    return out


def decide(logs):
    def body():
        import numpy as np
        import t257_guarded512 as t257
        _repo, data, *_ = std_frame.paths()
        roles = ["E3_s1", "E3_s2", "FU_s1", "FU_s2"]
        sc, m = t277.load_scores(roles)
        idx = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
        mine = t277.val_losses(data, t277.NEW[ARM]["base"])
        control = t277.val_losses(data, t277.ctrl(ARM)[0])
        res = dict(task=TAG, arms_played={r: t277.ARMS[r] for r in roles}, pairs=m, dropped=t272.N_PAIRS - m, boot=BOOT,
                   boot_seed=BOOT_SEED, guard=GUARD, tripwire=TRIPWIRE,
                   train_line=TRAIN_LINE,
                   **reading_from(*t257.g.t244.arm_boot(sc, idx), mine, control,
                                  train_gap(logs, t277.NEW[ARM]["base"], t277.ctrl(ARM)[0])),
                   at=time.strftime("%F %T"),
                   note="GUARD_OK: d2 = FU_s2 - E3_s2 >= -15, no epoch's base validation loss more than 2.5e-4 above "
                        "E3_s2's, and the mean train-loss gap over epoch 1's chunks 1..32 at most 4.5e-5. A guard against a broken path, not a proof of equal strength: one d has SD about 11, "
                        "so a path 10 Elo weaker passes about 67% of the time, 20 weaker about 33%, 30 weaker about "
                        "9%; an equal path fails about 9%. mean_d includes FU_s1's d, which was seen before this "
                        "task was registered (descriptive).")
        t272.write_once(logs, RESULT, res)
        for s, r in res["per_seed"].items():
            print(f"T278_SEED {s} d={r['d']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]", flush=True)
        print(f"T278_RESULT {res['verdict']} d2={res['d2']:+.1f} mean_d={res['mean_d']:+.1f} "
              f"val_excess={['%+.1e' % v for v in res['val_excess']]} train_gap={res['train_gap']:+.2e} pairs={m}",
              flush=True)
    t272.locked(logs, RESULT, body)


def enqueue(data):
    """As t277.enqueue: left alone if pending, running or done with rc 0; a failed record is moved aside and the job
    is queued again (the games reuse the chunks already played)."""
    q = data / "work/queue/xeon"
    if any((q / d / JOB).exists() for d in ("pending", "running")):
        print(f"T278_ENQUEUE already queued: {JOB}", flush=True)
        return
    rc_file = q / "done" / (JOB + ".rc")
    if rc_file.exists():
        if rc_file.read_text(encoding="utf-8").split()[0] == "0":
            print(f"T278_ENQUEUE already done: {JOB}", flush=True)
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in (rc_file, q / "done" / JOB):
            if f.exists():
                f.rename(f.with_name(f"{f.name}.failed-{stamp}"))
        print(f"T278_ENQUEUE moved the failed record of {JOB} aside ({stamp})", flush=True)
    elif (q / "done" / JOB).exists():
        raise SystemExit(f"T278: done/{JOB} exists without its .rc; look before queueing again")
    job = q / "pending" / JOB
    tmp = job.with_suffix(".tmp")
    tmp.write_text("set -e\n$VENV_PY experiments/alphazero/t277_fused_check.py games FU_s2\n"
                   "$VENV_PY experiments/alphazero/t278_fused_second.py decide\n", encoding="utf-8")
    os.replace(tmp, job)
    print(f"T278_ENQUEUED {job}", flush=True)


def selftest():
    import numpy as np
    c2 = [0.016552, 0.015850, 0.015477]
    flat = lambda p, mine, gap=2.0e-5: reading_from(p, {k: np.full(40, v) for k, v in p.items()}, mine, c2, gap)
    p = dict(E3_s1=192.88, E3_s2=205.04, FU_s1=196.30, FU_s2=199.0)
    near = [0.016640, 0.015960, 0.015560]                               # about +1e-4: the rounding spread, not tripped
    r = flat(p, near)
    assert (r["verdict"], r["d2"], r["mean_d"], r["seed_gap"]) == ("GUARD_OK", -6.04, -1.31, 12.16), r
    assert flat(dict(p, FU_s2=190.04), near)["verdict"] == "GUARD_OK"       # d2 = -15.0 exactly
    assert flat(dict(p, FU_s2=190.0), near)["verdict"] == "LOOK_INTO"       # d2 = -15.04
    assert flat(dict(p, FU_s2=230.0), [0.016552, 0.016101, 0.015477])["verdict"] == "LOOK_INTO"   # +2.51e-4 once
    assert flat(p, [0.016552, 0.016099, 0.015477])["verdict"] == "GUARD_OK"                       # +2.49e-4
    assert flat(p, [0.016000, 0.015000, 0.015000])["verdict"] == "GUARD_OK"                       # lower is not tripped
    assert flat(p, near[:2])["verdict"] == "LOOK_INTO"                                            # a missing epoch
    assert flat(p, near, 4.5e-5)["verdict"] == "GUARD_OK" and flat(p, near, 4.6e-5)["verdict"] == "LOOK_INTO"
    assert flat(p, near, -9e-5)["verdict"] == "GUARD_OK"                                          # lower is not tripped
    _repo, _data, logs, *_ = std_frame.paths()
    g = train_gap(logs, "task277_base_e3-fx-s1", "task274_base_e3-s1")                # Task 277's base against its control
    assert 1.5e-5 < g < 2.2e-5, g
    assert t277.NEW[ARM] == dict(seed="s2", base="task277_base_e3-fx-s2", fin="task277_fin_e3-fx-s2")
    assert t277.ctrl(ARM) == ("task274_base_e3-s2", "task274_fin_e3-s2")
    assert t277.FLAGS == ["--fused-ft", "--checkpoint-on-timer", "--chunk-ahead"]
    print("T278_SELFTEST ok")


def main():
    _repo, data, logs, *_ = std_frame.paths()
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        selftest()
    elif cmd == "enqueue":
        enqueue(data)
    elif cmd == "decide":
        decide(logs)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
