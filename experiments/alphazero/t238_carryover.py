#!/usr/bin/env python3
"""Task 238: does clearing the hash and history before every game change Task 235's 12.5k-stage slopes?
(reports/task238_carryover.md)

Task 235's runner sends `isready` once per chunk process, and YaneuraOu clears the transposition table and the history
tables only on `isready`, so the games of a 20-game chunk carry that state from game to game (production clears it
before every game). This replays Task 235's 12.5k stage (the same arms, openings, seeds, chunks and A/A arm) with
`yane-vs-yane-ex --isready-each-game 1` and compares the per-parameter slopes with Task 235's, opening by opening
(a paired bootstrap: the same opening draws for both conditions).

    python t238_carryover.py preflight   checks only
    python t238_carryover.py xeon        play on the Xeon (48 at once), then import
    python t238_carryover.py decide      the A/A gate, then the per-parameter shift and the shallow sign
    python t238_carryover.py selftest    the paired comparison on synthetic data
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t235_transfer as t235  # noqa: E402

NODES = 12500
OPENINGS, PER = t235.STAGES[NODES]
PARALLEL = 48
# The haswell build of the then-current src (docs/remote_worker.md); replays a Task 235 chunk identically without the flag.
XEON_BINBO_SHA = "6891a7e82b89f0401e88bf9e5e05350f08429df4d9cd5d4346f7b428602390ba"
BOOT, BOOT_SEED = 2000, 20381102
N_PARAMS = len(t235.PARAMS)
SIGN_PARAMS = {"FV": -1, "LMPB": +1}   # Task 235's significant 12.5k slopes behind its DRIFTS verdicts


def chunks(aa=True):
    """Task 235's 12.5k chunks with the flag and a t238_ name; [(cmd, tsv, key)]."""
    out = []
    for cmd, tsv, key in t235.chunks(NODES, aa=aa):
        out.append(([*cmd, "--isready-each-game", "1"], tsv.with_name("t238_" + tsv.name[len("t235_"):]), key))
    return out


def preflight():
    _repo, data, logs, *_ = std_frame.paths()
    if hashlib.sha256((data / t235.TUNE_BIN).read_bytes()).hexdigest() != t235.TUNE_SHA:
        raise SystemExit("tune binary sha256 differs")
    import xeon_frame
    got = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/bin/binbo-shogi", capture=True).stdout.split()[0]
    if got != XEON_BINBO_SHA:
        raise SystemExit(f"Xeon bin/binbo-shogi is {got[:12]}, not the build with --isready-each-game "
                         f"({XEON_BINBO_SHA[:12]}); replace it first (docs/remote_worker.md)")
    carry = [tsv for _, tsv, _ in t235.chunks(NODES)]
    if not all(t106.complete(x) for x in carry):
        raise SystemExit("Task 235's 12.5k stage (20-game chunks) is incomplete")
    cl = chunks()
    if len({x.name for _, x, _ in cl}) != len(cl) or any(x.name.startswith("t235_") for _, x, _ in cl):
        raise SystemExit("chunk names are not unique t238_ names")
    print(f"T238_PREFLIGHT ok chunks={len(cl)} games={len(cl) * PER} xeon_binbo={got[:12]}", flush=True)


def scores(cl, p):
    """{pair: per-opening mean score array} ordered by opening seed."""
    sc = {q: t235.pair_scores([x for _, x, k in cl if k == (p, q)], PER) for q in t235.PAIRS}
    keys = sorted(sc["pm"])
    if len(keys) != OPENINGS or any(sorted(sc[q]) != keys for q in t235.PAIRS):
        raise SystemExit(f"{p}: pairings do not share the same {OPENINGS} openings")
    return keys, {q: np.array([sc[q][k] for k in keys]) for q in t235.PAIRS}


def compare(m_carry, m_fresh, idx):
    """Point and bootstrap slopes of both conditions and their difference fresh - carry, with shared draws."""
    pc, bc = t235.stage_fit(m_carry, idx)
    pf, bf = t235.stage_fit(m_fresh, idx)
    return dict(carry=pc[2], fresh=pf[2], delta=pf[2] - pc[2], carry_b=bc[2], fresh_b=bf[2], delta_b=bf[2] - bc[2],
                D_carry=pc[0], D_fresh=pf[0], x_carry=pc[1], x_fresh=pf[1])


def sign_label(want, c):
    if (want < 0 and c[1] < 0) or (want > 0 and c[0] > 0):
        return "SHALLOW_SIGN_HOLDS"
    if (want < 0 and c[0] > 0) or (want > 0 and c[1] < 0):
        return "SHALLOW_SIGN_FLIPS"
    return "SHALLOW_SIGN_LOST"


def aa_gate(logs, rng):
    cl = [x for _, x, k in chunks() if k[0] == "AA"]
    m = np.array(list(t235.pair_scores(cl, PER).values()))
    if len(m) != t235.AA[NODES]:
        raise SystemExit(f"T238_AA: {len(m)} openings")
    b = t235.elo(m[rng.integers(0, len(m), size=(BOOT, len(m)))].mean(axis=1))
    c = t235.ci(b)
    out = dict(elo=float(t235.elo(m.mean())), ci95=c, fail=not c[0] <= 0 <= c[1])
    print(f"T238_AA {out['elo']:+.1f} [{c[0]:+.1f}, {c[1]:+.1f}]", flush=True)
    checked = std_frame.paths()[1] / "work/task238/AA_CHECKED"
    if out["fail"] and not checked.exists():   # same procedure as Task 235: check the fixed items, then read labelled
        raise SystemExit(f"T238_AA_FAIL: check opening overlap, abnormal games and hash settings; if no defect, "
                         f"create {checked} and rerun (results are labelled AA_FAIL, no games added)")
    return out


def decide():
    _repo, data, logs, *_ = std_frame.paths()
    cl, carry = chunks(), t235.chunks(NODES)
    missing = [x.name for _, x, _ in cl if not t106.complete(x)]
    if missing:
        raise SystemExit(f"T238_INCOMPLETE: {len(missing)} chunks missing, e.g. {missing[:2]}")
    rng = np.random.default_rng(BOOT_SEED)
    res = {"aa": aa_gate(logs, rng), "params": {}}
    tag = " AA_FAIL" if res["aa"]["fail"] else ""
    idx = rng.integers(0, OPENINGS, size=(BOOT, OPENINGS))   # the same opening draws for both conditions
    lo_b, hi_b = 2.5 / N_PARAMS, 100 - 2.5 / N_PARAMS   # Bonferroni over the parameters for the overall label
    any_shift = False
    for p in t235.PARAMS:
        kc, mc = scores(carry, p)
        kf, mf = scores(cl, p)
        if kc != kf:
            raise SystemExit(f"{p}: the two conditions do not share the same openings")
        r = compare(mc, mf, idx)
        d95, dbon = t235.ci(r["delta_b"]), t235.ci(r["delta_b"], lo_b, hi_b)
        out = dict(slope_carry=r["carry"], slope_carry_ci=t235.ci(r["carry_b"]), slope_fresh=r["fresh"],
                   slope_fresh_ci=t235.ci(r["fresh_b"]), delta=r["delta"], delta_ci95=d95, delta_ci_bonf=dbon,
                   shift="SHIFT" if not d95[0] <= 0 <= d95[1] else "NO_SHIFT_SEEN",
                   D_carry=r["D_carry"], D_fresh=r["D_fresh"], x_carry=r["x_carry"], x_fresh=r["x_fresh"])
        any_shift |= not dbon[0] <= 0 <= dbon[1]
        if p in SIGN_PARAMS:
            out["shallow_sign"] = sign_label(SIGN_PARAMS[p], out["slope_fresh_ci"])
        res["params"][p] = out
        print(f"T238_PARAM {p} carry={r['carry']:+.1f} {out['slope_carry_ci']} fresh={r['fresh']:+.1f} "
              f"{out['slope_fresh_ci']} delta={r['delta']:+.1f} 95%={d95} bonf={dbon} {out['shift']}"
              f"{' ' + out['shallow_sign'] if 'shallow_sign' in out else ''}{tag}", flush=True)
    res["verdict"] = "CARRYOVER_MATTERS" if any_shift else "NO_SHIFT_SEEN"
    res["aa_fail"] = res["aa"]["fail"]
    print(f"T238_VERDICT {res['verdict']}{tag}", flush=True)
    (logs / "task238_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def selftest():
    """Identical data -> delta exactly 0 in every draw; a shifted pairing -> the shift is recovered and detected."""
    rng = np.random.default_rng(1)
    base = {q: rng.choice([0.0, 0.5, 1.0], size=OPENINGS, p=[0.3, 0.4, 0.3]) for q in t235.PAIRS}
    idx = rng.integers(0, OPENINGS, size=(BOOT, OPENINGS))
    r = compare(base, {q: v.copy() for q, v in base.items()}, idx)
    assert r["delta"] == 0 and np.all(r["delta_b"] == 0), "identical data must give delta 0"
    shifted = {q: v.copy() for q, v in base.items()}
    flip = rng.random(OPENINGS) < 0.15   # move 15% of pm openings up by half a point -> about +50 Elo on pm
    shifted["pm"] = np.clip(shifted["pm"] + 0.5 * flip, 0, 1)
    r2 = compare(base, shifted, idx)
    c = t235.ci(r2["delta_b"])
    print(f"T238_SELFTEST identical delta=0 ok; shifted pm: delta slope={r2['delta']:+.1f} 95%={c}", flush=True)
    assert c[0] > 0, "a large pm shift must be detected"
    assert sign_label(-1, [-30, -10]) == "SHALLOW_SIGN_HOLDS" and sign_label(-1, [-5, 5]) == "SHALLOW_SIGN_LOST"
    assert sign_label(+1, [-30, -10]) == "SHALLOW_SIGN_FLIPS" and sign_label(+1, [10, 30]) == "SHALLOW_SIGN_HOLDS"
    print("T238_SELFTEST ok", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "xeon":
        preflight()
        import xeon_frame
        xeon_frame.GB_PER_GAME = 0.6   # 64 MB hash on both sides, as Task 235
        xeon_frame.run_remote([t235.EVAL], [(c, x) for c, x, _ in chunks()], PARALLEL, "task238_n12500")
        print("T238_XEON_DONE", flush=True)
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
