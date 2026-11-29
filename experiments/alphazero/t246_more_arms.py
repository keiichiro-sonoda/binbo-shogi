#!/usr/bin/env python3
"""Task 246: four more arms for type 1's fresh dev answers, and Task 244's cheap tiers on all nine
(reports/task246_more_arms.md).

Task 244 found L8 and L4 shrink the 5 arms' differences by about a fifth with no residual, but the slope's CI
(+-0.3) was set by the answers' small spread. The author chose (11/3 11:30) to add answer arms. Four models of Task
216 play the routine frame without carryover (the answers' own frame): D2w_lazy and D16w_lazy widen the spread, FU and
FW sit near F204. They also play L8 and L4 without carryover. All on the Xeon, one queue job.

    python t246_more_arms.py preflight
    python t246_more_arms.py xeon        the answer frame (parallel 20), then L8 and L4 (parallel 48), each with
                                         Task 243's resume guards
    python t246_more_arms.py decide      two first-game gates; the nine arms' answers; each tier on nine arms
    python t246_more_arms.py selftest    old arms against themselves, a swap, names, power
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t216_lowfi as t216  # noqa: E402
import t240_frame_carryover as t240  # noqa: E402
import t243_fresh_answers as t243  # noqa: E402
import t244_lowfi_fresh as t244  # noqa: E402

NEW = ["task199_D2w_lazy", "task200_D16w_lazy", "task214_FU", "task210_FW"]   # Task 216: -115.1, -57.7, +1.0, +6.6
OLD = list(t243.ARMS)
ARMS = OLD + NEW
PAIRS = [(a, b) for i, a in enumerate(ARMS) for b in ARMS[i + 1:]]   # 36
TIERS = (8, 4)
PREFIX = "t246fresh_"
BOOT, BOOT_SEED = t243.BOOT, t243.BOOT_SEED
CHI2_7_95 = 14.067   # chi-square, 7 dof, 95%: 9 arms less the mean and the slope
K_MIN = t244.K_MIN
CHI2_4_95 = 9.488   # the 4 new arms against the line of the 5 old arms (reviewer-stats, 1st round)
NEAR = ["task205_F204", "task213_FD", "task208_F208", "task214_FU", "task210_FW"]


def answer_chunks(name):
    if name in OLD:
        return t243.fresh_chunks(name)
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name)) for c, t in t240.carry_chunks(name)]


def cheap_chunks(name, div):
    if name in OLD:
        return t244.cheap_chunks(name, div)
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name)) for c, t in t216.chunk_list(name, 16, div)]


def new_lists():
    a = [c for n in NEW for c in answer_chunks(n)]
    b = [c for d in TIERS for n in NEW for c in cheap_chunks(n, d)]
    return a, b


def preflight():
    import xeon_frame
    _repo, data, *_ = std_frame.paths()
    for n in NEW:
        if not (data / "eval_dirs" / n / "nn.bin").exists():
            raise SystemExit(f"missing eval_dirs/{n}/nn.bin")
        if not all(t106.complete(t) for _, t in t240.carry_chunks(n)):
            raise SystemExit(f"{n}: the carry routine frame is incomplete")
        if not all(t106.complete(t) for _, t in t216.chunk_list(n, 16, 8)):
            raise SystemExit(f"{n}: Task 216's L8 is incomplete")
    for n in OLD:
        if not all(t106.complete(t) for _, t in answer_chunks(n)) or \
                not all(t106.complete(t) for d in TIERS for _, t in cheap_chunks(n, d)):
            raise SystemExit(f"{n}: Task 243/244's games are incomplete")
    a, b = new_lists()
    names = [t.name for _, t in a + b]
    if len(names) != 576 or len(set(names)) != 576 or not all(x.startswith(PREFIX) for x in names):
        raise SystemExit("new chunk names are not 576 unique t246fresh_ names (192 answer + 384 cheap)")
    if any(t.exists() for _, t in a + b):
        print(f"T246_PREFLIGHT note: {sum(t.exists() for _, t in a + b)} new chunks exist already (a resumed run)")
    got = xeon_frame.ssh(f"sha256sum {xeon_frame.REMOTE}/bin/binbo-shogi", capture=True).stdout.split()[0]
    if got != t240.XEON_BINBO_SHA:
        raise SystemExit(f"Xeon bin/binbo-shogi is {got[:12]}, not {t240.XEON_BINBO_SHA[:12]}")
    print(f"T246_PREFLIGHT ok new arms={NEW} answer chunks={len(a)} cheap chunks={len(b)} xeon_binbo={got[:12]}",
          flush=True)


def pre_import(xeon_frame, cl, tag):   # Task 243's (reviewed there), for t246fresh_ names
    """Before playing: stop if an earlier job of this tag has no DONE (still running, or died without one), then
    import the chunks it finished, so a restart neither shares a running job's files nor replays finished chunks."""
    _repo, data, logs, *_ = std_frame.paths()
    job = f"{xeon_frame.REMOTE}/jobs/{tag}"
    rc = xeon_frame.ssh(f"if test -f {job}/chunks.sh && ! test -f {job}/DONE; then exit 10; fi", check=False).returncode
    if rc == 10:
        raise SystemExit(f"T246_XEON_JOB_LEFT {job} has no DONE: wait for it, or check on the Xeon that no chunk of it "
                         f"runs (ps), then write DONE by hand and rerun (reports/task246_more_arms.md 止まったとき)")
    if rc != 0:   # 255 = ssh failed: do not take an unreachable Xeon for one without a leftover job
        raise SystemExit(f"T246_XEON_UNREACHABLE rc={rc} while checking {job}; rerun when ssh works")
    stage = data / "work/xeon/import" / tag
    stage.mkdir(parents=True, exist_ok=True)
    todo = {t.name: t for _, t in cl if not t106.complete(t)}
    r = xeon_frame.ssh(f"find {xeon_frame.REMOTE}/logs -maxdepth 1 -name 't246fresh_*.tsv' -printf '%f\\n'",
                       check=False, capture=True)
    if r.returncode != 0:
        raise SystemExit(f"T246_XEON_UNREACHABLE rc={r.returncode} while listing finished chunks")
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
    print(f"T246_PRE_IMPORT {tag}: {n} finished chunks imported, {len(todo) - n} to play", flush=True)


def first_game_mismatches(pairs):
    """pairs: (reference tsv, new tsv). The first game of a chunk has nothing to carry over."""
    bad = 0
    for ref, new in pairs:
        g = []
        for t in (ref, new):
            rows = [l.rstrip("\n").split("\t") for l in open(t, encoding="utf-8")]
            rows = [r for r in rows if len(r) == 21 and r[0].isdigit()]
            g.append(tuple(rows[0][i] for i in t240.KEEP))
        bad += g[0] != g[1]
    return bad


def scores(chunks_of):
    out = {n: t240.pair_scores(chunks_of(n)) for n in ARMS}
    if any(len(v) != 2400 for v in out.values()):
        raise SystemExit(f"T246: {sorted({len(v) for v in out.values()})} openings, expected 2400 each")
    return out


def padded_scores(chunk_list):
    """t240.pair_scores, but a chunk the harness's SPRT stopped early gives NaN for its missing pairs and drops its
    unpaired last game (yane-vs-yane-ex breaks on accept_h1 / accept_h0 although its header says "recorded only";
    11/3 17:05, the L8 chunk of FU against aoba s280 c01 stopped at 99 games, 94-3-2). Any other short chunk stops.
    Added after the queue job's decide stopped there, before any tier was computed (reports/task246_more_arms.md)."""
    out = []
    for _, t in chunk_list:
        rows = t106.load_yane_tsv(t)
        n = len(rows)
        if n != std_frame.CHUNK:
            text = t.read_text(encoding="utf-8")
            if n > std_frame.CHUNK or f"games_played={n}" not in text or not re.search(r"verdict=accept_h[01]\b", text):
                raise SystemExit(f"T246: {t.name} has {n} games and no SPRT stop")
            rows = rows[: n - n % 2]
        if t106.validate_h2h(rows, t, expected_games=len(rows))["bad_reasons"]:
            raise SystemExit(f"invalid games in {t.name}")
        got = np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)
        out.extend(got)
        out.extend([np.nan] * (std_frame.CHUNK // 2 - len(got)))
    return np.array(out)


def arm_judge(x, y, sa, sc, k_ci, arms, chi2_oos=None):
    """Task 244's rule on nine arms (3 -> 7 dof), with the out-of-sample check of the 4 new arms against the 5 old
    arms' line: BIASED if the nine arms' residual chi-square > 14.067; else OFF_LINE if chi2_oos > 9.488; else USABLE
    if the slope's CI starts at K_MIN or above; else FLAT. USABLE means "holds on the new arms too"."""
    k = float(t244.slope(x, y))
    r = (y - y.mean()) - k * (x - x.mean())
    v = sc ** 2 + k ** 2 * sa ** 2
    chi2 = float((r ** 2 / v).sum())
    if chi2 > CHI2_7_95:
        verdict = "BIASED"
    elif chi2_oos is not None and chi2_oos > CHI2_4_95:
        verdict = "OFF_LINE"
    else:
        verdict = "USABLE" if k_ci[0] >= K_MIN else "FLAT"
    return dict(k=k, k_ci=k_ci, chi2=chi2, chi2_oos=chi2_oos, residual=dict(zip(arms, r.tolist())),
                residual_z=dict(zip(arms, (r / v ** 0.5).tolist())), verdict=verdict)


def oos(x, y, xb, yb, io, inew):
    """The new arms' residuals from the old arms' line (slope and means), point and per draw; their covariance over
    the draws carries the line's own uncertainty. chi2 = r' S^-1 r with 4 dof."""
    def resid(x, y):
        k = t244.slope(x[io], y[io])
        return (y[inew] - y[io].mean(0)) - k * (x[inew] - x[io].mean(0)), k
    r, k = resid(x, y)
    rb, _ = resid(xb, yb)
    cov = np.cov(rb)
    return float(r @ np.linalg.pinv(cov) @ r), r, np.sqrt(np.diag(cov)), float(k), int(np.linalg.matrix_rank(cov))


def answers(am, idx):
    pa, ba = t244.arm_boot(am, idx)
    arms = {n: dict(elo=pa[n], ci=t240.ci(ba[n]), sd=float(np.std(ba[n]))) for n in ARMS}
    pairs = {}
    for a, b in PAIRS:
        d, db = pa[a] - pa[b], ba[a] - ba[b]
        lo, hi = t240.ci(db)
        pairs[f"{a} - {b}"] = dict(point=d, ci=[lo, hi], sd=float(np.std(db)), label=t243.label(lo, hi),
                                   new=(a in NEW or b in NEW))
    return arms, pairs, (pa, ba)


def tier(am, cm, idx, time_ratio):
    pa, ba = t244.arm_boot(am, idx)
    pc, bc = t244.arm_boot(cm, idx)
    x, y = np.array([pa[n] for n in ARMS]), np.array([pc[n] for n in ARMS])
    xb, yb = np.array([ba[n] for n in ARMS]), np.array([bc[n] for n in ARMS])
    sa, sc = xb.std(axis=1), yb.std(axis=1)
    io, inew = [ARMS.index(n) for n in OLD], [ARMS.index(n) for n in NEW]
    c2, rn, sdn, ko, rank = oos(x, y, xb, yb, io, inew)   # pinv: identical data (selftest) give cov 0
    j = arm_judge(x, y, sa, sc, t240.ci(t244.slope(xb, yb)), ARMS, chi2_oos=c2)
    j["oos_rank"] = rank
    j["old_line"] = dict(k_old5=ko, new_residual=dict(zip(NEW, rn.tolist())), new_residual_sd=dict(zip(NEW, sdn.tolist())),
                         new_residual_z=dict(zip(NEW, np.where(sdn > 0, rn / np.where(sdn > 0, sdn, 1), 0.0).tolist())))
    # descriptive (reviewer-stats): the near arms' own residual chi-square with the nine arms' slope (4 dof), and
    # the slope with one arm left out (above all D2w_lazy, which carries most of the slope's weight)
    ii = [ARMS.index(n) for n in NEAR]
    rr = np.array([j["residual"][n] for n in NEAR])
    j["near_chi2"] = float((rr ** 2 / (sc[ii] ** 2 + j["k"] ** 2 * sa[ii] ** 2)).sum())
    j["k_leave_one_out"] = {n: float(t244.slope(np.delete(x, i), np.delete(y, i))) for i, n in enumerate(ARMS)}
    rms = lambda s: float(np.sqrt(np.mean(np.square(s))))
    base = time_ratio * (rms(sc) / rms(sa)) ** 2
    j.update(time_ratio=time_ratio, cost_ratio=float(base / j["k"] ** 2) if j["k"] > 0 else None,
             cost_ratio_ci=t244.cost_ci(base, j["k_ci"]),
             arms={n: dict(answer=pa[n], cheap=pc[n], per_opening_corr=float(np.corrcoef(am[n], cm[n])[0, 1]))
                   for n in ARMS})
    j["pairs"] = {}
    for a, b in PAIRS:
        da, dc = pa[a] - pa[b], pc[a] - pc[b]
        lo, hi = t240.ci(ba[a] - ba[b])
        clo, chi = t240.ci(bc[a] - bc[b])
        j["pairs"][f"{a} - {b}"] = dict(answer=da, cheap=dc, cheap_ci=[clo, chi], cheap_label=t243.label(clo, chi),
                                        answer_label=t243.label(lo, hi))
    return j


def decide():
    _repo, _data, logs, *_ = std_frame.paths()
    a, b = new_lists()
    missing = [t.name for _, t in a + b if not t106.complete(t)]
    if missing:
        raise SystemExit(f"T246_INCOMPLETE: {len(missing)} chunks missing, e.g. {missing[:2]}")
    g1 = first_game_mismatches([(tc, tf) for n in NEW for (_, tc), (_, tf) in zip(t240.carry_chunks(n), answer_chunks(n))])
    g2 = first_game_mismatches([(tc, tf) for n in NEW for (_, tc), (_, tf) in zip(t216.chunk_list(n, 16, 8),
                                                                                  cheap_chunks(n, 8))])
    print(f"T246_FIRST_GAMES answer frame mismatches={g1} of 192; L8 mismatches={g2} of 192", flush=True)
    if g1 or g2:
        raise SystemExit("T246_FIRST_GAME_FAIL: a new chunk's first game differs from its earlier game")
    idx = np.random.default_rng(BOOT_SEED).integers(0, 2400, size=(BOOT, 2400))
    am = scores(answer_chunks)
    arms, pairs, (pa, ba) = answers(am, idx)
    t244.check_recorded({n: pa[n] for n in OLD}, {n: ba[n] for n in OLD})   # the old arms' answers are Task 243's
    cm_carry = {n: t240.pair_scores(t240.carry_chunks(n)) for n in NEW}
    for n in NEW:   # descriptive: the new arms' own shift, fresh - carry
        arms[n]["carry_elo"] = float(t240.elo(cm_carry[n].mean()))
    res = dict(arms=arms, pairs=pairs, tiers={})
    for n in ARMS:
        print(f"T246_ARM {n} fresh={arms[n]['elo']:+.1f} {[round(v, 1) for v in arms[n]['ci']]} sd={arms[n]['sd']:.1f}"
              + (f" carry={arms[n]['carry_elo']:+.1f}" if n in NEW else ""), flush=True)
    for k, r in pairs.items():
        if r["new"]:
            print(f"T246_ANSWER {k} {r['point']:+.1f} {[round(v, 1) for v in r['ci']]} {r['label']}", flush=True)
    t244r = json.loads((logs / "task244_results.json").read_text(encoding="utf-8"))["tiers"]
    for d in TIERS:
        cm = {n: padded_scores(cheap_chunks(n, d)) for n in ARMS}
        if any(len(v) != 2400 for v in cm.values()):
            raise SystemExit(f"T246 L{d}: {sorted({len(v) for v in cm.values()})} openings, expected 2400 each")
        keep = np.all([np.isfinite(v) for v in cm.values()], axis=0)
        if keep.all():   # the pre-registered path
            j = tier(am, cm, idx, t244r[f"L{d}"]["time_ratio"])
        else:            # drop the missing pairs from every arm, answer and cheap alike, and redraw over what is left
            m = int(keep.sum())
            print(f"T246_SHORT L{d}: {2400 - m} opening pairs dropped from all nine arms (answer and cheap), "
                  f"{m} left", flush=True)
            idx_d = np.random.default_rng(BOOT_SEED).integers(0, m, size=(BOOT, m))
            j = tier({n: v[keep] for n, v in am.items()}, {n: v[keep] for n, v in cm.items()}, idx_d,
                     t244r[f"L{d}"]["time_ratio"])
            j["dropped_pairs"] = 2400 - m
        if j["oos_rank"] < len(NEW):   # gpt-6.1-sol (2nd round): pinv would not keep the 4-dof calibration
            raise SystemExit(f"T246_OOS_RANK L{d}: the new arms' residual covariance has rank {j['oos_rank']}")
        res["tiers"][f"L{d}"] = j
        print(f"T246_ARMS L{d} " + " ".join(f"{n}={j['arms'][n]['cheap']:+.1f}(z {j['residual_z'][n]:+.2f})" for n in ARMS),
              flush=True)
        print(f"T246_OLD_LINE L{d} k_old5={j['old_line']['k_old5']:.2f} chi2_oos={j['chi2_oos']:.2f} (line 9.488) new z "
              + " ".join(f"{n}={v:+.2f}" for n, v in j["old_line"]["new_residual_z"].items()), flush=True)
        print(f"T246_NEAR L{d} near-arm chi2={j['near_chi2']:.2f} (4 dof, descriptive); k without one arm "
              + " ".join(f"{n}={v:.2f}" for n, v in j["k_leave_one_out"].items()), flush=True)
        print(f"T246_VERDICT L{d} {j['verdict']} k={j['k']:.2f} {[round(v, 2) for v in j['k_ci']]} chi2={j['chi2']:.2f} "
              f"chi2_oos={j['chi2_oos']:.2f} "
              f"cost_ratio={j['cost_ratio']} {[round(v, 3) for v in j['cost_ratio_ci']]}", flush=True)
    res["frontier"] = t244.frontier(res["tiers"])
    print(f"T246_FRONTIER {res['frontier']}", flush=True)
    (logs / "task246_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def power(sims=20000, seed=11):
    """Task 244's simulation on nine arms, with the out-of-sample check: the truth is the old arms' fresh answers and
    the new arms' carry answers (their fresh ones are not played yet); the tier's arm SD is 1.2 x the answer's.
    Slope CI by the normal approximation; the new arms' residual covariance from null draws of the same model."""
    idx = np.random.default_rng(BOOT_SEED).integers(0, 2400, size=(BOOT, 2400))
    am = {**t244.answer_scores(), **{n: t240.pair_scores(t240.carry_chunks(n)) for n in NEW}}
    pa, ba = t244.arm_boot(am, idx)
    x0 = np.array([pa[n] for n in ARMS])
    sa = np.array([np.std(ba[n]) for n in ARMS])
    sc = 1.2 * sa
    io, inew = [ARMS.index(n) for n in OLD], [ARMS.index(n) for n in NEW]
    one = lambda name: np.array([n == name for n in ARMS], dtype=float)
    near = np.array([n in NEAR for n in ARMS], dtype=float)
    cases = {"k=1, no bias": (1.0, 0 * x0), "k=0.8, no bias": (0.8, 0 * x0),
             "k=0.8, F204 -16 (an old arm)": (0.8, -16 * one("task205_F204")),
             "k=0.8, FU -16": (0.8, -16 * one("task214_FU")), "k=0.8, FW -16": (0.8, -16 * one("task210_FW")),
             "k=0.8, D2w_lazy +30 (the far arm shrunk more)": (0.8, 30 * one("task199_D2w_lazy")),
             "k=0.8, D16w_lazy +20": (0.8, 20 * one("task200_D16w_lazy")),
             "k=0.8, near arms all -10": (0.8, -10 * near),
             "k=0.8, near arms scrambled by SD 10": (0.8, None)}
    rng = np.random.default_rng(seed)

    def draw(k, bias, n):
        x = x0[:, None] + rng.normal(0, 1, (len(ARMS), n)) * sa[:, None]
        bb = bias[:, None] if bias is not None else near[:, None] * rng.normal(0, 10, (len(ARMS), n))
        y = k * x0[:, None] + bb + rng.normal(0, 1, (len(ARMS), n)) * sc[:, None]
        return x, y

    def new_resid(x, y):
        k = t244.slope(x[io], y[io])
        return (y[inew] - y[io].mean(0)) - k * (x[inew] - x[io].mean(0))

    out = {}
    for name, (k, bias) in cases.items():
        cov = np.cov(new_resid(*draw(k, 0 * x0, 40000)))   # what the bootstrap's covariance estimates
        x, y = draw(k, bias, sims)
        rn = new_resid(x, y)
        c2o = np.einsum("in,ij,jn->n", rn, np.linalg.inv(cov), rn)
        cnt = {"USABLE": 0, "FLAT": 0, "BIASED": 0, "OFF_LINE": 0}
        for s_ in range(sims):
            kk = float(t244.slope(x[:, s_], y[:, s_]))
            xc = x[:, s_] - x[:, s_].mean()
            se = float(np.sqrt((xc ** 2 * (sc ** 2 + kk ** 2 * sa ** 2)).sum()) / (xc ** 2).sum())
            cnt[arm_judge(x[:, s_], y[:, s_], sa, sc, [kk - 1.96 * se, kk + 1.96 * se], ARMS,
                          chi2_oos=float(c2o[s_]))["verdict"]] += 1
        out[name] = {k2: v / sims for k2, v in cnt.items()}
        out[name]["oos_alarm"] = float((c2o > CHI2_4_95).mean())
        print(f"T246_POWER {name}: " + " ".join(f"{k2}={v:.3f}" for k2, v in out[name].items()), flush=True)
    xc = x0 - x0.mean()
    print(f"T246_POWER spread: sum of squares {float((xc ** 2).sum()):.0f} (Task 244's 5 arms: 2,301); "
          f"k SE at k=0.8 about {float(np.sqrt((xc ** 2 * (sc ** 2 + 0.64 * sa ** 2)).sum()) / (xc ** 2).sum()):.3f}",
          flush=True)
    return out


def selftest():
    idx = np.random.default_rng(BOOT_SEED).integers(0, 2400, size=(BOOT, 2400))
    am = {**t244.answer_scores(), **{n: t240.pair_scores(t240.carry_chunks(n)) for n in NEW}}   # carry as stand-in
    j = tier(am, {n: v.copy() for n, v in am.items()}, idx, 0.12)
    assert j["verdict"] == "USABLE" and abs(j["k"] - 1) < 1e-9 and j["chi2"] < 1e-9, j["verdict"]
    print(f"T246_SELFTEST nine arms against themselves: {j['verdict']}, k 1, chi2 0", flush=True)
    sw = dict(am)
    sw["task209_WSD"], sw["task205_F204"] = am["task205_F204"], am["task209_WSD"]
    j2 = tier(am, sw, idx, 0.12)
    assert j2["verdict"] == "BIASED", j2["verdict"]
    print(f"T246_SELFTEST WSD and F204 swapped: {j2['verdict']} (k {j2['k']:.2f}, chi2 {j2['chi2']:.1f})", flush=True)
    a, b = new_lists()
    names = [t.name for _, t in a + b]
    assert len(a) == 192 and len(b) == 384 and len(set(names)) == 576 and all(x.startswith(PREFIX) for x in names)
    assert len(PAIRS) == 36
    for (c0, t0), (c1, t1) in zip(t240.carry_chunks(NEW[0]), answer_chunks(NEW[0])):
        assert c1 == [*c0, "--isready-each-game", "1"] and t1.name == PREFIX + t0.name
    for (c0, t0), (c1, t1) in zip(t216.chunk_list(NEW[0], 16, 8), cheap_chunks(NEW[0], 8)):
        assert c1 == [*c0, "--isready-each-game", "1"] and t1.name == PREFIX + t0.name
    pa, ba = t244.arm_boot(t244.answer_scores(), idx)
    t244.check_recorded(pa, ba)
    print("T246_SELFTEST names: 192 answer + 384 cheap chunks, unique; commands = the old ones + the flag; "
          "the old arms' answers are Task 243's", flush=True)
    power()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "xeon":
        preflight()
        import xeon_frame
        a, b = new_lists()
        pre_import(xeon_frame, a, "task246_answers")
        xeon_frame.run_remote(NEW, a, xeon_frame.PARALLEL, "task246_answers")
        xeon_frame.GB_PER_GAME = 0.6   # Task 216: two engines with a 64 MB hash
        pre_import(xeon_frame, b, "task246_lowfi")
        xeon_frame.run_remote(NEW, b, 48, "task246_lowfi")
        print("T246_XEON_DONE", flush=True)
    elif cmd == "decide":
        decide()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
