#!/usr/bin/env python3
"""Task 254: a second cheap depth (L16) on the type-1 dev arms, to see whether two cheap depths find the arms whose
difference from F204 moves with depth (reports/task254_two_depth_dev.md).

Task 250 found L8 biased on one kind of arm: the two bases trained without decided positions looked 2.15x / 1.69x as
far below F204 at 1/8 of the nodes as in the answer frame, while the other arms shrank as on the dev arms (k 0.84).
Here every dev arm of type 1 without carryover (Task 246's nine on the routine sets, Task 250's nine on cf360-362)
plays L16 (1/16 of every budget, 64 MB hash, no carryover) on the same openings as its answer and its L8, locally.

    python t254_two_depth.py preflight   names, counts, the answer and L8 files, no L16 file yet; plays nothing
    python t254_two_depth.py local       the timing chunks, then L16 of the 18 arms on CPUs 4-27 (24 at a time)
    python t254_two_depth.py decide      the primary estimate (the thinned bases' extra stretch f from L8 to L16
                                         against G246's line, differences from the near arms' mean), the flag rule
                                         and the descriptions (run once, after every chunk is there)
    python t254_two_depth.py power       the detection on simulated arms (verdict rates; plays nothing)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t216_lowfi as t216  # noqa: E402
import t240_frame_carryover as t240  # noqa: E402
import t244_lowfi_fresh as t244  # noqa: E402
import t246_more_arms as t246  # noqa: E402
import t250_confirm256 as t250  # noqa: E402

TAG = "task254"
REF = "task205_F204"
DIV = 16
PREFIX, TIME_PREFIX = "t254_", "t254time_"
GROUPS = {
    "g246": dict(arms=list(t246.ARMS), answer=t246.answer_chunks, l8=lambda n: t246.cheap_chunks(n, 8), sets=None,
                 results="task246_results.json"),
    "g250": dict(arms=list(t250.ARMS), answer=t250.answer_chunks, l8=t250.cheap_chunks, sets=t250.SETS,
                 results="task250_results.json"),
}
FAR = list(t250.FAR)          # named in Task 250 before any game: the two bases trained without decided positions
Z_FLAG = 2.5                  # |z| at or above this flags an arm (fixed here, before any L16 game)
BASES = ["task226_base_b4096", "task231_base_s2"]   # G250's other two bases (not thinned), named here: the contrast
# the origin of the differences: the mean of each group's finished near arms (reviewer-stats, 1st round: F204 alone
# puts its own error into every arm's difference); F204 alone is a description
NEAR = {"g246": list(t246.NEAR),
        "g250": [REF, "task226_fin_b4096", "task231_fin_drop2000cp", "task231_fin_s2", "task231_fin_drop2000cp_s2"]}
D2W = "task199_D2w_lazy"      # carries most of G246's sum of squares at L8 (the slope m is mostly "D2w_lazy's")
BOOT = 10000
SEEDS = {"g246": 20541106, "g250": 20541107}   # one seed per group: the groups' draws are independent
DROP_NOTE = 240               # a group losing more than 10% of its openings to SPRT stops is flagged in the report
PARALLEL = int(os.environ.get("T254_LOCAL_PARALLEL", "24"))
TIMING = f"{TAG}_timing.tsv"
N_OPEN = 2400                 # 3 sets x 2 yardsticks x 8 chunks x 50 opening pairs


def l16_chunks(g, name):
    return [([*c, "--isready-each-game", "1"], t.with_name(PREFIX + t.name))
            for c, t in t216.chunk_list(name, std_frame.FV_DEFAULT, DIV, sets=GROUPS[g]["sets"])]


def timing_chunks():
    """F204's first chunk against each yardstick (s280 c00) in the answer frame and in L8, replayed here under the
    same load as L16, for the time ratios (Task 244's way)."""
    out = []
    for kind, cl in (("full", t246.answer_chunks(REF)), ("L8", t246.cheap_chunks(REF, 8))):
        for c, t in cl:
            if "s280_task" in t.name and "_c00_" in t.name:
                out.append((c, t.with_name(TIME_PREFIX + t.name), kind))
    if len(out) != 4:
        raise SystemExit(f"T254: {len(out)} timing chunks, expected 4")
    return out


def expected_names():
    out = {t.name: kind for _, t, kind in timing_chunks()}
    out.update({t.name: f"L{DIV}" for g, G in GROUPS.items() for n in G["arms"] for _, t in l16_chunks(g, n)})
    return out


def preflight():
    _repo, _data, logs, *_ = std_frame.paths()
    if std_frame.FV_DEFAULT != 16 or set(FAR) - set(GROUPS["g250"]["arms"]):
        raise SystemExit("T254: unexpected FV default or FAR arms")
    names = []
    for g, G in GROUPS.items():
        if G["arms"][0] != REF or len(G["arms"]) != 9:
            raise SystemExit(f"T254: {g} does not start with F204 or has not nine arms")
        for n in G["arms"]:
            a, c8, c16 = G["answer"](n), G["l8"](n), l16_chunks(g, n)
            if not (len(a) == len(c8) == len(c16) == 48):
                raise SystemExit(f"T254: {g} {n} has {len(a)} / {len(c8)} / {len(c16)} chunks, expected 48 each")
            missing = [t.name for _, t in a + c8 if not t106.complete(t)]
            if missing:
                raise SystemExit(f"T254: {g} {n} lacks recorded games, e.g. {missing[:2]}")
            for (ca, _), (c1, t1) in zip(a, c16):   # the same seed (openings) and yardstick, chunk by chunk
                if any(str(ca[ca.index(k) + 1]) != str(c1[c1.index(k) + 1]) for k in ("--seed", "--b-bin", "--b-eval")):
                    raise SystemExit(f"T254: {t1.name} is not on its answer chunk's seed and yardstick")
                nodes = (c1[c1.index("--a-nodes") + 1], c1[c1.index("--b-nodes") + 1])
                want = (std_frame.NODES // DIV, int(ca[ca.index("--b-nodes") + 1]) // DIV)
                if tuple(int(v) for v in nodes) != want or c1[-2:] != ["--isready-each-game", "1"]:
                    raise SystemExit(f"T254: {t1.name} plays {nodes}, expected {want} with --isready-each-game 1")
            names += [t.name for _, t in c16]
    tn = [t.name for _, t, _ in timing_chunks()]
    if len(set(names)) != 864 or len(set(names + tn)) != 868 or not all(x.startswith(PREFIX) for x in names):
        raise SystemExit("T254: L16 chunk names are not 864 unique t254_ names")
    there = [x for x in names + tn if (logs / x).exists() or (logs / x).with_suffix(".tsv.part").exists()]
    print(f"T254_PREFLIGHT ok groups={list(GROUPS)} arms=18 l16_chunks=864 games=86400 timing_chunks=4 "
          f"nodes={std_frame.NODES // DIV} anchors={ {a: v // DIV for a, v in std_frame.ANCHORS_TASK203.items()} } "
          f"already_there={len(there)} parallel={PARALLEL}", flush=True)


def play_local():
    """Task 244's local player (reviewed there): CPUs 4-27, nice 19, a .part file renamed on success, the time
    written and fsynced first; finished TSVs are skipped, so a rerun resumes."""
    repo, _data, logs, *_ = std_frame.paths()
    binbo = repo / "target/release/binbo-shogi"
    failed = []

    def one(item):
        cmd, tsv, kind = item
        if t106.complete(tsv):
            return
        part = tsv.with_suffix(".tsv.part")
        t0 = time.time()
        with open(part, "w", encoding="utf-8") as fh:
            rc = subprocess.run(["nice", "-n", "19", "taskset", "-c", "4-27", str(binbo), *map(str, cmd)],
                                cwd=repo, stdout=fh, stderr=subprocess.STDOUT).returncode
        t1 = time.time()
        if rc == 0 and "status=ok" in part.read_text(encoding="utf-8"):
            with open(logs / TIMING, "a", encoding="utf-8") as fh:
                fh.write(f"{tsv.name}\t{kind}\t{t0:.1f}\t{t1:.1f}\n")
                fh.flush()
                os.fsync(fh.fileno())
            part.rename(tsv)
            print(f"T254_LOCAL {tsv.name} {time.strftime('%H:%M:%S')}", flush=True)
        else:
            failed.append(tsv.name)
            print(f"T254_LOCAL_FAIL rc={rc} {tsv.name}", flush=True)

    items = [(c, t, kind) for c, t, kind in timing_chunks()]   # the long ones first, under the full load
    items += [(c, t, f"L{DIV}") for g, G in GROUPS.items() for n in G["arms"] for c, t in l16_chunks(g, n)]
    if len({t.name for _, t, _ in items}) != 868:
        raise SystemExit("T254: chunk names are not unique")
    print(f"T254_LOCAL_START chunks={len(items)} parallel={PARALLEL} binbo={t244_sha(binbo)}", flush=True)
    with ThreadPoolExecutor(PARALLEL) as ex:
        list(ex.map(one, items))
    if failed:
        raise SystemExit(f"T254_LOCAL_FAILED {len(failed)} chunks, e.g. {failed[:3]}")
    print("T254_LOCAL_DONE", flush=True)


def t244_sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def seconds_per_game():
    """Per-game seconds by kind and yardstick, from the last line of each name in this task's timing log."""
    _repo, _data, logs, *_ = std_frame.paths()
    want, last = expected_names(), {}
    for line in open(logs / TIMING, encoding="utf-8"):
        name, kind, t0, t1 = line.rstrip("\n").split("\t")
        if want.get(name) != kind:
            raise SystemExit(f"T254_TIMING_BAD {name} ({kind})")
        last[name] = (kind, float(t1) - float(t0))
    gone = sorted(set(want) - set(last))
    if gone:
        raise SystemExit(f"T254_TIMING_MISSING {len(gone)} chunks, e.g. {gone[:2]}")
    acc = {}
    for name, (kind, sec) in last.items():
        acc.setdefault((kind, "tanuki" if "_tanuki" in name else "aoba"), []).append(sec / std_frame.CHUNK)
    return {f"{k}_{a}": float(np.mean(v)) for (k, a), v in acc.items()}


def group_levels(g, logs):
    """Each arm's Elo against the yardsticks (point, draws) at the answer, L8 and L16, on the openings every level and
    arm has (a pair the harness's SPRT dropped is dropped everywhere), with one draw matrix for all levels."""
    G = GROUPS[g]
    arms = G["arms"]
    am = {n: t240.pair_scores(G["answer"](n)) for n in arms}
    rec = json.loads((logs / G["results"]).read_text(encoding="utf-8"))["arms"]
    off = {n: float(t240.elo(am[n].mean())) - rec[n]["elo"] for n in arms}
    if max(abs(v) for v in off.values()) > 0.05:
        raise SystemExit(f"T254: {g} answers do not give the recorded Elo: {off}")
    c8 = {n: t246.padded_scores(G["l8"](n)) for n in arms}
    c16 = {n: t246.padded_scores(l16_chunks(g, n)) for n in arms}
    for name, d in (("answer", am), ("L8", c8), ("L16", c16)):
        if any(len(v) != N_OPEN for v in d.values()):
            raise SystemExit(f"T254: {g} {name} has {sorted({len(v) for v in d.values()})} openings")
    keep = np.all([np.isfinite(v) for d in (am, c8, c16) for v in d.values()], axis=0)
    m = int(keep.sum())
    idx = np.random.default_rng(SEEDS[g]).integers(0, m, size=(BOOT, m))
    return {name: t244.arm_boot({n: v[keep] for n, v in d.items()}, idx)
            for name, d in (("answer", am), ("L8", c8), ("L16", c16))}, N_OPEN - m


def rel(levels, origin):
    """Differences (point, draws) from the mean of the `origin` arms, level by level."""
    out = {}
    for name, (p, b) in levels.items():
        op, ob = np.mean([p[o] for o in origin]), np.mean([b[o] for o in origin], axis=0)
        out[name] = ({n: p[n] - op for n in p}, {n: b[n] - ob for n in b})
    return out


def line_m(lv246, fit):
    """The slope m of y16 = m * y8 (through the origin) over the `fit` arms of G246, point and draws."""
    (y8p, y8b), (y16p, y16b) = lv246["L8"], lv246["L16"]
    x, y = np.array([y8p[n] for n in fit]), np.array([y16p[n] for n in fit])
    xb, yb = np.array([y8b[n] for n in fit]), np.array([y16b[n] for n in fit])
    return float((x * y).sum() / (x * x).sum()), (xb * yb).sum(0) / (xb * xb).sum(0)


def stretch(lv246, lv250, fit):
    """f = (the FAR arms' mean y16 / y8) / m: how much more the two thinned bases (named in Task 250) moved from L8 to
    L16 than G246's line (G250's draws paired with G246's independent draws of m). SEES_KIND if f's 95% CI excludes
    1, else UNCLEAR (neither "seen" nor "not seen"). The same for BASES, and f_FAR - f_BASES, are descriptions."""
    m, mb = line_m(lv246, fit)
    (y8p, y8b), (y16p, y16b) = lv250["L8"], lv250["L16"]
    out = dict(m=m, m_ci=t240.ci(mb))
    fbs = {}
    for key, arms in (("far", FAR), ("bases", BASES)):
        rho = np.mean([y16p[n] / y8p[n] for n in arms])
        rhob = np.mean([y16b[n] / y8b[n] for n in arms], axis=0)
        f, fbs[key] = float(rho / m), rhob / mb
        lo, hi = t240.ci(fbs[key])
        out[key] = dict(f=f, ci=[lo, hi], sd=float(np.std(fbs[key])), ratio=float(rho),
                        verdict="SEES_KIND" if lo > 1 or hi < 1 else "UNCLEAR",
                        per_arm={n: float(y16p[n] / y8p[n]) for n in arms})
    out["far_minus_bases"] = dict(diff=out["far"]["f"] - out["bases"]["f"], ci=t240.ci(fbs["far"] - fbs["bases"]))
    out["verdict"] = out["far"]["verdict"]
    return out


def detect(lv246, lv250, fit, skip=()):
    """The flag rule (a description; the shape of the next task's rule): every arm's residual y16 - m * y8 over its
    bootstrap SD (G250's arms pair G250's draws with G246's draws of m); |z| >= Z_FLAG flags it. On G250's arms:
    DETECTS if both FAR arms are flagged and at most one other; NOISY if both FAR arms and two or more others; PARTIAL
    if one FAR arm; MISSES if none."""
    m, mb = line_m(lv246, fit)
    arms = {}
    for g, lv in (("g246", lv246), ("g250", lv250)):
        for n in GROUPS[g]["arms"]:
            if n in skip:
                continue
            r = lv["L16"][0][n] - m * lv["L8"][0][n]
            sd = float(np.std(lv["L16"][1][n] - mb * lv["L8"][1][n]))
            z = r / sd if sd > 0 else 0.0
            arms[f"{g} {n}"] = dict(resid=float(r), sd=sd, z=float(z), flag=bool(abs(z) >= Z_FLAG), in_fit=n in fit
                                    and g == "g246")
    far = sum(arms[f"g250 {n}"]["flag"] for n in FAR)
    others = [k for k in arms if k.startswith("g250 ") and k[5:] not in FAR]
    other = sum(arms[k]["flag"] for k in others)
    verdict = ("DETECTS" if other <= 1 else "NOISY") if far == 2 else "PARTIAL" if far == 1 else "MISSES"
    return dict(m=m, m_ci=t240.ci(mb), arms=arms, far_flagged=int(far), other_flagged=int(other),
                others=len(others), verdict=verdict)


def variants():
    """The primary (origin: the near arms' mean, m over all nine G246 arms) and two descriptions."""
    g246 = GROUPS["g246"]["arms"]
    return {"near": dict(origin=NEAR, fit=list(g246), skip=()),
            "near_without_D2w": dict(origin=NEAR, fit=[n for n in g246 if n != D2W], skip=()),
            "F204": dict(origin={g: [REF] for g in GROUPS}, fit=[n for n in g246 if n != REF], skip=(REF,))}


def describe(levels):
    """Per group: each arm at the three levels (differences from F204 and from the near arms' mean); k (slope of a
    cheap level on the answer over the nine arms) and the residual chi-square around it, on the arms' own Elo and SDs
    as in Task 244 / 246 / 250; the ratio to the answer for arms beyond 20 Elo from F204; the two-depth extrapolation
    y8 + 3 (y8 - y16) (a straight line in log2 nodes, no fitted constant) against the answer, from F204."""
    out = {}
    for g, lev in levels.items():
        arms = GROUPS[g]["arms"]
        x, xb = np.array([lev["answer"][0][n] for n in arms]), np.array([lev["answer"][1][n] for n in arms])
        o = dict(arms={}, k={})
        for name in ("L8", "L16"):
            y, yb = np.array([lev[name][0][n] for n in arms]), np.array([lev[name][1][n] for n in arms])
            sa, sc = np.std(xb, axis=1), np.std(yb, axis=1)
            k = float(t244.slope(x, y))
            r = (y - y.mean()) - k * (x - x.mean())
            v = sc ** 2 + k ** 2 * sa ** 2
            o["k"][name] = dict(k=k, k_ci=t240.ci(t244.slope(xb, yb)), chi2=float((r ** 2 / v).sum()),
                                residual_z=dict(zip(arms, (r / np.sqrt(v)).tolist())))
        lf, ln = rel(lev, [REF]), rel(lev, NEAR[g])
        for n in arms:
            row = {name: dict(elo=float(lev[name][0][n]), diff=float(lf[name][0][n]), ci=t240.ci(lf[name][1][n]),
                              diff_near=float(ln[name][0][n]), ci_near=t240.ci(ln[name][1][n]))
                   for name in ("answer", "L8", "L16")}
            a = row["answer"]["diff"]
            if abs(a) > 20:
                row["ratio_to_answer"] = {name: row[name]["diff"] / a for name in ("L8", "L16")}
            e, eb = (lf["L8"][0][n] + 3 * (lf["L8"][0][n] - lf["L16"][0][n]),
                     lf["L8"][1][n] + 3 * (lf["L8"][1][n] - lf["L16"][1][n]))
            row["extrapolated"] = dict(diff=float(e), ci=t240.ci(eb), minus_answer=float(e - a),
                                       z=float((e - a) / np.std(eb - lf["answer"][1][n])) if n != REF else 0.0)
            o["arms"][n] = row
        out[g] = o
    return out


def raw_scores(g):
    """Descriptive: each arm's mean score against each yardstick at each level (a shallow level lifts the candidate's
    score; near the ceiling differences shrink)."""
    G, out = GROUPS[g], {}
    for n in G["arms"]:
        for level, cl in (("answer", G["answer"](n)), ("L8", G["l8"](n)), ("L16", l16_chunks(g, n))):
            acc = {}
            for _, t in cl:
                acc.setdefault("tanuki" if "_tanuki" in t.name else "aoba", []).extend(
                    r["score"] for r in t106.load_yane_tsv(t))
            out.setdefault(n, {})[level] = {a: float(np.mean(v)) for a, v in acc.items()}
    return out


def analyse(levels):
    out = {}
    for key, v in variants().items():
        lv = {g: rel(levels[g], v["origin"][g]) for g in GROUPS}
        out[key] = dict(stretch=stretch(lv["g246"], lv["g250"], v["fit"]),
                        detect=detect(lv["g246"], lv["g250"], v["fit"], v["skip"]))
        x2 = {n: lv["g246"]["L8"][0][n] ** 2 for n in v["fit"]}
        out[key]["m_weight"] = {n: x / sum(x2.values()) for n, x in x2.items()}
    return out


def decide():
    """Run once, after all 868 chunks are there (no TSV of this task is read before)."""
    repo, _data, logs, *_ = std_frame.paths()
    missing = [n for n in expected_names() if not t106.complete(logs / n)]
    if missing:
        raise SystemExit(f"T254_INCOMPLETE {len(missing)} chunks, e.g. {missing[:2]}")
    levels, dropped = {}, {}
    for g in GROUPS:
        levels[g], dropped[g] = group_levels(g, logs)
        print(f"T254_GROUP {g} openings dropped (SPRT stops, from every arm and level) = {dropped[g]}"
              + (" (MORE THAN 10%)" if dropped[g] > DROP_NOTE else ""), flush=True)
    an = analyse(levels)
    desc = describe(levels)
    sec = seconds_per_game()
    full = (sec["full_tanuki"] + sec["full_aoba"]) / 2
    times = {k: (sec[f"{k}_tanuki"] + sec[f"{k}_aoba"]) / 2 / full for k in ("L8", f"L{DIV}")}
    res = dict(primary="near", variants=an, describe=desc, raw_scores={g: raw_scores(g) for g in GROUPS},
               dropped_openings=dropped, seconds_per_game=sec, time_ratio=times,
               time_ratio_l8_plus_l16=times["L8"] + times[f"L{DIV}"], z_flag=Z_FLAG, far=FAR, bases=BASES, near=NEAR,
               binbo_sha=t244_sha(repo / "target/release/binbo-shogi"))
    (logs / f"{TAG}_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for g in GROUPS:
        for n, r in desc[g]["arms"].items():
            print(f"T254_ARM {g} {n} answer={r['answer']['diff']:+.1f} L8={r['L8']['diff']:+.1f} "
                  f"L16={r['L16']['diff']:+.1f} (from F204) extrap={r['extrapolated']['diff']:+.1f}", flush=True)
        print(f"T254_K {g} " + " ".join(f"{k}: k={v['k']:.2f} {[round(x, 2) for x in v['k_ci']]} chi2={v['chi2']:.1f}"
                                         for k, v in desc[g]["k"].items()), flush=True)
    print(f"T254_TIME seconds/game {sec}; ratio to the answer frame L8={times['L8']:.3f} "
          f"L{DIV}={times[f'L{DIV}']:.3f}", flush=True)
    for key, a in an.items():
        st, d = a["stretch"], a["detect"]
        print(f"T254_STRETCH [{key}] m={st['m']:.3f} {[round(x, 3) for x in st['m_ci']]} "
              + " ".join(f"{k}: f={st[k]['f']:.3f} {[round(x, 3) for x in st[k]['ci']]} {st[k]['verdict']}"
                         for k in ("far", "bases"))
              + f" far-bases {st['far_minus_bases']['diff']:+.3f} {[round(x, 3) for x in st['far_minus_bases']['ci']]}"
              + f" D2w_lazy weight {a['m_weight'].get(D2W, 0):.2f}", flush=True)
        print(f"T254_FLAGS [{key}] {d['verdict']} far {d['far_flagged']}/2 others {d['other_flagged']}/{d['others']} "
              + " ".join(f"{k.split()[1]}({k.split()[0]})={v['z']:+.2f}{'*' if v['flag'] else ''}"
                         for k, v in d["arms"].items()), flush=True)
    print(f"T254_VERDICT {an['near']['stretch']['verdict']} (primary: f of the two thinned bases from L8 to L16, "
          f"origin the near arms' mean)", flush=True)


def power(sims=4000, draws=400, seed=17):
    """Rates of `stretch` / `detect` on simulated arms, for the primary (origin: the near arms' mean) and the F204
    origin. Truth at L8: the recorded L8 differences (Task 246 / 250) from that origin. Truth at L16: m0 * L8 for every
    arm, times f_far for FAR and f_bases for BASES. Noise: the covariance over arms of the recorded L8 bootstrap draws
    of those differences (arms share openings and the origin's error: gpt-6.1-sol and reviewer-stats, 1st round), times
    1.0 at L8 and `inflate` at L16; the point and each draw are drawn from it. The two levels are independent (the
    recorded answer and L8 correlate -0.03..0.03 per arm)."""
    _repo, _data, logs, *_ = std_frame.paths()
    rng = np.random.default_rng(seed)
    m0 = 0.88 ** (1 / 3)   # the dev arms' L8 / answer per halving (Task 250: k 0.84-0.89 over three halvings)
    out = {}
    for key in ("near", "F204"):
        v = variants()[key]
        base = {g: group_levels_l8_only(g, logs, v["origin"][g], v["skip"]) for g in GROUPS}
        for inflate in (1.0, 1.3):
            for f_far, f_bases in ((1.0, 1.0), (1.15, 1.0), (1.29, 1.0), (1.29, 1.29)):
                tally, fs = {"far": {}, "bases": {}, "flag_rule": {}}, []
                for _ in range(sims):
                    lvs = {}
                    for g in GROUPS:
                        y8, cov, arms = base[g]
                        w, vec = np.linalg.eigh(cov)   # the near origin makes the covariance singular (rank 8)
                        chol = vec * np.sqrt(np.clip(w, 0, None))
                        mult = np.array([f_far if n in FAR else f_bases if n in BASES else 1.0 for n in arms])
                        lev = {}
                        for name, fac in (("L8", 1.0), ("L16", inflate)):
                            truth = np.array([y8[n] for n in arms]) * (1.0 if name == "L8" else m0 * mult)
                            pt = truth + fac * chol @ rng.standard_normal(len(arms))
                            dr = pt[:, None] + fac * chol @ rng.standard_normal((len(arms), draws))
                            pd, dd = dict(zip(arms, pt)), dict(zip(arms, dr))
                            for n in v["skip"]:
                                pd[n], dd[n] = 0.0, np.zeros(draws)
                            lev[name] = (pd, dd)
                        lvs[g] = lev
                    st = stretch(lvs["g246"], lvs["g250"], v["fit"])
                    fs.append(st["far"]["f"])
                    for k2, verdict in (("far", st["far"]["verdict"]), ("bases", st["bases"]["verdict"]),
                                        ("flag_rule", detect(lvs["g246"], lvs["g250"], v["fit"], v["skip"])["verdict"])):
                        tally[k2][verdict] = tally[k2].get(verdict, 0) + 1
                name = f"{key} inflate={inflate} f_far={f_far} f_bases={f_bases}"
                out[name] = {k2: {k: round(c / sims, 3) for k, c in sorted(t.items())} for k2, t in tally.items()}
                out[name]["f_far_mean_sd"] = [round(float(np.mean(fs)), 3), round(float(np.std(fs)), 3)]
                print(f"T254_POWER {name} {out[name]}", flush=True)
    (logs / f"{TAG}_power.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def group_levels_l8_only(g, logs, origin, skip):
    """The recorded L8 differences of a group's arms from `origin` (all arms but `skip`) and the covariance of their
    bootstrap draws (for `power` only)."""
    G = GROUPS[g]
    c8 = {n: t246.padded_scores(G["l8"](n)) for n in G["arms"]}
    keep = np.all([np.isfinite(v) for v in c8.values()], axis=0)
    idx = np.random.default_rng(SEEDS[g]).integers(0, int(keep.sum()), size=(2000, int(keep.sum())))
    lv = rel({"L8": t244.arm_boot({n: v[keep] for n, v in c8.items()}, idx)}, origin)["L8"]
    arms = [n for n in G["arms"] if n not in skip]
    return {n: lv[0][n] for n in arms}, np.cov(np.array([lv[1][n] for n in arms])), arms


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "preflight":
        preflight()
    elif cmd == "local":
        preflight()
        play_local()
    elif cmd == "decide":
        decide()
    elif cmd == "power":
        power()
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
