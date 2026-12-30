#!/usr/bin/env python3
"""Task 216: compare the cheap judgment (nodes / DIV) with the full one on every model that has both
(reports/task216_fast_judge.md). Also simulates a sequential test on both records (descriptive).

    python t216_analyze.py [--div 8] [--ref task205_F204] [--out logs/task216_results.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t216_lowfi  # noqa: E402
from t103_absolute import elo_from_score, paired_series_delta  # noqa: E402

LN10 = np.log(10.0)


def load(logs, name, fv, div):
    """Per-pair scores (mean of the two colours) and per-game seconds, pooled over sets and anchors in the
    std_frame order; per-anchor slices too. div=1 is the full judgment."""
    pairs, secs, per_anchor = [], [], {}
    for set_name, seeds in std_frame.SEED_SETS.items():
        for anchor, nodes in std_frame.ANCHORS_TASK203.items():
            prefix = set_name if div == 1 else f"L{div}{set_name}"
            tsvs = std_frame.tsv_names(logs, name, anchor, fv, seeds, prefix, nodes // div)
            if not all(t106.complete(t) for t in tsvs):
                return None
            rows, bad = t106.combine(tsvs, std_frame.CHUNK)
            if bad:
                raise RuntimeError(f"{name} div={div}: {bad[:3]}")
            p = np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)
            pairs.append(p)
            per_anchor.setdefault(anchor, []).append(p)
            secs.append(np.array([float(r.get("elapsed_ms", 0.0)) for r in rows]) / 1000.0)
    return (np.concatenate(pairs), np.concatenate(secs),
            {a: np.concatenate(v) for a, v in per_anchor.items()})


def elo_delta(pa, pb):
    """Point Elo difference and its delta-method standard error (paired on the same openings)."""
    sa, sb = pa.mean(), pb.mean()
    point = elo_from_score(sa) - elo_from_score(sb)
    ga = 400.0 / (LN10 * sa * (1 - sa))
    gb = 400.0 / (LN10 * sb * (1 - sb))
    var = np.var(ga * pa - gb * pb, ddof=1) / len(pa)
    return float(point), float(np.sqrt(var))


def sprt(d, s_ref, elo0, elo1, rng, perms=200, alpha=0.05, beta=0.05):
    """GSPRT (normal approximation) on paired score differences d in random orders; returns mean pairs used,
    and the share of runs that accepted H1, accepted H0, or ran out of pairs."""
    k = LN10 * s_ref * (1 - s_ref) / 400.0
    mu0, mu1 = elo0 * k, elo1 * k
    upper, lower = np.log((1 - beta) / alpha), np.log(beta / (1 - alpha))
    used, h1, h0 = [], 0, 0
    for _ in range(perms):
        x = d[rng.permutation(len(d))]
        csum, csq = np.cumsum(x), np.cumsum(x * x)
        n = np.arange(1, len(x) + 1)
        var = np.maximum((csq - csum ** 2 / n) / np.maximum(n - 1, 1), 1e-6)
        llr = (mu1 - mu0) / var * (csum - n * (mu0 + mu1) / 2)
        llr[:100] = 0.0   # no decision before 100 pairs (the variance estimate needs a few)
        hit = np.nonzero((llr >= upper) | (llr <= lower))[0]
        if len(hit):
            i = hit[0]
            used.append(i + 1)
            h1 += llr[i] >= upper
            h0 += llr[i] <= lower
        else:
            used.append(len(x))
    return {"mean_pairs": float(np.mean(used)), "accept_h1": h1 / perms, "accept_h0": h0 / perms,
            "undecided": 1 - (h1 + h0) / perms}


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--div", type=int, default=8)
    ap.add_argument("--ref", default="task205_F204")
    ap.add_argument("--full-sec-per-game", type=float, default=None,
                    help="Xeon wall seconds per game of the full judgment (job wall time / games)")
    ap.add_argument("--low-sec-per-game", type=float, default=None,
                    help="Xeon wall seconds per game of the cheap judgment (job wall time / games)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    _repo, _data, logs, *_ = std_frame.paths()
    models = t216_lowfi.full_models(logs)
    data = {}
    for stem, (name, fv) in models.items():
        full, low = load(logs, name, fv, 1), load(logs, name, fv, args.div)
        if full is not None and low is not None:
            data[stem] = (full, low)
    ref_full, ref_low = data[args.ref]
    rows = []
    for stem, (full, low) in data.items():
        if stem == args.ref:
            continue
        ef, sf = elo_delta(full[0], ref_full[0])
        el, sl = elo_delta(low[0], ref_low[0])
        rows.append(dict(model=stem, full=ef, full_se=sf, low=el, low_se=sl,
                         full_score=float(full[0].mean()), low_score=float(low[0].mean()),
                         full_ci=paired_series_delta(list({"score": v} for v in np.repeat(full[0], 2)),
                                                     list({"score": v} for v in np.repeat(ref_full[0], 2)),
                                                     stem)["ci95"],
                         low_ci=paired_series_delta(list({"score": v} for v in np.repeat(low[0], 2)),
                                                    list({"score": v} for v in np.repeat(ref_low[0], 2)),
                                                    stem)["ci95"]))
    f = np.array([r["full"] for r in rows])
    lo = np.array([r["low"] for r in rows])
    fse = np.array([r["full_se"] for r in rows])
    lse = np.array([r["low_se"] for r in rows])
    near = np.array([-25 <= r["full"] <= 10 for r in rows])
    k_all = float(np.polyfit(f, lo, 1)[0])
    mid = np.abs(f) < 100
    k_mid = float(np.polyfit(f[mid], lo[mid], 1)[0])
    resid = lo / k_all - f
    dis2 = float(np.var(resid, ddof=1) - np.mean(lse ** 2 / k_all ** 2 + fse ** 2))
    # resolution per pair: (k / per-pair SD of the low estimate)^2 vs (1 / per-pair SD of the full estimate)^2
    n_pairs = len(ref_full[0])
    sd_full = fse * np.sqrt(n_pairs)
    sd_low = lse * np.sqrt(n_pairs)
    full_sec = args.full_sec_per_game or float(np.mean([d[0][1].mean() for d in data.values()]))
    low_sec = args.low_sec_per_game or float(np.mean([d[1][1].mean() for d in data.values()]))
    info_full = np.mean(1 / sd_full ** 2) / full_sec
    info_low = np.mean(k_all ** 2 / sd_low ** 2) / low_sec
    out = {
        "div": args.div, "ref": args.ref, "n_models": len(rows),
        "k_all": k_all, "k_mid(|full|<100)": k_mid,
        "spearman_all": spearman(f, lo), "spearman_near": spearman(f[near], lo[near]), "n_near": int(near.sum()),
        "pearson_all": float(np.corrcoef(f, lo)[0, 1]),
        "disagreement_sd_full_elo": float(np.sqrt(max(dis2, 0.0))), "disagreement_var_raw": dis2,
        "sec_per_game": {"full": full_sec, "low": low_sec},
        "efficiency": float(info_low / info_full),
        "rows": sorted(rows, key=lambda r: r["full"]),
    }
    ok = {"k>=0.5": k_all >= 0.5, "rho>=0.9": out["spearman_all"] >= 0.9,
          "disagreement<=8": out["disagreement_sd_full_elo"] <= 8, "efficiency>=3": out["efficiency"] >= 3}
    out["checks"] = ok
    out["verdict"] = "USABLE_FOR_SCREENING" if all(ok.values()) else \
        "NOT_USABLE (" + ", ".join(k for k, v in ok.items() if not v) + ")"
    # per anchor: information per game-second (descriptive)
    per = {}
    for anchor in std_frame.ANCHORS_TASK203:
        for tag, idx in (("full", 0), ("low", 1)):
            sds, secs = [], []
            for stem, d in data.items():
                if stem == args.ref:
                    continue
                pa, pr = d[idx][2][anchor], data[args.ref][idx][2][anchor]
                _e, se = elo_delta(pa, pr)
                sds.append(se * np.sqrt(len(pa)))
            per[f"{anchor}_{tag}_pair_sd"] = float(np.mean(sds))
    out["per_anchor"] = per
    # sequential test on both records (descriptive)
    rng = np.random.default_rng(20261029)
    seq = {}
    for r in out["rows"]:
        full, low = data[r["model"]]
        d_full = full[0] - ref_full[0]
        d_low = low[0] - ref_low[0]
        seq[r["model"]] = {
            "full": sprt(d_full, ref_full[0].mean(), 0.0, 10.0, rng),
            "low": sprt(d_low, ref_low[0].mean(), 0.0, 10.0 * k_all, rng),
            "full_minus": sprt(-d_full, ref_full[0].mean(), 0.0, 10.0, rng),
        }
    out["sprt"] = seq
    # Codex r9 checks (added before the cheap games finished, reports/task216_fast_judge.md): descriptive
    fl = {r["model"]: r["full"] for r in out["rows"]}
    lw = {r["model"]: r["low"] / k_all for r in out["rows"]}
    names = list(fl)
    agree = [np.sign(lw[a] - lw[b]) == np.sign(fl[a] - fl[b])
             for i, a in enumerate(names) for b in names[i + 1:] if abs(fl[a] - fl[b]) >= 20]
    near_names = [n for n in names if -25 <= fl[n] <= 10]
    rmse_near = float(np.sqrt(np.mean([(lw[n] - fl[n]) ** 2 for n in near_names])))
    screen = {}
    for r in out["rows"]:
        low = data[r["model"]][1][0]
        d_low = low[:800] - ref_low[0][:800]   # the first 1,600 games (set s280, both anchors) as the screen budget
        screen[r["model"]] = sprt(d_low, ref_low[0].mean(), -20.0 * k_all, 0.0, rng, alpha=0.10, beta=0.05)
    kept = [1 - screen[n]["accept_h0"] for n in names if fl[n] >= -10]
    dropped = [screen[n]["accept_h0"] for n in names if fl[n] <= -30]
    out["codex_r9"] = {
        "order_accuracy_ge20": float(np.mean(agree)), "n_pairs_ge20": len(agree),
        "rmse_near_full_elo": rmse_near,
        "keep_rate_full_ge_minus10": float(np.mean(kept)) if kept else None,
        "drop_rate_full_le_minus30": float(np.mean(dropped)) if dropped else None,
        "screen_mean_pairs": float(np.mean([s["mean_pairs"] for s in screen.values()])),
        "pass": {"order>=0.8": float(np.mean(agree)) >= 0.8, "rho_near>=0.6": out["spearman_near"] >= 0.6,
                 "rmse_near<=10": rmse_near <= 10,
                 "keep>=0.9": (float(np.mean(kept)) >= 0.9) if kept else False},
        "screen": screen,
    }
    print(f"T216_CODEX order={out['codex_r9']['order_accuracy_ge20']:.2f} rmse_near={rmse_near:.1f} "
          f"keep={out['codex_r9']['keep_rate_full_ge_minus10']} drop={out['codex_r9']['drop_rate_full_le_minus30']} "
          f"pairs={out['codex_r9']['screen_mean_pairs']:.0f} pass={out['codex_r9']['pass']}", flush=True)
    text = json.dumps(out, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(f"T216_VERDICT {out['verdict']} k={k_all:.2f} k_mid={k_mid:.2f} rho={out['spearman_all']:.3f} "
          f"rho_near={out['spearman_near']:.3f} dis={out['disagreement_sd_full_elo']:.1f} "
          f"eff={out['efficiency']:.2f}", flush=True)
    for r in out["rows"]:
        s = seq[r["model"]]
        print(f"  {r['model']:20s} full {r['full']:+7.1f}±{1.96 * r['full_se']:4.1f}  low {r['low']:+7.1f}"
              f"±{1.96 * r['low_se']:4.1f}  sprt_full {s['full']['mean_pairs']:6.0f} H1 {s['full']['accept_h1']:.2f}"
              f" H0 {s['full']['accept_h0']:.2f} | low {s['low']['mean_pairs']:6.0f} H1 {s['low']['accept_h1']:.2f}",
              flush=True)


if __name__ == "__main__":
    main()
