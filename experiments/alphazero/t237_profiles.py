#!/usr/bin/env python3
"""Task 237 (measurement): where each pruning / reduction rule fires, by remaining depth, at five node budgets
(reports/task237_rule_profiles.md). Reads work/task237/stats/n<nodes>_s<start>.jsonl (one JSON line per worker, from
the instrumented build of make_instrument_source.py, not in the public repository) and prints, per rule:
  - fires per non-check node (NODE) at each budget;
  - overlap O = sum_d min(p_shallow(d), p_deep(d)) of the rule's firing distribution over remaining depth, against the
    deepest budget (6.4M);
  - coverage C = share of the deep budget's firings at remaining depths the shallow budget visits (depths holding 99%
    of the shallow budget's NODE count);
  - local rate similarity: median |log2(rate_shallow(d) / rate_deep(d))| over depths with >= 1,000 firings in both,
    where rate = fires / NODE at that depth.

    python t237_profiles.py [--json OUT]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

W = Path.home() / "binbo-shogi-data/work/task237"
BUDGETS = (12500, 100000, 400000, 1600000, 6400000)
GROUPS = {"FV (cp margins)": ["RAZOR", "RFP", "NMP_TRY", "PROBCUT", "CFUT", "QFUT"],
          "LMRLOG (LMR)": ["LMR"], "LMPB (LMP)": ["LMP"], "TTPV (LMR at ttPv)": ["LMR_TTPV"]}


def load():
    out = {}
    for n in BUDGETS:
        files = sorted(f for f in W.glob(f"stats/n{n}_s*.jsonl") if not f.name.endswith(".moves.jsonl"))
        if len(files) != 4:
            raise SystemExit(f"n={n}: {len(files)} stats files")
        tot = None
        for f in files:
            lines = f.read_text(encoding="utf-8").splitlines()
            if len(lines) != 1:
                raise SystemExit(f"{f.name}: {len(lines)} lines")
            r = {k: np.array(v, dtype=float) for k, v in json.loads(lines[0]).items()}
            tot = r if tot is None else {k: tot[k] + r[k] for k in tot}
        out[n] = tot
    return out


def metrics(st, names, n, deep):
    f_s = sum(st[n][k] for k in names)
    f_d = sum(st[deep][k] for k in names)
    if f_s.sum() == 0 or f_d.sum() == 0:
        return None
    p_s, p_d = f_s / f_s.sum(), f_d / f_d.sum()
    node = st[n]["NODE"]
    cum = np.cumsum(node) / node.sum()
    dmax = int(np.searchsorted(cum, 0.99))
    ok = (f_s >= 1000) & (f_d >= 1000)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.abs(np.log2((f_s / st[n]["NODE"]) / (f_d / st[deep]["NODE"])))[ok]
    return dict(per_node=float(f_s.sum() / node.sum()), overlap=float(np.minimum(p_s, p_d).sum()),
                coverage=float(p_d[:dmax + 1].sum()), dmax=dmax,
                rate_logratio=float(np.median(lr)) if len(lr) else None,
                mean_depth=float((p_s * np.arange(64)).sum()), mean_depth_deep=float((p_d * np.arange(64)).sum()))


def main():
    st = load()
    deep = max(BUDGETS)
    rules = [k for k in st[deep] if k not in ("NODE", "LMR_RED")]
    res = {}
    for label, names in [(r, [r]) for r in rules] + list(GROUPS.items()):
        res[label] = {n: metrics(st, names, n, deep) for n in BUDGETS}
    nd = {n: st[n]["NODE"] for n in BUDGETS}
    print("budget  NODE  mean_rem_depth  99%_depth")
    for n in BUDGETS:
        p = nd[n] / nd[n].sum()
        print(f"{n:>8} {nd[n].sum():12.0f} {float((p * np.arange(64)).sum()):6.2f} "
              f"{int(np.searchsorted(np.cumsum(p), 0.99)):4d}")
    print("\nrule / group: per non-check node at 12.5k / 100k / 400k / 1.6M / 6.4M; overlap and coverage vs 6.4M "
          "at 12.5k / 100k / 400k; median |log2 rate ratio| at 12.5k / 100k / 400k")
    for label, m in res.items():
        pn = " ".join(f"{m[n]['per_node']:.3f}" if m[n] else "  -  " for n in BUDGETS)
        oc = " ".join(f"{m[n]['overlap']:.2f}/{m[n]['coverage']:.2f}" if m[n] else "-" for n in BUDGETS[:3])
        lr = " ".join(f"{m[n]['rate_logratio']:.2f}" if m[n] and m[n]['rate_logratio'] is not None else "-"
                      for n in BUDGETS[:3])
        print(f"{label:22s} {pn} | O/C {oc} | lr {lr}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
