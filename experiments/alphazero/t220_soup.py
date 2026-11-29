#!/usr/bin/env python3
"""Task 220: average the weights of the three F204-recipe finishes that differ only in the trainer seed
(task205_F204, task217_S1, task217_S2) -> task220_soup3 (reports/task220_soup.md; Codex r9's "fixed-seed weight
average"). All three start from the same base weights and see the same rows, so they sit in one basin.

    python t220_soup.py            builds models/task220_soup3 and eval_dirs/task220_soup3 (0cp gate)
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
from t147_self_relabel_train import export  # noqa: E402

MEMBERS = ["task205_F204", "task217_S1", "task217_S2"]
NAME = "task220_soup3"


def decide(logs):
    """Stage 1 -> 2: both cheap estimates (L8 gauntlet, L8 head to head) positive -> prints PROMOTE."""
    import numpy as np
    import t106_filter as t106
    import t216_analyze as t216a
    import t216b_h2h as h2h
    from t103_absolute import elo_from_score
    low = t216a.elo_delta(t216a.load(logs, NAME, std_frame.FV_DEFAULT, 8)[0],
                          t216a.load(logs, "task205_F204", std_frame.FV_DEFAULT, 8)[0])
    res = {"L8_gauntlet": low}
    for name in ["task217_S1", "task217_S2", NAME]:
        rows, _bad = t106.combine(h2h.tsvs(logs, name), std_frame.CHUNK)
        p = np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1)
        g = 400.0 / (np.log(10) * p.mean() * (1 - p.mean()))
        res[f"h2h_{name}"] = (float(elo_from_score(p.mean())), float(np.std(p, ddof=1) * g / np.sqrt(len(p))))
    for k, (point, se) in res.items():
        print(f"T220_STAGE1 {k} {point:+.1f} [{point - 1.96 * se:+.1f}, {point + 1.96 * se:+.1f}]", flush=True)
    promote = res["L8_gauntlet"][0] > 0 and res[f"h2h_{NAME}"][0] > 0
    print(f"T220_{'PROMOTE' if promote else 'STOP'}", flush=True)
    return promote


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    if len(sys.argv) > 1 and sys.argv[1] == "decide":
        sys.exit(0 if decide(logs) else 3)
    out = data / "models" / NAME
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "nnue_final.pt").exists():
        states = [torch.load(data / "models" / m / "nnue_final.pt", map_location="cpu") for m in MEMBERS]
        keys = list(states[0])
        if any(list(s) != keys for s in states):
            raise RuntimeError("state dict keys differ")
        avg = {}
        for k in keys:
            t = [s[k] for s in states]
            avg[k] = (sum(x.double() for x in t) / len(t)).to(t[0].dtype) if t[0].is_floating_point() else t[0]
            if not t[0].is_floating_point() and any(not torch.equal(x, t[0]) for x in t):
                raise RuntimeError(f"non-float tensor {k} differs")
        torch.save(avg, out / "nnue_final.pt.tmp")
        os.replace(out / "nnue_final.pt.tmp", out / "nnue_final.pt")
        shutil.copy(data / "models" / MEMBERS[0] / "model_config.json", out / "model_config.json")
    env = dict(os.environ, PYTHONPATH=str(repo))
    failures = export(NAME, out, "nnue_final.pt", data, logs, py, repo, env)
    if failures:
        raise RuntimeError(f"export gate failed: {failures}")
    print(f"T220_SOUP_DONE {NAME}", flush=True)


if __name__ == "__main__":
    main()
