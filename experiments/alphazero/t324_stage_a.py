#!/usr/bin/env python3
"""Task 324 stage (a) (reports/task324_half_state1536.md §3): the short runs' rules, fixed before the runs.

    scale  : from the float32 rounding-only copy j1's moment snapshots, the float16 scales of v and m (4x headroom)
    judge  : the stage label from the four runs (j1, j2: float32 copies; h1, h2: --ft-state-half at those scales)
    selftest

Reads only the probe's outputs ($SPEED1536_OUT/<name>.jsonl, <name>.log) and Task 313's base history (train losses of
chunks 1-24). Writes $SPEED1536_OUT/t324_scale.json and t324_stage_a.json.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

DATA = Path(os.path.expanduser(os.environ.get("DATA_ROOT", "~/binbo-shogi-data")))
OUT = Path(os.environ.get("SPEED1536_OUT", str(DATA / "work" / "task324")))
HIST = DATA / "models" / "task313_base_dk15b-full-sfnn1536-e8" / "history.json"
CHUNKS = 24
V_CANDS = range(33, 40)      # log2 scales of v tried (the trainer's 39); the largest with the headroom wins
M_CANDS = range(25, 29)      # of m (the trainer's 28)
HEADROOM = 4.0               # the largest value seen in j1 must stay under limit / 4
F16_MAX = 65504.0
LOSS_FLOOR = 2.0e-5          # the loss band's minimum width over the copies' largest gap
SPEED_LINE = 0.95            # h1 / j1 ms per update must be at most this (a gain of 5% or more)
EPS = 1e-12                  # a value within this of a line is on the line (and passes)
LOSS_RE = re.compile(r"^epoch=1 chunk=(\d+)/200 rows=\d+ train_loss=([0-9.eE+-]+)")
TIMING_RE = re.compile(r"^CHUNK_TIMING epoch=1 chunk=(\d+) .*train=([0-9.]+)")


def records(name: str, out: Path = OUT) -> list[dict]:
    p = out / f"{name}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def losses(name: str, out: Path = OUT) -> dict[int, float]:
    p = out / f"{name}.log"
    d = {}
    if p.exists():
        for line in p.read_text().splitlines():
            m = LOSS_RE.match(line)
            if m:
                d[int(m.group(1))] = float(m.group(2))
    return d


def train_secs(name: str, out: Path = OUT) -> dict[int, float]:
    d = {}
    p = out / f"{name}.log"
    if p.exists():
        for line in p.read_text().splitlines():
            m = TIMING_RE.match(line)
            if m:
                d[int(m.group(1))] = float(m.group(2))
    return d


def reference(hist: Path = HIST) -> dict[int, float]:
    ch = json.loads(hist.read_text())["history"][0]["chunks"]
    return {c["chunk"] + 1: float(c["train_loss"]) for c in ch[:CHUNKS]}


def choose_scale(recs: list[dict]) -> dict:
    mom = [r for r in recs if r.get("kind") == "moments"]
    if not mom:
        return {"label": "A_INCOMPLETE", "why": "no moment snapshots in j1"}
    vmax = max(r["exp_avg_sq"]["max"] for r in mom)
    mmax = max(r["exp_avg"]["max"] for r in mom)
    sv = [c for c in V_CANDS if vmax < F16_MAX / 2 ** c / HEADROOM]
    sm = [c for c in M_CANDS if mmax < F16_MAX / 2 ** c / HEADROOM]
    out = {"snapshots": len(mom), "last_step": max(r["step"] for r in mom), "v_max": vmax, "m_max": mmax,
           "v_scale_log2": max(sv) if sv else None, "m_scale_log2": max(sm) if sm else None}
    if not sv or not sm:
        out["label"] = "A_STOP_SCALE"
        return out
    c = str(out["v_scale_log2"])
    # descriptive: the largest share of nonzero v that would sit in the subnormal range and still matter
    out["v_sub_matter_share_max"] = max(r["exp_avg_sq"]["cand"][c]["sub_matter"] / max(1, r["exp_avg_sq"]["nonzero"])
                                        for r in mom)
    out["v_under_min_sub_share_max"] = max(r["exp_avg_sq"]["cand"][c]["under_min_sub"]
                                           / max(1, r["exp_avg_sq"]["nonzero"]) for r in mom)
    out["label"] = "A_SCALE_OK"
    return out


def gap(run: dict[int, float], ref: dict[int, float]) -> float | None:
    if any(k not in run for k in range(1, CHUNKS + 1)):
        return None
    return sum(run[k] - ref[k] for k in range(1, CHUNKS + 1)) / CHUNKS


def window(recs: list[dict]) -> float | None:
    w = [r["ms_per_update"] for r in recs if r.get("kind") == "window"]
    return w[0] if w else None


def judge(out: Path = OUT, ref: dict[int, float] | None = None) -> dict:
    ref = ref if ref is not None else reference()
    scale = json.loads((out / "t324_scale.json").read_text())
    res: dict = {"scale": scale, "chunks": CHUNKS, "lines": {"headroom": HEADROOM, "loss_floor": LOSS_FLOOR,
                                                             "speed_line": SPEED_LINE}}
    g = {n: gap(losses(n, out), ref) for n in ("j1", "j2", "h1", "h2")}
    res["gap"] = g
    res["per_chunk_gap"] = {n: [losses(n, out).get(k, float("nan")) - ref[k] for k in range(1, CHUNKS + 1)]
                            for n in ("j1", "j2", "h1", "h2")}
    if any(v is None for v in g.values()):
        res["label"] = "A_INCOMPLETE"
        return res
    stops = []
    # clipping in the half runs (m or v stored at the float16 maximum at any snapshot), at the chosen scales
    clip = {}
    for n in ("h1", "h2"):
        rs = records(n, out)
        st = [r for r in rs if r.get("kind") == "start"]
        want = [float(2 ** scale["m_scale_log2"]), float(2 ** scale["v_scale_log2"])]
        if not st or st[0]["half_scales"] != want:
            res["label"] = "A_INCOMPLETE"
            res["why"] = f"{n} did not run at the chosen scales"
            return res
        mom = [r for r in rs if r.get("kind") == "moments"]
        clip[n] = {"snapshots": len(mom), "m_at_max": sum(r["exp_avg"].get("stored_at_65504", 0) for r in mom),
                   "v_at_max": sum(r["exp_avg_sq"].get("stored_at_65504", 0) for r in mom),
                   "v_zero_m_nonzero_max": max((r.get("v_zero_m_nonzero", 0) for r in mom), default=0)}
        if not mom:
            res["label"] = "A_INCOMPLETE"
            return res
    res["clip"] = clip
    if any(c["m_at_max"] or c["v_at_max"] for c in clip.values()):
        stops.append("A_STOP_CLIP")
    gj = (g["j1"], g["j2"])
    band = max(gj) + max(abs(gj[0] - gj[1]), LOSS_FLOOR)
    gh = (g["h1"] + g["h2"]) / 2
    res["loss"] = {"band": band, "half_mean_gap": gh, "copies_mean_gap": sum(gj) / 2}
    if gh > band + EPS:
        stops.append("A_STOP_LOSS")
    wj, wh = window(records("j1", out)), window(records("h1", out))
    res["speed"] = {"j1_ms": wj, "h1_ms": wh, "j2_ms": window(records("j2", out)), "h2_ms": window(records("h2", out))}
    if wj is None or wh is None:
        res["label"] = "A_INCOMPLETE"
        return res
    res["speed"]["ratio"] = wh / wj
    for n in ("j1", "j2", "h1", "h2"):   # descriptive: the trainer's own train seconds of chunks 2-24
        ts = train_secs(n, out)
        xs = [ts[k] for k in range(2, CHUNKS + 1) if k in ts]
        res["speed"][f"{n}_train_s_mean_2_24"] = sum(xs) / len(xs) if xs else None
    if wh / wj > SPEED_LINE + EPS:
        stops.append("A_STOP_SPEED")
    res["stops"] = stops
    res["label"] = "A_PASS" if not stops else "+".join(stops)
    # the new big-base gate line (from the float32 copies only): chunks 1-24 mean train-loss gap of a half run
    # against the float32 record of the same seed and data order
    res["gate_line_train"] = band
    return res


def selftest() -> None:
    import tempfile
    t = Path(tempfile.mkdtemp())
    ref = {k: 0.03 - k * 1e-4 for k in range(1, CHUNKS + 1)}

    def write(name, off, ms, half=None, clip=0, vmax=4.6e-7, mmax=2.6e-4):
        lines = [f"epoch=1 chunk={k}/200 rows=15987500 train_loss={ref[k] + off:.9f}" for k in range(1, CHUNKS + 1)]
        lines += [f"CHUNK_TIMING epoch=1 chunk={k} prepare=0.00 resident=0.00 targets_order=0.30 train=55.00"
                  for k in range(1, CHUNKS + 1)]
        (t / f"{name}.log").write_text("\n".join(lines) + "\n")
        recs = [{"kind": "start", "half_scales": half or [2.0 ** 28, 2.0 ** 39]}, {"kind": "window", "ms_per_update": ms}]
        for s in (1000, 2000):
            mom = {"kind": "moments", "step": s,
                   "exp_avg": {"max": mmax, "nonzero": 10, "stored_at_65504": clip},
                   "exp_avg_sq": {"max": vmax, "nonzero": 10, "stored_at_65504": 0,
                                  "cand": {str(c): {"over": 0, "sub_matter": 1, "under_min_sub": 0} for c in V_CANDS}}}
            recs.append(mom)
        (t / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")

    write("j1", 5e-5, 3.6)
    sc = choose_scale(records("j1", t))
    assert sc["label"] == "A_SCALE_OK" and sc["v_scale_log2"] == 35 and sc["m_scale_log2"] == 25, sc
    assert choose_scale([{"kind": "moments", "step": 1, "exp_avg": {"max": 1.0}, "exp_avg_sq": {"max": 1e-7}}])[
        "label"] == "A_STOP_SCALE"
    (t / "t324_scale.json").write_text(json.dumps(sc))
    hs = [2.0 ** 25, 2.0 ** 35]
    write("j2", 7e-5, 3.6)
    write("h1", 6e-5, 3.0, hs)
    write("h2", 7e-5, 3.0, hs)
    r = judge(t, ref)
    assert r["label"] == "A_PASS", r
    assert abs(r["gate_line_train"] - (7e-5 + 2e-5)) < 1e-12
    write("h2", 2 * 9e-5 - 6e-5, 3.0, hs)             # the half mean exactly on the band: passes
    assert judge(t, ref)["label"] == "A_PASS"
    write("h2", 2 * 9e-5 - 6e-5 + 2e-9, 3.0, hs)      # one log step past it: stops
    assert judge(t, ref)["label"] == "A_STOP_LOSS"
    write("h2", 7e-5, 3.0, hs, clip=1)
    assert judge(t, ref)["label"] == "A_STOP_CLIP"
    write("h2", 7e-5, 3.0, hs)
    write("h1", 6e-5, 3.5, hs)
    assert judge(t, ref)["label"] == "A_STOP_SPEED"
    write("h1", 6e-5, 3.0, [2.0 ** 28, 2.0 ** 39])    # not at the chosen scales
    assert judge(t, ref)["label"] == "A_INCOMPLETE"
    (t / "h1.log").write_text("")
    assert judge(t, ref)["label"] == "A_INCOMPLETE"
    print("T324_A_SELFTEST_OK")


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        selftest()
        return 0
    if cmd == "scale":
        sc = choose_scale(records("j1"))
        (OUT / "t324_scale.json").write_text(json.dumps(sc, indent=1))
        print(f"T324_SCALE {sc['label']} v={sc.get('v_scale_log2')} m={sc.get('m_scale_log2')}", flush=True)
        return 0 if sc["label"] == "A_SCALE_OK" else 4
    if cmd == "judge":
        r = judge()
        (OUT / "t324_stage_a.json").write_text(json.dumps(r, indent=1))
        print(f"T324_STAGE_A {r['label']}", flush=True)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
