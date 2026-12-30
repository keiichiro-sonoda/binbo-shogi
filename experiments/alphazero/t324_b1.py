#!/usr/bin/env python3
"""Task 324 stage (b1) (reports/task324_half_state1536.md §7): one epoch (200 chunks) of the real trainer at SFNN 1536,
float16 Adam moments at the scales stage (a) chose (m 2**25, v 2**34) against a float32 rounding-only copy, losses only.

    run --arm h|j : train one arm to the end of epoch 1 (resumable: rerun the same command; the trainer's own
                    --resume, a 10-minute timed checkpoint). h: --ft-state-half --ft-half-scales 25,34
                    --ft-half-clip-every 1000, lr 6e-5 (Task 313's). j: float32, lr 6.00001e-5 (rounding-only copy).
                    Both: Task 313's base command + --sfnn-fused-tail --ft-warps 4,4,16,4, the 8-epoch LR plan.
                    The arm stops itself one update into epoch 2 (after the epoch-1 validation is in its history).
    status        : progress only (updates, chunks done, markers; no losses) for the watcher
    judge         : the stage label from both arms and Task 313's record (the lines of §7.3, fixed before the run)
    selftest

Exit codes of run: 0 done, 75 paused (PAUSE marker, or the trainer's stop), 10 stopped on clipping (h), 3 refused,
other: failure. Output: $DATA_ROOT/work/task324/b1/ (<arm>.jsonl the wrapper's records, <arm>.history.json the
epoch-1 history, <arm>.DONE, runs/<arm>/ the trainer's output). PAUSE in that directory pauses the running arm.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "alphazero"))

DATA = Path(os.path.expanduser(os.environ.get("DATA_ROOT", "~/binbo-shogi-data")))
OUT = Path(os.environ.get("T324_B1_OUT", str(DATA / "work" / "task324" / "b1")))
STAGE_A = DATA / "work" / "task324"
HIST = DATA / "models" / "task313_base_dk15b-full-sfnn1536-e8" / "history.json"
FAST = ["--sfnn-fused-tail", "--ft-warps", "4,4,16,4"]
SCALES = (25, 34)                   # stage (a)'s choice (t324_scale.json); checked at the start
ARMS = {"h": dict(lr="6e-5", half=True, stage_a="h1"), "j": dict(lr="6.00001e-5", half=False, stage_a="j1")}
CLIP_EVERY = 1000                   # the wrapper's own clip count (and the trainer's FT_HALF_CLIP in h)
STATS_EVERY = 5000                  # the moments' distribution (speed1536_probe.moment_stats)
PAUSE_EVERY = 200
CHUNKS = 200
GATE_CHUNKS = 24
REST = range(GATE_CHUNKS + 1, 201)  # chunks 25-200: the epoch without stage (a)'s seen chunks (review r1, stats high)
LATE = range(177, 201)              # the last 24 chunks of the epoch
LOSS_FLOOR = 1.0e-4                 # §7.3: the train-loss band's minimum width (coarse harm only)
VAL_FLOOR = 2.5e-4                  # §7.3: the validation band's minimum width (Task 289's one-point line)
VAL_POINTS = (64, 128, 192)         # chunk validations of epoch 1 (Task 313: --val-every-chunks 64), plus the end
EPS = 1e-12
F16_MAX = 65504.0
CLIP_RE = re.compile(r"^FT_HALF_CLIP updates=(\d+) (.*)$")


def e1_updates(hist: Path = HIST) -> int:
    return int(json.loads(hist.read_text())["history"][0]["updates"])


def trainer_args(arm: str, stop: Path) -> list[str]:
    import t313_sfnn_full as t313
    a = [str(x) for x in t313.base_args(DATA, REPO, [("X", 100, None)])]
    a[a.index("--psv-chunks") + 1] = json.loads(HIST.read_text())["run_identity"]["psv_chunks"]
    a[a.index("--stop-file") + 1] = str(stop)
    for k in ("--batch", "--lr", "--epochs", "--resume", "--checkpoint-minutes", "--checkpoint-on-timer"):
        assert a.count(k) == 1, k
    assert a[a.index("--batch") + 1] == "1024" and a[a.index("--epochs") + 1] == "8"
    assert a[a.index("--checkpoint-minutes") + 1] == "10"
    a[a.index("--lr") + 1] = ARMS[arm]["lr"]
    a += FAST
    if ARMS[arm]["half"]:
        a += ["--ft-state-half", "--ft-half-scales", f"{SCALES[0]},{SCALES[1]}", "--ft-half-clip-every",
              str(CLIP_EVERY)]
    return ["--out", str(OUT / "runs" / arm), *a]


def records(arm: str, out: Path = OUT) -> list[dict]:
    """The wrapper's records; a line left half-written by a crash is skipped (review r2: a resumed run rewrites the
    points after its checkpoint, and judge's coverage check sees any point still missing)."""
    p = out / f"{arm}.jsonl"
    rs = []
    for x in (p.read_text().splitlines() if p.exists() else []):
        try:
            rs.append(json.loads(x))
        except json.JSONDecodeError:
            continue
    return rs


def code_stamp() -> str:
    """sha256 over the trainer's and this tool's code (review r2: a resume after the code changed is not the same
    run; judge requires one stamp over all starts of both arms)."""
    import hashlib
    h = hashlib.sha256()
    files = sorted((REPO / "trainer").glob("*.py")) + [REPO / "experiments/alphazero" / f for f in
                                                        ("t324_b1.py", "speed1536_probe.py", "t313_sfnn_full.py")]
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def run(arm: str) -> int:
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    done, stop, pause = OUT / f"{arm}.DONE", OUT / f"{arm}.STOP", OUT / "PAUSE"
    if done.exists():
        print(f"B1_ARM_ALREADY_DONE {arm}", flush=True)
        return 0
    clipped = [r for r in records(arm) if r.get("kind") == "clip" and ARMS[arm]["half"] and
               (r["m_at_max"] or r["v_at_max"] or r["m_nan"] or r["v_nan"])]
    if clipped and not (OUT / f"{arm}.CLIPPED").exists():   # a crash after the clip record (review r2, code mid)
        (OUT / f"{arm}.CLIPPED").write_text(json.dumps({"from_records": clipped[0]["step"]}) + "\n")
    if (OUT / f"{arm}.CLIPPED").exists():     # stopped on clipping: never trained further (review r1, code mid)
        print(f"B1_ARM_ALREADY_CLIPPED {arm}", flush=True)
        return 10
    if pause.exists():
        print(f"B1_PAUSED_BEFORE_START {arm}", flush=True)
        return 75
    sc = json.loads((STAGE_A / "t324_scale.json").read_text())
    if (sc.get("label"), sc.get("m_scale_log2"), sc.get("v_scale_log2")) != ("A_SCALE_OK", *SCALES):
        print(f"B1_REFUSED scales {sc}", file=sys.stderr)
        return 3
    E1 = e1_updates()
    state_path = OUT / "runs" / arm / "train_state.pt"
    rec = OUT / f"{arm}.jsonl"

    def write(obj):
        obj = {"arm": arm, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **obj}
        with rec.open("a") as f:
            f.write(json.dumps(obj) + "\n")
        print("T324B1 " + json.dumps(obj)[:400], flush=True)

    if state_path.exists():   # a stopped run past epoch 1 is only finished here (it never trains further)
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        if st.get("history") and st["history"][0].get("epoch") == 1 and st.get("epoch", 1) >= 2:
            return finish(arm, st, write)
        del st
    stop.unlink(missing_ok=True)

    import speed1536_probe as P
    import trainer.lazy_adam as LA
    import trainer.psv_stream as PS
    import trainer.train_nnue as T
    from trainer import ft_fused
    # the trainer's sha256 of the 128 GB data file (45 min from the HDD at every start, also on resume) is replaced by
    # the data record's value, as in speed1536_probe (the same rows are read)
    known = json.loads((DATA / "work/task313/data/dk_full.json").read_text())["file"]
    orig_stamp = PS.file_stamp

    def stamp(path):
        p = Path(path).resolve()
        if p == Path(known["file"]).resolve():
            s = p.stat()
            return dict(path=str(p), size=s.st_size, mtime_ns=s.st_mtime_ns, sha256=f"not-read:{known['sha256']}")
        return orig_stamp(path)

    PS.file_stamp = stamp
    orig = LA.LazyFTAdam.step
    flags = {"why": None}
    lim_m, lim_v = F16_MAX / 2 ** SCALES[0], F16_MAX / 2 ** SCALES[1]

    def step(self, closure=None):
        r = orig(self, closure)
        st = self.lazy_state
        n = st["step"]
        flags["scales"] = [ft_fused.HALF_M_SCALE, ft_fused.HALF_V_SCALE]   # in force during training (review r2)
        if n % CLIP_EVERY == 0:
            if ARMS[arm]["half"]:
                c = T.half_clip_counts(st, ft_fused.HALF_M_SCALE, ft_fused.HALF_V_SCALE)
                write({"kind": "clip", "step": n, **c})
                if c["m_at_max"] or c["v_at_max"] or c["m_nan"] or c["v_nan"]:
                    flags["why"] = flags["why"] or "clip"
                    stop.touch()
            else:   # float32: what the chosen scales would clip (descriptive)
                m, v = st["exp_avg"], st["exp_avg_sq"]
                write({"kind": "clip", "step": n, "m_over": int((m.abs() >= lim_m).sum().item()),
                       "v_over": int((v >= lim_v).sum().item()), "m_max": float(m.abs().max().item()),
                       "v_max": float(v.max().item())})
        if n % STATS_EVERY == 0:
            write({"kind": "moments", "step": n, **P.moment_stats(st)})
        if n % PAUSE_EVERY == 0 and pause.exists() and not flags["why"]:
            flags["why"] = "pause"
            stop.touch()
        if n > E1 and not flags["why"]:
            flags["why"] = "epoch_end"
            stop.touch()
            write({"kind": "epoch_end_stop", "step": n})
        return r

    LA.LazyFTAdam.step = step
    targs = trainer_args(arm, stop)
    write({"kind": "start", "e1_updates": E1, "code": code_stamp(), "resume_from": str(state_path) if state_path.exists() else None,
           "trainer_args": [x if len(x) < 300 else x[:120] + "...(200 ranges)" for x in targs]})
    sys.argv = ["train_nnue.py", *targs]
    rc = P.call_main(T.main, True)
    write({"kind": "end", "rc": rc, "why": flags["why"], "scales_in_training": flags.get("scales")})
    if flags["why"] == "epoch_end" and rc == 75:
        return finish(arm, torch.load(state_path, map_location="cpu", weights_only=False), write)
    if flags["why"] == "clip":
        (OUT / f"{arm}.CLIPPED").write_text(json.dumps({"rc": rc}) + "\n")
        print(f"B1_CLIPPED {arm}", flush=True)
        return 10
    if flags["why"] == "pause" and rc == 75:
        print(f"B1_PAUSED {arm}", flush=True)
        return 75
    return rc if isinstance(rc, int) and rc not in (0, 75) else 1


def finish(arm: str, st: dict, write) -> int:
    import speed1536_probe as P
    h = st["history"][0]
    (OUT / f"{arm}.history.json").write_text(json.dumps({"epoch1": h, "saved_epoch": st.get("epoch"),
                                                          "updates": st.get("updates")}, indent=0))
    hs = P.state_hash(OUT / "runs" / arm / "train_state.pt")
    write({"kind": "hash", **hs})
    (OUT / f"{arm}.DONE").write_text(json.dumps({"updates": st.get("updates"), "epoch1_updates": h.get("updates"),
                                                 **hs}) + "\n")
    print(f"B1_ARM_DONE {arm}", flush=True)
    return 0


def status(out: Path = OUT) -> dict:
    """Progress only: the last record step and chunk count per arm (no losses), the markers."""
    res = {}
    for arm in ARMS:
        rs = records(arm, out)
        steps = [r["step"] for r in rs if "step" in r]
        res[arm] = {"last_step": max(steps) if steps else 0, "done": (out / f"{arm}.DONE").exists(),
                    "clipped": (out / f"{arm}.CLIPPED").exists(), "starts": sum(r.get("kind") == "start" for r in rs)}
    res["pause"] = (out / "PAUSE").exists()
    return res


# ----------------------------------------------------------------------------------------------------- judging
def ref_record(hist: Path = HIST) -> dict:
    h = json.loads(hist.read_text())["history"][0]
    return {"chunks": {c["chunk"] + 1: float(c["train_loss"]) for c in h["chunks"]},
            "val": {c["chunk"] + 1: float(c["validation"]["val_loss"]) for c in h["chunks"] if "validation" in c},
            "val_end": float(h["val_loss"]), "updates": int(h["updates"])}


def arm_record(arm: str, out: Path = OUT) -> dict | None:
    p = out / f"{arm}.history.json"
    if not p.exists():
        return None
    h = json.loads(p.read_text())["epoch1"]
    return {"chunks": {c["chunk"] + 1: float(c["train_loss"]) for c in h["chunks"]},
            "val": {c["chunk"] + 1: float(c["validation"]["val_loss"]) for c in h["chunks"] if "validation" in c},
            "val_end": float(h["val_loss"]), "updates": int(h.get("updates", -1))}


def stage_a_losses(name: str, root: Path = STAGE_A) -> dict[int, float]:
    import t324_stage_a as A
    return A.losses(name, root)


def mean_gap(x: dict, ref: dict, ks) -> float:
    ks = list(ks)
    return sum(x[k] - ref[k] for k in ks) / len(ks)


def band(gj: float, floor: float) -> float:
    return max(0.0, gj) + max(abs(gj), floor)


def trainer_clip_lines(arm: str, out: Path = OUT) -> dict[int, dict]:
    p = out / f"{arm}.log"
    d = {}
    if p.exists():
        for line in p.read_text().splitlines():
            m = CLIP_RE.match(line)
            if m:
                d[int(m.group(1))] = {k: float(v) for k, v in (x.split("=") for x in m.group(2).split())}
    return d


def judge(out: Path = OUT, ref: dict | None = None, gate_line: float | None = None,
          stage_a: dict | None = None) -> dict:
    ref = ref if ref is not None else ref_record()
    if gate_line is None:
        gate_line = json.loads((STAGE_A / "t324_stage_a.json").read_text())["gate_line_train"]
    res: dict = {"lines": {"loss_floor": LOSS_FLOOR, "val_floor": VAL_FLOOR, "gate_line_train": gate_line,
                           "rest": [REST[0], REST[-1]], "late": [LATE[0], LATE[-1]]}}
    why = []
    if (out / "h.CLIPPED").exists():
        res["label"], res["stops"] = "B1_STOP_CLIP", ["B1_STOP_CLIP"]
        res["clip"] = {"stopped_early": True,
                       "records": [r for r in records("h", out) if r.get("kind") == "clip" and
                                   (r["m_at_max"] or r["v_at_max"] or r["m_nan"] or r["v_nan"])][:20]}
        return res
    arms = {a: arm_record(a, out) for a in ARMS}
    for a, r in arms.items():
        if r is None or not (out / f"{a}.DONE").exists():
            why.append(f"{a} not done")
        elif sorted(r["chunks"]) != list(range(1, CHUNKS + 1)) or r["updates"] != ref["updates"]:
            why.append(f"{a} epoch 1 incomplete ({len(r['chunks'])} chunks, {r['updates']} updates)")
        elif sorted(r["val"]) != list(VAL_POINTS):
            why.append(f"{a} validations {sorted(r['val'])}")
    # the run is the registered computation: the first 24 chunks equal stage (a)'s same-arm run, bit for bit
    sa = stage_a if stage_a is not None else {a: stage_a_losses(ARMS[a]["stage_a"]) for a in ARMS}
    for a, r in arms.items():
        if r is not None and any(r["chunks"].get(k) is None or f"{r['chunks'][k]:.8g}" != f"{sa[a].get(k, -1):.8g}"
                                 for k in range(1, GATE_CHUNKS + 1)):
            why.append(f"{a} chunks 1-24 differ from stage (a)'s {ARMS[a]['stage_a']}")
    # clipping: the trainer's FT_HALF_CLIP lines and the wrapper's counts, every 1000 updates through epoch 1
    tl = trainer_clip_lines("h", out)
    wl = {r["step"]: r for r in records("h", out) if r.get("kind") == "clip"}
    want = set(range(CLIP_EVERY, ref["updates"] + 1, CLIP_EVERY))
    if not want <= set(tl) or not want <= set(wl):
        why.append(f"h clip counts missing ({len(want - set(tl))} trainer, {len(want - set(wl))} wrapper)")
    stamps = {r.get("code") for a in ARMS for r in records(a, out) if r.get("kind") == "start"}
    if len(stamps) != 1 or None in stamps:
        why.append(f"code stamps over the starts: {len(stamps)} (the code changed between starts, or none recorded)")
    if why:
        res["label"], res["why"] = "B1_INCOMPLETE", why
        return res
    # non-finite losses (review r1, code high): in h a stop of its own, in j or the record the run is not usable
    vals = lambda r: [*r["chunks"].values(), *r["val"].values(), r["val_end"]]   # noqa: E731
    if not all(math.isfinite(x) for x in [*vals(arms["j"]), *vals(ref)]):
        res["label"], res["why"] = "B1_INCOMPLETE", ["non-finite loss in j or Task 313's record"]
        return res
    stops = []
    if not all(math.isfinite(x) for x in vals(arms["h"])):
        stops.append("B1_STOP_NONFINITE")
        res["stops"], res["label"] = stops, "+".join(stops)
        return res
    bad_t = {s: c for s, c in tl.items() if c["m_at_max"] or c["v_at_max"] or c["m_nan"] or c["v_nan"]}
    bad_w = {s: c for s, c in wl.items() if c["m_at_max"] or c["v_at_max"] or c["m_nan"] or c["v_nan"]}
    res["clip"] = {"points": len(want), "trainer_bad": len(bad_t), "wrapper_bad": len(bad_w),
                   "v_max": max(c["v_max"] for c in wl.values()), "m_max": max(c["m_max"] for c in wl.values())}
    if bad_t or bad_w:
        stops.append("B1_STOP_CLIP")
    h, j = arms["h"], arms["j"]
    g_gate = mean_gap(h["chunks"], ref["chunks"], range(1, GATE_CHUNKS + 1))
    res["gate"] = {"h_gap_1_24": g_gate, "line": gate_line}
    if g_gate > gate_line + EPS:
        stops.append("B1_STOP_GATE")
    res["loss"] = {}
    for name, ks in (("rest", REST), ("late", LATE)):
        gh, gj = mean_gap(h["chunks"], ref["chunks"], ks), mean_gap(j["chunks"], ref["chunks"], ks)
        res["loss"][name] = {"h_gap": gh, "j_gap": gj, "band": band(gj, LOSS_FLOOR)}
        if gh > band(gj, LOSS_FLOOR) + EPS and "B1_STOP_LOSS" not in stops:
            stops.append("B1_STOP_LOSS")
    res["val"] = {}
    for p in (*VAL_POINTS, "end"):
        vh = h["val_end"] if p == "end" else h["val"][p]
        vj = j["val_end"] if p == "end" else j["val"][p]
        vr = ref["val_end"] if p == "end" else ref["val"][p]
        res["val"][str(p)] = {"h_gap": vh - vr, "j_gap": vj - vr, "band": band(vj - vr, VAL_FLOOR)}
        if vh - vr > band(vj - vr, VAL_FLOOR) + EPS and "B1_STOP_VAL" not in stops:
            stops.append("B1_STOP_VAL")
    res["per_chunk_gap"] = {a: [arms[a]["chunks"][k] - ref["chunks"][k] for k in range(1, CHUNKS + 1)] for a in ARMS}
    res["stops"] = stops
    res["label"] = "B1_PASS" if not stops else "+".join(stops)
    return res


def selftest() -> None:
    import tempfile
    t = Path(tempfile.mkdtemp())
    U = 15000
    ref = {"chunks": {k: 0.03 - k * 1e-5 for k in range(1, CHUNKS + 1)}, "val": {64: 0.0173, 128: 0.0167, 192: 0.0166},
           "val_end": 0.0165, "updates": CHUNKS * U}
    sa = {"h": {k: ref["chunks"][k] + 6e-5 for k in range(1, 25)}, "j": {k: ref["chunks"][k] + 5e-5 for k in range(1, 25)}}

    def write(arm, off, voff=0.0, late=0.0, clip=0, done=True, skip_clip=None):
        ch = [{"chunk": k - 1, "train_loss": ref["chunks"][k] + off + (late if k in LATE else 0.0)} for k in
              range(1, CHUNKS + 1)]
        for k in range(1, 25):
            ch[k - 1]["train_loss"] = sa[arm][k]
        for p in VAL_POINTS:
            ch[p - 1]["validation"] = {"val_loss": ref["val"][p] + voff}
        h = {"epoch": 1, "chunks": ch, "val_loss": ref["val_end"] + voff, "updates": ref["updates"]}
        (t / f"{arm}.history.json").write_text(json.dumps({"epoch1": h}))
        if done:
            (t / f"{arm}.DONE").write_text("{}\n")
        else:
            (t / f"{arm}.DONE").unlink(missing_ok=True)
        (t / f"{arm}.jsonl").write_text(json.dumps({"kind": "start", "code": "c"}) + "\n")
        if arm == "h":
            lines, recs = [], [json.dumps({"kind": "start", "code": "c"}), '{"kind": "clip", "st']
            for s in range(CLIP_EVERY, ref["updates"] + 1, CLIP_EVERY):
                if s == skip_clip:
                    continue
                c = {"m_at_max": clip if s == 5000 else 0, "m_nan": 0, "v_at_max": 0, "v_nan": 0, "m_max": 1e-4,
                     "v_max": 5e-7}
                lines.append(f"FT_HALF_CLIP updates={s} " + " ".join(f"{k}={v}" for k, v in c.items()))
                recs.append(json.dumps({"kind": "clip", "step": s, **c}))
            (t / "h.log").write_text("\n".join(lines) + "\n")
            (t / "h.jsonl").write_text("\n".join(recs) + "\n")

    def J():
        return judge(t, ref, 1.644e-4, sa)

    write("j", 5e-5)
    write("h", 6e-5)
    r = J()
    assert r["label"] == "B1_PASS", r
    # all-window band = 5e-5 + max(5e-5, 1e-4) = 1.5e-4 on chunks 25-200 (1-24 fixed by sa)
    write("h", 6e-5 + 0.2e-4)
    assert J()["label"] == "B1_PASS"
    write("h", 5e-5 + 1e-4)                       # chunks 25-200 at exactly the band (5e-5 + 1e-4): passes
    assert J()["label"] == "B1_PASS", J()["loss"]
    write("h", 5e-5 + 1e-4 + 1e-9)                # past it: stops (chunks 1-24 do not count in the windows)
    assert J()["label"] == "B1_STOP_LOSS", J()["loss"]
    write("h", 6e-5, late=3e-4)                   # harm only in the last 24 chunks
    assert J()["label"] == "B1_STOP_LOSS", J()
    write("h", 6e-5, voff=3.1e-4)                 # validation: band max(0,0)+max(0,2.5e-4)
    assert J()["label"] == "B1_STOP_VAL", J()
    write("h", 6e-5, voff=2.5e-4)                 # on the line: passes
    assert J()["label"] == "B1_PASS", J()
    write("h", 6e-5, clip=1)
    assert J()["label"] == "B1_STOP_CLIP", J()
    write("h", 6e-5, skip_clip=7000)
    assert J()["label"] == "B1_INCOMPLETE", J()
    write("h", 6e-5, done=False)
    assert J()["label"] == "B1_INCOMPLETE"
    write("h", float("nan"))                      # a NaN loss in h stops; in j the run is not usable
    assert J()["label"] == "B1_STOP_NONFINITE", J()
    write("h", 6e-5, voff=float("inf"))
    assert J()["label"] == "B1_STOP_NONFINITE", J()
    write("h", 6e-5)
    write("j", float("nan"))
    assert J()["label"] == "B1_INCOMPLETE", J()
    write("j", 5e-5)
    write("h", 6e-5)
    sa["h"][3] += 1e-9                            # not the stage (a) computation
    assert J()["label"] == "B1_INCOMPLETE" and "differ" in " ".join(J()["why"]), J()
    sa["h"][3] -= 1e-9
    write("h", 6e-5)
    assert J()["label"] == "B1_PASS"
    with (t / "j.jsonl").open("a") as f:           # a start after the code changed
        f.write(json.dumps({"kind": "start", "code": "d"}) + "\n")
    assert J()["label"] == "B1_INCOMPLETE" and "stamps" in " ".join(J()["why"]), J()
    write("j", 5e-5)
    assert J()["label"] == "B1_PASS"
    assert len(code_stamp()) == 64
    (t / "h.CLIPPED").write_text("{}\n")
    assert J()["label"] == "B1_STOP_CLIP"
    (t / "h.CLIPPED").unlink()
    assert abs(band(-3e-5, LOSS_FLOOR) - 1e-4) < 1e-15 and abs(band(2e-4, LOSS_FLOOR) - 4e-4) < 1e-15
    st = status(t)
    assert st["h"]["done"] and st["h"]["last_step"] == ref["updates"] and not st["pause"], st
    assert e1_updates() == 3122318
    a = trainer_args("h", t / "h.STOP")
    assert a[a.index("--lr") + 1] == "6e-5" and "--ft-state-half" in a and a[a.index("--ft-half-scales") + 1] == "25,34"
    a = trainer_args("j", t / "j.STOP")
    assert a[a.index("--lr") + 1] == "6.00001e-5" and "--ft-state-half" not in a and a[-3:] == FAST
    print("T324_B1_SELFTEST_OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "judge", "selftest"])
    ap.add_argument("--arm", choices=sorted(ARMS))
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
        return 0
    if a.cmd == "status":
        print("T324_B1_STATUS " + json.dumps(status()), flush=True)
        return 0
    if a.cmd == "judge":
        r = judge()
        (OUT / "t324_b1.json").write_text(json.dumps(r, indent=1))
        print(f"T324_B1 {r['label']}", flush=True)
        return 0
    if not a.arm:
        ap.error("run needs --arm")
    return run(a.arm)


if __name__ == "__main__":
    sys.exit(main())
