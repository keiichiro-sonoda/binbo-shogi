#!/usr/bin/env python3
"""Task 324 stage (c) (reports/task324_half_state1536.md §9): the adopted recipe (Task 313's base: 3.2e9 rows, eight
epochs, the same 200 ranges in the same order, seed 20260625, lr 6e-5 wsd to 1%) trained once at full size with the
FT Adam moments in float16 (--ft-state-half --ft-half-scales 25,34, stage (b1)'s B1_PASS), no finish.

The run CONTINUES stage (b1)'s arm h: h is exactly this command (Task 313's base args + --sfnn-fused-tail --ft-warps
4,4,16,4 + the half flags, lr 6e-5), stopped by its tool one update into epoch 2 with the trainer's checkpoint
(work/task324/b1/runs/h/train_state.pt, its hashes in work/task324/b1/h.DONE). The trainer's --resume continues it
as if never stopped (the stochastic rounding's seed is the step). The trainer's --out is part of its run identity, so
the run goes on in that directory; the epoch-1 checkpoint is first copied to work/task324/c/b1_h_epoch1/ (hashes
checked against h.DONE). The trainer's code must be the code b1 ran (t324_b1.code_stamp() = b1's stamp).

    prepare : copy b1's epoch-1 checkpoint aside and check its hashes (once, before the first start)
    run     : train to the end of epoch 8 (resumable: rerun; the trainer's 10-minute checkpoint). Every 1,000 updates
              the stored float16 m and v at the slot's maximum and NaN are counted (the trainer's FT_HALF_CLIP line and
              this wrapper's own count); any -> the trainer is stopped at once (CLIPPED, never trained further).
              PAUSE in work/task324/c pauses (the trainer saves and stops within 200 updates).
    finish  : the trained run's records checked (8 epochs, updates as Task 313's, epoch 1 = b1's h, the run identity =
              Task 313's but for the allowed keys), copied to models/<NAME>/, exported and gated (Task 313's export:
              export_sfnn.py export + gate on the unmodified SFNN 1536 build), stamped in work/task324/c/exports.json
    losses  : the loss lines of §9.3 (fixed before the run) -> work/task324/c/t324c_loss.json, prints T324C_LOSS <label>
    status  : progress only (last step, markers; no losses)
    selftest

Exit codes of run: 0 trained, 75 paused, 10 stopped on clipping, 3 refused, other: failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "alphazero"))

DATA = Path(os.path.expanduser(os.environ.get("DATA_ROOT", "~/binbo-shogi-data")))
OUT = Path(os.environ.get("T324C_OUT", str(DATA / "work" / "task324" / "c")))
B1 = DATA / "work" / "task324" / "b1"
RUN = B1 / "runs" / "h"                       # the trainer's --out (in its run identity: the run goes on here)
BACKUP = OUT / "b1_h_epoch1"
STAGE_A = DATA / "work" / "task324"
HIST = DATA / "models" / "task313_base_dk15b-full-sfnn1536-e8" / "history.json"   # Task 313's base: the reference
NAME = "task324_base_dk15b-full-sfnn1536-e8-halfst"
B1_CODE = "96215970de60974e7369803e22329cf43a90d45767a23bd499987ea6beec4e4c"   # b1's start records (§8.4)
EPOCHS, E1, TOTAL = 8, 3_122_318, 24_978_544
CLIP_EVERY, STATS_EVERY, PAUSE_EVERY = 1000, 10_000, 200
VAL_LINE = 2.5e-4                              # §9.3: the mean over epoch 8's validations, candidate - Task 313
EPS = 1e-12
GATE_CHUNKS = 24
ALLOWED = ("out", "sfnn_fused_tail", "ft_warps", "ft_state_half", "ft_half_scales", "chunks")
CLIP_RE = re.compile(r"^FT_HALF_CLIP updates=(\d+) (.*)$")


def stop_file() -> Path:
    return OUT / "trainer.STOP"


def trainer_args() -> list[str]:
    """b1's arm h, exactly (t324_b1.trainer_args, with this stage's stop file; the stop file is not in the identity)."""
    import t324_b1 as b1
    a = b1.trainer_args("h", stop_file())
    assert a[:2] == ["--out", str(RUN)], a[:2]
    assert a[a.index("--lr") + 1] == "6e-5" and a[a.index("--epochs") + 1] == "8" and "--resume" in a
    assert a[a.index("--ft-half-scales") + 1] == "25,34" and "--ft-state-half" in a and a.count("--sfnn-fused-tail") == 1
    return a


def records(out: Path = OUT) -> list[dict]:
    p = out / "train.jsonl"
    rs = []
    for x in (p.read_text().splitlines() if p.exists() else []):
        try:
            rs.append(json.loads(x))
        except json.JSONDecodeError:   # a line cut by a crash; a resumed run writes the points after its checkpoint again
            continue
    return rs


def trained(run: Path = RUN) -> bool:
    p = run / "history.json"
    if not p.exists():
        return False
    try:
        h = json.loads(p.read_text())
    except ValueError:
        return False
    return len(h.get("history", [])) == EPOCHS and "run_identity" in h


def b1_hashes() -> dict:
    return json.loads((B1 / "h.DONE").read_text())


# ------------------------------------------------------------------------------------------------ prepare and run
def prepare() -> int:
    import speed1536_probe as P
    ok = BACKUP / "OK"
    if ok.exists():
        print("T324C_PREPARED already", flush=True)
        return 0
    if records():
        print("T324C_REFUSED a start is recorded but the epoch-1 copy is not marked OK", file=sys.stderr)
        return 3
    want = b1_hashes()
    BACKUP.mkdir(parents=True, exist_ok=True)
    for f in ("train_state.pt", "nnue_best.pt"):
        shutil.copyfile(RUN / f, BACKUP / f)
    for p in (RUN / "train_state.pt", BACKUP / "train_state.pt"):
        h = P.state_hash(p)
        if (h["model"], h["optimizer"]) != (want["model"], want["optimizer"]):
            print(f"T324C_REFUSED {p} is not b1's epoch-1 checkpoint", file=sys.stderr)
            return 3
    import torch
    st = torch.load(BACKUP / "train_state.pt", map_location="cpu", weights_only=False)
    if (st.get("updates"), st.get("epoch")) != (E1 + 1, 2):
        print(f"T324C_REFUSED the checkpoint is at {st.get('updates')} / epoch {st.get('epoch')}", file=sys.stderr)
        return 3
    ok.write_text(json.dumps({**want, "copied": time.strftime("%F %T")}) + "\n")
    print("T324C_PREPARED", flush=True)
    return 0


def run() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pause = OUT / "PAUSE"
    clipped = [r for r in records() if r.get("kind") == "clip" and bad_clip(r)]
    if clipped and not (OUT / "CLIPPED").exists():          # a crash after the clip record
        (OUT / "CLIPPED").write_text(json.dumps({"from_records": clipped[0]["step"]}) + "\n")
    if (OUT / "CLIPPED").exists():
        print("T324C_ALREADY_CLIPPED", flush=True)
        return 10
    if trained():
        print("T324C_ALREADY_TRAINED", flush=True)
        return 0
    if pause.exists():
        print("T324C_PAUSED_BEFORE_START", flush=True)
        return 75
    if not (BACKUP / "OK").exists():
        print("T324C_REFUSED run prepare first", file=sys.stderr)
        return 3
    import t324_b1 as b1
    if b1.code_stamp() != B1_CODE:      # the trainer (and b1's tools) as b1 ran them: epochs 2-8 continue that run
        print("T324C_REFUSED the trainer's code is not the code b1 ran", file=sys.stderr)
        return 3
    if not (RUN / "train_state.pt").exists():
        print("T324C_REFUSED no checkpoint to continue", file=sys.stderr)
        return 3
    stop = stop_file()
    stop.unlink(missing_ok=True)
    rec = OUT / "train.jsonl"

    def write(obj):
        obj = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **obj}
        with rec.open("a") as f:
            f.write(json.dumps(obj) + "\n")
        print("T324C " + json.dumps(obj)[:400], flush=True)

    import torch

    import speed1536_probe as P
    import trainer.lazy_adam as LA
    import trainer.psv_stream as PS
    import trainer.train_nnue as T
    from trainer import ft_fused
    # b1 replaced the trainer's sha256 of the 128 GB data file with the data record's value; the run identity holds
    # that string, so the resume does the same (the same rows are read)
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
    flags: dict = {"why": None}

    def step(self, closure=None):
        r = orig(self, closure)
        st = self.lazy_state
        n = st["step"]
        if n % CLIP_EVERY == 0:
            c = T.half_clip_counts(st, ft_fused.HALF_M_SCALE, ft_fused.HALF_V_SCALE)
            c["w_nonfinite"] = nonfinite_ft(self)   # the FT weights and factorizer (a NaN loss reaches them and m)
            write({"kind": "clip", "step": n, **c})
            if bad_clip(c) and not flags["why"]:
                flags["why"] = "clip"
                stop.touch()
        if n % STATS_EVERY == 0:
            write({"kind": "moments", "step": n, **P.moment_stats(st)})
        if n % PAUSE_EVERY == 0 and pause.exists() and not flags["why"]:
            flags["why"] = "pause"
            stop.touch()
        flags["scales"] = [ft_fused.HALF_M_SCALE, ft_fused.HALF_V_SCALE]
        return r

    LA.LazyFTAdam.step = step
    targs = trainer_args()
    st0 = torch.load(RUN / "train_state.pt", map_location="cpu", weights_only=False)
    at = {"updates": st0.get("updates"), "epoch": st0.get("epoch")}
    del st0
    owns = {r.get("own") for r in records() if r.get("kind") == "start"}
    if owns and owns != {own_stamp()}:      # Codex r2 mid 2: refuse a resume with changed tools before the GPU time
        print(f"T324C_REFUSED this stage's tools changed since the earlier starts ({len(owns)} stamps)", file=sys.stderr)
        return 3
    write({"kind": "start", "code": b1.code_stamp(), "own": own_stamp(), "resume_at": at,
           "trainer_args": [x if len(x) < 300 else x[:120] + "...(200 ranges)" for x in targs]})
    sys.argv = ["train_nnue.py", *targs]
    rc = P.call_main(T.main, True)
    write({"kind": "end", "rc": rc, "why": flags["why"], "scales_in_training": flags.get("scales"),
           "trained": trained()})
    if flags["why"] == "clip":
        (OUT / "CLIPPED").write_text(json.dumps({"rc": rc}) + "\n")
        print("T324C_CLIPPED", flush=True)
        return 10
    if flags["why"] == "pause" and rc == 75:
        print("T324C_PAUSED", flush=True)
        return 75
    if rc in (0, None) and trained():
        print("T324C_TRAINED", flush=True)
        return 0
    return rc if isinstance(rc, int) and rc not in (0, 75) else 1


def bad_clip(c: dict) -> bool:
    return bool(c.get("m_at_max") or c.get("v_at_max") or c.get("m_nan") or c.get("v_nan") or c.get("w_nonfinite"))


def nonfinite_ft(opt) -> int:
    """NaN/inf count over the tensors this optimizer updates itself (Codex r2 mid 1: the FT weight and, on the fused
    path, the factorizer are outside param_groups). One host sync."""
    import torch
    ts = [opt.ft] + ([opt.fused_model.ft_factor] if getattr(opt, "fused_model", None) is not None else [])
    return int(torch.stack([(~torch.isfinite(t)).sum() for t in ts]).sum().item())


def own_stamp() -> str:
    """sha256 over this stage's own tools (Codex r1 mid 3: a resume after they changed is not the same run)."""
    h = hashlib.sha256()
    for f in ("experiments/alphazero/t324_c_train.py", "experiments/alphazero/t324_c_run.sh"):
        h.update(f.encode())
        h.update((REPO / f).read_bytes())
    return h.hexdigest()


def stamp_problems() -> list[str]:
    starts = [r for r in records() if r.get("kind") == "start"]
    if not starts:
        return ["no start recorded"]
    bad = []
    if {r.get("code") for r in starts} != {B1_CODE}:
        bad.append("the trainer's code stamp differs from b1's in a start")
    if len({r.get("own") for r in starts}) != 1 or None in {r.get("own") for r in starts}:
        bad.append("this stage's own tools changed between starts")
    return bad


# ------------------------------------------------------------------------------------------------ finish (export)
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check_run(mine: dict, ref: dict, b1_epoch1: dict) -> list[str]:
    """Why the trained run is not Task 313's base recipe with the half moments, continuing b1's h; [] if it is."""
    bad = []
    a, b = mine.get("run_identity", {}), ref["run_identity"]
    diff = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    if [k for k in diff if k not in ALLOWED]:
        bad.append(f"run identity differs beyond the allowed keys: {[k for k in diff if k not in ALLOWED][:5]}")
    want = {"ft_state_half": True, "ft_half_scales": "25,34", "sfnn_fused_tail": True, "ft_warps": "4,4,16,4",
            "out": str(RUN)}
    if any(a.get(k) != v for k, v in want.items()):
        bad.append("the half / fast-path keys or the output")
    ca, cb = a.get("chunks") or [], b.get("chunks") or []
    strip = lambda c: (c["source"]["path"], c["source"]["size"], c["lo"], c["hi"])  # noqa: E731
    if len(ca) != len(cb) or [strip(x) for x in ca] != [strip(x) for x in cb] or \
            any(x["source"]["sha256"] not in (y["source"]["sha256"], "not-read:" + y["source"]["sha256"])
                for x, y in zip(ca, cb)):
        bad.append("the ranges read")
    h = mine.get("history", [])
    if len(h) != EPOCHS or mine.get("updates") != TOTAL or mine.get("planned_updates") != TOTAL or \
            ref.get("updates") != TOTAL:
        bad.append(f"epochs/updates {len(h)}/{mine.get('updates')}/{mine.get('planned_updates')}")
    for k, (e, r) in enumerate(zip(h, ref["history"])):
        if e.get("updates") != (k + 1) * E1 or r.get("updates") != (k + 1) * E1 or len(e.get("chunks", [])) != 200 or \
                e.get("partial_epoch") is not False or e.get("epoch") != k + 1 or \
                [c["chunk"] for c in e["chunks"] if "validation" in c] != \
                [c["chunk"] for c in r["chunks"] if "validation" in c]:
            bad.append(f"epoch {k + 1}: updates, ranges or validation points")
            break
    if h and h[0] != b1_epoch1:
        bad.append("epoch 1 is not b1's h")
    return bad


def finish() -> int:
    import t313_sfnn_full as t313
    nn = DATA / "eval_dirs" / NAME / "nn.bin"   # Codex r3 mid 6: the stamp AND the file (as t313.exported_ok)
    if (OUT / "exports.json").exists() and nn.exists() and \
            json.loads((OUT / "exports.json").read_text()).get(NAME) == sha256(nn):
        print(f"T324C_EXPORTED {NAME} (already)", flush=True)
        return 0
    if not trained():
        print("T324C_FINISH_REFUSED not trained", file=sys.stderr)
        return 3
    mine = json.loads((RUN / "history.json").read_text())
    bad = check_run(mine, json.loads(HIST.read_text()), json.loads((B1 / "h.history.json").read_text())["epoch1"])
    bad += stamp_problems()
    (OUT / "train_check.json").write_text(json.dumps({"problems": bad, "at": time.strftime("%F %T")}, indent=1))
    if bad:
        print(f"T324C_INCOMPLETE {bad[:3]}", flush=True)
        return 8
    model = DATA / "models" / NAME
    model.mkdir(parents=True, exist_ok=True)
    if not (RUN / "model_config.json").exists():   # the exporter builds the model from it (Codex r1 mid 1)
        bad.append("model_config.json is missing")
    elif json.loads((RUN / "model_config.json").read_text()) != json.loads((HIST.parent / "model_config.json").read_text()):
        bad.append("model_config.json is not Task 313's")
    if bad:
        (OUT / "train_check.json").write_text(json.dumps({"problems": bad, "at": time.strftime("%F %T")}, indent=1))
        print(f"T324C_INCOMPLETE {bad[:3]}", flush=True)
        return 8
    for f in ("nnue_final.pt", "history.json", "model_config.json"):
        if not (model / f).exists() or sha256(model / f) != sha256(RUN / f):
            shutil.copyfile(RUN / f, model / (f + ".part"))
            os.replace(model / (f + ".part"), model / f)
        if sha256(model / f) != sha256(RUN / f):
            raise RuntimeError(f"{f} differs after the copy")
    py = os.environ.get("VENV_PY", sys.executable)
    env = dict(os.environ, PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES="")
    logs = DATA / "logs"
    tmp = OUT / f"export_{NAME}"
    shutil.rmtree(tmp, ignore_errors=True)
    tool = REPO / "experiments/net_shape/export_sfnn.py"
    eng = DATA / t313.ENGINE[0]
    if sha256(eng) != t313.ENGINE[1]:
        raise RuntimeError(f"{eng} is not the gate's build")
    for cmd in (["export", "--model-dir", model, "--out", tmp],
                ["gate", "--model-dir", model, "--eval-dir", tmp, "--engine", eng, "--n", "300", "--cpus", "12-15"]):
        log = logs / f"{NAME}_{cmd[0]}_{time.strftime('%Y%m%d-%H%M%S')}.log"
        with open(log, "w") as f:
            r = subprocess.run([py, str(tool), *map(str, cmd)], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
        text = log.read_text(encoding="utf-8").splitlines()
        if r.returncode != 0 or (cmd[0] == "gate" and not (text and text[-1].startswith("SFNN_GATE_OK"))):
            print(f"T324C_EXPORT_FAILED {cmd[0]} ({log})", flush=True)
            return 9
        if cmd[0] == "export" and '"weights": "nnue_final.pt"' not in "\n".join(text):
            print(f"T324C_EXPORT_FAILED not nnue_final.pt ({log})", flush=True)
            return 9
    want = sha256(tmp / "nn.bin")
    dst = DATA / "eval_dirs" / NAME
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp / "nn.bin", dst / "nn.bin.part")
    if sha256(dst / "nn.bin.part") != want:
        raise RuntimeError("nn.bin differs after the copy")
    os.replace(dst / "nn.bin.part", dst / "nn.bin")
    p = OUT / "exports.json"
    p.with_suffix(".tmp").write_text(json.dumps({NAME: want}, indent=1))
    os.replace(p.with_suffix(".tmp"), p)
    print(f"T324C_EXPORTED {NAME} sha256={want}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ the loss lines
def trainer_clip_lines(log: Path) -> dict[int, dict]:
    d = {}
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            m = CLIP_RE.match(line)
            if m:
                d[int(m.group(1))] = {k: float(v) for k, v in (x.split("=") for x in m.group(2).split())}
    return d


def val_points(e: dict) -> dict:
    """An epoch's validation points: the chunk validations (key: chunk number from 1) and the epoch's end ('end')."""
    v = {c["chunk"] + 1: float(c["validation"]["val_loss"]) for c in e["chunks"] if "validation" in c}
    v["end"] = float(e["val_loss"])
    return v


def loss_label(mine: dict, ref: dict, clip_t: dict, clip_w: dict, clipped: bool, gate_line: float) -> dict:
    res: dict = {"lines": {"val_line": VAL_LINE, "gate_line_train": gate_line, "clip_every": CLIP_EVERY}}
    if clipped:
        res["label"], res["stops"] = "C_STOP_CLIP", ["C_STOP_CLIP"]
        res["clip"] = {"stopped_early": True, "first": sorted(s for s, c in clip_w.items() if bad_clip(c))[:5]}
        return res
    h, r = mine["history"], ref["history"]
    why = []
    if len(h) != EPOCHS:
        why.append(f"{len(h)} epochs")
    want = set(range(E1 + (CLIP_EVERY - E1 % CLIP_EVERY), TOTAL + 1, CLIP_EVERY))   # epochs 2-8 (epoch 1: b1)
    if not want <= set(clip_t) or not want <= set(clip_w):
        why.append(f"clip counts missing ({len(want - set(clip_t))} trainer, {len(want - set(clip_w))} wrapper)")
    if why:
        res["label"], res["why"] = "C_INCOMPLETE", why
        return res
    vals = [x for e in h for x in ([float(c["train_loss"]) for c in e["chunks"]] + list(val_points(e).values()))]
    refv = [x for e in r for x in ([float(c["train_loss"]) for c in e["chunks"]] + list(val_points(e).values()))]
    if not all(math.isfinite(x) for x in refv):
        res["label"], res["why"] = "C_INCOMPLETE", ["non-finite loss in Task 313's record"]
        return res
    stops = []
    if not all(math.isfinite(x) for x in vals):
        res["label"] = "C_STOP_NONFINITE"
        res["stops"] = ["C_STOP_NONFINITE"]
        return res
    bt = {s: c for s, c in clip_t.items() if s in want and bad_clip(c)}
    bw = {s: c for s, c in clip_w.items() if s in want and bad_clip(c)}
    res["clip"] = {"points": len(want), "trainer_bad": len(bt), "wrapper_bad": len(bw),
                   "v_max": max(clip_w[s]["v_max"] for s in want), "m_max": max(clip_w[s]["m_max"] for s in want)}
    if bt or bw:
        stops.append("C_STOP_CLIP")
    g = sum(float(h[0]["chunks"][k]["train_loss"]) - float(r[0]["chunks"][k]["train_loss"])
            for k in range(GATE_CHUNKS)) / GATE_CHUNKS
    res["gate"] = {"gap_1_24": g, "line": gate_line}
    if g > gate_line + EPS:
        stops.append("C_STOP_GATE")
    res["val"] = {}
    for k in range(1, EPOCHS):
        pm, pr = val_points(h[k]), val_points(r[k])
        if set(pm) != set(pr):
            res["label"], res["why"] = "C_INCOMPLETE", [f"epoch {k + 1} validation points differ"]
            return res
        for p in pm:
            res["val"][f"e{k + 1}_{p}"] = pm[p] - pr[p]          # all 29 points: described
    # the line (stats r1 high): the mean over epoch 8's distinct validations (its chunk validations but the last
    # chunk's, which is the end's measurement again, and the end) - the final eval's loss, not one point of the way
    pm, pr = val_points(h[-1]), val_points(r[-1])
    keys = [p for p in pr if p != 200]
    v8 = sum(pm[p] - pr[p] for p in keys) / len(keys)
    res["val_e8_mean"] = {"points": [str(p) for p in keys], "gap": v8, "line": VAL_LINE}
    if v8 > VAL_LINE + EPS:
        stops.append("C_STOP_VAL")
    # descriptions (not lines): epoch 1's points (seen in b1), the mean train-loss gap per epoch
    res["val_epoch1_seen"] = {str(p): val_points(h[0])[p] - val_points(r[0])[p] for p in val_points(h[0])}
    res["train_gap_per_epoch"] = [sum(float(a["train_loss"]) - float(b["train_loss"]) for a, b in
                                      zip(e["chunks"], f["chunks"])) / 200 for e, f in zip(h, r)]
    res["stops"] = stops
    res["label"] = "LOSS_PASS" if not stops else "+".join(stops)
    return res


def losses() -> dict:
    clipped = (OUT / "CLIPPED").exists()
    mine = json.loads((RUN / "history.json").read_text()) if trained() else {"history": []}
    gate = json.loads((STAGE_A / "t324_stage_a.json").read_text())["gate_line_train"]
    wl = {r["step"]: r for r in records() if r.get("kind") == "clip"}
    res = loss_label(mine, json.loads(HIST.read_text()), trainer_clip_lines(OUT / "train.log"), wl, clipped, gate)
    sp = stamp_problems()
    if sp and res["label"] != "C_STOP_CLIP":
        res["label"], res["why"] = "C_INCOMPLETE", sp
    if not clipped and trained():
        chk = OUT / "train_check.json"
        if not chk.exists() or json.loads(chk.read_text())["problems"]:
            res["label"], res["why"] = "C_INCOMPLETE", ["finish's checks did not pass (train_check.json)"]
    return res


def status(out: Path = OUT) -> dict:
    rs = records(out)
    steps = [r["step"] for r in rs if "step" in r]
    return {"last_step": max(steps) if steps else 0, "starts": sum(r.get("kind") == "start" for r in rs),
            "trained": trained(), "clipped": (out / "CLIPPED").exists(), "pause": (out / "PAUSE").exists(),
            "exported": (out / "exports.json").exists()}


# ------------------------------------------------------------------------------------------------ selftest
def selftest() -> None:
    import copy
    import tempfile
    ref = json.loads(HIST.read_text())
    assert ref["updates"] == TOTAL and ref["history"][0]["updates"] == E1 and len(ref["history"]) == EPOCHS
    n_val = sum(len(val_points(e)) for e in ref["history"][1:])
    assert n_val == 29, n_val                                         # 22 chunk validations + 7 ends in epochs 2-8
    a = trainer_args()
    assert a[a.index("--stop-file") + 1] == str(stop_file())
    import t324_b1 as b1
    assert b1.code_stamp() == B1_CODE, "the trainer or b1's tools changed since b1 ran"
    mine = copy.deepcopy(ref)
    ri = mine["run_identity"]
    ri.update(out=str(RUN), sfnn_fused_tail=True, ft_warps="4,4,16,4", ft_state_half=True, ft_half_scales="25,34")
    for c in ri["chunks"]:
        c["source"]["sha256"] = "not-read:" + c["source"]["sha256"]
    e1 = mine["history"][0]
    assert check_run(mine, ref, e1) == []
    bad = copy.deepcopy(mine)
    bad["run_identity"]["lr"] = 6.00001e-5
    assert "beyond" in check_run(bad, ref, e1)[0]
    bad = copy.deepcopy(mine)
    bad["history"][3]["updates"] += 1
    assert check_run(bad, ref, e1) and check_run(mine, ref, ref["history"][1]) == ["epoch 1 is not b1's h"]
    bad = copy.deepcopy(mine)
    bad["run_identity"]["chunks"][5]["hi"] += 1
    assert check_run(bad, ref, e1) == ["the ranges read"]
    # the loss lines on made-up records
    want = range(E1 + (CLIP_EVERY - E1 % CLIP_EVERY), TOTAL + 1, CLIP_EVERY)
    ok = {"m_at_max": 0, "v_at_max": 0, "m_nan": 0, "v_nan": 0, "m_max": 3e-4, "v_max": 3e-7}
    ct = {s: dict(ok) for s in want}
    cw = {s: dict(ok) for s in want}
    L = lambda m, t=ct, w=cw, c=False: loss_label(m, ref, t, w, c, 1.644e-4)["label"]  # noqa: E731
    assert L(mine) == "LOSS_PASS"
    m2 = copy.deepcopy(mine)
    m2["history"][4]["chunks"][95]["validation"]["val_loss"] += 1e-3              # epochs 2-7: described only
    assert L(m2) == "LOSS_PASS"
    m2 = copy.deepcopy(mine)
    e8 = m2["history"][7]
    assert [c["chunk"] + 1 for c in e8["chunks"] if "validation" in c] == [8, 72, 136, 200]
    for c in e8["chunks"]:
        if "validation" in c and c["chunk"] + 1 != 200:
            c["validation"]["val_loss"] += VAL_LINE
    e8["val_loss"] += VAL_LINE                                                     # the mean on the line: passes
    assert L(m2) == "LOSS_PASS"
    e8["val_loss"] += 4e-9
    assert L(m2) == "C_STOP_VAL"
    m2 = copy.deepcopy(mine)
    m2["history"][7]["chunks"][199]["validation"]["val_loss"] += 1.0              # chunk 200 = the end: not counted
    assert L(m2) == "LOSS_PASS"
    m2 = copy.deepcopy(mine)
    m2["history"][7]["val_loss"] += 1.0001e-3                                      # one of four points: mean > line
    assert L(m2) == "C_STOP_VAL"
    m2 = copy.deepcopy(mine)
    m2["history"][0]["val_loss"] += 1e-3                                           # epoch 1: described only
    assert L(m2) == "LOSS_PASS"
    m2 = copy.deepcopy(mine)
    for k in range(GATE_CHUNKS):
        m2["history"][0]["chunks"][k]["train_loss"] += 2e-4
    assert L(m2) == "C_STOP_GATE"
    m2 = copy.deepcopy(mine)
    m2["history"][6]["chunks"][7]["train_loss"] = float("nan")
    assert L(m2) == "C_STOP_NONFINITE"
    t2 = dict(ct)
    t2[5_000_000] = dict(ok, v_at_max=1)
    assert L(mine, t=t2) == "C_STOP_CLIP"
    w2 = dict(cw)
    del w2[9_000_000]
    assert L(mine, w=w2) == "C_INCOMPLETE"
    assert loss_label(mine, ref, ct, cw, True, 1.644e-4)["label"] == "C_STOP_CLIP"
    m2 = copy.deepcopy(mine)
    m2["history"] = m2["history"][:7]
    assert L(m2) == "C_INCOMPLETE"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        (p / "train.jsonl").write_text(json.dumps({"kind": "clip", "step": 1000}) + "\n" + '{"kind": "cl')
        assert len(records(p)) == 1 and status(p)["last_step"] == 1000
        (p / "train.log").write_text("FT_HALF_CLIP updates=4000 m_at_max=0 m_nan=0 m_max=1e-4 v_at_max=0 v_nan=0 "
                                     "v_max=2e-7\nother\n")
        assert trainer_clip_lines(p / "train.log")[4000]["v_max"] == 2e-7
    assert bad_clip({"m_nan": 1}) and bad_clip({"w_nonfinite": 2}) and not bad_clip(ok)
    assert len(own_stamp()) == 64
    import torch

    class _M:
        ft_factor = torch.nn.Parameter(torch.zeros(3, 2))

    class _O:
        ft = torch.nn.Parameter(torch.zeros(4, 2))
        fused_model = _M()
    o = _O()
    assert nonfinite_ft(o) == 0
    with torch.no_grad():
        o.ft[1, 0] = float("nan")
        o.fused_model.ft_factor[2, 1] = float("inf")
    assert nonfinite_ft(o) == 2
    o.fused_model = None
    assert nonfinite_ft(o) == 1
    print("T324C_SELFTEST_OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "finish", "losses", "status", "trained", "selftest"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
        return 0
    if a.cmd == "status":
        print("T324C_STATUS " + json.dumps(status()), flush=True)
        return 0
    if a.cmd == "trained":                     # exit 0 when the eight epochs are recorded (the run script skips run)
        return 0 if trained() else 1
    if a.cmd == "prepare":
        return prepare()
    if a.cmd == "finish":
        return finish()
    if a.cmd == "losses":
        r = losses()
        (OUT / "t324c_loss.json").write_text(json.dumps(r, indent=1))
        print(f"T324C_LOSS {r['label']}", flush=True)
        return 0
    return run()


if __name__ == "__main__":
    sys.exit(main())
