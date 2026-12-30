#!/usr/bin/env python3
"""Task 305 §1.5: the fused GPU path (--fused-ft) after the --halfka-hm edits (needs the GPU; a few minutes).

  python experiments/net_shape/fused_check.py --scratch DIR --ref COMMIT [--rows 4000000] [--builds BUILD_DIR]

The command is Task 295's DK_s1 base (t295_teacher_dl.base_args) with only the rows cut to the first `rows` rows of
DK's first file (one range, one epoch) and the output in the scratch directory:

  0. The fused path's unit tests on the GPU: trainer/test_ft_fused.py (HalfKP 64: one update against a float64
     oracle, the tensor path, repeats) and trainer/test_ft_fused_shapes.py (HalfKA_hm2 512 and HalfKP 1024: the same
     weights and batches on the fused and the tensor path, the first forward the same bits, three updates agree to the
     order of the sums, the same rows move, two fused runs bit-identical). All must pass and none may be skipped.
  1. HalfKP, the reference tree (git archive of --ref: trainer/ and experiments/alphazero/) twice, and this tree
     once. The fused path repeats bit for bit (step 0), so the two reference runs must be identical (nnue_final.pt
     tensors and the numeric history) and this tree's run must be identical to them (FUSED_SAME); anything else stops.
  2. HalfKA_hm2 (+ --halfka-hm), HalfKP 1024 (--feature-dim 1024), SFNN 512 (Task 307) and SFNN 1536 (stage 4: a width that
     is not a power of two, the masked kernels), each fused and without --fused-ft (the dense
     path): both train, the losses are finite, and the fused validation loss is within REL_TOL of the dense one (a
     smoke test of the whole run; the agreement of the updates is step 0's).

The scratch directory is tied to this check's inputs (the trainer files' sha256, --ref, --rows, the command):
stamp.json is written on the first run, and a later run with other inputs stops (use a new scratch directory), so
that a pass is never made of runs of other code.
  3. A short finish (Task 295's DK_s1 finish, --max-steps 300) on each fused base of step 2, then
     experiments/net_shape/export_shapes.py export + gate on the engine builds (--builds): engine == Python.

Prints FUSED_CHECK_OK at the end, or stops at the first failure. Writes DIR/fused_check.json.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "experiments/alphazero")]

REL_TOL = 0.005   # fused vs dense validation loss (the same sums in another order; Task 276 saw 1e-4 relative)
ENGINES = {"HM": "halfkahm2_512x2_8_96-linux-avx2", "W": "halfkp_1024x2_8_96-linux-avx2",
           "S": "SFNN_halfkahm2_512_15_32_k3k3-linux-avx2", "S15": "SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2"}
EXTRA = {"HM": ["--halfka-hm"], "W": ["--feature-dim", "1024"],
         "S": ["--halfka-hm", "--sfnn", "--feature-dim", "512"],      # S: Task 307 (SFNN 512)
         "S15": ["--halfka-hm", "--sfnn", "--feature-dim", "1536"]}   # S15: stage 4 (SFNN 1536, the masked kernels)
EXPORT_TOOL = {"HM": "export_shapes.py", "W": "export_shapes.py", "S": "export_sfnn.py", "S15": "export_sfnn.py"}


def replace(args, flag, value):
    a = [str(x) for x in args]
    if a.count(flag) != 1:
        raise SystemExit(f"expected one {flag}")
    a[a.index(flag) + 1] = str(value)
    return a


def train(tree: Path, out: Path, argv: list, log: Path, py: str) -> None:
    env = dict(os.environ, PYTHONPATH=str(tree))
    out.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run([py, "-m", "trainer.train_nnue", "--out", str(out), *map(str, argv)], cwd=tree, env=env,
                           stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"training failed: {log}")
    (out / "train_state.pt").unlink(missing_ok=True)


def history(out: Path) -> list:
    h = json.loads((out / "history.json").read_text())
    return [{k: v for k, v in e.items() if isinstance(v, (int, float)) and "time" not in k and "sec" not in k}
            for e in h["history"]]


def tensors(out: Path) -> dict:
    import torch
    sd = torch.load(out / "nnue_final.pt", map_location="cpu", weights_only=False)
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    return {k: v for k, v in sd.items() if hasattr(v, "dtype")}


def max_gap(a: dict, b: dict) -> float:
    if sorted(a) != sorted(b):
        return math.inf
    return max(float((a[k].double() - b[k].double()).abs().max()) if a[k].numel() else 0.0 for k in a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--ref", required=True, help="the commit of the reference tree (before the shape edits)")
    ap.add_argument("--rows", type=int, default=4_000_000)
    ap.add_argument("--builds", default=None)
    ap.add_argument("--stamp-only", action="store_true", help="build the inputs' stamp, print it and stop (no GPU)")
    ap.add_argument("--kinds", default="HM,W,S", help="the new shapes of steps 2 and 3 (HM, W, S: Tasks 305 and 307's "
                    "shared check; S15: stage 4's SFNN 1536, in its own --scratch so it cannot hold the others back)")
    a = ap.parse_args()
    import std_frame
    import t295_teacher_dl as t295
    _repo, data, *_ = std_frame.paths()
    py = os.environ.get("VENV_PY", sys.executable)
    names = [k for k in a.kinds.split(",") if k]
    if not names or any(k not in EXTRA for k in names):
        raise SystemExit(f"--kinds: some of {sorted(EXTRA)}")
    kinds = {k: EXTRA[k] for k in names}
    s = Path(a.scratch)
    s.mkdir(parents=True, exist_ok=True)
    ref = s / "ref_tree"
    if not ref.exists():
        blob = subprocess.run(["git", "-C", str(REPO), "archive", a.ref, "trainer", "experiments/alphazero"],
                              check=True, stdout=subprocess.PIPE).stdout
        tarfile.open(fileobj=io.BytesIO(blob)).extractall(ref)
        (ref / "target/release").mkdir(parents=True)
        os.symlink(REPO / "target/release/binbo-shogi", ref / "target/release/binbo-shogi")
    import hashlib
    trainer_sha = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted((REPO / "trainer").rglob("*.py")) if "__pycache__" not in p.parts}
    dk_file = data / t295.slice_info(data)["dk"]["files"][0]["file"]
    base = replace(t295.base_args(data, "DK_s1"), "--psv-chunks", f"{dk_file}:0:{a.rows}")
    base = replace(base, "--epochs", 1)
    fin_cmd = [str(x) for x in t295.fin_args(data, "DK_s1")]
    tools = {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in
             ("experiments/net_shape/export_shapes.py", "experiments/net_shape/export_sfnn.py",
              "experiments/net_shape/fused_check.py")}
    def file_stamps(args):
        """size and mtime of every existing file an argument names (data, caches, the manifest)."""
        out = {}
        for x in args:
            for part in str(x).split(","):
                q = Path(part.rsplit(":", 2)[0] if part.count(":") >= 2 else part)
                if q.is_file():
                    st = q.stat()
                    out[str(q)] = [st.st_size, st.st_mtime_ns]
        return out
    engines = {n: hashlib.sha256((Path(a.builds) / n).read_bytes()).hexdigest() for n in ENGINES.values()} if a.builds else {}
    stamp = dict(trainer=trainer_sha, tools=tools, ref=a.ref, rows=a.rows, base=[str(x) for x in base], fin=fin_cmd,
                 extra=kinds, builds=a.builds, fin_steps=300, inputs=file_stamps([*base, *fin_cmd]), engines=engines,
                 decoder=hashlib.sha256((REPO / "target/release/binbo-shogi").read_bytes()).hexdigest())
    if a.stamp_only:
        print(json.dumps({k: (len(v) if isinstance(v, (dict, list)) else v) for k, v in stamp.items()}))
        print("FUSED_STAMP_ONLY", flush=True)
        return 0
    sp = s / "stamp.json"
    if sp.exists() and json.loads(sp.read_text()) != stamp:
        raise SystemExit(f"FUSED_NG {sp} is of other inputs (code, --ref, --rows or the command): use a new --scratch")
    sp.write_text(json.dumps(stamp, indent=1))
    res = {}
    # 0. the unit tests of the fused path on the GPU
    r = subprocess.run([py, "-m", "unittest", "-v", "trainer.test_ft_fused", "trainer.test_ft_fused_shapes"], cwd=REPO,
                       env=dict(os.environ, PYTHONPATH=str(REPO)), capture_output=True, text=True)
    if r.returncode == 0 and "S15" in kinds:          # stage 4's masked kernels (not under trainer/: Tasks 305 / 307)
        r2 = subprocess.run([py, "-m", "unittest", "-v", "experiments.net_shape.test_fused_1536"], cwd=REPO,
                            env=dict(os.environ, PYTHONPATH=str(REPO)), capture_output=True, text=True)
        r = subprocess.CompletedProcess(r2.args, r2.returncode, r.stdout + r2.stdout, r.stderr + r2.stderr)
    (s / "unittest.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or "skipped" in (r.stdout + r.stderr) or "\nOK" not in r.stderr:
        raise SystemExit(f"FUSED_NG the fused unit tests failed or were skipped: {s / 'unittest.log'}")
    print("FUSED_UNITTEST_OK", flush=True)
    # 1. HalfKP: reference twice, this tree once
    runs = {"refA": ref, "refB": ref, "new": REPO}
    for name, tree in runs.items():
        out = s / f"hp_{name}"
        if not (out / "nnue_final.pt").exists():
            train(tree, out, base, s / f"hp_{name}.log", py)
    t = {n: tensors(s / f"hp_{n}") for n in runs}
    h = {n: history(s / f"hp_{n}") for n in runs}
    ref_gap, new_gap = max_gap(t["refA"], t["refB"]), max_gap(t["new"], t["refA"])
    ref_same = ref_gap == 0.0 and h["refA"] == h["refB"]
    new_same = new_gap == 0.0 and h["new"] == h["refA"]
    res["halfkp"] = dict(ref_gap=ref_gap, new_gap=new_gap, ref_same=ref_same, new_same=new_same,
                         val=[h[n][-1].get("val_loss") for n in runs])
    if not (ref_same and new_same):
        raise SystemExit(f"FUSED_NG HalfKP: the runs are not all bit-identical {res['halfkp']}")
    print("FUSED_SAME " + json.dumps(res["halfkp"]), flush=True)
    # 2. the new shapes, fused and dense
    for kind, extra in kinds.items():
        for path in ("fused", "dense"):
            argv = base + extra if path == "fused" else [x for x in base if x != "--fused-ft"] + extra
            out = s / f"{kind}_{path}"
            if not (out / "nnue_final.pt").exists():
                train(REPO, out, argv, s / f"{kind}_{path}.log", py)
        vf, vd = (history(s / f"{kind}_{p}")[-1].get("val_loss") for p in ("fused", "dense"))
        ok = all(v is not None and math.isfinite(v) for v in (vf, vd)) and abs(vf - vd) <= REL_TOL * abs(vd)
        res[kind] = dict(val_fused=vf, val_dense=vd, rel=abs(vf - vd) / abs(vd) if vd else None)
        if not ok:
            raise SystemExit(f"FUSED_NG {kind}: {res[kind]}")
        print(f"FUSED_SHAPE_OK {kind} {json.dumps(res[kind])}", flush=True)
    # 3. a short finish on each fused base, then export and the engine gate
    if a.builds:
        fin = fin_cmd
        for kind, extra in kinds.items():
            argv = replace(fin, "--init-weights", s / f"{kind}_fused" / "nnue_final.pt") + extra + ["--max-steps", "300"]
            out = s / f"{kind}_fin"
            if not (out / "nnue_final.pt").exists():
                train(REPO, out, argv, s / f"{kind}_fin.log", py)
            ev = s / f"{kind}_eval"
            for cmd in (["export", "--model-dir", out, "--out", ev],
                        ["gate", "--model-dir", out, "--eval-dir", ev, "--engine", Path(a.builds) / ENGINES[kind],
                         "--n", "200"]):
                r = subprocess.run([py, str(REPO / "experiments/net_shape" / EXPORT_TOOL[kind]), *map(str, cmd)],
                                   cwd=REPO, env=dict(os.environ, PYTHONPATH=str(REPO)), capture_output=True, text=True)
                (s / f"{kind}_{cmd[0]}.log").write_text(r.stdout + r.stderr)
                if r.returncode != 0:
                    raise SystemExit(f"FUSED_NG {kind} {cmd[0]}: {s / f'{kind}_{cmd[0]}.log'}")
            res[f"{kind}_gate"] = (s / f"{kind}_gate.log").read_text().strip().splitlines()[-1]
            print(f"FUSED_EXPORT_OK {kind}", flush=True)
    (s / "fused_check.json").write_text(json.dumps(res, indent=1))
    print("FUSED_CHECK_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
