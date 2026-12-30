#!/usr/bin/env python3
"""Task 305: write a trained QAT checkpoint of the new shapes as a YaneuraOu nn.bin, and gate it on the engine.

  export_shapes.py export --model-dir D [--weights nnue_final.pt] --out EVAL_DIR
  export_shapes.py gate --model-dir D [--weights ...] --eval-dir EVAL_DIR --engine BIN [--n 300]
  export_shapes.py selftest --builds BUILD_DIR      (CPU: random fd-512 HalfKA_hm2 and fd-1024 HalfKP models)

Shapes: HalfKA_hm2 512x2-8-96 (model_config halfka_hm) and HalfKP 1024x2-8-96 (and the other HalfKP shapes of
trainer/yane_nnue_shapes.SHAPES). The table is the factorizer-folded one (trainer.nnue.fold_ft_factor); for
HalfKA_hm2 its first 73305 rows are already YaneuraOu's rows (trainer/halfka_hm.py); for HalfKP the tied binbo rows
are scattered through the verified remap (trainer/yane_index_map.build_remap), and tied duplicates must agree.
The quantization is the trainer's (quantize_qat_ft / quantize_qat_layers, the grids of the fake quant).

The gate: engine eval (`e` after `position`, FV_SCALE 16, 1 thread) == the Python integer forward on the written
file with the rows read from the board (trainer/yane_index_map.yane_active or trainer/halfka_hm.yane_active_hm),
on every position, and no hash warning from the engine. Also prints the gap to the float model (x scale_cp).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]

import cshogi  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from trainer import halfka_hm as hm  # noqa: E402
from trainer import kp  # noqa: E402
from trainer import yane_index_map as ym  # noqa: E402
from trainer import yane_nnue_shapes as ys  # noqa: E402
from trainer.binbo_to_yane import build_collapse_map  # noqa: E402
from trainer.nnue import (QATSharedNNUE, fold_ft_factor, quantize_qat_ft, quantize_qat_layers,  # noqa: E402
                          tied_embedding_weight)


def load(model_dir: Path, weights: str):
    config = json.loads((model_dir / "model_config.json").read_text())
    if not (config.get("qat") and config.get("qat_tie")) or int(config.get("stacks", 1)) != 1 or config.get("vm"):
        raise SystemExit("needs a single-stack tied QAT model without vm")
    state = torch.load(model_dir / weights, map_location="cpu")
    return config, state


def shape_of(config) -> tuple[str, int, int, int]:
    feature = "halfkahm2" if config.get("halfka_hm") else "halfkp"
    fd, h1 = int(config["feature_dim"]), int(config["hidden_dim"])
    h2 = int(config.get("hidden_dim2", h1))
    return feature, fd, h1, h2


def deployed_table(config, state) -> torch.Tensor:
    """The float table in YaneuraOu's row order, [kInputDimensions, fd] (before quantization)."""
    w = fold_ft_factor(state)["feature_transform.weight"]
    if config.get("halfka_hm"):
        if w.shape[0] != hm.HM_TOTAL + 1 or int(config["total_features"]) != hm.HM_TOTAL:
            raise SystemExit("not a HalfKA_hm2 table")
        return w[:hm.HM_DIM]
    wb = tied_embedding_weight(w, build_collapse_map())                 # [176744, fd], side rows 0
    R = torch.from_numpy(ym.build_remap())
    valid = R >= 0
    y = torch.zeros((ym.YANE_KIN, w.shape[1]), dtype=w.dtype)
    y[R[valid]] = wb[:kp.VIEW_DIM][valid[:kp.VIEW_DIM]]
    if not torch.equal(y[R[valid]], wb[:kp.VIEW_DIM][valid[:kp.VIEW_DIM]]):
        raise SystemExit("tied rows that share a YaneuraOu slot differ")
    return y


def build_net(config, state):
    feature, fd, h1, h2 = shape_of(config)
    spec = ys.architecture(feature, fd, h1, h2)
    q = quantize_qat_ft({"feature_transform.weight": deployed_table(config, state), "ft_bias": state["ft_bias"]})
    L = quantize_qat_layers(state, float(config["scale_cp"]))
    layers = [dict(bias=L["b0"], weight=L["w0"]), dict(bias=L["b1"], weight=L["w1"]), dict(bias=L["b2"], weight=L["w2"])]
    return spec, ys.assemble(spec, q["ft_bias"], q["emb"], layers)


def export(model_dir: Path, weights: str, out: Path) -> dict:
    config, state = load(model_dir, weights)
    spec, net = build_net(config, state)
    out.mkdir(parents=True, exist_ok=True)
    n = ys.write(str(out / "nn.bin"), net)
    info = dict(model_dir=str(model_dir), weights=weights, shape=list(shape_of(config)), bytes=n,
                arch=spec["arch"].decode())
    (out / "export.json").write_text(json.dumps(info, indent=1))
    print("EXPORTED " + json.dumps(info))
    return info


def float_model(config, state) -> QATSharedNNUE:
    feature, fd, h1, h2 = shape_of(config)
    hmode = feature == "halfkahm2"
    m = QATSharedNNUE(total_features=hm.HM_TOTAL if hmode else kp.CANONICAL_SHARED_TOTAL, feature_dim=fd,
                      hidden_dim=h1, hidden_dim2=h2, factorize="ft_factor" in state, fake_quant=True,
                      scale_cp=float(config["scale_cp"]),
                      tie_collapse_map=hm.build_collapse_map() if hmode else build_collapse_map(),
                      **(dict(halfka_hm=True) if hmode else {}))
    m.load_state_dict(state)
    return m.eval()


def positions(n: int, seed: int):
    rng = random.Random(seed)
    out = [s for s in ym.TEST_SFENS if len(kp.canonical_shared_halves(cshogi.Board(s))[1]) == 38]
    while len(out) < n:
        b = cshogi.Board()
        for _ in range(rng.randrange(0, 180)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if list(b.legal_moves) and not b.is_check():
            out.append(b.sfen())
    return out


def engine_evals(engine: Path, eval_dir: Path, sfens, log: Path, cpus: str):
    cmd = ["usi", "setoption name Threads value 1", "setoption name USI_Hash value 16",
           "setoption name BookFile value no_book", f"setoption name EvalDir value {eval_dir.resolve()}",
           "setoption name FV_SCALE value 16", "isready"]
    for s in sfens:
        cmd += [f"position sfen {s}", "e"]
    cmd.append("quit")
    r = subprocess.run(["taskset", "-c", cpus, "nice", "-n", "19", str(engine)], input="\n".join(cmd) + "\n",
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    log.write_text(r.stdout)
    if r.returncode != 0 or "readyok" not in r.stdout or re.search(r"error|mismatch|failed|No such option",
                                                                    r.stdout, re.I):
        raise SystemExit(f"engine load/protocol failed: {log}")
    v = [int(x) for x in re.findall(r"^eval = (-?\d+)\s*$", r.stdout, re.M)]
    if len(v) != len(sfens):
        raise SystemExit(f"{len(v)} evals for {len(sfens)} positions: {log}")
    return v


FLOAT_GAP_MEAN_MAX = 5.0   # cp: the export vs the trainer's float model, mean over the gate's positions
FLOAT_GAP_ONE_MAX = 20.0   # cp: one position's gap; at most 1% of the positions may be above it


def gate(model_dir: Path, weights: str, eval_dir: Path, engine: Path, n: int, seed: int, cpus: str) -> dict:
    config, state = load(model_dir, weights)
    feature, fd, h1, h2 = shape_of(config)
    spec = ys.architecture(feature, fd, h1, h2)
    net = ys.parse(str(eval_dir / "nn.bin"), spec)
    sfens = positions(n, seed)
    eng = engine_evals(engine, eval_dir, sfens, eval_dir / "gate_engine.log", cpus)
    py = []
    for s in sfens:
        b = cshogi.Board(s)
        rows = hm.yane_active_hm(b) if feature == "halfkahm2" else tuple(sorted(x) for x in ym.yane_active(b))
        py.append(ys.int_forward(net, *rows))
    m = float_model(config, state)
    own, opp = zip(*(kp.canonical_shared_halves(cshogi.Board(s)) for s in sfens))
    with torch.no_grad():
        f = m(torch.tensor([list(o) for o in own]).reshape(-1), torch.arange(0, 39 * len(sfens), 39),
              torch.tensor([list(o) for o in opp]).reshape(-1), torch.arange(0, 38 * len(sfens), 38))
    gap = np.abs(np.array(eng) - f.numpy() * float(config["scale_cp"]))
    res = dict(shape=[feature, fd, h1, h2], n=len(sfens), mismatch=sum(a != b for a, b in zip(eng, py)),
               nonzero=sum(v != 0 for v in eng), distinct=len(set(eng)), float_gap_mean=round(float(gap.mean()), 3),
               float_gap_max=round(float(gap.max()), 3), float_gap_over=int((gap > FLOAT_GAP_ONE_MAX).sum()))
    # The engine and the Python forward read the same nn.bin, so a wrong export (rows, folding, quantization) would
    # pass that comparison; the float model is the trainer's own (its factorizer and its HalfKP -> HalfKA_hm2 rows),
    # independent of the export: its eval must be within FLOAT_GAP_MEAN_MAX cp on average, and the evals must not be
    # degenerate (the random-model selftest gaps were 0.66 / 0.64 cp).
    # ... and at most 1% of the positions more than FLOAT_GAP_ONE_MAX cp off (a mean can hide a wrong king square or
    # piece row that only some positions use)
    res["ok"] = (res["mismatch"] == 0 and res["float_gap_mean"] <= FLOAT_GAP_MEAN_MAX and res["distinct"] >= len(sfens) // 2
                 and res["float_gap_over"] <= len(sfens) // 100)
    (eval_dir / "gate.json").write_text(json.dumps(res, indent=1))
    print(("SHAPE_GATE_OK " if res["ok"] else "SHAPE_GATE_NG ") + json.dumps(res))
    return res


def selftest(builds: Path, cpus: str) -> int:
    """Random (untrained) models at the engine widths: export, then the gate on the engine builds."""
    ok = True
    with tempfile.TemporaryDirectory(prefix="t305-export-") as tmp:
        for feature, fd, exe in (("halfkahm2", 512, "halfkahm2_512x2_8_96-linux-avx2"),
                                 ("halfkp", 1024, "halfkp_1024x2_8_96-linux-avx2")):
            d = Path(tmp) / feature
            d.mkdir()
            torch.manual_seed(305)
            hmode = feature == "halfkahm2"
            m = QATSharedNNUE(total_features=hm.HM_TOTAL if hmode else kp.CANONICAL_SHARED_TOTAL, feature_dim=fd,
                              hidden_dim=8, hidden_dim2=96, factorize=True, fake_quant=True, scale_cp=600.0,
                              tie_collapse_map=hm.build_collapse_map() if hmode else build_collapse_map(),
                              **(dict(halfka_hm=True) if hmode else {}))
            with torch.no_grad():
                m.ft_factor.normal_(0, 0.01)
                m.ft_bias.uniform_(0.0, 0.3)
                m.l0.bias.uniform_(0.0, 0.5)
                m.l1.bias.uniform_(0.0, 0.5)
            torch.save(m.state_dict(), d / "nnue_final.pt")
            cfg = dict(qat=True, qat_tie=True, total_features=m.feature_transform.weight.shape[0] - 1,
                       feature_dim=fd, hidden_dim=8, hidden_dim2=96, scale_cp=600.0, factorize=True)
            if hmode:
                cfg["halfka_hm"] = True
            (d / "model_config.json").write_text(json.dumps(cfg))
            export(d, "nnue_final.pt", d / "eval")
            r = gate(d, "nnue_final.pt", d / "eval", builds / exe, 120, 3051, cpus)
            ok &= r["ok"] and r["distinct"] > 10
    print("EXPORT_SELFTEST_OK" if ok else "EXPORT_SELFTEST_NG")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--model-dir", required=True)
    e.add_argument("--weights", default="nnue_final.pt")
    e.add_argument("--out", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--model-dir", required=True)
    g.add_argument("--weights", default="nnue_final.pt")
    g.add_argument("--eval-dir", required=True)
    g.add_argument("--engine", required=True)
    g.add_argument("--n", type=int, default=300)
    g.add_argument("--seed", type=int, default=3052)
    g.add_argument("--cpus", default="24-27")
    s = sub.add_parser("selftest")
    s.add_argument("--builds", required=True)
    s.add_argument("--cpus", default="24-27")
    a = ap.parse_args()
    if a.cmd == "export":
        export(Path(a.model_dir), a.weights, Path(a.out))
        return 0
    if a.cmd == "gate":
        return 0 if gate(Path(a.model_dir), a.weights, Path(a.eval_dir), Path(a.engine), a.n, a.seed,
                         a.cpus)["ok"] else 1
    return selftest(Path(a.builds), a.cpus)


if __name__ == "__main__":
    raise SystemExit(main())
