#!/usr/bin/env python3
"""Task 305 stage 2: write a trained (or random) trainer.sfnn.QATSFNN as YaneuraOu's SFNN nn.bin, and gate it.

  export_sfnn.py export --model-dir D [--weights nnue_final.pt] --out EVAL_DIR
  export_sfnn.py gate --model-dir D [--weights ...] --eval-dir EVAL_DIR [--engine BIN] [--n 300]
  export_sfnn.py selftest [--fd 128] [--builds BUILD_DIR]   (random models; the engine part only with --builds)

The table is the factorizer-folded HalfKA_hm2 table (its first 73305 rows are YaneuraOu's rows), quantized on the
FT grids; the nine stacks' layers on the hidden / output grids (trainer.sfnn.quantize_sfnn_layers); the file is
trainer/yane_sfnn.py's. The gate: (1) the Python integer forward of the written file (trainer/yane_sfnn.int_forward,
the rows and the stack read from the board) == the trainer's fake-quant forward on the same positions, truncated as
the engine (logit * scale_cp * FV_SCALE == fc_2 + skip, exactly); (2) with --engine, the engine's eval == (1).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/net_shape")]

import cshogi  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from trainer import halfka_hm as hm  # noqa: E402
from trainer import kp  # noqa: E402
from trainer import yane_sfnn as sf  # noqa: E402
from trainer.nnue import QAT_FT_B_SCALE, QAT_FT_W_SCALE, QAT_I16_LIM, fold_ft_factor  # noqa: E402
from trainer.sfnn import QATSFNN, quantize_sfnn_layers  # noqa: E402


def load(model_dir: Path, weights: str):
    config = json.loads((model_dir / "model_config.json").read_text())
    if not config.get("sfnn"):
        raise SystemExit("not an SFNN model (model_config sfnn)")
    return config, torch.load(model_dir / weights, map_location="cpu")


FT_LIM = 16383   # the engine doubles the FT weights and biases on read (scale_weights): they must stay int16 after it


def q32(t: torch.Tensor, scale: float, lim: int, dtype) -> np.ndarray:
    """The trainer's fake quantization grid exactly (float32 round(t * scale), clamp; nnue._fake_quant), so the
    written ints are the ones the trainer's forward used (float64 rounding moved a few)."""
    return torch.clamp(torch.round(t.float() * scale), -lim, lim).to(torch.int64).numpy().astype(dtype)


def buckets_of(config) -> str:
    return config.get("sfnn_buckets", "k3k3")


def build_net(config, state) -> dict:
    w = fold_ft_factor(state)["feature_transform.weight"]
    if w.shape[0] != hm.HM_TOTAL + 1:
        raise SystemExit("not a HalfKA_hm2 table")
    fd = int(config["feature_dim"])
    ft_w = q32(w[:hm.HM_DIM], QAT_FT_W_SCALE, QAT_I16_LIM, np.int16)
    ft_b = q32(state["ft_bias"], QAT_FT_B_SCALE, QAT_I16_LIM, np.int16)
    big = int(max(np.abs(ft_w.astype(np.int32)).max(), np.abs(ft_b.astype(np.int32)).max()))
    if big > FT_LIM:
        raise SystemExit(f"an FT int {big} > {FT_LIM}: the engine's doubling would overflow int16")
    net = dict(fd=fd, ft_bias=ft_b, ft_w=ft_w.reshape(hm.HM_DIM, fd),
               stacks=quantize_sfnn_layers(state, float(config["scale_cp"])))
    if buckets_of(config) != "k3k3":            # Task 337 (absent = k3k3, the file's bytes as before)
        net["buckets"] = buckets_of(config)
    return net


def export(model_dir: Path, weights: str, out: Path) -> dict:
    config, state = load(model_dir, weights)
    out.mkdir(parents=True, exist_ok=True)
    n = sf.write(str(out / "nn.bin"), build_net(config, state))
    info = dict(model_dir=str(model_dir), weights=weights, fd=int(config["feature_dim"]), bytes=n)
    (out / "export.json").write_text(json.dumps(info, indent=1))
    print("SFNN_EXPORTED " + json.dumps(info))
    return info


def float_model(config, state) -> QATSFNN:
    m = QATSFNN(feature_dim=int(config["feature_dim"]), fake_quant=True, scale_cp=float(config["scale_cp"]),
                factorize="ft_factor" in state, buckets=buckets_of(config))
    m.check_buckets(state, "the checkpoint")
    m.load_state_dict(state)
    return m.eval()


def model_evals(m: QATSFNN, sfens) -> np.ndarray:
    """The trainer's forward, as the engine's integer output (fc_2 + skip) before / FV_SCALE: logit * scale * 16."""
    own, opp = zip(*(kp.canonical_shared_halves(cshogi.Board(s)) for s in sfens))
    n = len(sfens)
    with torch.no_grad():
        f = m(torch.tensor([list(o) for o in own]).reshape(-1), torch.arange(0, 39 * n, 39),
              torch.tensor([list(o) for o in opp]).reshape(-1), torch.arange(0, 38 * n, 38))
    return (f.double() * m.scale_cp * 16).numpy()


def python_evals(net, sfens):
    out, stacks = [], []
    for s in sfens:
        b = cshogi.Board(s)
        own, opp = hm.yane_active_hm(b)
        st = sf.stack_index(b.king_square(b.turn), b.king_square(1 - b.turn), b.turn == cshogi.BLACK,
                            net.get("buckets", "k3k3"))
        stacks.append(st)
        out.append(sf.int_forward(net, own, opp, st, fv_scale=1))     # the integer before / FV_SCALE
    return np.array(out, dtype=np.int64), stacks


def king_rank_sfens():
    """Positions with the two kings on every pair of rank groups (so all nine stacks are used), a few pieces each."""
    out = []
    for rb in (8, 4, 1):              # black king: ranks 9, 5, 2 (rank index 8, 4, 1)
        for rw in (0, 4, 7):          # white king: ranks 1, 5, 8
            rows = [["1"] * 9 for _ in range(9)]
            rows[rb][4] = "K"
            rows[rw][0] = "k"
            rows[6 if rb != 6 else 5][8] = "P"
            rows[2 if rw != 2 else 3][2] = "p"
            rows[8 if rb != 8 else 7][1] = "G"
            text = "/".join("".join(r) for r in rows)
            for t in ("b", "w"):
                out.append(f"{text} {t} RB2G2S2N2L8Prbg2s2n2l8p 1")
    return out


def all_rank_sfens():
    """Task 337: the two kings on every pair of ranks (81 pairs, both sides to move), a few pieces each, no king
    in check."""
    out = []
    for rb in range(9):
        for rw in range(9):
            rows = [["1"] * 9 for _ in range(9)]
            rows[rb][4] = "K"
            rows[rw][0] = "k"
            rows[6 if rb != 6 else 5][8] = "P"
            rows[2 if rw != 2 else 3][2] = "p"
            rows[8 if rb != 8 else 7][7] = "G"
            text = "/".join("".join(r) for r in rows)
            for t in ("b", "w"):
                out.append(f"{text} {t} RB2G2S2N2L8Prbg2s2n2l8p 1")
    return out


def gate(model_dir: Path, weights: str, eval_dir: Path, engine: Path | None, n: int, seed: int, cpus: str) -> dict:
    from export_shapes import engine_evals, positions
    config, state = load(model_dir, weights)
    net = sf.parse(str(eval_dir / "nn.bin"))
    buckets = buckets_of(config)
    if net.get("buckets", "k3k3") != buckets:
        raise SystemExit(f"{eval_dir}/nn.bin does not carry the model's stacks ({buckets})")
    sfens = positions(n, seed) + (king_rank_sfens() if buckets == "k3k3" else all_rank_sfens())
    py_raw, stacks = python_evals(net, sfens)
    mod_raw = model_evals(float_model(config, state), sfens)
    gap = np.abs(mod_raw - py_raw)
    res = dict(fd=net["fd"], n=len(sfens), model_vs_python_max=round(float(gap.max()), 6),
               model_mismatch=int((np.round(mod_raw).astype(np.int64) != py_raw).sum()), stacks_seen=sorted(set(stacks)), distinct=len(set(py_raw.tolist())))
    if buckets != "k3k3":       # described: how many evals the k3k3 rule would change (a line only in the selftest)
        wrong, _ = python_evals(dict(net, buckets="k3k3"), sfens)
        res.update(buckets=buckets, k3k3_rule_mismatch=int((wrong != py_raw).sum()))
    if engine is not None:
        eng = engine_evals(engine, eval_dir, sfens, eval_dir / "gate_engine.log", cpus)
        py = [int(v / 16) if v >= 0 else -int(-v / 16) for v in py_raw]       # the engine's truncation
        res["engine_mismatch"] = sum(a != b for a, b in zip(eng, py))
    res["ok"] = res["model_mismatch"] == 0 and res.get("engine_mismatch", 0) == 0 and res["distinct"] >= n // 2
    if buckets != "k3k3":
        res["ok"] = res["ok"] and res["stacks_seen"] == list(range(9))
    (eval_dir / "gate.json").write_text(json.dumps(res, indent=1))
    print(("SFNN_GATE_OK " if res["ok"] else "SFNN_GATE_NG ") + json.dumps(res))
    return res


def random_model(fd: int, seed: int, buckets: str = "k3k3") -> QATSFNN:
    torch.manual_seed(seed)
    m = QATSFNN(feature_dim=fd, fake_quant=True, scale_cp=600.0, factorize=True, buckets=buckets)
    with torch.no_grad():
        m.feature_transform.weight.normal_(0.0, 0.08)
        m.feature_transform.weight[m.pad_idx].zero_()
        m.ft_factor.normal_(0, 0.02)
        m.ft_bias.uniform_(0.1, 0.6)
        for k in range(9):                         # the stacks differ, so a wrong stack shows
            m.l0w[k].normal_(0, 0.05)
            m.l0b[k].uniform_(-0.2, 0.3)
            m.l1w[k].normal_(0, 0.2)
            m.l1b[k].uniform_(-0.1, 0.3)
            m.l2w[k].normal_(0, 0.3)
            m.l2b[k].uniform_(-0.05, 0.05)
    return m


def selftest(fd: int, builds: Path | None, cpus: str, n: int, buckets: str = "k3k3") -> int:
    ok = True
    with tempfile.TemporaryDirectory(prefix="t305-sfnn-") as tmp:
        d = Path(tmp)
        m = random_model(fd, 3053, buckets)
        torch.save(m.state_dict(), d / "nnue_final.pt")
        (d / "model_config.json").write_text(json.dumps(dict(sfnn=True, feature_dim=fd, scale_cp=600.0, qat=True,
                                                             qat_tie=True, halfka_hm=True,
                                                             **({} if buckets == "k3k3" else dict(sfnn_buckets=buckets)))))
        export(d, "nnue_final.pt", d / "eval")
        engine = builds / f"SFNN_halfkahm2_{fd}_15_32_{buckets}-linux-avx2" if builds else None
        r = gate(d, "nnue_final.pt", d / "eval", engine, n, 3054, cpus)
        ok &= r["ok"] and r["stacks_seen"] == list(range(9))
        ok &= buckets == "k3k3" or r["k3k3_rule_mismatch"] >= n // 2    # these nets' stacks differ: a wrong rule shows
        with torch.no_grad():                      # larger FT weights (float64 rounding broke this)
            m.feature_transform.weight.mul_(3.0)
        torch.save(m.state_dict(), d / "nnue_final.pt")
        export(d, "nnue_final.pt", d / "eval3")
        r = gate(d, "nnue_final.pt", d / "eval3", engine, n, 3054, cpus)
        ok &= r["ok"]
    print("SFNN_EXPORT_SELFTEST_OK" if ok else "SFNN_EXPORT_SELFTEST_NG")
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
    g.add_argument("--engine", default=None)
    g.add_argument("--n", type=int, default=300)
    g.add_argument("--seed", type=int, default=3052)
    g.add_argument("--cpus", default="16-27")
    s = sub.add_parser("selftest")
    s.add_argument("--fd", type=int, default=128)
    s.add_argument("--builds", default=None)
    s.add_argument("--cpus", default="16-27")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--buckets", choices=("k3k3", "k3k3z"), default="k3k3")
    a = ap.parse_args()
    if a.cmd == "export":
        export(Path(a.model_dir), a.weights, Path(a.out))
        return 0
    if a.cmd == "gate":
        return 0 if gate(Path(a.model_dir), a.weights, Path(a.eval_dir), Path(a.engine) if a.engine else None, a.n,
                         a.seed, a.cpus)["ok"] else 1
    return selftest(a.fd, Path(a.builds) if a.builds else None, a.cpus, a.n, a.buckets)


if __name__ == "__main__":
    raise SystemExit(main())
