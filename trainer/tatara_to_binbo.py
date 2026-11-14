#!/usr/bin/env python3
"""Converter: tatara Simple HalfKP raw checkpoint (RNRC) -> binbo QATSharedNNUE .pt (Task 264).

tatara (github.com/SH11235/tatara, MIT) trains the Simple HalfKP net much faster at large
batch (Task 263), but it cannot write YaneuraOu's HalfKP nn.bin. This converter moves the
FLOAT weights of tatara's resume checkpoint (``*.ckpt``, magic ``RNRC``) into binbo's
QATSharedNNUE state_dict, so the existing tools take over unchanged:
``train_nnue --init-weights`` (binbo's finishing), ``export_nnue`` (BNNQ) and
``binbo_to_yane`` (nn.bin).

Layout facts used (read from tatara commit 89bdd27, not guessed):

- RNRC v11 header: ``bins/nnue_train/src/ckpt.rs`` (layout comment at the top).
  Groups for Simple, in order: ft_w, ft_b, l1_w, l1_b, l2_w, l2_b, l3_w, l3_b
  (``trainer_simple.rs::raw_ckpt_group_sources``); each group is len u64 then
  w, m, v, slow as f32 x len. Only ``w`` is used.
- ft_w is row-major ``[train_ft_in, ft_out]`` (``buf[feature * ft_out + ri]``).
  With ``--ft-factorize`` the rows past ``ft_in = 81*1548`` are 1548 virtual
  piece-input rows; the deployed row f is ``w[f] + w[ft_in + f % 1548]``
  (``gpu-kernels/src/sparse/ft_factorize.rs``, Base mode).
- HalfKP index = king_sq * 1548 + BonaPiece in the YaneuraOu / Apery convention
  (``docs/net-from-yaneuraou.md``: identical index, no reordering), so binbo's
  ``yane_index_map.build_remap`` (binbo idx -> YaneuraOu idx) maps it.
- l1_w / l2_w are input-major on the device (``[in, out]``); torch Linear wants
  ``[out, in]`` -> transpose (``trainer_simple.rs::to_simple_weights``).
- Activations: CReLU clamp to [0, 1] after FT+bias and after each hidden affine,
  like binbo's ClippedReLU[0,1]; the output is ``cp / 600`` (WRM nnue2score), the same
  as binbo's logit with ``scale_cp=600``.

The side-to-move order of the concatenation and the index convention are not taken on
trust: ``experiments/tatara/t264_check_convert.py`` recomputes tatara's own held-out
test_loss / test_accuracy with the converted model (an oracle produced by tatara).
"""
from __future__ import annotations

import argparse
import json
import os
import struct

import numpy as np
import torch

from trainer import kp
from trainer import yane_index_map as ym
from trainer.binbo_to_yane import build_collapse_map

RNRC_MAGIC = b"RNRC"
RNRC_VERSION = 11
HALFKP_PIECE_INPUTS = 1548
HALFKP_FT_IN = 81 * HALFKP_PIECE_INPUTS  # 125388
GROUPS = ("ft_w", "ft_b", "l1_w", "l1_b", "l2_w", "l2_b", "l3_w", "l3_b")


class _Reader:
    def __init__(self, buf: bytes):
        self.buf, self.o = buf, 0

    def take(self, fmt: str):
        v = struct.unpack_from("<" + fmt, self.buf, self.o)
        self.o += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v

    def text(self) -> str:
        n = self.take("I")
        s = self.buf[self.o:self.o + n].decode("utf-8")
        self.o += n
        return s

    def f32(self, n: int) -> np.ndarray:
        a = np.frombuffer(self.buf, "<f4", n, self.o).copy()
        self.o += 4 * n
        return a


def read_rnrc(path: str) -> dict:
    """Parse a tatara RNRC v11 checkpoint (Simple HalfKP only); returns header + weights."""
    with open(path, "rb") as f:
        buf = f.read()
    r = _Reader(buf)
    if buf[:4] != RNRC_MAGIC:
        raise ValueError(f"{path}: not a tatara raw checkpoint (magic {buf[:4]!r})")
    r.o = 4
    version = r.take("I")
    if version != RNRC_VERSION:
        raise ValueError(f"{path}: RNRC version {version} (this converter reads {RNRC_VERSION})")
    h = {"version": version, "feature_set": r.text()}
    h["ft_in"], h["ft_out"], h["max_active"] = r.take("Q"), r.take("Q"), r.take("Q")
    h["ft_factorize"] = bool(r.take("B"))
    h["feature_hash"] = r.take("I")
    h["run_id"] = r.text()
    h["arch_kind"] = r.text()
    h["bucket_mode"] = r.text()
    topo_count = r.take("Q")
    h["topology"] = [r.take("Q") for _ in range(topo_count)]
    h["superbatch"], h["step_count"], h["lr_horizon"] = r.take("Q"), r.take("Q"), r.take("Q")
    h["fv_scale"] = r.take("i")
    h["qat_mode"] = r.take("I")
    h["net_id"] = r.text()
    h["recipe_fp"] = r.take("Q")
    num_groups = r.take("Q")
    if h["feature_set"] != "halfkp" or h["arch_kind"] != "simple":
        raise ValueError(f"only Simple HalfKP is supported (got {h['feature_set']} / {h['arch_kind']})")
    if h["bucket_mode"] or h["qat_mode"]:
        raise ValueError("bucketed / QAT checkpoints are not Simple HalfKP")
    if num_groups != len(GROUPS):
        raise ValueError(f"expected {len(GROUPS)} groups, got {num_groups}")
    w = {}
    for name in GROUPS:
        n = r.take("Q")
        w[name] = r.f32(n)
        r.o += 3 * 4 * n  # m, v, slow (optimizer state; unused)
    if r.o != len(buf):
        raise ValueError(f"RNRC byte accounting off: {r.o} != {len(buf)}")
    h["weights"] = w
    return h


def tatara_to_binbo_state(ck: dict) -> tuple[dict, dict]:
    """Return (binbo state_dict, dims) for a parsed Simple HalfKP RNRC checkpoint."""
    w = ck["weights"]
    fd = int(ck["ft_out"])
    n_ft_b, n_l1_b, n_l2_b = len(w["ft_b"]), len(w["l1_b"]), len(w["l2_b"])
    hidden, hidden2 = n_l1_b, n_l2_b
    if n_ft_b != fd or len(w["l1_w"]) != 2 * fd * hidden or len(w["l2_w"]) != hidden * hidden2 \
            or len(w["l3_w"]) != hidden2 or len(w["l3_b"]) != 1:
        raise ValueError("group sizes do not match a 2*fd -> hidden -> hidden2 -> 1 Simple net")
    train_rows = len(w["ft_w"]) // fd
    if len(w["ft_w"]) != train_rows * fd or int(ck["ft_in"]) != train_rows:
        raise ValueError("ft_w size does not match the header ft_in")
    ft = w["ft_w"].reshape(train_rows, fd).astype(np.float64)
    if ck["ft_factorize"]:
        if train_rows != HALFKP_FT_IN + HALFKP_PIECE_INPUTS:
            raise ValueError(f"factorized HalfKP must have {HALFKP_FT_IN}+{HALFKP_PIECE_INPUTS} rows")
        real = ft[:HALFKP_FT_IN].reshape(81, HALFKP_PIECE_INPUTS, fd) + ft[HALFKP_FT_IN:][None]
        real = real.reshape(HALFKP_FT_IN, fd)
    else:
        if train_rows != HALFKP_FT_IN:
            raise ValueError(f"HalfKP must have {HALFKP_FT_IN} rows")
        real = ft

    # binbo shared band row b <- YaneuraOu / tatara row R[b]; side rows and the PAD row stay 0.
    R = ym.build_remap()
    total = kp.CANONICAL_SHARED_TOTAL
    emb = np.zeros((total + 1, fd), dtype=np.float32)
    valid = R >= 0
    emb[np.arange(kp.VIEW_DIM)[valid]] = real[R[valid]].astype(np.float32)

    l1 = w["l1_w"].reshape(2 * fd, hidden).T      # device [in, out] -> [out, in]
    l2 = w["l2_w"].reshape(hidden, hidden2).T
    state = {
        "ft_bias": torch.from_numpy(w["ft_b"].astype(np.float32)),
        "ft_factor": torch.zeros(kp.FEATURES_PER_KING, fd),
        "collapse_map": torch.from_numpy(build_collapse_map(vm=False)),
        "feature_transform.weight": torch.from_numpy(emb),
        "l0.weight": torch.from_numpy(np.ascontiguousarray(l1, dtype=np.float32)),
        "l0.bias": torch.from_numpy(w["l1_b"].astype(np.float32)),
        "l1.weight": torch.from_numpy(np.ascontiguousarray(l2, dtype=np.float32)),
        "l1.bias": torch.from_numpy(w["l2_b"].astype(np.float32)),
        "l2.weight": torch.from_numpy(w["l3_w"].astype(np.float32).reshape(1, hidden2)),
        "l2.bias": torch.from_numpy(w["l3_b"].astype(np.float32)),
    }
    return state, {"fd": fd, "hidden": hidden, "hidden2": hidden2}


def model_config(dims: dict, scale_cp: float) -> dict:
    """model_config.json in the shape the binbo tools read (QAT, tied, factorized)."""
    return {
        "total_features": kp.CANONICAL_SHARED_TOTAL,
        "feature_dim": dims["fd"],
        "hidden_dim": dims["hidden"],
        "hidden_dim2": dims["hidden2"],
        "scale_cp": scale_cp,
        "qat": True,
        "qat_fake_quant": True,
        "qat_tie": True,
        "factorize": True,
        "vm": False,
        "arch": "QATSharedNNUE(BNNQ) converted from a tatara Simple HalfKP checkpoint (Task 264)",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="tatara raw checkpoint (*.ckpt, magic RNRC)")
    ap.add_argument("--out-dir", required=True, help="binbo model dir to create (nnue_final.pt + model_config.json)")
    ap.add_argument("--scale-cp", type=float, default=600.0,
                    help="binbo scale_cp; must equal tatara's --wrm-nnue2score (default 600)")
    args = ap.parse_args()
    ck = read_rnrc(args.ckpt)
    state, dims = tatara_to_binbo_state(ck)
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(state, os.path.join(args.out_dir, "nnue_final.pt"))
    cfg = model_config(dims, args.scale_cp)
    cfg["source"] = {k: ck[k] for k in ("version", "feature_set", "ft_in", "ft_out", "ft_factorize",
                                        "feature_hash", "run_id", "net_id", "superbatch",
                                        "step_count", "fv_scale", "topology")}
    cfg["source"]["path"] = os.path.abspath(args.ckpt)
    with open(os.path.join(args.out_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"tatara_to_binbo: superbatch={ck['superbatch']} fd={dims['fd']} "
          f"hidden={dims['hidden']}/{dims['hidden2']} factorize={ck['ft_factorize']} -> {args.out_dir}")
    print("tatara_to_binbo=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
