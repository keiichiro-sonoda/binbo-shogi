#!/usr/bin/env python3
"""Task 264: does the tatara -> binbo conversion reproduce tatara's own numbers?

Oracle: tatara's held-out validation (``--eval-only``) on the same PSV file prints
``test_loss`` (mean WRM squared error) and ``test_acc`` (sign agreement, draws excluded).
This script rebuilds the same held-out set the way tatara does
(``crates/nnue-train/src/validation.rs``: read records in file order, drop
``|score| >= score_drop_abs``, keep the first ``n`` survivors, no augmentation), evaluates the
CONVERTED binbo model in float (fake quant off) using binbo's own feature extraction
(``kp.canonical_shared_halves``), and recomputes both numbers with tatara's formulas
(``docs/wrm-loss-tuning.md`` defaults; ``validation.rs::sign_agreement``).

If the index convention, the perspective order, the factorizer fold, the transposes or the
output scale were wrong, the loss would be far off; matching to float rounding means the
converted model computes the same function as tatara's net.
"""
from __future__ import annotations

import argparse
import json
import sys

import cshogi
import numpy as np
import torch

from trainer import kp
from trainer.qat_eval import load_model

# tatara WRM defaults (docs/wrm-loss-tuning.md): nnue2score, in_scaling, in_offset, target_offset, target_scaling
WRM = dict(nnue2score=600.0, in_scaling=340.0, in_offset=270.0, target_offset=270.0, target_scaling=380.0)


def heldout(path: str, n: int, score_drop_abs: int):
    """First n records of `path` with |score| < score_drop_abs (no filter when score_drop_abs <= 0), in file order."""
    keep, off, step = [], 0, 1 << 18
    while sum(len(k) for k in keep) < n:
        a = np.fromfile(path, dtype=cshogi.PackedSfenValue, count=step, offset=off * 40)
        if len(a) == 0:
            raise SystemExit(f"{path}: only {sum(len(k) for k in keep)} usable records")
        keep.append(a if score_drop_abs <= 0 else a[np.abs(a["score"].astype(np.int32)) < score_drop_abs])
        off += len(a)
    return np.concatenate(keep)[:n]


def features(recs) -> tuple[torch.Tensor, ...]:
    own_flat, opp_flat, own_off, opp_off = [], [], [], []
    board = cshogi.Board()
    for r in recs:
        board.set_psfen(r["sfen"])
        own, opp = kp.canonical_shared_halves(board)
        own_off.append(len(own_flat)); opp_off.append(len(opp_flat))
        own_flat.extend(own); opp_flat.extend(opp)
    t = lambda x: torch.tensor(x, dtype=torch.long)
    return t(own_flat), t(own_off), t(opp_flat), t(opp_off)


def wrm_loss_terms(out: np.ndarray, score: np.ndarray, wdl: np.ndarray, lam: float = 0.0) -> np.ndarray:
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    s = out.astype(np.float64) * WRM["nnue2score"]
    qf = 0.5 * (1.0 + sig((s - WRM["in_offset"]) / WRM["in_scaling"]) - sig((-s - WRM["in_offset"]) / WRM["in_scaling"]))
    y = score.astype(np.float64)
    t = 0.5 * (1.0 + sig((y - WRM["target_offset"]) / WRM["target_scaling"])
               - sig((-y - WRM["target_offset"]) / WRM["target_scaling"]))
    t = lam * wdl.astype(np.float64) + (1.0 - lam) * t   # tatara: target = lambda * wdl + (1 - lambda) * target_wrm
    return (qf - t) ** 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--n", type=int, default=65536)
    ap.add_argument("--score-drop-abs", type=int, default=32000, help="0: keep every record (tatara without --score-drop-abs)")
    ap.add_argument("--wdl-lambda", type=float, default=0.0, help="tatara --wdl (the held-out loss uses the same lambda)")
    ap.add_argument("--tatara-loss", type=float, required=True, help="test_loss printed by tatara --eval-only")
    ap.add_argument("--tatara-acc", type=float, required=True, help="test_acc printed by tatara --eval-only")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--out-json")
    args = ap.parse_args()

    model, cfg = load_model(args.model_dir, "nnue_final.pt")
    torch.set_num_threads(8)
    recs = heldout(args.heldout, args.n, args.score_drop_abs)
    outs = []
    with torch.no_grad():
        for i in range(0, len(recs), args.batch):
            outs.append(model(*features(recs[i:i + args.batch])).numpy())
    out = np.concatenate(outs)
    score = recs["score"].astype(np.int32)
    result = recs["game_result"].astype(np.int32)
    wdl = np.where(result > 0, 1.0, np.where(result < 0, 0.0, 0.5))
    loss = float(wrm_loss_terms(out, score, wdl, args.wdl_lambda).mean())
    decisive = result != 0
    correct = int(((out > 0) == (result > 0))[decisive].sum())
    counted = int(decisive.sum())
    acc = correct / counted
    rel = abs(loss - args.tatara_loss) / args.tatara_loss
    rep = {
        "n": int(len(recs)), "binbo_loss": loss, "tatara_loss": args.tatara_loss, "loss_rel_diff": rel,
        "binbo_acc": acc, "tatara_acc": args.tatara_acc, "acc_correct": correct, "acc_counted": counted,
        "acc_diff_positions": abs(acc - args.tatara_acc) * counted,
        "out_cp_mean_abs": float(np.abs(out).mean() * 600.0),
        "corr_out_score": float(np.corrcoef(out, np.clip(score, -3000, 3000))[0, 1]),
    }
    print(json.dumps(rep, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
    # tatara prints 6 decimals of loss and 4 of acc; agreement beyond that is float rounding.
    ok = rel < 1e-3 and abs(acc - args.tatara_acc) < 2e-4
    print("T264_CHECK " + ("MATCH" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
