"""Score the label-depth check (its record is not published).

Reads the 2,000 sampled rows of the test set (label_depth/sample_rows.npy), the deep relabel (d18_mpv3, MultiPV 3) and
the depth-7 redo (d7_redo), and compares them with test_move.npy (the original depth-7 labels) and with each model's
fp32 argmax. 95% intervals are paired bootstrap over positions (10,000 resamples, seed 1).

  "$VENV_PY" -B experiments/npu_cnn/score_label_depth.py > ~/binbo-shogi-data/work/npu_cnn/label_depth/score.json
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

W = os.path.expanduser("~/binbo-shogi-data/work/npu_cnn")
LD = os.path.join(W, "label_depth")


def load(d):
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(d, "part_*.npz")))]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    order = np.argsort(out["idx"], kind="stable")
    return {k: v[order] for k, v in out.items()}


def ci(hits, rng, B=10000):
    """hits: (n,) or (k, n) 0/1 arrays; returns mean and 95% bootstrap interval in percent."""
    n = hits.shape[-1]
    bs = rng.integers(0, n, (B, n))
    m = hits[..., bs].mean(-1)
    return [round(100 * float(hits.mean()), 2), round(100 * float(np.percentile(m, 2.5)), 2),
            round(100 * float(np.percentile(m, 97.5)), 2)]


def main():
    rows = np.load(os.path.join(LD, "sample_rows.npy"))
    pidx = np.load(os.path.join(LD, "sample_psv_idx.npy"))
    test_move = np.load(os.path.join(W, "run1_10m_e2", "test_move.npy")).astype(np.int64)
    d18, d7r = load(os.path.join(LD, "d18_mpv3")), load(os.path.join(LD, "d7_redo"))
    res = {"sampled": int(len(rows))}
    # four searches were still running 1.6 h after the deadline and were sent `stop` by hand (11/16): their
    # moves are not depth 18, so they count as not done (they are the only ones above 8,000 s; the next is 3,487 s)
    stopped = d18["ms"] > 8_000_000
    res["d18_stopped_by_hand"] = int(stopped.sum())
    d18 = {k: v[~stopped] for k, v in d18.items()}
    # align by PSV index (sample_psv_idx is sorted, as are the loaded parts)
    def align(lab):
        pos = {int(i): k for k, i in enumerate(lab["idx"])}
        sel = np.array([pos.get(int(i), -1) for i in pidx])
        return sel
    s18, s7 = align(d18), align(d7r)
    have = (s18 >= 0) & (s7 >= 0)
    deep = np.where(s18 >= 0, d18["label"][np.maximum(s18, 0)], -1)
    ok = have & (deep >= 0)
    res["d18_positions_done"] = int((s18 >= 0).sum())
    res["d18_no_move"] = int(((s18 >= 0) & (deep < 0)).sum())
    res["scored"] = int(ok.sum())
    res["d18_ms"] = {"mean": round(float(d18["ms"].mean()), 0), "median": float(np.median(d18["ms"])),
                     "max": int(d18["ms"].max()), "sum_hours": round(float(d18["ms"].sum()) / 3.6e6, 2)}
    rng = np.random.default_rng(1)
    t7 = test_move[rows][ok]
    t18 = deep[ok]
    top3 = d18["mpv_label"][s18[ok]]
    redo = d7r["label"][s7[ok]]
    res["d7_redo_vs_test_move"] = ci((redo == t7).astype(float), rng)
    res["d7_redo_vs_test_move_all_done"] = round(100 * float((d7r["label"][s7[have]] == test_move[rows][have]).mean()), 2)
    res["d7_vs_d18_top1"] = ci((t7 == t18).astype(float), rng)
    res["d7_in_d18_top3"] = ci((top3 == t7[:, None]).any(1).astype(float), rng)
    res["d7redo_vs_d18_top1"] = ci((redo == t18).astype(float), rng)
    res["d18_pv1_equals_bestmove"] = round(100 * float((top3[:, 0] == t18).mean()), 2)
    res["d18_top3_filled"] = round(100 * float((top3 >= 0).all(1).mean()), 2)

    models = {"base_s1115": "run1_10m_e2/test_fp32_argmax.npy"}
    for a in ("hydra", "attn_sig", "attn_small_sig"):
        models[f"{a}_s1115"] = f"run2_{a}_s1115/test_fp32_argmax.npy"
    for a in ("base", "hydra", "attn_sig", "attn_small_sig"):
        models[f"{a}_s1116"] = f"run2_{a}_s1116/test_fp32_argmax_gpu_notf32.npy"
    am = {k: np.load(os.path.join(W, v)).astype(np.int64) for k, v in models.items()}
    hits7 = {k: (v[rows][ok] == t7).astype(float) for k, v in am.items()}
    hits18 = {k: (v[rows][ok] == t18).astype(float) for k, v in am.items()}
    hits3 = {k: (top3 == v[rows][ok][:, None]).any(1).astype(float) for k, v in am.items()}
    res["models"] = {}
    for k in am:
        res["models"][k] = {"vs_d7_full20000": round(100 * float((am[k] == test_move).mean()), 2),
                            "vs_d7_sample": ci(hits7[k], rng), "vs_d18": ci(hits18[k], rng),
                            "in_d18_top3": ci(hits3[k], rng)}
    # paired differences vs base, per seed and seed-averaged
    res["diff_vs_base"] = {}
    for a in ("hydra", "attn_sig", "attn_small_sig"):
        for tgt, H in (("d7", hits7), ("d18", hits18)):
            for s in ("s1115", "s1116"):
                res["diff_vs_base"][f"{a}_{s}_{tgt}"] = ci(H[f"{a}_{s}"] - H[f"base_{s}"], rng)
            avg = (H[f"{a}_s1115"] + H[f"{a}_s1116"] - H["base_s1115"] - H["base_s1116"]) / 2
            res["diff_vs_base"][f"{a}_mean_{tgt}"] = ci(avg, rng)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
