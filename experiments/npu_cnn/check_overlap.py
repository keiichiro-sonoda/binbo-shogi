# Count validation positions whose packed position also appears in the training data (same 32 bytes), and report, per model,
# the match rate with and without them, the largest |weight| of the policy output layer and the range of its logits.
#   $VENV_PY -B experiments/npu_cnn/check_overlap.py   (CPU only, about 5 minutes)
import sys, os, json, glob, numpy as np, cshogi, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_cnn as T
torch.set_num_threads(6)
D = os.path.expanduser("~/binbo-shogi-data"); W = D + "/work/npu_cnn"
C = [D + "/public/suisho5_chunks/suisho5_c000.bin", D + "/public/suisho5_chunks/suisho5_c001.bin"]
LAB = [(0, "labels_c000_d7"), (0, "labels_c000_d7_b"), (1, "labels_c001_d7_a"), (1, "labels_c001_d7_b"), (1, "labels_c001_d7_c")]
recs = [np.memmap(p, dtype=cshogi.PackedSfenValue, mode="r") for p in C]
print("records", [len(r) for r in recs], flush=True)
vidx, vlab, vscore = T.load_labels(W + "/labels_val_c001_d7")
print("val", len(vidx), int(vidx.min()), int(vidx.max()))
def h64(s):  # s: (n, 32) uint8 -> uint64 hash
    w = np.ascontiguousarray(s).view(np.uint64).reshape(-1, 4)
    h = w[:, 0] * np.uint64(0x9E3779B97F4A7C15)
    for k in (1, 2, 3):
        h = (h ^ (h >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9) + w[:, k]
    return h ^ (h >> np.uint64(32))
vs = np.array(recs[1]["sfen"][vidx]); vh = h64(vs)
print("distinct positions inside val", len(np.unique(vh)))
order = np.argsort(vh); vhs = vh[order]
train = {}  # file -> (idx sorted, label, in_run1)
for f in (0, 1):
    parts = [T.load_labels(W + "/" + d) + (np.full(1, d == "labels_c000_d7"),) for ff, d in LAB if ff == f]
    idx = np.concatenate([p[0] for p in parts]); lab = np.concatenate([p[1] for p in parts])
    r1 = np.concatenate([np.full(len(p[0]), bool(p[3][0])) for p in parts])
    o = np.argsort(idx); train[f] = (idx[o], lab[o], r1[o])
    print("train file", f, len(idx), "min", int(idx.min()), "max", int(idx.max()))
print("index overlap val/train(c001):", int(np.isin(vidx, train[1][0]).sum()),
      " calib/train:", int(np.isin(np.arange(50_000_000, 50_002_000), train[1][0]).sum()),
      " calib/val:", int(np.isin(np.arange(50_000_000, 50_002_000), vidx).sum()))
hits = []  # (file, idx, val_j)
STEP = 4_000_000
for f in (0, 1):
    n = len(recs[f])
    for a in range(0, n, STEP):
        s = np.array(recs[f]["sfen"][a:min(a + STEP, n)]); h = h64(s)
        pos = np.searchsorted(vhs, h); pos[pos == len(vhs)] = 0
        m = np.nonzero(vhs[pos] == h)[0]
        for i in m:
            lo = np.searchsorted(vhs, h[i]); hi = np.searchsorted(vhs, h[i], side="right")
            for q in range(lo, hi):
                j = order[q]
                if (s[i] == vs[j]).all(): hits.append((f, a + int(i), int(j)))
        print("scanned", f, min(a + STEP, n), "hits", len(hits), flush=True)
hits = np.array(hits, np.int64).reshape(-1, 3)
self_hit = (hits[:, 0] == 1) & (hits[:, 1] == vidx[hits[:, 2]])
print("content hits total", len(hits), "of which the val position itself", int(self_hit.sum()))
oth = hits[~self_hit]
in_tr = np.zeros(len(oth), bool); same_lab = np.zeros(len(oth), bool); in_r1 = np.zeros(len(oth), bool)
for k, (f, i, j) in enumerate(oth):
    idx, lab, r1 = train[f]; p = np.searchsorted(idx, i)
    if p < len(idx) and idx[p] == i:
        in_tr[k] = True; same_lab[k] = lab[p] == vlab[j]; in_r1[k] = r1[p]
print("other copies", len(oth), "in training set", int(in_tr.sum()), "same label as val", int(same_lab.sum()),
      "| in other val positions", int(np.isin(oth[:, 1][oth[:, 0] == 1], vidx).sum()))
ov = np.zeros(len(vidx), bool); ov[np.unique(oth[in_tr][:, 2])] = True
ov1 = np.zeros(len(vidx), bool); ov1[np.unique(oth[in_tr & in_r1][:, 2])] = True
print("val positions with a copy in run3 training:", int(ov.sum()), "of", len(ov), "| in the test 20,000:", int(ov[:20000].sum()),
      "| with a copy in run1 training (first 10M of c000):", int(ov1.sum()))
# masks for the laptop (so that it can pick the same no-copy positions): True = has a copy in run3 training.
# The validation order is the order of labels_val_c001_d7; test_input.npy is its first 20,000 positions.
tm = np.load(f"{W}/run3_c192b10/test_move.npy")
assert len(tm) == 20000 and (tm == vlab[:20000]).all(), "test_move.npy is not the first 20,000 validation labels"
for d in ("run3_c128b10", "run3_c192b10"):
    np.save(f"{W}/{d}/val21999_copy_in_run3_train.npy", ov); np.save(f"{W}/{d}/test20k_copy_in_run3_train.npy", ov[:20000])
print("saved masks: val", int(ov.sum()), "copies of", len(ov), "| test", int(ov[:20000].sum()), "copies of 20000, kept", int((~ov[:20000]).sum()))
ply = np.array(recs[1]["gamePly"][vidx]); print("ply of overlapping val positions: ", np.percentile(ply[ov], [0, 25, 50, 75, 100]).tolist() if ov.any() else None, "all val median", float(np.median(ply)))
vfeat = T.features(recs[1], vidx)
for name, o in (("run1_10m_e2", ov1), ("run3_c64b8_big", ov), ("run3_c128b10", ov), ("run3_c192b10", ov)):
    ck = torch.load(f"{W}/{name}/model.pt", map_location="cpu"); cfg = {"ch": 64, "blocks": 8, "arch": "base", **(ck.get("config") or {})}
    m = T.Net(cfg["ch"], cfg["blocks"], cfg["arch"]); m.load_state_dict(ck["state_dict"]); m.eval()
    fz = T.Fused(m).eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(vfeat), 2048): outs.append(fz(torch.from_numpy(vfeat[i:i + 2048]).float())[0])
    lg = torch.cat(outs).numpy(); am = lg.argmax(1); ok = am == vlab
    w = m.p.weight.detach().abs()
    print(json.dumps({"model": name, "val_top1_all": round(float(ok.mean()), 4), "n_all": len(ok),
                      "val_top1_no_overlap": round(float(ok[~o].mean()), 4), "n_no_overlap": int((~o).sum()),
                      "val_top1_overlap_only": round(float(ok[o].mean()), 4) if o.any() else None, "n_overlap": int(o.sum()),
                      "test20k_top1": round(float(ok[:20000].mean()), 4), "test20k_top1_no_overlap": round(float(ok[:20000][~o[:20000]].mean()), 4), "n_test20k_no_overlap": int((~o[:20000]).sum()),
                      "p_weight_absmax": round(float(w.max()), 3), "p_weight_abs_p999": round(float(torch.quantile(w.flatten(), 0.999)), 3),
                      "p_bias_min_max": [round(float(m.p.bias.min()), 2), round(float(m.p.bias.max()), 2)],
                      "test20k_logit_min_max": [round(float(lg[:20000].min()), 1), round(float(lg[:20000].max()), 1)],
                      "test4k_logit_min_max": [round(float(lg[:4000].min()), 1), round(float(lg[:4000].max()), 1)]}), flush=True)
print("NPU_OVERLAP_DONE")
