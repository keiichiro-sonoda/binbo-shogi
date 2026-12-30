"""Train the small CNN for the laptop NPU on the GPU (the shape the laptop measured: ReLU only, BatchNorm folded into
the convs at export, batch 1, no Softmax or Sigmoid in the graph, so that the whole net runs on the NPU as one piece).

Model: 119ch 9x9 dlshogi features -> Conv3x3 64 + 8 residual blocks (BatchNorm while training, ReLU only)
  policy: Conv1x1 64->27, flattened to 2187 logits (dlshogi move labels)
  value : Conv1x1 64->8 + ReLU -> FC 648->64 + ReLU -> FC 64->1 (logit; no Sigmoid in the graph)
Targets: policy = the move label made by label_moves.py; value = sigmoid(score / 600) (the binbo trainer's scale), BCE
on the logit. Features are made on the fly by DataLoader workers with cshogi (about 68k positions/s per process).

Writes to --out: model.pt (state dict + config), log.tsv (step, positions, train/val losses, val top-1), summary.json.
--export also writes the laptop files: shogi_cnn_fp32.onnx (opset 17, batch 1, BatchNorm folded into the convs),
calib_input.npy, test_input.npy, test_move.npy, test_score.npy, test_fp32_argmax.npy. Stops before --deadline.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import cshogi
import numpy as np
import torch
import torch.nn.functional as F
from cshogi import dlshogi
from torch import nn

SCALE = 600.0


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.b2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)

    def forward(self, x):
        return F.relu(x + self.b2(self.c2(F.relu(self.b1(self.c1(x))))))


class Hydra(nn.Module):
    """Linear attention as in experiments/npu_cnn/dell/run3_ops.py "hydra": o(relu(q) * mean_over_squares(relu(k) * v))."""

    def __init__(self, c):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Conv2d(c, c, 1) for _ in range(4))

    def forward(self, x):
        return self.o(F.relu(self.q(x)) * (F.relu(self.k(x)) * self.v(x)).mean(dim=(2, 3), keepdim=True))


class SigAttn(nn.Module):
    """81-square self-attention with Sigmoid weights, as dell/run4_attn.py "attn_s2d*_sig" (written with plain matmuls).

    Per head: s[i, j] = q_i . k_j / sqrt(d) + bias[j, i]; a = sigmoid(s - log 81); out_i = sum_j a[i, j] v_j.
    The per-head output convs of the laptop version are summed, which equals one 1x1 conv on the concatenated heads.
    """

    def __init__(self, c, heads, d):
        super().__init__()
        self.h, self.d = heads, d
        self.q, self.k, self.v = (nn.Conv2d(c, heads * d, 1) for _ in range(3))
        self.o = nn.Conv2d(heads * d, c, 1)
        self.bias = nn.Parameter(torch.zeros(heads, 81, 81))  # [head, j (seen square), i (asking square)]

    def forward(self, x):
        n = x.shape[0]
        q = self.q(x).reshape(n, self.h, self.d, 81)
        k = self.k(x).reshape(n, self.h, self.d, 81)
        v = self.v(x).reshape(n, self.h, self.d, 81)
        s = torch.matmul(q.transpose(2, 3), k) / math.sqrt(self.d) + self.bias.transpose(1, 2)  # [n, h, i, j]
        a = torch.sigmoid(s - math.log(81))
        out = torch.matmul(v, a.transpose(2, 3)).reshape(n, self.h * self.d, 9, 9)  # [n, h, d, i]
        return self.o(out)


# arch -> (module factory, block indices after which it is added as h = relu(h + m(h))); positions follow dell/run4_attn.py
ARCHS = {
    "base": (None, ()),
    "hydra": (lambda c: Hydra(c), (1, 3)),
    "attn_sig": (lambda c: SigAttn(c, 4, c // 4), (1, 3)),
    "attn_small_sig": (lambda c: SigAttn(c, 1, 8), (1,)),
}


class Net(nn.Module):
    def __init__(self, ch=64, blocks=8, arch="base"):
        super().__init__()
        self.stem, self.bs = nn.Conv2d(119, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch)
        self.blocks = nn.Sequential(*[Block(ch) for _ in range(blocks)])
        make, where = ARCHS[arch]
        self.attn = nn.ModuleDict({str(i): make(ch) for i in where})
        self.p = nn.Conv2d(ch, 27, 1)
        self.v1, self.v2, self.v3 = nn.Conv2d(ch, 8, 1), nn.Linear(648, 64), nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.bs(self.stem(x)))
        for i, b in enumerate(self.blocks):
            x = b(x)
            if str(i) in self.attn:
                x = F.relu(x + self.attn[str(i)](x))
        return self.p(x).flatten(1), self.v3(F.relu(self.v2(F.relu(self.v1(x)).flatten(1))))


def load_labels(d):
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(d, "part_*.npz")))]
    idx = np.concatenate([p["idx"] for p in parts])
    lab = np.concatenate([p["label"] for p in parts])
    score = np.concatenate([p["score"] for p in parts])
    keep = lab >= 0
    return idx[keep], lab[keep].astype(np.int64), score[keep]


def features(recs, idx):
    board = cshogi.Board()
    f1 = np.zeros((len(idx), 62, 9, 9), np.float32)
    f2 = np.zeros((len(idx), 57, 9, 9), np.float32)
    for j, i in enumerate(idx):
        board.set_psfen(recs[i]["sfen"])
        dlshogi.make_input_features(board, f1[j:j + 1], f2[j:j + 1])
    return np.concatenate([f1, f2], 1).astype(np.uint8)


class Batches(torch.utils.data.IterableDataset):
    """Yields (uint8 features, move label, score) batches; each DataLoader worker takes every n-th batch of the order."""

    def __init__(self, psv, fid, idx, lab, score, batch, seed, epochs):
        # psv: list of PSV files; fid[i] says which file position i comes from, idx[i] is its index in that file
        self.psv, self.fid, self.idx, self.lab, self.score = psv, fid, idx, lab, score
        self.batch, self.seed, self.epochs = batch, seed, epochs

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        recs = [np.memmap(p, dtype=cshogi.PackedSfenValue, mode="r") for p in self.psv]
        for ep in range(self.epochs):
            order = np.random.default_rng(self.seed + ep).permutation(len(self.idx))
            nb = len(order) // self.batch
            for b in range(wid, nb, nw):
                o = np.sort(order[b * self.batch:(b + 1) * self.batch])
                if len(recs) == 1:
                    feat = features(recs[0], self.idx[o])
                else:  # same row order as o: fill each file's rows in place
                    feat = np.empty((len(o), 119, 9, 9), np.uint8)
                    f = self.fid[o]
                    for k in range(len(recs)):
                        m = f == k
                        if m.any():
                            feat[m] = features(recs[k], self.idx[o[m]])
                yield (torch.from_numpy(feat), torch.from_numpy(self.lab[o].astype(np.int64)),
                       torch.from_numpy(self.score[o].astype(np.float32)))


def losses(model, x, y, s, amp):
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        p, v = model(x)
    pl = F.cross_entropy(p.float(), y)
    vl = F.binary_cross_entropy_with_logits(v.float().squeeze(1), torch.sigmoid(s / SCALE))
    return pl, vl, p


@torch.no_grad()
def evaluate(model, vx, vy, vs, amp):
    model.eval()
    tot = [0.0, 0.0, 0]
    for i in range(0, len(vx), 4096):
        x = vx[i:i + 4096].float().contiguous(memory_format=torch.channels_last)
        pl, vl, p = losses(model, x, vy[i:i + 4096], vs[i:i + 4096], amp)
        n = len(x)
        tot[0] += pl.item() * n
        tot[1] += vl.item() * n
        tot[2] += (p.argmax(1) == vy[i:i + 4096]).sum().item()
    model.train()
    return tot[0] / len(vx), tot[1] / len(vx), tot[2] / len(vx)


class Fused(nn.Module):
    """Export copy with every BatchNorm folded into the conv before it (no BatchNormalization node in the ONNX)."""

    def __init__(self, m):
        super().__init__()
        from torch.nn.utils.fusion import fuse_conv_bn_eval as fuse
        self.stem = fuse(m.stem, m.bs)
        self.blocks = nn.ModuleList([nn.ModuleList([fuse(b.c1, b.b1), fuse(b.c2, b.b2)]) for b in m.blocks])
        self.attn = m.attn
        self.p, self.v1, self.v2, self.v3 = m.p, m.v1, m.v2, m.v3

    def forward(self, x):
        x = F.relu(self.stem(x))
        for i, (c1, c2) in enumerate(self.blocks):
            x = F.relu(x + c2(F.relu(c1(x))))
            if str(i) in self.attn:
                x = F.relu(x + self.attn[str(i)](x))
        # reshape with constant shapes (exports as Reshape; Flatten is not in the laptop NPU's list of supported ops)
        return self.p(x).reshape(-1, 2187), self.v3(F.relu(self.v2(F.relu(self.v1(x)).reshape(-1, 648))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psv", required=True, nargs="+", help="training PSV file(s) (the labels' idx point into them)")
    ap.add_argument("--labels", required=True, nargs="+", help="one label directory per --psv entry (repeat a PSV file "
                    "to give it several label directories)")
    ap.add_argument("--val-psv", required=True)
    ap.add_argument("--val-labels", required=True)
    ap.add_argument("--calib-start", type=int, default=50_000_000, help="index in --val-psv of the 2,000 calibration positions")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1115)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--export-only", action="store_true", help="skip training: load <out>/model.pt and write the export files")
    ap.add_argument("--arch", default="base", choices=sorted(ARCHS))
    ap.add_argument("--ch", type=int, default=64, help="width of the trunk")
    ap.add_argument("--blocks", type=int, default=8, help="number of residual blocks")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = "cuda"
    assert len(args.psv) == len(args.labels), "--psv and --labels need the same number of entries"
    psvs = list(dict.fromkeys(args.psv))
    parts = [(psvs.index(p),) + load_labels(d) for p, d in zip(args.psv, args.labels)]
    fid = np.concatenate([np.full(len(i), k, np.uint8) for k, i, _, _ in parts])
    idx = np.concatenate([i for _, i, _, _ in parts]).astype(np.int32 if len(parts) > 1 else np.int64)
    lab = np.concatenate([l for _, _, l, _ in parts]).astype(np.int16 if len(parts) > 1 else np.int64)
    score = np.concatenate([c for _, _, _, c in parts])
    del parts
    key = fid.astype(np.int64) * (1 << 40) + idx
    assert len(np.unique(key)) == len(key), "a position is labelled twice"
    del key
    vidx, vlab, vscore = load_labels(args.val_labels)
    vrecs = np.memmap(args.val_psv, dtype=cshogi.PackedSfenValue, mode="r")
    vfeat = features(vrecs, vidx)
    vx, vy, vs = (torch.from_numpy(vfeat).to(dev), torch.from_numpy(vlab).to(dev),
                  torch.from_numpy(vscore.astype(np.float32)).to(dev))
    print(f"train {len(idx)} positions, val {len(vidx)}", flush=True)
    model = Net(args.ch, args.blocks, args.arch).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * (len(idx) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    dl = torch.utils.data.DataLoader(Batches(psvs, fid, idx, lab, score, args.batch, args.seed, args.epochs),
                                     batch_size=None, num_workers=args.workers, pin_memory=True, prefetch_factor=8,
                                     persistent_workers=False)
    if args.export_only:
        args.export, dl = True, []
        model.load_state_dict(torch.load(os.path.join(args.out, "model.pt"))["state_dict"])
        last = open(os.path.join(args.out, "log.tsv")).read().strip().split("\n")[-1].split("\t")
    log = open(os.path.join(args.out, "log.tsv" if not args.export_only else "log_export.tsv"), "w")
    log.write("step\tpositions\tsec\ttrain_policy\ttrain_value\tval_policy\tval_value\tval_top1\n")
    t0 = time.time()
    run = [0.0, 0.0, 0]
    step = 0
    stopped = "done"
    for x, y, s in dl:
        x = x.to(dev, non_blocking=True).float().contiguous(memory_format=torch.channels_last)
        y, s = y.to(dev, non_blocking=True), s.to(dev, non_blocking=True)
        pl, vl, _ = losses(model, x, y, s, bool(args.amp))
        opt.zero_grad(set_to_none=True)
        (pl + vl).backward()
        opt.step()
        sched.step()
        step += 1
        run[0] += pl.item()
        run[1] += vl.item()
        run[2] += 1
        if step % args.eval_every == 0 or step == total:
            vp, vv, top1 = evaluate(model, vx, vy, vs, bool(args.amp))
            sec = time.time() - t0
            log.write(f"{step}\t{step * args.batch}\t{sec:.0f}\t{run[0] / run[2]:.4f}\t{run[1] / run[2]:.4f}\t{vp:.4f}\t{vv:.4f}\t{top1:.4f}\n")
            log.flush()
            print(f"step {step}/{total} pos {step * args.batch} {step * args.batch / sec:.0f}/s train p {run[0] / run[2]:.3f} v {run[1] / run[2]:.4f} "
                  f"| val p {vp:.3f} v {vv:.4f} top1 {top1:.4f}", flush=True)
            run = [0.0, 0.0, 0]
        if time.time() > args.deadline:
            stopped = "deadline"
            break
    vp, vv, top1 = evaluate(model, vx, vy, vs, bool(args.amp))
    if args.export_only:
        step, t0 = int(last[0]), time.time() - float(last[2])
    else:
        torch.save({"state_dict": model.state_dict(), "config": {"ch": args.ch, "blocks": args.blocks, "arch": args.arch}, "args": vars(args)},
                   os.path.join(args.out, "model.pt"))
    summary = {"arch": args.arch, "ch": args.ch, "blocks": args.blocks, "params": sum(p.numel() for p in model.parameters()), "seed": args.seed,
               "train_positions_seen": step * args.batch, "train_set": int(len(idx)), "steps": step,
               "minutes": round((time.time() - t0) / 60, 1), "stopped": stopped, "val_positions": int(len(vidx)),
               "val_policy_ce": round(vp, 4), "val_value_bce": round(vv, 4), "val_top1": round(top1, 4)}
    if args.export:
        model.eval().float()
        fused = Fused(model).eval().to(dev).float()
        with torch.no_grad():
            xt = vx[:2048].float()
            a, b = model(xt)
            c, d = fused(xt.contiguous())
            summary["fused_max_abs_diff"] = [round((a - c).abs().max().item(), 6), round((b - d).abs().max().item(), 6)]
        fused = fused.cpu()
        torch.onnx.export(fused, (torch.zeros(1, 119, 9, 9),), os.path.join(args.out, "shogi_cnn_fp32.onnx"),
                          dynamo=False, opset_version=17, input_names=["input"], output_names=["policy", "value"],
                          do_constant_folding=True)
        import onnx
        g = onnx.load(os.path.join(args.out, "shogi_cnn_fp32.onnx"))
        summary["onnx_ops"] = sorted({n.op_type for n in g.graph.node})
        n = min(20000, len(vidx))
        np.save(os.path.join(args.out, "test_input.npy"), vfeat[:n])
        np.save(os.path.join(args.out, "test_move.npy"), vlab[:n].astype(np.int16))
        np.save(os.path.join(args.out, "test_score.npy"), vscore[:n].astype(np.int16))
        with torch.no_grad():
            am = torch.cat([fused(torch.from_numpy(vfeat[i:min(i + 4096, n)]).float())[0].argmax(1) for i in range(0, n, 4096)])
        np.save(os.path.join(args.out, "test_fp32_argmax.npy"), am.numpy().astype(np.int16))
        summary["test_fp32_top1"] = round(float((am.numpy() == vlab[:n]).mean()), 4)
        cidx = np.arange(args.calib_start, args.calib_start + 2000)
        np.save(os.path.join(args.out, "calib_input.npy"), features(vrecs, cidx))
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print("TRAIN_DONE " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
