"""Quantization-aware fine-tuning (QAT) of a trained base CNN for the laptop NPU (the step after run3: the 8-bit loss of
the run3 nets stayed at 2.6-2.9 points on the NPU, and the target is weights that keep up under power-of-two scales).

The laptop builds a "packed" net (dell/puct/pack_build.py, settings of pack_final.ps1 (not published): 16 boards in one 39x39 image,
M=2 indicator channels that keep the empty lines at 0, value head v2/v3 on the CPU in float) and quantizes it with
Quark's XINT8: one scale per tensor, every scale a power of two chosen by MinMSE on the 2,000 calibration positions,
8-bit symmetric values. The packing matters for the 8-bit loss: the indicator channels and the suppression weights
sit in the same tensors as the real values, so they move the chosen scales. A simulation of the single-board net gave
39.78% on the 20,000 test positions for run3_c192b10, the packed simulation 38.61% (agreement with the float best
move 77.6%), the laptop's 8-bit on the CPU 38.54% (76.4%). So this script trains through the packed form:

  - the trainable parameters are the folded single-board convs (BatchNorm folded in at the start, then no BatchNorm);
  - each step builds the packed weight tensors from them with pack_build.py's own code (indicator columns and rows are
    constants, refreshed every --recal steps from pack_build.measure on the current weights), packs the batch 16 boards
    per image, and fake-quantizes every packed weight tensor (MinMSE power-of-two scale per tensor, every step) and
    every tensor between ops (stem+ReLU, block conv1+ReLU, conv2, add+ReLU, policy relu(p + 8), value conv+ReLU;
    scales by MinMSE over the float packed net's activations on the 2,000 calibration positions, every --recal steps);
  - straight-through gradient inside the clamp range, zero outside; biases stay in float (not checked what the NPU does);
  - the policy conv weights are clipped to +-0.99 (the laptop's PACK_PCLIP) at the start and after every step.
Not imitated: Quark's own MinMSE details (histogram), its cross-layer equalization if the XINT8 default turns it on,
and the NPU's rounding (differs from the CPU's in about 11% of best moves).

Modes:
  train : fine-tune from --init (a train_cnn.py model.pt); write --out/model.pt in train_cnn.py's format (folded
          weights in the convs, BatchNorm set to identity, so the laptop's fold() gives back the same numbers), log.tsv,
          summary.json, qat_eval.json, and with --export the laptop files (shogi_cnn_fp32.onnx, test_fp32_argmax.npy,
          and copies of the calibration/test inputs and the copy masks from --ref-dir).
  eval  : float and simulated-8-bit top-1 of a model.pt (all positions / positions without a copy in run3's training).

Added 2026-11-29 for the Kaggle rerun (reports/npu_k1_rounding.md, K1). The defaults keep run4's behaviour:
  --act-round halfup : the tensors between ops are rounded half up, floor(x / s + 0.5), like the laptop NPU (11/22: the
                       NPU's 8-bit graph equals Quark's graph rounded half up, bit for bit). Weights keep round-half-even
                       (Quark quantizes them offline), and the MinMSE scale choice keeps round-half-even (Quark chooses).
  --seq-data DIR     : read the training batches in order from DIR (seq.bin + seq_lab.npy + seq_score.npy, written by
                       kaggle/make_k1_data.py: batch b = rows [b*batch, (b+1)*batch), exactly run4's batches).
  --ckpt-every N, --resume : write ckpt.pt every N steps (weights, optimizer, schedule, step, activation scales, packed
                       constants, start report); --resume continues from it (same batches from the next step).
  --target init      : the targets are the starting net's own float outputs (policy distribution and win rate; a frozen
                       copy of --init after folding and the policy clip) in place of the data's move and score, so the
                       steps only repair the 8-bit loss. Default "data" = the labels, as before.
  --device           : cuda (default) or cpu (the CPU is only for tiny tests).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time

import cshogi
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_cnn import SCALE, Batches, Fused, Net, features, load_labels  # noqa: E402

EXPS = list(range(-14, 8))  # candidate scales 2^k
PRELU = 8.0  # PACK_PRELU
PACK_ENV = dict(PACK_M="2", PACK_FK="1.0", PACK_MARGIN="1.3", PACK_VALUE="v1out", PACK_CLE="0", PACK_PCLIP="0",
                PACK_PRELU="8", PACK_WCLIP="", PACK_TSCALE="1", PACK_ISCALE="1", PACK_PHEAD="npu")  # pack_final.ps1


class _FQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, halfup=False):
        r = torch.floor(x * (1.0 / s) + 0.5) if halfup else torch.round(x * (1.0 / s))  # s a power of two: exact
        keep = (r >= -128) & (r <= 127)
        ctx.save_for_backward(keep)
        return r.clamp_(-128, 127).mul_(s)

    @staticmethod
    def backward(ctx, g):
        (keep,) = ctx.saved_tensors
        return g * keep, None, None


def fq(x, k, halfup=False):
    """Fake-quantize x to 8-bit symmetric with scale 2^k (straight-through inside the range, zero gradient outside).
    Works in x's dtype: k * 2^e with |k| <= 128 is exact in bf16. halfup: round half up (the NPU), else half even."""
    return _FQ.apply(x, 2.0 ** int(k), bool(halfup))


_CAND = {}


def sse_per_exp(x):
    """Squared error of 8-bit symmetric quantization of x for every candidate exponent (tensor [len(EXPS)])."""
    x = x.detach().float().flatten()
    if x.device not in _CAND:
        _CAND[x.device] = torch.exp2(torch.tensor(EXPS, dtype=torch.float32, device=x.device))[:, None]
    s = _CAND[x.device]
    out = torch.zeros(len(EXPS), dtype=torch.float64, device=x.device)
    for i in range(0, len(x), 1 << 21):
        c = x[i:i + (1 << 21)][None]
        out += ((torch.clamp(torch.round(c / s), -128, 127) * s - c) ** 2).sum(1).double()
    return out


def pad8(n):
    return (n + 7) // 8 * 8


def best_exp(sse):
    return EXPS[int(torch.argmin(sse))]


class QNet(nn.Module):
    """The folded single-board net (same function as train_cnn.Net in eval mode), float."""

    def __init__(self, ch, blocks):
        super().__init__()
        self.nb = blocks
        self.stem = nn.Conv2d(119, ch, 3, padding=1)
        self.c1 = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=1) for _ in range(blocks)])
        self.c2 = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=1) for _ in range(blocks)])
        self.p = nn.Conv2d(ch, 27, 1)
        self.v1, self.v2, self.v3 = nn.Conv2d(ch, 8, 1), nn.Linear(648, 64), nn.Linear(64, 1)

    def convs(self):  # pack_build.py's order: stem, then c1, c2 of each block
        out = [self.stem]
        for b in range(self.nb):
            out += [self.c1[b], self.c2[b]]
        return out

    def forward(self, x):
        x = F.relu(self.stem(x))
        for b in range(self.nb):
            x = F.relu(x + self.c2[b](F.relu(self.c1[b](x))))
        v = F.relu(self.v1(x)).flatten(1)
        return self.p(x).flatten(1), self.v3(F.relu(self.v2(v)))


def import_pack_build(ref_dir, tmp_dir):
    """Import dell/puct/pack_build.py with pack_final.ps1's settings (its module code reads argv and env)."""
    for k, v in PACK_ENV.items():
        os.environ[k] = v
    os.makedirs(tmp_dir, exist_ok=True)
    argv = sys.argv
    sys.argv = ["pack_build.py", ref_dir, ref_dir, tmp_dir, "4", "none"]
    sys.path.insert(0, os.path.join(HERE, "dell", "puct"))
    import pack_build as pb
    sys.argv = argv
    assert pb.G == 4 and pb.M == 2 and pb.VALUE == "v1out" and pb.PRELU == 8.0
    return pb


class PackSim:
    """Runs a QNet in the laptop's packed form, float or fake-quantized."""

    def __init__(self, q, pb, calib, dev, act_halfup=False):
        self.q, self.pb, self.calib, self.dev = q, pb, calib, dev
        self.act_halfup = act_halfup
        self.ind = torch.from_numpy(pb.IND).to(dev)
        self.act = {}

    @torch.no_grad()
    def refresh(self):
        """Indicator constants from pack_build.measure on the current weights, then activation scales (MinMSE over the
        float packed net on the calibration positions)."""
        pb, q = self.pb, self.q
        convs = [(m.weight.detach().float().cpu(), m.bias.detach().float().cpu()) for m in q.convs()]
        heads = {f"{n}.{t}": getattr(getattr(q, n), t).detach().float().cpu() for n in ("p", "v1", "v2", "v3") for t in ("weight", "bias")}
        need, act_in = pb.measure(convs, heads, q.nb)
        n = len(convs)
        kin = [pb.K0] + [pb.FK * act_in[k] for k in range(1, n)] + [1.0]
        for k in range(3, n, 2):
            kin[k] = max(kin[k], kin[k - 2])
        sup = [pb.MARGIN * need[k] for k in range(n)]
        packed = pb.Packed(convs, heads, q.nb, sup, kin)
        self.cols, self.rows = [], []
        for k, c in enumerate(packed.cs):
            co, ci = convs[k][0].shape[:2]
            self.cols.append(c.weight[:co, ci:].detach().clone().to(self.dev))
            self.rows.append(c.weight[co:].detach().clone().to(self.dev))
            assert float(c.bias[co:].abs().max()) == 0.0
        self.need, self.kin = need, kin
        collect = {}
        for i in range(0, len(self.calib), 400):
            self.forward(self.calib[i:i + 400], quant=False, collect=collect)
        old = self.act
        self.act = {k: best_exp(v) for k, v in collect.items()}
        return old

    def pack(self, xs):
        n = len(xs)
        ni = (n + 15) // 16
        img = torch.zeros(ni * 16, 119, 9, 9, device=self.dev, dtype=torch.float32)
        img[:n] = xs.float()
        img = img.reshape(ni, 4, 4, 119, 9, 9).permute(0, 3, 1, 4, 2, 5)  # [ni, 119, r, 9, c, 9]
        c = pad8(119 + self.pb.M)
        out = torch.zeros(ni, c, 4, 10, 4, 10, device=self.dev, dtype=torch.float32)
        out[:, :119, :, :9, :, :9] = img
        out = out.reshape(ni, c, 40, 40)[:, :, :39, :39].contiguous()
        out[:, 119:119 + self.pb.M] = self.ind * self.pb.K0
        return out.contiguous(memory_format=torch.channels_last)

    @staticmethod
    def cells(t, n):
        ni, c = t.shape[:2]
        t = F.pad(t, (0, 1, 0, 1)).reshape(ni, c, 4, 10, 4, 10)[:, :, :, :9, :, :9]  # [ni, c, r, 9, cc, 9]
        return t.permute(0, 2, 4, 1, 3, 5).reshape(ni * 16, c * 81)[:n]

    def forward(self, xs, quant, collect=None):
        """xs: [n, 119, 9, 9] boards. Returns (policy logits [n, 2187] (relu(p + 8) - 8), value logits [n])."""
        q, n, M = self.q, len(xs), self.pb.M

        def A(name, t):
            if collect is not None:
                collect[name] = collect.get(name, 0) + sse_per_exp(t)
                return t
            return fq(t, self.act[name], self.act_halfup) if quant else t

        def W(w):
            return fq(w, best_exp(sse_per_exp(w))) if quant else w

        # every tensor is padded with zero channels to a multiple of 8 (faster on the GPU). Zero weights and zero
        # activations quantize exactly, so they do not change any MinMSE choice or any result.
        def cv(k, t):
            m = q.convs()[k]
            w = torch.cat([torch.cat([m.weight, self.cols[k]], 1), self.rows[k]], 0)
            w = F.pad(w, (0, 0, 0, 0, 0, t.shape[1] - w.shape[1], 0, pad8(w.shape[0]) - w.shape[0]))
            b = F.pad(m.bias, (0, w.shape[0] - m.bias.shape[0]))
            return F.conv2d(t, W(w).contiguous(memory_format=torch.channels_last), b, padding=1)

        def head(m, t, extra_bias=0.0):
            w = F.pad(m.weight, (0, 0, 0, 0, 0, t.shape[1] - m.weight.shape[1]))
            return F.conv2d(t, W(w), m.bias + extra_bias)

        x = self.pack(xs)
        x = A("stem", F.relu(cv(0, x)))
        for b in range(q.nb):
            h = A(f"b{b}.h", F.relu(cv(1 + 2 * b, x)))
            y = A(f"b{b}.y", cv(2 + 2 * b, h))
            x = A(f"b{b}.o", F.relu(x + y))
        pr = self.pb.PRELU
        p = A("p", F.relu(head(q.p, x, pr)))
        v = A("v1", F.relu(head(q.v1, x)))
        v = self.cells(v.float(), n)
        v = q.v3(F.relu(q.v2(v))).squeeze(1)
        return self.cells(p.float(), n) - pr, v


class SeqBatches(torch.utils.data.IterableDataset):
    """Training batches read in order from --seq-data (batch b = rows [b*batch, (b+1)*batch)), from batch `start` on.
    Each DataLoader worker takes every n-th batch, so the loader yields them in order (as train_cnn.Batches does)."""

    def __init__(self, d, batch, start, steps):
        self.d, self.batch, self.start, self.steps = d, batch, start, steps

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        recs = np.memmap(os.path.join(self.d, "seq.bin"), dtype=cshogi.PackedSfenValue, mode="r")
        lab = np.load(os.path.join(self.d, "seq_lab.npy"), mmap_mode="r")
        score = np.load(os.path.join(self.d, "seq_score.npy"), mmap_mode="r")
        assert len(recs) == len(lab) == len(score) >= self.steps * self.batch
        for b in range(self.start + wid, self.steps, nw):
            r = np.arange(b * self.batch, (b + 1) * self.batch)
            yield (torch.from_numpy(features(recs, r)), torch.from_numpy(np.asarray(lab[r]).astype(np.int64)),
                   torch.from_numpy(np.asarray(score[r]).astype(np.float32)))


def fold(conv, bn):
    s = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
    w = conv.weight.double() * s[:, None, None, None]
    b = bn.bias.double() - bn.running_mean.double() * s
    return w.float(), b.float()


def pairs(q, net):
    return [(q.stem, net.stem, net.bs)] + [(q.c1[i], b.c1, b.b1) for i, b in enumerate(net.blocks)] + \
           [(q.c2[i], b.c2, b.b2) for i, b in enumerate(net.blocks)]


def from_model_pt(path, pclip):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    assert cfg.get("arch", "base") == "base"
    net = Net(cfg["ch"], cfg["blocks"], "base")
    net.load_state_dict(ck["state_dict"])
    net.eval()
    q = QNet(cfg["ch"], cfg["blocks"])
    with torch.no_grad():
        for dst, conv, bn in pairs(q, net):
            w, b = fold(conv, bn)
            dst.weight.copy_(w)
            dst.bias.copy_(b)
        for n in ("p", "v1", "v2", "v3"):
            getattr(q, n).load_state_dict(getattr(net, n).state_dict())
        if pclip > 0:
            q.p.weight.clamp_(-pclip, pclip)
    return q, cfg


def init_targets(teacher, x):
    """The frozen float net's policy distribution and win rate. The policy logits get the packed form's floor (>= -8).
    TF32 off: its inputs and weights are not 8-bit values, so TF32 convs would not be exact here."""
    with torch.no_grad(), no_tf32():
        p, v = teacher(x.float())
        return torch.softmax(p.float().clamp_min(-PRELU), 1), torch.sigmoid(v.float().squeeze(1))


def losses(p, v, tp, tv):
    """tp: class indices [n] or distributions [n, 2187]; tv: win rates [n]."""
    return F.cross_entropy(p.float(), tp), F.binary_cross_entropy_with_logits(v.float(), tv)


def to_model_pt(q, cfg, path, extra):
    """train_cnn.py's format: conv = folded weight, BatchNorm = identity (mean 0, var 1 - eps, weight 1, bias = folded
    bias), so that fold() on the laptop gives back these numbers."""
    net = Net(cfg["ch"], cfg["blocks"], "base")
    with torch.no_grad():
        for src, conv, bn in pairs(q, net):
            conv.weight.copy_(src.weight.float().cpu())
            bn.weight.fill_(1.0)
            bn.bias.copy_(src.bias.float().cpu())
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0 - bn.eps)
        for n in ("p", "v1", "v2", "v3"):
            getattr(net, n).load_state_dict({k: v.float().cpu() for k, v in getattr(q, n).state_dict().items()})
    torch.save({"state_dict": net.state_dict(), "config": cfg, **extra}, path)
    return net.eval()


def load_eval_sets(a, dev):
    vidx, vlab, _ = load_labels(a.val_labels)
    vmask = np.load(os.path.join(a.ref_dir, "val21999_copy_in_run3_train.npy"))
    vx = None
    if a.val_psv != "none":  # "none": only the exported 20,000 test positions
        vrecs = np.memmap(a.val_psv, dtype=cshogi.PackedSfenValue, mode="r")
        vx = torch.from_numpy(features(vrecs, vidx)).to(dev)
    tx = torch.from_numpy(np.load(os.path.join(a.ref_dir, "test_input.npy"))).to(dev)
    tmove = np.load(os.path.join(a.ref_dir, "test_move.npy")).astype(np.int64)
    tmask = np.load(os.path.join(a.ref_dir, "test20k_copy_in_run3_train.npy"))
    assert len(vmask) == len(vidx) and len(tmask) == len(tx) == len(tmove)
    assert (tmove == vlab[:len(tmove)]).all(), "test_move must be the first 20,000 validation labels"
    calib = torch.from_numpy(np.load(os.path.join(a.ref_dir, "calib_input.npy"))).to(dev)
    return dict(vx=vx, vy=vlab, vmask=vmask, tx=tx, ty=tmove, tmask=tmask, calib=calib)


@torch.no_grad()
def top1(fn, x):
    return torch.cat([fn(x[i:i + 2048].float())[0].argmax(1) for i in range(0, len(x), 2048)]).cpu().numpy()


class no_tf32:
    def __enter__(self):
        self.old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.old


def report(q, sim, sets, tag, refresh=True, save=None):
    with no_tf32():
        return _report(q, sim, sets, tag, refresh, save)


def _report(q, sim, sets, tag, refresh=True, save=None):
    """Float (single board) and simulated 8-bit (packed) top-1, all / no copy, on val 21,999 and test 20,000.
    save: a directory; the per-position best moves go to argmax_<tag>_<float|int8sim>_<val|test>.npy (for paired tests)."""
    if refresh:
        sim.refresh()
    out = {"tag": tag}
    for sn, x, y, m in (("val", sets["vx"], sets["vy"], sets["vmask"]), ("test", sets["tx"], sets["ty"], sets["tmask"])):
        if x is None:
            continue
        af = top1(q, x)
        aq = top1(lambda t: sim.forward(t, quant=True), x)
        for qn, am in (("float", af), ("int8sim", aq)):
            hit = am == y
            out[f"{qn}_{sn}_all"] = round(100 * float(hit.mean()), 2)
            out[f"{qn}_{sn}_nocopy"] = round(100 * float(hit[~m].mean()), 2)
            if save:
                np.save(os.path.join(save, f"argmax_{tag}_{qn}_{sn}.npy"), am.astype(np.int16))
        out[f"int8sim_agree_float_{sn}"] = round(100 * float((af == aq).mean()), 2)
    out["act_exp"] = dict(sim.act)
    print("QAT_EVAL " + json.dumps({k: v for k, v in out.items() if k != "act_exp"}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--init", required=True, help="train_cnn.py model.pt to start from / to evaluate")
    ap.add_argument("--ref-dir", required=True, help="run3 folder with calib/test npy files and the copy masks")
    ap.add_argument("--val-psv", required=True, help="PSV of the 21,999 validation positions, or none")
    ap.add_argument("--val-labels", required=True)
    ap.add_argument("--psv", nargs="+")
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--pclip", type=float, default=0.99)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--recal", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1119)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--act-round", choices=["even", "halfup"], default="even")
    ap.add_argument("--seq-data", default="")
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--target", choices=["data", "init"], default="data")
    a = ap.parse_args()
    dev = a.device
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    pb = import_pack_build(a.ref_dir, os.path.join(a.out, "pack_tmp"))
    sets = load_eval_sets(a, dev)
    q, cfg = from_model_pt(a.init, a.pclip)
    q = q.to(dev)
    sim = PackSim(q, pb, sets["calib"], dev, act_halfup=a.act_round == "halfup")
    teacher = copy.deepcopy(q).eval().requires_grad_(False) if a.target == "init" else None  # before any resume

    if a.mode == "eval":
        json.dump(report(q, sim, sets, "eval", save=a.out), open(os.path.join(a.out, "eval.json"), "w"), indent=1)
        return

    assert a.batch % 16 == 0
    opt = torch.optim.AdamW(q.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    step, elapsed = 0, 0.0
    run, changed = [0.0, 0.0, 0], []  # sums since the last log row
    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        assert ck["args"]["steps"] == a.steps and ck["args"]["batch"] == a.batch and ck["args"]["act_round"] == a.act_round
        assert ck["args"].get("target", "data") == a.target
        q.load_state_dict(ck["q"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        sim.act, sim.cols, sim.rows, sim.need, sim.kin = ck["act"], ck["cols"], ck["rows"], ck["need"], ck["kin"]
        step, elapsed, start = ck["step"], ck["elapsed"], ck["start"]
        run, changed = ck.get("run", run), ck.get("changed", changed)
        print(f"QAT_RESUMED step {step} elapsed_min {elapsed / 60:.1f}", flush=True)
    else:
        start = report(q, sim, sets, "start", save=a.out)
    if a.seq_data:
        print(f"train set: {a.seq_data} in order, {a.steps} steps of {a.batch}, from step {step}", flush=True)
        dl = torch.utils.data.DataLoader(SeqBatches(a.seq_data, a.batch, step, a.steps), batch_size=None,
                                         num_workers=a.workers, pin_memory=True, prefetch_factor=8)
    else:
        assert step == 0, "--resume needs --seq-data"
        psvs = list(dict.fromkeys(a.psv))
        parts = [(psvs.index(p),) + load_labels(d) for p, d in zip(a.psv, a.labels)]
        fid = np.concatenate([np.full(len(i), k, np.uint8) for k, i, _, _ in parts])
        idx = np.concatenate([i for _, i, _, _ in parts]).astype(np.int32)
        lab = np.concatenate([l for _, _, l, _ in parts]).astype(np.int16)
        score = np.concatenate([c for _, _, _, c in parts])
        del parts
        print(f"train set {len(idx)} positions, {a.steps} steps of {a.batch}", flush=True)
        dl = torch.utils.data.DataLoader(Batches(psvs, fid, idx, lab, score, a.batch, a.seed, 1), batch_size=None,
                                         num_workers=a.workers, pin_memory=True, prefetch_factor=8)
    resumed, resumed_at = step > 0, step
    log_path = os.path.join(a.out, "log.tsv")
    head = ("step\tpositions\tsec\ttrain_policy\ttrain_value\tfloat_val_all\tint8sim_val_all\tint8sim_val_nocopy\t"
            "float_test_all\tint8sim_test_all\tact_exp_changed\n")
    old = open(log_path).read().split("\n")[1:-1] if resumed and os.path.exists(log_path) else []  # not the header, not a half-written last line
    with open(log_path + ".tmp", "w") as f:  # a resumed run does the steps after the checkpoint again: drop their rows
        f.write(head + "".join(r + "\n" for r in old if int(r.split("\t")[0]) <= step))
    os.replace(log_path + ".tmp", log_path)
    log = open(log_path, "a")
    # TF32 only for the convs (their quantized inputs and weights are exact in TF32); the value FC layers stay fp32
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = False, True
    t0 = time.time() - elapsed
    stopped = "done"
    speed, t_prev = [0.0, 0], time.time()  # training steps only (batch wait included; no evaluation, scale choice or checkpoint)

    def log_row(r, sec):
        g = lambda k: r.get(k, "")
        log.write(f"{step}\t{step * a.batch}\t{sec:.0f}\t{run[0] / max(run[2], 1):.4f}\t{run[1] / max(run[2], 1):.4f}\t"
                  f"{g('float_val_all')}\t{g('int8sim_val_all')}\t{g('int8sim_val_nocopy')}\t{g('float_test_all')}\t{g('int8sim_test_all')}\t"
                  f"{' '.join(changed)}\n")
        log.flush()
    if step >= a.steps:
        dl = []
    for x, y, s in dl:
        x = x.to(dev, non_blocking=True)
        y, s = y.to(dev, non_blocking=True), s.to(dev, non_blocking=True)
        p, v = sim.forward(x, quant=True)  # fp32 (TF32 convs: exact on the quantized inputs and weights)
        tp, tv = init_targets(teacher, x) if teacher is not None else (y, torch.sigmoid(s / SCALE))
        pl, vl = losses(p, v, tp, tv)
        opt.zero_grad(set_to_none=True)
        (pl + vl).backward()
        opt.step()
        sched.step()
        if a.pclip > 0:
            with torch.no_grad():
                q.p.weight.clamp_(-a.pclip, a.pclip)
        step += 1
        run[0] += pl.item()
        run[1] += vl.item()
        run[2] += 1
        if step > resumed_at + 20:  # .item() above waited for the GPU
            speed[0] += time.time() - t_prev
            speed[1] += 1
        if step % a.recal == 0 and step < a.steps:
            with no_tf32():
                old = sim.refresh()
            changed += [f"{step}:{n}:{old[n]}>{sim.act[n]}" for n in sim.act if old.get(n) != sim.act[n]]
        if (step % a.eval_every == 0 or step in (1, 20, 100)) and step < a.steps:  # the last step: the final report below
            r = report(q, sim, sets, f"step{step}", refresh=False)
            sec = time.time() - t0
            g = lambda k: r.get(k, "")
            log_row(r, sec)
            print(f"step {step}/{a.steps} {step * a.batch / sec:.0f} pos/s lr {sched.get_last_lr()[0]:.2e} train p {run[0] / max(run[2], 1):.3f} "
                  f"v {run[1] / max(run[2], 1):.4f} | float {g('float_val_all')} int8sim {g('int8sim_val_all')} / {g('int8sim_val_nocopy')} "
                  f"(test {g('float_test_all')} / {g('int8sim_test_all')}) changed {len(changed)}", flush=True)
            run, changed = [0.0, 0.0, 0], []
        if a.ckpt_every and step % a.ckpt_every == 0 and step < a.steps:
            tmp = ckpt_path + ".tmp"
            torch.save({"q": q.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                        "elapsed": time.time() - t0, "act": dict(sim.act), "cols": sim.cols, "rows": sim.rows,
                        "need": sim.need, "kin": sim.kin, "start": start, "run": list(run), "changed": list(changed), "args": vars(a)}, tmp)
            os.replace(tmp, ckpt_path)
            print(f"QAT_CKPT step {step}", flush=True)
        if step >= a.steps:
            break
        if time.time() > a.deadline:
            stopped = "deadline"
            break
        t_prev = time.time()
    minutes = round((time.time() - t0) / 60, 1)
    net = to_model_pt(q, cfg, os.path.join(a.out, "model.pt"), {"args": vars(a), "qat": True, "steps": step, "stopped": stopped}).to(dev)
    print(f"QAT_SAVED step {step} stopped {stopped} minutes {minutes}", flush=True)
    if speed[1]:
        print(f"QAT_SPEED steps {speed[1]} sec_per_step {speed[0] / speed[1]:.4f}", flush=True)
    sec = time.time() - t0
    final = report(q, sim, sets, "final", save=a.out)
    if run[2]:
        log_row(final, sec)  # the steps since the last row, so that every step's loss is in the log
    json.dump({"start": start, "final": final}, open(os.path.join(a.out, "qat_eval.json"), "w"), indent=1)
    with torch.no_grad():  # the written model.pt (train_cnn.Net, eval) must give the same policy as the folded QNet
        xt = sets["tx"][:2048].float()
        d = (net(xt)[0] - q(xt)[0]).abs().max().item()
    summary = {"init": a.init, "ch": cfg["ch"], "blocks": cfg["blocks"], "steps": step, "batch": a.batch, "positions_seen": step * a.batch,
               "lr": a.lr, "target": a.target, "minutes": minutes, "stopped": stopped, "pclip": a.pclip, "model_pt_vs_qnet_max_abs_diff": round(d, 6),
               "pack_env": PACK_ENV, **{k: v for k, v in final.items() if k not in ("tag", "act_exp")},
               "start": {k: v for k, v in start.items() if k not in ("tag", "act_exp")}}
    if a.export:
        fused = Fused(net.cpu().float().eval()).eval()
        onnx_path = os.path.join(a.out, "shogi_cnn_fp32.onnx")
        torch.onnx.export(fused, (torch.zeros(1, 119, 9, 9),), onnx_path, dynamo=False, opset_version=17,
                          input_names=["input"], output_names=["policy", "value"], do_constant_folding=True)
        import onnx
        summary["onnx_ops"] = sorted({n.op_type for n in onnx.load(onnx_path).graph.node})
        am = top1(fused, sets["tx"].cpu())
        np.save(os.path.join(a.out, "test_fp32_argmax.npy"), am.astype(np.int16))
        summary["test_fp32_top1"] = round(float((am == sets["ty"]).mean()), 4)
        for f in ("calib_input.npy", "test_input.npy", "test_move.npy", "test_score.npy",
                  "test20k_copy_in_run3_train.npy", "val21999_copy_in_run3_train.npy"):
            shutil.copyfile(os.path.join(a.ref_dir, f), os.path.join(a.out, f))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print("QAT_DONE " + json.dumps(summary, ensure_ascii=False), flush=True)
    if stopped != "done" or step != a.steps:
        sys.exit(3)


if __name__ == "__main__":
    main()
