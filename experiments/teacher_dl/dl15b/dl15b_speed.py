"""How fast can the DL Suisho 15b model put a value on positions on this machine's GPU? (a speed measurement, no verdict)

Measures positions/s (end to end with reading and the dlshogi input features, and
the GPU inference alone) for a few batch sizes, the GPU memory, whether half precision works, and checks the values against
the public DL-labelled data on a few hundred positions. Nothing is downloaded or installed: onnxruntime is not in the venv,
so the ONNX graph (opset 9; Conv, Sigmoid, Mul, Add, Gemm, Reshape, BatchNormalization, Constant) is run by a small torch
interpreter below. Read-only on the data.

    $VENV_PY -I experiments/teacher_dl/dl15b/dl15b_speed.py --device cuda      # the measurement (~5 min of GPU)
    $VENV_PY -I experiments/teacher_dl/dl15b/dl15b_speed.py --device cpu --rows 2048 --batches 64,256   # a dry run
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn.functional as F
import cshogi
import cshogi.dlshogi as dl

DATA = os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data"))
MODEL = f"{DATA}/work/dl_suisho15b_20261123/x/DLSuisho15b/eval/model.onnx"
PSV = f"{DATA}/teacher/dlsuisho15b_unique/dlsuisho_unique_001.bin"


def attrs(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


class OnnxNet(torch.nn.Module):
    """Runs the nodes of the graph in order. Only the ops this model uses."""

    def __init__(self, path):
        super().__init__()
        m = onnx.load(path)
        self.g = m.graph
        self.params = torch.nn.ParameterDict()
        self.key = {}
        for i, t in enumerate(self.g.initializer):
            k = f"p{i}"
            self.params[k] = torch.nn.Parameter(torch.from_numpy(numpy_helper.to_array(t).copy()), requires_grad=False)
            self.key[t.name] = k
        self.nodes = [(n.op_type, list(n.input), list(n.output), attrs(n)) for n in self.g.node]
        self.consts = {}
        for op, _, outs, a in self.nodes:
            if op == "Constant":
                self.consts[outs[0]] = torch.from_numpy(numpy_helper.to_array(a["value"]).copy())
        self.ins = [i.name for i in self.g.input if i.name not in self.key]
        self.outs = [o.name for o in self.g.output]
        last = {}
        for i, (_, ins, _, _) in enumerate(self.nodes):
            for n in ins:
                last[n] = i
        # names whose last use is node i (freed after it; keeps the GPU memory at a few layers, not the whole net)
        self.free = [[n for n in ins if last.get(n) == i and n not in self.outs] for i, (_, ins, _, _) in
                     enumerate(self.nodes)]

    def forward(self, x1, x2):
        v = {self.ins[0]: x1, self.ins[1]: x2}

        def get(name):
            if name in v:
                return v[name]
            if name in self.key:
                return self.params[self.key[name]]
            return self.consts[name]

        for i, (op, ins, outs, a) in enumerate(self.nodes):
            if op == "Constant":
                continue
            if op == "Conv":
                w = get(ins[0 + 1])
                b = get(ins[2]) if len(ins) > 2 and ins[2] else None
                p = a.get("pads", [0, 0, 0, 0])
                assert p[0] == p[2] and p[1] == p[3], p
                y = F.conv2d(get(ins[0]), w, b, stride=tuple(a.get("strides", [1, 1])), padding=(p[0], p[1]),
                             dilation=tuple(a.get("dilations", [1, 1])), groups=a.get("group", 1))
            elif op == "Sigmoid":
                y = torch.sigmoid(get(ins[0]))
            elif op == "Mul":
                y = get(ins[0]) * get(ins[1])
            elif op == "Add":
                y = get(ins[0]) + get(ins[1])
            elif op == "Reshape":
                shape = [int(s) for s in get(ins[1]).tolist()]
                y = get(ins[0]).reshape(shape)
            elif op == "Gemm":
                A, B = get(ins[0]), get(ins[1])
                if a.get("transA", 0):
                    A = A.t()
                if a.get("transB", 0):
                    B = B.t()
                y = a.get("alpha", 1.0) * (A @ B)
                if len(ins) > 2 and ins[2]:
                    y = y + a.get("beta", 1.0) * get(ins[2])
            elif op == "BatchNormalization":
                y = F.batch_norm(get(ins[0]), get(ins[3]), get(ins[4]), get(ins[1]), get(ins[2]), False, 0.0,
                                 a.get("epsilon", 1e-5))
            else:
                raise SystemExit(f"DL15B_SPEED unsupported op {op}")
            v[outs[0]] = y
            for n in self.free[i]:
                v.pop(n, None)
        return tuple(v[o] for o in self.outs)


def features(rows):
    n = len(rows)
    f1 = np.zeros((n, dl.FEATURES1_NUM, 9, 9), dtype=np.float32)
    f2 = np.zeros((n, dl.FEATURES2_NUM, 9, 9), dtype=np.float32)
    b = cshogi.Board()
    for i in range(n):
        b.set_psfen(rows["sfen"][i])
        dl.make_input_features(b, f1[i], f2[i])
    return f1, f2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rows", type=int, default=65536, help="rows read (a contiguous block from --start)")
    ap.add_argument("--start", type=int, default=100_000_000)
    ap.add_argument("--batches", default="256,1024,4096,8192")
    ap.add_argument("--check", type=int, default=512, help="rows used for the value check")
    ap.add_argument("--seconds", type=float, default=20.0, help="time per (batch, precision) for the GPU-only rate")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(2)
    dev = torch.device(args.device)
    res = dict(model=MODEL, psv=PSV, device=args.device, torch=torch.__version__, rows=args.rows, start=args.start)
    if dev.type == "cuda":
        res["gpu"] = torch.cuda.get_device_name(0)

    mm = np.memmap(PSV, dtype=cshogi.PackedSfenValue, mode="r")
    rows = np.array(mm[args.start:args.start + args.rows])
    t0 = time.perf_counter()
    f1, f2 = features(rows)
    tf = time.perf_counter() - t0
    res["features_per_s_one_core"] = args.rows / tf
    print(f"DL15B_FEATURES {args.rows} rows in {tf:.2f}s = {args.rows / tf:.0f}/s on one core", flush=True)

    net = OnnxNet(MODEL).to(dev).eval()
    batches = [int(x) for x in args.batches.split(",")]
    res["gpu_only"] = []
    out32 = None
    for prec in ("fp32", "fp16"):
        m = net if prec == "fp32" else OnnxNet(MODEL).to(dev).eval().half()
        dt = torch.float32 if prec == "fp32" else torch.float16
        for bs in batches:
            if bs > args.rows:
                continue
            x1 = torch.from_numpy(f1[:bs]).to(dev, dt)
            x2 = torch.from_numpy(f2[:bs]).to(dev, dt)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                for _ in range(3):
                    m(x1, x2)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                n, t0 = 0, time.perf_counter()
                while time.perf_counter() - t0 < args.seconds:
                    m(x1, x2)
                    n += 1
                    if dev.type == "cuda" and n % 4 == 0:
                        torch.cuda.synchronize()
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                el = time.perf_counter() - t0
            mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0
            r = dict(prec=prec, batch=bs, pos_per_s=n * bs / el, peak_mib=mem)
            res["gpu_only"].append(r)
            print(f"DL15B_GPU {prec} batch={bs} {n * bs / el:.0f} pos/s peak={mem:.0f}MiB", flush=True)

        # end to end on one core: features + transfer + inference, the largest batch
        bs = max(b for b in batches if b <= args.rows)
        with torch.inference_mode():
            t0 = time.perf_counter()
            done = 0
            vals = []
            while done + bs <= args.rows and time.perf_counter() - t0 < args.seconds * 2:
                a1, a2 = features(rows[done:done + bs])
                _, v = m(torch.from_numpy(a1).to(dev, dt), torch.from_numpy(a2).to(dev, dt))
                vals.append(v.float().cpu())
                done += bs
            el = time.perf_counter() - t0
        res.setdefault("end_to_end_one_core", []).append(dict(prec=prec, batch=bs, pos_per_s=done / el))
        print(f"DL15B_E2E {prec} batch={bs} {done / el:.0f} pos/s (one feature core)", flush=True)

        # values on the check rows
        with torch.inference_mode():
            c = args.check
            _, v = m(torch.from_numpy(f1[:c]).to(dev, dt), torch.from_numpy(f2[:c]).to(dev, dt))
            p = v.float().cpu().numpy().reshape(-1)
        if prec == "fp32":
            out32 = p
        else:
            res["fp16_vs_fp32_max_abs_winrate"] = float(np.max(np.abs(p - out32)))
            print(f"DL15B_FP16 max |p16 - p32| = {res['fp16_vs_fp32_max_abs_winrate']:.2e}", flush=True)

    # check against the public data's values (side to move, the score in the file)
    c = args.check
    s = rows["score"][:c].astype(np.float64)
    p = np.clip(out32.astype(np.float64), 1e-7, 1 - 1e-7)
    lg = np.log(p / (1 - p))
    keep = np.abs(s) < 3000
    a_fit = float(np.sum(lg[keep] * s[keep]) / np.sum(lg[keep] ** 2))
    corr = float(np.corrcoef(lg[keep], s[keep])[0, 1])
    pw = 1 / (1 + np.exp(-s / 600.0))
    res["check"] = dict(rows=c, kept_abs_lt_3000=int(keep.sum()), corr_logit_vs_score=corr, fitted_a=a_fit,
                        mae_winrate_a600=float(np.mean(np.abs(p - pw))),
                        mae_eval_fitted=float(np.mean(np.abs(a_fit * lg[keep] - s[keep]))),
                        sample=[(int(s[i]), round(float(a_fit * lg[i]), 1)) for i in range(8)])
    print("DL15B_CHECK " + json.dumps(res["check"]), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
    print("DL15B_SPEED_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
