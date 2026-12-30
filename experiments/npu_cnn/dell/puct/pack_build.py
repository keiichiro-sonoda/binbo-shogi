"""Build a "packed" version of the trained base CNN: G x G boards (9x9 each, 1 empty line between) in one image.

The trained net is plain Conv / Add / ReLU (BatchNorm folded). To keep the empty lines at zero after every layer
without any extra operator, M extra channels are added: "indicators" that are positive on the empty lines and 0 on
boards. Each 3x3 conv gets a negative centre tap from the indicators to every real output channel, so the conv output
on an empty line is negative and the following ReLU makes it 0. The indicators carry themselves (centre tap, or the
residual add). The value head's Linear(648 -> 64) becomes a 9x9 conv with stride 10: every board gets its own value.

The first try used one indicator with value 1 and a weight of about -20: the 8-bit weight scale (one per tensor) then
rounded all real weights to 0 (label accuracy 3%). Now the suppression needed is measured per conv, the indicator
value follows the activation range of each tensor, and M channels share the weight, so it stays about the size of
the real weights.

usage: python pack_build.py <model_dir with model.pt> <data_dir with calib_input.npy/test_input.npy> <out_dir> [G=4] [stage]
  stage: all (default) / analyze / fp32 (build + check only) / quant / eval (NPU) / evalcpu (8-bit on the CPU)
  env: PACK_M (4), PACK_FK (0.7), PACK_MARGIN (1.4), PACK_TAG (file name stem, default pack<G>)
Prints PACK_CHECK (fp32 packed vs fp32 single, must be ~0) and PACK_EVAL lines (agreement with labels, speed).
"""

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

model_dir, data_dir, out_dir = sys.argv[1:4]
G = int(sys.argv[4]) if len(sys.argv) > 4 else 4
stage = sys.argv[5] if len(sys.argv) > 5 else "all"
S = 10 * G - 1
NB = G * G
os.makedirs(out_dir, exist_ok=True)
M = int(os.environ.get("PACK_M", "4"))  # number of indicator channels
FK = float(os.environ.get("PACK_FK", "0.7"))  # indicator value = FK * (largest activation of that tensor in calibration)
MARGIN = float(os.environ.get("PACK_MARGIN", "1.4"))  # suppression = MARGIN * (largest natural output on an empty line)
VALUE = os.environ.get("PACK_VALUE", "conv9")  # conv9: 9x9 stride-10 conv in the graph / v1out / none
K0 = 64.0  # indicator value in the input (inputs are 0/1, so an integer scale keeps them exact)
TAG = os.environ.get("PACK_TAG", f"pack{G}")
FP = os.path.join(out_dir, f"{TAG}_fp32.onnx")
Q = os.path.join(out_dir, f"{TAG}_xint8.onnx")
INSTALL = os.environ.get("RYZEN_AI_INSTALLATION_PATH", r"C:\Program Files\RyzenAI\1.7.0")
XCLBIN = os.path.join(INSTALL, "voe-4.0-win_amd64", "xclbins", "phoenix", "4x4.xclbin")

IND = np.ones((S, S), dtype=np.float32)
for _r in range(G):
    for _c in range(G):
        IND[_r * 10 : _r * 10 + 9, _c * 10 : _c * 10 + 9] = 0
calib = np.load(os.path.join(data_dir, "calib_input.npy"), mmap_mode="r")
test = np.load(os.path.join(data_dir, "test_input.npy"), mmap_mode="r")


def fold(sd, conv, bn):
    w = sd[conv + ".weight"].double()
    g, b, m, v = (sd[f"{bn}.{k}"].double() for k in ("weight", "bias", "running_mean", "running_var"))
    s = g / torch.sqrt(v + 1e-5)
    return (w * s[:, None, None, None]).float(), (b - m * s).float()


def load_folded():
    ck = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    convs = [fold(sd, "stem", "bs")]
    for i in range(nb):
        convs.append(fold(sd, f"blocks.{i}.c1", f"blocks.{i}.b1"))
        convs.append(fold(sd, f"blocks.{i}.c2", f"blocks.{i}.b2"))
    heads = {k: sd[k].float() for k in ("p.weight", "p.bias", "v1.weight", "v1.bias", "v2.weight", "v2.bias", "v3.weight", "v3.bias")}
    assert not any(k.startswith("attn.") for k in sd), "packing only works for the base arch (no global ops)"
    if CLE:
        convs = [(w.double(), b.double()) for w, b in convs]
        heads = {k: v.double() for k, v in heads.items()}
        equalize(convs, heads, nb)
        convs = [(w.float(), b.float()) for w, b in convs]
        heads = {k: v.float() for k, v in heads.items()}
    if PCLIP > 0:  # the few large policy weights only push impossible moves far down; clipping them keeps the best move
        heads["p.weight"] = heads["p.weight"].clamp(-PCLIP, PCLIP)
    if TSCALE != "1" or ISCALE != "1":
        # Rescale the tensors without changing the function (ReLU is positively homogeneous): the trunk tensors (stem output,
        # block outputs) by ts and the tensor inside block b by isc[b]. XINT8 rounds every tensor's step to a power of
        # two, so where the values sit inside that step matters. "auto": put the largest calibration value of the tensor at
        # FILL x (the next power of two).
        x = torch.from_numpy(np.asarray(calib[:2000], dtype=np.float32))
        with torch.no_grad():
            x = F.relu(F.conv2d(x, *convs[0], padding=1))
            tmax, imax = float(x.max()), []
            for b in range(nb):
                h = F.relu(F.conv2d(x, *convs[1 + 2 * b], padding=1))
                imax.append(float(h.max()))
                x = F.relu(x + F.conv2d(h, *convs[2 + 2 * b], padding=1))
                tmax = max(tmax, float(x.max()))
        fit = lambda m: 2.0 ** np.ceil(np.log2(m)) * FILL / m
        ts = fit(tmax) if TSCALE == "auto" else float(TSCALE)
        isc = [fit(m) for m in imax] if ISCALE == "auto" else [float(ISCALE)] * nb
        print(f"SCALE trunk max={tmax:.2f} ts={ts:.3f} inner max=" + " ".join(f"{m:.1f}" for m in imax) + " isc=" + " ".join(f"{s:.2f}" for s in isc))
        convs[0] = (convs[0][0] * ts, convs[0][1] * ts)
        for b in range(nb):
            w1, b1 = convs[1 + 2 * b]
            w2, b2 = convs[2 + 2 * b]
            convs[1 + 2 * b] = (w1 * (isc[b] / ts), b1 * isc[b])
            convs[2 + 2 * b] = (w2 * (ts / isc[b]), b2 * ts)
        heads["p.weight"] = heads["p.weight"] / ts
        heads["v1.weight"] = heads["v1.weight"] / ts
    if WCLIP:  # "k:c,k:c": clip the weights of conv k to +-c
        for item in WCLIP.split(","):
            k, c = item.split(":")
            convs[int(k)] = (convs[int(k)][0].clamp(-float(c), float(c)), convs[int(k)][1])
    return convs, heads, nb


PCLIP = float(os.environ.get("PACK_PCLIP", "0"))  # clip the policy conv weights to +-PCLIP (0 = off)
PRELU = float(os.environ.get("PACK_PRELU", "0"))  # policy output = relu(logit + PRELU): cuts the very negative logits (0 = off)
WCLIP = os.environ.get("PACK_WCLIP", "")
TSCALE = os.environ.get("PACK_TSCALE", "1")  # a number or "auto", see load_folded
ISCALE = os.environ.get("PACK_ISCALE", "1")
FILL = float(os.environ.get("PACK_FILL", "0.97"))
# PACK_PHEAD=cpu: the graph outputs the trunk (ch x 9 x 9 per board, 8-bit) and the 1x1 policy conv is done outside in fp32
# with the original weights (the Tachyon split: trunk on the NPU, heads on the CPU). Use with PACK_PCLIP=0 PACK_PRELU=0.
PHEAD = os.environ.get("PACK_PHEAD", "npu")


CLE = int(os.environ.get("PACK_CLE", "0"))  # rounds of cross-layer equalization before packing (0 = off)


def equalize(convs, heads, nb):
    """Cross-layer equalization (the function of the net does not change: ReLU commutes with a positive per-channel scale).
    Inside a block the channels between c1 and c2 can be scaled freely. The trunk channels share one scale across the stem,
    every block's c2 (producers) and every block's c1 plus the two head convs (consumers). Each scale is chosen so that the
    largest |weight| of the channel is the same on the producer side and on the consumer side. Edits convs / heads in place."""
    amax = lambda t, dims: t.abs().amax(dim=dims)
    for _ in range(CLE):
        for b in range(nb):
            (w1, b1), (w2, _b2) = convs[1 + 2 * b], convs[2 + 2 * b]
            r1, r2 = amax(w1, (1, 2, 3)), amax(w2, (0, 2, 3))
            s = torch.where((r1 > 1e-8) & (r2 > 1e-8), torch.sqrt(r1 / r2.clamp_min(1e-12)), torch.ones_like(r1))
            w1 /= s[:, None, None, None]
            b1 /= s
            w2 *= s[None, :, None, None]
        prod = [0] + [2 + 2 * b for b in range(nb)]
        cons = [convs[1 + 2 * b][0] for b in range(nb)] + [heads["p.weight"], heads["v1.weight"]]
        r1 = torch.stack([amax(convs[k][0], (1, 2, 3)) for k in prod]).amax(0)
        r2 = torch.stack([amax(w, (0, 2, 3)) for w in cons]).amax(0)
        s = torch.where((r1 > 1e-8) & (r2 > 1e-8), torch.sqrt(r1 / r2.clamp_min(1e-12)), torch.ones_like(r1))
        for k in prod:
            convs[k][0].div_(s[:, None, None, None])
            convs[k][1].div_(s)
        for w in cons:
            w.mul_(s[None, :, None, None])


class Single(nn.Module):
    """The folded single-board net (same function as the trained one). Keeps each conv's max |output|."""

    def __init__(self, convs, heads, nb):
        super().__init__()
        self.convs, self.heads, self.nb, self.maxabs = convs, heads, nb, [0.0] * len(convs)

    def conv(self, i, x):
        y = F.conv2d(x, self.convs[i][0], self.convs[i][1], padding=1)
        self.maxabs[i] = max(self.maxabs[i], float(y.abs().max()))
        return y

    def forward(self, x):
        h = self.heads
        x = F.relu(self.conv(0, x))
        for b in range(self.nb):
            x = F.relu(x + self.conv(2 + 2 * b, F.relu(self.conv(1 + 2 * b, x))))
        p = F.conv2d(x, h["p.weight"], h["p.bias"]).flatten(1)
        v = F.relu(F.conv2d(x, h["v1.weight"], h["v1.bias"])).flatten(1)
        return p, F.linear(F.relu(F.linear(v, h["v2.weight"], h["v2.bias"])), h["v3.weight"], h["v3.bias"])


class Packed(nn.Module):
    """sup[k]: total suppression of conv k on an empty line. kin[k]: indicator value in conv k's input tensor
    (kin has one more entry than convs; the last one is unused)."""

    def __init__(self, convs, heads, nb, sup, kin):
        super().__init__()
        self.nb = nb
        self.cs = nn.ModuleList()
        n = len(convs)
        for i, (w, b) in enumerate(convs):
            co, ci = w.shape[:2]
            c = nn.Conv2d(ci + M, co + M, 3, padding=1)
            with torch.no_grad():
                c.weight.zero_()
                c.bias.zero_()
                c.weight[:co, :ci] = w
                c.bias[:co] = b
                c.weight[:co, ci:, 1, 1] = -sup[i] / (M * kin[i])
                # Indicator rows. Stem / first conv of a block (followed by ReLU): set the next tensor's value.
                # Second conv of a block (added to the block input): raise the value from kin[i - 1] to kin[i + 1].
                if i == 0 or i % 2 == 1:
                    gain = kin[i + 1] / kin[i]
                else:
                    gain = (kin[i + 1] - kin[i - 1]) / kin[i] if i + 1 < n else 0.0
                    assert gain >= 0, "indicator value must not go down across a block"
                for j in range(M):
                    c.weight[co + j, ci + j, 1, 1] = gain
            self.cs.append(c)

        def head(w, b, k=1, stride=1, cin_extra=0):
            c = nn.Conv2d(w.shape[1] + cin_extra, w.shape[0], k, stride=stride)
            with torch.no_grad():
                c.weight.zero_()
                c.weight[:, : w.shape[1]] = w
                c.bias.copy_(b)
            return c

        if PHEAD == "cpu":  # identity 1x1 conv that drops the indicator channels
            ch = heads["p.weight"].shape[1]
            self.p = head(torch.eye(ch).reshape(ch, ch, 1, 1), torch.zeros(ch), cin_extra=M)
        else:
            self.p = head(heads["p.weight"], heads["p.bias"] + PRELU, cin_extra=M)
        self.v1 = head(heads["v1.weight"], heads["v1.bias"], cin_extra=M)
        self.v2 = head(heads["v2.weight"].reshape(-1, heads["v1.weight"].shape[0], 9, 9), heads["v2.bias"], k=9, stride=10)
        self.v3 = head(heads["v3.weight"].reshape(1, -1, 1, 1), heads["v3.bias"])

    def policy(self, x):
        # PRELU: the search only needs the logits up to a constant (softmax), so shift and cut the far-negative side
        return F.relu(self.p(x)) if (PRELU > 0 or PHEAD == "cpu") else self.p(x)  # the shift itself is in the bias (see __init__)

    def forward(self, x):
        x = F.relu(self.cs[0](x))
        for b in range(self.nb):
            x = F.relu(x + self.cs[2 + 2 * b](F.relu(self.cs[1 + 2 * b](x))))
        if VALUE == "none":
            return self.policy(x), self.v1(x)[:, :1, :1, :1] * 0
        if VALUE == "v1out":  # the two small value layers are then done outside (numpy), per board
            return self.policy(x), F.relu(self.v1(x))
        return self.policy(x), self.v3(F.relu(self.v2(F.relu(self.v1(x)))))


def pack(xs, k0=K0):
    """xs: [n <= G*G, 119, 9, 9] -> [1, 119 + M, S, S] float32 (boards row-major; unused boards stay empty)."""
    out = np.zeros((1, 119 + M, S, S), dtype=np.float32)
    out[0, 119:] = IND * k0
    for k in range(len(xs)):
        r, c = divmod(k, G)
        out[0, :119, r * 10 : r * 10 + 9, c * 10 : c * 10 + 9] = xs[k]
    return out


def unpack(p, v, n):
    pol = np.zeros((n, 2187), dtype=np.float32)
    for k in range(n):
        r, c = divmod(k, G)
        cell = p[0, :, r * 10 : r * 10 + 9, c * 10 : c * 10 + 9]
        if PHEAD == "cpu":
            cell = np.tensordot(PHEAD_W, cell, 1) + PHEAD_B[:, None, None]
        pol[k] = cell.reshape(-1)
    if VALUE == "none":
        return pol, np.zeros(n, dtype=np.float32)
    if VALUE == "v1out":
        h = np.stack([v[0, :, (k // G) * 10 : (k // G) * 10 + 9, (k % G) * 10 : (k % G) * 10 + 9].reshape(-1) for k in range(n)])
        h = np.maximum(h @ VHEAD["v2.weight"].T + VHEAD["v2.bias"], 0)
        return pol, (h @ VHEAD["v3.weight"].T + VHEAD["v3.bias"]).reshape(-1)
    return pol, v.reshape(-1)[:n]


if PHEAD == "cpu":
    _sd = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=False)["state_dict"]
    PHEAD_W = _sd["p.weight"].float().numpy().reshape(_sd["p.weight"].shape[0], -1)
    PHEAD_B = _sd["p.bias"].float().numpy()
    np.savez(os.path.join(out_dir, f"{TAG}_phead.npz"), p_weight=PHEAD_W, p_bias=PHEAD_B)
VHEAD = {}
if VALUE == "v1out":
    _sd = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=False)["state_dict"]
    VHEAD = {k: _sd[k].float().numpy() for k in ("v2.weight", "v2.bias", "v3.weight", "v3.bias")}
    np.savez(os.path.join(out_dir, f"{TAG}_vhead.npz"), **{k.replace(".", "_"): v for k, v in VHEAD.items()})


def measure(convs, heads, nb):
    """Per conv: largest natural output on an empty line (need) and largest value in its input tensor (act_in).
    Uses a probe net with a huge suppression and all indicators kept at 1."""
    n = len(convs)
    big = 1000.0
    probe = Packed(convs, heads, nb, [big] * n, [1.0] * (n + 1)).eval()
    gap = torch.from_numpy(IND).bool()
    need, act_in = [0.0] * n, [0.0] * n
    with torch.no_grad():
        for i in range(0, 1600, NB):
            x = torch.from_numpy(pack(np.asarray(calib[i : i + NB], dtype=np.float32), k0=1.0))

            def cv(k, t):
                act_in[k] = max(act_in[k], float(t[:, :-M].max()))
                y = probe.cs[k](t)
                need[k] = max(need[k], float((y[:, :-M] + big)[:, :, gap].max()))
                return y

            x = F.relu(cv(0, x))
            for b in range(nb):
                x = F.relu(x + cv(2 + 2 * b, F.relu(cv(1 + 2 * b, x))))
    return need, act_in


if stage == "analyze":
    convs, heads, nb = load_folded()
    single = Single(convs, heads, nb)
    with torch.no_grad():
        single(torch.from_numpy(np.asarray(calib[:2000], dtype=np.float32)))
    need, act_in = measure(convs, heads, nb)
    for k, (w, b) in enumerate(convs):
        print(f"ANALYZE conv{k:2d} max|w|={float(w.abs().max()):.3f} need={need[k]:.2f} act_in_max={act_in[k]:.2f} out_maxabs={single.maxabs[k]:.2f}")
    sys.exit(0)

if stage in ("all", "fp32"):
    convs, heads, nb = load_folded()
    single = Single(convs, heads, nb)
    need, act_in = measure(convs, heads, nb)
    n = len(convs)
    kin = [K0] + [FK * act_in[k] for k in range(1, n)] + [1.0]
    for k in range(3, n, 2):  # block inputs: never let the indicator go down
        kin[k] = max(kin[k], kin[k - 2])
    sup = [MARGIN * need[k] for k in range(n)]
    print(f"CONFIG M={M} FK={FK} MARGIN={MARGIN}")
    print("SUP_W/MAX_W", " ".join(f"{sup[k] / (M * kin[k]) / float(convs[k][0].abs().max()):.2f}" for k in range(n)))
    packed = Packed(convs, heads, nb, sup, kin).eval()
    worst_p = worst_v = 0.0
    with torch.no_grad():
        for i in range(0, 640, NB):
            xs = np.asarray(test[i : i + NB], dtype=np.float32)
            p, v = packed(torch.from_numpy(pack(xs)))
            pol, val = unpack(p.numpy(), v.numpy(), NB)
            rp, rv = single(torch.from_numpy(xs))
            if PRELU > 0:
                rp = F.relu(rp + PRELU)
            worst_p = max(worst_p, float(np.abs(pol - rp.numpy()).max()))
            worst_v = max(worst_v, float(np.abs(val - rv.numpy().reshape(-1)).max()))
    print(f"PACK_CHECK {TAG} G={G} fp32 packed vs single: max |d policy|={worst_p:.2e} max |d value|={worst_v:.2e}")
    torch.onnx.export(packed, torch.zeros(1, 119 + M, S, S), FP, opset_version=17, input_names=["input"], output_names=["policy", "value"], dynamo=False)
    print("EXPORTED", FP, os.path.getsize(FP))

if stage in ("all", "quant"):
    from onnxruntime.quantization import CalibrationDataReader
    from quark.onnx import ModelQuantizer
    from quark.onnx.quantization.config import Config, get_default_config

    n_img = int(os.environ.get("PACK_NCAL", "2000")) // NB
    QCFG = os.environ.get("PACK_QCFG", "XINT8")  # a quark default config name, e.g. XINT8_ADAROUND / XINT8_ADAQUANT

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.i = 0

        def get_next(self):
            if self.i >= n_img:
                return None
            # PACK_CAL_TEST=1: calibrate on test_input[4000:] (the eval below only uses the first 4000), for more than 2000
            src, off = (test, 4000) if os.environ.get("PACK_CAL_TEST") == "1" else (calib, 0)
            x = pack(np.asarray(src[off + self.i * NB : off + (self.i + 1) * NB], dtype=np.float32))
            self.i += 1
            return {"input": x}

    t_q = time.perf_counter()
    qc = get_default_config(QCFG)
    if os.environ.get("PACK_QCLE") == "0":  # Quark's own cross-layer equalization (on by default in XINT8)
        qc.include_cle = False
    ModelQuantizer(Config(global_quant_config=qc)).quantize_model(FP, Q, Reader())
    print("QUANTIZED", Q, os.path.getsize(Q), f"cfg={QCFG} n_cal={n_img * NB} sec={time.perf_counter() - t_q:.0f}")

for st in (["evalcpu", "eval"] if stage == "all" else [stage]):
    if st not in ("eval", "evalcpu", "evalfp"):
        continue
    if stage == "all" and st == "eval":
        break  # one provider per process: run the NPU eval as its own call
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    if st == "evalfp":  # the fp32 packed graph on the CPU: the reference for the 8-bit value output
        sess = ort.InferenceSession(FP, sess_options=so, providers=["CPUExecutionProvider"])
    elif st == "evalcpu":
        sess = ort.InferenceSession(Q, sess_options=so, providers=["CPUExecutionProvider"])
    else:
        sess = ort.InferenceSession(Q, sess_options=so, providers=["VitisAIExecutionProvider"], provider_options=[{
            "target": "X1", "xlnx_enable_py3_round": 0, "xclbin": XCLBIN,
            "cache_dir": os.path.join(out_dir, "vaip_cache"), "cache_key": TAG, "enable_cache_file_io_in_mem": 0,
        }])
    n = int(os.environ.get("PACK_NEVAL", "4000")) // NB * NB  # 20000 = all the exported test positions
    move = np.load(os.path.join(data_dir, "test_move.npy"))[:n]
    ref = np.load(os.path.join(data_dir, "test_fp32_argmax.npy"))[:n]
    top = np.zeros(n, dtype=np.int64)
    val = np.zeros(n, dtype=np.float32)
    t_run = 0.0
    t0 = time.perf_counter()
    for i in range(0, n, NB):
        x = pack(np.asarray(test[i : i + NB], dtype=np.float32))
        t1 = time.perf_counter()
        p, v = sess.run(None, {"input": x})
        t_run += time.perf_counter() - t1
        pol, vv = unpack(p, v, NB)
        top[i : i + NB] = pol.argmax(1)
        val[i : i + NB] = vv
    dt = time.perf_counter() - t0
    np.save(os.path.join(out_dir, f"{TAG}_{st}_value.npy"), val)
    np.save(os.path.join(out_dir, f"{TAG}_{st}_top.npy"), top)  # best move per position, for paired comparisons
    # PACK_MASK: a bool .npy over the test positions, True = the same position also appears in the training set.
    # When given, also print the agreement on the positions that are not copies.
    nocopy = ""
    if os.environ.get("PACK_MASK"):
        keep = ~np.load(os.environ["PACK_MASK"])[:n]
        nocopy = f" nocopy_n={int(keep.sum())} nocopy_acc={100 * (top == move)[keep].mean():.2f}%"
    print(f"PACK_EVAL {TAG} G={G} {st} n={n} label_acc={100 * (top == move).mean():.2f}%{nocopy} agree_fp32={100 * (top == ref).mean():.2f}% "
          f"pos/s total={n / dt:.0f} run_only={n / t_run:.0f} calls/s={n / NB / t_run:.0f}")
