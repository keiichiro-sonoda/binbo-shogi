"""Simulate the laptop's 8-bit packed model on the GPU (to check how close qat_cnn.py's simulation is to Quark XINT8).

Builds the packed net with dell/puct/pack_build.py's own code (env as pack_final.ps1, not published: M=2, FK=1.0, MARGIN=1.3,
VALUE=v1out, PCLIP=0.99, PRELU=8) and fake-quantizes every weight tensor and every activation tensor between ops
(power-of-two scale per tensor, MinMSE, 8-bit symmetric; activations calibrated on the float packed net over the 2,000
calibration positions). Prints agreement with the labels on the 20,000 test positions (all / no copy).
usage: qat_packsim.py <model_dir> <data_dir> <scratch_out_dir> [tscale ...]
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

here = os.path.dirname(os.path.abspath(__file__))
model_dir, data_dir, out_dir = sys.argv[1:4]
tscales = sys.argv[4:] or ["1"]
for k, v in dict(PACK_M="2", PACK_FK="1.0", PACK_MARGIN="1.3", PACK_VALUE="v1out", PACK_CLE="0", PACK_PCLIP="0.99",
                 PACK_PRELU="8", PACK_WCLIP="").items():
    os.environ.setdefault(k, v)
sys.path.insert(0, here)
from qat_cnn import EXPS, fq, sse_per_exp  # noqa: E402

dev = "cuda"
res = {}
for ts in tscales:
    os.environ["PACK_TSCALE"] = ts
    sys.argv = ["pack_build.py", model_dir, data_dir, out_dir, "4", "none"]
    import importlib
    if "pack_build" in sys.modules:
        pb = importlib.reload(sys.modules["pack_build"])
    else:
        sys.path.insert(0, os.path.join(here, "dell", "puct"))
        import pack_build as pb
    convs, heads, nb = pb.load_folded()
    need, act_in = pb.measure(convs, heads, nb)
    n = len(convs)
    kin = [pb.K0] + [pb.FK * act_in[k] for k in range(1, n)] + [1.0]
    for k in range(3, n, 2):
        kin[k] = max(kin[k], kin[k - 2])
    sup = [pb.MARGIN * need[k] for k in range(n)]
    packed = pb.Packed(convs, heads, nb, sup, kin).eval().to(dev)
    layers = list(packed.cs) + [packed.p, packed.v1]
    wq = {id(m): fq(m.weight.data, int(EXPS[int(torch.argmin(sse_per_exp(m.weight.data)))])) for m in layers}

    def run(x, mode, acc=None, exps=None):
        """mode: float / collect / quant"""
        def W(m):
            return wq[id(m)] if mode == "quant" else m.weight
        def A(name, t):
            if mode == "collect":
                acc[name] = acc.get(name, 0) + sse_per_exp(t)
                return t
            return fq(t, exps[name]) if mode == "quant" else t
        cv = lambda m, t: F.conv2d(t, W(m), m.bias, padding=m.padding, stride=m.stride)
        x = A("stem", F.relu(cv(packed.cs[0], x)))
        for b in range(nb):
            h = A(f"b{b}.h", F.relu(cv(packed.cs[1 + 2 * b], x)))
            y = A(f"b{b}.y", cv(packed.cs[2 + 2 * b], h))
            x = A(f"b{b}.o", F.relu(x + y))
        p = A("p", F.relu(cv(packed.p, x)))
        v = A("v1", F.relu(cv(packed.v1, x)))
        return p, v

    def images(src, lo, hi):
        return torch.from_numpy(np.concatenate([pb.pack(np.asarray(src[i:i + pb.NB], dtype=np.float32)) for i in range(lo, hi, pb.NB)])).to(dev)

    with torch.no_grad():
        acc = {}
        for i in range(0, 2000, 400):
            run(images(pb.calib, i, i + 400), "collect", acc)
        exps = {k: int(EXPS[int(torch.argmin(v))]) for k, v in acc.items()}
        move = np.load(os.path.join(data_dir, "test_move.npy")).astype(np.int64)
        keep = ~np.load(os.path.join(data_dir, "test20k_copy_in_run3_train.npy"))
        out = {}
        for mode in ("float", "quant"):
            top = []
            for i in range(0, 20000, 800):
                p, _ = run(images(pb.test, i, i + 800), mode, exps=exps)
                cells = [p[:, :, r * 10:r * 10 + 9, c * 10:c * 10 + 9].reshape(len(p), -1) for r in range(pb.G) for c in range(pb.G)]
                top.append(torch.stack(cells, 1).reshape(-1, 2187).argmax(1).cpu())
            out[mode] = torch.cat(top).numpy()
        hit = {m: out[m] == move for m in out}
        print(f"PACKSIM tscale={ts} float {100 * hit['float'].mean():.2f} / {100 * hit['float'][keep].mean():.2f}  "
              f"int8sim {100 * hit['quant'].mean():.2f} / {100 * hit['quant'][keep].mean():.2f}  agree {100 * (out['quant'] == out['float']).mean():.2f}  "
              f"wexp " + " ".join(str(int(EXPS[int(torch.argmin(sse_per_exp(m.weight.data)))])) for m in layers[:5]) +
              " act " + " ".join(f"{k}:{v}" for k, v in list(exps.items())[:6]), flush=True)
