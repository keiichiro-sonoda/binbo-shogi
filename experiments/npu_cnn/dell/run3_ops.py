"""Transformer 的な計算の部品が, この世代の NPU (Hawk Point, XINT8) に 1 断片で載るかを確かめる。
未学習の小さな CNN (64 ch, 残差 6 段) の 2 段目と 4 段目のあとに, 試す部品を残差でつなぐ。
8 ビット化 (Quark XINT8, 既定) してから NPU で動かし, 断片の数, CPU に落ちた演算, 速さ, 小数とのずれを出す。

使い方: python run3_ops.py <work_dir> <variant> <build|run>  (build と run は別プロセスで)
variant: base lk gpool gpool_conv se_hsig se_relu6 glu hydra attnpool mingate
"""

import json
import os
import sys
import time
from collections import Counter

import numpy as np

work, variant = sys.argv[1], sys.argv[2]
C, BLOCKS, IN = 64, 6, 119
INSTALL = os.environ.get("RYZEN_AI_INSTALLATION_PATH", r"C:\Program Files\RyzenAI\1.7.0")
XCLBIN = os.path.join(INSTALL, "voe-4.0-win_amd64", "xclbins", "phoenix", "4x4.xclbin")
vdir = os.path.join(work, variant)
os.makedirs(vdir, exist_ok=True)
fp = os.path.join(vdir, "fp32.onnx")
q = os.path.join(vdir, "xint8.onnx")
rng = np.random.default_rng(0)


def sample():
    return (rng.random((1, IN, 9, 9)) < 0.05).astype(np.float32)


def build():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def conv(i, o, k=3):
        return nn.Conv2d(i, o, k, padding=k // 2)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.c2 = conv(C, C), conv(C, C)

        def forward(self, x):
            return F.relu(x + self.c2(F.relu(self.c1(x))))

    class Mix(nn.Module):
        """試す部品。入力 (1, C, 9, 9) -> 同じ形。呼び出し側で残差に足す。"""

        def __init__(self):
            super().__init__()
            v = variant
            if v == "lk":  # 縦横 17 と 17x17 の深さ方向畳み込み (盤全体を 1 層で見る, 重みは固定位置)
                self.h = nn.Conv2d(C, C, (1, 17), padding=(0, 8), groups=C)
                self.w = nn.Conv2d(C, C, (17, 1), padding=(8, 0), groups=C)
                self.d = nn.Conv2d(C, C, 17, padding=8, groups=C)
                self.p = nn.Conv2d(C, C, 1)
            elif v in ("gpool", "gpool_conv"):  # KataGo 型: 盤全体の平均 -> 全結合 -> 全マスに足し戻す
                self.fc = nn.Conv2d(C, C, 1)
                if v == "gpool_conv":
                    self.avg = nn.Conv2d(C, C, 9, groups=C, bias=False)  # 重みを 1/81 に固定
                    self.bc = nn.ConvTranspose2d(C, C, 9, groups=C, bias=False)  # 1x1 -> 9x9, 重み 1
                    with torch.no_grad():
                        self.avg.weight.fill_(1 / 81)
                        self.bc.weight.fill_(1.0)
            elif v in ("se_hsig", "se_relu6"):  # SE: 平均 -> 全結合 -> 0..1 の門 -> 要素の掛け算
                self.f1, self.f2 = nn.Conv2d(C, C // 4, 1), nn.Conv2d(C // 4, C, 1)
            elif v == "glu":  # 要素どうしの掛け算 (同じ形どうし)
                self.a, self.b = conv(C, C), conv(C, C)
            elif v == "hydra":  # 線形注意: phi(Q) * mean_hw(phi(K) * V)
                self.q, self.k, self.v, self.o = (nn.Conv2d(C, C, 1) for _ in range(4))
            elif v == "attnpool":  # 81 マスに Softmax した重みで値を集め, 全マスに足し戻す (4 頭)
                self.lg, self.v, self.o = nn.Conv2d(C, 4, 1), nn.Conv2d(C, C, 1), nn.Conv2d(C, C, 1)
            elif v == "mingate":  # min(a, b) = a - relu(a - b) を足し算と ReLU だけで
                self.a, self.d = conv(C, C), conv(C, C)  # d は a - b を直接出す畳み込み
                self.neg = nn.Conv2d(C, C, 1, bias=False)
                with torch.no_grad():
                    self.neg.weight.copy_(-torch.eye(C).reshape(C, C, 1, 1))

        def forward(self, x):
            v = variant
            if v == "lk":
                return self.p(F.relu(self.h(x) + self.w(x) + self.d(x)))
            if v == "gpool":
                return self.fc(x.mean(dim=(2, 3), keepdim=True))  # (1,C,1,1): 呼び出し側の足し算で全マスに広がる
            if v == "gpool_conv":
                return self.bc(self.fc(self.avg(x)))
            if v == "se_hsig":
                return x * F.hardsigmoid(self.f2(F.relu(self.f1(x.mean(dim=(2, 3), keepdim=True)))))
            if v == "se_relu6":
                g = F.relu6(self.f2(F.relu(self.f1(x.mean(dim=(2, 3), keepdim=True)))) + 3) / 6
                return x * g
            if v == "glu":
                return self.a(x) * torch.sigmoid(self.b(x))
            if v == "hydra":
                qq, kk, vv = F.relu(self.q(x)), F.relu(self.k(x)), self.v(x)
                return self.o(qq * (kk * vv).mean(dim=(2, 3), keepdim=True))
            if v == "attnpool":
                w = torch.softmax(self.lg(x).reshape(1, 4, 81), dim=-1).reshape(1, 4, 1, 81)
                vv = self.v(x).reshape(1, 4, C // 4, 81)
                pooled = (w * vv).sum(dim=-1).reshape(1, C, 1, 1)
                return self.o(pooled)
            if v == "mingate":
                a = self.a(x)
                return a + self.neg(F.relu(self.d(x)))
            raise ValueError(v)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = conv(IN, C)
            self.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
            self.mix = nn.ModuleList(Mix() for _ in range(2)) if variant != "base" else None
            self.policy = nn.Conv2d(C, 27, 1)
            self.vc = nn.Conv2d(C, 4, 1)
            self.v1, self.v2 = nn.Linear(4 * 81, 64), nn.Linear(64, 1)

        def forward(self, x):
            h = F.relu(self.embed(x))
            for i, b in enumerate(self.blocks):
                h = b(h)
                if self.mix is not None and i in (1, 3):
                    h = F.relu(h + self.mix[0 if i == 1 else 1](h))
            p = self.policy(h).reshape(1, 81 * 27)
            v = self.v2(F.relu(self.v1(F.relu(self.vc(h)).reshape(1, 4 * 81))))
            return p, v

    torch.manual_seed(0)
    net = Net().eval()
    torch.onnx.export(net, torch.zeros(1, IN, 9, 9), fp, input_names=["input"],
                      output_names=["policy", "value"], opset_version=17)
    import onnx

    ops = Counter(n.op_type for n in onnx.load(fp).graph.node)
    print("FP32_OPS", dict(sorted(ops.items())), flush=True)

    from onnxruntime.quantization import CalibrationDataReader
    from quark.onnx import ModelQuantizer
    from quark.onnx.quantization.config import Config, get_default_config

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"input": sample()} for _ in range(64)])

        def get_next(self):
            return next(self.it, None)

    ModelQuantizer(Config(global_quant_config=get_default_config("XINT8"))).quantize_model(fp, q, Reader())


def bench(s, x):
    for _ in range(5):
        s.run(None, {"input": x})
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < 4.0:
        s.run(None, {"input": x})
        n += 1
    return n / (time.perf_counter() - t0)


def run():
    import onnxruntime as ort

    so1 = ort.SessionOptions()
    so1.log_severity_level = 1  # 1 でないと vitisai_ep_report.json が書かれない (と思われる)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    cache =os.path.join(vdir, "vaip_cache")
    import shutil

    shutil.rmtree(cache, ignore_errors=True)
    npu = ort.InferenceSession(q, sess_options=so1, providers=["VitisAIExecutionProvider"], provider_options=[{
        # 1 にすると大半の演算が CPU に回る (2026-11-15 に判明)。既定は 0
        "target": "X1", "xlnx_enable_py3_round": int(os.environ.get("NPU_PY3_ROUND", "0")), "xclbin": XCLBIN,
        "cache_dir": cache, "cache_key": variant, "enable_cache_file_io_in_mem": 0,
    }])
    # 断片の数は context.json の deviceSubgraphCount (Transformer の実測 18 と一致した)。
    # vitisai_ep_report.json は断片が 1 つのときは書かれないので, あるときだけ CPU に落ちた演算を読む。
    ctx = json.load(open(os.path.join(cache, variant, "context.json"), encoding="utf-8"))
    frags = ctx.get("deviceSubgraphCount", {})
    rp = os.path.join(cache, variant, "vitisai_ep_report.json")
    cpu_ops: Counter = Counter()
    dev: dict = {}
    if os.path.exists(rp):
        rep = json.load(open(rp, encoding="utf-8"))
        cpu_ops = Counter(n["opType"] for n in rep["nodeStat"]
                          if n["device"] == "CPU" and n["opType"] not in ("QuantizeLinear", "DequantizeLinear"))
        dev = dict(Counter(n["device"] for n in rep["nodeStat"]))
    ref = ort.InferenceSession(fp, sess_options=so, providers=["CPUExecutionProvider"])
    refq = ort.InferenceSession(q, sess_options=so, providers=["CPUExecutionProvider"])
    xs = [sample() for _ in range(50)]
    dq = dv = 0.0
    same = 0
    for x in xs:
        a, b = npu.run(None, {"input": x}), refq.run(None, {"input": x})
        dq = max(dq, float(np.abs(a[0] - b[0]).max()))
        c = ref.run(None, {"input": x})
        dv = max(dv, float(np.abs(a[1] - c[1]).max()))
        same += int(a[0].argmax() == c[0].argmax())
    ips_npu, ips_cpu = bench(npu, xs[0]), bench(ref, xs[0])
    print(f"RESULT\t{variant}\t断片={frags}\t演算の置き場={dict(dev)}\tCPUに落ちた演算={dict(cpu_ops)}\t"
          f"NPU={ips_npu:.0f}/s\tCPU小数={ips_cpu:.0f}/s\tNPUとCPU8bitの差={dq:.4f}\t"
          f"小数と最善手一致={same}/50\tvalue差(小数比)={dv:.4f}", flush=True)


build() if len(sys.argv) > 3 and sys.argv[3] == "build" else None
if len(sys.argv) > 3 and sys.argv[3] == "run":
    run()
