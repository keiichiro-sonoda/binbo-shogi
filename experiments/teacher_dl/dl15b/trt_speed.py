"""DL Suisho 15b through TensorRT (fp16) against the relabel tool's torch path: speed and agreement, one-off (11/28).

reports/dl15b_tensorrt_speed.md is the pre-record. TensorRT comes from PYTHONPATH=~/binbo-shogi-data/trt_pkgs_20261128
(tensorrt-cu13 11.5.0, build 63; TensorRT 11 builds strongly typed networks only, so the ONNX is cast to fp16 here, as the torch
path's net.half()). Reads relabel_dl15b (the relabel tool) without changing it.

    PYTHONPATH=... $VENV_PY trt_speed.py build      # the fp16 ONNX with the value logit as an output, and the engine
    PYTHONPATH=... $VENV_PY trt_speed.py measure    # agreement on r1 part 0's first 100k rows, then speed
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relabel_dl15b as r  # noqa: E402

import os
PREC = os.environ.get("TRT_PREC", "fp16")           # fp16 (the pre-recorded arm) or fp32 (tried after fp16 missed)
WORK = r.DATA / "work/trt_dl15b"
ONNX16 = WORK / f"model_{PREC}_logit.onnx"
ENGINE = WORK / f"model_{PREC}_logit.plan"
R1 = r.DATA / "work/relabel_dl15b/r1"
N_AGREE = 100_000
N_GPU = 100_000
N_SPEED = 200_000
SPEED_LO = 50_000_000


def build():
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import tensorrt as trt
    WORK.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(r.MODEL))
    g = m.graph
    sig = next(n for n in g.node if n.op_type == "Sigmoid" and n.output[0] == "output_value")
    logit = sig.input[0]
    F = TensorProto.FLOAT16 if PREC == "fp16" else TensorProto.FLOAT
    for i, init in enumerate(g.initializer if PREC == "fp16" else []):
        if init.data_type == TensorProto.FLOAT:
            g.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name))
    for v in g.input:
        v.type.tensor_type.elem_type = F
    pol = next(o for o in g.output if o.name == "output_policy")
    pol.type.tensor_type.elem_type = F
    del g.output[:]
    g.output.extend([pol, helper.make_tensor_value_info(logit, F, ["batch_size", 1])])
    g.node.remove(sig)
    onnx.checker.check_model(m)
    onnx.save(m, str(ONNX16))
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    p = trt.OnnxParser(net, log)
    if not p.parse(ONNX16.read_bytes()):
        raise SystemExit("TRT_PARSE_FAIL " + "; ".join(str(p.get_error(i)) for i in range(p.num_errors)))
    cfg = b.create_builder_config()
    prof = b.create_optimization_profile()
    for name, c in (("input1", 62), ("input2", 57)):
        prof.set_shape(name, (1, c, 9, 9), (r.BATCH, c, 9, 9), (r.BATCH, c, 9, 9))
    cfg.add_optimization_profile(prof)
    t = time.time()
    plan = b.build_serialized_network(net, cfg)
    if plan is None:
        raise SystemExit("TRT_BUILD_FAIL")
    ENGINE.write_bytes(bytes(plan))
    print(f"TRT_BUILT {ENGINE} {ENGINE.stat().st_size} bytes in {time.time() - t:.0f}s logit={logit} trt={trt.__version__}",
          flush=True)


class TrtNet:
    """Same call as relabel_dl15b's ValueNet(policy=True): (value logit flat, policy logits) as torch tensors."""

    def __init__(self, torch, prec=None):
        import tensorrt as trt
        self.torch = torch
        self.prec = prec or PREC
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = self.rt.deserialize_cuda_engine((WORK / f"model_{self.prec}_logit.plan").read_bytes())
        self.ctx = self.eng.create_execution_context()
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.outs = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.pol = "output_policy"
        self.val = next(n for n in self.outs if n != self.pol)

    def __call__(self, x1, x2):
        torch = self.torch
        dt = torch.float16 if self.prec == "fp16" else torch.float32
        x1, x2 = x1.to(dt).contiguous(), x2.to(dt).contiguous()
        n = x1.shape[0]
        pol = torch.empty((n, 2187), dtype=dt, device=x1.device)
        val = torch.empty((n, 1), dtype=dt, device=x1.device)
        for name, t in (("input1", x1), ("input2", x2)):
            self.ctx.set_input_shape(name, tuple(t.shape))
            self.ctx.set_tensor_address(name, t.data_ptr())
        self.ctx.set_tensor_address(self.pol, pol.data_ptr())
        self.ctx.set_tensor_address(self.val, val.data_ptr())
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise SystemExit("TRT_EXEC_FAIL")
        return val.reshape(-1), pol


def public():
    """Section 3: the distance to the public relabelled values (the relabel tool's check: the same file and start,
    |public| < 3000), for torch fp16 (the tool), TensorRT fp16 and fp32, on the check's 512 and on 100,000 rows."""
    import cshogi
    import torch
    lab = r.Labeler("cuda", 4, policy=False)
    nets = {"torch16": lab.net, "trt16": TrtNet(torch, "fp16"), "trt32": TrtNet(torch, "fp32")}
    res = {}
    try:
        pub = np.array(np.memmap(r.PUBLIC, dtype=cshogi.PackedSfenValue, mode="r")[r.CHECK_START:r.CHECK_START + N_AGREE])
        ps = pub["score"].astype(np.int64)
        for k, net in nets.items():
            lab.net = (lambda n: (lambda x1, x2: n(x1, x2)[0]))(net) if k != "torch16" else net
            z = r.to_score(lab.logits(r.PUBLIC, r.CHECK_START, r.CHECK_START + N_AGREE)).astype(np.int64)
            for n in (r.CHECK, N_AGREE):
                keep = np.abs(ps[:n]) < 3000
                d = np.abs(z[:n][keep] - ps[:n][keep])
                res[f"{k}_{n}"] = dict(rows=int(keep.sum()), mean=float(d.mean()), max=int(d.max()),
                                      same=float(np.mean(d == 0)))
        print("TRT_PUBLIC " + json.dumps(res), flush=True)
        (WORK / "result_public.json").write_text(json.dumps(res, indent=1))
    finally:
        lab.close()


def measure():
    import torch
    lab = r.Labeler("cuda", 4, policy=True)          # the tool's own torch path (ValueNet, fp16)
    torch_net = lab.net
    trt_net = TrtNet(torch)
    res = {}
    try:
        # agreement on r1 part 0's first rows (written by the tool), torch re-run as the determinism check
        st = np.fromfile(R1 / "part_0000.bin", dtype=np.dtype((np.void, r.REC)), count=N_AGREE)
        import cshogi
        st = st.view(cshogi.PackedSfenValue)["score"].astype(np.int64)
        sp_ = np.fromfile(R1 / "part_0000.pol", dtype=r.POL_DTYPE, count=N_AGREE)
        out = {}
        for k, net in (("torch", torch_net), ("trt", trt_net)):
            lab.net = net
            z, pol = lab.logits(r.SRC, 0, N_AGREE, moves=True)
            out[k] = (r.to_score(z).astype(np.int64), pol)
        res["torch_same_bytes"] = bool(np.array_equal(out["torch"][0], st) and out["torch"][1].tobytes() == sp_.tobytes())
        d = np.abs(out["trt"][0] - st)
        tp = out["trt"][1]
        res.update(rows=N_AGREE, value_same=float(np.mean(d == 0)), value_within2=float(np.mean(d <= 2)),
                   value_max_diff=int(d.max()), value_mean_diff=float(d.mean()),
                   top1_same=float(np.mean(tp["move"][:, 0] == sp_["move"][:, 0])),
                   top8_order_same=float(np.mean(np.all(tp["move"] == sp_["move"], axis=1))),
                   prob_max_diff=int(np.abs(tp["prob"].astype(np.int64) - sp_["prob"].astype(np.int64)).max()))
        print("TRT_AGREE " + json.dumps(res), flush=True)
        # GPU only: features made once, then 256 at a time to the GPU and through the net
        jobs = [(str(r.SRC), a, a + r.BATCH, False) for a in range(SPEED_LO, SPEED_LO + N_GPU, r.BATCH)]
        feats = lab.pool.map(r._feat_job, jobs)
        gpu = {"torch": [], "trt": []}

        def gpu_run(net):
            torch.cuda.synchronize()
            t = time.time()
            with torch.inference_mode():
                for f1, f2 in feats:
                    net(torch.from_numpy(f1).cuda().half(), torch.from_numpy(f2).cuda().half())
            torch.cuda.synchronize()
            return N_GPU / (time.time() - t)
        for k, net in (("torch", torch_net), ("trt", trt_net)):
            gpu_run(net)                                   # warm up
        for rep in range(3):
            for k in (("torch", "trt") if rep % 2 == 0 else ("trt", "torch")):
                gpu[k].append(gpu_run(torch_net if k == "torch" else trt_net))
                print(f"TRT_GPU {k} rep={rep} {gpu[k][-1]:.0f} pos/s", flush=True)
        # through: the tool's logits(moves=True) with the net swapped
        thr = {"torch": [], "trt": []}
        for k in ("torch", "trt"):
            lab.net = torch_net if k == "torch" else trt_net
            lab.logits(r.SRC, SPEED_LO, SPEED_LO + 20_000, moves=True)
        for rep in range(3):
            for k in (("torch", "trt") if rep % 2 == 0 else ("trt", "torch")):
                lab.net = torch_net if k == "torch" else trt_net
                t = time.time()
                lab.logits(r.SRC, SPEED_LO, SPEED_LO + N_SPEED, moves=True)
                thr[k].append(N_SPEED / (time.time() - t))
                print(f"TRT_THROUGH {k} rep={rep} {thr[k][-1]:.0f} rows/s", flush=True)
        med = {f"{a}_{k}": sorted(v[k])[1] for a, v in (("gpu", gpu), ("through", thr)) for k in v}
        med["gpu_ratio"] = med["gpu_trt"] / med["gpu_torch"]
        med["through_ratio"] = med["through_trt"] / med["through_torch"]
        res.update(med)
        print("TRT_RESULT " + json.dumps(res), flush=True)
        (WORK / f"result_{PREC}.json").write_text(json.dumps(res, indent=1))
    finally:
        lab.close()


if __name__ == "__main__":
    {"build": build, "measure": measure, "public": public}[sys.argv[1]]()
