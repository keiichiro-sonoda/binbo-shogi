"""Does TensorRT (fp16) run on Kaggle's T4, how fast against the relabel tool's torch path there, and how far its values
are from the home values (one-off, 11/29; reports/kaggle_trt_trial_2026-11-29.md).

Runs as a Kaggle script kernel on the private trial dataset (relabel-trial-202611: positions.bin = r1 parts 0-1's rows,
model.onnx, check512.bin, verbatim relabel_dl15b.py; nothing new is uploaded). Steps, each recorded in result.json:
  1. sha256 of the inputs against manifest.json; pip install cshogi 1.0.9, onnx 1.23.2, tensorrt-cu13 11.5.0.63 (the
     home versions, trt_speed.py). A failure is recorded with its message and the run ends there (ok: false).
  2. On GPU 0: build the fp16 engine the way the home trt_speed.py `build` does (the ONNX cast to fp16, the value logit
     as an output, the profile up to the tool's batch).
  3. On GPU 0: values of rows [0, 100,000) (= r1 part 0's first rows) through the tool's own torch path and through
     TensorRT, written as trt_values.npz (score int16, top-8 moves and probs) to compare at home with r1 (home torch) and
     with the trial's Kaggle torch part. Then the through speed (the tool's logits with moves) on 200,000 rows, torch and
     TensorRT alternating, 3 rounds after a warm-up, the median.
  4. Both GPUs at once: TensorRT through on 1,000,000 rows each (rows from 2e6 and 6e6), summed rows/s (the 4 CPUs may
     be the limit; the load is sampled).
Nothing about games, wins or verdicts. No local run (TensorRT needs the GPU, and pip would change the home venv):
each stage writes its own json with the error, so a failure on Kaggle says where it stopped.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(os.environ.get("KT_OUT", "/kaggle/working"))
PKGS = ["cshogi==1.0.9", "onnx==1.23.2", "tensorrt-cu13==11.5.0.63"]
N_AGREE, N_SPEED, N_DUAL = 100_000, 200_000, 1_000_000
SPEED_LO, DUAL_LO = 5_000_000, (2_000_000, 6_000_000)
STAGE_CAP = float(os.environ.get("KT_STAGE_CAP", "900"))    # seconds a stage may take (all its GPUs)

STAGE = r'''
import json, os, sys, time
from pathlib import Path
import numpy as np
a = json.loads(sys.argv[1])
sys.path.insert(0, a["inp"])
import relabel_dl15b as r
r.MODEL = Path(a["inp"]) / "model.onnx"
r.PUBLIC = Path(a["inp"]) / "check512.bin"
r.CHECK_START = 0
src = Path(a["inp"]) / "positions.bin"
work = Path(a["out"]) / "trt"
work.mkdir(parents=True, exist_ok=True)
onnx16, engine = work / "model_fp16_logit.onnx", work / "model_fp16_logit.plan"
res = dict(stage=a["stage"], gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))


def build():
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import tensorrt as trt
    m = onnx.load(str(r.MODEL))
    g = m.graph
    sig = next(n for n in g.node if n.op_type == "Sigmoid" and n.output[0] == "output_value")
    logit = sig.input[0]
    for i, init in enumerate(g.initializer):
        if init.data_type == TensorProto.FLOAT:
            g.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name))
    for v in g.input:
        v.type.tensor_type.elem_type = TensorProto.FLOAT16
    pol = next(o for o in g.output if o.name == "output_policy")
    pol.type.tensor_type.elem_type = TensorProto.FLOAT16
    del g.output[:]
    g.output.extend([pol, helper.make_tensor_value_info(logit, TensorProto.FLOAT16, ["batch_size", 1])])
    g.node.remove(sig)
    onnx.checker.check_model(m)
    onnx.save(m, str(onnx16))
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    p = trt.OnnxParser(net, log)
    if not p.parse(onnx16.read_bytes()):
        raise SystemExit("TRT_PARSE_FAIL " + "; ".join(str(p.get_error(i)) for i in range(p.num_errors)))
    cfg = b.create_builder_config()
    prof = b.create_optimization_profile()
    for name, c in (("input1", 62), ("input2", 57)):
        prof.set_shape(name, (1, c, 9, 9), (r.BATCH, c, 9, 9), (r.BATCH, c, 9, 9))
    cfg.add_optimization_profile(prof)
    t = time.time()
    plan = b.build_serialized_network(net, cfg)
    if plan is None:
        raise SystemExit("TRT_BUILD_FAIL build_serialized_network returned None")
    engine.write_bytes(bytes(plan))
    res.update(build_secs=round(time.time() - t, 1), engine_bytes=engine.stat().st_size, trt=trt.__version__,
               onnx=onnx.__version__, logit=logit)


class TrtNet:
    def __init__(self, torch):
        import tensorrt as trt
        self.torch = torch
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = self.rt.deserialize_cuda_engine(engine.read_bytes())
        self.ctx = self.eng.create_execution_context()
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        self.pol = "output_policy"
        self.val = next(n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT and n != self.pol)

    def __call__(self, x1, x2):
        torch = self.torch
        x1, x2 = x1.to(torch.float16).contiguous(), x2.to(torch.float16).contiguous()
        n = x1.shape[0]
        pol = torch.empty((n, 2187), dtype=torch.float16, device=x1.device)
        val = torch.empty((n, 1), dtype=torch.float16, device=x1.device)
        for name, t in (("input1", x1), ("input2", x2)):
            self.ctx.set_input_shape(name, tuple(t.shape))
            self.ctx.set_tensor_address(name, t.data_ptr())
        self.ctx.set_tensor_address(self.pol, pol.data_ptr())
        self.ctx.set_tensor_address(self.val, val.data_ptr())
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise SystemExit("TRT_EXEC_FAIL")
        return val.reshape(-1), pol


def measure():
    import torch
    lab = r.Labeler("cuda", a["workers"], policy=True)
    nets = {"torch": lab.net, "trt": TrtNet(torch)}
    try:
        out = {}
        for k, net in nets.items():
            lab.net = net
            z, pol = lab.logits(src, 0, a["n_agree"], moves=True)
            out[k] = (r.to_score(z).astype(np.int16), pol)
        np.savez(Path(a["out"]) / "trt_values.npz", torch_score=out["torch"][0], trt_score=out["trt"][0],
                 torch_move=out["torch"][1]["move"], torch_prob=out["torch"][1]["prob"],
                 trt_move=out["trt"][1]["move"], trt_prob=out["trt"][1]["prob"])
        d = np.abs(out["trt"][0].astype(np.int64) - out["torch"][0].astype(np.int64))
        res["trt_vs_kaggle_torch"] = dict(rows=int(len(d)), mean=float(d.mean()), max=int(d.max()),
                                         same=float(np.mean(d == 0)))
        thr = {"torch": [], "trt": []}
        for k in ("torch", "trt"):
            lab.net = nets[k]
            lab.logits(src, a["speed_lo"], a["speed_lo"] + 20_000, moves=True)
        for rep in range(3):
            for k in (("torch", "trt") if rep % 2 == 0 else ("trt", "torch")):
                lab.net = nets[k]
                t = time.time()
                lab.logits(src, a["speed_lo"], a["speed_lo"] + a["n_speed"], moves=True)
                thr[k].append(a["n_speed"] / (time.time() - t))
                print(f"KT_THROUGH {k} rep={rep} {thr[k][-1]:.0f} rows/s", flush=True)
        res["through"] = thr
        res["through_median"] = {k: sorted(v)[1] for k, v in thr.items()}
        res["through_ratio"] = res["through_median"]["trt"] / res["through_median"]["torch"]
    finally:
        lab.close()


def dual():
    import torch
    lab = r.Labeler("cuda", a["workers"], policy=True)
    lab.net = TrtNet(torch)
    try:
        lo = a["lo"]
        lab.logits(src, lo, lo + 20_000, moves=True)
        t = time.time()
        lab.logits(src, lo, lo + a["n_dual"], moves=True)
        res.update(rows=a["n_dual"], secs=round(time.time() - t, 2), rows_per_s=a["n_dual"] / (time.time() - t))
    finally:
        lab.close()


def spawncheck():                      # local test of the guard: the tool's spawn pool on CPU, torch net, 8 rows
    lab = r.Labeler("cpu", 2, policy=True)
    try:
        z, pol = lab.logits(src, 0, 8, moves=True)
        res.update(rows=int(len(z)))
    finally:
        lab.close()


if __name__ == "__main__":            # the tool's spawn pool re-imports this file as __mp_main__ (it hung on 11/29)
    t0 = time.time()
    try:
        {"build": build, "measure": measure, "dual": dual, "spawncheck": spawncheck}[a["stage"]]()
        res["ok"] = True
    except BaseException as e:
        res["ok"] = False
        res["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        res["wall_secs"] = round(time.time() - t0, 1)
        (Path(a["out"]) / f"stage_{a['stage']}_{a.get('lo', 0)}.json").write_text(json.dumps(res, indent=1))
'''


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"ERR {e}"


def find_input():
    if os.environ.get("KT_INPUT"):
        return Path(os.environ["KT_INPUT"])
    hits = sorted(Path("/kaggle/input").glob("**/manifest.json"))
    if len(hits) != 1:
        raise SystemExit(f"KT_NO_INPUT manifest.json found {len(hits)} times under /kaggle/input")
    return hits[0].parent


def run_stage(inp, stage, gpus, **kw):
    """Run one stage per GPU in parallel (fresh interpreters, CUDA_VISIBLE_DEVICES set before torch loads)."""
    script = OUT / "trt_stage.py"
    script.write_text(STAGE)
    procs = []
    for g, extra in gpus:
        arg = json.dumps(dict(inp=str(inp), out=str(OUT), stage=stage, **kw, **extra))
        log = open(OUT / f"stage_{stage}_{extra.get('lo', 0)}.log", "w")
        procs.append((subprocess.Popen([sys.executable, str(script), arg], stdout=log, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))), log, extra))
    rcs, end = [], time.time() + STAGE_CAP
    for p, log, extra in procs:
        try:
            rcs.append(p.wait(timeout=max(1, end - time.time())))
        except subprocess.TimeoutExpired:     # a hang ends the stage instead of the session (11/29: 1 h lost)
            p.kill()
            p.wait()
            rcs.append("timeout")
        log.close()
    outs = [json.loads((OUT / f"stage_{stage}_{e.get('lo', 0)}.json").read_text())
            if (OUT / f"stage_{stage}_{e.get('lo', 0)}.json").exists() else dict(ok=False, error="no stage json")
            for _, _, e in procs]
    return rcs, outs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = dict(t_start=time.strftime("%F %T %Z"), pkgs=PKGS)

    def save():
        res["elapsed_secs"] = round(time.time() - t0, 1)
        (OUT / "result.json").write_text(json.dumps(res, indent=1))
    try:
        inp = find_input()
        man = json.loads((inp / "manifest.json").read_text())
        need = ("positions.bin", "model.onnx", "check512.bin", "relabel_dl15b.py")
        bad = [k for k in need if sha256_file(inp / k) != man["files"][k]["sha256"]]
        res["inputs_ok"] = not bad
        if bad:
            raise SystemExit(f"KT_INPUT_SHA_MISMATCH {bad}")
        res["host"] = dict(python=sys.version.split()[0], cpu_count=os.cpu_count(), nvidia_smi=sh(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,power.limit", "--format=csv,noheader"]))
        p = subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", *PKGS], capture_output=True, text=True)
        (OUT / "pip.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
        res["pip_rc"] = p.returncode
        res["pip_tail"] = (p.stdout + p.stderr)[-1500:]
        save()
        if p.returncode:
            raise SystemExit("KT_PIP_FAILED (see pip.log)")
        workers = max(1, (os.cpu_count() or 2))
        for stage, gpus, kw in (("build", [(0, {})], {}),
                                ("measure", [(0, {})], dict(workers=workers, n_agree=N_AGREE, speed_lo=SPEED_LO,
                                                             n_speed=N_SPEED)),
                                ("dual", [(0, dict(lo=DUAL_LO[0])), (1, dict(lo=DUAL_LO[1]))],
                                 dict(workers=max(1, workers // 2), n_dual=N_DUAL))):
            t = time.time()
            load0 = open("/proc/loadavg").read().split()[0]
            rcs, outs = run_stage(inp, stage, gpus, **kw)
            res[stage] = dict(rcs=rcs, outs=outs, secs=round(time.time() - t, 1), loadavg_before=load0,
                              loadavg_after=open("/proc/loadavg").read().split()[0])
            print(f"KT_STAGE {stage} rcs={rcs} {time.strftime('%T')}", flush=True)
            save()
            if any(rcs):
                raise SystemExit(f"KT_STAGE_FAILED {stage} " + "; ".join(str(o.get("error")) for o in outs))
        res["dual_rows_per_s_sum"] = sum(o["rows_per_s"] for o in res["dual"]["outs"])
        res["ok"] = True
    except SystemExit as e:
        res["error"] = str(e)
        res["ok"] = False
    finally:
        res["t_end"] = time.strftime("%F %T %Z")
        save()
        print("KT_RESULT " + json.dumps({k: res.get(k) for k in ("ok", "error", "dual_rows_per_s_sum",
                                                                   "elapsed_secs")}), flush=True)


if __name__ == "__main__":
    main()
