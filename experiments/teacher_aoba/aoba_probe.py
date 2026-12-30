"""Task 328 stage 0: AobaZero 2025 (resnet30x384) values on a sample of binbo's training rows, before any 400M-row relabel.

reports/task328_teacher_avg.md §11 is the pre-record (lines written and committed before measuring). The weights are
untrusted data: read only through `onnx.load` (into a small torch interpreter below) and TensorRT; nothing is written next
to them. Run with `python -I`; TensorRT is taken from the package directory used for DL Suisho 15b (TRT_PKGS).

Input features (path B of the report, copied from the public sources: yssaya/dlshogi_aoba cppshogi.cpp and
yssaya/cshogi_aoba, both GPL-3.0; cross-read nodchip/rshogi aobazero_features.rs):
  input1 (62 planes) = dlshogi's features1 (cshogi.dlshogi.make_input_features, unchanged in the Aoba fork).
  input2 (86 planes) = hands seen from the side to move (c2 = side to move 0, opponent 1; per side 38 planes:
     pawn 0-17, lance 18-21, knight 22-25, silver 26-29, gold 30-33, bishop 34-35, rook 36-37; the first n planes of a
     piece filled), 76 = in check, 77 = white to move, 78-85 = ply bucket g (ply > 190: g = min(8, (ply-190)//40 + 1),
     plane 77 + g). draw_ply = 0 (the cshogi_aoba default: no sigmoid ply warp). ply = the PSV gamePly field.
Value: a = 600 x z clamped to +-30000, z = the value head's pre-sigmoid output (side to move, as DL's d).

    $VENV_PY -I aoba_probe.py selftest
    $VENV_PY -I aoba_probe.py sample        # pick the 3,000,000 rows, read S5 / DL / DL top-1, save under OUT
    $VENV_PY -I aoba_probe.py build         # TensorRT fp16 engine (and fp32) under OUT/trt
    $VENV_PY -I aoba_probe.py check         # checks (a)(b)(c) on the 20,000 check rows, torch fp32/fp16 vs TRT
    $VENV_PY -I aoba_probe.py label         # Aoba values on all sample rows (TRT fp16), resumable by chunks
    $VENV_PY -I aoba_probe.py speed         # rows/s, GPU only and end to end, torch fp16 vs TRT fp16
    $VENV_PY -I aoba_probe.py summary       # the value comparison (descriptive) and the pre-registered R
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
MODEL = DATA / "work/aobazero_2025/dl/20250407_235846_model_resnet30x384_relu_060.onnx"
MODEL_SHA = "c461f465eb513f67f79aba60952c85b84f026418ed67c04fec5548bfbac7e744"
SRC = DATA / "work/task294/thin-both/full_thin.bin"
R1 = DATA / "work/relabel_dl15b/r1"
OUT = DATA / "work/task328/probe"
TRT_PKGS = DATA / "trt_pkgs_20261128"
PART = 5_000_000
R1_ROWS = 1_000_000_000
N = 3_000_000
N_CHECK = 20_000
SEED = 20261215
SCALE = 600.0
CLAMP = 30000
BATCH = 512
CHUNK = 100_000
WORKERS = 10
HAND_MAX = (18, 4, 4, 4, 4, 2, 2)      # pawn lance knight silver gold bishop rook (cshogi's hand order)
HAND_OFF = tuple(int(x) for x in np.cumsum((0,) + HAND_MAX[:-1]))
HAND_SUM = sum(HAND_MAX)                # 38
F2 = 2 * HAND_SUM + 1 + 1 + 8           # 86
DL_HAND_MAX = (8, 4, 4, 4, 4, 2, 2)     # cshogi.dlshogi's features2 (for the self-test only)
POL_DTYPE = np.dtype([("move", "<u2", (8,)), ("prob", "<u2", (8,))])
REC = 40


def ply_bucket(ply):
    """0 for ply <= 190, else min(8, (ply - 190) // 40 + 1) (draw_ply = 0)."""
    ply = min(int(ply), 512)
    return 0 if ply <= 190 else min(8, (ply - 190) // 40 + 1)


def feats(sfens, plies, legal=False, zero_ply=False):
    """AobaZero input features (uint8) of packed sfens; with legal=True also each row's legal move labels (int16, -1
    padded) and move16 (uint16)."""
    import cshogi
    import cshogi.dlshogi as dl
    n = len(sfens)
    f1 = np.zeros((n, dl.FEATURES1_NUM, 9, 9), dtype=np.float32)
    tmp2 = np.zeros((dl.FEATURES2_NUM, 9, 9), dtype=np.float32)
    f2 = np.zeros((n, F2, 9, 9), dtype=np.uint8)
    b = cshogi.Board()
    labs, m16s = [], []
    for i in range(n):
        b.set_psfen(sfens[i])
        dl.make_input_features(b, f1[i], tmp2)
        hands = b.pieces_in_hand
        stm = b.turn                          # 0 black, 1 white
        for c in (0, 1):
            c2 = c if stm == 0 else 1 - c
            base = HAND_SUM * c2
            for k in range(7):
                m = min(hands[c][k], HAND_MAX[k])
                if m:
                    f2[i, base + HAND_OFF[k]:base + HAND_OFF[k] + m] = 1
        if b.is_check():
            f2[i, 2 * HAND_SUM] = 1
        if stm == 1:
            f2[i, 2 * HAND_SUM + 1] = 1
        g = 0 if zero_ply else ply_bucket(plies[i])
        if g:
            f2[i, 2 * HAND_SUM + 1 + g] = 1
        if legal:
            ms = list(b.legal_moves)
            labs.append([dl.make_move_label(m, b.turn) for m in ms])
            m16s.append([cshogi.move16(m) for m in ms])
    f1 = f1.astype(np.uint8)
    if not legal:
        return f1, f2
    w = max(1, max(len(x) for x in labs))
    lab = np.full((n, w), -1, dtype=np.int16)
    m16 = np.zeros((n, w), dtype=np.uint16)
    for i, (a, c) in enumerate(zip(labs, m16s)):
        lab[i, :len(a)] = a
        m16[i, :len(c)] = c
    return f1, f2, lab, m16


def _job(args):
    sfens, plies, legal, zero_ply = args
    return feats(sfens, plies, legal, zero_ply)


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- the net (torch interpreter of the ONNX graph)

def load_torch(dev, half):
    import onnx
    import torch
    import torch.nn.functional as F
    from onnx import numpy_helper
    m = onnx.load(str(MODEL))
    g = m.graph
    sig = next(n for n in g.node if n.op_type == "Sigmoid" and n.output[0] == "output_value")
    logit = sig.input[0]
    params = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy()).to(dev) for t in g.initializer}
    if half:
        params = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in params.items()}
    nodes = [(n.op_type, list(n.input), list(n.output),
              {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}) for n in g.node if n is not sig]
    outs = ["output_policy", logit]
    last = {}
    for i, (_, ins, _, _) in enumerate(nodes):
        for x in ins:
            last[x] = i
    free = [[x for x in ins if last.get(x) == i and x not in outs] for i, (_, ins, _, _) in enumerate(nodes)]

    def run(x1, x2):
        v = {"input1": x1, "input2": x2}
        get = lambda k: v[k] if k in v else params[k]  # noqa: E731
        for i, (op, ins, o, a) in enumerate(nodes):
            if op == "Conv":
                p = a.get("pads", [0, 0, 0, 0])
                assert p[0] == p[2] and p[1] == p[3] and a.get("group", 1) == 1
                y = F.conv2d(get(ins[0]), get(ins[1]), get(ins[2]) if len(ins) > 2 and ins[2] else None,
                             stride=tuple(a.get("strides", [1, 1])), padding=(p[0], p[1]))
            elif op == "Relu":
                y = torch.relu(get(ins[0]))
            elif op == "Add":
                y = get(ins[0]) + get(ins[1])
            elif op == "Flatten":
                assert a.get("axis", 1) == 1
                y = get(ins[0]).flatten(1)
            elif op == "Gemm":
                A, B = get(ins[0]), get(ins[1])
                assert not a.get("transA", 0)
                if a.get("transB", 0):
                    B = B.t()
                y = a.get("alpha", 1.0) * (A @ B)
                if len(ins) > 2 and ins[2]:
                    y = y + a.get("beta", 1.0) * get(ins[2])
            elif op == "BatchNormalization":
                y = F.batch_norm(get(ins[0]), get(ins[3]), get(ins[4]), get(ins[1]), get(ins[2]), False, 0.0,
                                 a.get("epsilon", 1e-5))
            else:
                raise SystemExit(f"AOBA unsupported op {op}")
            v[o[0]] = y
            for x in free[i]:
                v.pop(x, None)
        return v[logit].reshape(-1), v["output_policy"]
    return run


def build():
    sys.path.insert(0, str(TRT_PKGS))
    import onnx
    import tensorrt as trt
    from onnx import TensorProto, helper, numpy_helper
    (OUT / "trt").mkdir(parents=True, exist_ok=True)
    for prec in ("fp16", "fp32"):
        m = onnx.load(str(MODEL))
        g = m.graph
        sig = next(n for n in g.node if n.op_type == "Sigmoid" and n.output[0] == "output_value")
        logit = sig.input[0]
        F_ = TensorProto.FLOAT16 if prec == "fp16" else TensorProto.FLOAT
        if prec == "fp16":
            for i, init in enumerate(g.initializer):
                if init.data_type == TensorProto.FLOAT:
                    g.initializer[i].CopyFrom(numpy_helper.from_array(
                        numpy_helper.to_array(init).astype(np.float16), init.name))
        for v in g.input:
            v.type.tensor_type.elem_type = F_
        pol = next(o for o in g.output if o.name == "output_policy")
        pol.type.tensor_type.elem_type = F_
        del g.output[:]
        g.output.extend([pol, helper.make_tensor_value_info(logit, F_, ["batch_size", 1])])
        g.node.remove(sig)
        path = OUT / f"trt/aoba_{prec}_logit.onnx"
        onnx.save(m, str(path))
        log = trt.Logger(trt.Logger.WARNING)
        b = trt.Builder(log)
        net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        p = trt.OnnxParser(net, log)
        if not p.parse(path.read_bytes()):
            raise SystemExit("TRT_PARSE_FAIL " + "; ".join(str(p.get_error(i)) for i in range(p.num_errors)))
        cfg = b.create_builder_config()
        prof = b.create_optimization_profile()
        for name, c in (("input1", 62), ("input2", F2)):
            prof.set_shape(name, (1, c, 9, 9), (BATCH, c, 9, 9), (BATCH, c, 9, 9))
        cfg.add_optimization_profile(prof)
        t = time.time()
        plan = b.build_serialized_network(net, cfg)
        if plan is None:
            raise SystemExit("TRT_BUILD_FAIL")
        (OUT / f"trt/aoba_{prec}_logit.plan").write_bytes(bytes(plan))
        path.unlink()                                   # the cast ONNX is a large intermediate; the plan is kept
        print(f"TRT_BUILT {prec} {time.time() - t:.0f}s trt={trt.__version__}", flush=True)


class TrtNet:
    def __init__(self, prec):
        sys.path.insert(0, str(TRT_PKGS))
        import tensorrt as trt
        import torch
        self.torch, self.prec = torch, prec
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = self.rt.deserialize_cuda_engine((OUT / f"trt/aoba_{prec}_logit.plan").read_bytes())
        self.ctx = self.eng.create_execution_context()
        names = [self.eng.get_tensor_name(i) for i in range(self.eng.num_io_tensors)]
        outs = [n for n in names if self.eng.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.val = next(n for n in outs if n != "output_policy")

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
        self.ctx.set_tensor_address("output_policy", pol.data_ptr())
        self.ctx.set_tensor_address(self.val, val.data_ptr())
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise SystemExit("TRT_EXEC_FAIL")
        return val.reshape(-1), pol


def to_a(z):
    return np.clip(np.rint(SCALE * z.astype(np.float64)), -CLAMP, CLAMP).astype(np.int32)


# ---------------------------------------------------------------- sample

def sample():
    import cshogi
    OUT.mkdir(parents=True, exist_ok=True)
    assert sha256_file(MODEL) == MODEL_SHA, "AOBA model sha256 differs"
    rng = np.random.default_rng(SEED)
    sel = rng.choice(R1_ROWS, size=N, replace=False)
    check_idx = np.sort(sel[:N_CHECK])
    idx = np.sort(sel)
    src = np.memmap(SRC, dtype=cshogi.PackedSfenValue, mode="r")
    t = time.time()
    s_rows = np.array(src[idx])
    d_rows = np.empty(N, dtype=cshogi.PackedSfenValue)
    top1 = np.empty(N, dtype=np.uint16)
    part = idx // PART
    for k in np.unique(part):
        m = part == k
        off = idx[m] - k * PART
        meta = json.loads((R1 / f"part_{k:04d}.json").read_text())
        assert meta["src_lo"] == k * PART and meta["rows"] == PART, meta
        b = np.memmap(R1 / f"part_{k:04d}.bin", dtype=cshogi.PackedSfenValue, mode="r")
        p = np.memmap(R1 / f"part_{k:04d}.pol", dtype=POL_DTYPE, mode="r")
        d_rows[m] = b[off]
        top1[m] = p[off]["move"][:, 0]
    same = bool(np.array_equal(s_rows["sfen"], d_rows["sfen"]) and np.array_equal(s_rows["gamePly"], d_rows["gamePly"]))
    if not same:
        raise SystemExit("AOBA_SAMPLE r1 positions differ from the source")
    np.save(OUT / "idx.npy", idx)
    np.save(OUT / "check_idx.npy", check_idx)
    np.save(OUT / "sfen.npy", s_rows["sfen"])
    np.save(OUT / "ply.npy", s_rows["gamePly"])
    np.save(OUT / "s5.npy", s_rows["score"])
    np.save(OUT / "d.npy", d_rows["score"])
    np.save(OUT / "dl_top1.npy", top1)
    meta = dict(n=N, n_check=N_CHECK, seed=SEED, r1_rows=R1_ROWS, positions_same=same, model_sha256=MODEL_SHA,
                secs=round(time.time() - t, 1), at=time.strftime("%Y-%m-%d %H:%M:%S"))
    (OUT / "sample.json").write_text(json.dumps(meta, indent=1))
    print("AOBA_SAMPLE " + json.dumps(meta), flush=True)


# ---------------------------------------------------------------- running the net over rows

class Runner:
    def __init__(self, workers=WORKERS):
        import torch
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(1)
        self.torch = torch
        self.pool = get_context("spawn").Pool(workers)

    def run(self, net, sfens, plies, legal=False, zero_ply=False, ahead=32):
        """Value logits (float32) and, with legal=True, (argmax label, argmax legal?, top-1 legal move16)."""
        torch = self.torch
        jobs = [(sfens[a:a + BATCH], plies[a:a + BATCH], legal, zero_ply) for a in range(0, len(sfens), BATCH)]
        zs, am_legal, top1 = [], [], []
        it = self.pool.imap(_job, jobs, chunksize=1)
        with torch.inference_mode():
            for r in it:
                x1 = torch.from_numpy(r[0]).cuda()
                x2 = torch.from_numpy(r[1]).cuda()
                z, pol = net(x1.half() if getattr(net, "half", True) else x1.float(),
                             x2.half() if getattr(net, "half", True) else x2.float())
                zs.append(z.float().cpu().numpy())
                if legal:
                    lab = torch.from_numpy(r[2].astype(np.int64)).cuda()
                    mask = lab >= 0
                    am = pol.float().argmax(1)
                    am_legal.append(((lab == am[:, None]) & mask).any(1).cpu().numpy())
                    g = pol.float().gather(1, lab.clamp(min=0)).masked_fill(~mask, float("-inf"))
                    j = g.argmax(1).cpu().numpy()
                    top1.append(r[3][np.arange(len(j)), j])
        z = np.concatenate(zs)
        if not legal:
            return z
        return z, np.concatenate(am_legal), np.concatenate(top1)

    def close(self):
        self.pool.close()
        self.pool.join()


class Net:
    """Wraps the torch interpreter / TRT engine with the precision the runner should feed."""

    def __init__(self, kind):
        import torch
        self.kind = kind
        if kind == "torch32":
            self.f, self.half = load_torch(torch.device("cuda"), False), False
        elif kind == "torch16":
            self.f, self.half = load_torch(torch.device("cuda"), True), True
        elif kind == "trt16":
            self.f, self.half = TrtNet("fp16"), True
        elif kind == "trt32":
            self.f, self.half = TrtNet("fp32"), False
        else:
            raise ValueError(kind)

    def __call__(self, x1, x2):
        return self.f(x1, x2)


def load_sample():
    s = {k: np.load(OUT / f"{k}.npy") for k in ("idx", "check_idx", "sfen", "ply", "s5", "d", "dl_top1")}
    s["turn"] = turn_of(s["sfen"])
    return s


def turn_of(sfens):
    """Side to move of packed sfens: the first bit of the packed stream (yaneuraou PackedSfen)."""
    return (sfens[:, 0] & 1).astype(np.int8)


def check():
    s = load_sample()
    pos = np.searchsorted(s["idx"], s["check_idx"])
    assert np.array_equal(s["idx"][pos], s["check_idx"])
    sf, pl = s["sfen"][pos], s["ply"][pos]
    d, top1_dl, turn = s["d"][pos].astype(np.int64), s["dl_top1"][pos], s["turn"][pos]
    run = Runner()
    res = {}
    out = {}
    try:
        for kind in ("torch32", "torch16", "trt16", "trt32"):
            net = Net(kind)
            t = time.time()
            z, aml, t1 = run.run(net, sf, pl, legal=True)
            out[kind] = (z, aml, t1)
            res[f"{kind}_secs"] = round(time.time() - t, 1)
            del net
            import torch
            torch.cuda.empty_cache()
    finally:
        run.close()
    ref = to_a(out["torch32"][0])
    for kind in ("torch16", "trt16", "trt32"):
        dd = np.abs(to_a(out[kind][0]) - ref)
        res[f"{kind}_vs_torch32"] = dict(mean=float(dd.mean()), max=int(dd.max()), p99=float(np.percentile(dd, 99)),
                                         same_top1=float(np.mean(out[kind][2] == out["torch32"][2])))
    z, aml, t1 = out["trt16"]
    a = to_a(z)
    big = np.abs(d) >= 2000
    for name, m in (("all", np.ones(len(d), bool)), ("black", turn == 0), ("white", turn == 1)):
        res[name] = dict(rows=int(m.sum()), argmax_legal=float(aml[m].mean()),
                         top1_agree_dl=float(np.mean(t1[m] == top1_dl[m])),
                         big_rows=int((m & big).sum()),
                         big_sign_agree=float(np.mean(np.sign(a[m & big]) == np.sign(d[m & big]))),
                         mean_a_minus_d=float(np.mean(a[m] - d[m])))
    ok = (res["all"]["argmax_legal"] >= 0.98 and all(res[k]["top1_agree_dl"] >= 0.30 for k in ("black", "white"))
          and all(res[k]["big_sign_agree"] >= 0.90 for k in ("black", "white"))
          and abs(res["black"]["top1_agree_dl"] - res["white"]["top1_agree_dl"]) < 0.05
          and abs(res["black"]["big_sign_agree"] - res["white"]["big_sign_agree"]) < 0.03)
    res["checks_pass"] = bool(ok)
    (OUT / "check.json").write_text(json.dumps(res, indent=1))
    print("AOBA_CHECK " + json.dumps(res), flush=True)


def label():
    """Aoba values (TRT fp16) of all sample rows, in CHUNK pieces (a rerun skips the pieces already written); then
    the rows with ply > 190 again with the ply planes zeroed (cshogi_aoba's set_psfen leaves ply at 1)."""
    s = load_sample()
    d = OUT / "z"
    d.mkdir(exist_ok=True)
    net = Net("trt16")
    run = Runner()
    t0 = time.time()
    try:
        for c in range(0, N, CHUNK):
            f = d / f"z_{c // CHUNK:03d}.npy"
            if f.exists():
                continue
            t = time.time()
            z = run.run(net, s["sfen"][c:c + CHUNK], s["ply"][c:c + CHUNK])
            np.save(d / "tmp.npy", z.astype(np.float32))
            os.replace(d / "tmp.npy", f)
            print(f"AOBA_LABEL chunk {c // CHUNK} {CHUNK / (time.time() - t):.0f} rows/s "
                  f"total {time.time() - t0:.0f}s", flush=True)
            if (OUT / "STOP").exists():
                print("AOBA_STOPPED", flush=True)
                return
        hi = np.nonzero(s["ply"] > 190)[0]
        f = OUT / "z_zero_ply_hi.npy"
        if not f.exists() and len(hi):
            z = run.run(net, s["sfen"][hi], s["ply"][hi], zero_ply=True)
            np.save(f, z.astype(np.float32))
        np.save(OUT / "z_trt16.npy", np.concatenate([np.load(d / f"z_{i:03d}.npy") for i in range((N + CHUNK - 1) // CHUNK)]))
        print(f"AOBA_LABEL_DONE {time.time() - t0:.0f}s hi_rows={len(hi)}", flush=True)
    finally:
        run.close()


def speed():
    import torch
    s = load_sample()
    lo = 1_000_000
    n_gpu, n_thr = 40_960, 100_000
    sf, pl = s["sfen"][lo:lo + n_thr], s["ply"][lo:lo + n_thr]
    run = Runner()
    res = {}
    try:
        fs = [feats(sf[a:a + BATCH], pl[a:a + BATCH]) for a in range(0, n_gpu, BATCH)]
        for kind in ("torch16", "trt16"):
            net = Net(kind)
            g = []
            for rep in range(3):
                torch.cuda.synchronize()
                t = time.time()
                with torch.inference_mode():
                    for f1, f2 in fs:
                        net(torch.from_numpy(f1).cuda().half(), torch.from_numpy(f2).cuda().half())
                torch.cuda.synchronize()
                if rep:
                    g.append(n_gpu / (time.time() - t))
            t = time.time()
            run.run(net, sf, pl)
            res[kind] = dict(gpu_only=round(max(g)), through=round(n_thr / (time.time() - t)))
            print(f"AOBA_SPEED {kind} {res[kind]}", flush=True)
            del net
            torch.cuda.empty_cache()
    finally:
        run.close()
    res["gpu"] = torch.cuda.get_device_name(0)
    res["workers"] = WORKERS
    res["batch"] = BATCH
    (OUT / "speed.json").write_text(json.dumps(res, indent=1))
    print("AOBA_SPEED " + json.dumps(res), flush=True)


# ---------------------------------------------------------------- summary

def stats(x):
    x = np.abs(x.astype(np.float64))
    return dict(mean=float(x.mean()), median=float(np.median(x)), p90=float(np.percentile(x, 90)))


def summary():
    s = load_sample()
    z = np.load(OUT / "z_trt16.npy")
    a = to_a(z).astype(np.float64)
    d = s["d"].astype(np.float64)
    s5 = s["s5"].astype(np.float64)
    ply = s["ply"].astype(np.int64)
    p = lambda x: 1.0 / (1.0 + np.exp(-x / SCALE))  # noqa: E731
    mate = np.abs(d) >= 30000
    dk = np.where(mate, d, np.rint(d / 1.75))
    av = np.where(mate, d, np.rint((d + a) / 2 / 1.75))
    res = {"rows": int(len(d)), "mate_rows_dl": int(mate.sum())}
    M_A = float(np.mean(np.abs(p(av) - p(dk))))
    M_S = float(np.mean(np.abs(p(dk) - p(s5))))
    res.update(M_A=M_A, M_S=M_S, R=M_A / M_S)
    nm = ~mate
    res["corr_a_d"] = float(np.corrcoef(a[nm], d[nm])[0, 1])
    res["corr_s5_d"] = float(np.corrcoef(s5[nm], d[nm])[0, 1])
    res["corr_s5x175_d"] = res["corr_s5_d"]
    m200 = np.abs(d) >= 200
    res["sign_flip_a_d_absd200"] = float(np.mean(np.sign(a[m200]) != np.sign(d[m200])))
    res["sign_flip_s5_d_absd200"] = float(np.mean(np.sign(s5[m200]) != np.sign(d[m200])))
    res["absdiff_a_d"] = stats(a - d)                 # 600 x logit scale (DL's raw)
    res["absdiff_s5x175_d"] = stats(1.75 * s5 - d)    # S5 put on DL's raw scale with the 1.75 of DK
    res["absdiff_av_dk"] = stats(av - dk)             # training cp (target) scale
    res["absdiff_dk_s5"] = stats(dk - s5)
    res["absdiff_p_av_dk"] = stats(p(av) - p(dk))
    res["absdiff_p_dk_s5"] = stats(p(dk) - p(s5))
    res["mean_a_minus_d"] = float(np.mean(a - d))
    res["mean_abs_a"] = float(np.mean(np.abs(a)))
    res["mean_abs_d"] = float(np.mean(np.abs(d)))
    res["mean_abs_s5"] = float(np.mean(np.abs(s5)))
    res["frac_abs_a_gt3000"] = float(np.mean(np.abs(a) > 3000))
    res["frac_abs_d_gt3000"] = float(np.mean(np.abs(d) > 3000))
    res["av_dk_hist"] = {f"<{t}": float(np.mean(np.abs(av - dk) < t)) for t in (25, 50, 100, 200, 400)}
    res["p_av_dk_frac_gt0.05"] = float(np.mean(np.abs(p(av) - p(dk)) > 0.05))
    res["p_dk_s5_frac_gt0.05"] = float(np.mean(np.abs(p(dk) - p(s5)) > 0.05))
    bands = []
    for lo, hi in ((0, 50), (51, 100), (101, 150), (151, 190), (191, 100000)):
        m = (ply >= lo) & (ply <= hi)
        bands.append(dict(band=f"{lo}-{hi}", rows=int(m.sum()), frac=float(m.mean()),
                          absdiff_a_d_mean=float(np.mean(np.abs(a[m] - d[m]))),
                          absdiff_s5x175_d_mean=float(np.mean(np.abs(1.75 * s5[m] - d[m]))),
                          p_av_dk_mean=float(np.mean(np.abs(p(av[m]) - p(dk[m])))),
                          p_dk_s5_mean=float(np.mean(np.abs(p(dk[m]) - p(s5[m]))))))
    res["ply_bands"] = bands
    for name, m in (("black", s["turn"] == 0), ("white", s["turn"] == 1)):
        res[f"turn_{name}"] = dict(rows=int(m.sum()), corr_a_d=float(np.corrcoef(a[m & nm], d[m & nm])[0, 1]),
                                   mean_a_minus_d=float(np.mean(a[m] - d[m])),
                                   absdiff_a_d_mean=float(np.mean(np.abs(a[m] - d[m]))))
    f = OUT / "z_zero_ply_hi.npy"
    if f.exists():
        hi = np.nonzero(s["ply"] > 190)[0]
        a0 = to_a(np.load(f)).astype(np.float64)
        res["ply_hi_zero_planes"] = dict(rows=int(len(hi)), mean_abs_change=float(np.mean(np.abs(a0 - a[hi]))),
                                         absdiff_a_d_mean_with_ply=float(np.mean(np.abs(a[hi] - d[hi]))),
                                         absdiff_a_d_mean_zero_ply=float(np.mean(np.abs(a0 - d[hi]))))
    suspect = res["corr_a_d"] < 0.5 or res["sign_flip_a_d_absd200"] > 0.20
    res["verdict"] = "STAGE0_SUSPECT" if suspect else ("STAGE0_SMALL" if res["R"] < 0.20 else "STAGE0_GO")
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print("AOBA_SUMMARY " + json.dumps(res), flush=True)


# ---------------------------------------------------------------- self-test

def selftest():
    import cshogi
    import cshogi.dlshogi as dl
    # 1. the initial position: no hand, no check, black to move, ply 1 -> input2 all 0
    b = cshogi.Board()
    f1, f2 = feats(np.array([np.frombuffer(psfen(b), np.uint8)]), np.array([1]))
    assert f2.sum() == 0, "initial input2 must be empty"
    ref1 = np.zeros((1, dl.FEATURES1_NUM, 9, 9), np.float32)
    ref2 = np.zeros((1, dl.FEATURES2_NUM, 9, 9), np.float32)
    dl.make_input_features(b, ref1[0], ref2[0])
    assert np.array_equal(f1, ref1.astype(np.uint8))
    # 2. hands vs cshogi.dlshogi features2 on real rows with <= 8 pawns in each hand (both sides to move)
    src = np.memmap(SRC, dtype=cshogi.PackedSfenValue, mode="r")
    rows = np.array(src[123_456_789:123_456_789 + 4000])
    f1, f2 = feats(rows["sfen"], rows["gamePly"])
    ref1 = np.zeros((len(rows), dl.FEATURES1_NUM, 9, 9), np.float32)
    ref2 = np.zeros((len(rows), dl.FEATURES2_NUM, 9, 9), np.float32)
    nturn = [0, 0]
    checked = 0
    for i in range(len(rows)):
        b.set_psfen(rows["sfen"][i])
        dl.make_input_features(b, ref1[i], ref2[i])
        nturn[b.turn] += 1
        assert turn_of(rows["sfen"][i:i + 1])[0] == b.turn
        if max(b.pieces_in_hand[0][0], b.pieces_in_hand[1][0]) > 8:
            continue
        checked += 1
        dl_off = np.cumsum((0,) + DL_HAND_MAX[:-1])
        for c2 in (0, 1):
            for k in range(7):
                mine = f2[i, HAND_SUM * c2 + HAND_OFF[k]:HAND_SUM * c2 + HAND_OFF[k] + DL_HAND_MAX[k], 0, 0]
                theirs = ref2[i, 28 * c2 + dl_off[k]:28 * c2 + dl_off[k] + DL_HAND_MAX[k], 0, 0].astype(np.uint8)
                assert np.array_equal(mine, theirs), (i, c2, k)
                if k == 0:
                    assert f2[i, HAND_SUM * c2 + 8:HAND_SUM * c2 + 18].sum() == 0
        assert f2[i, 76, 0, 0] == ref2[i, 56, 0, 0], "check plane"
        assert f2[i, 77].min() == f2[i, 77].max() == b.turn
        assert (f2[i] == f2[i, :, :1, :1]).all(), "input2 planes are constant"
    assert np.array_equal(f1, ref1.astype(np.uint8))
    assert min(nturn) > 1000 and checked > 3900, (nturn, checked)
    # 3. a hand with 10 pawns fills 10 planes; ply buckets
    b2 = cshogi.Board("lnsgkgsnl/1r5b1/9/9/9/9/9/1B5R1/LNSGKGSNL w 10P8p 1")
    _, g2 = feats(np.array([np.frombuffer(psfen(b2), np.uint8)]), np.array([231]))
    assert g2[0, 0:8, 0, 0].sum() == 8 and g2[0, 8:18].sum() == 0          # white to move: own (white) 8 pawns
    assert g2[0, 38:48, 0, 0].sum() == 10 and g2[0, 48:56].sum() == 0      # opponent (black) 10 pawns
    assert g2[0, 77, 0, 0] == 1 and g2[0, 79, 0, 0] == 1 and g2[0, 78:86, 0, 0].sum() == 1   # ply 231 -> g 2
    assert [ply_bucket(x) for x in (1, 190, 191, 229, 230, 469, 470, 600)] == [0, 0, 1, 1, 2, 7, 8, 8]  # the code, not its comment
    print(f"AOBA_SELFTEST_OK rows={len(rows)} hand_checked={checked} turns={nturn}", flush=True)


def psfen(b):
    buf = np.zeros(32, np.uint8)
    b.to_psfen(buf)
    return buf.tobytes()


if __name__ == "__main__":
    {"selftest": selftest, "sample": sample, "build": build, "check": check, "label": label, "speed": speed,
     "summary": summary}[sys.argv[1]]()
