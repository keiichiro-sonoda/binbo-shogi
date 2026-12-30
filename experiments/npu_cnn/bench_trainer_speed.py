"""Usage: python bench_trainer_speed.py loader|gpu|peak|full <workers>  (2026-12-17, docs/npu_trainer_speed_2026-12-17.md)
Short speed check of the NPU CNN trainer (192 x 10): data loader alone, GPU step alone (variants), full pipeline."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "kaggle"))
sys.path.insert(0, HERE)
import torch, torch.nn.functional as F
from k2_train import SeqData, soft_ce
from train_cnn import Net, SCALE
D = os.path.expanduser("~/binbo-shogi-data/work/kaggle_npu/k3_data")
dev = "cuda"
torch.backends.cudnn.benchmark = True
mode = sys.argv[1] if __name__ == "__main__" else ""

def loader(workers, batch=1024, start=0, steps=124860):
    return torch.utils.data.DataLoader(SeqData(D, batch, 0, batch, start, steps), batch_size=None,
        num_workers=workers, pin_memory=True, prefetch_factor=8 if workers else None,
        multiprocessing_context="spawn" if workers else None)

def make(dtype, compile_=False):
    m = Net(192, 10).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    f = torch.compile(m) if compile_ else m
    def step(x, lab, w, s):
        with torch.autocast("cuda", dtype):
            p, v = f(x)
        pl = soft_ce(p, lab, w)
        vl = F.binary_cross_entropy_with_logits(v.float().squeeze(1), torch.sigmoid(s / SCALE))
        opt.zero_grad(set_to_none=True)
        scaler.scale(pl + vl).backward(); scaler.step(opt); scaler.update()
        return pl
    return step

def to_dev(b):
    x, lab, w, s = b
    return (x.to(dev, non_blocking=True).float().contiguous(memory_format=torch.channels_last),
            lab.to(dev, non_blocking=True), w.to(dev, non_blocking=True), s.to(dev, non_blocking=True))

if mode == "loader":
    for wk in (0, 3, 8):
        it = iter(loader(wk, start=1000 * wk)); n = 0
        for _ in range(3): next(it)
        t = time.time()
        while time.time() - t < 40: next(it); n += 1
        print(f"LOADER workers={wk} {n * 1024 / (time.time() - t):.0f} pos/s", flush=True)
elif mode == "gpu":
    b = next(iter(loader(0)))
    for name, bs, dt, comp in [("fp16 b1024 (now)", 1024, torch.float16, False), ("bf16 b1024", 1024, torch.bfloat16, False),
                               ("fp16 b2048", 2048, torch.float16, False), ("fp16 b1024 compile", 1024, torch.float16, True)]:
        x, lab, w, s = to_dev(b)
        if bs == 2048: x, lab, w, s = (torch.cat([t, t]) for t in (x, lab, w, s))
        x = x.contiguous(memory_format=torch.channels_last)
        step = make(dt, comp)
        for _ in range(30): step(x, lab, w, s)
        torch.cuda.synchronize(); t = time.time(); n = 0
        while time.time() - t < 30:
            for _ in range(20): step(x, lab, w, s)
            n += 20; torch.cuda.synchronize()
        print(f"GPU {name}: {n * bs / (time.time() - t):.0f} pos/s", flush=True)
elif mode == "full":
    wk = int(sys.argv[2])
    step = make(torch.float16)
    it = iter(loader(wk, start=5000)); n = 0
    for _ in range(20): step(*to_dev(next(it)))
    torch.cuda.synchronize(); t = time.time()
    while time.time() - t < 60: step(*to_dev(next(it))); n += 1
    torch.cuda.synchronize()
    print(f"FULL workers={wk}: {n * 1024 / (time.time() - t):.0f} pos/s", flush=True)

elif mode == "peak":
    a = torch.randn(8192, 8192, device=dev, dtype=torch.float16); b = torch.randn_like(a)
    for _ in range(5): a @ b
    torch.cuda.synchronize(); t = time.time()
    for _ in range(50): a @ b
    torch.cuda.synchronize(); print(f"PEAK fp16 matmul {50*2*8192**3/(time.time()-t)/1e12:.1f} TFLOPS", flush=True)
    m = Net(192, 10)
    macs = 0
    for mod in m.modules():
        if isinstance(mod, torch.nn.Conv2d): macs += 81 * mod.in_channels * mod.out_channels * mod.kernel_size[0] * mod.kernel_size[1] // mod.groups
        if isinstance(mod, torch.nn.Linear): macs += mod.in_features * mod.out_features
    print(f"MODEL fwd MACs per position {macs/1e6:.0f} M", flush=True)
