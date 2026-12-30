#!/usr/bin/env python3
"""A short training-speed probe for SFNN 1536 (stage 4, Task 309) on the GPU. Not a judgement: nothing here is read
by a run; the output is a speed estimate for the pre-registration.

  python experiments/net_shape/speed1536.py run [--ranges 5] [--kinds L,S] [--parts-iters 150]

1. For each kind, Task 295's DK_s1 base command (t295_teacher_dl.base_args, the command Tasks 305/307/309 make their
   arms from) with the kind's flags at the end, as the runners do, and only these changed: the rows are the first
   `ranges` ranges of DK's first file, one epoch, the output in this probe's own folder:
     L = --halfka-hm --sfnn --feature-dim 1536 (Task 309's arm)
     S = --halfka-hm --sfnn --feature-dim 512  (Task 307's arm: its full base ran in production, the calibration)
   The trainer runs pinned to CPUs 12-15 as the runners do. Read from the trainer's own CHUNK_TIMING lines: the
   steady chunks' `train` seconds (chunk 2 on; chunk 1 waits for the first decode). The full base's estimate is
   calibrated on a finished production base of the same recipe (code review r1 high 1: an extrapolation of a short
   run misses the validation, the checkpoints and the decode overlap):
     estimate(L) = wall of Task 307's S_s1 base (1.80 h) x steady_train(L) / steady_train(S), both from this probe,
   so the update count, the validation and the decode overlap are S_prod's (the same recipe and rows); what does not
   scale with the per-update time (the checkpoints every 10 minutes: their size grows with the width) is not in it, so
   the probe's own last-chunk checkpoint seconds are printed beside it (code review r2 high 1). The probe's S against
   S_prod's steady chunks shows that the probe's chunks are the production's.
   The GPU use is sampled every 2 s only while chunks 2..ranges-1 run (after chunk 1's CHUNK_TIMING line, before
   chunk ranges-1's: the last chunk's line comes after the final checkpoint), 0% samples included, failed reads
   counted (code review r1 high 3, r2 high 4 and mid 1).
2. Parts (code review r1 high 2, in place of an nsys kernel summary): in this process, the SFNN model of each width
   (512, 1536) as the trainer builds it (fused FT, lazy Adam, factorizer, sparse FT), on DK's first range decoded as the
   trainer does, rows drawn from its shuffle (code review r3 high, r4 highs: real positions in the trainer's order), timed with CUDA synchronisation over --parts-iters batches of
   1024 after a warm-up of 20:
     full   = the update as the trainer runs it (run_batches: shared indices, mirroring, MSE, lazy Adam),
     later  = the later layers alone: product + head forward, backward of a fixed output gradient, from FT outputs
              computed, detached and made leaves before the clock (code review r2 high 2, 3),
   so later / full is the share of a step the later layers' autograd path takes.

Refuses to start when another process is on the GPU. The folder is ~/binbo-shogi-data/work/net_shape/speed1536/<time>/;
the weights are deleted after each kind (history.json, the logs and summary.json stay). Prints SPEED1536_DONE.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/alphazero"))
sys.path.insert(0, str(REPO))
import std_frame  # noqa: E402
import t295_teacher_dl as t295  # noqa: E402

KINDS = {"L": ["--halfka-hm", "--sfnn", "--feature-dim", "1536"],
         "S": ["--halfka-hm", "--sfnn", "--feature-dim", "512"]}
CPUS = "12-15"
EPOCHS_FULL = 3
S_PROD = "task307_base_dl15b-k175-sfnn512-e3-s1"     # the calibration: Task 307's finished S_s1 base
S_PROD_WALL_H = 1.80                                  # its T307_BASE_TRAINED wall_h (t307_run_20261201-092014.log)
TIMING = re.compile(r"CHUNK_TIMING epoch=(\d+) chunk=(\d+) .*? train=([\d.]+)")
CKPT = re.compile(r"CHUNK_TIMING .*? checkpoint=([\d.]+)")


def replace(args, flag, value):
    a = [str(x) for x in args]
    i = a.index(flag)
    return a[:i + 1] + [str(value)] + a[i + 2:]


def command(data, kind, ranges, out):
    base = [str(x) for x in t295.base_args(data, "DK_s1")]
    spec = base[base.index("--psv-chunks") + 1].split(",")
    a = replace(base, "--psv-chunks", ",".join(spec[:ranges]))
    a = replace(a, "--epochs", 1)
    return ["taskset", "-c", CPUS, sys.executable, "-m", "trainer.train_nnue", "--out", str(out), *a, *KINDS[kind]], len(spec)


def gpu_busy():
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                       text=True, check=True)
    return r.stdout.strip()


def timings(text):
    return [(int(e), int(c), float(t)) for e, c, t in TIMING.findall(text)]


def sampler(stop, out, log, ranges):
    while not stop.is_set():
        try:
            n = len(timings(log.read_text(errors="replace")))
        except OSError:
            n = 0
        if 1 <= n < ranges - 1:                               # chunks 2..ranges-1 are running
            r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True)
            try:
                out.append(int(r.stdout.strip().splitlines()[0]))
            except (ValueError, IndexError):
                out.append(None)
        stop.wait(2.0)


def run_kind(data, kind, ranges, root):
    out = root / kind
    log = root / f"{kind}.log"
    cmd, n_ranges = command(data, kind, ranges, out)
    util, stop = [], threading.Event()
    th = threading.Thread(target=sampler, args=(stop, util, log, ranges), daemon=True)
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
        th.start()
        rc = p.wait()
    stop.set()
    th.join()
    wall = time.time() - t0
    for w in out.glob("*.pt"):
        w.unlink()
    if rc != 0:
        raise SystemExit(f"SPEED1536_NG {kind} rc={rc} (log {log})")
    tm = timings(log.read_text(errors="replace"))
    steady = [t for _, c, t in tm if c >= 2]
    if len(tm) != ranges or not steady:
        raise SystemExit(f"SPEED1536_NG {kind}: {len(tm)} CHUNK_TIMING lines for {ranges} ranges")
    res = dict(kind=kind, ranges=ranges, wall_s=round(wall, 1), chunk_train_s=[t for _, _, t in tm],
               steady_train_s=round(statistics.median(steady), 2), production_chunks=n_ranges * EPOCHS_FULL,
               gpu_steady_mean=(round(sum(u for u in util if u is not None) / sum(u is not None for u in util), 1)
                                if any(u is not None for u in util) else None),
               gpu_samples=sum(u is not None for u in util), gpu_failed=sum(u is None for u in util),
               last_checkpoint_s=CKPT.findall(log.read_text(errors="replace"))[-1:])
    print("SPEED1536_KIND " + json.dumps(res), flush=True)
    return res


def production(data):
    """S_PROD's CHUNK_TIMING: the steady chunks' median and the overhead factor wall / sum(train)."""
    log = std_frame.paths()[2]
    tm = timings((log / f"{S_PROD}.log").read_text(errors="replace"))
    if not tm:
        raise SystemExit(f"SPEED1536_NG no CHUNK_TIMING in {log / (S_PROD + '.log')}")
    total = sum(t for _, _, t in tm)
    return dict(name=S_PROD, chunks=len(tm), steady_train_s=round(statistics.median([t for _, c, t in tm if c >= 2]), 2),
                sum_train_h=round(total / 3600, 3), wall_h=S_PROD_WALL_H, overhead=round(S_PROD_WALL_H * 3600 / total, 4))


def parts(iters, data):
    """The later layers' share of an update on real positions (code review r3 high): DK's rows (decoded as the trainer
    does), the update as the trainer runs it (run_batches, shared indices, mirroring, lazy Adam, batch 1024)."""
    import torch
    from torch import nn
    from trainer import mirror, psv_stream
    from trainer.lazy_adam import LazyFTAdam
    from trainer.sfnn import QATSFNN
    from trainer.train_nnue import run_batches
    dk = [str(x) for x in t295.base_args(data, "DK_s1")]
    first = dk[dk.index("--psv-chunks") + 1].split(",")[0]          # DK's first range, as the production's chunk 1
    n = 1024 * (iters + 20)
    st = psv_stream.Stream(None)
    try:
        idx, evals, _ = st.validation(first, "cuda")               # a CompactCache: rows by index tensors
    finally:
        st.close()
    target = torch.sigmoid(evals.to("cuda") / 600.0)
    rows = torch.randperm(idx.shape[0], generator=torch.Generator().manual_seed(7))[:n]   # shuffled, as the trainer
    cache = dk[dk.index("--mirror-cache") + 1].replace(".npy", "_shared.npy")
    perm = torch.from_numpy(mirror.build_mirror_perm_shared(cache)).long().to("cuda")
    nf = idx.shape[1]                                              # 77 shared HalfKP indices
    own_n = 39
    out = {}
    for width in (512, 1536):
        torch.manual_seed(5)
        model = QATSFNN(feature_dim=width, factorize=True, sparse_ft=True, lazy_ft_adam=True).to("cuda")
        model.fused_ft = True
        model.fused_head = False                                   # as the trainer for SFNN
        opt = LazyFTAdam(model, lr=1e-4, fused_ft=True)

        def full(lo, nb):
            run_batches(model, idx, target, 1024, nf, rows[lo * 1024:(lo + nb) * 1024], train=True, objective="wdl",
                        criterion=nn.MSELoss(), scale_cp=600.0, optimizer=opt, mirror_perm=perm,
                        gen=torch.Generator().manual_seed(lo), device="cuda", shared=True, async_loss=True)

        prep = []
        with torch.no_grad():
            for k in range(iters):
                b = idx[rows[(20 + k) * 1024:(21 + k) * 1024]]                # the same positions as full's
                args = (b[:, :own_n].reshape(-1), torch.arange(0, 1024 * own_n, own_n, device="cuda"),
                        b[:, own_n:].reshape(-1), torch.arange(0, 1024 * (nf - own_n), nf - own_n, device="cuda"))
                prep.append((model.forward_features(*args).detach().clone().requires_grad_(True),
                             model.stack_index(*args), torch.randn(1024, device="cuda") * 1e-3))
        stacks = torch.cat([s for _, s, _ in prep]).bincount(minlength=9).tolist()

        def later_all():
            for x, stack, gout in prep:
                model.zero_grad(set_to_none=True)
                x.grad = None
                model.head(model.product(x), stack).backward(gout)

        full(0, 20)                                                # warm-up
        later_all()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        full(20, iters)
        torch.cuda.synchronize()
        a = (time.perf_counter() - t0) / iters * 1000
        t0 = time.perf_counter()
        later_all()
        torch.cuda.synchronize()
        b = (time.perf_counter() - t0) / iters * 1000
        out[width] = dict(full_ms=round(a, 3), later_ms=round(b, 3), later_share=round(b / a, 3), stacks=stacks)
        del model, opt, prep
        torch.cuda.empty_cache()
    print("SPEED1536_PARTS " + json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--ranges", type=int, default=5)
    ap.add_argument("--kinds", default="L,S")
    ap.add_argument("--parts-iters", type=int, default=150)
    a = ap.parse_args()
    kinds = a.kinds.split(",")
    if any(k not in KINDS for k in kinds) or a.ranges < 3 or "S" not in kinds:
        raise SystemExit("SPEED1536_NG bad --kinds (S is the calibration) or --ranges (at least 3)")
    busy = gpu_busy()
    if busy:
        raise SystemExit(f"SPEED1536_NG another process is on the GPU: {busy}")
    data = std_frame.paths()[1]
    prod = production(data)
    root = data / "work/net_shape/speed1536" / time.strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    print(f"SPEED1536_START {root} head={head} prod={json.dumps(prod)}", flush=True)
    res = dict(head=head, production=prod, kinds=[run_kind(data, k, a.ranges, root) for k in kinds])
    s_probe = next(k for k in res["kinds"] if k["kind"] == "S")["steady_train_s"]
    for k in res["kinds"]:
        k["full_base_h_calibrated"] = round(S_PROD_WALL_H * k["steady_train_s"] / s_probe, 2)
        k["vs_production_steady"] = round(k["steady_train_s"] / prod["steady_train_s"], 3)
    (root / "summary.json").write_text(json.dumps(res, indent=1))      # before the parts (code review r5 mid 3)
    if a.parts_iters:
        try:
            res["parts"] = parts(a.parts_iters, data)
        except Exception as e:                                      # e.g. out of GPU memory: the estimate stays
            res["parts"] = dict(error=f"{type(e).__name__}: {e}"[:300])
            print(f"SPEED1536_PARTS_NG {res['parts']['error']}", flush=True)
        (root / "summary.json").write_text(json.dumps(res, indent=1))
    print("SPEED1536_SUMMARY " + json.dumps({k["kind"]: (k["steady_train_s"], k["full_base_h_calibrated"],
                                                         k["gpu_steady_mean"]) for k in res["kinds"]}), flush=True)
    print(f"SPEED1536_DONE {root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
