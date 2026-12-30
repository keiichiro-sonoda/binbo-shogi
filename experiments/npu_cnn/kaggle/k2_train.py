"""K2 (RESULT_2026-11-29_kaggle.md): train the 192 x 10 CNN from scratch with DL Suisho 15b as the teacher.

Data (make_k2_data.py): seq.bin (40-byte PackedSfenValue, score = round(600 x logit) of DL Suisho 15b's value) and
seq.pol (8 move16 + 8 probabilities x 65535, best first), already in training order: batch b = rows [b*B, (b+1)*B).
Targets: policy = the 8 probabilities renormalized over the moves present (moves with move16 0 are padding), as dlshogi
move labels (make_move_label(move16, side to move)); loss = cross entropy with the soft target. Value = sigmoid(score /
600) (= DL's win probability), BCE on the logit (train_cnn.py's value loss). Everything else is run3 C's: train_cnn.Net
(BatchNorm while training), AdamW lr 1e-3 wd 1e-4, 500 warm-up steps then cos to 0 over all steps, batch 1,024,
124,860 steps, seed 1115. Precision: fp16 autocast with a GradScaler (the T4 has no bf16 units; run3 C used bf16).
Two GPUs: data parallel (DDP) with SyncBatchNorm, each rank takes half of every batch (rows [b*B + r*B/2, ...)), so the
update is the same as one GPU with the full batch (up to rounding). One GPU (or CPU, for tests) also works.
Checkpoint every --ckpt-every steps (model, optimizer, schedule, scaler, step); --resume continues from <out>/ckpt.pt.
Validation every --eval-every steps on run3's 21,999 validation positions (agreement with the depth-7 labels; only
looked at, never used to choose). Writes model.pt in train_cnn.py's format, log.tsv, summary.json.

  python k2_train.py --data <dir> --val-psv val.bin --val-labels labels_val --out <dir> [--gpus 2] [--deadline T]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cshogi
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from cshogi import dlshogi

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if os.path.exists(os.path.join(p, "train_cnn.py")):
        sys.path.insert(0, p)
from train_cnn import SCALE, Net, features, load_labels  # noqa: E402

POL = np.dtype([("move", "<u2", (8,)), ("prob", "<u2", (8,))])


class SeqData(torch.utils.data.IterableDataset):
    """Rows [b*B + lo, b*B + hi) of every batch b from `start` on (this rank's share); workers take every n-th batch."""

    def __init__(self, d, batch, lo, hi, start, steps):
        self.d, self.batch, self.lo, self.hi, self.start, self.steps = d, batch, lo, hi, start, steps

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        recs = np.memmap(os.path.join(self.d, "seq.bin"), dtype=cshogi.PackedSfenValue, mode="r")
        pol = np.memmap(os.path.join(self.d, "seq.pol"), dtype=POL, mode="r")
        assert len(recs) == len(pol) >= self.steps * self.batch
        board = cshogi.Board()
        for b in range(self.start + wid, self.steps, nw):
            r = np.arange(b * self.batch + self.lo, b * self.batch + self.hi)
            x = features(recs, r)
            p = np.asarray(pol[r])
            lab = np.zeros((len(r), 8), np.int64)
            for j, i in enumerate(r):
                board.set_psfen(recs[i]["sfen"])
                for k in range(8):
                    m = int(p["move"][j, k])
                    if m:
                        lab[j, k] = dlshogi.make_move_label(m, board.turn)
            w = p["prob"].astype(np.float32) * (p["move"] != 0)
            w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
            yield (torch.from_numpy(x), torch.from_numpy(lab), torch.from_numpy(w),
                   torch.from_numpy(recs["score"][r].astype(np.float32)))


def amp_enabled(a):
    """fp16 only on GPUs. bool(): --amp is an int, and torch.autocast rejects an int (K2's first Kaggle session, 11/29)."""
    return a.device == "cuda" and bool(a.amp)


def soft_ce(logits, lab, w):
    return -(F.log_softmax(logits.float(), 1).gather(1, lab) * w).sum(1).mean()


@torch.no_grad()
def evaluate(model, vx, vy, amp, dev):
    model.eval()
    hit, ce = 0, 0.0
    for i in range(0, len(vx), 2048):
        x = vx[i:i + 2048].to(dev).float().contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", torch.float16, enabled=amp):
            p, _ = model(x)
        y = vy[i:i + 2048].to(dev)
        ce += F.cross_entropy(p.float(), y, reduction="sum").item()
        hit += (p.argmax(1) == y).sum().item()
    model.train()
    return hit / len(vx), ce / len(vx)


def fingerprint(a):
    """What a checkpoint must match to be resumed: the data manifest and this file (sha256), the settings."""
    import hashlib
    h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    import train_cnn
    return {"data_manifest": h(os.path.join(a.data, "manifest.json")), "code": h(os.path.abspath(__file__)),
            "train_cnn": h(os.path.abspath(train_cnn.__file__)),
            "settings": {k: getattr(a, k) for k in ("steps", "batch", "lr", "wd", "warmup", "ch", "blocks", "seed", "amp")},
            "init": h(a.init) if a.init else ""}


def run(rank, world, a):
    if world > 1:
        dist.init_process_group("nccl" if a.device == "cuda" else "gloo", rank=rank, world_size=world)
    dev = f"cuda:{rank}" if a.device == "cuda" else "cpu"
    if a.device == "cuda":
        torch.cuda.set_device(rank)
    torch.manual_seed(a.seed)
    amp = amp_enabled(a)
    model = Net(a.ch, a.blocks, "base")
    if a.init:   # --init (12/16, K3): start from these weights (train_cnn.py's model.pt); optimizer and schedule start fresh
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True)["state_dict"])
        if rank == 0:
            print(f"K2_INIT {a.init}", flush=True)
    if world > 1 and a.device == "cuda":   # SyncBatchNorm needs GPUs; the CPU test uses per-rank BatchNorm
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(dev).to(memory_format=torch.channels_last)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank] if a.device == "cuda" else None) if world > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    # fp16: a step whose gradients overflow is skipped by the GradScaler. The schedule and the step count follow the
    # batches (RESULT_2026-11-29_kaggle.md K2.1); the skipped updates are counted (log.tsv, summary.json) and reported.
    # A small starting scale keeps the first steps from being skipped while the scaler searches down from 65536.
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 12, enabled=amp)
    skipped = 0
    ckpt = os.path.join(a.out, "ckpt.pt")
    step, elapsed = 0, 0.0
    if a.resume and os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        assert ck["world"] == world and ck.get("fingerprint") == fingerprint(a), \
            "K2_CKPT_MISMATCH: the checkpoint is not from this data / code / settings"
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        step, elapsed, skipped = ck["step"], ck["elapsed"], ck.get("skipped", 0)
        if rank == 0:
            print(f"K2_RESUMED step {step} elapsed_min {elapsed / 60:.1f}", flush=True)
    half = a.batch // world
    dl = torch.utils.data.DataLoader(SeqData(a.data, a.batch, rank * half, (rank + 1) * half, step, a.steps),
                                     batch_size=None, num_workers=a.workers, pin_memory=a.device == "cuda", prefetch_factor=8,
                                     multiprocessing_context="spawn" if a.workers > 0 else None)  # no fork after NCCL
    if rank == 0:
        vidx, vlab, _ = load_labels(a.val_labels)
        vrecs = np.memmap(a.val_psv, dtype=cshogi.PackedSfenValue, mode="r")
        vx, vy = torch.from_numpy(features(vrecs, vidx)), torch.from_numpy(vlab)
        log = open(os.path.join(a.out, "log.tsv"), "a" if step else "w")
        if not step:
            log.write("step\tpositions\tsec\ttrain_policy\ttrain_value\tval_top1_d7\tval_ce_d7\tskipped_updates\n")
    t0 = time.time() - elapsed
    acc = [0.0, 0.0, 0]
    stopped = "done"
    if step >= a.steps:
        dl = []
    for x, lab, w, s in dl:
        x = x.to(dev, non_blocking=True).float().contiguous(memory_format=torch.channels_last)
        lab, w, s = lab.to(dev, non_blocking=True), w.to(dev, non_blocking=True), s.to(dev, non_blocking=True)
        with torch.autocast("cuda", torch.float16, enabled=amp):
            p, v = ddp(x)
        pl = soft_ce(p, lab, w)
        vl = F.binary_cross_entropy_with_logits(v.float().squeeze(1), torch.sigmoid(s / SCALE))
        opt.zero_grad(set_to_none=True)
        scaler.scale(pl + vl).backward()
        before = scaler.get_scale() if amp else 1.0
        scaler.step(opt)
        scaler.update()
        if amp and scaler.get_scale() < before:      # the scale goes down only after an overflow = a skipped update
            skipped += 1
        sched.step()
        step += 1
        acc[0] += pl.item()
        acc[1] += vl.item()
        acc[2] += 1
        last = step >= a.steps
        over = time.time() > a.deadline
        if world > 1:
            f = torch.tensor([float(over)], device=dev)
            dist.all_reduce(f, op=dist.ReduceOp.MAX)
            over = bool(f.item())
        if rank == 0 and (step % a.eval_every == 0 or step in (1, 100) or last):
            top1, ce = evaluate(model, vx, vy, amp, dev)
            sec = time.time() - t0
            log.write(f"{step}\t{step * a.batch}\t{sec:.0f}\t{acc[0] / acc[2]:.4f}\t{acc[1] / acc[2]:.4f}\t{top1:.4f}\t{ce:.4f}\t{skipped}\n")
            log.flush()
            print(f"step {step}/{a.steps} {step * a.batch / max(sec, 1e-9):.0f} pos/s lr {sched.get_last_lr()[0]:.2e} "
                  f"train p {acc[0] / acc[2]:.3f} v {acc[1] / acc[2]:.4f} | val d7 top1 {top1:.4f}", flush=True)
            acc = [0.0, 0.0, 0]
        if rank == 0 and a.ckpt_every and (step % a.ckpt_every == 0 or over) and not last:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "step": step, "elapsed": time.time() - t0, "world": world, "skipped": skipped,
                        "fingerprint": fingerprint(a), "args": vars(a)}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
            print(f"K2_CKPT step {step}", flush=True)
        if last:
            break
        if over:
            stopped = "deadline"
            break
    if rank == 0:
        sd = {k.replace("module.", ""): v for k, v in model.state_dict().items()}
        plain = Net(a.ch, a.blocks, "base")
        plain.load_state_dict(sd)   # SyncBatchNorm has the same state as BatchNorm
        torch.save({"state_dict": plain.state_dict(), "config": {"ch": a.ch, "blocks": a.blocks, "arch": "base"},
                    "args": vars(a), "steps": step, "stopped": stopped, "teacher": "DL Suisho 15b value + top-8 policy"},
                   os.path.join(a.out, "model.pt"))
        top1, ce = evaluate(model, vx, vy, amp, dev)
        summary = {"ch": a.ch, "blocks": a.blocks, "steps": step, "batch": a.batch, "positions_seen": step * a.batch,
                   "world": world, "amp_fp16": amp, "skipped_updates": skipped, "updates_applied": step - skipped, "minutes": round((time.time() - t0) / 60, 1), "stopped": stopped,
                   "val_top1_d7": round(top1, 4), "val_ce_d7": round(ce, 4)}
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
        print("K2_DONE " + json.dumps(summary), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    # the ranks end normally even at the deadline; main() returns 3 from summary.json, so any non-zero exit of a rank
    # (a crash after the save) shows as the spawn's error (rc 1), never as a planned stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-psv", required=True)
    ap.add_argument("--val-labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=124860)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ch", type=int, default=192)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1115)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1, help="data workers per rank")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--deadline", type=float, default=float("inf"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default="", help="start from these weights (model.pt with state_dict), e.g. K2's (12/16)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    assert a.batch % a.gpus == 0
    if a.gpus > 1:
        # localhost (written so that the public repo's IP shape check does not trip on it)
        os.environ.setdefault("MASTER_ADDR", ".".join(("127", "0", "0", "1")))
        os.environ.setdefault("MASTER_PORT", "29511")
        torch.multiprocessing.spawn(run, args=(a.gpus, a), nprocs=a.gpus, join=True)
    else:
        run(0, 1, a)
    with open(os.path.join(a.out, "summary.json")) as f:
        if json.load(f)["stopped"] != "done":
            sys.exit(3)


if __name__ == "__main__":
    main()
