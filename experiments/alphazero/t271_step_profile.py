"""Task 271 (measurement only): where does one update of the adopted base recipe (HalfKP 512x2-8-96, batch 1024,
lazy Adam, QAT + tie + factorizer + mirror) spend its GPU time? Drives the real trainer.run_batches the way
trainer/bench_lazy_adam.py does, times 1,000 updates, then prints the torch.profiler table of the top CUDA ops.
Nothing is saved. --amp / --fused are speed-only trials (not adopted); --kernels 1|2 turns on the trainer's
bit-identical GPU kernels (trainer/lazy_adam.py, trainer/ft_kernels.py).

  source scripts/env.sh; taskset -c 12-15 "$VENV_PY" -B experiments/alphazero/t271_step_profile.py
"""
from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import time

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from trainer import mirror, psv_stream  # noqa: E402
from trainer.binbo_to_yane import build_collapse_map  # noqa: E402
from trainer.chunked_cache import chunk_targets  # noqa: E402
from trainer.lazy_adam import LazyFTAdam  # noqa: E402
from trainer.nnue import QATSharedNNUE  # noqa: E402
from trainer.train_nnue import run_batches  # noqa: E402

DATA = os.path.expanduser(os.environ.get("DATA_ROOT", "~/binbo-shogi-data"))


@torch.compile
def _adam_rows(m, v, p, g, b1, b2, c2, eps, step_size):
    m = m + (g - m) * (1 - b1)
    v = v * b2 + g * g * (1 - b2)
    return m, v, p - step_size * m / (v.sqrt() / c2 + eps)


class FusedLazy(LazyFTAdam):
    """Same update as LazyFTAdam.step with the arithmetic between the row gathers and the row writes in one kernel."""

    @torch.no_grad()
    def step(self, closure=None):
        grad, self.ft.grad = self.ft.grad, None
        torch.optim.Adam.step(self)
        st = self.lazy_state
        st["step"] += 1
        if "exp_avg" not in st:
            st["exp_avg"], st["exp_avg_sq"] = torch.zeros_like(self.ft), torch.zeros_like(self.ft)
        rows, g = grad._indices()[0], grad._values()
        grp = self.param_groups[0]
        b1, b2 = grp["betas"]
        m, v, p = _adam_rows(st["exp_avg"].index_select(0, rows), st["exp_avg_sq"].index_select(0, rows),
                             self.ft.index_select(0, rows), g, b1, b2,
                             torch.tensor(math.sqrt(1 - b2 ** st["step"]), device=g.device), grp["eps"],
                             torch.tensor(grp["lr"] / (1 - b1 ** st["step"]), device=g.device))
        st["exp_avg"].index_copy_(0, rows, m)
        st["exp_avg_sq"].index_copy_(0, rows, v)
        self.ft.index_copy_(0, rows, p)
        self.ft.grad = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psv", default=f"{DATA}/public/suisho5_chunks/suisho5_c000.bin:0:2000000")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--profile-steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--feature-dim", type=int, default=512)
    ap.add_argument("--amp", action="store_true", help="run the timed updates under torch.autocast (speed only)")
    ap.add_argument("--fused", action="store_true",
                    help="lazy Adam with its element-wise part compiled into one kernel (speed only, not bit-identical)")
    ap.add_argument("--kernels", type=int, choices=(0, 1, 2, 3, 4, 5), default=0,
                    help="the trainer's --lazy-ft-kernel parts: 1 = the lazy Adam row kernel, 2 = also the table kernel; "
                         "3 = Task 276's fused FT path (backward + Adam in one kernel, not bit-identical)")
    ap.add_argument("--dump", help="save the model's state and the lazy moments here after the timed updates (and skip the profiler)")
    ap.add_argument("--no-profile", action="store_true")
    args = ap.parse_args()
    args.objective, args.wdl_lambda, args.scale_cp, args.clamp_cp = "wdl", 1.0, 600.0, 2000.0
    args.wdl_weight, args.cp_result_lambda, args.wdl_known_only = 0.0, 1.0, False
    dev = "cuda"
    torch.set_num_threads(4)
    torch.manual_seed(271)
    _, lo, hi = psv_stream.parse_range(args.psv)
    need = (args.warmup + args.steps + args.profile_steps) * args.batch_size
    with contextlib.closing(psv_stream.Stream(args.psv, 4)) as stream:
        stream.prepare(0)
        indices = stream[0].resident(dev)
        target = chunk_targets(stream[0], args)[0].to(dev)
        perm = torch.from_numpy(mirror.build_mirror_perm_shared()).long().to(dev)
        order = torch.randperm(hi - lo, generator=torch.Generator().manual_seed(271))[:need]
        model = QATSharedNNUE(feature_dim=args.feature_dim, hidden_dim=8, hidden_dim2=96, fake_quant=True,
                              tie_collapse_map=build_collapse_map(), factorize=True, sparse_ft=True,
                              lazy_ft_adam=True).to(dev)
        kw = {"fused_ft": True, "half_state": args.kernels == 5} if args.kernels >= 3 else {"row_kernel": True} if args.kernels else {}
        opt = (FusedLazy if args.fused else LazyFTAdam)(model, lr=6e-5, **kw)
        model.table_kernel = args.kernels == 2
        model.fused_ft = args.kernels >= 3
        model.fused_head = args.kernels >= 4     # also the later layers without autograd (5: and float16 moments)
        gen = torch.Generator().manual_seed(271)
        crit = nn.MSELoss()

        def run(rows):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                return run_batches(model, indices, target, args.batch_size, indices.shape[1], rows, train=True,
                                   objective="wdl", criterion=crit, scale_cp=600.0, optimizer=opt, mirror_perm=perm,
                                   gen=gen, device=dev, shared=True, async_loss=True)[0]

        b = args.batch_size
        run(order[:args.warmup * b])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss = run(order[args.warmup * b:(args.warmup + args.steps) * b])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"T271_STEP amp={int(args.amp)} fused={int(args.fused)} kernels={args.kernels} fd={args.feature_dim} ms_per_step={dt / args.steps * 1e3:.3f} "
              f"updates_per_s={args.steps / dt:.1f} mean_loss={loss:.6f}", flush=True)
        if args.dump:
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            state.update({f"lazy_{k}": v.cpu() for k, v in opt.lazy_state.items() if torch.is_tensor(v)})
            torch.save(state, args.dump)
        if args.dump or args.no_profile:
            return
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            run(order[(args.warmup + args.steps) * b:])
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=60, max_name_column_width=70))


if __name__ == "__main__":
    main()
