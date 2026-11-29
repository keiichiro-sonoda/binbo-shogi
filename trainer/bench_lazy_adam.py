#!/usr/bin/env python3
"""Task 199: matched --fast dense/lazy throughput and training-loss windows.

Run from the repository root (GPU use is explicit, default device=cuda):
  source scripts/env.sh
  "$VENV_PY" -m trainer.bench_lazy_adam --psv /path/data.bin:0:2000000 --steps 200

PSV decode, transfer, initialization, and warmup are outside the timer. Both arms
start from identical weights and see identical shuffled rows and mirror draws.
Uses the real trainer.run_batches, QAT + tie + factorizer + mirror + async loss.
No per-step host loss reads; loss windows are copied to CPU only after timing.
CPU mode and smaller dimensions are available for testing this script itself.
"""
from __future__ import annotations

import argparse
import contextlib
import math
from pathlib import Path
import sys
import time

import torch
from torch import nn

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trainer import mirror, psv_stream
from trainer.binbo_to_yane import build_collapse_map
from trainer.chunked_cache import chunk_targets
from trainer.lazy_adam import LazyFTAdam
from trainer.nnue import QATSharedNNUE
from trainer.train_nnue import run_batches


def measure(args, indices, target, permutation, order, lazy):
    torch.manual_seed(args.seed)
    model = QATSharedNNUE(feature_dim=args.feature_dim, hidden_dim=args.hidden_dim,
                          fake_quant=True, tie_collapse_map=build_collapse_map(),
                          factorize=True, sparse_ft=True, lazy_ft_adam=lazy).to(args.device)
    if args.init_weights:
        model.load_state_dict(torch.load(args.init_weights, map_location=args.device, weights_only=True))
    optimizer = (LazyFTAdam(model, lr=args.lr) if lazy else
                 torch.optim.Adam(model.parameters(), lr=args.lr, fused=True))
    generator = torch.Generator().manual_seed(args.seed)
    criterion = nn.MSELoss()

    def run(selected, callback=None):
        return run_batches(model, indices, target, args.batch_size, indices.shape[1],
                           selected, train=True, objective=args.objective, criterion=criterion,
                           scale_cp=args.scale_cp, optimizer=optimizer, mirror_perm=permutation,
                           gen=generator, device=args.device, shared=True, async_loss=True,
                           on_batch=callback)[0]

    warm_rows = args.warmup * args.batch_size
    warm_loss = run(order[:warm_rows])
    samples = []
    interval = max(1, args.steps // 10)

    def sample(cursor, cumulative):
        step = cursor // args.batch_size
        if step == 1 or step % interval == 0 or step == args.steps:
            samples.append((step, cumulative.detach().clone()))

    if args.device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    mean_loss = run(order[warm_rows:], sample)
    if args.device == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    rate = args.steps * args.batch_size / elapsed
    totals = torch.stack([t for _, t in samples]).cpu().tolist()
    curve = []
    prev_step, prev_total = 0, 0.
    for (step, _), total in zip(samples, totals):
        value = (total - prev_total) / ((step - prev_step) * args.batch_size)
        curve.append(f'{prev_step+1}-{step}:{value:.8g}')
        prev_step, prev_total = step, total
    if not all(math.isfinite(v) for v in [warm_loss, mean_loss, *totals]):
        raise RuntimeError('nonfinite training loss')
    name = 'lazy' if lazy else 'dense'
    print(f'{name}: rows/s={rate:,.1f} ms/step={elapsed/args.steps*1000:.3f} '
          f'steps={args.steps} warmup_loss={warm_loss:.8g} mean_loss={mean_loss:.8g}', flush=True)
    print(f'{name}: loss windows (step range:mean) ' + ' '.join(curve), flush=True)
    if args.device == 'cuda':
        print(f'{name}: peak_allocated_MiB={torch.cuda.max_memory_allocated()/2**20:.1f}', flush=True)
    return rate, mean_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--psv', required=True, help='PSV path:lo:hi (e.g. path:0:2000000)')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=6e-5)
    parser.add_argument('--objective', choices=('cp', 'wdl'), default='wdl')
    parser.add_argument('--wdl-lambda', type=float, default=1.)
    parser.add_argument('--scale-cp', type=float, default=600.)
    parser.add_argument('--clamp-cp', type=float, default=2000.)
    parser.add_argument('--seed', type=int, default=199)
    parser.add_argument('--feature-dim', type=int, default=256)
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--init-weights', help='optional trained QAT + factorizer state_dict')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--threads', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--psv-threads', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--order', choices=('dense-first', 'lazy-first'), default='dense-first')
    args = parser.parse_args()
    if min(args.steps, args.warmup, args.batch_size, args.feature_dim, args.hidden_dim) < 1:
        parser.error('steps, warmup, batch-size and dimensions must be positive')
    if not 0 <= args.wdl_lambda <= 1:
        parser.error('--wdl-lambda must be in [0,1]')
    _, lo, hi = psv_stream.parse_range(args.psv)
    needed = (args.steps + args.warmup) * args.batch_size
    if hi - lo < needed:
        parser.error(f'PSV range must contain at least {needed} rows (warmup + timed steps)')
    torch.set_num_threads(args.threads)
    print(f'torch={torch.__version__} device={args.device} batch={args.batch_size} '
          f'QAT/tie/factorizer/mirror=on objective={args.objective} lr={args.lr:g}', flush=True)
    args.wdl_weight, args.cp_result_lambda, args.wdl_known_only = 0., 1., False
    with contextlib.closing(psv_stream.Stream(args.psv, args.psv_threads)) as stream:
        stream.prepare(0)
        indices = stream[0].resident(args.device)
        target, _ = chunk_targets(stream[0], args)
        target = target.to(args.device)
        permutation = torch.from_numpy(mirror.build_mirror_perm_shared()).long().to(args.device)
        order = torch.randperm(hi-lo, generator=torch.Generator().manual_seed(args.seed))[:needed]
        results = {}
        for lazy in ((False, True) if args.order == 'dense-first' else (True, False)):
            if args.device == 'cuda':
                torch.cuda.empty_cache()
            results[lazy] = measure(args, indices, target, permutation, order, lazy)
        print(f'lazy/dense speedup={results[True][0]/results[False][0]:.3f}x '
              f'mean_loss_delta={results[True][1]-results[False][1]:+.8g}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
