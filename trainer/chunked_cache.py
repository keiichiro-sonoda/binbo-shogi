"""Sequential resident manifests for one uninterrupted optimizer/RNG stream.

Chunks run in CLI order every epoch. Each uses the legacy manifest shuffle,
including its initial full-row randperm when a keep mask is present. Checkpoints
store only cursors, losses and RNG states, never the shuffled row vector.
"""
from __future__ import annotations

import os
import random
import time

import numpy as np
import torch

try:
    from .nnue import eval_to_winrate
except ImportError:
    from nnue import eval_to_winrate


def rng_state(device):
    return dict(torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if device == 'cuda' else [],
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def chunk_targets(manifest, args):
    """Same raw-label/result transforms as train_nnue's manifest path (CPU)."""
    evals = torch.from_numpy(manifest.vector('labels'))
    need_result = (args.wdl_weight > 0 or
                   (args.objective == 'wdl' and args.wdl_lambda < 1) or
                   (args.objective == 'cp' and args.cp_result_lambda < 1))
    result = torch.from_numpy((manifest.vector('wdl') + 1.0) / 2.0) if need_result else None
    if args.objective == 'cp':
        target = evals.clamp(-args.clamp_cp, args.clamp_cp)
        if args.cp_result_lambda < 1:
            known = result != 0.5
            mixed = (args.cp_result_lambda * eval_to_winrate(evals, args.scale_cp) +
                     (1.0 - args.cp_result_lambda) * result)
            mixed_cp = args.scale_cp * torch.logit(mixed.clamp(1e-6, 1 - 1e-6))
            target[known] = mixed_cp[known].clamp(-args.clamp_cp, args.clamp_cp)
    elif args.objective == 'wdl':
        lam = args.wdl_lambda
        target = lam * eval_to_winrate(evals, args.scale_cp)
        if lam < 1:
            if args.wdl_known_only:
                mix = (1.0 - lam) * (result != 0.5).float()
                target = (1.0 - mix) * eval_to_winrate(evals, args.scale_cp) + mix * result
            else:
                target = target + (1.0 - lam) * result
    else:
        target = eval_to_winrate(evals, args.scale_cp)
    return target, result


def _stage_chunk(manifests, index, args, device, release):
    """Task 276 (--chunk-ahead): what train_epoch does to bring one PSV chunk onto the device (wait for its decode,
    make it resident, build the targets and the row mask, release the decoded files and start the next decode),
    run on a helper thread while the previous chunk trains. No random numbers are drawn here."""
    manifest = manifests[index]
    manifests.prepare(index)
    indices = manifest.resident(device)
    target, result = chunk_targets(manifest, args)
    target = target.to(device)
    wdl = result.to(device) if result is not None else None
    mask = manifest.vector('mask')
    keep = torch.from_numpy(np.flatnonzero(mask).astype(np.int64)) if not mask.all() else None
    if not mask.any():
        raise ValueError(f'chunk {index}: empty training mask')
    manifests.release(index, **release)
    return indices, target, wdl, keep


def train_epoch(manifests, *, args, epoch, model, optimizer, generator, device,
                criterion, mirror_perm, run_batches, checkpoint, paused,
                updates, resume=None, before_update=None, validate=None, val_every=0):
    """Train one epoch, releasing every resident chunk before loading the next.

    checkpoint(state, updates) uses train_nnue's atomic checkpoint writer. A state
    at chunk_index == len(manifests), or at the update cap, resumes validation
    without making an extra optimizer update.
    """
    saved = resume or {}
    completed = list(saved.get('completed', []))
    first = saved.get('chunk_index', 0)
    prior_secs = saved.get('epoch_secs', 0.0)
    started = time.time()
    last_ckpt = time.time()
    partial = saved.get('partial', False)

    def progress(index, cursor=0, order_state=None, loss=0.0):
        return dict(chunk_index=index, cursor=cursor, epoch_generator=order_state,
                    loss_so_far=float(loss), completed=list(completed), partial=partial,
                    epoch_secs=prior_secs + time.time() - started)

    for index in range(first, len(manifests)):
        if args.max_steps is not None and updates >= args.max_steps:
            break
        manifest = manifests[index]
        t_chunk = [time.time()]     # Task 276: where a chunk's wall time goes (CHUNK_TIMING)
        # No old indices/targets/order remain in this frame at the next load.
        if device == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        chunk_ahead = getattr(args, 'chunk_ahead', False) and hasattr(manifests, 'release')
        cursor_before_load = saved.get('cursor', 0) if index == first else 0
        if hasattr(manifests, 'release'):
            remaining_updates = (manifest.rows-cursor_before_load + args.batch_size-1)//args.batch_size
            ahead = args.max_steps is None or updates + remaining_updates < args.max_steps
        staged = getattr(manifests, 'staged', None) if chunk_ahead else None
        if staged is not None:
            # Task 276: the helper thread brought this chunk in while the previous one trained
            manifests.staged = None
            if staged[0] != (epoch, index) or cursor_before_load:
                raise RuntimeError(f'chunk-ahead staged {staged[0]}, training wants {(epoch, index)}')
            indices, target, wdl, keep = staged[1].result()
            t_chunk += [time.time(), time.time()]
        else:
            if hasattr(manifests, 'prepare'):
                manifests.prepare(index)
            t_chunk.append(time.time())
            indices = manifest.resident(device)
            t_chunk.append(time.time())
            target, result = chunk_targets(manifest, args)
            target = target.to(device)
            wdl = result.to(device) if result is not None else None
            mask = manifest.vector('mask')
            keep = torch.from_numpy(np.flatnonzero(mask).astype(np.int64)) if not mask.all() else None
            if not mask.any():
                raise ValueError(f'chunk {index}: empty training mask')
            if hasattr(manifests, 'release'):
                # 10/26: also decode the next epoch's first chunk while the last one trains (the GPU waited ~1 min per epoch)
                manifests.release(index, ahead=ahead, wrap=epoch < args.epochs)
            result = mask = None
        if chunk_ahead and ahead:
            # the next chunk this run will train (the next epoch's first one after the last); `ahead` says this
            # chunk ends below the update cap, so the next one is reached. Its own release decodes one further
            # ahead under the same two rules as above, with the update count this chunk will leave.
            nxt = (epoch, index + 1) if index + 1 < len(manifests) else (epoch + 1, 0) if epoch < args.epochs else None
            if nxt is not None:
                after = updates + remaining_updates
                nxt_updates = (manifests[nxt[1]].rows + args.batch_size-1)//args.batch_size
                release = dict(ahead=args.max_steps is None or after + nxt_updates < args.max_steps,
                               wrap=nxt[0] < args.epochs)
                if getattr(manifests, 'stage_pool', None) is None:
                    from concurrent.futures import ThreadPoolExecutor
                    manifests.stage_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='chunk-ahead')
                manifests.staged = (nxt, manifests.stage_pool.submit(_stage_chunk, manifests, nxt[1], args, device, release))

        def order_for_chunk():
            order = torch.randperm(manifest.rows, generator=generator)
            if keep is not None:
                order = keep[torch.randperm(len(keep), generator=generator)]
            return order

        if index == first and saved.get('cursor', 0) > 0:
            current_gen = generator.get_state()
            order_state = saved['epoch_generator']
            generator.set_state(order_state)
            order = order_for_chunk()
            generator.set_state(current_gen)
            cursor, loss_so_far = saved['cursor'], saved['loss_so_far']
        else:
            order_state = generator.get_state()
            order = order_for_chunk()
            cursor, loss_so_far = 0, 0.0
        end = (min(len(order), cursor + (args.max_steps - updates) * args.batch_size)
               if args.max_steps is not None else len(order))
        t_chunk.append(time.time())

        def on_batch(next_start, loss):
            nonlocal updates, last_ckpt
            updates += 1
            stop = args.stop_file is not None and os.path.exists(args.stop_file)
            due = args.checkpoint_minutes > 0 and time.time() - last_ckpt >= 60 * args.checkpoint_minutes
            if (stop or due) and next_start < end:
                checkpoint(progress(index, next_start, order_state, loss), updates)
                last_ckpt = time.time()
                print(f'checkpoint epoch={epoch} chunk={index + 1} cursor={next_start}/{len(order)}', flush=True)
                if stop:
                    raise paused()

        loss, _ = run_batches(
            model, indices, target, args.batch_size, 77, order, train=True,
            objective=args.objective, criterion=criterion, scale_cp=args.scale_cp,
            optimizer=optimizer, mirror_perm=mirror_perm, gen=generator, device=device,
            canonical=args.canonical, shared=True, wdl_target=wdl, wdl_weight=args.wdl_weight,
            start_at=cursor, loss_so_far=loss_so_far, on_batch=on_batch,
            async_loss=args.async_loss, end_at=end, before_update=before_update)
        entry = dict(chunk=index, rows=end, train_loss=loss)
        if device == 'cuda':
            torch.cuda.synchronize()
            t_chunk.append(time.time())
            entry.update(peak_allocated=torch.cuda.max_memory_allocated(),
                         peak_reserved=torch.cuda.max_memory_reserved())
            print(f'CUDA_CHUNK epoch={epoch} chunk={index + 1} '
                  f'allocated={entry["peak_allocated"]} reserved={entry["peak_reserved"]}', flush=True)
        print(f'epoch={epoch} chunk={index + 1}/{len(manifests)} rows={end} train_loss={loss:.8g}', flush=True)
        chunks_seen = (epoch-1)*len(manifests) + index+1
        if validate is not None and chunks_seen % val_every == 0:
            entry['validation'] = validate(index, updates)
        completed.append(entry)
        partial = end < len(order) or index + 1 < len(manifests)
        del indices, target, wdl, order, keep
        if device == 'cuda':
            torch.cuda.empty_cache()
        # Always publish a chunk boundary when checkpointing is enabled, even if
        # the interval has not elapsed. Epoch-end validation/scheduler have not run yet.
        t_chunk.append(time.time())
        # Task 276 (--checkpoint-on-timer): the state is ~1.1 GB at width 512 and took 10-15 s per chunk (a quarter
        # of the fused path's wall time). Then only the timer (on_batch, every --checkpoint-minutes), a stop
        # request and the epoch's last chunk write it; a resume replays from the last timed state.
        stop_now = bool(args.stop_file) and os.path.exists(args.stop_file)
        on_timer = getattr(args, 'checkpoint_on_timer', False) and args.checkpoint_minutes > 0
        if (args.checkpoint_minutes > 0 or args.resume or args.stop_file) and \
                (not on_timer or stop_now or index + 1 == len(manifests)):
            checkpoint(progress(index + 1), updates)
            last_ckpt = time.time()
        if len(t_chunk) == 6:
            print('CHUNK_TIMING epoch=%d chunk=%d prepare=%.2f resident=%.2f targets_order=%.2f train=%.2f '
                  'validate_free=%.2f checkpoint=%.2f' % (epoch, index + 1, *(b - a for a, b in zip(
                      t_chunk, t_chunk[1:] + [time.time()]))), flush=True)
        if args.stop_file and os.path.exists(args.stop_file):
            raise paused()

    rows = sum(c['rows'] for c in completed)
    loss = sum(c['train_loss'] * c['rows'] for c in completed) / rows
    return loss, prior_secs + time.time() - started, completed, partial, updates
