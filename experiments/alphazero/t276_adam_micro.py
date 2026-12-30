"""Task 276 (measurement only): how close is the fused Adam kernel to the memory-bandwidth floor?
Builds one real batch's occurrence lists (trainer/ft_fused.py), then times kernel variants on them:
  full   = the trainer's kernel;  nosum = m, v, p traffic only (g = 0);  sumonly = the dL/dacc sums only;
  copy   = read 3 rows, write 3 rows without arithmetic;  half = m and v stored as float16 (speed only).
  source scripts/env.sh; taskset -c 12-15 "$VENV_PY" -B experiments/alphazero/t276_adam_micro.py
"""
from __future__ import annotations

import contextlib
import os
import sys
import time

import torch
import triton
import triton.language as tl
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from trainer import ft_fused, mirror, psv_stream  # noqa: E402
from trainer.binbo_to_yane import build_collapse_map  # noqa: E402
from trainer.chunked_cache import chunk_targets  # noqa: E402
from trainer.lazy_adam import LazyFTAdam  # noqa: E402
from trainer.nnue import QATSharedNNUE  # noqa: E402
from trainer.train_nnue import run_batches  # noqa: E402

DATA = os.path.expanduser(os.environ.get("DATA_ROOT", "~/binbo-shogi-data"))


@triton.jit
def variant(m_ptr, v_ptr, p_ptr, d_ptr, rows_ptr, starts_ptr, bag_ptr, krow_ptr, D: tl.constexpr, SUM: tl.constexpr,
            UPD: tl.constexpr, ARITH: tl.constexpr):
    k = tl.program_id(0)
    cols = tl.arange(0, D)
    r0 = tl.load(krow_ptr + k)
    r1 = tl.load(krow_ptr + k + 1)
    for i in range(r0, r1):
        row = tl.load(rows_ptr + i)
        g = tl.zeros([D], dtype=tl.float32)
        if SUM:
            s = tl.load(starts_ptr + i)
            e = tl.load(starts_ptr + i + 1)
            for j in range(s, e):
                g += tl.load(d_ptr + tl.load(bag_ptr + j) * D + cols)
        off = row * D + cols
        if UPD:
            m = tl.load(m_ptr + off)
            v = tl.load(v_ptr + off)
            p = tl.load(p_ptr + off)
            if ARITH:
                m = m + 0.1 * (g - m)
                v = v * 0.999 + 0.001 * (g * g)
                p = p - 1e-5 * tl.div_rn(m, tl.sqrt_rn(v) * 1.5 + 1e-8)
            else:
                m = m + g
            tl.store(m_ptr + off, m)
            tl.store(v_ptr + off, v)
            tl.store(p_ptr + off, p)
        else:
            tl.store(p_ptr + off, g)


@triton.jit
def half_state(m_ptr, v_ptr, p_ptr, d_ptr, rows_ptr, starts_ptr, bag_ptr, krow_ptr, D: tl.constexpr):
    k = tl.program_id(0)
    cols = tl.arange(0, D)
    r0 = tl.load(krow_ptr + k)
    r1 = tl.load(krow_ptr + k + 1)
    for i in range(r0, r1):
        row = tl.load(rows_ptr + i)
        s = tl.load(starts_ptr + i)
        e = tl.load(starts_ptr + i + 1)
        g = tl.zeros([D], dtype=tl.float32)
        for j in range(s, e):
            g += tl.load(d_ptr + tl.load(bag_ptr + j) * D + cols)
        off = row * D + cols
        m = tl.load(m_ptr + off).to(tl.float32)
        v = tl.load(v_ptr + off).to(tl.float32)
        p = tl.load(p_ptr + off)
        m = m + 0.1 * (g - m)
        v = v * 0.999 + 0.001 * (g * g)
        p = p - 1e-5 * tl.div_rn(m, tl.sqrt_rn(v) * 1.5 + 1e-8)
        tl.store(m_ptr + off, m.to(tl.float16))
        tl.store(v_ptr + off, v.to(tl.float16))
        tl.store(p_ptr + off, p)


def main():
    dev = "cuda"
    torch.manual_seed(276)
    spec = f"{DATA}/public/suisho5_chunks/suisho5_c000.bin:0:200000"
    args = type("A", (), dict(objective="wdl", wdl_lambda=1.0, scale_cp=600.0, clamp_cp=2000.0, wdl_weight=0.0,
                              cp_result_lambda=1.0, wdl_known_only=False))()
    with contextlib.closing(psv_stream.Stream(spec, 4)) as stream:
        stream.prepare(0)
        indices = stream[0].resident(dev)
        target = chunk_targets(stream[0], args)[0].to(dev)
        perm = torch.from_numpy(mirror.build_mirror_perm_shared()).long().to(dev)
        model = QATSharedNNUE(feature_dim=512, hidden_dim=8, hidden_dim2=96, fake_quant=True,
                              tie_collapse_map=build_collapse_map(), factorize=True, sparse_ft=True,
                              lazy_ft_adam=True).to(dev)
        opt = LazyFTAdam(model, lr=6e-5, fused_ft=True)
        model.fused_ft = True
        order = torch.randperm(200000, generator=torch.Generator().manual_seed(276))[:1024 * 3]
        run_batches(model, indices, target, 1024, indices.shape[1], order, train=True, objective="wdl",
                    criterion=nn.MSELoss(), scale_cp=600.0, optimizer=opt, mirror_perm=perm,
                    gen=torch.Generator().manual_seed(276), device=dev, shared=True, async_loss=True)
    st = model._ft_stash
    n = int(st["krow"][-1])
    print(f"T276_MICRO touched_rows={n} slots={st['total']}")
    ft = model.feature_transform.weight.detach().clone()
    m, v = torch.rand_like(ft) * 1e-4, torch.rand_like(ft) * 1e-8
    mh, vh = m.half(), v.half()
    d = torch.randn(2048, 512, device=dev) * 1e-4
    K = ft_fused.K
    cases = {
        "full": lambda w: variant[(K + 1,)](m, v, ft, d, st["rows"], st["starts"], st["bag"], st["krow"], D=512, SUM=True, UPD=True, ARITH=True, num_warps=w),
        "nosum": lambda w: variant[(K + 1,)](m, v, ft, d, st["rows"], st["starts"], st["bag"], st["krow"], D=512, SUM=False, UPD=True, ARITH=True, num_warps=w),
        "copy": lambda w: variant[(K + 1,)](m, v, ft, d, st["rows"], st["starts"], st["bag"], st["krow"], D=512, SUM=False, UPD=True, ARITH=False, num_warps=w),
        "sumonly": lambda w: variant[(K + 1,)](m, v, ft, d, st["rows"], st["starts"], st["bag"], st["krow"], D=512, SUM=True, UPD=False, ARITH=False, num_warps=w),
        "half": lambda w: half_state[(K + 1,)](mh, vh, ft, d, st["rows"], st["starts"], st["bag"], st["krow"], D=512, num_warps=w),
    }
    for name, fn in cases.items():
        for w in (1, 4):
            fn(w)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(300):
                fn(w)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / 300 * 1e3
            print(f"T276_MICRO {name:8s} warps={w} ms={ms:.3f} GBps_mvp={n * 512 * 4 * 6 / ms / 1e6:.0f}")


if __name__ == "__main__":
    main()
