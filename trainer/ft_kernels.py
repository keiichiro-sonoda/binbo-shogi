"""Task 271: the touched-row FT table of QATSharedNNUE._touched_features as ONE Triton kernel (CUDA only).

The tensor-op path gathers the batch's unique rows, adds the factorizer rows, fake-quantizes, and appends a zero
row: about ten passes over a [rows, width] table, and the same again on the way back. This module does the forward
in one pass and hands the gradients back in the same form (a unique-row sparse gradient for the FT weight, the
dense embedding gradient for the factorizer), with the SAME BITS as the tensor-op path:
  - products that torch computes as their own op are kept apart from the following sum (`apart` is the identity on
    every value and stops the compiler's FMA contraction);
  - torch.round (half to even) is (x + 1.5 * 2**23) - 1.5 * 2**23, exact for |x| < 2**22; larger |x| is passed
    through, and the clamp to +/-lim that follows gives the same result either way;
  - division by the scale is a multiply by the reciprocal taken in double precision, as torch does for scalars.
A NaN or infinite weight gives NaN on both paths (the NaN's own bits are not compared). Checked by trainer/test_ft_kernels.py and on real training (reports/task271_train_speed.md).
"""
from __future__ import annotations

import torch

try:
    from . import kp
except ImportError:
    import kp

_TABLE_KERNEL = None


def _table_kernel():
    global _TABLE_KERNEL
    if _TABLE_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def apart(x):
            return tl.where(tl.abs(x) < 3.0e38, tl.maximum(x, -3.0e38), x)

        @triton.jit
        def table_rows(w_ptr, f_ptr, rows_ptr, out_ptr, K, VIEW, scale, inv_scale, lim, D: tl.constexpr):
            i = tl.program_id(0)
            row = tl.load(rows_ptr + i)
            cols = tl.arange(0, D)
            w = tl.load(w_ptr + row * D + cols)
            f = tl.load(f_ptr + (row % K) * D + cols)
            t = w + f * (row < VIEW).to(tl.float32)                 # w + factor * mask (mask is 0 or 1: exact)
            x = apart(t * scale)                                    # t * scale, kept apart from the sum below
            r = apart(x + 12582912.0) - 12582912.0                  # torch.round for |x| < 2**22
            r = tl.where(tl.abs(x) < 4194304.0, r, x)
            c = tl.minimum(tl.maximum(r, -lim), lim)                # torch.clamp(., -lim, lim)
            q = apart(c * inv_scale)                                # / scale, kept apart from the difference below
            tl.store(out_ptr + i * D + cols, t + (q - t))           # t + (q - t).detach()

        _TABLE_KERNEL = table_rows
    return _TABLE_KERNEL


class TouchedTable(torch.autograd.Function):
    """[rows + 1, width]: fake-quantized (weight[rows] + factor[rows % K] * (rows < VIEW)), then one zero row.

    `rows` must be unique (torch.unique's output). Gradients: the FT weight gets the unique-row sparse COO gradient
    that F.embedding(sparse=True) gives; the factorizer gets F.embedding's dense gradient (the same aten op)."""

    @staticmethod
    def forward(ctx, weight, factor, rows, scale, lim):
        n, width = rows.numel(), weight.shape[1]
        if not (weight.is_cuda and weight.dtype == torch.float32 and factor.dtype == torch.float32
                and weight.is_contiguous() and factor.is_contiguous() and factor.shape[1] == width
                and factor.shape[0] == kp.FEATURES_PER_KING and rows.dtype == torch.int64
                and width & (width - 1) == 0):
            raise RuntimeError("the FT table kernel needs contiguous float32 CUDA tables of power-of-two width")
        out = torch.empty((n + 1, width), device=weight.device, dtype=weight.dtype)
        if n:
            _table_kernel()[(n,)](weight, factor, rows.contiguous(), out, kp.FEATURES_PER_KING, kp.VIEW_DIM,
                                  float(scale), 1.0 / scale, float(lim), D=width)
        out[n].zero_()
        ctx.rows, ctx.weight_shape, ctx.factor_rows = rows, weight.shape, factor.shape[0]
        return out

    @staticmethod
    def backward(ctx, grad):
        rows = ctx.rows
        grad = grad[:rows.numel()]
        grad_weight = torch.sparse_coo_tensor(rows.unsqueeze(0), grad, ctx.weight_shape, check_invariants=False)
        grad_factor = torch.ops.aten.embedding_dense_backward(
            grad * (rows < kp.VIEW_DIM).unsqueeze(1), rows.remainder(kp.FEATURES_PER_KING), ctx.factor_rows, -1, False)
        return grad_weight, grad_factor, None, None, None
