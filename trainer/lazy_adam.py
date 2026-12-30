"""Dense fused Adam plus row-lazy FT Adam, sharing one scheduled parameter group.

Only FT rows present in a unique-row COO gradient are read/written each step.
Moments have full-table storage (zeroed once), but no full-table step operations.
Bias correction uses the GLOBAL optimizer update count, not a row visit count,
as in SparseAdam. Unlike SparseAdam, epsilon is applied after bias correction
of sqrt(v), exactly as in dense Adam. Weight decay is deliberately unsupported.
"""
from __future__ import annotations

import math

import torch


_ROW_KERNEL = None


def _row_kernel():
    """Task 271: the row reads, the Adam arithmetic and the row writes of one lazy step as ONE Triton kernel.

    Bit-identical to the tensor-op path below on CUDA (trainer/test_lazy_adam_kernel.py, and real training):
      - the constants are the ones torch's own kernels use (division by a scalar is a multiply by the reciprocal
        taken in double precision);
      - torch's lerp_, addcmul_ and addcdiv_ kernels each end in an FMA; here those FMAs are written out;
      - the product and the sum of the denominator are two torch ops, so they are kept apart here: `apart` is the
        identity on every value (finite, infinite or NaN) and stops the compiler's FMA contraction;
      - sqrt and division are the correctly rounded ones (Triton's defaults are the approximate ones).
    lerp_ uses another formula when its weight is 0.5 or more; step() refuses such a beta1 for this kernel.
    addcmul_ uses another FMA when its value is exactly 1 in float32 (a tiny beta2); the kernel does the same."""
    global _ROW_KERNEL
    if _ROW_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def apart(x):
            return tl.where(tl.abs(x) < 3.0e38, tl.maximum(x, -3.0e38), x)

        @triton.jit
        def adam_rows(m_ptr, v_ptr, p_ptr, g_ptr, rows_ptr, w1, b2, w2, inv_c2, eps, neg_step, D: tl.constexpr,
                      W2_ONE: tl.constexpr):
            i = tl.program_id(0)
            off = tl.load(rows_ptr + i) * D + tl.arange(0, D)
            g = tl.load(g_ptr + i * D + tl.arange(0, D))
            m = tl.load(m_ptr + off)
            v = tl.load(v_ptr + off)
            p = tl.load(p_ptr + off)
            m = tl.fma(w1, g - m, m)                        # lerp_(g, 1 - beta1), weight < 0.5
            v = apart(v * b2)                               # mul_(beta2)
            if W2_ONE:                                      # addcmul_(g, g, value=1 - beta2): torch's kernel is
                v = tl.fma(g, g, v)                         #   fma(g, g, v) when the value is exactly 1 in float32
            else:
                v = tl.fma(w2, g * g, v)                    #   and fma(value, g * g, v) otherwise
            den = apart(tl.sqrt_rn(v) * inv_c2) + eps       # sqrt().div_(c2).add_(eps)
            p = tl.fma(neg_step, tl.div_rn(m, den), p)      # addcdiv_(m, den, value=-step_size)
            tl.store(m_ptr + off, m)
            tl.store(v_ptr + off, v)
            tl.store(p_ptr + off, p)

        _ROW_KERNEL = adam_rows
    return _ROW_KERNEL


class LazyFTAdam(torch.optim.Adam):
    """The FT parameter is excluded from the parent Adam's dense parameter list.

    LR/betas/eps come from that same dense group on every update, so both epoch
    and update schedulers work without a second scheduler. state_dict includes
    lazy moments and a Python step count; no CUDA scalar is read on the host.

    Contract: one _touched_features forward/backward per zero_grad/step, as in
    train_nnue.run_batches. Its torch.unique guarantees unique sorted grad rows.
    F.embedding(sparse=True) does not mark that COO coalesced; use its indices
    and values directly to avoid a redundant coalesce and CUDA synchronization.
    Gradient accumulation across forwards is not supported.
    """

    def __init__(self, model, *, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, fused=True, row_kernel=False, fused_ft=False,
                 half_state=False):
        self.ft = model.feature_transform.weight
        self.row_kernel = row_kernel  # Task 271: same result bit for bit, one GPU kernel (CUDA float32 only)
        # Task 276 (model.fused_ft): the FT backward pass, its update and the factorizer's dense Adam update are one
        # kernel (trainer/ft_fused.py), so the factorizer leaves the parent's list too. Its moments live in
        # lazy_state (factor_exp_avg, factor_exp_avg_sq) and it shares the lazy step count: a fused run starts
        # fused (a checkpoint of the other paths cannot be resumed, and the reverse).
        self.fused_model = model if fused_ft else None
        # Task 276 (--ft-state-half, with fused_ft): the FT rows' m and v as scaled float16 (trainer/ft_fused.py).
        # Half the bytes of the update's memory traffic; it CHANGES the training (rounded moments).
        if half_state and not fused_ft:
            raise ValueError("half_state needs fused_ft")
        self.half_state = half_state
        own = [self.ft] + ([model.ft_factor] if fused_ft else [])
        super().__init__([p for p in model.parameters() if all(p is not q for q in own)],
                         lr=lr, betas=betas, eps=eps, weight_decay=0, fused=fused)
        self.lazy_state = {"step": 0}

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        if set_to_none:
            self.ft.grad = None
        elif self.ft.grad is not None:
            self.ft.grad.detach_()
            self.ft.grad.zero_()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        grad = self.ft.grad
        if grad is not None and not grad.is_sparse:
            raise RuntimeError("lazy FT Adam requires a unique-row sparse gradient")
        state = self.lazy_state
        fused = self.fused_model is not None and self.fused_model.training and \
            getattr(self.fused_model, "_ft_stash", {}).get("d") is not None
        if fused:
            # Task 276: the FT backward pass, its update and the factorizer's update in one kernel.
            if grad is not None:
                raise RuntimeError("the fused FT path leaves no FT gradient; got one")
            try:
                from .ft_fused import adam_step
            except ImportError:
                from ft_fused import adam_step
            if "exp_avg" not in state:
                dtype = torch.float16 if self.half_state else self.ft.dtype
                state["exp_avg"] = torch.zeros_like(self.ft, dtype=dtype)
                state["exp_avg_sq"] = torch.zeros_like(self.ft, dtype=dtype)
            if "factor_exp_avg" not in state:
                state["factor_exp_avg"] = torch.zeros_like(self.fused_model.ft_factor)
                state["factor_exp_avg_sq"] = torch.zeros_like(self.fused_model.ft_factor)
            state["step"] += 1
            adam_step(self.fused_model._ft_stash, self.ft, self.fused_model.ft_factor, state, self.param_groups[0],
                      self.fused_model.pad_idx)
            super().step()
            return loss
        # All non-FT parameters, including ft_factor, retain PyTorch fused Adam.
        super().step()
        state["step"] += 1
        if grad is None:
            return loss
        if "exp_avg" not in state:
            state["exp_avg"] = torch.zeros_like(self.ft)
            state["exp_avg_sq"] = torch.zeros_like(self.ft)
        rows, g = grad._indices()[0], grad._values()
        group = self.param_groups[0]
        beta1, beta2 = group["betas"]
        if self.row_kernel:
            width = self.ft.shape[1]
            if not (self.ft.is_cuda and self.ft.dtype == torch.float32 and self.ft.is_contiguous()
                    and width & (width - 1) == 0):
                raise RuntimeError("the lazy FT row kernel needs a contiguous float32 CUDA table of power-of-two width")
            if float(torch.tensor(1 - beta1, dtype=torch.float32)) >= 0.5:
                raise RuntimeError("the lazy FT row kernel needs beta1 > 0.5 (lerp_ switches formula at weight 0.5)")
            if rows.dtype != torch.int64 or g.dtype != torch.float32 or g.shape != (rows.numel(), width):
                raise RuntimeError("the lazy FT row kernel needs int64 rows and a float32 [rows, width] gradient")
            if rows.numel():
                _row_kernel()[(rows.numel(),)](
                    state["exp_avg"], state["exp_avg_sq"], self.ft, g.contiguous(), rows.contiguous(),
                    1 - beta1, beta2, 1 - beta2, 1 / math.sqrt(1 - beta2 ** state["step"]), group["eps"],
                    -group["lr"] / (1 - beta1 ** state["step"]), D=self.ft.shape[1],
                    W2_ONE=float(torch.tensor(1 - beta2, dtype=torch.float32)) == 1.0)
            return loss
        m = state["exp_avg"].index_select(0, rows)
        v = state["exp_avg_sq"].index_select(0, rows)
        p = self.ft.index_select(0, rows)
        # Same operation order as torch Adam's single-tensor implementation.
        m.lerp_(g, 1 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
        denom = v.sqrt().div_(math.sqrt(1 - beta2 ** state["step"])).add_(group["eps"])
        p.addcdiv_(m, denom, value=-group["lr"] / (1 - beta1 ** state["step"]))
        state["exp_avg"].index_copy_(0, rows, m)
        state["exp_avg_sq"].index_copy_(0, rows, v)
        self.ft.index_copy_(0, rows, p)
        return loss

    def state_dict(self):
        result = super().state_dict()
        result["lazy_ft"] = self.lazy_state
        return result

    def load_state_dict(self, state_dict):
        if "lazy_ft" not in state_dict:
            raise ValueError("cannot resume lazy FT Adam from a dense Adam checkpoint")
        lazy = state_dict["lazy_ft"]
        fused = self.fused_model is not None
        if fused != ("factor_exp_avg" in lazy) and int(lazy["step"]) > 0:
            raise ValueError("a fused-FT run and the other lazy FT paths cannot resume each other's checkpoints")
        restored = {"step": int(lazy["step"])}
        shapes = {"exp_avg": self.ft, "exp_avg_sq": self.ft}
        if fused:
            shapes.update(factor_exp_avg=self.fused_model.ft_factor, factor_exp_avg_sq=self.fused_model.ft_factor)
        for key, like in shapes.items():
            if key in lazy:
                half = self.half_state and not key.startswith("factor_")
                if lazy[key].shape != like.shape or (lazy[key].dtype == torch.float16) != half:
                    raise ValueError("lazy FT moment shape or precision changed")
                restored[key] = lazy[key].to(device=like.device, dtype=torch.float16 if half else like.dtype).clone()
        super().load_state_dict(state_dict)
        self.lazy_state = restored
