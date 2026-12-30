"""SFNN's later layers (trainer/sfnn.py: the product FT, the nine king-rank stacks, the wdl MSE loss) as a training step
without autograd (CUDA only, with --fused-ft). Opt-in: --sfnn-fused-tail (the SFNN 1536 trainer speed work, 2026-12-09).

autograd runs the product and the stacks as about 250 small PyTorch ops per update (the slices' backward builds
zero tables of the full width and adds them, the fake quantization of every weight is six ops, ...). Here the
elementwise parts are a few Triton kernels, and the matrix products are the SAME PyTorch calls autograd makes (the
same aten op, the same operands, layouts and shapes: addmm forward, then grad.mm(W) and grad.t().mm(x), and
grad.sum(0) for the biases). So the result is meant to be the autograd path's BIT FOR BIT, not just the same
mathematics:
  - every elementwise kernel writes out the float32 operations of the PyTorch ops it replaces, in their order
    (a division by a Python scalar is a multiply by its float32 reciprocal; torch.round is half to even; products
    are kept apart from the sums that follow them, so the compiler does not contract them into FMAs);
  - the gradient tables autograd builds by scattering into zeros (the stack selection's index_put, the slices'
    backward) are written whole, with the same `0 + g` (a -0 gradient becomes +0, as there);
  - sigmoid is 1 / (1 + exp(-x)) with the correctly rounded division and libdevice's expf (PyTorch's CUDA kernel);
  - the loss value is F.mse_loss of the same prediction.
trainer/test_sfnn_tail.py compares every output and every gradient with autograd, bit for bit.

The FT's part is trainer/ft_fused.py's (ft_forward; dL/dacc and ft_bias's gradient as FusedFT.backward leaves them).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

try:
    from . import ft_fused
    from . import nnue as N
    from . import sfnn as S
except ImportError:
    import ft_fused
    import nnue as N
    import sfnn as S

_KERNELS = None
BB = 64           # positions per program of the per-position kernels
EB = 1024         # elements per program of the product kernels


def _f32(x: float) -> float:
    """A Python float as the float32 value PyTorch uses for a scalar operand (the kernel argument is float32 too)."""
    return float(np.float32(x))


def _inv(x: float) -> float:
    """The float32 value PyTorch multiplies by when a float32 tensor is divided by the Python scalar x: the reciprocal
    taken in double precision, then rounded (measured: for 16 * 600 / 127 it is not float32 1 / float32 x)."""
    return float(np.float32(1.0 / x))


def _kernels():
    global _KERNELS
    if _KERNELS is None:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice

        @triton.jit
        def apart(x):
            # the identity on every value; stops the FMA contraction of a product with the sum that follows it
            return tl.where(tl.abs(x) < 3.0e38, tl.maximum(x, -3.0e38), x)

        @triton.jit
        def round_even(y):
            # torch.round of a float32 (half to even), as trainer/ft_fused.py
            small = (y + 12582912.0) - 12582912.0
            mid = tl.where(y > 0.0, (y + 8388608.0) - 8388608.0, (y - 8388608.0) + 8388608.0)
            a = tl.abs(y)
            return tl.where(a < 4194304.0, small, tl.where(a < 8388608.0, mid, y))

        @triton.jit
        def ste(cont, exact):
            # _ste / _fake_quant: cont + (exact - cont)
            return cont + (exact - cont)

        @triton.jit
        def act(p, s_y0, inv64, inv127):
            # QATSFNN._act: clamp(p, 0, 1) + (clamp(floor(round(p * 8128) / 64), 0, 127) / 127 - clamp(p, 0, 1))
            cont = tl.minimum(tl.maximum(p, 0.0), 1.0)
            y = round_even(apart(p * s_y0))
            e = tl.minimum(tl.maximum(tl.floor(apart(y * inv64)), 0.0), 127.0)
            return ste(cont, apart(e * inv127))

        @triton.jit
        def fake_quant(w_ptr, out_ptr, n, scale, inv_scale, lim, BLOCK: tl.constexpr):
            # nnue._fake_quant: t + (clamp(round(t * scale), -lim, lim) / scale - t)
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = i < n
            t = tl.load(w_ptr + i, mask=m, other=0.0)
            q = apart(tl.minimum(tl.maximum(round_even(apart(t * scale)), -lim), lim) * inv_scale)
            tl.store(out_ptr + i, ste(t, q), mask=m)

        @triton.jit
        def prod_fwd(feat_ptr, x_ptr, n, FD: tl.constexpr, c_prod, inv128, inv127, BLOCK: tl.constexpr):
            # QATSFNN.product: x[b, h * FD/2 + j] from a = feat[b, h * FD + j], b = feat[b, h * FD + FD/2 + j]
            HALF: tl.constexpr = FD // 2
            e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = e < n
            b = e // FD
            c = e % FD
            src = b * (2 * FD) + (c // HALF) * FD + (c % HALF)
            a = tl.load(feat_ptr + src, mask=m, other=0.0)
            bb = tl.load(feat_ptr + src + HALF, mask=m, other=0.0)
            cont = apart(apart(a * bb) * c_prod)
            ai = round_even(apart(a * 127.0))
            bi = round_even(apart(bb * 127.0))
            exact = apart(tl.floor(apart(apart(ai * bi) * inv128)) * inv127)
            tl.store(x_ptr + e, ste(cont, exact), mask=m)

        @triton.jit
        def prod_bwd(gx_ptr, feat_ptr, inside_ptr, d_ptr, n, FD: tl.constexpr, c_prod, BLOCK: tl.constexpr):
            # the product's backward and FusedFT.backward's mask: d[b, h * FD + j] = (0 + g2 * b) * inside, and
            # d[b, h * FD + FD/2 + j] = (g2 * a + 0) * inside, g2 = dL/dx * c_prod
            HALF: tl.constexpr = FD // 2
            e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = e < n
            b = e // FD
            c = e % FD
            src = b * (2 * FD) + (c // HALF) * FD + (c % HALF)
            a = tl.load(feat_ptr + src, mask=m, other=0.0)
            bb = tl.load(feat_ptr + src + HALF, mask=m, other=0.0)
            g2 = apart(tl.load(gx_ptr + e, mask=m, other=0.0) * c_prod)
            ga = apart(g2 * bb) + 0.0
            gb = apart(g2 * a) + 0.0
            tl.store(d_ptr + src, ga * tl.load(inside_ptr + src, mask=m, other=0.0), mask=m)
            tl.store(d_ptr + src + HALF, gb * tl.load(inside_ptr + src + HALF, mask=m, other=0.0), mask=m)

        @triton.jit
        def mid1(y0_ptr, st_ptr, z_ptr, skip_ptr, B, c_sq, s_y0, inv_sq, inv64, inv127, inv_y0, c_skip,
                 BLK: tl.constexpr):
            # p = y0[b, stack, :16]; z = [_sqr(p[:15]), _act(p[:15])]; skip term = _ste(p[15]) * c_skip
            r = tl.program_id(0) * BLK + tl.arange(0, BLK)
            rm = r < B
            st = tl.load(st_ptr + r, mask=rm, other=0)
            c = tl.arange(0, 16)
            m = rm[:, None] & (c[None, :] < 15)
            p = tl.load(y0_ptr + r[:, None] * 144 + st[:, None] * 16 + c[None, :], mask=m, other=0.0)
            cont = tl.minimum(apart(apart(p * p) * c_sq), 1.0)
            y0 = round_even(apart(p * s_y0))
            e = tl.minimum(tl.floor(apart(apart(y0 * y0) * inv_sq)), 127.0)
            sq = ste(cont, apart(e * inv127))
            tl.store(z_ptr + r[:, None] * 30 + c[None, :], sq, mask=m)
            tl.store(z_ptr + r[:, None] * 30 + 15 + c[None, :], act(p, s_y0, inv64, inv127), mask=m)
            s = tl.load(y0_ptr + r * 144 + st * 16 + 15, mask=rm, other=0.0)
            s = ste(s, apart(round_even(apart(s * s_y0)) * inv_y0))
            tl.store(skip_ptr + r, apart(s * c_skip), mask=rm)

        @triton.jit
        def mid2(y1_ptr, st_ptr, h_ptr, B, s_y0, inv64, inv127, BLK: tl.constexpr):
            # h = _act(y1[b, stack, :32])
            r = tl.program_id(0) * BLK + tl.arange(0, BLK)
            rm = r < B
            st = tl.load(st_ptr + r, mask=rm, other=0)
            c = tl.arange(0, 32)
            m = rm[:, None] & (c[None, :] < 32)
            q = tl.load(y1_ptr + r[:, None] * 288 + st[:, None] * 32 + c[None, :], mask=m, other=0.0)
            tl.store(h_ptr + r[:, None] * 32 + c[None, :], act(q, s_y0, inv64, inv127), mask=m)

        @triton.jit
        def tail(y2_ptr, st_ptr, skip_ptr, tgt_ptr, pred_ptr, g2_ptr, gskip_ptr, B, norm, c_skip, BLK: tl.constexpr):
            # logit = y2[b, stack] + skip term; pred = sigmoid(logit); the MSE and sigmoid backward; the output
            # layer's gradient table (index_put into zeros) and the skip's gradient
            r = tl.program_id(0) * BLK + tl.arange(0, BLK)
            rm = r < B
            st = tl.load(st_ptr + r, mask=rm, other=0)
            logit = tl.load(y2_ptr + r * 9 + st, mask=rm, other=0.0) + tl.load(skip_ptr + r, mask=rm, other=0.0)
            pred = tl.div_rn(1.0, 1.0 + libdevice.exp(-logit))
            tl.store(pred_ptr + r, pred, mask=rm)
            g = apart(norm * (pred - tl.load(tgt_ptr + r, mask=rm, other=0.0))) * 1.0   # mse_loss_backward, grad 1
            gl = apart(apart(g * (1.0 - pred)) * pred)                                      # sigmoid_backward
            k = tl.arange(0, 16)
            km = rm[:, None] & (k[None, :] < 9)
            tl.store(g2_ptr + r[:, None] * 9 + k[None, :], tl.where(k[None, :] == st[:, None], 0.0 + gl[:, None], 0.0),
                     mask=km)
            tl.store(gskip_ptr + r, apart(gl * c_skip), mask=rm)

        @triton.jit
        def mid2_bwd(y1_ptr, st_ptr, gh_ptr, g1_ptr, B, BLK: tl.constexpr):
            # the ClippedReLU's backward (where(0 <= q <= 1, g, 0)) into the [B, 9 * 32] table (index_put into zeros)
            r = tl.program_id(0) * BLK + tl.arange(0, BLK)
            rm = r < B
            st = tl.load(st_ptr + r, mask=rm, other=0)
            c = tl.arange(0, 32)
            m = rm[:, None] & (c[None, :] < 32)
            q = tl.load(y1_ptr + r[:, None] * 288 + st[:, None] * 32 + c[None, :], mask=m, other=0.0)
            g = tl.where((q >= 0.0) & (q <= 1.0), tl.load(gh_ptr + r[:, None] * 32 + c[None, :], mask=m, other=0.0),
                         0.0)
            for k in tl.static_range(9):
                tl.store(g1_ptr + r[:, None] * 288 + k * 32 + c[None, :], tl.where(st[:, None] == k, 0.0 + g, 0.0),
                         mask=m)

        @triton.jit
        def mid1_bwd(y0_ptr, st_ptr, gz_ptr, gskip_ptr, g0_ptr, B, c_sq, BLK: tl.constexpr):
            # _sqr's and _act's backward on p[:15] and the skip's on p[15], accumulated as autograd does
            # ((skip table + act table) + sqr table), into the [B, 9 * 16] table (index_put into zeros)
            r = tl.program_id(0) * BLK + tl.arange(0, BLK)
            rm = r < B
            st = tl.load(st_ptr + r, mask=rm, other=0)
            c = tl.arange(0, 16)
            m = rm[:, None] & (c[None, :] < 16)
            m15 = rm[:, None] & (c[None, :] < 15)
            p = tl.load(y0_ptr + r[:, None] * 144 + st[:, None] * 16 + c[None, :], mask=m, other=0.0)
            ga = tl.load(gz_ptr + r[:, None] * 30 + 15 + c[None, :], mask=m15, other=0.0)
            gs = tl.load(gz_ptr + r[:, None] * 30 + c[None, :], mask=m15, other=0.0)
            a = tl.where((p >= 0.0) & (p <= 1.0), ga, 0.0)
            u = apart(apart(p * p) * c_sq)
            w = apart(tl.where(u <= 1.0, gs, 0.0) * c_sq)
            t = apart(w * p)
            body = (0.0 + a) + (t + t)
            gk = tl.load(gskip_ptr + r, mask=rm, other=0.0)
            skip = (gk[:, None] + 0.0) + 0.0
            g = tl.where(c[None, :] < 15, body, skip)
            for k in tl.static_range(9):
                tl.store(g0_ptr + r[:, None] * 144 + k * 16 + c[None, :], tl.where(st[:, None] == k, 0.0 + g, 0.0),
                         mask=m)

        _KERNELS = dict(fake_quant=fake_quant, prod_fwd=prod_fwd, prod_bwd=prod_bwd, mid1=mid1, mid2=mid2, tail=tail,
                        mid2_bwd=mid2_bwd, mid1_bwd=mid1_bwd)
    return _KERNELS


def _fq(w: torch.Tensor, scale: float, lim: int) -> torch.Tensor:
    """nnue._fake_quant's value (no autograd), as one kernel."""
    out = torch.empty_like(w)
    n = w.numel()
    _kernels()["fake_quant"][((n + 1023) // 1024,)](w, out, n, _f32(scale), _inv(scale), _f32(lim), BLOCK=1024,
                                                    num_warps=4)
    return out


def _check(model):
    if not (getattr(model, "sfnn", False) and model.fake_quant and getattr(model, "fused_ft", False)
            and model.training and model.dropout.p == 0.0):
        raise RuntimeError("the SFNN fused tail needs a QATSFNN with fake quantization and the fused FT path, "
                           "in training mode, without dropout")
    if (S.H1, S.H2, S.STACKS) != (15, 32, 9) or N.QAT_ACT_SCALE != 127:
        raise RuntimeError("the SFNN fused tail is written for 16 -> 30 -> 32 -> 1 with nine stacks")
    if model.feature_dim % 64:
        raise RuntimeError("the SFNN fused tail needs a width that is a multiple of 64")


def features(model, own_flat, own_off, opp_flat, opp_off):
    """QATSFNN.forward_features on the fused FT path, without autograd: (feat, inside) and the stash for adam_step,
    as FusedFT.forward leaves them."""
    own_flat, own_off, opp_flat, opp_off = model.expand_hm(own_flat, own_off, opp_flat, opp_off)
    flat = torch.cat([own_flat, opp_flat])
    if model.tied:
        flat = model.collapse_map[flat]
    if not hasattr(model, "_ft_stash"):
        model._ft_stash = {}
    stash = model._ft_stash
    stash["geom"] = (model.ft_k, model.ft_view)
    b = own_off.numel()
    ftb = model._qw(model.ft_bias, N.QAT_FT_B_SCALE, N.QAT_I16_LIM)
    feat, inside = ft_fused.ft_forward(model.feature_transform.weight, model.ft_factor, ftb,
                                       ft_fused.flat_keys(flat, *ft_fused._geom(stash)), own_flat.numel() // b,
                                       opp_flat.numel() // b, N.QAT_FT_W_SCALE, N.QAT_I16_LIM, stash)
    return feat, inside, stash


def tail_step(model, feat, inside, stack, target):
    """From the FT's output: the forward of the product and the stacks, the wdl MSE loss and the backward pass.
    Sets .grad of l0w..l2b and returns (loss, pred, d) with d = dL/dacc [2 * batch, width] (FusedFT.backward's)."""
    k = _kernels()
    b, fd = feat.shape[0], model.feature_dim
    dev = feat.device
    hw, hb = N.QAT_HID_W_SCALE, N.QAT_HID_B_SCALE
    ow, ob = N.qat_out_scales(model.scale_cp)
    w0, b0 = _fq(model.l0w, hw, N.QAT_I8_LIM).view(-1, fd), _fq(model.l0b, hb, N.QAT_I32_LIM).view(-1)
    w1, b1 = _fq(model.l1w, hw, N.QAT_I8_LIM).view(-1, 2 * S.H1), _fq(model.l1b, hb, N.QAT_I32_LIM).view(-1)
    w2, b2 = _fq(model.l2w, ow, N.QAT_I8_LIM).view(-1, S.H2), _fq(model.l2b, ob, N.QAT_I32_LIM).view(-1)
    c_prod = N.QAT_ACT_SCALE / 128.0
    c_sq = S.Y0_SCALE * S.Y0_SCALE / 2 ** S.SQR_SHIFT / N.QAT_ACT_SCALE
    c_skip = S.Y0_SCALE / (N.QAT_FV_SCALE * model.scale_cp)
    s_y0 = float(S.Y0_SCALE)
    stack = stack.contiguous()
    n = b * fd
    x = torch.empty((b, fd), device=dev, dtype=torch.float32)
    k["prod_fwd"][((n + EB - 1) // EB,)](feat, x, n, FD=fd, c_prod=_f32(c_prod), inv128=_inv(128.0),
                                         inv127=_inv(N.QAT_ACT_SCALE), BLOCK=EB, num_warps=4)
    y0 = torch.addmm(b0, x, w0.t())                                           # [b, 9 * 16]
    z = torch.empty((b, 2 * S.H1), device=dev, dtype=torch.float32)
    skip = torch.empty((b,), device=dev, dtype=torch.float32)
    grid = ((b + BB - 1) // BB,)
    k["mid1"][grid](y0, stack, z, skip, b, _f32(c_sq), s_y0, _inv(2 ** S.SQR_SHIFT), _inv(64.0),
                    _inv(N.QAT_ACT_SCALE), _inv(S.Y0_SCALE), _f32(c_skip), BLK=BB, num_warps=4)
    y1 = torch.addmm(b1, z, w1.t())                                           # [b, 9 * 32]
    h = torch.empty((b, S.H2), device=dev, dtype=torch.float32)
    k["mid2"][grid](y1, stack, h, b, s_y0, _inv(64.0), _inv(N.QAT_ACT_SCALE), BLK=BB, num_warps=4)
    y2 = torch.addmm(b2, h, w2.t())                                           # [b, 9]
    pred = torch.empty((b,), device=dev, dtype=torch.float32)
    g2 = torch.empty((b, S.STACKS), device=dev, dtype=torch.float32)
    gskip = torch.empty((b,), device=dev, dtype=torch.float32)
    k["tail"][grid](y2, stack, skip, target, pred, g2, gskip, b, _f32(2.0 / b), _f32(c_skip), BLK=BB, num_warps=4)
    loss = F.mse_loss(pred, target)
    # the output layer
    gh = g2.mm(w2)
    model.l2w.grad = g2.t().mm(h).view(model.l2w.shape)
    model.l2b.grad = g2.sum(0, keepdim=True).view(model.l2b.shape)
    g1 = torch.empty((b, S.STACKS * S.H2), device=dev, dtype=torch.float32)
    k["mid2_bwd"][grid](y1, stack, gh, g1, b, BLK=BB, num_warps=4)
    gz = g1.mm(w1)
    model.l1w.grad = g1.t().mm(z).view(model.l1w.shape)
    model.l1b.grad = g1.sum(0, keepdim=True).view(model.l1b.shape)
    g0 = torch.empty((b, S.STACKS * (S.H1 + 1)), device=dev, dtype=torch.float32)
    k["mid1_bwd"][grid](y0, stack, gz, gskip, g0, b, _f32(c_sq), BLK=BB, num_warps=4)
    gx = g0.mm(w0)
    model.l0w.grad = g0.t().mm(x).view(model.l0w.shape)
    model.l0b.grad = g0.sum(0, keepdim=True).view(model.l0b.shape)
    d = torch.empty((b, 2 * fd), device=dev, dtype=torch.float32)
    k["prod_bwd"][((n + EB - 1) // EB,)](gx, feat, inside, d, n, FD=fd, c_prod=_f32(c_prod), BLOCK=EB, num_warps=4)
    return loss, pred, d.view(-1, fd)


def train_step(model, own_flat, own_off, opp_flat, opp_off, target):
    """One training batch of a QATSFNN on the fused FT path, without autograd: the same values and gradients as
    `criterion(sigmoid(model(...)), target).backward()` with nn.MSELoss (mean). Sets .grad of the dense parameters
    (ft_bias, l0w..l2b), leaves dL/dacc for LazyFTAdam.step (fused_ft) and returns the loss (a device scalar)."""
    _check(model)
    with torch.no_grad():
        stack = model.stack_index(own_flat, own_off, opp_flat, opp_off)
        feat, inside, stash = features(model, own_flat, own_off, opp_flat, opp_off)
        loss, _, d = tail_step(model, feat, inside, stack, target)
        model.ft_bias.grad = d.sum(0)
        stash["d"] = d
    return loss
