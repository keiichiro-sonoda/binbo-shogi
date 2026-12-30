"""Task 276: the sparse feature transformer's forward, backward and lazy Adam update as fused Triton kernels (CUDA only).

The tensor-op path (and Task 271's two kernels) builds the [touched rows, width] gradient table with an
EmbeddingBag scatter, masks it, and then the Adam row kernel reads it back together with m, v and p. Here ONE
sort lays out the occurrences of every touched row; the Adam kernel of a row sums dL/dacc of the positions that
contain it (a [2 * batch, width] matrix that stays in the GPU's cache) and updates m, v and p in place. The
gradient table is never written. The sort key is (row % FEATURES_PER_KING, king), so the factorizer's gradient is
a second kernel over contiguous ranges of the same occurrence list. The forward pass is the table kernel of Task
271 plus one kernel (bag sum + bias + clamp + the clamp's gradient mask).

Nothing here waits for the GPU: the number of touched rows stays on the device, the kernels are launched over
the slot count (the capacity) and the programs past the row count do nothing.

The mathematics is the tensor-op path's (same rows, same Adam formula, same straight-through fake quant); only
the ORDER of the float additions changes, so the weights are not bit-identical to that path (they agree to float
rounding after a few updates: trainer/test_ft_fused.py). A run is deterministic (stable sort, fixed order).
"""
from __future__ import annotations

import math

import torch

try:
    from . import kp
except ImportError:
    import kp

_KERNELS = None
import os as _os
_W = [int(x) for x in _os.environ.get('T276_WARPS', '4,4,4,4').split(',')]   # table, bag, adam, head
_TR = int(_os.environ.get('T276_TABLE_ROWS', '4'))        # table_rows: rows per program
K = kp.FEATURES_PER_KING
KING_SPAN = kp.SQUARE_NB + 1          # sort key = (row % K) * KING_SPAN + king for the king band
BAND_KEYS = K * KING_SPAN             # keys of the rows past the king band start here
# --ft-state-half: the FT rows' Adam moments as float16 times these (measured early in a width-512 run: |m| median
# 1e-6, max 1e-4; v median 5e-12, max 5e-8; v below ~1e-16 does not matter: sqrt(v) is then under Adam's eps 1e-8)
HALF_M_SCALE = float(2 ** 28)
HALF_V_SCALE = float(2 ** 39)


def _kernels():
    global _KERNELS
    if _KERNELS is None:
        import triton
        import triton.language as tl

        @triton.jit
        def apart(x):
            # the identity on every value; keeps a product apart from the sum that follows (no FMA contraction), so
            # the product is rounded to float32 first, as torch's separate ops do
            return tl.where(tl.abs(x) < 3.0e38, tl.maximum(x, -3.0e38), x)

        @triton.jit
        def round_even(y):
            # torch.round (half to even) of a float32: adding and subtracting 1.5 * 2**23 rounds |y| < 2**22, 2**23
            # with y's sign rounds 2**22 <= |y| < 2**23, and a larger float32 is an integer already
            small = (y + 12582912.0) - 12582912.0
            mid = tl.where(y > 0.0, (y + 8388608.0) - 8388608.0, (y - 8388608.0) + 8388608.0)
            a = tl.abs(y)
            return tl.where(a < 4194304.0, small, tl.where(a < 8388608.0, mid, y))

        @triton.jit
        def table_rows(w_ptr, f_ptr, rows_ptr, n_ptr, out_ptr, KK, VIEW, scale, lim, D: tl.constexpr, R: tl.constexpr):
            # the fake-quantized (w[row] + factor[row % K] * (row < VIEW)) as its int16 grid value (half the bytes
            # of the float table; the bag kernel divides by the scale); the PAD row (zeros) comes out as zeros.
            # R rows per program: the launch covers the slot count, and most programs are past the row count.
            n = tl.load(n_ptr)
            cols = tl.arange(0, D)
            for r in tl.static_range(R):
                i = tl.program_id(0) * R + r
                if i < n:
                    row = tl.load(rows_ptr + i)
                    w = tl.load(w_ptr + row * D + cols)
                    f = tl.load(f_ptr + (row % KK) * D + cols)
                    t = w + f * (row < VIEW).to(tl.float32)
                    c = tl.minimum(tl.maximum(round_even(apart(t * scale)), -lim), lim)
                    tl.store(out_ptr + i * D + cols, c.to(tl.int16))    # the int16 grid value; the bag kernel rescales

        @triton.jit
        def fq(x, scale, inv_scale, lim):
            # clamp(round(x * scale), -lim, lim) / scale, as nnue._fake_quant's grid value
            return apart(tl.minimum(tl.maximum(round_even(apart(x * scale)), -lim), lim) * inv_scale)

        @triton.jit
        def fq_probe(x_ptr, out_ptr, scale, inv_scale, lim, N, B: tl.constexpr):
            # fq on a vector (trainer/test_ft_fused.py checks it against torch)
            i = tl.program_id(0) * B + tl.arange(0, B)
            x = tl.load(x_ptr + i, mask=i < N, other=0.0)
            tl.store(out_ptr + i, fq(x, scale, inv_scale, lim), mask=i < N)

        @triton.jit
        def bag_forward(table_ptr, inv_ptr, bias_ptr, feat_ptr, inside_ptr, CUT, OWN_N, OPP_N, scale, inv_scale, lim,
                        D: tl.constexpr):
            # program i = bag 2 * pos + half; features.view(2 * batch, D)[i] = clamp(sum of its rows + bias, 0, 1).
            # The SAME BITS as the tensor path: its table entry t + (q - t) is the float32 q = grid * (1 / scale), and
            # F.embedding_bag adds a bag's rows one after the other in slot order, in float32. So the values that
            # fall on a clamp edge (about 2% of the units sit at exactly 0 in exact arithmetic) get the same
            # rounding, and the clamp's gradient mask (0 and 1 pass, as torch.clamp) is the tensor path's.
            i = tl.program_id(0)
            pos = i // 2
            half = i % 2
            cnt = OWN_N - half * (OWN_N - OPP_N)
            s = half * CUT + pos * cnt
            cols = tl.arange(0, D)
            acc = tl.zeros([D], dtype=tl.float32)
            for j in range(s, s + cnt):
                grid = tl.load(table_ptr + tl.load(inv_ptr + j) * D + cols).to(tl.float32)
                acc += apart(grid * inv_scale)                  # torch divides by a scalar with its reciprocal
            bias = tl.load(bias_ptr + cols)                     # raw or already fake-quantized: the same grid value
            pre = acc + fq(bias, scale, inv_scale, lim)
            tl.store(inside_ptr + i * D + cols, ((pre >= 0.0) & (pre <= 1.0)).to(tl.float32))
            tl.store(feat_ptr + i * D + cols, tl.minimum(tl.maximum(pre, 0.0), 1.0))

        @triton.jit
        def head_step(feat_ptr, inside_ptr, w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, tgt_ptr,
                      d_ptr, g0_ptr, g1_ptr, g2_ptr, v0_ptr, v1_ptr, loss_ptr,
                      ws, inv_ws, wlim, bs, inv_bs, blim, ows, inv_ows, obs, inv_obs, act, inv_act, inv_batch, H1,
                      F: tl.constexpr, H0: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr):
            # One position: the later layers' forward (fake-quantized weights, ClippedReLU with the floor grid),
            # the wdl MSE loss, and the backward pass down to dL/dacc. Writes what the weight gradients need.
            b = tl.program_id(0)
            cols = tl.arange(0, F)
            i0 = tl.arange(0, P0)
            i1 = tl.arange(0, P1)
            m1 = i1 < H1
            x = tl.load(feat_ptr + b * F + cols)
            pre0 = tl.zeros([P0], dtype=tl.float32)
            for h in tl.static_range(H0):
                w = tl.load(w0_ptr + h * F + cols)
                w = w + (fq(w, ws, inv_ws, wlim) - w)
                pre0 = tl.where(i0 == h, tl.sum(x * w), pre0)
            bias0 = tl.load(b0_ptr + i0, mask=i0 < H0, other=0.0)
            pre0 = pre0 + (bias0 + (fq(bias0, bs, inv_bs, blim) - bias0))
            a0 = tl.minimum(tl.maximum(pre0, 0.0), 1.0)
            in0 = ((pre0 >= 0.0) & (pre0 <= 1.0) & (i0 < H0)).to(tl.float32)
            v0 = a0 + (tl.floor(a0 * act) * inv_act - a0)
            bias1 = tl.load(b1_ptr + i1, mask=m1, other=0.0)
            pre1 = bias1 + (fq(bias1, bs, inv_bs, blim) - bias1)
            for h in tl.static_range(H0):
                w = tl.load(w1_ptr + i1 * H0 + h, mask=m1, other=0.0)
                w = w + (fq(w, ws, inv_ws, wlim) - w)
                pre1 += tl.sum(tl.where(i0 == h, v0, 0.0)) * w
            a1 = tl.minimum(tl.maximum(pre1, 0.0), 1.0)
            in1 = ((pre1 >= 0.0) & (pre1 <= 1.0) & m1).to(tl.float32)
            v1 = a1 + (tl.floor(a1 * act) * inv_act - a1)
            w2 = tl.load(w2_ptr + i1, mask=m1, other=0.0)
            w2 = w2 + (fq(w2, ows, inv_ows, wlim) - w2)
            bias2 = tl.load(b2_ptr)
            logit = tl.sum(v1 * w2) + (bias2 + (fq(bias2, obs, inv_obs, blim) - bias2))
            pred = 1.0 / (1.0 + tl.exp(-logit))
            diff = pred - tl.load(tgt_ptr + b)
            g2 = (2.0 * inv_batch) * diff * (pred * (1.0 - pred))      # dL/dlogit of mean((sigmoid - target)^2)
            g1 = g2 * w2 * in1                                          # dL/dpre1
            g0 = tl.zeros([P0], dtype=tl.float32)
            for h in tl.static_range(H0):
                w = tl.load(w1_ptr + i1 * H0 + h, mask=m1, other=0.0)
                w = w + (fq(w, ws, inv_ws, wlim) - w)
                g0 = tl.where(i0 == h, tl.sum(g1 * w), g0)
            g0 = g0 * in0                                               # dL/dpre0
            dx = tl.zeros([F], dtype=tl.float32)
            for h in tl.static_range(H0):
                w = tl.load(w0_ptr + h * F + cols)
                w = w + (fq(w, ws, inv_ws, wlim) - w)
                dx += tl.sum(tl.where(i0 == h, g0, 0.0)) * w
            tl.store(d_ptr + b * F + cols, dx * tl.load(inside_ptr + b * F + cols))
            tl.store(g0_ptr + b * H0 + i0, g0, mask=i0 < H0)
            tl.store(g1_ptr + b * H1 + i1, g1, mask=m1)
            tl.store(v0_ptr + b * H0 + i0, v0, mask=i0 < H0)
            tl.store(v1_ptr + b * H1 + i1, v1, mask=m1)
            tl.store(g2_ptr + b, g2)
            tl.store(loss_ptr + b, diff * diff)

        @triton.jit
        def to_half_random(x, u):
            # x >= 0 (float32, at most the float16 maximum) -> one of its two float16 neighbours, the upper one with
            # the probability that makes the expectation x (stochastic rounding: an EMA keeps moving by less than
            # half a float16 step per update)
            y = x.to(tl.float16)
            y32 = y.to(tl.float32)
            step = tl.where(y32 > x, -1, 1).to(tl.int16)
            other = (y.to(tl.int16, bitcast=True) + step).to(tl.int16).to(tl.float16, bitcast=True)
            o32 = other.to(tl.float32)
            frac = (x - y32) / (o32 - y32)                      # in [0, 0.5]; 0 when x is a float16 value
            return tl.where((y32 != x) & (u < frac), other, y)

        @triton.jit
        def adam_fused(m_ptr, v_ptr, p_ptr, d_ptr, rows_ptr, starts_ptr, bag_ptr, krow_ptr, fm_ptr, fv_ptr, fp_ptr,
                       KK, PAD, w1, b2, w2, inv_c2, eps, neg_step, ms, inv_ms, vs, inv_vs, seed, D: tl.constexpr,
                       HALF: tl.constexpr):
            # program k < K: the touched rows with row % K == k of the king band (consecutive in the sorted list);
            # program K: the touched rows past the king band. Each row: g = sum of dL/dacc over its occurrences,
            # then the Adam update of m, v, p in place. Programs k < K then update the factorizer's row k with the
            # sum of their rows' g (every step, touched or not: the factorizer's Adam is dense).
            # HALF (--ft-state-half, changes the training): m and v of the FT rows are stored as float16 times a
            # power of two (ms, vs); m rounds to nearest, v rounds stochastically. The step uses the unrounded values.
            k = tl.program_id(0)
            cols = tl.arange(0, D)
            r0 = tl.load(krow_ptr + k)
            r1 = tl.load(krow_ptr + k + 1)
            gk = tl.zeros([D], dtype=tl.float32)
            for i in range(r0, r1):
                row = tl.load(rows_ptr + i)
                if row != PAD:                                  # the frozen PAD row (side features) stays 0; it is
                    s = tl.load(starts_ptr + i)                 # past the king band, so gk does not need it either
                    e = tl.load(starts_ptr + i + 1)
                    g = tl.zeros([D], dtype=tl.float32)
                    for j in range(s, e):
                        g += tl.load(d_ptr + tl.load(bag_ptr + j) * D + cols)
                    gk += g
                    off = row * D + cols
                    if HALF:
                        m = tl.load(m_ptr + off).to(tl.float32) * inv_ms
                        v = tl.load(v_ptr + off).to(tl.float32) * inv_vs
                    else:
                        m = tl.load(m_ptr + off)
                        v = tl.load(v_ptr + off)
                    p = tl.load(p_ptr + off)
                    m = m + w1 * (g - m)
                    v = v * b2 + w2 * (g * g)
                    den = tl.sqrt_rn(v) * inv_c2 + eps
                    p = p + neg_step * tl.div_rn(m, den)
                    if HALF:
                        h = (off + seed).to(tl.uint32)
                        h = (h ^ (h >> 15)) * 739982445
                        h = (h ^ (h >> 12)) * 695872825
                        h = h ^ (h >> 15)
                        u = (h & 16777215).to(tl.float32) * (1.0 / 16777216.0)
                        tl.store(m_ptr + off, tl.minimum(tl.maximum(m * ms, -65504.0), 65504.0).to(tl.float16))
                        tl.store(v_ptr + off, to_half_random(tl.minimum(v * vs, 65504.0), u))
                    else:
                        tl.store(m_ptr + off, m)
                        tl.store(v_ptr + off, v)
                    tl.store(p_ptr + off, p)
            if k < KK:
                off = k * D + cols
                m = tl.load(fm_ptr + off)
                v = tl.load(fv_ptr + off)
                p = tl.load(fp_ptr + off)
                m = m + w1 * (gk - m)
                v = v * b2 + w2 * (gk * gk)
                den = tl.sqrt_rn(v) * inv_c2 + eps
                p = p + neg_step * tl.div_rn(m, den)
                tl.store(fm_ptr + off, m)
                tl.store(fv_ptr + off, v)
                tl.store(fp_ptr + off, p)

        @triton.jit
        def prep_keys(codes_ptr, kings_ptr, rows_ptr, flip_ptr, mirror_ptr, collapse_ptr, key_ptr, CUT, OWN_N, OPP_N,
                      PIECES, VIEW, KK, SPAN, BAND, FPP, MIRROR: tl.constexpr, TIED: tl.constexpr, P: tl.constexpr):
            # One position of a resident compact chunk (trainer/compact_cache.py without escapes): decode its
            # feature rows, flip them left-right if asked, fold tied rows, and store each slot's sort key.
            b = tl.program_id(0)
            row = tl.load(rows_ptr + b)
            cols = tl.arange(0, P)
            live = cols < FPP
            opp = cols >= OWN_N
            c = tl.load(codes_ptr + row * FPP + cols, mask=live, other=0).to(tl.int32) & 65535
            king = tl.where(opp, tl.load(kings_ptr + row * 2 + 1), tl.load(kings_ptr + row * 2)).to(tl.int32)
            idx = tl.where(c < PIECES, king * PIECES + c, VIEW + c - PIECES)
            if MIRROR:
                flipped = tl.load(mirror_ptr + idx, mask=live, other=0).to(tl.int32)
                idx = tl.where(tl.load(flip_ptr + b) != 0, flipped, idx)
            if TIED:
                idx = tl.load(collapse_ptr + idx, mask=live, other=0).to(tl.int32)
            key = tl.where(idx < VIEW, (idx % KK) * SPAN + idx // KK, idx + (BAND - VIEW))
            slot = tl.where(opp, CUT + b * OPP_N + (cols - OWN_N), b * OWN_N + cols)
            tl.store(key_ptr + slot, key, mask=live)

        @triton.jit
        def group(srt_ptr, perm_ptr, gid_ptr, starts_ptr, rows_ptr, inv_ptr, bag_ptr, TOTAL, CUT, OWN_N, OPP_N, KK,
                  SPAN, BAND, VIEW, B: tl.constexpr):
            # From the sorted keys: every touched row's first sorted slot (starts) and row number (rows), every
            # slot's row index (inverse, by original slot) and every sorted slot's bag (2 * position + half).
            j = tl.program_id(0) * B + tl.arange(0, B)
            live = j < TOTAL
            key = tl.load(srt_ptr + j, mask=live, other=0)
            prev = tl.load(srt_ptr + j - 1, mask=live & (j > 0), other=-1)
            head = live & (key != prev)
            g = tl.load(gid_ptr + j, mask=live, other=1) - 1
            tl.store(starts_ptr + g, j, mask=head)
            tl.store(rows_ptr + g, tl.where(key < BAND, (key % SPAN) * KK + key // SPAN, key - BAND + VIEW), mask=head)
            p = tl.load(perm_ptr + j, mask=live, other=0).to(tl.int32)
            tl.store(inv_ptr + p, g, mask=live)
            tl.store(bag_ptr + j, tl.where(p < CUT, (p // OWN_N) * 2, ((p - CUT) // OPP_N) * 2 + 1), mask=live)
            tl.store(starts_ptr + g + 1, j + 1, mask=live & (j == TOTAL - 1))    # the end of the last row

        @triton.jit
        def krows(pos_ptr, gid_ptr, out_ptr, TOTAL, COUNT, B: tl.constexpr):
            # out[e] = the row index of sorted slot pos[e] (the first row of a group), or the row count past the end
            e = tl.program_id(0) * B + tl.arange(0, B)
            live = e < COUNT
            pos = tl.load(pos_ptr + e, mask=live, other=0)
            at = tl.load(gid_ptr + tl.minimum(pos, TOTAL - 1), mask=live, other=1) - 1
            tl.store(out_ptr + e, tl.where(pos < TOTAL, at, tl.load(gid_ptr + TOTAL - 1)), mask=live)

        # Task 305 stage 4: the same three kernels for a width that is not a power of two (SFNN 1536): the columns
        # are tl.arange(0, DP) with DP the next power of two, masked to cols < D (loads give 0, stores skip). Only
        # chosen for such a width (masked_width), so the power-of-two widths keep the kernels above as they were.
        @triton.jit
        def table_rows_m(w_ptr, f_ptr, rows_ptr, n_ptr, out_ptr, KK, VIEW, scale, lim, D: tl.constexpr,
                         DP: tl.constexpr, R: tl.constexpr):
            n = tl.load(n_ptr)
            cols = tl.arange(0, DP)
            cm = cols < D
            for r in tl.static_range(R):
                i = tl.program_id(0) * R + r
                if i < n:
                    row = tl.load(rows_ptr + i)
                    w = tl.load(w_ptr + row * D + cols, mask=cm, other=0.0)
                    f = tl.load(f_ptr + (row % KK) * D + cols, mask=cm, other=0.0)
                    t = w + f * (row < VIEW).to(tl.float32)
                    c = tl.minimum(tl.maximum(round_even(apart(t * scale)), -lim), lim)
                    tl.store(out_ptr + i * D + cols, c.to(tl.int16), mask=cm)

        @triton.jit
        def bag_forward_m(table_ptr, inv_ptr, bias_ptr, feat_ptr, inside_ptr, CUT, OWN_N, OPP_N, scale, inv_scale,
                          lim, D: tl.constexpr, DP: tl.constexpr):
            i = tl.program_id(0)
            pos = i // 2
            half = i % 2
            cnt = OWN_N - half * (OWN_N - OPP_N)
            s = half * CUT + pos * cnt
            cols = tl.arange(0, DP)
            cm = cols < D
            acc = tl.zeros([DP], dtype=tl.float32)
            for j in range(s, s + cnt):
                grid = tl.load(table_ptr + tl.load(inv_ptr + j) * D + cols, mask=cm, other=0).to(tl.float32)
                acc += apart(grid * inv_scale)
            bias = tl.load(bias_ptr + cols, mask=cm, other=0.0)
            pre = acc + fq(bias, scale, inv_scale, lim)
            tl.store(inside_ptr + i * D + cols, ((pre >= 0.0) & (pre <= 1.0)).to(tl.float32), mask=cm)
            tl.store(feat_ptr + i * D + cols, tl.minimum(tl.maximum(pre, 0.0), 1.0), mask=cm)

        @triton.jit
        def adam_fused_m(m_ptr, v_ptr, p_ptr, d_ptr, rows_ptr, starts_ptr, bag_ptr, krow_ptr, fm_ptr, fv_ptr, fp_ptr,
                         KK, PAD, w1, b2, w2, inv_c2, eps, neg_step, ms, inv_ms, vs, inv_vs, seed, D: tl.constexpr,
                         DP: tl.constexpr, HALF: tl.constexpr):
            k = tl.program_id(0)
            cols = tl.arange(0, DP)
            cm = cols < D
            r0 = tl.load(krow_ptr + k)
            r1 = tl.load(krow_ptr + k + 1)
            gk = tl.zeros([DP], dtype=tl.float32)
            for i in range(r0, r1):
                row = tl.load(rows_ptr + i)
                if row != PAD:
                    s = tl.load(starts_ptr + i)
                    e = tl.load(starts_ptr + i + 1)
                    g = tl.zeros([DP], dtype=tl.float32)
                    for j in range(s, e):
                        g += tl.load(d_ptr + tl.load(bag_ptr + j) * D + cols, mask=cm, other=0.0)
                    gk += g
                    off = row * D + cols
                    if HALF:
                        m = tl.load(m_ptr + off, mask=cm, other=0.0).to(tl.float32) * inv_ms
                        v = tl.load(v_ptr + off, mask=cm, other=0.0).to(tl.float32) * inv_vs
                    else:
                        m = tl.load(m_ptr + off, mask=cm, other=0.0)
                        v = tl.load(v_ptr + off, mask=cm, other=0.0)
                    p = tl.load(p_ptr + off, mask=cm, other=0.0)
                    m = m + w1 * (g - m)
                    v = v * b2 + w2 * (g * g)
                    den = tl.sqrt_rn(v) * inv_c2 + eps
                    p = p + neg_step * tl.div_rn(m, den)
                    if HALF:
                        h = (off + seed).to(tl.uint32)
                        h = (h ^ (h >> 15)) * 739982445
                        h = (h ^ (h >> 12)) * 695872825
                        h = h ^ (h >> 15)
                        u = (h & 16777215).to(tl.float32) * (1.0 / 16777216.0)
                        tl.store(m_ptr + off, tl.minimum(tl.maximum(m * ms, -65504.0), 65504.0).to(tl.float16), mask=cm)
                        tl.store(v_ptr + off, to_half_random(tl.minimum(v * vs, 65504.0), u), mask=cm)
                    else:
                        tl.store(m_ptr + off, m, mask=cm)
                        tl.store(v_ptr + off, v, mask=cm)
                    tl.store(p_ptr + off, p, mask=cm)
            if k < KK:
                off = k * D + cols
                m = tl.load(fm_ptr + off, mask=cm, other=0.0)
                v = tl.load(fv_ptr + off, mask=cm, other=0.0)
                p = tl.load(fp_ptr + off, mask=cm, other=0.0)
                m = m + w1 * (gk - m)
                v = v * b2 + w2 * (gk * gk)
                den = tl.sqrt_rn(v) * inv_c2 + eps
                p = p + neg_step * tl.div_rn(m, den)
                tl.store(fm_ptr + off, m, mask=cm)
                tl.store(fv_ptr + off, v, mask=cm)
                tl.store(fp_ptr + off, p, mask=cm)

        _KERNELS = (table_rows, bag_forward, adam_fused, head_step, prep_keys, group, krows, fq_probe,
                    table_rows_m, bag_forward_m, adam_fused_m)
    return _KERNELS


def masked_width(width: int) -> int | None:
    """Task 305 stage 4: the padded power of two for a width that is not one (the masked kernels), None for a power
    of two (the original kernels, unchanged). The width must be a multiple of 16 (whole int16 / float32 vectors)."""
    if width & (width - 1) == 0:
        return None
    if width % 16:
        raise RuntimeError("the fused FT path needs a width that is a power of two or a multiple of 16")
    return 1 << (width - 1).bit_length()


def _geom(stash):
    """Task 305: (rows per king, band rows) of the table: the shared HalfKP's unless the model put another one in
    the stash (HalfKA_hm2: 1629, 73305). The sort key layout is the same with that K (KING_SPAN stays 82)."""
    return stash.get("geom", (K, kp.VIEW_DIM))


def _fixed(stash, total, width, dev):
    """Per-shape buffers, built once."""
    k = _geom(stash)[0]
    if stash.get("total") != total or stash.get("width") != width or stash.get("k_rows") != k:
        debug, geom = stash.get("debug"), stash.get("geom")
        stash.clear()
        if geom is not None:
            stash["geom"] = geom
        edges = torch.arange(k + 2, device=dev, dtype=torch.int32) * KING_SPAN   # the K group starts, the band end
        edges[k + 1] = 2 ** 31 - 1                                               # and past every key (the row count)
        stash.update(debug=debug, total=total, width=width, k_rows=k, k_edges=edges,
                     table=torch.empty((total, width), device=dev, dtype=torch.int16), d=None)
    return stash


def flat_keys(flat, k=K, view=kp.VIEW_DIM):
    """The sort key of every (collapsed) feature row: (row % K, king) for the king band, then the other rows."""
    flat = flat.to(torch.int32)
    return torch.where(flat < view, flat.remainder(k) * KING_SPAN + flat.div(k, rounding_mode="floor"),
                       flat + (k * KING_SPAN - view))


def ft_forward(weight, factor, bias, key, own_n, opp_n, scale, lim, stash):
    """features [batch, 2 * width] (own | opp) and the clamp's gradient mask (0 / 1) of the same shape; leaves the
    occurrence lists of this batch in `stash` for adam_step. `key`: the sort keys (flat_keys / the prep kernel) of
    the batch's feature rows, own slots then opp slots, a fixed count per position. `bias`: the raw ft_bias or its
    fake-quantized value (the kernel takes its grid value either way; it shares the weight's scale and limit)."""
    width = weight.shape[1]
    k, view = _geom(stash)
    if not (weight.is_cuda and weight.dtype == torch.float32 and weight.is_contiguous() and factor.is_contiguous()
            and factor.shape == (k, width) and bias.is_contiguous()):
        raise RuntimeError("the fused FT path needs contiguous float32 CUDA tables")
    dp = masked_width(width)
    if lim > 32767:
        raise RuntimeError("the fused FT table holds int16 grid values")
    total = key.numel()
    b = total // (own_n + opp_n)
    dev = key.device
    _fixed(stash, total, width, dev)
    kernels = _kernels()
    srt, perm = torch.sort(key, stable=True)
    head = torch.ones(total, dtype=torch.bool, device=dev)
    head[1:] = srt[1:] != srt[:-1]
    gid = torch.cumsum(head, 0, dtype=torch.int32)               # 1-based index of each sorted slot's row
    n = gid[-1:]                                                 # the number of touched rows, kept on the device
    starts = torch.empty(total + 1, dtype=torch.int32, device=dev)
    rows = torch.empty(total, dtype=torch.int32, device=dev)     # only the first n entries are written and read
    inverse = torch.empty(total, dtype=torch.int32, device=dev)
    bag = torch.empty(total, dtype=torch.int32, device=dev)
    kernels[5][((total + 255) // 256,)](srt, perm, gid, starts, rows, inverse, bag, total, b * own_n, own_n, opp_n,
                                        k, KING_SPAN, k * KING_SPAN, view, B=256)
    table = stash["table"]
    if dp is None:
        kernels[0][((total + _TR - 1) // _TR,)](weight, factor, rows, n, table, k, view, float(scale), float(lim),
                                                D=width, R=_TR, num_warps=_W[0])
    else:
        kernels[8][((total + _TR - 1) // _TR,)](weight, factor, rows, n, table, k, view, float(scale), float(lim),
                                                D=width, DP=dp, R=_TR, num_warps=_W[0])
    feat = torch.empty((b, 2 * width), device=dev, dtype=torch.float32)
    inside = torch.empty((b, 2 * width), device=dev, dtype=torch.float32)
    if dp is None:
        kernels[1][(2 * b,)](table, inverse, bias, feat, inside, b * own_n, own_n, opp_n, float(scale), 1.0 / scale,
                             float(lim), D=width, num_warps=_W[1])
    else:
        kernels[9][(2 * b,)](table, inverse, bias, feat, inside, b * own_n, own_n, opp_n, float(scale), 1.0 / scale,
                             float(lim), D=width, DP=dp, num_warps=_W[1])
    # krow[k] = index of the first touched row of group k (k < K: row % K == k in the king band; K: the rest),
    # krow[K + 1] = the row count
    krow = torch.empty(k + 2, dtype=torch.int32, device=dev)
    kernels[6][((k + 2 + 255) // 256,)](torch.searchsorted(srt, stash["k_edges"]), gid, krow, total, k + 2, B=256)
    stash.update(rows=rows, starts=starts, bag=bag, krow=krow, d=None)
    return feat, inside


class FusedFT(torch.autograd.Function):
    """features [batch, 2 * width] = clamp(bag sums of the fake-quantized touched table + ft_bias, 0, 1), own | opp.

    backward: returns the bias's gradient and leaves dL/dacc in `stash` (the FT weight and the factorizer get no
    gradient from autograd; LazyFTAdam.step with fused_ft consumes the stash)."""

    @staticmethod
    def forward(ctx, weight, factor, ftb, flat, own_n, opp_n, scale, lim, stash):
        feat, ctx.inside = ft_forward(weight, factor, ftb, flat_keys(flat, *_geom(stash)), own_n, opp_n, scale, lim,
                                      stash)
        ctx.width, ctx.stash = weight.shape[1], stash
        return feat

    @staticmethod
    def backward(ctx, grad):
        d = (grad * ctx.inside).view(-1, ctx.width)              # dL/dacc, [2 * batch, width]
        ctx.stash["d"] = d
        # the factorizer's gradient and update are the Adam kernel's (adam_step)
        return None, None, d.sum(0), None, None, None, None, None, None


def _check_model(model):
    try:
        from . import nnue as N
    except ImportError:
        import nnue as N
    if N.QAT_FT_B_SCALE != N.QAT_FT_W_SCALE:
        raise RuntimeError("the fused FT path takes the bias on the weight's grid")
    if not (model.lazy_ft_adam and model.factorize and model.fake_quant and model.stacks == 1
            and model.dropout.p == 0.0 and model.training):
        raise RuntimeError("the fused training step needs a single-stack QAT model with lazy FT Adam, the "
                           "factorizer and no dropout, in training mode")
    if not hasattr(model, "_ft_stash"):
        model._ft_stash = {}
    model._ft_stash["geom"] = (model.ft_k, model.ft_view)    # Task 305 (HalfKP: (2182, 176742) as before)
    return N, model._ft_stash


def train_step(model, own_flat, own_off, opp_flat, opp_off, target):
    """Task 276: one training batch WITHOUT autograd: the fused FT forward, then one kernel for the later layers'
    forward, the wdl MSE loss (mean((sigmoid(logit) - target)^2)) and the backward pass. Sets .grad of the dense
    parameters (the factorizer is updated by adam_step) and leaves dL/dacc for LazyFTAdam.step. Returns the loss (a
    device scalar). Same mathematics as QATSharedNNUE.forward + autograd for a single-stack QAT model."""
    _check_model(model)
    with torch.no_grad():
        # Task 305: HalfKA_hm2 appends the king pair codes first (identity for HalfKP)
        own_flat, own_off, opp_flat, opp_off = model.expand_hm(own_flat, own_off, opp_flat, opp_off)
        flat = torch.cat([own_flat, opp_flat])
        if model.tied:
            flat = model.collapse_map[flat]
        b = own_off.numel()
        return _step_from_keys(model, flat_keys(flat, model.ft_k, model.ft_view), own_flat.numel() // b,
                               opp_flat.numel() // b, target)


def can_train_rows(cache, features_per_pos):
    """train_rows reads a resident compact chunk without escapes (trainer/compact_cache.py) directly."""
    return (type(cache).__name__ == "CompactCache" and getattr(cache, "escapes", 1) is None and features_per_pos == 77
            and cache.codes.is_cuda and cache.codes.dtype == torch.int16 and cache.kings.dtype == torch.uint8
            and cache.codes.is_contiguous() and cache.kings.is_contiguous() and cache.shape[1] == 77)


def train_rows(model, cache, rows, flip, mirror_perm, target):
    """train_step for positions `rows` (int64, on the device) of a resident compact chunk: one kernel decodes the
    features, applies the left-right flip (`flip`: uint8 per position, with `mirror_perm`; both None for no
    augmentation) and the tie's collapse map, and writes the sort keys."""
    _check_model(model)
    if getattr(model, "halfka_hm", False):
        raise RuntimeError("train_rows decodes shared HalfKP rows only (Task 305: HalfKA_hm2 goes through train_step)")
    try:
        from . import compact_cache as C
    except ImportError:
        import compact_cache as C
    with torch.no_grad():
        b, own_n = rows.numel(), (77 - 1) // 2 + 1
        opp_n = 77 - own_n
        key = torch.empty(b * 77, dtype=torch.int32, device=rows.device)
        mirror = mirror_perm is not None
        _kernels()[4][(b,)](cache.codes, cache.kings, rows, flip if mirror else rows, mirror_perm if mirror else rows,
                            model.collapse_map if model.tied else rows, key, b * own_n, own_n, opp_n, C.PIECES,
                            kp.VIEW_DIM, K, KING_SPAN, BAND_KEYS, 77, MIRROR=mirror, TIED=model.tied, P=128)
        return _step_from_keys(model, key, own_n, opp_n, target)


def _step_from_keys(model, key, own_n, opp_n, target):
    N, stash = _check_model(model)
    b = key.numel() // (own_n + opp_n)
    width, h0, h1 = model.feature_dim, model.hidden_dim, model.hidden_dim2
    feat, inside = ft_forward(model.feature_transform.weight, model.ft_factor, model.ft_bias, key, own_n, opp_n,
                              N.QAT_FT_W_SCALE, N.QAT_I16_LIM, stash)
    dev = feat.device
    d = torch.empty((b, 2 * width), device=dev, dtype=torch.float32)
    g0 = torch.empty((b, h0), device=dev, dtype=torch.float32)
    g1 = torch.empty((b, h1), device=dev, dtype=torch.float32)
    g2 = torch.empty((b,), device=dev, dtype=torch.float32)
    v0, v1, loss = torch.empty_like(g0), torch.empty_like(g1), torch.empty_like(g2)
    ows, obs = N.qat_out_scales(model.scale_cp)
    p0, p1 = 1 << (h0 - 1).bit_length(), 1 << (h1 - 1).bit_length()
    _kernels()[3][(b,)](
        feat, inside, model.l0.weight, model.l0.bias, model.l1.weight, model.l1.bias, model.l2.weight,
        model.l2.bias, target, d, g0, g1, g2, v0, v1, loss,
        float(N.QAT_HID_W_SCALE), 1.0 / N.QAT_HID_W_SCALE, float(N.QAT_I8_LIM),
        float(N.QAT_HID_B_SCALE), 1.0 / N.QAT_HID_B_SCALE, float(N.QAT_I32_LIM),
        float(ows), 1.0 / ows, float(obs), 1.0 / obs, float(N.QAT_ACT_SCALE), 1.0 / N.QAT_ACT_SCALE, 1.0 / b, h1,
        F=2 * width, H0=h0, P0=p0, P1=p1, num_warps=_W[3])
    model.l0.weight.grad = g0.t() @ feat
    model.l0.bias.grad = g0.sum(0)
    model.l1.weight.grad = g1.t() @ v0
    model.l1.bias.grad = g1.sum(0)
    model.l2.weight.grad = (g2 @ v1).unsqueeze(0)
    model.l2.bias.grad = g2.sum(0, keepdim=True)
    dacc = d.view(2 * b, width)
    model.ft_bias.grad = dacc.sum(0)
    stash["d"] = dacc
    if stash.get("debug"):                                      # trainer/test_ft_fused.py looks at each stage
        stash["head"] = dict(feat=feat, inside=inside, v0=v0, v1=v1, g0=g0, g1=g1, g2=g2, loss=loss, d=d)
    return loss.mean()


def adam_step(stash, ft, factor, state, group, pad_idx):
    """The fused backward + lazy Adam update of the rows of the last forward/backward, and the factorizer's (dense)
    Adam update, in one kernel. `state`: LazyFTAdam.lazy_state (step already advanced; exp_avg, exp_avg_sq and
    their factor_ counterparts)."""
    d = stash.get("d")
    if d is None:
        raise RuntimeError("the fused FT Adam step needs one fused forward and backward before it")
    stash["d"] = None
    beta1, beta2 = group["betas"]
    step = state["step"]
    half = state["exp_avg"].dtype == torch.float16
    k = factor.shape[0]                                         # Task 305: rows per king of this table
    args = (state["exp_avg"], state["exp_avg_sq"], ft, d, stash["rows"], stash["starts"], stash["bag"], stash["krow"],
            state["factor_exp_avg"], state["factor_exp_avg_sq"], factor, k, -1 if pad_idx is None else pad_idx,
            1 - beta1, beta2, 1 - beta2, 1 / math.sqrt(1 - beta2 ** step), group["eps"],
            -group["lr"] / (1 - beta1 ** step), HALF_M_SCALE, 1.0 / HALF_M_SCALE, HALF_V_SCALE, 1.0 / HALF_V_SCALE,
            (step * 0x9E3779B1) & 0x7FFFFFFF)
    dp = masked_width(ft.shape[1])
    if dp is None:
        _kernels()[2][(k + 1,)](*args, D=ft.shape[1], HALF=half, num_warps=_W[2])
    else:                                                       # Task 305 stage 4: a width that is not a power of 2
        _kernels()[10][(k + 1,)](*args, D=ft.shape[1], DP=dp, HALF=half, num_warps=_W[2])
