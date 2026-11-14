"""Task 271: the one-kernel lazy FT step must give the SAME BITS as the tensor-op step (CUDA only)."""
from __future__ import annotations

import unittest

import torch
from torch import nn

from trainer.lazy_adam import LazyFTAdam


def same_bits(a, b):
    """Bit-for-bit equal (so +0.0 != -0.0), except that a NaN only has to be a NaN on both sides."""
    nan = torch.isnan(a)
    return bool(torch.equal(nan, torch.isnan(b))
                and torch.equal(a.view(torch.int32)[~nan], b.view(torch.int32)[~nan]))


class Table(nn.Module):
    def __init__(self, rows, width):
        super().__init__()
        self.feature_transform = nn.Embedding(rows, width)
        self.bias = nn.Parameter(torch.zeros(width))


def gradients(steps, rows, width, touched):
    """Sparse unique-row gradients covering ordinary values and the edges: one row, exact zeros, -0.0, subnormal
    and huge magnitudes."""
    gen = torch.Generator(device="cuda").manual_seed(272)
    out = []
    for step in range(steps):
        n = 1 if step == 5 else touched
        idx = torch.randperm(rows, device="cuda", generator=gen)[:n].sort().values
        scale = 10.0 ** (step % 11 - 9)
        values = torch.randn(n, width, device="cuda", generator=gen) * scale
        if step % 7 == 0:
            values[:, ::3] = 0.0
        if step % 7 == 1:
            values[:, 1::3] = -0.0
        if step % 13 == 2:
            values[:, 2::5] *= 1e-38          # subnormal gradients, their squares underflow to 0
        if step % 13 == 3:
            values[:, 3::5] *= 1e12           # large gradients
        if step % 17 == 4:
            values[0, ::2] = 2e19             # g * g overflows to inf
        out.append((idx, values))
    return out


def run(kernel, grads, rows, width, *, betas=(0.9, 0.999), lr=6e-5, switch_at=None, lr_zero_at=None, jump_at=None):
    torch.manual_seed(271)
    model = Table(rows, width).cuda()
    with torch.no_grad():
        model.feature_transform.weight[::5, ::4] = 0.0
        model.feature_transform.weight[1::5, ::4] = -0.0
        model.feature_transform.weight[2::5, 1::4] *= 1e-38
    opt = LazyFTAdam(model, lr=lr, betas=betas, row_kernel=kernel)
    for step, (idx, values) in enumerate(grads):
        if step == switch_at:                 # resume in the OTHER path from a saved optimizer state
            state = opt.state_dict()
            opt = LazyFTAdam(model, lr=lr, betas=betas, row_kernel=not opt.row_kernel)
            opt.load_state_dict(state)
        if step == lr_zero_at:
            opt.param_groups[0]["lr"] = 0.0
        if lr_zero_at is not None and step == lr_zero_at + 10:
            opt.param_groups[0]["lr"] = lr / 3
        if step == jump_at:
            opt.lazy_state["step"] = 10 ** 7   # both bias corrections are exactly 1 from here
        opt.zero_grad()
        model.feature_transform.weight.grad = torch.sparse_coo_tensor(idx.unsqueeze(0), values, (rows, width))
        model.bias.grad = torch.ones_like(model.bias)
        opt.step()
    state = opt.lazy_state
    return model.feature_transform.weight.detach(), state["exp_avg"], state["exp_avg_sq"], state["step"]


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class RowKernelTest(unittest.TestCase):
    ROWS, WIDTH, TOUCHED = 20000, 512, 3000

    def compare(self, steps=300, **kw):
        grads = gradients(steps, self.ROWS, self.WIDTH, self.TOUCHED)
        a = run(False, grads, self.ROWS, self.WIDTH, **kw)
        b = run(True, grads, self.ROWS, self.WIDTH, **kw)
        self.assertEqual(a[3], b[3])
        for x, y, name in zip(a, b, ("weight", "exp_avg", "exp_avg_sq")):
            self.assertTrue(same_bits(x, y), name)
        return a

    def test_bit_identical(self):
        weight, _, second, _ = self.compare()
        self.assertTrue(bool(torch.isinf(second).any()))        # the overflowing gradients did reach the state
        self.assertTrue(bool(torch.isfinite(weight).all()))

    def test_lr_zero_schedule_and_saturated_bias_correction(self):
        self.compare(lr_zero_at=100, jump_at=200)

    def test_nan_from_beta2_zero(self):
        # v = 0 * inf = NaN on the second touch: the tensor path gives NaN weights and so must the kernel
        weight = self.compare(steps=60, betas=(0.9, 0.0))[0]
        self.assertTrue(bool(torch.isnan(weight).any()))

    def test_small_beta2(self):
        self.compare(steps=60, betas=(0.9, 1e-3))    # float32(1 - beta2) just below 1: the ordinary addcmul_ FMA
        self.compare(steps=60, betas=(0.9, 1e-8))    # float32(1 - beta2) == 1: addcmul_'s fma(g, g, v)

    def test_beta2_tiny_two_updates(self):
        # the reviewer's case: the same row gets 10000 and then float32(0.149); fma(g, g, v) and
        # fma(1, g * g, v) differ in the last bit of exp_avg_sq
        for kernel in (False, True):
            model = Table(4, 8).cuda()
            opt = LazyFTAdam(model, betas=(0.9, 1e-8), row_kernel=kernel)
            for value in (10000.0, 0.149):
                opt.zero_grad()
                model.feature_transform.weight.grad = torch.sparse_coo_tensor(
                    torch.tensor([[2]], device="cuda"), torch.full((1, 8), value, device="cuda"), (4, 8))
                opt.step()
            bits = opt.lazy_state["exp_avg_sq"][2].view(torch.int32)
            if kernel:
                self.assertTrue(torch.equal(bits, expected))
            else:
                expected = bits.clone()

    def test_resume_across_paths(self):
        grads = gradients(120, self.ROWS, self.WIDTH, self.TOUCHED)
        straight = run(False, grads, self.ROWS, self.WIDTH)
        for first in (False, True):
            crossed = run(first, grads, self.ROWS, self.WIDTH, switch_at=60)
            self.assertEqual(straight[3], crossed[3])
            for x, y, name in zip(straight, crossed, ("weight", "exp_avg", "exp_avg_sq")):
                self.assertTrue(same_bits(x, y), f"{name} first={first}")

    def test_rejections(self):
        def one_step(width, **kw):
            model = Table(10, width).cuda()
            opt = LazyFTAdam(model, row_kernel=True, **kw)
            model.feature_transform.weight.grad = torch.sparse_coo_tensor(
                torch.tensor([[1]], device="cuda"), torch.ones(1, width, device="cuda"), (10, width))
            opt.step()
        with self.assertRaises(RuntimeError):
            one_step(7)                          # width not a power of two
        with self.assertRaises(RuntimeError):
            one_step(8, betas=(0.5, 0.999))      # lerp_ would use its other formula
        one_step(8)


if __name__ == "__main__":
    unittest.main()
