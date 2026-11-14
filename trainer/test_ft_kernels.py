"""Task 271: the one-kernel touched-row table must give the SAME BITS, forward and backward (CUDA only)."""
from __future__ import annotations

import unittest

import torch
from torch.nn import functional as F

from trainer import kp, nnue
from trainer.ft_kernels import TouchedTable
from trainer.test_lazy_adam_kernel import same_bits


def reference(weight, factor, rows):
    w = F.embedding(rows, weight, sparse=True)
    w = w + F.embedding(rows.remainder(kp.FEATURES_PER_KING), factor) * (rows < kp.VIEW_DIM).unsqueeze(1)
    w = nnue._fake_quant(w, nnue.QAT_FT_W_SCALE, nnue.QAT_I16_LIM)
    return torch.cat([w, w.new_zeros((1, w.shape[1]))])


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TouchedTableTest(unittest.TestCase):
    def tables(self, width=512):
        torch.manual_seed(5)
        total = kp.CANONICAL_SHARED_TOTAL + 1
        weight = torch.randn(total, width, device="cuda") * 0.05
        factor = torch.randn(kp.FEATURES_PER_KING, width, device="cuda") * 0.02
        grid = nnue.QAT_FT_W_SCALE * 2
        with torch.no_grad():
            weight[:2000] = torch.round(weight[:2000] * grid) / grid      # on and next to the half-way points
            factor[:, :64] = torch.round(factor[:, :64] * grid) / grid
            weight[2000:2100] *= 6000                                      # around and beyond the clamp
            weight[2100:2200, ::2] = 0.0
            weight[2200:2300, ::2] = -0.0
            weight[2300:2400] *= 1e-38                                     # subnormal
            weight[2400:2420, ::7] = float("inf")
            weight[2420:2440, ::7] = float("-inf")
            weight[2440:2460, ::7] = float("nan")
            weight[2460:2480] *= 1e9                                       # |t * scale| far above 2**22
            weight[-3:] = torch.randn(3, width, device="cuda")             # rows at and above VIEW_DIM (no factor)
        rows = torch.unique(torch.cat([torch.arange(2500, device="cuda"),
                                       torch.randint(0, total, (12000,), device="cuda"),
                                       torch.arange(total - 3, total, device="cuda")]))
        return weight.requires_grad_(), factor.requires_grad_(), rows

    def test_forward_and_backward_bits(self):
        weight, factor, rows = self.tables()
        self.assertTrue(bool((rows >= kp.VIEW_DIM).any()) and bool((rows < kp.VIEW_DIM).any()))
        a = reference(weight, factor, rows)
        b = TouchedTable.apply(weight, factor, rows, nnue.QAT_FT_W_SCALE, nnue.QAT_I16_LIM)
        self.assertTrue(same_bits(a.detach(), b.detach()))
        self.assertTrue(bool(torch.isnan(a).any()))
        upstream = torch.randn_like(a) * 1e-3
        upstream[::3, ::2] = 0.0
        upstream[1::3, ::2] = -0.0
        grads = []
        for out in (a, b):
            weight.grad = factor.grad = None
            out.backward(upstream)
            grads.append((weight.grad._indices().clone(), weight.grad._values().clone(), factor.grad.clone()))
        self.assertTrue(torch.equal(grads[0][0], grads[1][0]))
        self.assertTrue(same_bits(grads[0][1], grads[1][1]))
        self.assertTrue(same_bits(grads[0][2], grads[1][2]))

    def test_empty_and_rejections(self):
        weight, factor, rows = self.tables()
        out = TouchedTable.apply(weight, factor, rows[:0], nnue.QAT_FT_W_SCALE, nnue.QAT_I16_LIM)
        self.assertEqual(tuple(out.shape), (1, weight.shape[1]))
        self.assertFalse(bool(out.any()))
        with self.assertRaises(RuntimeError):
            TouchedTable.apply(weight[:, :7].contiguous(), factor[:, :7].contiguous(), rows,
                               nnue.QAT_FT_W_SCALE, nnue.QAT_I16_LIM)
        with self.assertRaises(RuntimeError):
            TouchedTable.apply(weight.cpu(), factor.cpu(), rows.cpu(), nnue.QAT_FT_W_SCALE, nnue.QAT_I16_LIM)


if __name__ == "__main__":
    unittest.main()
