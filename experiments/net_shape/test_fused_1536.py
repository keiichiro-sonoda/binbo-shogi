"""Task 305 stage 4 (Task 309): the fused FT path at a width that is not a power of two (1536: the masked kernels of
trainer/ft_fused.py), CUDA only. Here, not under trainer/, and apart from the smaller shapes' tests, so that Tasks 305 / 307's GPU check
(fused_check.py without S15) does not depend on it; fused_check.py runs this module only with
--kinds including S15."""
from __future__ import annotations

import unittest

import torch

from trainer.lazy_adam import LazyFTAdam
from trainer.test_ft_fused import batch, update
from trainer.test_ft_fused_shapes import make


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class Fused1536Test(unittest.TestCase):
    def test_width_1536_masked_kernels(self):
        """Task 305 stage 4: a width that is not a power of two (1536) takes the masked kernels: HalfKP 1536 and
        HalfKA_hm2 1536 from the same state and batches agree with the tensor path (first forward the same bits, three
        updates to the order of the sums), the same rows move, and two fused runs are bit-identical."""
        from trainer.ft_fused import masked_width
        self.assertIsNone(masked_width(512))
        self.assertIsNone(masked_width(1024))
        self.assertIsNone(masked_width(64))
        self.assertEqual(masked_width(1536), 2048)
        self.assertEqual(masked_width(768), 1024)
        for name, kw in {"hp1536": dict(width=1536, halfka_hm=False), "hm1536": dict(width=1536, halfka_hm=True)}.items():
            with self.subTest(shape=name):
                runs = []
                for fused in (False, True, True):
                    model = make(**kw)
                    opt = LazyFTAdam(model, lr=1e-3, fused_ft=fused)
                    model.fused_ft = fused
                    before = model.feature_transform.weight.detach().clone()
                    losses = [update(model, opt, *batch(128, 30 + i)).item() for i in range(3)]
                    runs.append((model.feature_transform.weight.detach().clone(), model.ft_factor.detach().clone(),
                                 losses, before))
                a, b, c = runs
                self.assertTrue(torch.equal(b[0], c[0]) and torch.equal(b[1], c[1]) and b[2] == c[2])
                self.assertEqual(a[2][0], b[2][0])
                for x, y in zip(a[2], b[2]):
                    self.assertAlmostEqual(x, y, delta=2e-4 * abs(x))
                self.assertTrue(torch.equal((a[0] != a[3]).any(1), (b[0] != b[3]).any(1)))
                moved = (a[0] - a[3]).norm().item()
                self.assertGreater(moved, 0.0)
                self.assertLess((a[0] - b[0]).norm().item(), 0.2 * moved)

    def test_sfnn_1536_fused_agrees_with_the_tensor_path_and_repeats(self):
        """Task 307 (and stage 4's 1536): SFNN (sfnn.py; its later layers on autograd, the FT on the fused
        kernels) from the same state and batches: the first loss the same bits, three updates agree to the order of
        the sums, the same rows move, the stacks move less apart than they moved, and two fused runs are
        bit-identical. Width 1536 here (the masked kernels)."""
        from trainer.sfnn import QATSFNN
        for width in (1536,):
            with self.subTest(width=width):
                runs = []
                for fused in (False, True, True):
                    torch.manual_seed(7)
                    model = QATSFNN(feature_dim=width, fake_quant=True, factorize=True, sparse_ft=True,
                                    lazy_ft_adam=True).to("cuda")
                    with torch.no_grad():
                        model.feature_transform.weight.mul_(8.0)
                        model.feature_transform.weight[model.pad_idx].zero_()
                        model.ft_factor.normal_(0.0, 0.02)
                        model.ft_bias.normal_(0.3, 0.3)
                    opt = LazyFTAdam(model, lr=1e-3, fused_ft=fused)
                    model.fused_ft = fused
                    model.fused_head = False
                    before = model.feature_transform.weight.detach().clone()
                    l0 = model.l0w.detach().clone()
                    losses = [update(model, opt, *batch(256, 20 + i)).item() for i in range(3)]
                    runs.append((model.feature_transform.weight.detach().clone(), model.l0w.detach().clone(),
                                 model.ft_factor.detach().clone(), losses, before, l0))
                a, b, c = runs
                self.assertTrue(torch.equal(b[0], c[0]) and torch.equal(b[1], c[1]) and torch.equal(b[2], c[2])
                                and b[3] == c[3])
                self.assertEqual(a[3][0], b[3][0])                       # the first forward: the same bits
                for x, y in zip(a[3], b[3]):
                    self.assertLessEqual(abs(x - y), 2e-3 * abs(x))
                self.assertTrue(torch.equal((a[0] != a[4]).any(1), (b[0] != b[4]).any(1)))
                moved = (a[0] - a[4]).norm().item()
                self.assertGreater(moved, 0.0)
                self.assertLess((a[0] - b[0]).norm().item(), 0.2 * moved)
                lmoved = (a[1] - a[5]).norm().item()
                self.assertGreater(lmoved, 0.0)
                self.assertLess((a[1] - b[1]).norm().item(), 0.2 * lmoved)


if __name__ == "__main__":
    unittest.main()
