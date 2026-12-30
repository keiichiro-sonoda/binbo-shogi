"""Task 305: the fused FT path for the two new shapes (CUDA only): HalfKA_hm2 512 (halfka_hm=True) and HalfKP 1024.

As trainer/test_ft_fused.py's test_tensor_path_agrees_up_to_grid_ties_and_runs_repeat, from the same initial weights,
moments and batches: the first forward is the same bits on the fused and the tensor-op path, the losses of three
updates agree to the order of the float sums, the same rows move, the weights after them differ by much less than
they moved, and two fused runs are bit-identical. Also one train_step against autograd (the later layers', the FT bias's, the factorizer's and the FT rows'
gradients). The training's own paths: run_batches with the
autograd-free step (fused_head: train_step, which HalfKA_hm2 takes) against the tensor path from the same state,
and, from a resident compact chunk, the one-kernel row path (train_rows, which HalfKP 1024 takes) against train_step
on the tensor-decoded rows bit for bit (HalfKA_hm2 must take train_step there too). Run by experiments/net_shape/fused_check.py before the Task 305 run.
"""
from __future__ import annotations

import math
import unittest

import torch

from trainer import halfka_hm as hm
from trainer import kp
from trainer.binbo_to_yane import build_collapse_map
from trainer.lazy_adam import LazyFTAdam
from trainer.nnue import QATSharedNNUE
from torch import nn

from trainer.test_ft_fused import OPP_N, OWN_N, batch, prepare, update

SHAPES = {"hm512": dict(width=512, halfka_hm=True), "hp1024": dict(width=1024, halfka_hm=False)}


def make(width, halfka_hm, seed=7):
    torch.manual_seed(seed)
    extra = dict(halfka_hm=True, total_features=hm.HM_TOTAL) if halfka_hm else {}
    model = QATSharedNNUE(feature_dim=width, hidden_dim=8, hidden_dim2=96, fake_quant=True,
                          tie_collapse_map=hm.build_collapse_map() if halfka_hm else build_collapse_map(),
                          factorize=True, sparse_ft=True, lazy_ft_adam=True, **extra).to("cuda")
    with torch.no_grad():
        model.feature_transform.weight.mul_(8.0)                 # activations on both sides of the clamp
        model.feature_transform.weight[model.pad_idx].zero_()
        model.ft_factor.normal_(0.0, 0.02)
        model.ft_bias.normal_(0.3, 0.3)
    return model


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class FusedShapesTest(unittest.TestCase):
    def test_fused_agrees_with_the_tensor_path_and_repeats(self):
        for name, kw in SHAPES.items():
            with self.subTest(shape=name):
                runs = []
                for fused in (False, True, True):
                    model = make(**kw)
                    opt = LazyFTAdam(model, lr=1e-3, fused_ft=fused)
                    model.fused_ft = fused
                    before = model.feature_transform.weight.detach().clone()
                    f0 = model.ft_factor.detach().clone()
                    losses = [update(model, opt, *batch(256, 20 + i)).item() for i in range(3)]
                    runs.append((model.feature_transform.weight.detach().clone(), opt.lazy_state["exp_avg_sq"].clone(),
                                 model.ft_factor.detach().clone(), losses, before, f0))
                a, b, c = runs
                self.assertTrue(torch.equal(b[0], c[0]) and torch.equal(b[1], c[1]) and torch.equal(b[2], c[2])
                                and b[3] == c[3])                        # deterministic
                self.assertEqual(a[3][0], b[3][0])                       # the first forward: the same bits
                for x, y in zip(a[3], b[3]):
                    self.assertAlmostEqual(x, y, delta=2e-4 * abs(x))
                self.assertTrue(torch.equal((a[0] != a[4]).any(1), (b[0] != b[4]).any(1)))   # the same rows moved
                moved = (a[0] - a[4]).norm().item()
                self.assertGreater(moved, 0.0)
                self.assertLess((a[0] - b[0]).norm().item(), 0.2 * moved)
                fmoved = (a[2] - a[5]).norm().item()
                self.assertGreater(fmoved, 0.0)
                self.assertLess((a[2] - b[2]).norm().item(), 0.2 * fmoved)   # the factorizer too
                self.assertEqual(tuple(a[2].shape), (model.ft_k, kw["width"]))
                if kw["halfka_hm"]:
                    self.assertEqual(model.ft_k, hm.E_KING)
                else:
                    self.assertEqual(model.ft_k, kp.FEATURES_PER_KING)

    def _run(self, model, src, target, order, n_feat, fused, mirror_perm=None, bs=64):
        from trainer.train_nnue import run_batches
        opt = prepare(model, fused)
        model.fused_head = fused
        loss, _ = run_batches(model, src, target, bs, n_feat, order, train=True, objective="wdl",
                              criterion=nn.MSELoss(), scale_cp=600.0, optimizer=opt, mirror_perm=mirror_perm,
                              gen=torch.Generator().manual_seed(8), device="cuda", shared=True, async_loss=True)
        return float(loss), model.feature_transform.weight.detach().clone(), model.ft_factor.detach().clone(), opt, model

    def test_train_step_path_agrees_with_the_tensor_path(self):
        """After a few updates the activation floor on grid points may fall the other way on the two paths (about
        0.4% of the activations, test_ft_fused.test_autograd_free_step_stage_by_stage), so the losses are compared
        with a tolerance calibrated in the same run on HalfKP 512 (the path already in use): the new shapes' gap may
        be at most 3 times HalfKP 512's, or 0.2% of the loss. The factorizer and the later layers likewise (below)."""
        gaps, ratios = {}, {}
        for name, kw in {"ref512": dict(width=512, halfka_hm=False), **SHAPES}.items():
            with self.subTest(shape=name):
                args, target = batch(256, 9)
                idx = torch.cat([args[0].view(256, OWN_N), args[2].view(256, OPP_N)], dim=1).to("cuda")
                order = torch.arange(256)
                outs = []
                for fused in (False, True, True):
                    model = make(**kw)
                    before = model.feature_transform.weight.detach().clone()
                    f0 = model.ft_factor.detach().clone()
                    later0 = {k: v.detach().clone() for k, v in model.named_parameters() if k.startswith(("l0.", "l1.", "l2."))}
                    loss, w, f, opt, mdl = self._run(model, idx, target, order, OWN_N + OPP_N, fused)
                    self.assertEqual(opt.lazy_state["step"], 44)
                    later = {k: v.detach().clone() for k, v in mdl.named_parameters() if k in later0}
                    outs.append((loss, w, f, before, f0, later0, later, opt.lazy_state["exp_avg"].clone(),
                                 opt.lazy_state["exp_avg_sq"].clone()))
                a, b, c = outs
                self.assertEqual(b[0], c[0])
                self.assertTrue(torch.equal(b[1], c[1]) and torch.equal(b[2], c[2]))   # deterministic
                gaps[name] = abs(a[0] - b[0]) / abs(a[0])
                if name != "ref512":
                    self.assertLessEqual(gaps[name], max(3 * gaps["ref512"], 2e-3), gaps)
                self.assertTrue(torch.equal((a[1] != a[3]).any(1), (b[1] != b[3]).any(1)))
                moved = (a[1] - a[3]).norm().item()
                self.assertGreater(moved, 0.0)
                self.assertLess((a[1] - b[1]).norm().item(), 0.2 * moved)
                # The factorizer and the later layers drift further apart over the 4 updates (256 rows in 64s, from
                # step 40 to 44): on the GPU (11/30)
                # HalfKP 512, the path in use, gave 0.26-0.29 (factorizer) and 0.21-0.31 (later layers) of how far they
                # moved, over two batches, and the new shapes the same (0.28-0.30, 0.16-0.34). So, as the loss above,
                # they are held to HalfKP 512's in the same run: at most twice its ratio, and below one half.
                ratios[name] = [(a[2] - b[2]).norm().item() / (a[2] - a[4]).norm().item()]
                for k in a[5]:                                           # the later layers
                    mv = (a[6][k] - a[5][k]).norm().item()
                    self.assertGreater(mv, 0.0, k)
                    ratios[name].append((a[6][k] - b[6][k]).norm().item() / mv)
                self.assertTrue(all(math.isfinite(x) for x in ratios[name]), ratios)   # max() would hide a NaN
                self.assertLess(max(ratios[name]), 0.5, ratios)
                if name != "ref512":
                    self.assertLessEqual(ratios[name][0], 2 * ratios["ref512"][0], ratios)
                    self.assertLessEqual(max(ratios[name][1:]), 2 * max(ratios["ref512"][1:]), ratios)
                for x, y in ((a[7], b[7]), (a[8], b[8])):                # the FT's lazy Adam moments
                    self.assertLess((x - y).norm().item(), 0.2 * x.norm().item())

    def test_one_train_step_against_autograd(self):
        """One autograd-free step (train_step) on each new shape against autograd from the same state: the loss and
        the later layers' and the FT bias's gradients, as test_ft_fused.test_autograd_free_step_stage_by_stage end to
        end (norm within 2%: 0.005 at most on the GPU, 11/30, two batches), and after the fused Adam step, the
        factorizer's and the FT rows' gradients it summed. The longer comparison above can only bound the drift that 4 updates of grid-point ties
        bring: this one sees an error in a gradient's size."""
        import copy
        from trainer import ft_fused
        for name, kw in {"ref512": dict(width=512, halfka_hm=False), **SHAPES}.items():
            with self.subTest(shape=name):
                model = make(**kw)
                with torch.no_grad():
                    model.l0.bias.normal_(0.3, 0.3)
                    model.l1.bias.normal_(0.3, 0.3)
                model.fused_ft = True
                model._ft_stash = {"debug": True}
                args, target = batch(256, 3)
                ref = copy.deepcopy(model)
                ref._ft_stash = {}
                ref.fused_ft = False
                opt = LazyFTAdam(model, lr=1e-3, fused_ft=True)         # zero moments: exp_avg = 0.1 * gradient
                opt.zero_grad(set_to_none=True)
                loss = ft_fused.train_step(model, *args, target)
                out = nn.functional.mse_loss(torch.sigmoid(ref(*args)), target)
                out.backward()
                self.assertAlmostEqual(out.item(), loss.item(), delta=2e-4 * out.item())
                for k in ("l0.weight", "l0.bias", "l1.weight", "l1.bias", "l2.weight", "l2.bias", "ft_bias"):
                    a, b = ref.get_parameter(k).grad, model.get_parameter(k).grad
                    self.assertGreater(a.norm().item(), 0.0, k)
                    self.assertTrue(bool(torch.isfinite(b).all()), k)
                    self.assertLess((a - b).norm().item(), 0.02 * a.norm().item(), k)
                # the factorizer's and the FT rows' gradients, summed inside the fused Adam step:
                # one step from zero moments, its first moments / 0.1 against autograd (0.004 at most, 11/30)
                opt.step()
                wg = ref.feature_transform.weight.grad
                wg = wg.to_dense() if wg.is_sparse else wg
                for got, want, what in ((opt.lazy_state["factor_exp_avg"] / 0.1, ref.ft_factor.grad, "factor"),
                                        (opt.lazy_state["exp_avg"] / 0.1, wg, "FT rows")):
                    self.assertGreater(want.norm().item(), 0.0, what)
                    self.assertTrue(bool(torch.isfinite(got).all()), what)
                    self.assertTrue(torch.equal((got != 0).any(1), (want != 0).any(1)), what)   # the same rows
                    self.assertLess((got - want).norm().item(), 0.02 * want.norm().item(), what)

    def test_resident_rows_path_gives_the_same_bits(self):
        import numpy as np
        from trainer import compact_cache, mirror
        rng = np.random.default_rng(4)
        n = 600
        kings = rng.integers(0, kp.SQUARE_NB, (n, 2))
        orig = np.empty((n, 77), dtype=np.int32)
        orig[:, :39] = kings[:, :1] * kp.FEATURES_PER_KING + rng.integers(0, kp.FEATURES_PER_KING, (n, 39))
        orig[:, 39:] = kings[:, 1:] * kp.FEATURES_PER_KING + rng.integers(0, kp.FEATURES_PER_KING, (n, 38))
        orig[:, 38] = kp.VIEW_DIM + rng.integers(0, 2, n)
        orig[:, 5] = orig[:, 6]
        k, c, _, esc = compact_cache.encode_chunk(orig)
        self.assertEqual(len(esc), 0)
        cache = compact_cache.CompactCache.__new__(compact_cache.CompactCache)
        cache.device = torch.device("cuda")
        cache.kings = torch.from_numpy(k).to("cuda")
        cache.codes = torch.from_numpy(c.view(np.int16)).to("cuda")
        cache.shape, cache.bases, cache.escapes = (n, 77), None, None
        cache.half = torch.tensor([0] * 39 + [1] * 38, dtype=torch.long, device="cuda")
        perm = torch.from_numpy(mirror.build_mirror_perm_shared()).long().to("cuda")
        target = torch.rand(n, generator=torch.Generator().manual_seed(2)).to("cuda")
        order = torch.randperm(n, generator=torch.Generator().manual_seed(3))
        plain = type("Plain", (), dict(resident=True, shape=cache.shape, __getitem__=lambda self, rows: cache[rows]))()
        for name, kw in SHAPES.items():
            with self.subTest(shape=name):
                outs = [self._run(make(**kw), src, target, order, 77, True, perm, 128) for src in (cache, plain)]
                self.assertEqual(outs[0][0], outs[1][0])
                self.assertTrue(torch.equal(outs[0][1], outs[1][1]) and torch.equal(outs[0][2], outs[1][2]))
                self.assertTrue(torch.equal(outs[0][3].lazy_state["exp_avg"], outs[1][3].lazy_state["exp_avg"]))
                for (k, v), (_, u) in zip(outs[0][4].named_parameters(), outs[1][4].named_parameters()):
                    self.assertTrue(torch.equal(v, u), k)

    def test_sfnn_fused_agrees_with_the_tensor_path_and_repeats(self):
        """Task 307 (and stage 4's 1536): SFNN (trainer/sfnn.py; its later layers on autograd, the FT on the fused
        kernels) from the same state and batches: the first loss the same bits, three updates agree to the order of
        the sums, the same rows move, the stacks move less apart than they moved, and two fused runs are
        bit-identical. Width 512 here; 1536 (the masked kernels) is experiments/net_shape/test_fused_1536.py's."""
        from trainer.sfnn import QATSFNN
        for width in (512,):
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
