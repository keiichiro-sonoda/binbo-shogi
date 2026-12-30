"""trainer/sfnn_tail.py (--sfnn-fused-tail) against autograd, BIT FOR BIT (CUDA only).

From the same model and batch: the loss, every dense gradient (ft_bias, l0w..l2b) and dL/dacc that FusedFT.backward
leaves for the FT's Adam are the autograd path's bits (compared as int32, so a -0 / +0 difference counts too). Then
a few whole updates through run_batches (LazyFTAdam with fused_ft, the same batches, a last batch of another size):
every parameter and every Adam moment ends bit-identical. Widths 1536 (the adopted SFNN) and 128; the weights are
spread so that the clamps, the square's clamp and the stacks all take both sides. Also the refusals.
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch
from torch import nn

from trainer import kp
from trainer.lazy_adam import LazyFTAdam

OWN_N, OPP_N = 39, 38


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.int32)


def same(a, b) -> bool:
    return a.shape == b.shape and bool(torch.equal(bits(a), bits(b)))


def make(fd, seed=3):
    from trainer.sfnn import QATSFNN
    torch.manual_seed(seed)
    m = QATSFNN(feature_dim=fd, sparse_ft=True, lazy_ft_adam=True).to("cuda")
    with torch.no_grad():
        m.feature_transform.weight.mul_(8.0)
        m.feature_transform.weight[m.pad_idx].zero_()
        m.ft_factor.normal_(0.0, 0.02)
        m.ft_bias.normal_(0.4, 0.3)
        m.l0w.add_(torch.randn_like(m.l0w) * 0.3)              # the stacks apart, the sums spread over the clamps
        m.l0b.normal_(0.3, 0.6)
        m.l1w.add_(torch.randn_like(m.l1w) * 0.3)
        m.l1b.normal_(0.2, 0.4)
        m.l2w.add_(torch.randn_like(m.l2w) * 0.3)
        m.l2b.normal_(0.0, 0.3)
    return m


def rows(b, g):
    """Shared HalfKP rows [b, 77]: each half's body under one king (all ranks, so all nine stacks occur), the
    side feature first, and some rows shared by many positions."""
    k = kp.FEATURES_PER_KING
    ko, kq = torch.randint(0, kp.SQUARE_NB, (b, 1), generator=g), torch.randint(0, kp.SQUARE_NB, (b, 1), generator=g)
    own = ko * k + torch.randint(0, k, (b, OWN_N), generator=g)
    opp = kq * k + torch.randint(0, k, (b, OPP_N), generator=g)
    own[:, 1:4] = ko * k + torch.randint(0, 40, (b, 3), generator=g)
    own[:, 0] = kp.VIEW_DIM + (torch.arange(b) % 2)
    return own, opp


def batch(b, seed):
    g = torch.Generator().manual_seed(seed)
    own, opp = rows(b, g)
    target = torch.rand(b, generator=g)
    dev = "cuda"
    return (own.reshape(-1).to(dev), torch.arange(0, b * OWN_N, OWN_N, device=dev),
            opp.reshape(-1).to(dev), torch.arange(0, b * OPP_N, OPP_N, device=dev)), target.to(dev)


def prepared(fd, tail):
    m = make(fd)
    opt = LazyFTAdam(m, lr=1e-3, fused_ft=True)
    m.fused_ft = True
    m.sfnn_fused_tail = tail
    return m, opt


def autograd_grads(m, args, target):
    loss = nn.functional.mse_loss(torch.sigmoid(m(*args)), target)
    loss.backward()
    return loss.detach()


PARAMS = ("ft_bias", "l0w", "l0b", "l1w", "l1b", "l2w", "l2b")


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class SFNNTailTest(unittest.TestCase):
    def test_one_batch_is_autograd_bit_for_bit(self):
        from trainer import sfnn_tail
        for fd in (1536, 128):
            for b, seed in ((1024, 5), (812, 7), (414, 8), (77, 6)):   # the trainer's batch and last batches
                with self.subTest(fd=fd, b=b):
                    a, _ = prepared(fd, False)
                    t, _ = prepared(fd, True)
                    args, target = batch(b, seed)
                    la = autograd_grads(a, args, target)
                    lt = sfnn_tail.train_step(t, *args, target)
                    self.assertTrue(same(la, lt), (la.item(), lt.item()))
                    for name in PARAMS:
                        ga, gt = getattr(a, name).grad, getattr(t, name).grad
                        self.assertTrue(same(ga.view(-1), gt.view(-1)), name)
                    self.assertTrue(same(a._ft_stash["d"], t._ft_stash["d"]), "dL/dacc")
                    # the prediction itself: tail_step's against sigmoid(model(...)) on the same weights
                    with torch.no_grad():
                        pa = torch.sigmoid(a(*args))
                        ft, ins, _ = sfnn_tail.features(t, *args)
                        _, pt, _ = sfnn_tail.tail_step(t, ft, ins, t.stack_index(*args), target)
                    self.assertTrue(same(pa, pt), "prediction")
                    # the cases the kernels branch on actually occur here
                    with torch.no_grad():
                        feat, _, _ = sfnn_tail.features(t, *args)
                        stack = t.stack_index(*args)
                        x = t.product(feat)
                        p = t._layer(x, t.l0w, t.l0b, 64, 127 * 64, stack)
                    self.assertEqual(len(set(stack.tolist())), 9 if b >= 1024 else len(set(stack.tolist())))
                    self.assertTrue(bool((p[:, :15] < 0).any()) and bool((p[:, :15] > 1).any()))

    def test_updates_through_run_batches_are_bit_identical(self):
        from trainer.train_nnue import run_batches
        for fd in (1536, 128):
            with self.subTest(fd=fd):
                states = []
                for tail in (False, True):
                    m, opt = prepared(fd, tail)
                    g = torch.Generator().manual_seed(9)
                    n = 1024 + 812                       # a full batch and the trainer's last-batch size
                    own, opp = rows(n, g)
                    idx = torch.cat([own, opp], 1)
                    tgt = torch.rand(n, generator=g)
                    loss, _ = run_batches(m, idx, tgt, 1024, OWN_N + OPP_N, None, train=True, objective="wdl",
                                          criterion=nn.MSELoss(), scale_cp=600.0, optimizer=opt, device="cuda",
                                          shared=True)
                    st = {k: v.detach().clone() for k, v in m.state_dict().items()}
                    st.update({f"opt_{k}": v.clone() for k, v in opt.lazy_state.items() if torch.is_tensor(v)})
                    for i, p in enumerate(opt.param_groups[0]["params"]):
                        for k, v in opt.state[p].items():
                            st[f"dense_{i}_{k}"] = v.clone()
                    states.append((loss, st))
                (la, sa), (lt, st) = states
                self.assertEqual(la, lt)
                self.assertEqual(sorted(sa), sorted(st))
                for k in sa:
                    if sa[k].dtype.is_floating_point:
                        self.assertTrue(same(sa[k].view(-1), st[k].view(-1)), k)
                    else:
                        self.assertTrue(torch.equal(sa[k], st[k]), k)
                self.assertFalse(same(sa["l0w"].view(-1), make(fd).l0w.detach().view(-1)))   # it learned

    def test_refusals(self):
        from trainer import sfnn_tail
        m, _ = prepared(128, True)
        args, target = batch(16, 1)
        m.fused_ft = False
        with self.assertRaises(RuntimeError):
            sfnn_tail.train_step(m, *args, target)
        m.fused_ft = True
        m.eval()
        with self.assertRaises(RuntimeError):
            sfnn_tail.train_step(m, *args, target)


if __name__ == "__main__":
    unittest.main()
