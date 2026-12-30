"""Task 276: the fused FT path (trainer/ft_fused.py) is the tensor-op path's mathematics (CUDA only).

Only the order of the float sums differs, so one update from the same state must agree to float rounding:
the forward features, the FT weight and its lazy moments, the factorizer, the bias and the later layers.
Rows the batch does not touch keep their bits, the frozen PAD row stays zero, and a run repeats bit for bit.
"""
from __future__ import annotations

import copy
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from trainer import kp
from trainer.binbo_to_yane import build_collapse_map
from trainer.lazy_adam import LazyFTAdam
from trainer.nnue import QATSharedNNUE

OWN_N, OPP_N = 39, 38


def make(width=64, seed=7):
    torch.manual_seed(seed)
    model = QATSharedNNUE(feature_dim=width, hidden_dim=8, hidden_dim2=96, fake_quant=True,
                          tie_collapse_map=build_collapse_map(), factorize=True, sparse_ft=True,
                          lazy_ft_adam=True).to("cuda")
    with torch.no_grad():
        model.feature_transform.weight.mul_(8.0)                 # activations on both sides of the clamp
        model.feature_transform.weight[model.pad_idx].zero_()
        model.ft_factor.normal_(0.0, 0.02)
        model.ft_bias.normal_(0.3, 0.3)
    return model


def batch(b, seed):
    g = torch.Generator().manual_seed(seed)
    own = torch.randint(0, kp.CANONICAL_SHARED_TOTAL, (b, OWN_N), generator=g)
    opp = torch.randint(0, kp.VIEW_DIM, (b, OPP_N), generator=g)
    own[:, 0] = kp.VIEW_DIM + (torch.arange(b) % 2)                      # the side features (PAD under the tie)
    own[:, 1:6] = torch.randint(0, 300, (b, 5), generator=g)             # rows shared by many positions
    opp[:, :3] = own[:, 1:4]                                             # the same row in both halves
    own[:, 6] = own[:, 7]                                                # a row twice in one bag
    target = torch.rand(b, generator=g)
    dev = "cuda"
    return (own.reshape(-1).to(dev), torch.arange(0, b * OWN_N, OWN_N, device=dev),
            opp.reshape(-1).to(dev), torch.arange(0, b * OPP_N, OPP_N, device=dev)), target.to(dev)


def prepare(model, fused):
    opt = LazyFTAdam(model, lr=1e-3, fused_ft=fused)
    model.fused_ft = fused
    torch.manual_seed(11)
    opt.lazy_state["step"] = 40                                          # mid-run moments, the same for both paths
    opt.lazy_state["exp_avg"] = torch.randn_like(model.feature_transform.weight) * 1e-4
    opt.lazy_state["exp_avg_sq"] = torch.rand_like(model.feature_transform.weight) * 1e-8
    opt.lazy_state["exp_avg"][model.pad_idx].zero_()
    opt.lazy_state["exp_avg_sq"][model.pad_idx].zero_()
    return opt


def update(model, opt, args, target):
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.mse_loss(torch.sigmoid(model(*args)), target)
    loss.backward()
    opt.step()
    return loss.detach()


def smooth(model):
    """The later layers without the activation grid (plain clamp), for comparisons that float ties would blur."""
    model._clamped_act = lambda pre: torch.clamp(pre, 0.0, 1.0)
    return model


def oracle(model, args, target, m0, v0, *, lr, step, betas=(0.9, 0.999), eps=1e-8):
    """One update's FT mathematics in float64 tensor ops (model: smooth(), float32 parameters)."""
    from trainer import nnue as N
    own_flat, own_off, opp_flat, opp_off = args
    b, width = own_off.numel(), model.feature_dim
    flat = model.collapse_map[torch.cat([own_flat, opp_flat])]
    rows, inverse = torch.unique(flat, return_inverse=True)
    weight, factor = model.feature_transform.weight.detach(), model.ft_factor.detach()
    band = rows < kp.VIEW_DIM
    t = weight[rows] + factor[rows.remainder(kp.FEATURES_PER_KING)] * band.unsqueeze(1)      # float32, as trained
    # the forward and the clamp's gradient mask are the tensor path's own float32 values (the fused kernel
    # reproduces them bit for bit, so the edges that fall on a grid point are decided the same way)
    table = N._fake_quant(t, N.QAT_FT_W_SCALE, N.QAT_I16_LIM)
    bag = torch.cat([torch.arange(b * OWN_N, device="cuda") // OWN_N * 2,
                     torch.arange(b * OPP_N, device="cuda") // OPP_N * 2 + 1])
    cut = own_flat.numel()
    ftb = N._fake_quant(model.ft_bias.detach(), N.QAT_FT_B_SCALE, N.QAT_I16_LIM)
    pre = torch.stack([F.embedding_bag(inverse[:cut], table, own_off, mode="sum") + ftb,
                       F.embedding_bag(inverse[cut:], table, opp_off, mode="sum") + ftb], dim=1).view(2 * b, width)
    inside = (pre >= 0.0) & (pre <= 1.0)
    feat = pre.clamp(0.0, 1.0).double().view(b, 2 * width).requires_grad_()
    head = smooth(copy.deepcopy(model).double())
    loss = nn.functional.mse_loss(torch.sigmoid(head.forward_output(head.forward_hidden_from_features(feat))),
                                  target.double())
    loss.backward()
    d = feat.grad.view(2 * b, width) * inside
    g = torch.zeros(rows.numel(), width, dtype=torch.float64, device="cuda").index_add_(0, inverse, d[bag])
    g[rows == model.pad_idx] = 0.0
    factor_grad = torch.zeros(kp.FEATURES_PER_KING, width, dtype=torch.float64, device="cuda").index_add_(
        0, rows[band].remainder(kp.FEATURES_PER_KING), g[band])
    keep = rows != model.pad_idx
    rows, g = rows[keep], g[keep]
    m = m0[rows].double()
    v = v0[rows].double()
    m = m + (1 - betas[0]) * (g - m)
    v = v * betas[1] + (1 - betas[1]) * g * g
    p = weight[rows].double() - lr / (1 - betas[0] ** step) * m / (v.sqrt() / (1 - betas[1] ** step) ** 0.5 + eps)
    grads = {name: head.get_parameter(name).grad for name in ("l0.weight", "l0.bias", "l1.weight", "l1.bias",
                                                               "l2.weight", "l2.bias")}
    grads["ft_bias"] = d.sum(0)
    return dict(loss=loss.item(), rows=rows, p=p, m=m, v=v, factor_grad=factor_grad, grads=grads)


def close(a, b, rtol, atol):
    return bool(torch.allclose(a, b, rtol=rtol, atol=atol))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class FusedFTTest(unittest.TestCase):
    def test_one_update_matches_the_float64_oracle(self):
        """The FT forward, its gradients and the lazy Adam update against the same mathematics written out with
        tensor ops in float64. The later layers' activation grid (a floor that float rounding decides on grid
        points) is replaced by the plain clamp on both sides, so the comparison is tight."""
        model = make()
        smooth(model)
        args, target = batch(256, 3)
        opt = prepare(model, True)
        before = model.feature_transform.weight.detach().clone()
        factor0 = model.ft_factor.detach().clone()
        m0, v0 = opt.lazy_state["exp_avg"].clone(), opt.lazy_state["exp_avg_sq"].clone()
        want = oracle(model, args, target, m0, v0, lr=1e-3, step=41)
        with torch.no_grad():                                            # the forward: the tensor path's bits
            plain = copy.deepcopy(model)
            plain.fused_ft = False
            fa = plain.forward_features(*args)
            self.assertTrue(torch.equal(model.forward_features(*args), fa))
            self.assertTrue(bool((fa == 0).any()) and bool((fa == 1).any()) and bool(((fa > 0) & (fa < 1)).any()))
        loss = update(model, opt, args, target)
        self.assertAlmostEqual(loss.item(), want["loss"], delta=1e-5 * want["loss"])
        rows = want["rows"]
        self.assertGreater(rows.numel(), 5000)
        touched = torch.zeros(before.shape[0], dtype=torch.bool, device="cuda")
        touched[rows] = True
        w, m, v = model.feature_transform.weight.detach(), opt.lazy_state["exp_avg"], opt.lazy_state["exp_avg_sq"]
        for got, old in ((w, before), (m, m0), (v, v0)):
            self.assertTrue(torch.equal(got[~touched], old[~touched]))   # untouched rows keep their bits
            self.assertFalse(bool(got[model.pad_idx].any()))             # the frozen PAD row stays zero
        step = (want["p"] - before[rows].double()).abs()
        self.assertTrue(bool(((w[rows].double() - want["p"]).abs() <= 1e-4 * step + 2.4e-7 * want["p"].abs().clamp(min=0.01)).all()))   # 2 float32 ulps
        self.assertGreater(step.max().item(), 1e-4)
        self.assertTrue(close(m[rows].double(), want["m"], 1e-4, 1e-11))
        self.assertTrue(close(v[rows].double(), want["v"], 1e-4, 1e-17))
        fg = want["factor_grad"]                                         # the factorizer: dense Adam from zero moments
        self.assertTrue(bool(fg.abs().max() > 1e-5) and bool((fg == 0).all(1).any()))
        self.assertTrue(close(opt.lazy_state["factor_exp_avg"].double(), 0.1 * fg, 1e-4, 1e-11))
        self.assertTrue(close(opt.lazy_state["factor_exp_avg_sq"].double(), 0.001 * fg * fg, 1e-4, 1e-18))
        moved = 1e-3 / (1 - 0.9 ** 41) * (0.1 * fg) / ((0.001 * fg * fg).sqrt() / (1 - 0.999 ** 41) ** 0.5 + 1e-8)
        self.assertTrue(close(model.ft_factor.detach().double(), factor0.double() - moved, 0.0, 2e-6))
        self.assertIsNone(model.ft_factor.grad)
        for name, g in want["grads"].items():
            got = model.get_parameter(name).grad.double()
            self.assertTrue(close(got, g, 1e-4, 1e-6 * g.abs().max().item()), name)

    def test_tensor_path_agrees_up_to_grid_ties_and_runs_repeat(self):
        """Against the tensor-op path itself: the forward is the same bits (so the first loss is equal); after an
        update the weights differ by the order of the gradient sums, and from then on the activation floor on grid
        points may fall the other way. Two fused runs are bit-identical."""
        runs = []
        for fused in (False, True, True):
            model = make()
            opt = LazyFTAdam(model, lr=1e-3, fused_ft=fused)             # from the start: one shared step count
            model.fused_ft = fused
            before = model.feature_transform.weight.detach().clone()
            losses = [update(model, opt, *batch(256, 20 + i)).item() for i in range(3)]
            runs.append((model.feature_transform.weight.detach().clone(), opt.lazy_state["exp_avg_sq"].clone(),
                         model.ft_factor.detach().clone(), losses))
        self.assertTrue(torch.equal(runs[1][0], runs[2][0]) and torch.equal(runs[1][1], runs[2][1])
                        and torch.equal(runs[1][2], runs[2][2]) and runs[1][3] == runs[2][3])   # deterministic
        self.assertEqual(runs[0][3][0], runs[1][3][0])                   # the first forward: the same bits
        for a, b in zip(runs[0][3], runs[1][3]):
            self.assertAlmostEqual(a, b, delta=2e-4 * abs(a))
        self.assertTrue(torch.equal((runs[0][0] != before).any(1), (runs[1][0] != before).any(1)))  # the same rows
        moved = (runs[0][0] - before).norm().item()
        self.assertLess((runs[0][0] - runs[1][0]).norm().item(), 0.2 * moved)

    def test_autograd_free_step_stage_by_stage(self):
        """train_step's later layers against the tensor ops, each stage fed with the kernel's own inputs. A floor
        (activation grid) or a clamp edge that falls exactly on a grid point is decided by float rounding in BOTH
        implementations (about 0.4% of the activations), so a small share of entries may differ by one step."""
        from trainer import ft_fused, nnue as N
        import torch.nn.functional as F
        model = make()
        with torch.no_grad():
            model.l0.bias.normal_(0.3, 0.3)
            model.l1.bias.normal_(0.3, 0.3)
        model.fused_ft = True
        model._ft_stash = {"debug": True}
        args, target = batch(256, 3)
        ref = copy.deepcopy(model)
        ref._ft_stash = {}
        loss = ft_fused.train_step(model, *args, target)
        h = model._ft_stash["head"]

        def mostly(a, b, rtol, atol, share=0.03):
            bad = (a - b).abs() > atol + rtol * b.abs()
            self.assertLessEqual(bad.float().mean().item(), share)
            return bad

        def act(pre):
            x = pre.clamp(0.0, 1.0)
            return x + (torch.floor(x * N.QAT_ACT_SCALE) / N.QAT_ACT_SCALE - x)

        with torch.no_grad():
            plain = copy.deepcopy(ref)
            plain.fused_ft = False
            self.assertTrue(torch.equal(h["feat"], plain.forward_features(*args)))        # the tensor path's bits
            w0, b0 = N._fake_quant(ref.l0.weight, 64, 127), N._fake_quant(ref.l0.bias, 64 * 127, 2 ** 31 - 1)
            w1, b1 = N._fake_quant(ref.l1.weight, 64, 127), N._fake_quant(ref.l1.bias, 64 * 127, 2 ** 31 - 1)
            ows, obs = N.qat_out_scales(ref.scale_cp)
            w2, b2 = N._fake_quant(ref.l2.weight, ows, 127), N._fake_quant(ref.l2.bias, obs, 2 ** 31 - 1)
            pre0 = F.linear(h["feat"], w0, b0)
            bad = mostly(h["v0"], act(pre0), 0.0, 1e-5)
            self.assertTrue(bool(((h["v0"] - act(pre0)).abs()[bad] < 1.01 / 127).all()))    # one grid step at most
            self.assertTrue(bool(((h["v0"] > 0) & (h["v0"] < 1)).any()))
            pre1 = F.linear(h["v0"], w1, b1)
            mostly(h["v1"], act(pre1), 0.0, 1e-5)
            pred = torch.sigmoid(F.linear(h["v1"], w2, b2).squeeze(-1))
            self.assertTrue(close(h["loss"], (pred - target) ** 2, 1e-4, 1e-9))
            g2 = 2.0 / 256 * (pred - target) * pred * (1 - pred)
            self.assertTrue(close(h["g2"], g2, 1e-4, 1e-10))
            g1 = h["g2"].unsqueeze(1) * w2 * ((pre1 >= 0) & (pre1 <= 1))
            mostly(h["g1"], g1, 1e-4, 1e-10, 0.002)
            g0 = (h["g1"] @ w1) * ((pre0 >= 0) & (pre0 <= 1))
            mostly(h["g0"], g0, 1e-4, 1e-10, 0.002)
            d = (h["g0"] @ w0) * h["inside"]
            self.assertTrue(close(h["d"], d, 1e-4, 1e-10))
            self.assertTrue(bool((h["inside"] == 0).any()) and bool((h["inside"] == 1).any()))
            grads = {"l0.weight": h["g0"].t() @ h["feat"], "l0.bias": h["g0"].sum(0),
                     "l1.weight": h["g1"].t() @ h["v0"], "l1.bias": h["g1"].sum(0),
                     "l2.weight": (h["g2"] @ h["v1"]).unsqueeze(0), "l2.bias": h["g2"].sum(0, keepdim=True),
                     "ft_bias": h["d"].view(512, -1).sum(0)}
            for name, g in grads.items():
                self.assertTrue(torch.equal(model.get_parameter(name).grad, g), name)
            self.assertTrue(close(loss, h["loss"].mean(), 1e-6, 0.0))
        # against autograd end to end: the same up to the grid-point ties
        out = nn.functional.mse_loss(torch.sigmoid(ref(*args)), target)
        out.backward()
        self.assertAlmostEqual(out.item(), loss.item(), delta=2e-4 * out.item())
        for name in grads:
            a, b = ref.get_parameter(name).grad, model.get_parameter(name).grad
            self.assertLess((a - b).norm().item(), 0.05 * a.norm().item(), name)
        self.assertIsNone(model.feature_transform.weight.grad)

    def test_autograd_free_updates_run_and_repeat(self):
        from trainer.train_nnue import run_batches
        outs = []
        for _ in range(2):
            model = make()
            opt = prepare(model, True)
            model.fused_head = True
            args, target = batch(256, 9)
            g = torch.Generator().manual_seed(1)
            idx = torch.cat([args[0].view(256, OWN_N), args[2].view(256, OPP_N)], dim=1).to("cuda")
            before = model.feature_transform.weight.detach().clone()
            loss, _ = run_batches(model, idx, target, 64, OWN_N + OPP_N, torch.arange(256), train=True,
                                  objective="wdl", criterion=nn.MSELoss(), scale_cp=600.0, optimizer=opt, gen=g,
                                  device="cuda", shared=True, async_loss=True)
            self.assertEqual(opt.lazy_state["step"], 44)
            self.assertTrue(bool((model.feature_transform.weight != before).any()))
            self.assertFalse(bool(model.feature_transform.weight[model.pad_idx].any()))
            outs.append((loss, model.feature_transform.weight.detach().clone(), model.l0.weight.detach().clone(),
                         model.ft_factor.detach().clone()))
        self.assertEqual(outs[0][0], outs[1][0])
        for a, b in zip(outs[0][1:], outs[1][1:]):
            self.assertTrue(torch.equal(a, b))

    def test_resident_chunk_path_gives_the_same_bits(self):
        """train_rows (one kernel decodes, flips and collapses a resident compact chunk's rows) against train_step
        on the tensor-decoded batch, through run_batches: the same weights bit for bit."""
        import numpy as np
        from trainer import compact_cache, mirror
        from trainer.train_nnue import run_batches
        rng = np.random.default_rng(4)
        n = 600
        kings = rng.integers(0, kp.SQUARE_NB, (n, 2))
        orig = np.empty((n, 77), dtype=np.int32)
        orig[:, :39] = kings[:, :1] * kp.FEATURES_PER_KING + rng.integers(0, kp.FEATURES_PER_KING, (n, 39))
        orig[:, 39:] = kings[:, 1:] * kp.FEATURES_PER_KING + rng.integers(0, kp.FEATURES_PER_KING, (n, 38))
        orig[:, 38] = kp.VIEW_DIM + rng.integers(0, 2, n)                # the side feature
        orig[:, 5] = orig[:, 6]                                          # a row twice in one bag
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
        outs = []
        for direct, mirrored in ((True, True), (False, True), (True, False), (False, False)):
            model = make()
            opt = prepare(model, True)
            model.fused_head = True
            src = cache if direct else type("Plain", (), dict(
                resident=True, shape=cache.shape, __getitem__=lambda self, rows: cache[rows]))()
            loss, _ = run_batches(model, src, target, 128, 77, order, train=True, objective="wdl",
                                  criterion=nn.MSELoss(), scale_cp=600.0, optimizer=opt,
                                  mirror_perm=perm if mirrored else None, gen=torch.Generator().manual_seed(8),
                                  device="cuda", shared=True, async_loss=True)
            self.assertEqual(opt.lazy_state["step"], 40 + 5)
            outs.append((loss, model.feature_transform.weight.detach().clone(), model.ft_factor.detach().clone(),
                         model.l1.weight.detach().clone(), opt.lazy_state["exp_avg"].clone()))
        for a, b in ((0, 1), (2, 3)):
            self.assertEqual(outs[a][0], outs[b][0])
            for x, y in zip(outs[a][1:], outs[b][1:]):
                self.assertTrue(torch.equal(x, y))
        self.assertFalse(torch.equal(outs[0][1], outs[2][1]))            # the flip changes the rows

    def test_half_state_rounds_the_moments_only(self):
        """--ft-state-half: the step itself uses the unrounded m and v (so p matches the oracle from float16-exact
        moments); the stored m is the nearest scaled float16, the stored v one of the two neighbours, unbiased."""
        from trainer import ft_fused
        ms, vs = ft_fused.HALF_M_SCALE, ft_fused.HALF_V_SCALE
        model = make()
        smooth(model)
        args, target = batch(256, 3)
        opt = LazyFTAdam(model, lr=1e-3, fused_ft=True, half_state=True)
        model.fused_ft = True
        torch.manual_seed(11)
        w = model.feature_transform.weight
        mh = (torch.randn_like(w) * 1e-5 * ms).half()
        vh = (torch.rand_like(w) * 1e-9 * vs).half()
        mh[model.pad_idx].zero_()
        vh[model.pad_idx].zero_()
        opt.lazy_state.update(step=40, exp_avg=mh.clone(), exp_avg_sq=vh.clone())
        before = w.detach().clone()
        want = oracle(model, args, target, mh.float() / ms, vh.float() / vs, lr=1e-3, step=41)
        update(model, opt, args, target)
        rows = want["rows"]
        self.assertEqual(opt.lazy_state["exp_avg"].dtype, torch.float16)
        step = (want["p"] - before[rows].double()).abs()
        self.assertTrue(bool(((w.detach()[rows].double() - want["p"]).abs()
                              <= 1e-4 * step + 2.4e-7 * want["p"].abs().clamp(min=0.01)).all()))
        touched = torch.zeros(before.shape[0], dtype=torch.bool, device="cuda")
        touched[rows] = True
        for got, old in ((opt.lazy_state["exp_avg"], mh), (opt.lazy_state["exp_avg_sq"], vh)):
            self.assertTrue(torch.equal(got[~touched], old[~touched]))
        m_got = opt.lazy_state["exp_avg"][rows].double() / ms
        v_got = opt.lazy_state["exp_avg_sq"][rows].double() / vs
        self.assertTrue(close(m_got, want["m"], 6e-4, 3e-3 / ms))        # half a float16 step (+ float32 cancellation)
        self.assertTrue(close(v_got, want["v"], 1.2e-3, 1e-4 / vs))      # one float16 step
        ratio = (v_got / want["v"])[want["v"] * vs > 1.0]                # unbiased: the mean ratio is 1
        self.assertGreater(ratio.numel(), 100000)
        self.assertAlmostEqual(ratio.mean().item(), 1.0, delta=2e-5)
        self.assertGreater((ratio != 1).double().mean().item(), 0.9)
        self.assertGreater(((v_got > want["v"]).double().mean() - 0.5).abs().item() * -1, -0.05)   # both neighbours
        # state round trip keeps the precision; the other precision is refused
        state = copy.deepcopy(opt.state_dict())
        again = LazyFTAdam(model, lr=1e-3, fused_ft=True, half_state=True)
        again.load_state_dict(state)
        self.assertTrue(torch.equal(again.lazy_state["exp_avg_sq"], opt.lazy_state["exp_avg_sq"]))
        self.assertEqual(again.lazy_state["factor_exp_avg"].dtype, torch.float32)
        with self.assertRaises(ValueError):
            LazyFTAdam(model, lr=1e-3, fused_ft=True).load_state_dict(state)
        with self.assertRaises(ValueError):
            LazyFTAdam(model, lr=1e-3, half_state=True)

    def test_state_does_not_cross_between_paths(self):
        model = make()
        fused = prepare(model, True)
        update(model, fused, *batch(64, 1))
        plain = LazyFTAdam(make(), lr=1e-3)
        with self.assertRaises(ValueError):
            plain.load_state_dict(copy.deepcopy(fused.state_dict()))
        other = make()
        plain = prepare(other, False)
        update(other, plain, *batch(64, 1))
        with self.assertRaises(ValueError):
            LazyFTAdam(model, lr=1e-3, fused_ft=True).load_state_dict(copy.deepcopy(plain.state_dict()))

    def test_fake_quant_rounding_of_any_size(self):
        """The kernels' fake quant against nnue._fake_quant's grid value, also for |x * scale| beyond 2**22 (an int32
        bias) and on the half-way points."""
        from trainer import ft_fused, nnue as N
        torch.manual_seed(3)
        scale, lim = float(N.QAT_HID_B_SCALE), float(N.QAT_I32_LIM)
        halves = (torch.arange(-4000, 4000, device="cuda", dtype=torch.float64) + 0.5) / scale
        big = torch.tensor([-607 + 2 ** -14, 607 - 2 ** -14, 516.1, -516.1, 800.00006, 1031.9, -1032.2, 3000.3, 1e6,
                            -1e6, 3e5, -2.7e5, 2.7e5], device="cuda", dtype=torch.float64)
        x = torch.cat([halves, big, torch.randn(5000, device="cuda", dtype=torch.float64) * 700,
                       torch.randn(5000, device="cuda", dtype=torch.float64) * 3]).float()
        out = torch.empty_like(x)
        ft_fused._kernels()[7][((x.numel() + 255) // 256,)](x, out, scale, 1.0 / scale, lim, x.numel(), B=256)
        want = torch.clamp(torch.round(x * scale), -lim, lim) / scale
        self.assertTrue(torch.equal(torch.round(out * scale), torch.round(want * scale)))
        self.assertTrue(close(out, want, 1e-6, 0.0))
        for s2, l2 in ((float(N.QAT_HID_W_SCALE), 127.0), (127.0, 32767.0)):     # the clamped int8 / int16 grids
            ft_fused._kernels()[7][((x.numel() + 255) // 256,)](x, out, s2, 1.0 / s2, l2, x.numel(), B=256)
            self.assertTrue(close(out, torch.clamp(torch.round(x * s2), -l2, l2) / s2, 1e-6, 0.0))

    def test_dropout_keeps_autograd_for_the_later_layers(self):
        from trainer.train_nnue import run_batches
        torch.manual_seed(7)
        model = QATSharedNNUE(feature_dim=64, hidden_dim=8, hidden_dim2=96, fake_quant=True, dropout=0.1,
                              tie_collapse_map=build_collapse_map(), factorize=True, sparse_ft=True,
                              lazy_ft_adam=True).to("cuda")
        opt = LazyFTAdam(model, lr=1e-3, fused_ft=True)
        model.fused_ft = model.fused_head = True
        args, target = batch(128, 9)
        idx = torch.cat([args[0].view(128, OWN_N), args[2].view(128, OPP_N)], dim=1)
        before = model.feature_transform.weight.detach().clone()
        run_batches(model, idx, target, 64, OWN_N + OPP_N, torch.arange(128), train=True, objective="wdl",
                    criterion=nn.MSELoss(), scale_cp=600.0, optimizer=opt, gen=torch.Generator().manual_seed(1),
                    device="cuda", shared=True, async_loss=True)
        self.assertEqual(opt.lazy_state["step"], 2)
        self.assertTrue(bool((model.feature_transform.weight != before).any()))

    def test_eval_forward_and_rejections(self):
        model = make()
        ref = copy.deepcopy(model)
        opt = prepare(model, True)
        args, _ = batch(64, 5)
        model.eval()
        ref.eval()
        with torch.no_grad():
            self.assertTrue(close(model(*args), ref(*args), 0.0, 1e-4))
        opt.zero_grad(set_to_none=True)
        opt.step()                                                       # nothing to do without a backward pass
        model.fused_ft = True
        plain = QATSharedNNUE(feature_dim=64, hidden_dim=8, hidden_dim2=96, fake_quant=False,
                              tie_collapse_map=build_collapse_map(), factorize=True, sparse_ft=True,
                              lazy_ft_adam=True).to("cuda")
        plain.fused_ft = True
        with self.assertRaises(RuntimeError):
            plain(*args)


if __name__ == "__main__":
    unittest.main()
