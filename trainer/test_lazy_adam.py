"""Task 199: CPU-only Adam oracle and complete trainer/resume regression gates."""
from __future__ import annotations

import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='2')
import copy
import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from trainer import test_psv_stream as fixtures
from trainer.lazy_adam import LazyFTAdam
from trainer.nnue import QATSharedNNUE
from trainer.export_nnue import export_qat

torch.set_num_threads(2)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_transform = nn.Embedding(19, 7)
        self.bias = nn.Parameter(torch.zeros(7))


class AdamTest(unittest.TestCase):
    def setUp(self):
        self.cuda = patch.object(torch.cuda, 'is_available', return_value=False)
        self.cuda.start()
        self.addCleanup(self.cuda.stop)

    def test_all_rows_dense_oracle(self):
        # Small gradients + non-default epsilon detect a misplaced epsilon.
        for fused in (False, True):
            torch.manual_seed(199)
            dense = Tiny()
            lazy = copy.deepcopy(dense)
            options = dict(lr=.001, betas=(.83, .97), eps=1e-5, fused=fused)
            a, b = torch.optim.Adam(dense.parameters(), **options), LazyFTAdam(lazy, **options)
            rows = torch.arange(19)
            for step in range(60):
                g = torch.randn(19, 7) * (1e-4 if step % 2 else .1)
                for model, opt, sparse in ((dense, a, False), (lazy, b, True)):
                    opt.param_groups[0]['lr'] = .001 * (1 - step / 60)
                    opt.zero_grad(set_to_none=True)
                    (F.embedding(rows, model.feature_transform.weight, sparse=sparse) * g
                     + model.bias * g).sum().backward()
                    opt.step()
            diff = (dense.feature_transform.weight - lazy.feature_transform.weight).abs().max().item()
            print(f'all-rows vs dense Adam fused={fused}: max_abs_diff={diff:.12g}')
            if not fused:
                self.assertEqual(diff, 0.)
            else:
                self.assertLessEqual(diff, 5e-7)
            self.assertTrue(torch.equal(dense.bias, lazy.bias))

    def test_untouched_moments_weights_global_step_and_resume(self):
        torch.manual_seed(199)
        model = Tiny()
        opt = LazyFTAdam(model, lr=.003, betas=(.8, .95), eps=1e-6)
        plans = [[0, 1], [1, 4], [4, 7], [0, 7]]
        reference = model.feature_transform.weight[0].detach().double().clone()
        m, v = torch.zeros(7, dtype=torch.float64), torch.zeros(7, dtype=torch.float64)
        for step, ids in enumerate(plans, 1):
            rows = torch.tensor(ids)
            g = torch.full((2, 7), step * .01)
            before = model.feature_transform.weight.detach().clone()
            moments = {k: t.clone() for k, t in opt.lazy_state.items() if isinstance(t, torch.Tensor)}
            opt.zero_grad()
            (F.embedding(rows, model.feature_transform.weight, sparse=True) * g).sum().backward()
            opt.step()
            untouched = torch.ones(19, dtype=torch.bool); untouched[rows] = False
            self.assertTrue(torch.equal(before[untouched], model.feature_transform.weight[untouched]))
            for key, old in moments.items():
                self.assertTrue(torch.equal(old[untouched], opt.lazy_state[key][untouched]))
            if 0 in ids:
                grad = g[0].double()
                m = .8 * m + .2 * grad
                v = .95 * v + .05 * grad.square()
                reference -= .003 * (m / (1 - .8**step)) / ((v / (1 - .95**step)).sqrt() + 1e-6)
            torch.testing.assert_close(model.feature_transform.weight[0].double(), reference,
                                       rtol=0, atol=2e-7)
            # Serialize/load every update, including moments on unvisited rows.
            buf = io.BytesIO()
            torch.save((model.state_dict(), opt.state_dict()), buf); buf.seek(0)
            weights, state = torch.load(buf, weights_only=False)
            restored = Tiny(); restored.load_state_dict(weights)
            resumed = LazyFTAdam(restored); resumed.load_state_dict(state)
            opt.zero_grad(); resumed.zero_grad()
            for net, optimizer in ((model, opt), (restored, resumed)):
                (F.embedding(rows, net.feature_transform.weight, sparse=True) * g).sum().backward()
                optimizer.step()
            self.assertTrue(torch.equal(model.feature_transform.weight, restored.feature_transform.weight))
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                self.assertTrue(torch.equal(torch.as_tensor(opt.lazy_state[key]),
                                            torch.as_tensor(resumed.lazy_state[key])))
            # Return to the original trajectory for the independent scalar oracle.
            model.load_state_dict(weights); opt.load_state_dict(state)

    def test_qat_tied_factorized_gradient_matches_existing_fast(self):
        from trainer.binbo_to_yane import build_collapse_map
        from trainer import kp
        for tied in (False, True):
            for quant in (False, True):
                torch.manual_seed(199)
                dense = QATSharedNNUE(feature_dim=3, hidden_dim=4, sparse_ft=True,
                                      factorize=True, fake_quant=quant,
                                      tie_collapse_map=build_collapse_map() if tied else None)
                lazy = copy.deepcopy(dense); lazy.lazy_ft_adam = True
                own = torch.tensor([12, 12, 2500, kp.VIEW_DIM, 2500, kp.VIEW_DIM+1])
                opp = torch.tensor([12, 2500, 12, 2500])
                args = own, torch.tensor([0, 3]), opp, torch.tensor([0, 2])
                a, b = dense(*args), lazy(*args)
                self.assertTrue(torch.equal(a, b))
                a.sum().backward(); b.sum().backward()
                grad = lazy.feature_transform.weight.grad
                rows = grad._indices()[0]
                expected = torch.unique(lazy.collapse_map[torch.cat([own, opp])] if tied
                                        else torch.cat([own, opp]))
                self.assertTrue(torch.equal(rows, expected))
                self.assertEqual(grad._nnz(), len(expected))
                self.assertTrue(torch.equal(grad.to_dense(), dense.feature_transform.weight.grad))
                for (name, p), (_, q) in zip(dense.named_parameters(), lazy.named_parameters()):
                    if name != 'feature_transform.weight':
                        self.assertFalse(q.grad.is_sparse)
                        self.assertTrue(torch.equal(p.grad, q.grad), name)


class LazyTrainerTest(fixtures.PSVTest):
    """Reuse cp/wdl, mirror/tie/factorizer/dropout, source modes and LR/resume gates."""

    def invoke(self, out, extra=(), **kw):
        return super().invoke(out, ['--lazy-ft-adam', *getattr(self, 'recipe', []), *extra], **kw)

    def test_wdl_resume(self):
        self.recipe = ['--objective', 'wdl', '--wdl-lambda', '.7']
        self.test_resume_exact_at_boundaries_mid_chunk_and_after_cap()

    def test_benchmark_cpu_smoke(self):
        import sys
        from trainer import bench_lazy_adam
        for objective in ('cp', 'wdl'):
            log = io.StringIO()
            with patch.object(sys, 'argv', ['bench', '--psv', str(self.psv), '--steps', '4',
                                           '--warmup', '1', '--batch-size', '2', '--feature-dim', '2',
                                           '--hidden-dim', '2', '--device', 'cpu', '--objective', objective]), \
                    patch.object(torch.cuda, 'is_available', return_value=False), \
                    patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError('CUDA initialized')), \
                    contextlib.redirect_stdout(log):
                self.assertEqual(bench_lazy_adam.main(), 0)
            for phrase in ('dense: rows/s=', 'lazy: rows/s=', 'loss windows', 'lazy/dense speedup='):
                self.assertIn(phrase, log.getvalue())

    def assert_training_equal(self, out1, out2):
        super().assert_training_equal(out1, out2)
        paths = [p / 'train_state.pt' for p in (out1, out2)]
        if all(p.exists() for p in paths):
            states = [torch.load(p, weights_only=False) for p in paths]
            a, b = [s['optimizer']['lazy_ft'] for s in states]
            for state in states:
                self.assertEqual(state['updates'], state['optimizer']['lazy_ft']['step'])
            for key in a:
                self.assertTrue(torch.equal(torch.as_tensor(a[key]), torch.as_tensor(b[key])), key)

    def test_single_manifest_compact_psv_and_export(self):
        common = ['--max-steps', '6', '--lr-schedule', 'wsd', '--resume']
        outputs = [self.root / name for name in ('one-manifest', 'one-compact', 'one-psv')]
        for out, source in zip(outputs, (['--manifest', self.paths[0]],
                                         ['--compact-cache', self.parts[0]['compact']],
                                         ['--psv-chunks', f'{self.psv}:0:7'])):
            self.ok(out, [*source, *common])
        for name in ('nnue_final.pt', 'nnue_best.pt', 'model_config.json'):
            self.assertEqual(len({(out / name).read_bytes() for out in outputs}), 1, name)
        import json
        for out in outputs:
            config = json.loads((out / 'model_config.json').read_text())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(export_qat(SimpleNamespace(model_dir=str(out), weights='nnue_final.pt',
                                                           out='nnue.bin'), config), 0)
        self.assertEqual(len({(out / 'nnue.bin').read_bytes() for out in outputs}), 1)

    def test_cli_requirements_and_optimizer_switch_rejected(self):
        # The helper includes --fast, so invoke main directly for its missing case.
        import sys
        from trainer import train_nnue
        with patch.object(sys, 'argv', ['trainer', '--lazy-ft-adam']), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                train_nnue.main()
        self.assertEqual(error.exception.code, 2)
        code, log = self.invoke(self.root / 'bad-decay', ['--weight-decay', '.01'])
        self.assertEqual(code, 2, log)
        code, log = self.invoke(self.root / 'bad-kpp', ['--kpp-zone'])
        self.assertEqual(code, 2, log)
        out = self.root / 'switch'
        common = ['--compact-cache', self.parts[0]['compact'], '--resume']
        self.ok(out, common)
        with self.assertRaisesRegex(ValueError, 'optimizer changed'):
            fixtures.PSVTest.invoke(self, out, common)


if __name__ == '__main__':
    unittest.main()
