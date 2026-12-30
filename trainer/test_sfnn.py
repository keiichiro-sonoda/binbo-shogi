"""Task 305 stage 2: trainer.sfnn.QATSFNN (CPU).

- The fake-quant forward is the integer computation: on random positions with the kings on every rank group,
  experiments/net_shape/export_sfnn.py's export + gate (trainer forward == trainer/yane_sfnn.int_forward of the
  written file, exactly, all nine stacks).
- The trainer with --sfnn on the CPU PSV fixtures (trainer/test_psv_stream.py): a base from PSV chunks and a finish
  from a manifest; the stacks learn (they start equal and end apart), the export of the trained model passes the gate.
- The refusals (no --halfka-hm, a width that is not a multiple of 64).
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import torch

from trainer import halfka_hm as hm
from trainer.sfnn import STACKS, QATSFNN

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "experiments/net_shape/export_sfnn.py"


class SFNNModel(unittest.TestCase):
    def test_shapes_and_equal_stacks(self):
        torch.manual_seed(1)
        m = QATSFNN(feature_dim=128)
        self.assertEqual(tuple(m.l0w.shape), (STACKS, 16, 128))
        self.assertEqual(tuple(m.l1w.shape), (STACKS, 32, 30))
        self.assertEqual(tuple(m.l2w.shape), (STACKS, 1, 32))
        for w in (m.l0w, m.l1w, m.l2w):
            self.assertTrue(all(torch.equal(w[0], w[k]) for k in range(STACKS)))
        self.assertFalse(hasattr(m, "l0"))
        self.assertEqual(m.feature_transform.weight.shape[0], hm.HM_TOTAL + 1)
        with self.assertRaises(ValueError):
            QATSFNN(feature_dim=96)

    def test_export_matches_the_integer_forward(self):
        r = subprocess.run([sys.executable, str(TOOL), "selftest", "--fd", "128", "--n", "60"], capture_output=True,
                           text=True, cwd=REPO, env={"PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": "",
                                                      "PATH": "/usr/bin:/bin"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SFNN_EXPORT_SELFTEST_OK", r.stdout)


class SFNNTrainer(unittest.TestCase):
    def setUp(self):
        from trainer import test_psv_stream as fixtures
        self.fx = fixtures.PSVTest('test_cli_conflicts_and_decode_failure_cleanup')
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.root = self.fx.root

    def run_ok(self, out, extra, positional=True):
        code, log = self.fx.invoke(out, ['--lazy-ft-adam', *extra], positional=positional)
        self.assertEqual(code, 0, log)
        return log

    def test_base_finish_export_and_refusals(self):
        base, fin = self.root / 'base', self.root / 'fin'
        flags = ['--halfka-hm', '--sfnn', '--feature-dim', '64', '--dropout', '0']
        self.run_ok(base, ['--psv-chunks', self.fx.spec, '--val-psv', self.fx.val_psv, *flags], positional=False)
        config = json.loads((base / 'model_config.json').read_text())
        self.assertTrue(config['sfnn'] and config['halfka_hm'])
        self.assertEqual(config['feature_dim'], 64)
        ident = json.loads((base / 'history.json').read_text())['run_identity']
        self.assertTrue(ident['sfnn'] and ident['halfka_hm'])
        state = torch.load(base / 'nnue_final.pt', map_location='cpu')
        self.assertEqual(tuple(state['l0w'].shape), (STACKS, 16, 64))
        moved = [not torch.equal(state['l0w'][0], state['l0w'][k]) for k in range(1, STACKS)]
        self.assertTrue(any(moved))                                       # the stacks the positions used learned
        self.run_ok(fin, ['--manifest', self.fx.paths[0], '--init-weights', base / 'nnue_final.pt', *flags])
        ev = self.root / 'eval'
        for cmd in (['export', '--model-dir', fin, '--out', ev], ['gate', '--model-dir', fin, '--eval-dir', ev, '--n', '40']):
            r = subprocess.run([sys.executable, str(TOOL), *map(str, cmd)], capture_output=True, text=True, cwd=REPO,
                               env={"PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SFNN_GATE_OK", r.stdout)
        for extra in (['--sfnn', '--feature-dim', '64', '--dropout', '0'], ['--halfka-hm', '--sfnn', '--feature-dim', '96', '--dropout', '0']):
            code, _ = self.fx.invoke(self.root / 'bad', ['--lazy-ft-adam', *extra, '--manifest', self.fx.paths[0]])
            self.assertNotEqual(code, 0, extra)


if __name__ == "__main__":
    unittest.main()
