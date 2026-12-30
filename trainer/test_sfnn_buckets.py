"""Task 337: the k3k3z king-rank stacks (--sfnn-buckets k3k3z) of trainer/sfnn.py, and the default left as it was.

CPU: the tables against YaneuraOu's rule re-stated here from the ranks (all 81 pairs), the model's stack_index against
the board rule, equal initial nets, export + gate on all nine stacks, the command line (identity, config, refusals).
(The stacks went into the trainer with Task 337.)
CUDA: the fused tail against autograd bit for bit with the k3k3z stacks (trainer/test_sfnn_tail.py's comparison).
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import cshogi
import torch

from trainer import kp, yane_sfnn
from trainer.sfnn import STACK_TABLES, STACKS, QATSFNN

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "experiments/net_shape")]
ENV = {"PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"}


def tool(*a):
    return subprocess.run([sys.executable, str(REPO / "experiments/net_shape/export_sfnn.py"), *map(str, a)],
                          capture_output=True, text=True, cwd=REPO, env=ENV)


def rule(own, opp, buckets):
    """own / opp: how far the king is from its own back rank (0 .. 8)."""
    if buckets == "k3k3":
        return 3 * ((8 - own) // 3) + (8 - opp) // 3
    return 3 * min(own, 2) + min(opp, 2)


def shared_rows(sfens):
    own, opp = zip(*(kp.canonical_shared_halves(cshogi.Board(s)) for s in sfens))
    n = len(sfens)
    return (torch.tensor([list(o) for o in own]).reshape(-1), torch.arange(0, 39 * n, 39),
            torch.tensor([list(o) for o in opp]).reshape(-1), torch.arange(0, 38 * n, 38))


class Tables(unittest.TestCase):
    def test_both_tables_are_the_board_rule_on_all_rank_pairs(self):
        from export_sfnn import all_rank_sfens
        sfens = all_rank_sfens()
        self.assertEqual(len(sfens), 162)
        args = shared_rows(sfens)
        for buckets in ("k3k3", "k3k3z"):
            want = []
            for s in sfens:
                b = cshogi.Board(s)
                self.assertFalse(b.is_check())
                dist = {cshogi.BLACK: 8 - b.king_square(cshogi.BLACK) % 9, cshogi.WHITE: b.king_square(cshogi.WHITE) % 9}
                want.append(rule(dist[b.turn], dist[1 - b.turn], buckets))
                self.assertEqual(want[-1], yane_sfnn.stack_index(b.king_square(b.turn), b.king_square(1 - b.turn),
                                                                 b.turn == cshogi.BLACK, buckets))
            self.assertEqual(QATSFNN(feature_dim=64, buckets=buckets).stack_index(*args).tolist(), want)
            self.assertEqual(sorted(set(want)), list(range(STACKS)))
        self.assertEqual(STACK_TABLES, yane_sfnn.STACK_TABLES)

    def test_the_initial_net_does_not_depend_on_the_stacks(self):
        from export_sfnn import all_rank_sfens
        args, out = shared_rows(all_rank_sfens()), {}
        for buckets in (None, "k3k3", "k3k3z"):
            torch.manual_seed(7)
            m = QATSFNN(feature_dim=64, **({} if buckets is None else dict(buckets=buckets)))
            with torch.no_grad():
                out[buckets] = m(*args)
        self.assertTrue(torch.equal(out[None], out["k3k3"]) and torch.equal(out["k3k3"], out["k3k3z"]))

    def test_names(self):
        self.assertIn(b"Network=SFNN-1536{LayerStack=9}", yane_sfnn.arch_string(1536))
        self.assertIn(b"Network=SFNN_HALFKAHM2_1536_15_32_K3K3Z{LayerStack=9}", yane_sfnn.arch_string(1536, "k3k3z"))
        with self.assertRaises(ValueError):
            QATSFNN(feature_dim=64, buckets="k9k9")


class ExportGate(unittest.TestCase):
    def test_random_nets_all_nine_stacks(self):
        r = tool("selftest", "--fd", "64", "--n", "60", "--buckets", "k3k3z")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SFNN_EXPORT_SELFTEST_OK", r.stdout)


class Trainer(unittest.TestCase):
    def setUp(self):
        from trainer import test_psv_stream as fixtures
        self.fx = fixtures.PSVTest('test_cli_conflicts_and_decode_failure_cleanup')
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)

    def run_base(self, name, *extra):
        out = self.fx.root / name
        code, log = self.fx.invoke(out, ['--lazy-ft-adam', '--psv-chunks', self.fx.spec, '--val-psv', self.fx.val_psv,
                                         '--halfka-hm', '--sfnn', '--feature-dim', '64', '--dropout', '0', *extra],
                                   positional=False)
        return out, code, log

    def test_command_line(self):
        old, code, log = self.run_base('old')
        self.assertEqual(code, 0, log)
        new, code, log = self.run_base('new', '--sfnn-buckets', 'k3k3z')
        self.assertEqual(code, 0, log)
        self.assertIn("sfnn_buckets=k3k3z", log)
        ho, hn = (json.loads((d / 'history.json').read_text()) for d in (old, new))
        a, b = ho['run_identity'], hn['run_identity']
        self.assertNotIn('sfnn_buckets', a)                    # the default run's record has no new key
        self.assertEqual({k for k in {*a, *b} if a.get(k) != b.get(k)}, {'out', 'sfnn_buckets'})
        self.assertEqual(ho['init_val_loss'], hn['init_val_loss'])       # the same initial net
        ca, cb = (json.loads((d / 'model_config.json').read_text()) for d in (old, new))
        self.assertNotIn('sfnn_buckets', ca)
        self.assertEqual({k for k in {*ca, *cb} if ca.get(k) != cb.get(k)}, {'sfnn_buckets'})
        self.assertEqual(tool('export', '--model-dir', new, '--out', self.fx.root / 'ev').returncode, 0)
        r = tool('gate', '--model-dir', new, '--eval-dir', self.fx.root / 'ev', '--n', '40')
        self.assertIn('SFNN_GATE_OK', r.stdout, r.stdout + r.stderr)
        r = tool('gate', '--model-dir', old, '--eval-dir', self.fx.root / 'ev', '--n', '40')
        self.assertNotEqual(r.returncode, 0)                   # the other stacks' file
        # a checkpoint of the other stacks is refused in both directions (its tables would replace the model's)
        for base, extra in ((old, ['--sfnn-buckets', 'k3k3z']), (new, [])):
            with self.assertRaises(ValueError):
                self.run_base('bad' + str(len(extra)), '--init-weights', str(base / 'nnue_final.pt'), *extra)

    def test_needs_sfnn(self):
        code, _ = self.fx.invoke(self.fx.root / 'bad', ['--lazy-ft-adam', '--sfnn-buckets', 'k3k3z', '--manifest',
                                                        self.fx.paths[0]])
        self.assertNotEqual(code, 0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class FusedTail(unittest.TestCase):
    def test_k3k3z_is_autograd_bit_for_bit(self):
        from trainer import sfnn_tail
        from trainer import test_sfnn_tail as T
        table = [torch.tensor(t, device="cuda") for t in STACK_TABLES["k3k3z"]]
        for fd in (1536, 128):
            for b, seed in ((1024, 5), (812, 7)):
                with self.subTest(fd=fd, b=b):
                    (a, _), (t, _) = T.prepared(fd, False), T.prepared(fd, True)
                    for m in (a, t):
                        m.buckets = "k3k3z"
                        m.f_to_index.copy_(table[0])
                        m.e_to_index.copy_(table[1])
                    args, target = T.batch(b, seed)
                    la, lt = T.autograd_grads(a, args, target), sfnn_tail.train_step(t, *args, target)
                    self.assertTrue(T.same(la, lt))
                    for name in T.PARAMS:
                        self.assertTrue(T.same(getattr(a, name).grad.view(-1), getattr(t, name).grad.view(-1)), name)
                    self.assertTrue(T.same(a._ft_stash["d"], t._ft_stash["d"]), "dL/dacc")
                    if b == 1024:
                        self.assertEqual(len(set(t.stack_index(*args).tolist())), STACKS)


if __name__ == "__main__":
    unittest.main()
