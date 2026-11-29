"""Task 269: CPU-only gates for the progress stacks (model, gradients, export, integer forward, trainer).

  python -m unittest trainer.test_stacks       # the trainer part needs target/release/binbo-shogi
  T269_TEST_FD=512  ...                        # export tests at the adopted width (default 256: half the memory)
  T269_TEST_TMP=/dev/shm ...                   # where the export tests put their ~0.4 GB (0.8 GB at 512)
"""
from __future__ import annotations

import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
import contextlib
import functools
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import cshogi
import numpy as np
import torch

from trainer import kp, progress, yane_nnue, yane_to_binbo
from trainer import test_psv_stream as fixtures
from trainer.binbo_to_yane import build_collapse_map, parse_bnnq, write_nn_bin
from trainer.export_nnue import export_qat
from trainer.nnue import PROGRESS_KEYS, STACK_KEYS, STACK_LAYERS, QATSharedNNUE, quantize_qat_state
from trainer.nnue_gate import python_evals

torch.set_num_threads(2)
STACKS = 8
FD = int(os.environ.get('T269_TEST_FD', '256'))
SINGLE_KEYS = ['ft_bias', 'ft_factor', 'collapse_map', 'feature_transform.weight',
               'l0.weight', 'l0.bias', 'l1.weight', 'l1.bias', 'l2.weight', 'l2.bias']   # as before Task 269


@functools.lru_cache(maxsize=None)
def random_progress(seed=269, stacks=STACKS):
    """Random coefficients, and thresholds that cut random-playout positions into equal counts: like the
    real file's they are ascending but not the equal parts of the progress, and every stack gets positions."""
    coef = np.random.default_rng(seed).integers(-(1 << 14), 1 << 14, size=progress.N_COEF, dtype=np.int32)
    z = [progress.z_from_board(board, coef) for board in positions(400, 269)[0]]
    return coef, progress.quantile_thresholds(np.array(z), stacks)


def save_progress(path, seed=269, stacks=STACKS, thr=None):
    coef, cut = random_progress(seed, stacks)
    progress.save(str(path), coef, stacks, cut if thr is None else thr)


@functools.lru_cache(maxsize=None)
def positions(n, seed):
    """Random-playout boards and the trainer's batch for them (own_flat, own_off, opp_flat, opp_off)."""
    random.seed(seed)
    boards, board = [], cshogi.Board()
    while len(boards) < n:
        moves = list(board.legal_moves)
        if not moves or board.move_number > random.randint(40, 260):
            board = cshogi.Board()
            continue
        board.push(random.choice(moves))
        if random.random() < 0.2:
            boards.append(board.copy())
    return boards, batch_of(boards)


def batch_of(boards):
    halves = [kp.canonical_shared_halves(b) for b in boards]
    lt = lambda x: torch.as_tensor(x, dtype=torch.long)
    return (lt([f for own, _ in halves for f in own]), lt(np.cumsum([0] + [len(own) for own, _ in halves])[:-1]),
            lt([f for _, opp in halves for f in opp]), lt(np.cumsum([0] + [len(opp) for _, opp in halves])[:-1]))


def build(stacks, fd=16, seed=269, deltas=0.0, **kw):
    """A model with live activations; the same seed gives the same shared part with or without stacks."""
    torch.manual_seed(seed)
    extra = dict(stacks=stacks, progress=random_progress()) if stacks > 1 else {}
    model = QATSharedNNUE(feature_dim=fd, hidden_dim=8, hidden_dim2=96, factorize=True,
                          tie_collapse_map=build_collapse_map(), **{'fake_quant': True, **kw}, **extra)
    torch.manual_seed(seed + 1)
    with torch.no_grad():
        model.ft_factor.normal_(0, 0.001)
        model.ft_bias.uniform_(0.05, 0.25)
        for key in STACK_KEYS if deltas else ():
            model.get_parameter(key).normal_(0, deltas)
    return model.eval()


def effective(state, k):
    return {shared: state[shared] + state[delta][k] for shared, delta in STACK_LAYERS}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class StackModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boards, cls.batch = positions(400, 269)

    def test_single_stack_is_what_it_was(self):
        single, stacked = build(1), build(STACKS)
        self.assertEqual(list(single.state_dict()), SINGLE_KEYS)
        self.assertEqual(sorted(stacked.state_dict()), sorted([*SINGLE_KEYS, *STACK_KEYS, *PROGRESS_KEYS]))
        for key, value in single.state_dict().items():      # same RNG stream: the deltas draw nothing
            self.assertTrue(torch.equal(value, stacked.state_dict()[key]), key)
        for shared, delta in STACK_LAYERS:
            d = stacked.get_parameter(delta)
            self.assertEqual(tuple(d.shape), (STACKS, *single.get_parameter(shared).shape))
            self.assertFalse(d.any())
        # a single-stack checkpoint initialises a stacked model's shared part and nothing else
        missing, unexpected = build(STACKS, seed=1).load_state_dict(single.state_dict(), strict=False)
        self.assertEqual((sorted(missing), unexpected), (sorted([*STACK_KEYS, *PROGRESS_KEYS]), []))

    def test_zero_deltas_reproduce_the_single_model_bit_for_bit(self):
        for fd, fake_quant, sparse in [(16, True, True), (16, True, False), (16, False, True), (16, False, False),
                                       (512, True, True)]:      # 512x2-8-96 is the adopted shape
            with self.subTest(fd=fd, fake_quant=fake_quant, sparse=sparse):
                kw = dict(fd=fd, fake_quant=fake_quant, sparse_ft=sparse)
                single, stacked = build(1, **kw), build(STACKS, **kw)
                with torch.no_grad():
                    a, b = single(*self.batch), stacked(*self.batch)
                    hidden = stacked.forward_hidden(*self.batch)
                self.assertTrue(torch.equal(a, b), f'{int((a != b).sum())} of {len(a)} differ')
                self.assertTrue(torch.equal(hidden, single.forward_hidden(*self.batch)))
                self.assertEqual(len(set(stacked.stack_index(*self.batch).tolist())), STACKS)   # every stack was used

    def test_each_stack_is_a_single_model_with_shared_plus_delta(self):
        stacked = build(STACKS, deltas=0.05)
        single = build(1)
        state = stacked.state_dict()
        with torch.no_grad():
            out, stack = stacked(*self.batch), stacked.stack_index(*self.batch)
            for k in range(STACKS):
                single.load_state_dict(effective(state, k), strict=False)
                alone = single(*self.batch)
                self.assertTrue(torch.equal(alone[stack == k], out[stack == k]), k)
                self.assertFalse(torch.equal(alone[stack != k], out[stack != k]), k)   # the deltas do matter

    def test_stack_index_is_the_board_rule(self):
        coef, thr = random_progress()
        self.assertFalse(np.array_equal(thr, progress.thresholds(STACKS)))    # any ascending thresholds, not the equal parts
        want = [int(progress.bucket_of(progress.z_from_board(b, coef), thr)) for b in self.boards]
        self.assertEqual(build(STACKS).stack_index(*self.batch).tolist(), want)
        self.assertEqual(np.bincount(want).tolist(), [len(want) // STACKS] * STACKS)

    def test_gradients_stay_in_the_stack(self):
        model = build(STACKS, deltas=0.05, sparse_ft=True)
        stack = model.stack_index(*self.batch).tolist()
        for k in range(STACKS):
            model.zero_grad(set_to_none=True)
            model(*batch_of([b for b, s in zip(self.boards, stack) if s == k])).sum().backward()
            for shared, delta in STACK_LAYERS:
                grad = model.get_parameter(delta).grad
                others = torch.cat([grad[:k], grad[k + 1:]])
                self.assertFalse(others.any(), f'{delta}: stack {k} leaked into another stack')
                self.assertTrue(grad[k].any(), f'{delta}[{k}] got no gradient')
                # the shared part gets exactly the one active stack's gradient
                self.assertTrue(torch.equal(model.get_parameter(shared).grad, grad[k]), shared)
            self.assertTrue(model.feature_transform.weight.grad.any() and model.ft_bias.grad.any())

    def test_misuse_fails_loudly(self):
        stacked = build(STACKS)
        features = stacked.forward_features(*self.batch)
        with self.assertRaisesRegex(ValueError, 'stack index'):
            stacked.forward_hidden_from_features(features)
        with self.assertRaisesRegex(ValueError, 'stack index'):
            stacked.forward_output(torch.zeros(len(self.boards), 96))
        with self.assertRaisesRegex(ValueError, 'stacked state'):
            quantize_qat_state(stacked.state_dict(), 600.0)
        coef, thr = random_progress()
        for kw in (dict(stacks=STACKS), dict(progress=(coef, thr)), dict(stacks=4, progress=(coef, thr)),
                   dict(stacks=0), dict(stacks=STACKS, progress=(coef[:-1], thr)),
                   dict(stacks=STACKS, progress=(coef, thr[::-1]))):
            with self.assertRaises(ValueError, msg=str(kw.keys())):
                QATSharedNNUE(feature_dim=2, hidden_dim=2, **kw)


class StackExportTest(unittest.TestCase):
    """A stacked model with random deltas -> BNQ3 -> nn.bin + progress.bin, against the single-stack pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='t269-test-', dir=os.environ.get('T269_TEST_TMP'))
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.progress_file = cls.root / 'trained_with.bin'
        save_progress(cls.progress_file)
        cls.model = build(STACKS, fd=FD, deltas=0.05)
        cls.state = cls.model.state_dict()
        cls.config = dict(total_features=kp.CANONICAL_SHARED_TOTAL, feature_dim=FD, hidden_dim=8, hidden_dim2=96,
                          scale_cp=600.0, qat=True, qat_tie=True, qat_fake_quant=True, factorize=True, vm=False)
        stacked = dict(cls.config, stacks=STACKS, progress=str(cls.progress_file), progress_sha256=sha(cls.progress_file))
        cls.bnnq = cls.export('stacked', cls.state, stacked)
        # the same feature transformer with one stack (the shared l0/l1/l2): today's export, unchanged
        cls.single_bnnq = cls.export('single', {k: v for k, v in cls.state.items()
                                               if k not in (*STACK_KEYS, *PROGRESS_KEYS)}, cls.config)
        cls.boards, cls.batch = positions(600, 270)
        cls.nn = cls.root / 'eval/nn.bin'
        cls.nn.parent.mkdir()
        cls.src, cls.dst, cls.per_stack = python_evals(str(cls.bnnq), None, cls.nn, [b.sfen() for b in cls.boards])

    @classmethod
    def export(cls, name, state, config):
        d = cls.root / name
        d.mkdir()
        (d / 'model_config.json').write_text(json.dumps(config))
        torch.save(state, d / 'nnue_final.pt')
        with contextlib.redirect_stdout(io.StringIO()):
            export_qat(SimpleNamespace(model_dir=str(d), weights='nnue_final.pt', out='nnue_final.bnnq'), config)
        (d / 'nnue_final.pt').unlink()
        return d / 'nnue_final.bnnq'

    def test_round_trip_and_layout(self):
        q, single = parse_bnnq(self.bnnq), parse_bnnq(self.single_bnnq)
        self.assertEqual((q['stacks'], len(q['layers']), single['stacks']), (STACKS, STACKS, 1))
        self.assertNotIn('w0', q)
        self.assertEqual(self.bnnq.read_bytes()[:4], b'BNQ3')
        self.assertEqual(self.single_bnnq.read_bytes()[:4], b'BNQ2')
        # progress.bin: inside the BNNQ and next to nn.bin, the file trained with, byte for byte
        self.assertEqual(q['progress'], self.progress_file.read_bytes())
        self.assertEqual(self.nn.with_name('progress.bin').read_bytes(), self.progress_file.read_bytes())
        # nn.bin = today's header + feature transformer + one Network block per stack
        spec = yane_nnue.halfkp_architecture(FD, 8, 96, sparse=True)
        head, ft = 12 + len(spec['arch']), 4 + 2 * FD + 2 * FD * yane_nnue.KIN
        block = yane_nnue.network_block_bytes(spec)
        self.assertEqual(block, 4 + (8 * 4 + 8 * 2 * FD) + (96 * 4 + 96 * 32) + (4 + 96))
        data = self.nn.read_bytes()
        self.assertEqual(len(data), head + ft + STACKS * block)
        one = self.root / 'single.bin'
        write_nn_bin(str(self.single_bnnq), None, str(one))
        self.assertEqual(one.stat().st_size, head + ft + block)
        self.assertEqual(one.read_bytes()[:head + ft], data[:head + ft])
        self.assertFalse(one.with_name('progress.bin').exists())           # only a stacked export writes one
        # parse: every block holds its stack's layers, zero padded; write(parse()) is the file
        p = yane_nnue.parse(str(self.nn))
        self.assertEqual(len(p['stacks']), STACKS)
        self.assertNotIn('layers', p)
        for layers, want in zip(p['stacks'], q['layers']):
            for i, layer in enumerate(layers):
                w = layer['weight'].reshape(layer['out'], layer['pin'])
                self.assertTrue(np.array_equal(w[:, :layer['in_real']].reshape(-1), want[f'w{i}']))
                self.assertFalse(w[:, layer['in_real']:].any())
                self.assertTrue(np.array_equal(layer['bias'], want[f'b{i}']))
        copy = self.root / 'copy.bin'
        yane_nnue.write(str(copy), p)
        self.assertEqual(sha(copy), sha(self.nn))
        # code written for one network does not take a stacked file for one
        with self.assertRaises(KeyError):
            yane_to_binbo._attach_int_views(p)

    def test_integer_forward_is_the_single_stack_pipeline_per_stack(self):
        self.assertTrue(self.per_stack.all(), self.per_stack)             # positions in every stack
        self.assertTrue(np.array_equal(self.src, self.dst))                # source BNNQ == written nn.bin
        q, single = parse_bnnq(self.bnnq), parse_bnnq(self.single_bnnq)
        for key in ('emb', 'ft_bias'):                                     # the FT is today's export's
            self.assertTrue(np.array_equal(q[key], single[key]), key)
        tiny_ft = {'feature_transform.weight': torch.zeros(1, 1), 'ft_bias': torch.zeros(1)}
        for k in range(STACKS):                                            # layers: today's quantizer on shared + delta
            want = quantize_qat_state({**tiny_ft, **effective(self.state, k)}, 600.0)
            for key in ('w0', 'b0', 'w1', 'b1', 'w2', 'b2'):
                self.assertTrue(np.array_equal(want[key].reshape(-1), q['layers'][k][key]), (k, key))
        self.assertGreater(len({bytes(layers['w0']) for layers in q['layers']}), 1)

    def test_fake_quant_float_forward_per_stack_and_its_gap_to_the_integers(self):
        single = build(1, fd=FD)
        with torch.no_grad():
            out, stack = self.model(*self.batch), self.model.stack_index(*self.batch)
            for k in range(STACKS):
                single.load_state_dict(effective(self.state, k), strict=False)
                self.assertTrue(torch.equal(single(*self.batch)[stack == k], out[stack == k]), k)
        self.assertEqual(np.bincount(stack.numpy(), minlength=STACKS).tolist(), self.per_stack.tolist())
        # With the two identities above (floats bit for bit, integers exactly), this gap is position by position
        # the gap today's single-stack pipeline has for the same weights. It is not 0: where an activation sits
        # exactly on a grid step, float rounding can floor it one step lower than the integers do.
        gap = self.dst - out.double().numpy() * 600.0
        print(f'\nstacked fd={FD}: int - fake-quant float x600 over {len(gap)} positions, stacks {self.per_stack.tolist()}: '
              f'|gap| < 1cp {np.mean(np.abs(gap) < 1):.3f}, max {np.abs(gap).max():.2f}cp, mean {gap.mean():+.3f}cp')
        self.assertLess(np.abs(gap).max(), 16.0)        # two steps of the largest output weight (127 / 16 cp each)


class StackTrainerTest(fixtures.PSVTest):
    """Every PSV / manifest / resume gate again with --stacks 8, then the stack-specific paths."""

    def setUp(self):
        super().setUp()
        self.progress = self.root / 'progress.bin'
        save_progress(self.progress)
        self.recipe = ['--stacks', str(STACKS), '--progress', str(self.progress)]

    def invoke(self, out, extra=(), **kw):
        return super().invoke(out, ['--lazy-ft-adam', *self.recipe, *extra], **kw)

    def state(self, out, name='nnue_final.pt'):
        return torch.load(out / name, map_location='cpu')

    def test_identity_config_base_to_finish_and_export(self):
        base, fin = self.root / 'base', self.root / 'fin'
        self.ok(base, ['--psv-chunks', self.spec, '--val-psv', self.val_psv], positional=False)
        config, identity = json.loads((base / 'model_config.json').read_text()), self.history(base)['run_identity']
        want = dict(stacks=STACKS, progress=str(self.progress), progress_sha256=sha(self.progress))
        self.assertEqual({k: config[k] for k in want}, want)
        self.assertEqual({k: identity[k] for k in want}, want)
        state = self.state(base)
        self.assertTrue(all(state[k].any() for k in STACK_KEYS))            # the deltas were trained
        self.assertEqual(state['progress_coef'].tolist(), random_progress()[0].tolist())
        # the finish: another dataset from the stacked base
        self.ok(fin, ['--manifest', self.paths[0], '--init-weights', base / 'nnue_final.pt'])
        self.assertFalse(torch.equal(self.state(fin)['l0_dw'], state['l0_dw']))
        # export: BNQ3 with every stack and the progress file
        with contextlib.redirect_stdout(io.StringIO()):
            export_qat(SimpleNamespace(model_dir=str(fin), weights='nnue_final.pt', out='q.bnnq'),
                       json.loads((fin / 'model_config.json').read_text()))
        q = parse_bnnq(fin / 'q.bnnq')
        self.assertEqual((q['stacks'], q['progress']), (STACKS, self.progress.read_bytes()))
        # a base trained with other coefficients is refused, as is a stacked base without --stacks
        save_progress(self.progress, seed=1)
        with self.assertRaisesRegex(ValueError, 'this --progress file'):
            self.invoke(self.root / 'other', ['--manifest', self.paths[0], '--init-weights', base / 'nnue_final.pt'])
        other = random_progress(seed=1)[0]                                  # weights whose coefficients are not the
        state.update(progress_coef=torch.as_tensor(other),                  # recorded file's do not export
                     progress_table=torch.as_tensor(progress.binbo_table(other)))
        torch.save(state, base / 'tampered.pt')
        with self.assertRaisesRegex(ValueError, 'recorded in model_config'):
            export_qat(SimpleNamespace(model_dir=str(base), weights='tampered.pt', out='bad.bnnq'), config)
        with self.assertRaises(RuntimeError):
            fixtures.PSVTest.invoke(self, self.root / 'unstacked', ['--lazy-ft-adam', '--manifest', self.paths[0],
                                                                  '--init-weights', base / 'nnue_final.pt'])

    def test_single_stack_base_needs_the_flag(self):
        base = self.root / 'single'
        code, log = fixtures.PSVTest.invoke(self, base, ['--lazy-ft-adam', '--manifest', self.paths[0]])
        self.assertEqual(code, 0, log)
        start = ['--manifest', self.paths[1], '--init-weights', base / 'nnue_final.pt', '--epochs', '0']
        with self.assertRaisesRegex(ValueError, '--init-single-stack'):
            self.invoke(self.root / 'refused', start)
        self.ok(self.root / 'split', [*start, '--init-single-stack'])
        old, new = self.state(base), self.state(self.root / 'split')
        for key, value in old.items():                                      # the shared part is the base
            self.assertTrue(torch.equal(value, new[key]), key)
        self.assertFalse(any(new[k].any() for k in STACK_KEYS))             # deltas 0: the base's evaluation
        self.assertEqual(new['progress_coef'].tolist(), random_progress()[0].tolist())
        self.ok(self.root / 'split', ['--manifest', self.paths[1], '--init-weights', base / 'nnue_final.pt',
                                      '--init-single-stack'])              # and it trains from there
        # the flag is for a single-stack checkpoint only
        with self.assertRaisesRegex(ValueError, 'not a single-stack checkpoint'):
            self.invoke(self.root / 'twice', ['--manifest', self.paths[1], '--init-single-stack',
                                             '--init-weights', self.root / 'split/nnue_final.pt'])

    def test_resume_refuses_another_progress_file(self):
        out, common = self.root / 'switch', ['--compact-cache', self.parts[0]['compact'], '--resume']
        self.ok(out, common)                                               # no run identity on this path
        # other coefficients, or the same coefficients cut at other thresholds
        for change in (dict(seed=1), dict(thr=progress.thresholds(STACKS))):
            save_progress(self.progress, **change)
            with self.assertRaisesRegex(ValueError, 'this --progress file'):
                self.invoke(out, common)

    def test_cli_requirements(self):
        four = self.root / 'four.bin'
        save_progress(four, stacks=4)
        for recipe in (['--stacks', '8'], ['--progress', self.progress], ['--stacks', '1', '--progress', self.progress],
                       ['--stacks', '8', '--progress', four], ['--stacks', '0'],
                       [*self.recipe, '--init-single-stack'], ['--init-single-stack', '--init-weights', four]):
            self.recipe = recipe
            code, log = self.invoke(self.root / 'bad', ['--manifest', self.paths[0]])
            self.assertEqual(code, 2, f'{recipe}: {log}')


if __name__ == '__main__':
    unittest.main()
