"""Self-contained CPU PSV/trainer gates; at most 2 torch + 2 decoder threads."""
from __future__ import annotations
import os
os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import cshogi
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'experiments/alphazero')]
from trainer import kp, psv_stream, train_nnue as trainer
from trainer.compact_cache import decode_chunk
from trainer.multi_cache import FORMAT_MULTI
from trainer.update_lr import learning_rate
from t172_test import cache
from t172_build import part_record

torch.set_num_threads(2)
BINARY = REPO / 'target/release/binbo-shogi'


class PSVTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='psv191-test-')
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, DATA_ROOT=str(self.root), BINBO=str(BINARY))
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(self.tmp.cleanup)
        rng, board = np.random.default_rng(191), cshogi.Board()
        self.raw = np.zeros(18, dtype=cshogi.PackedSfenValue)
        indices = []
        for i in range(len(self.raw)):
            for _ in range(20):
                moves = list(board.legal_moves)
                if not moves:
                    board.reset(); moves = list(board.legal_moves)
                board.push(moves[int(rng.integers(len(moves)))])
            board.to_psfen(self.raw[i]['sfen'])
            indices.append(kp.canonical_shared_row(board))
        self.raw['score'] = np.resize(np.array([-32768, -2001, -99, 0, 301, 2001, 32767], np.int16), 18)
        self.raw['game_result'] = np.resize(np.array([-1, 0, 1], np.int8), 18)
        indices = np.array(indices, np.int32)
        self.psv = self.root / 'all.bin'; self.raw.tofile(self.psv)
        self.val_psv = f'{self.psv}:15:18'
        self.parts = []
        with contextlib.redirect_stdout(io.StringIO()):
            for name, a, b in [('A', 0, 7), ('B', 7, 12)]:
                part = cache(self.root, name, indices[a:b], indices[15:])
                c = Path(part['cache'])
                for split, raw in [('train', self.raw[a:b]), ('val', self.raw[15:])]:
                    np.save(c / f'{split}_evals.npy', raw['score'])
                    np.save(c / f'{split}_wdl.npy', raw['game_result'])
                self.parts.append(part)
        p = self.parts[0]
        self.cache = p['cache']
        val = part_record(p['cache'], p['compact'], Path(p['cache']) / 'val_evals.npy', 3, 'val')
        self.paths = []
        for i, part in enumerate(self.parts):
            rec = part_record(part['cache'], part['compact'], part['labels'], 7 if i == 0 else 5, 'train')
            path = self.root / f'{i}.json'
            path.write_text(json.dumps(dict(format=FORMAT_MULTI, parts=[rec], val=val, rows=rec['rows'])))
            self.paths.append(path)
        self.manifests = ','.join(map(str, self.paths))
        self.spec = f'{self.psv}:0:7,{self.psv}:7:12'

    def invoke(self, out, extra=(), positional=True):
        argv = ['train_nnue', *([self.cache] if positional else []), '--out', str(out), '--device', 'cpu',
                '--psv-threads', '2', '--qat', '--qat-tie', '--factorize', '--fast',
                '--feature-dim', '2', '--hidden-dim', '2', '--batch-size', '2', '--epochs', '2',
                '--seed', '191', '--lr', '.00006', '--dropout', '.2', '--augment-mirror',
                '--mirror-cache', str(self.root / 'mirror.npy'), *map(str, extra)]
        with contextlib.ExitStack() as stack:
            log = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(log))
            stack.enter_context(patch.object(sys, 'argv', argv))
            stack.enter_context(patch.object(trainer.time, 'time', return_value=1000.0))
            # Adam queries availability even on CPU; prevent CUDA initialization.
            stack.enter_context(patch.object(torch.cuda, 'is_available', return_value=False))
            stack.enter_context(patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError('CUDA initialized')))
            try:
                code = trainer.main()
            except SystemExit as exc:
                code = exc.code
        return code, log.getvalue()

    def ok(self, out, extra=(), **kw):
        code, log = self.invoke(out, extra, **kw)
        self.assertEqual(code, 0, log)
        return log

    def history(self, out):
        return json.loads((out / 'history.json').read_text())

    def assert_training_equal(self, out1, out2):
        for name in ('nnue_final.pt', 'nnue_best.pt', 'model_config.json'):
            self.assertEqual((out1 / name).read_bytes(), (out2 / name).read_bytes(), name)
        h1, h2 = self.history(out1), self.history(out2)
        # Source/run provenance necessarily differs; all numerical history fields
        # (including chunk validation, LR, losses and update counts) are byte exact.
        for h in (h1, h2):
            h.pop('run_identity'); h.pop('chunks')
        self.assertEqual(json.dumps(h1).encode(), json.dumps(h2).encode())

    def test_manifest_equivalence_objectives_schedules_and_val_override(self):
        for recipe in ([], ['--objective', 'wdl', '--wdl-lambda', '.7'],
                       ['--objective', 'wdl', '--wdl-lambda', '.4', '--wdl-known-only'],
                       ['--cp-result-lambda', '.7'], ['--wdl-weight', '.3'],
                       ['--objective', 'winrate'], ['--lr-schedule', 'cosine'],
                       ['--lr-schedule', 'step'],
                       ['--lr-schedule', 'wsd', '--lr-warmup-updates', '2', '--lr-decay-frac', '.5'],
                       ['--lr-schedule', 'cosine-updates', '--lr-warmup-updates', '2']):
            with self.subTest(recipe=recipe):
                common = [*recipe, '--max-steps', '12', '--val-every-chunks', '1', '--val-psv', self.val_psv]
                a, b = self.root / 'manifest', self.root / 'stream'
                self.ok(a, ['--chunk-manifests', self.manifests, *common])
                self.ok(b, ['--psv-chunks', self.spec, *common])
                self.assert_training_equal(a, b)
                self.assertEqual(list((self.root / 'work/stream_scratch').iterdir()), [])

    def test_resume_exact_at_boundaries_mid_chunk_and_after_cap(self):
        for schedule, crash, interval in [('wsd', 5, '10000'), ('cosine-updates', 8, '10000')]:
            with self.subTest(schedule=schedule, crash=crash):
                common = ['--psv-chunks', self.spec, '--val-psv', self.val_psv, '--resume',
                          '--checkpoint-minutes', interval, '--max-steps', '12',
                          '--lr-schedule', schedule, '--lr-warmup-updates', '2', '--val-every-chunks', '1']
                full, resumed = self.root / f'full{crash}', self.root / f'resumed{crash}'
                self.ok(full, common)
                step0, count = torch.optim.Adam.step, 0
                def step(opt, *a, **kw):
                    nonlocal count
                    count += 1
                    if count == crash:
                        raise SystemExit(76)
                    return step0(opt, *a, **kw)
                with patch.object(torch.optim.Adam, 'step', step):
                    code, log = self.invoke(resumed, common)
                self.assertEqual(code, 76, log)
                self.ok(resumed, common)
                self.assert_training_equal(full, resumed)
                states = [torch.load(p / 'train_state.pt', weights_only=False) for p in (full, resumed)]
                self.assertEqual(states[0]['updates'], 12)
                for key in ('generator',):
                    self.assertTrue(torch.equal(states[0][key], states[1][key]))
                for param, state in states[0]['optimizer']['state'].items():
                    for key, value in state.items():
                        self.assertTrue(torch.equal(value, states[1]['optimizer']['state'][param][key]), key)
                before = (resumed / 'nnue_final.pt').read_bytes()
                self.ok(resumed, common)
                self.assertEqual(before, (resumed / 'nnue_final.pt').read_bytes())
                with self.assertRaisesRegex(ValueError, 'changed'):
                    self.invoke(resumed, [*common, '--lr-decay-frac', '.2'])

    def test_plain_update_lr_trace_and_resume_with_dropout(self):
        for schedule, expected in [('wsd', [.5, 1., 1., 2/3, 1/3, 0.]),
                                   ('cosine-updates', [.5, 1., .8535533905932737, .5, .14644660940672627, 0.])]:
            common = ['--compact-cache', self.parts[0]['compact'], '--lr-schedule', schedule,
                      '--lr-warmup-updates', '2', '--lr-decay-frac', '.5', '--lr-min-frac', '0',
                      '--max-steps', '6', '--resume']
            full, resumed = self.root / f'plain-{schedule}', self.root / f'plain-resume-{schedule}'
            trace, step0 = [], torch.optim.Adam.step
            def observe(opt, *a, **kw):
                trace.append(opt.param_groups[0]['lr'])
                return step0(opt, *a, **kw)
            with patch.object(torch.optim.Adam, 'step', observe):
                self.ok(full, common)
            np.testing.assert_allclose(np.array(trace) / .00006, expected, rtol=0, atol=1e-15)
            # Legacy single-cache stop checks every 200 batches; inject a crash
            # after a forced due checkpoint using a progressing wall clock.
            batches0 = trainer.run_batches
            def batches(*a, **kw):
                callback = kw.get('on_batch')
                if kw['train']:
                    def on_batch(cursor, loss):
                        with patch.object(trainer.time, 'time', return_value=2000.):
                            callback(cursor, loss)
                        if cursor == 2:
                            raise SystemExit(76)
                    kw['on_batch'] = on_batch
                return batches0(*a, **kw)
            with patch.object(trainer, 'run_batches', batches):
                code, log = self.invoke(resumed, [*common, '--checkpoint-minutes', '1e-12'])
            self.assertEqual(code, 76, log)
            state = torch.load(resumed / 'train_state.pt', weights_only=False)
            self.assertEqual((state['updates'], state['cursor']), (1, 2))
            self.ok(resumed, common)
            self.assertEqual((full / 'nnue_final.pt').read_bytes(), (resumed / 'nnue_final.pt').read_bytes())

    def test_mid_chunk_stop_and_capped_validation_resume(self):
        common = ['--psv-chunks', self.spec, '--resume', '--max-steps', '12',
                  '--lr-schedule', 'wsd', '--val-every-chunks', '1']
        full, resumed = self.root / 'mid-full', self.root / 'mid-resume'
        self.ok(full, common)
        stop = self.root / 'stop'
        stop.touch()
        code, log = self.invoke(resumed, [*common, '--stop-file', stop])
        self.assertEqual(code, 75, log)
        state = torch.load(resumed / 'train_state.pt', weights_only=False)
        self.assertEqual((state['updates'], state['chunk_state']['cursor']), (1, 2))
        stop.unlink()
        self.ok(resumed, common)
        self.assert_training_equal(full, resumed)
        capped = self.root / 'cap-resume'
        step0, batches0, count, vals = torch.optim.Adam.step, trainer.run_batches, 0, 0
        def step(opt, *a, **kw):
            nonlocal count
            count += 1
            return step0(opt, *a, **kw)
        def batches(*a, **kw):
            nonlocal vals
            if not kw['train'] and count == 12:
                vals += 1
                if vals == 2:  # epoch-end val, after the capped chunk checkpoint
                    raise SystemExit(76)
            return batches0(*a, **kw)
        with patch.object(torch.optim.Adam, 'step', step), patch.object(trainer, 'run_batches', batches):
            code, log = self.invoke(capped, common)
        self.assertEqual(code, 76, log)
        state = torch.load(capped / 'train_state.pt', weights_only=False)
        self.assertEqual(state['updates'], 12)
        self.ok(capped, common)
        self.assert_training_equal(full, capped)

    def test_standalone_one_chunk_defaults_and_validation_replacement(self):
        first = self.root / 'first.bin'; self.raw[:7].tofile(first)
        out = self.root / 'standalone'
        self.ok(out, ['--psv-chunks', first, '--val-psv', self.val_psv], positional=False)
        self.assertEqual(self.history(out)['n_train'], 7)
        # Without val override the supplied cache's val is used, with identical weights.
        before = (out / 'nnue_final.pt').read_bytes()
        self.ok(out, ['--psv-chunks', first])
        self.assertEqual(before, (out / 'nnue_final.pt').read_bytes())

    def test_prefetch_is_during_training_and_files_deleted_before_next_decode(self):
        started, training = threading.Event(), threading.Event()
        decode0, batches0 = psv_stream.Stream.decode, trainer.run_batches
        def decode(stream, chunk, name):
            if name == 'chunk-1':
                self.assertFalse((stream.root / 'chunk-0').exists())
                started.set()
                self.assertTrue(training.wait(5))
            return decode0(stream, chunk, name)
        def batches(*a, **kw):
            if kw['train']:
                self.assertTrue(started.wait(5))
                training.set()
            return batches0(*a, **kw)
        with patch.object(psv_stream.Stream, 'decode', decode), patch.object(trainer, 'run_batches', batches):
            self.ok(self.root / 'prefetch', ['--psv-chunks', self.spec, '--epochs', '1'])

    def test_validation_interval_and_background_failure_cleanup(self):
        calls, batches0 = [], trainer.run_batches
        def batches(*a, **kw):
            calls.append(kw['train'])
            return batches0(*a, **kw)
        out = self.root / 'val-interval'
        with patch.object(trainer, 'run_batches', batches):
            self.ok(out, ['--psv-chunks', self.spec, '--val-every-chunks', '2'])
        self.assertEqual(calls.count(False), 5)  # initial + 2 chunk + 2 epoch evaluations
        history = self.history(out)
        self.assertEqual(history['val_every_chunks'], 2)
        for epoch, entry in enumerate(history['history'], 1):
            self.assertNotIn('validation', entry['chunks'][0])
            self.assertEqual(entry['chunks'][1]['validation']['updates'], 7*epoch)
        self.ok(out, ['--psv-chunks', self.spec, '--val-every-chunks', '3'])
        history = self.history(out)['history']
        self.assertFalse(any('validation' in c for c in history[0]['chunks']))
        self.assertIn('validation', history[1]['chunks'][0])
        self.assertNotIn('validation', history[1]['chunks'][1])
        bad = self.root / 'bad-background.bin'
        bad.write_bytes(bytes(40))
        with self.assertRaisesRegex(RuntimeError, 'decoder failed'):
            self.invoke(self.root / 'background-error', ['--psv-chunks', f'{self.psv}:0:7,{bad}'])
        self.assertEqual(list((self.root / 'work/stream_scratch').iterdir()), [])

    def test_decoder_range_fields_and_corruption(self):
        out = self.root / 'decoded'
        subprocess.run([BINARY, 'psv-compact', self.psv, out, '--lo', '3', '--hi', '10', '--threads', '2'], check=True,
                       capture_output=True)
        got = decode_chunk(np.load(out / 'kings.npy'), np.load(out / 'codes.npy'))
        board = cshogi.Board()
        for i, raw in enumerate(self.raw[3:10]):
            board.set_psfen(raw['sfen'])
            np.testing.assert_array_equal(got[i], kp.canonical_shared_row(board))
        np.testing.assert_array_equal(np.load(out / 'evals.npy'), self.raw[3:10]['score'])
        np.testing.assert_array_equal(np.load(out / 'wdl.npy'), self.raw[3:10]['game_result'])
        bad = self.root / 'bad.bin'; bad.write_bytes(bytes(40))
        result = subprocess.run([BINARY, 'psv-compact', bad, self.root / 'bad_out'], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'record 0', result.stderr)
        self.assertFalse((self.root / 'bad_out/decoded.json').exists())
        for spec in (f'{self.psv}:4:3', f'{self.psv}:0:19', f'{self.psv}:1'):
            with self.assertRaises(ValueError):
                psv_stream.parse_range(spec)

    def test_max_abs_cp_filter(self):
        """Task 231: --psv-max-abs-cp keeps |score| <= N (int32 abs), equals the manifest row-mask path,
        resumes exactly, leaves validation alone, and refuses the combinations it cannot honour."""
        bound = self.raw[:9].copy()
        bound['score'] = np.array([-32768, -2001, -2000, -99, 0, 2000, 2001, 32767, -32767], np.int16)
        path = self.root / 'bound.bin'; bound.tofile(path)
        stream = psv_stream.Stream(f'{path}:0:9', 2, max_abs_cp=2000)
        try:
            stream.prepare(0)
            np.testing.assert_array_equal(stream[0].vector('mask'), [0, 0, 1, 1, 1, 1, 0, 0, 0])
            _, evals, _ = stream.validation(self.val_psv, 'cpu')
            np.testing.assert_array_equal(evals.numpy(), self.raw[15:18]['score'])   # -2001 stays in validation
        finally:
            stream.close()
        with self.assertRaises(ValueError):
            psv_stream.Stream(f'{path}:0:9', 2, max_abs_cp=-1)

        # the same rows selected by manifest masks train byte-identically
        masked = []
        for i, (part, (a, b)) in enumerate(zip(self.parts, [(0, 7), (7, 12)])):
            mask = self.root / f'mask{i}.npy'
            np.save(mask, np.abs(self.raw[a:b]['score'].astype(np.int32)) <= 2000)
            rec = part_record(part['cache'], part['compact'], part['labels'], b - a, 'train', mask=mask)
            m = json.loads(self.paths[i].read_text())
            m.update(parts=[rec]); path_i = self.root / f'masked{i}.json'
            path_i.write_text(json.dumps(m)); masked.append(str(path_i))
        common = ['--val-every-chunks', '1', '--val-psv', self.val_psv]
        a, b = self.root / 'masked_manifest', self.root / 'masked_stream'
        self.ok(a, ['--chunk-manifests', ','.join(masked), *common])
        self.ok(b, ['--psv-chunks', self.spec, '--psv-max-abs-cp', '2000', *common])
        self.assert_training_equal(a, b)
        self.assertEqual(self.history(b)['updates'], 2 * (2 + 2))   # 3 kept rows per chunk, batch 2, 2 epochs

        # exact resume mid-chunk and at a chunk boundary; changing or removing N is refused
        common = ['--psv-chunks', self.spec, '--psv-max-abs-cp', '2000', '--val-psv', self.val_psv, '--resume',
                  '--checkpoint-minutes', '10000', '--val-every-chunks', '1']
        full = self.root / 'filter_full'
        self.ok(full, common)
        for crash in (1, 2, 5):
            with self.subTest(crash=crash):
                resumed = self.root / f'filter_resumed{crash}'
                step0, count = torch.optim.Adam.step, 0
                def step(opt, *args, **kw):
                    nonlocal count
                    count += 1
                    if count == crash:
                        raise SystemExit(76)
                    return step0(opt, *args, **kw)
                with patch.object(torch.optim.Adam, 'step', step):
                    code, log = self.invoke(resumed, common)
                self.assertEqual(code, 76, log)
                self.ok(resumed, common)
                self.assert_training_equal(full, resumed)
        for changed in (['--psv-max-abs-cp', '1999'], []):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.invoke(full, [*[c for c in common if c not in ('--psv-max-abs-cp', '2000')], *changed])

        # refused combinations, and a chunk with no kept row
        for extra in (['--chunk-manifests', self.manifests, '--psv-max-abs-cp', '2000'],
                      ['--psv-chunks', self.spec, '--psv-max-abs-cp', '-1'],
                      ['--psv-chunks', self.spec, '--psv-max-abs-cp', '2000', '--lr-schedule', 'cosine-updates']):
            code, log = self.invoke(self.root / 'refused', [*extra, '--val-psv', self.val_psv])
            self.assertEqual(code, 2, log)
        with self.assertRaisesRegex(ValueError, 'empty training mask'):
            self.invoke(self.root / 'empty', ['--psv-chunks', f'{self.psv}:0:2,{self.spec}', '--psv-max-abs-cp',
                                              '2000', '--val-psv', self.val_psv])
        self.assertEqual(list((self.root / 'work/stream_scratch').iterdir()), [])

    def test_cli_conflicts_and_decode_failure_cleanup(self):
        for extra in (['--manifest', self.paths[0]], ['--compact-cache', self.parts[0]['compact']],
                      ['--chunk-manifests', self.manifests], ['--row-mask', 'x'], ['--eval-npy', 'x']):
            code, log = self.invoke(self.root / 'bad', ['--psv-chunks', self.spec, *extra])
            self.assertEqual(code, 2, log)
        bad = self.root / 'bad.bin'; bad.write_bytes(bytes(40))
        with self.assertRaisesRegex(RuntimeError, 'decoder failed'):
            self.invoke(self.root / 'fail', ['--psv-chunks', bad])
        self.assertEqual(list((self.root / 'work/stream_scratch').iterdir()), [])


class ScheduleTest(unittest.TestCase):
    def test_single_update_reaches_minimum(self):
        for schedule in ('wsd', 'cosine-updates'):
            self.assertEqual(learning_rate(schedule, 1, 1, 1., min_frac=.1), .1)

    def test_known_lr_sequences(self):
        wsd = [learning_rate('wsd', u, 10, 1., 2, .4, .1) for u in range(1, 11)]
        np.testing.assert_allclose(wsd, [.5, 1, 1, 1, 1, 1, .775, .55, .325, .1], rtol=0, atol=1e-15)
        cosine = [learning_rate('cosine-updates', u, 6, 1., 2, .1, 0.) for u in range(1, 7)]
        np.testing.assert_allclose(cosine, [.5, 1, .8535533905932737, .5, .14644660940672627, 0], atol=1e-15)


if __name__ == '__main__':
    unittest.main()
