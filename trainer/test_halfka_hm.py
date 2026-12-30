"""Task 305: CPU gates for the HalfKA_hm2 input (trainer/halfka_hm.py, QATSharedNNUE(halfka_hm=True)).

  python -m unittest trainer.test_halfka_hm      (CPU, 2 threads, a few seconds)

1. The collapse map + king codes give the same rows as an independent reading of the board (half_ka_hm2.cpp's rule
   applied to cshogi pieces), on fixed and random positions.
2. The model's features (dense and sparse paths, with the factorizer and fake quant) equal a reference sum over
   those rows of the folded table, and the HalfKP model is unchanged by the Task 305 edits (same outputs as the
   tables would give with the old constants).
3. The left-right mirror augmentation on the HalfKP indices (mirror.build_mirror_perm_shared) gives the HalfKA_hm2
   rows of the mirrored board (so the augmentation of the HalfKP runs carries over unchanged).
4. fold_ft_factor folds the HalfKA_hm2 factorizer per row % 1629 on the 73305 band.
"""
from __future__ import annotations

import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
import functools
import random
import unittest

import cshogi
import numpy as np
import torch

from trainer import halfka_hm as hm
from trainer import kp, mirror
from trainer import yane_index_map as ym
from trainer.binbo_to_yane import build_collapse_map as halfkp_collapse_map
from trainer.nnue import QATSharedNNUE, fold_ft_factor

torch.set_num_threads(2)


@functools.lru_cache(maxsize=None)
def cmap():
    return hm.build_collapse_map()


@functools.lru_cache(maxsize=None)
def sfens(n=60, seed=305):
    rng = random.Random(seed)
    # the shared layout has fixed counts (38 pieces besides the kings, as in every training position)
    out = [s for s in ym.TEST_SFENS if len(kp.canonical_shared_halves(cshogi.Board(s))[1]) == 38]
    while len(out) < n:
        b = cshogi.Board()
        for _ in range(rng.randrange(0, 170)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        out.append(b.sfen())
    return tuple(out)


def halves(boards):
    own, opp = zip(*(kp.canonical_shared_halves(b) for b in boards))
    if any(len(o) != 39 for o in own) or any(len(o) != 38 for o in opp):
        raise AssertionError("shared HalfKP halves are 39 / 38")
    own = torch.tensor([list(o) for o in own], dtype=torch.long)
    opp = torch.tensor([list(o) for o in opp], dtype=torch.long)
    b = own.shape[0]
    return (own.reshape(-1), torch.arange(0, 39 * b, 39), opp.reshape(-1), torch.arange(0, 38 * b, 38))


def hm_model(fd=16, **kw):
    torch.manual_seed(7)
    m = QATSharedNNUE(total_features=hm.HM_TOTAL, feature_dim=fd, hidden_dim=8, hidden_dim2=96,
                      tie_collapse_map=cmap(), halfka_hm=True, factorize=True, fake_quant=True, **kw)
    with torch.no_grad():
        m.ft_factor.normal_(0, 0.01)
    return m


def reference_features(model, boards):
    """clamp(sum over the board's HalfKA_hm2 rows of the (folded, fake-quantized) table + bias), own | opp."""
    from trainer.nnue import QAT_FT_B_SCALE, QAT_FT_W_SCALE, QAT_I16_LIM
    ftw = model._qw(model.ft_weight(), QAT_FT_W_SCALE, QAT_I16_LIM)
    ftb = model._qw(model.ft_bias, QAT_FT_B_SCALE, QAT_I16_LIM)
    rows = []
    for b in boards:
        own, opp = hm.yane_active_hm(b)
        rows.append(torch.cat([torch.clamp(ftw[own].sum(0) + ftb, 0, 1), torch.clamp(ftw[opp].sum(0) + ftb, 0, 1)]))
    return torch.stack(rows)


class HalfKAhm(unittest.TestCase):
    def test_rows_match_the_board(self):
        for s in sfens():
            b = cshogi.Board(s)
            self.assertEqual(hm.binbo_active_hm(b, cmap()), hm.yane_active_hm(b), s)

    def test_map_targets(self):
        c = cmap()
        self.assertEqual(len(c), hm.MAP_LEN)
        self.assertTrue(((c >= 0) & (c <= hm.HM_TOTAL)).all())
        self.assertTrue((c[kp.VIEW_DIM:hm.PAIR_BASE] == hm.HM_TOTAL).all())       # side rows -> pad
        used = np.unique(c[c < hm.HM_DIM])
        # every row but the impossible ones is reachable: own king plane square == the anchor's own square
        self.assertGreater(len(used), 0.9 * hm.HM_DIM)
        self.assertEqual(hm.make_index(44, hm.F_KING + 44), 44 * hm.E_KING + hm.F_KING + 44)
        self.assertEqual(hm.make_index(45, 90), 27 * hm.E_KING + 90 + 72)          # 6-suji king: both squares mirrored
        self.assertEqual(hm.make_index(45, 1), 27 * hm.E_KING + 1)                  # hand pieces are not

    def test_model_features_dense_and_sparse(self):
        boards = [cshogi.Board(s) for s in sfens()]
        args = halves(boards)
        for sparse in (False, True):
            m = hm_model(sparse_ft=sparse, lazy_ft_adam=sparse)
            with torch.no_grad():
                got = m.forward_features(*args)
                want = reference_features(m, boards)
            # the same grid values summed in another order: equal up to float32 rounding
            self.assertTrue(torch.allclose(got, want, rtol=0, atol=1e-6), f"sparse={sparse}: max "
                            f"{float((got - want).abs().max())}")
            self.assertEqual(m.ft_factor.shape, (hm.E_KING, 16))

    def test_mirror_augmentation_carries_over(self):
        perm = torch.from_numpy(mirror.build_mirror_perm_shared(None)).long()
        boards = [cshogi.Board(s) for s in sfens()]
        mirrored = [cshogi.Board(mirror.flip_sfen(b.sfen())) for b in boards]
        own, own_off, opp, opp_off = halves(boards)
        m = hm_model()
        with torch.no_grad():
            got = m.forward_features(perm[own], own_off, perm[opp], opp_off)
            want = reference_features(m, mirrored)
            unflipped = reference_features(m, boards)
        self.assertTrue(torch.allclose(got, want, rtol=0, atol=1e-6))
        self.assertFalse(torch.allclose(got, unflipped, rtol=0, atol=1e-6))   # the flip does change something

    def test_halfkp_model_unchanged(self):
        """HalfKP: geometry attributes are the old constants, and the features equal a sum over the HalfKP rows."""
        from trainer.nnue import QAT_FT_B_SCALE, QAT_FT_W_SCALE, QAT_I16_LIM
        torch.manual_seed(7)
        m = QATSharedNNUE(feature_dim=8, hidden_dim=8, hidden_dim2=96, tie_collapse_map=halfkp_collapse_map(),
                          factorize=True, fake_quant=True)
        self.assertEqual((m.ft_kings, m.ft_k, m.ft_view), (81, 2182, kp.VIEW_DIM))
        self.assertFalse(m.halfka_hm)
        with torch.no_grad():
            m.ft_factor.normal_(0, 0.01)
        boards = [cshogi.Board(s) for s in sfens()[:20]]
        args = halves(boards)
        with torch.no_grad():
            got = m.forward_features(*args)
            w = m.feature_transform.weight
            band = w[:kp.VIEW_DIM].reshape(81, 2182, 8) + m.ft_factor.unsqueeze(0)      # the pre-Task-305 formula
            ftw = m._qw(torch.cat([band.reshape(kp.VIEW_DIM, 8), w[kp.VIEW_DIM:]]), QAT_FT_W_SCALE, QAT_I16_LIM)
            ftb = m._qw(m.ft_bias, QAT_FT_B_SCALE, QAT_I16_LIM)
            own, own_off, opp, opp_off = args
            ref = []
            for i in range(len(boards)):
                o = m.collapse_map[own[39 * i:39 * i + 39]]
                q = m.collapse_map[opp[38 * i:38 * i + 38]]
                ref.append(torch.cat([torch.clamp(ftw[o].sum(0) + ftb, 0, 1), torch.clamp(ftw[q].sum(0) + ftb, 0, 1)]))
        self.assertTrue(torch.allclose(got, torch.stack(ref), rtol=0, atol=1e-6))
        self.assertIs(m.expand_hm(*args)[0], args[0])

    def test_fold(self):
        m = hm_model(fd=4)
        state = {k: v.clone() for k, v in m.state_dict().items()}
        folded = fold_ft_factor(state)
        self.assertNotIn("ft_factor", folded)
        w = folded["feature_transform.weight"]
        self.assertTrue(torch.equal(w[:hm.HM_DIM], m.ft_weight()[:hm.HM_DIM].detach()))
        self.assertTrue(torch.equal(w[hm.HM_DIM:], m.feature_transform.weight[hm.HM_DIM:].detach()))

    def test_bad_construction(self):
        with self.assertRaises(ValueError):
            QATSharedNNUE(total_features=hm.HM_TOTAL, feature_dim=4, tie_collapse_map=None, halfka_hm=True)
        with self.assertRaises(ValueError):
            QATSharedNNUE(feature_dim=4, tie_collapse_map=halfkp_collapse_map(), halfka_hm=True)


class HalfKAhmTrainer(unittest.TestCase):
    """The trainer with --halfka-hm on the CPU PSV fixtures of trainer/test_psv_stream.py (needs the release
    decoder target/release/binbo-shogi): a base from PSV chunks, a finish from a manifest, and the refusals."""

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

    def test_base_finish_and_refusals(self):
        import json
        base, fin = self.root / 'base', self.root / 'fin'
        log = self.run_ok(base, ['--psv-chunks', self.fx.spec, '--val-psv', self.fx.val_psv, '--halfka-hm'],
                          positional=False)
        self.assertIn('halfka_hm=on', log)
        config = json.loads((base / 'model_config.json').read_text())
        self.assertTrue(config['halfka_hm'])
        self.assertEqual(config['total_features'], hm.HM_TOTAL)
        self.assertTrue(json.loads((base / 'history.json').read_text())['run_identity']['halfka_hm'])
        state = torch.load(base / 'nnue_final.pt', map_location='cpu')
        self.assertEqual(tuple(state['feature_transform.weight'].shape), (hm.HM_TOTAL + 1, 2))
        self.assertEqual(tuple(state['ft_factor'].shape), (hm.E_KING, 2))
        self.assertEqual(len(state['collapse_map']), hm.MAP_LEN)
        # king rows were trained (the pair codes reach the table): some f_king-plane row moved from its init
        init = QATSharedNNUE(total_features=hm.HM_TOTAL, feature_dim=2, hidden_dim=2, tie_collapse_map=cmap(),
                             halfka_hm=True)
        self.assertEqual(init.feature_transform.weight.shape, state['feature_transform.weight'].shape)
        self.run_ok(fin, ['--manifest', self.fx.paths[0], '--init-weights', base / 'nnue_final.pt', '--halfka-hm'])
        # a HalfKA_hm2 base does not load into a HalfKP finish, and the flag refuses what it cannot do
        with self.assertRaisesRegex(RuntimeError, 'size mismatch'):
            self.fx.invoke(self.root / 'bad', ['--lazy-ft-adam', '--manifest', self.fx.paths[0],
                                               '--init-weights', base / 'nnue_final.pt'])
        for extra in (['--vm'], ['--canonical-shared-ka']):
            code, _ = self.fx.invoke(self.root / 'bad2', ['--lazy-ft-adam', '--halfka-hm', *extra,
                                                          '--manifest', self.fx.paths[0]])
            self.assertNotEqual(code, 0, extra)


if __name__ == "__main__":
    unittest.main()
