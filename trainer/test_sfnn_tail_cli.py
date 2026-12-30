"""--sfnn-fused-tail / --ft-warps at argument parsing and resume (CPU, about a second; code review r1-r3).

- the trainer refuses --sfnn-fused-tail without --sfnn --lazy-ft-adam --fused-ft, and --ft-warps without
  --lazy-ft-adam --fused-ft, at argument parsing (the options are never accepted and then left unused);
- a resume must give the same --sfnn-fused-tail / --ft-warps as the checkpoint (fast_options_of /
  check_fast_options; checkpoints written without them carry nothing new).
- Task 324: --ft-half-scales / --ft-half-clip-every need --ft-state-half on the fused path; the scales are applied only
  when given and must match on resume; the clip log is logging only (not in the run identity); the clip counts.

    PYTHONPATH=. $VENV_PY -B trainer/test_sfnn_tail_cli.py
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def parse_only(extra):
    from trainer import train_nnue as T
    argv, err = sys.argv, io.StringIO()
    sys.argv = ["train_nnue.py", "/nonexistent/cache", "--out", "/nonexistent/x", "--qat", "--qat-tie", "--halfka-hm",
                "--sfnn", "--feature-dim", "64", "--dropout", "0", *extra]
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            T.main()
    except SystemExit as e:
        return e.code, err.getvalue()
    finally:
        sys.argv = argv
    return 0, err.getvalue()


class Refusals(unittest.TestCase):
    def test_tail_and_warps_need_the_fused_path(self):
        for extra, want in ((["--sfnn-fused-tail"], "--sfnn-fused-tail needs"),
                            (["--sfnn-fused-tail", "--fused-ft"], "--sfnn-fused-tail needs"),
                            (["--sfnn-fused-tail", "--lazy-ft-adam"], "--sfnn-fused-tail needs"),
                            (["--ft-warps", "4,4,16,4"], "--ft-warps needs")):
            code, err = parse_only(extra)
            self.assertEqual(code, 2, err[-300:])
            self.assertIn(want, err)


class ResumeOptions(unittest.TestCase):
    def test_fast_options_must_match_the_checkpoint(self):
        from trainer import train_nnue as T
        none, tail = argparse.Namespace(), argparse.Namespace(sfnn_fused_tail=True)
        warps = argparse.Namespace(sfnn_fused_tail=True, ft_warps="4,4,16,4")
        self.assertIsNone(T.fast_options_of(none))
        T.check_fast_options({}, T.fast_options_of(none))                      # old checkpoints, no options
        T.check_fast_options({"fast_options": T.fast_options_of(warps)}, T.fast_options_of(warps))
        for saved, now in (({}, tail), ({"fast_options": T.fast_options_of(tail)}, none),
                           ({"fast_options": T.fast_options_of(tail)}, warps)):
            with self.assertRaises(ValueError):
                T.check_fast_options(saved, T.fast_options_of(now))


class HalfScaleOptions(unittest.TestCase):
    """Task 324: --ft-half-scales / --ft-half-clip-every (both need --ft-state-half on the fused path)."""

    def test_refused_without_the_half_state_or_malformed(self):
        fused = ["--lazy-ft-adam", "--fused-ft"]
        for extra, want in ((["--ft-half-clip-every", "1000", *fused], "need --ft-state-half"),
                            (["--ft-half-scales", "25,34", "--ft-state-half"], "need --ft-state-half"),
                            (["--ft-half-scales", "25,61", "--ft-state-half", *fused], "two integers"),
                            (["--ft-half-clip-every", "0", "--ft-state-half", *fused], "N >= 1")):
            code, err = parse_only(extra)
            self.assertEqual(code, 2, (extra, err[-300:]))
            self.assertIn(want, err, extra)

    def test_scales_are_applied_only_when_given(self):
        from trainer import train_nnue as T
        mod = argparse.Namespace(HALF_M_SCALE=float(2 ** 28), HALF_V_SCALE=float(2 ** 39))
        self.assertIsNone(T.apply_half_scales(argparse.Namespace(ft_state_half=True), mod))
        self.assertEqual((mod.HALF_M_SCALE, mod.HALF_V_SCALE), (2.0 ** 28, 2.0 ** 39))
        self.assertEqual(T.apply_half_scales(argparse.Namespace(ft_half_scales="25,34"), mod), (25, 34))
        self.assertEqual((mod.HALF_M_SCALE, mod.HALF_V_SCALE), (2.0 ** 25, 2.0 ** 34))
        self.assertEqual(T.parse_half_scales("28,39"), (28, 39))
        for bad in ("28,39,1", "25", "a,b", "-1,30"):
            self.assertIsNone(T.parse_half_scales(bad), bad)

    def test_scales_must_match_on_resume_and_the_clip_log_is_not_an_identity(self):
        from trainer import train_nnue as T
        half = argparse.Namespace(ft_state_half=True)
        s34 = argparse.Namespace(ft_state_half=True, ft_half_scales="25,34", ft_half_clip_every=1000)
        s35 = argparse.Namespace(ft_state_half=True, ft_half_scales="25,35")
        self.assertIsNone(T.fast_options_of(half))                         # the old half runs keep their checkpoints
        self.assertEqual(T.fast_options_of(s34), {"ft_half_scales": "25,34"})
        T.check_fast_options({"fast_options": T.fast_options_of(s34)},
                             T.fast_options_of(argparse.Namespace(ft_half_scales="25,34")))
        for saved, now in (({}, s34), ({"fast_options": T.fast_options_of(s34)}, s35),
                           ({"fast_options": T.fast_options_of(s34)}, half)):
            with self.assertRaises(ValueError):
                T.check_fast_options(saved, T.fast_options_of(now))
        src = (REPO / "trainer" / "train_nnue.py").read_text()
        self.assertIn("run_identity.pop('ft_half_clip_every', None)", src)
        # the module's scales are put back when the run ends (a second main in the same process; review r1)
        self.assertIn('resources.callback(setattr, _ftf, "HALF_M_SCALE", before[0])', src)

    def test_clip_counts(self):
        import torch
        from trainer import train_nnue as T
        m = torch.tensor([0.0, 65504.0, -65504.0, 100.0, float("nan")], dtype=torch.float16)
        v = torch.tensor([0.0, 65504.0, 3.0, 65000.0, 1.0], dtype=torch.float16)
        c = T.half_clip_counts({"exp_avg": m, "exp_avg_sq": v}, 2.0 ** 25, 2.0 ** 34)
        self.assertEqual((c["m_at_max"], c["m_nan"], c["v_at_max"], c["v_nan"]), (2, 1, 1, 0))
        self.assertEqual(c["m_max"], 65504.0 / 2 ** 25)
        self.assertEqual(c["v_max"], 65504.0 / 2 ** 34)


if __name__ == "__main__":
    unittest.main()
