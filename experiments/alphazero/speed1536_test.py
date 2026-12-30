"""The speed probe's stop handling and refusals (CPU, about a second; code review r1-r3 of the SFNN 1536 trainer speed
measurements, reports/trainer_speed_1536.md §4).

- speed1536_probe.call_main returns the trainer's SystemExit code (75 after the stop file) when the state hash is
  asked for, so the hash is still written, and re-raises it otherwise;
- the probe refuses (exit 3) when runs/<name> exists, and speed1536_run.sh refuses before starting it and leaves
  that directory alone;
- --extra may only give the options under measurement (--sfnn-fused-tail, --ft-warps; no abbreviations).

    source scripts/env.sh; "$VENV_PY" -B experiments/alphazero/speed1536_test.py
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
TMP = tempfile.TemporaryDirectory()
os.environ["SPEED1536_OUT"] = TMP.name          # the probe reads it at import

import speed1536_probe as P  # noqa: E402


def run_main(argv):
    old = sys.argv
    sys.argv = ["speed1536_probe.py", *argv]
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            P.main()
    except SystemExit as e:
        return e.code
    finally:
        sys.argv = old
    return 0


class Probe(unittest.TestCase):
    def test_call_main_keeps_the_stop_code_for_the_hash(self):
        def stopped():
            raise SystemExit(75)
        self.assertEqual(P.call_main(stopped, True), 75)
        with self.assertRaises(SystemExit):
            P.call_main(stopped, False)
        self.assertEqual(P.call_main(lambda: 0, True), 0)

    def test_existing_run_dir_is_refused_and_kept(self):
        keep = Path(TMP.name) / "runs" / "x" / "keep"
        keep.parent.mkdir(parents=True, exist_ok=True)
        keep.write_text("state")
        self.assertEqual(run_main(["--name", "x"]), P.REFUSED)
        r = subprocess.run(["bash", str(HERE / "speed1536_run.sh"), "x:"], capture_output=True, text=True, timeout=30,
                           env=dict(os.environ, SPEED1536_OUT=TMP.name))
        self.assertIn("RUN_REFUSED x", r.stdout)
        self.assertNotIn("RUN_START", r.stdout)
        self.assertTrue(keep.exists())

    def test_extra_may_not_override_the_probe(self):
        for extra in ("--extra=--out", "--extra=--stop-file=/tmp/x", "--extra=--resume", "--extra=--batch-size=2048",
                      "--extra=--stop-f=/tmp/x", "--extra=--sfnn-fused"):
            code = run_main(["--name", "y", extra])
            self.assertIsInstance(code, str)
            self.assertIn("--extra may only give", code)


    def test_candidate_scale_counts(self):   # Task 324: what each candidate float16 scale would clip or flush
        import torch
        v = torch.tensor([0.0, 1e-20, 1e-17, 3e-12, 2.0e-7, 6.0e-7, 2.0e-6])
        m = torch.tensor([0.0, -3e-4, 1e-7, 2.5e-4, 5e-4])
        d = P.moment_stats({"exp_avg": m, "exp_avg_sq": v})
        cv, cm = d["exp_avg_sq"]["cand"], d["exp_avg"]["cand"]
        self.assertEqual(cv["39"]["over"], 3)     # limit 1.19e-7
        self.assertEqual(cv["37"]["over"], 2)     # 4.77e-7
        self.assertEqual(cv["35"]["over"], 1)     # 1.91e-6
        self.assertEqual(cv["33"]["over"], 0)     # 7.63e-6
        self.assertEqual(cv["37"]["sub_matter"], 1)       # 1e-17 is in [1e-18, 2^-14 / 2^37 = 4.4e-16)
        self.assertEqual(cv["37"]["under_min_sub"], 1)    # 1e-20 < 2^-24 / 2^37 = 4.3e-19
        self.assertEqual(cm["28"]["over"], 3)     # limit 2.44e-4: |-3e-4|, 2.5e-4, 5e-4
        self.assertEqual(cm["27"]["over"], 1)     # 4.88e-4
        self.assertEqual(d["exp_avg_sq"]["nonzero"], 6)


if __name__ == "__main__":
    unittest.main()
