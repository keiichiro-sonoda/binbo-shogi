"""K2's first Kaggle session stopped at step 1: `--amp` is an int and torch.autocast rejects an int (11/29).
k2_train.amp_enabled must return a bool. Its source is taken out of k2_train.py and run alone, so the test does not
import torch (the import was most of the time; the bool type is what torch checks, see the 11/29 record: on a machine
without a GPU, autocast(enabled=1) only warns, so calling autocast here would not catch the bug anyway).

    python3 -I experiments/npu_cnn/kaggle/test_k2_amp.py      (no torch, about 0.05 s)
"""
import argparse
import ast
from pathlib import Path

src = (Path(__file__).resolve().parent / "k2_train.py").read_text()
fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "amp_enabled"]
assert len(fn) == 1, "k2_train.py must define amp_enabled once"
ns = {}
exec(compile(ast.Module(body=fn, type_ignores=[]), "k2_train.py", "exec"), ns)
amp_enabled = ns["amp_enabled"]

for dev, amp, want in (("cuda", 1, True), ("cuda", 0, False), ("cpu", 1, False), ("cpu", 0, False)):
    got = amp_enabled(argparse.Namespace(device=dev, amp=amp))
    assert type(got) is bool and got == want, (dev, amp, got)
print("TEST_K2_AMP_OK")
