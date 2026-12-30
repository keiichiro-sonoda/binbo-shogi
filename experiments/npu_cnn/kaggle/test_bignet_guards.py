"""bignet_kaggle.pick_ckpt (reports/npu_bignet.md, the code review's first round, mid 1): the resume checkpoint is found
by the file name ckpt.pt anywhere under the inputs (Kaggle's CLI may flatten a dataset's folders) and accepted only by
its sha256; a session from step 0 refuses any attached ckpt.pt. CPU only, well under 1 s.

    $VENV_PY -I experiments/npu_cnn/kaggle/test_bignet_guards.py
"""
import hashlib
import importlib.util
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bignet_kaggle", HERE / "bignet_kaggle.py")
bk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bk)


def stops(allck, want, mark):
    try:
        bk.pick_ckpt(allck, want)
    except SystemExit as e:
        assert str(e).startswith(mark), (str(e), mark)
        return
    raise AssertionError(f"did not stop, expected {mark}")


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    a = d / "ds1" / "ckpt.pt"           # flattened: the parent is the dataset, not bn_ckpt
    b = d / "ds2" / "bn_ckpt" / "ckpt.pt"
    for p, body in ((a, b"A"), (b, b"B")):
        p.parent.mkdir(parents=True)
        p.write_bytes(body)
    sa = hashlib.sha256(b"A").hexdigest()
    assert bk.pick_ckpt([], None) is None
    assert bk.pick_ckpt([a], {"ckpt_sha256": sa}) == a
    assert bk.pick_ckpt([b], {"ckpt_sha256": hashlib.sha256(b"B").hexdigest()}) == b
    stops([a], None, "KT_CKPT_UNEXPECTED")
    stops([], {"ckpt_sha256": sa}, "KT_CKPT_MISSING")
    stops([a, b], {"ckpt_sha256": sa}, "KT_CKPT_MANY")
    stops([b], {"ckpt_sha256": sa}, "KT_CKPT_MISMATCH")
print("TEST_BIGNET_GUARDS_OK")
sys.exit(0)
