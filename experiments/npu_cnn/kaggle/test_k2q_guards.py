"""k2q_kaggle.py must never start the 8-bit fine-tune from step 0 when a session was meant to resume, nor resume from a
checkpoint it was not bundled for (guards against starting from step 0 or resuming from a wrong checkpoint).
Builds a tiny fake dataset (the three code files and a manifest) and runs the runner's main() in this process with
KT_SMOKE=0, a stand-in `torch` module (the guards come before any use of torch; importing the real one took most of
the time) and no nvidia-smi; every case must stop before training with its own marker.

    $VENV_PY -I experiments/npu_cnn/kaggle/test_k2q_guards.py      (CPU only, well under 1 s)
"""
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = {"qat_cnn.py": HERE.parent / "qat_cnn.py", "train_cnn.py": HERE.parent / "train_cnn.py",
        "pack_build.py": HERE.parent / "dell/puct/pack_build.py"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def kernel(dst, resume):
    src = (HERE / "k2q_kaggle.py").read_text()
    code = json.dumps({k: sha(v) for k, v in CODE.items()})
    assert src.count('"@@CODE_SHA@@"') == 1 and src.count('"@@RESUME@@"') == 1
    dst.write_text(src.replace('"@@CODE_SHA@@"', repr(code)).replace('"@@RESUME@@"', repr(json.dumps(resume))))


def fake_torch():
    ns = types.SimpleNamespace
    t = types.ModuleType("torch")
    t.__version__ = "stand-in"
    t.version = ns(cuda=None)
    t.backends = ns(cudnn=ns(version=lambda: None))
    t.cuda = ns(is_available=lambda: False, get_device_name=lambda i: None, device_count=lambda: 0)
    return t


def main():
    sys.modules["torch"] = fake_torch()
    real_run = subprocess.run
    subprocess.run = lambda cmd, *a, **k: types.SimpleNamespace(stdout="", stderr="", returncode=0)  # nvidia-smi, grep
    t = Path(tempfile.mkdtemp(prefix="k2q_guards_"))
    try:
        ds = t / "ds"
        ds.mkdir()
        files = {}
        for k, v in CODE.items():
            shutil.copyfile(v, ds / k)
            files[k] = dict(bytes=(ds / k).stat().st_size, sha256=sha(ds / k))
        run = dict(steps=4, batch=32, recal=2, eval_every=2, ckpt_every=2, workers=1, seed=1119, cap_min=1.0)
        (ds / "k2q_manifest.json").write_text(json.dumps(dict(files=files, layout={}, run=run)))
        kernel(t / "k_none.py", None)
        kernel(t / "k_want.py", {"ckpt_sha256": "0" * 64})
        for d in ("in1/k2q_ckpt", "in2", "in3/k2q_ckpt", "in4/other"):
            (t / d).mkdir(parents=True)
        for d in ("in1/k2q_ckpt", "in3/k2q_ckpt", "in4/other"):
            (t / d / "ckpt.pt").write_text("x")
        cases = (("in1", "none", "KT_CKPT_UNEXPECTED"), ("in2", "want", "KT_CKPT_MISSING"),
                 ("in3", "want", "KT_CKPT_MISMATCH the attached ckpt.pt"), ("in4", "none", "KT_CKPT_MISMATCH a ckpt.pt outside"))
        for inp, k, want in cases:
            os.environ.update(KT_INPUT=str(ds), KT_INPUT_ROOT=str(t / inp), KT_OUT=str(t / f"o_{inp}"),
                              KT_DEVICE="cpu", KT_SKIP_PIP="1", KT_SMOKE="0")
            runpy.run_path(str(t / f"k_{k}.py"), run_name="__main__")   # main() catches SystemExit, writes result.json
            res = json.loads((t / f"o_{inp}" / "result.json").read_text())
            assert res["ok"] is False and res.get("train_rc") is None and want in (res.get("error") or ""), (inp, k, res)
            assert not (t / f"o_{inp}" / "train_k2q.log").exists(), inp
        print("TEST_K2Q_GUARDS_OK")
    finally:
        subprocess.run = real_run
        shutil.rmtree(t, ignore_errors=True)


if __name__ == "__main__":
    main()
