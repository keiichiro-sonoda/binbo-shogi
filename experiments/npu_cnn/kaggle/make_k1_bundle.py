"""Gather what K1 uploads into one flat folder, with sha256 and sizes (local only; nothing is sent).

    $VENV_PY -I experiments/npu_cnn/kaggle/make_k1_bundle.py --user KAGGLE_USERNAME [--cap-min 600] [--smoke]

Writes $DATA_ROOT/work/kaggle_npu/k1_bundle/dataset/ (flat files: the in-order batches from make_k1_data.py, run3 C's
model and its calibration / test / mask files, copies of qat_cnn.py, train_cnn.py, pack_build.py, k1_manifest.json,
dataset-metadata.json) and .../kernel/ (k1_kaggle.py, kernel-metadata.json). Kaggle's CLI uploads a folder's files but
not its sub-folders, so the manifest's "layout" says where each file goes on the other side.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
NPU = HERE.parent
DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
K1 = DATA / "work/kaggle_npu/k1_data"
REF = DATA / "work/npu_cnn/run3_c192b10"
OUT = DATA / "work/kaggle_npu/k1_bundle"
RUN = dict(steps=12000, batch=1024, recal=1000, eval_every=2000, ckpt_every=500, workers=2, seed=1119,
           runs=2, cap_min=660.0)   # run4_qat.sh's settings; GPU 0 half up (K1), GPU 1 even (control); 11 h of 12 h
FILES = {  # dataset file -> (source, place on the Kaggle side under k1work/)
    "seq.bin": (K1 / "seq.bin", "data/seq.bin"),
    "seq_lab.npy": (K1 / "seq_lab.npy", "data/seq_lab.npy"),
    "seq_score.npy": (K1 / "seq_score.npy", "data/seq_score.npy"),
    "val.bin": (K1 / "val.bin", "data/val.bin"),
    "labels_val_part_0.npz": (K1 / "labels_val/part_0.npz", "data/labels_val/part_0.npz"),
    "k1_data_manifest.json": (K1 / "manifest.json", "data/manifest.json"),
    "model.pt": (REF / "model.pt", "ref/model.pt"),
    "calib_input.npy": (REF / "calib_input.npy", "ref/calib_input.npy"),
    "test_input.npy": (REF / "test_input.npy", "ref/test_input.npy"),
    "test_move.npy": (REF / "test_move.npy", "ref/test_move.npy"),
    "test_score.npy": (REF / "test_score.npy", "ref/test_score.npy"),
    "test20k_copy_in_run3_train.npy": (REF / "test20k_copy_in_run3_train.npy", "ref/test20k_copy_in_run3_train.npy"),
    "val21999_copy_in_run3_train.npy": (REF / "val21999_copy_in_run3_train.npy", "ref/val21999_copy_in_run3_train.npy"),
    "qat_cnn.py": (NPU / "qat_cnn.py", "code/qat_cnn.py"),
    "train_cnn.py": (NPU / "train_cnn.py", "code/train_cnn.py"),
    "pack_build.py": (NPU / "dell/puct/pack_build.py", "code/dell/puct/pack_build.py"),
}


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="USERNAME")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dataset-slug", default="npu-cnn-k1-202611")
    ap.add_argument("--kernel-slug", default="npu-cnn-k1-run")
    ap.add_argument("--cap-min", type=float, default=RUN["cap_min"])
    a = ap.parse_args()
    ds, kn = a.out / "dataset", a.out / "kernel"
    ds.mkdir(parents=True, exist_ok=True)
    kn.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (src, _) in FILES.items():
        if not (ds / name).exists() or (ds / name).stat().st_size != src.stat().st_size or name.endswith(".py"):
            shutil.copyfile(src, ds / name)
        files[name] = dict(bytes=(ds / name).stat().st_size, sha256=sha256_file(ds / name))
        assert files[name]["sha256"] == sha256_file(src), name
    run = dict(RUN, cap_min=a.cap_min)
    (ds / "k1_manifest.json").write_text(json.dumps(dict(files=files, layout={k: v[1] for k, v in FILES.items()},
                                                         run=run, note="K1 (reports/npu_k1_rounding.md)"), indent=1))
    (ds / "dataset-metadata.json").write_text(json.dumps(dict(
        title="npu cnn k1 2026-11", id=f"{a.user}/{a.dataset_slug}", licenses=[dict(name="other")],
        description="Private working files for a small training run. Not for redistribution."), indent=1))
    shutil.copyfile(HERE / "k1_kaggle.py", kn / "k1_kaggle.py")
    (kn / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{a.user}/{a.kernel_slug}", title=a.kernel_slug, code_file="k1_kaggle.py", language="python",
        kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True, machine_shape="NvidiaTeslaT4",
        dataset_sources=[f"{a.user}/{a.dataset_slug}"], competition_sources=[], kernel_sources=[], model_sources=[]),
        indent=1))
    total = sum(v["bytes"] for v in files.values())
    print(json.dumps(dict(total_bytes=total, run=run, kernel_py=sha256_file(kn / "k1_kaggle.py")), indent=1))


if __name__ == "__main__":
    main()
