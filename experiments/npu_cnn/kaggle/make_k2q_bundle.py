"""Gather what K2's 8-bit fine-tune uploads into one flat folder, with sha256 and sizes (local only; nothing is sent).
Written from make_k1_bundle.py.

    $VENV_PY -I experiments/npu_cnn/kaggle/make_k2q_bundle.py --user KAGGLE_USERNAME [--cap-min 660]
    K3 (its plan is not published): ... --seq .../k3q_data --model .../k3_ref/model.pt --out .../k3q_bundle
        --dataset-slug ... --kernel-slug ...   (the same files and run; only the batches and the starting model differ)

Writes $DATA_ROOT/work/kaggle_npu/k2q_bundle/dataset/ (flat files: make_k2q_data.py's in-order batches, K1's validation
files, K2's model (k2q_ref/model.pt: the weights of K2's model.pt read with weights_only=True and written again) as
ref/model.pt, run3 C's calibration / test / mask files, copies of qat_cnn.py, train_cnn.py, pack_build.py,
k2q_manifest.json, dataset-metadata.json) and .../kernel/ (k2q_kaggle.py with the code's sha256 filled in,
kernel-metadata.json). The manifest's "layout" says where each file goes on the other side.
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
KN = DATA / "work/kaggle_npu"
SEQ = KN / "k2q_data"
K1 = KN / "k1_data"
REF = DATA / "work/npu_cnn/run3_c192b10"
OUT = KN / "k2q_bundle"
RUN = dict(steps=12000, batch=1024, recal=1000, eval_every=2000, ckpt_every=500, workers=2, seed=1119,
           cap_min=660.0)   # K1's settings (run4_qat.sh's); 11 h of the 12 h session
FILES = {  # dataset file -> (source, place on the Kaggle side under k1work/)
    "seq.bin": (SEQ / "seq.bin", "data/seq.bin"),
    "seq_lab.npy": (SEQ / "seq_lab.npy", "data/seq_lab.npy"),
    "seq_score.npy": (SEQ / "seq_score.npy", "data/seq_score.npy"),
    "k2q_data_manifest.json": (SEQ / "manifest.json", "data/manifest.json"),
    "val.bin": (K1 / "val.bin", "data/val.bin"),
    "labels_val_part_0.npz": (K1 / "labels_val/part_0.npz", "data/labels_val/part_0.npz"),
    "model.pt": (KN / "k2q_ref/model.pt", "ref/model.pt"),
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
    ap.add_argument("--dataset-slug", default="npu-cnn-k2q-202611")
    ap.add_argument("--kernel-slug", default="npu-cnn-k2q-run")
    ap.add_argument("--cap-min", type=float, default=RUN["cap_min"])
    ap.add_argument("--seq", type=Path, default=None, help="K3: another make_k2q_data.py output")
    ap.add_argument("--model", type=Path, default=None, help="K3: the model.pt to fine-tune (weights_only rewrite)")
    ap.add_argument("--title", default="npu cnn k2q 2026-11")
    ap.add_argument("--note", default="K2's 8-bit fine-tune (reports/npu_k2_distill.md)")
    ap.add_argument("--resume-sha", default="", help="sha256 of the earlier session's k2q/ckpt.pt (its result.json "
                    "output_sha256); the kernel then must resume from exactly that file")
    ap.add_argument("--ckpt-dataset", default="", help="the private dataset slug that holds k2q_ckpt/ (with --resume-sha)")
    a = ap.parse_args()
    if a.seq:
        for k in ("seq.bin", "seq_lab.npy", "seq_score.npy"):
            FILES[k] = (a.seq / k, FILES[k][1])
        FILES["k2q_data_manifest.json"] = (a.seq / "manifest.json", FILES["k2q_data_manifest.json"][1])
    if a.model:
        FILES["model.pt"] = (a.model, FILES["model.pt"][1])
    ds, kn = a.out / "dataset", a.out / "kernel"
    ds.mkdir(parents=True, exist_ok=True)
    kn.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (src, _) in FILES.items():
        if not (ds / name).exists() or (ds / name).stat().st_size != src.stat().st_size or name.endswith((".py", ".json", ".pt")):
            shutil.copyfile(src, ds / name)
        files[name] = dict(bytes=(ds / name).stat().st_size, sha256=sha256_file(ds / name))
        assert files[name]["sha256"] == sha256_file(src), name
    run = dict(RUN, cap_min=a.cap_min)
    (ds / "k2q_manifest.json").write_text(json.dumps(dict(files=files, layout={k: v[1] for k, v in FILES.items()},
                                                          run=run, note=a.note), indent=1))
    (ds / "dataset-metadata.json").write_text(json.dumps(dict(
        title=a.title, id=f"{a.user}/{a.dataset_slug}", licenses=[dict(name="other")],
        description="Private working files for a small training run. Not for redistribution."), indent=1))
    code = json.dumps({k: files[k]["sha256"] for k in ("qat_cnn.py", "train_cnn.py", "pack_build.py")})
    src = (HERE / "k2q_kaggle.py").read_text()
    assert src.count('"@@CODE_SHA@@"') == 1
    assert src.count('"@@RESUME@@"') == 1 and bool(a.resume_sha) == bool(a.ckpt_dataset)
    resume = json.dumps({"ckpt_sha256": a.resume_sha} if a.resume_sha else None)
    (kn / "k2q_kaggle.py").write_text(src.replace('"@@CODE_SHA@@"', repr(code)).replace('"@@RESUME@@"', repr(resume)))
    (kn / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{a.user}/{a.kernel_slug}", title=a.kernel_slug, code_file="k2q_kaggle.py", language="python",
        kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True, machine_shape="NvidiaTeslaT4",
        dataset_sources=[f"{a.user}/{a.dataset_slug}"] + ([f"{a.user}/{a.ckpt_dataset}"] if a.ckpt_dataset else []), competition_sources=[], kernel_sources=[], model_sources=[]),
        indent=1))
    total = sum(v["bytes"] for v in files.values())
    print(json.dumps(dict(total_bytes=total, run=run, code=json.loads(code), resume=json.loads(resume),
                     kernel_py=sha256_file(kn / "k2q_kaggle.py")), indent=1))


if __name__ == "__main__":
    main()
