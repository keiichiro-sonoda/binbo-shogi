"""Gather what K2 uploads into one flat folder, with sha256 and sizes (local only; nothing is sent).

    $VENV_PY -I experiments/npu_cnn/kaggle/make_k2_bundle.py --user KAGGLE_USERNAME [--cap-min 660] [--k2-data DIR --out DIR]
    K3 (its plan is not published): ... --k2-data .../k3_data --out .../k3_bundle --init .../k2q_ref/model.pt
        --lr 3e-4 --seed 1116 --dataset-slug ... --kernel-slug ...   (init.pt goes to data/init.pt; lr, warmup, seed go
        into the manifest's "run" and k2_kaggle.py passes them; without these options the bundle is K2's)

Writes $DATA_ROOT/work/kaggle_npu/k2_bundle/dataset/ (flat files: make_k2_data.py's in-order data = positions with
DL Suisho 15b's values and top-8 policy (not the model), run3's validation positions, copies of k2_train.py and
train_cnn.py, k2_manifest.json, dataset-metadata.json) and .../kernel/ (k2_kaggle.py, kernel-metadata.json). Kaggle's CLI
uploads a folder's files but not its sub-folders, so the manifest's "layout" says where each file goes on the other side.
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
K2 = DATA / "work/kaggle_npu/k2_data"
REF = DATA / "work/npu_cnn/run3_c192b10"
OUT = DATA / "work/kaggle_npu/k2_bundle"
RUN = dict(steps=124860, batch=1024, eval_every=5000, ckpt_every=2000, workers=1, gpus=2, ch=192, blocks=10,
           cap_min=660.0)          # run3 C's updates; 11 h of the 12 h session, then the next session goes on
FILES = {  # dataset file -> (source, place on the Kaggle side under the work folder)
    "seq.bin": (K2 / "seq.bin", "data/seq.bin"),
    "seq.pol": (K2 / "seq.pol", "data/seq.pol"),
    "k2_data_manifest.json": (K2 / "manifest.json", "data/manifest.json"),
    "val.bin": (K1 / "val.bin", "data/val.bin"),
    "labels_val_part_0.npz": (K1 / "labels_val/part_0.npz", "data/labels_val/part_0.npz"),
    "k2_train.py": (HERE / "k2_train.py", "code/k2_train.py"),
    "train_cnn.py": (NPU / "train_cnn.py", "code/train_cnn.py"),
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
    ap.add_argument("--dataset-slug", default="npu-cnn-k2-202611")
    ap.add_argument("--kernel-slug", default="npu-cnn-k2-run")
    ap.add_argument("--cap-min", type=float, default=RUN["cap_min"])
    ap.add_argument("--k2-data", type=Path, default=None, help="another make_k2_data.py output (tests, K3)")
    ap.add_argument("--init", type=Path, default=None, help="K3: the model.pt to start from (k2_train.py --init)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume-sha", default="", help="sha256 of the earlier session's k2/ckpt.pt (its result.json "
                    "output_sha256); the kernel must then resume from exactly that file (attach it as k2_ckpt/ckpt.pt)")
    ap.add_argument("--ckpt-dataset", default="", help="the private dataset slug that holds k2_ckpt/ (with --resume-sha)")
    ap.add_argument("--pin", action="store_true", help="K3: the kernel refuses a dataset whose files differ from this bundle")
    ap.add_argument("--link", action="store_true", help="hard-link the data files instead of copying (same disk)")
    ap.add_argument("--title", default="npu cnn k2 2026-11")
    ap.add_argument("--note", default="K2 (reports/npu_k2_distill.md)")
    a = ap.parse_args()
    if a.k2_data:
        for k in ("seq.bin", "seq.pol", "k2_data_manifest.json"):
            FILES[k] = (a.k2_data / ("manifest.json" if k.endswith(".json") else k), FILES[k][1])
    if a.init:
        FILES["init.pt"] = (a.init, "data/init.pt")
    ds, kn = a.out / "dataset", a.out / "kernel"
    ds.mkdir(parents=True, exist_ok=True)
    kn.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (src, _) in FILES.items():
        if not (ds / name).exists() or (ds / name).stat().st_size != src.stat().st_size or name.endswith((".py", ".json", ".pt")):
            if (ds / name).exists():
                (ds / name).unlink()
            if a.link and not name.endswith((".py", ".json")):   # same disk: a hard link, not an 8.6 GB copy
                os.link(src, ds / name)
            else:
                shutil.copyfile(src, ds / name)
        files[name] = dict(bytes=(ds / name).stat().st_size, sha256=sha256_file(ds / name))
        assert files[name]["sha256"] == sha256_file(src), name
    run = dict(RUN, cap_min=a.cap_min)
    for k in ("lr", "warmup", "seed"):
        if getattr(a, k) is not None:
            run[k] = getattr(a, k)
    (ds / "k2_manifest.json").write_text(json.dumps(dict(files=files, layout={k: v[1] for k, v in FILES.items()},
                                                         run=run, note=a.note), indent=1))
    (ds / "dataset-metadata.json").write_text(json.dumps(dict(
        title=a.title, id=f"{a.user}/{a.dataset_slug}", licenses=[dict(name="other")],
        description="Private working files for a small training run. Not for redistribution."), indent=1))
    code = (HERE / "k2_kaggle.py").read_text()
    for mark, name in (("@@K2_TRAIN_SHA@@", "k2_train.py"), ("@@TRAIN_CNN_SHA@@", "train_cnn.py")):
        assert code.count(mark) == 1
        code = code.replace(mark, files[name]["sha256"])
    assert code.count('"@@FILES_SHA@@"') == 1 and code.count('"@@RESUME_SHA@@"') == 1 and bool(a.resume_sha) == bool(a.ckpt_dataset)
    pin = json.dumps({k: v["sha256"] for k, v in files.items()}) if a.pin else ""
    code = code.replace('"@@FILES_SHA@@"', repr(pin)).replace('"@@RESUME_SHA@@"', repr(a.resume_sha))
    (kn / "k2_kaggle.py").write_text(code)
    (kn / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{a.user}/{a.kernel_slug}", title=a.kernel_slug, code_file="k2_kaggle.py", language="python",
        kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True, machine_shape="NvidiaTeslaT4",
        dataset_sources=[f"{a.user}/{a.dataset_slug}"] + ([f"{a.user}/{a.ckpt_dataset}"] if a.ckpt_dataset else []), competition_sources=[], kernel_sources=[], model_sources=[]),
        indent=1))
    total = sum(v["bytes"] for v in files.values())
    print(json.dumps(dict(total_bytes=total, run=run, kernel_py=sha256_file(kn / "k2_kaggle.py")), indent=1))


if __name__ == "__main__":
    main()
