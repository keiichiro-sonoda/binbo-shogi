"""The 160 x 15 net's 8-bit fine-tune on Kaggle (reports/npu_bignet.md 4.1). A copy of k2q_kaggle.py (K2's 8-bit
fine-tune) that changes only where the starting weights come from: the 160 x 15 net's model.pt
(bnq_init_model.pt, in its own private dataset, sha256 filled in by make_bnq_bundle.py, not published) takes the place of the k2q
dataset's model.pt (K2's) as ref/model.pt; everything else is K2's k2q dataset and settings. A checkpoint to resume
from is found by name anywhere under the inputs and taken only by its sha256 (bignet_kaggle.py's pick_ckpt: the
Kaggle CLI may flatten folders). The original k2q_kaggle.py text follows.

K2's 8-bit fine-tune on Kaggle (reports/npu_k2_distill.md): qat_cnn.py train --act-round halfup from K2's
model.pt, with K1's settings (12,000 steps x 1,024, lr 5e-5, seed 1119, recal 1,000), on the first 12,000 batches of
K2's training data with DL Suisho 15b's top-1 move as the move target (make_k2q_data.py). One run on GPU 0.
Written from k1_kaggle.py (input checks, layout, pip) and k2_kaggle.py (the dry run before the long run, the result).

Finds the private dataset (k2q_manifest.json) under /kaggle/input, checks every file's sha256 and that the code in it is
the bundled version, installs cshogi 1.0.9 if missing, lays the flat files out (code/, ref/, data/; symlinks; ref/model.pt
is K2's model, so qat_cnn's --init and pack_build's model are the same file), runs a short dry run (smoke(); files in
smoke/), then the run with a --deadline. If an earlier session's k2q_ckpt/ckpt.pt is attached as another input, the run
resumes from it, only when the fingerprint.json next to it equals this session's (inputs' sha256 and settings).
Writes to /kaggle/working: k2q/ (model.pt, log.tsv, summary.json, qat_eval.json, argmax_*.npy, ckpt.pt, fingerprint.json),
smoke/, train_k2q.log, samples.csv, result.json.
Local test: KT_INPUT=<dataset dir> KT_OUT=<scratch> KT_DEVICE=cpu KT_SKIP_PIP=1 KT_STEPS=... KT_BATCH=...
"""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

CSHOGI = "1.0.9"
OUT = Path(os.environ.get("KT_OUT", "/kaggle/working"))
DEVICE = os.environ.get("KT_DEVICE", "cuda")
T0 = time.time()
EXPECT_CODE_SHA = "@@CODE_SHA@@"     # json of {file: sha256} for the code files, filled in by make_k2q_bundle.py
EXPECT_RESUME = "@@RESUME@@"        # json: null for a session from step 0, or {"ckpt_sha256": ...} of the checkpoint this
                                    # session must resume from (make_k2q_bundle.py --resume-sha); no silent step-0 start
EXPECT_INIT = "@@INIT@@"            # json {"model_sha256": ...} of bnq_init_model.pt, filled in by make_bnq_bundle.py
INIT_NAME = "bnq_init_model.pt"
RUN_OVERRIDE = "@@RUN_OVERRIDE@@"   # json {"cap_min": ...}: this session's time cap, filled in by make_bnq_bundle.py
CODE = ("qat_cnn.py", "train_cnn.py", "pack_build.py")


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"ERR {e}"


def find(name):
    if os.environ.get("KT_INPUT") and name == "k2q_manifest.json":
        return [Path(os.environ["KT_INPUT"]) / name]
    root = Path(os.environ.get("KT_INPUT_ROOT", "/kaggle/input"))
    return sorted(root.glob(f"**/{name}")) if root.exists() else []


def sampler(stop, path):
    with open(path, "w") as f:
        f.write("time,loadavg1,gpu_index,util_gpu,power_w,sm_clock_mhz,temp_c,mem_used_mib\n")
        while not stop.wait(60):
            la = open("/proc/loadavg").read().split()[0]
            q = sh(["nvidia-smi", "--query-gpu=index,utilization.gpu,power.draw,clocks.sm,temperature.gpu,memory.used",
                    "--format=csv,noheader,nounits"])
            for line in (q.splitlines() or ["-,-,-,-,-,-"]):
                f.write(f"{time.strftime('%T')},{la},{line.replace(' ', '')}\n")
            f.flush()


def arg(c, k, v):
    c = list(c)
    if k in c:
        c[c.index(k) + 1] = v
    else:
        c += [k, v]
    return c


def smoke(cmd, sdir, env):
    """A few steps through the paths of the long run on the GPU (the packed fake-quantized forward and backward, the
    activation-scale refresh, eval, save, resume, the deadline stop), so a crash shows in minutes, not hours (K2's first
    session, 11/29). Same command as the run but --steps 6 --recal 2 --eval-every 3 --ckpt-every 2 and its own folder;
    qat_cnn's resume checks --steps, so these checkpoints can never be resumed by the run."""
    base = [x for x in cmd if x != "--resume"]
    for k, v in (("--steps", "6"), ("--recal", "2"), ("--eval-every", "3"), ("--ckpt-every", "2")):
        base = arg(base, k, v)
    far = str(time.time() + 3600)
    passes = (("A_six_steps", arg(base, "--deadline", far), "a"),
              ("B_resume", arg(base, "--deadline", far) + ["--resume"], "a"),
              ("C_deadline", arg(base, "--deadline", "1"), "c"))
    rep = {}
    for name, c, d in passes:
        o = sdir / d
        o.mkdir(parents=True, exist_ok=True)
        c = arg(c, "--out", str(o))
        t = time.time()
        with open(sdir / f"{name}.log", "w") as log:
            rc = subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(cmd[2]), env=env).wait()
        text = (sdir / f"{name}.log").read_text(errors="replace")
        try:
            summ = json.loads((o / "summary.json").read_text())
        except Exception:
            summ = {}
        if name == "A_six_steps":
            ok = (rc == 0 and summ.get("steps") == 6 and summ.get("stopped") == "done" and "QAT_CKPT step 4" in text
                  and "QAT_RESUMED" not in text)
        elif name == "B_resume":
            ok = rc == 0 and "QAT_RESUMED step 4" in text and summ.get("steps") == 6 and summ.get("stopped") == "done"
        else:   # qat_cnn exits 3 when it stops before the last step
            ok = rc == 3 and "QAT_SAVED step 1 stopped deadline" in text and summ.get("stopped") == "deadline"
        rep[name] = dict(rc=rc, ok=ok, secs=round(time.time() - t, 1),
                         summary={k: v for k, v in summ.items() if k in ("steps", "stopped", "minutes", "model_pt_vs_qnet_max_abs_diff")})
        print(f"KT_SMOKE {name} ok={ok} rc={rc} secs={rep[name]['secs']}", flush=True)
        if not ok:
            raise SystemExit(f"KT_SMOKE_FAILED {name} rc={rc} (see smoke/{name}.log)")
    for f in list(sdir.glob("*/ckpt.pt*")) + list(sdir.glob("*/model.pt")) + list(sdir.glob("*/argmax_*.npy")):
        f.unlink()   # no weights or per-position moves in the output but the run's
    for p in sdir.glob("*/pack_tmp"):
        shutil.rmtree(p, ignore_errors=True)
    return rep


def pick_ckpt(allck, want):
    """bignet_kaggle.py's: none for a session from step 0 (want None), else exactly one ckpt.pt under the inputs whose
    sha256 is want["ckpt_sha256"]. Raises SystemExit with a KT_CKPT_* mark otherwise."""
    if want is None:
        if allck:
            raise SystemExit(f"KT_CKPT_UNEXPECTED a checkpoint is attached to a session bundled to start from step 0: {[str(p) for p in allck]}")
        return None
    if not allck:
        raise SystemExit("KT_CKPT_MISSING this session must resume, but no ckpt.pt is attached")
    if len(allck) > 1:
        raise SystemExit(f"KT_CKPT_MANY {[str(p) for p in allck]}")
    if sha256_file(allck[0]) != want["ckpt_sha256"]:
        raise SystemExit("KT_CKPT_MISMATCH the attached ckpt.pt is not the one this session was bundled for")
    return allck[0]


def pick_init(hits, want):
    """The starting weights: exactly one bnq_init_model.pt under the inputs, with the bundled sha256."""
    if len(hits) != 1:
        raise SystemExit(f"KT_INIT_COUNT {INIT_NAME} found {len(hits)} times")
    if sha256_file(hits[0]) != want["model_sha256"]:
        raise SystemExit(f"KT_INIT_MISMATCH {INIT_NAME} is not the file this session was bundled for")
    return hits[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(t_start=time.strftime("%F %T %Z"), device=DEVICE)
    resf = OUT / "result.json"

    def save():
        res["elapsed_secs"] = round(time.time() - T0, 1)
        resf.write_text(json.dumps(res, indent=1))
    try:
        hits = find("k2q_manifest.json")
        if len(hits) != 1:
            raise SystemExit(f"KT_NO_INPUT k2q_manifest.json found {len(hits)} times")
        inp = hits[0].parent
        man = json.loads(hits[0].read_text())
        bad = sorted(k for k, v in man["files"].items() if sha256_file(inp / k) != v["sha256"])
        res["inputs_ok"] = not bad
        if bad:
            raise SystemExit(f"KT_INPUT_SHA_MISMATCH {bad}")
        res["input_sha256"] = {k: v["sha256"] for k, v in man["files"].items()}
        init = pick_init(find(INIT_NAME), json.loads(EXPECT_INIT))
        res["init_sha256"] = json.loads(EXPECT_INIT)["model_sha256"]
        if {k: man["files"][k]["sha256"] for k in CODE} != json.loads(EXPECT_CODE_SHA):
            raise SystemExit("KT_CODE_VERSION_MISMATCH the dataset's code is not the bundled version")
        run = dict(man["run"])
        over = json.loads(RUN_OVERRIDE)
        if set(over) - {"cap_min"}:
            raise SystemExit(f"KT_RUN_OVERRIDE only cap_min may change, got {sorted(over)}")
        run.update(over)
        for k in list(run):
            if os.environ.get("KT_" + k.upper()):
                run[k] = type(run[k])(os.environ["KT_" + k.upper()])
        res["run"] = run
        try:
            from importlib import metadata
            res["cshogi_before"] = metadata.version("cshogi")
        except Exception:
            res["cshogi_before"] = None
            if os.environ.get("KT_SKIP_PIP"):
                raise SystemExit("KT_NO_CSHOGI and KT_SKIP_PIP is set")
            p = subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", f"cshogi=={CSHOGI}"],
                               capture_output=True, text=True)
            (OUT / "pip.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
            if p.returncode:
                raise SystemExit("KT_PIP_FAILED (see pip.log)")
        work = OUT / "k1work"
        for d in ("code/dell/puct", "ref", "data/labels_val"):
            (work / d).mkdir(parents=True, exist_ok=True)
        for k, dst in man["layout"].items():
            t = work / dst
            if not t.exists():
                os.symlink(init if k == "model.pt" else inp / k, t)   # the 160 x 15 net, not K2's, is ref/model.pt
        cpu = [x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")]
        res["host"] = dict(python=platform.python_version(), cpu_model=cpu[0] if cpu else "?", cpu_count=os.cpu_count(),
                           mem=sh(["grep", "MemTotal", "/proc/meminfo"]), nvidia_smi=sh(
                               ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,power.limit,"
                                "clocks.max.sm", "--format=csv,noheader"]))
        import torch
        res["torch"] = dict(version=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        if DEVICE == "cuda" and not torch.cuda.is_available():
            raise SystemExit("KT_NO_GPU")
        deadline = T0 + run["cap_min"] * 60
        out = OUT / "k2q"
        out.mkdir(exist_ok=True)
        fp = dict(inputs=res["input_sha256"], init=res["init_sha256"],
                  run={k: v for k, v in run.items() if k != "cap_min"}, act_round="halfup")
        c1 = pick_ckpt(find("ckpt.pt"), json.loads(EXPECT_RESUME))
        ck = [c1] if c1 else []
        if ck:
            try:
                old = json.loads((ck[0].parent / "fingerprint.json").read_text())
            except Exception:
                old = None
            if old != fp:
                raise SystemExit("KT_CKPT_MISMATCH the attached checkpoint was made with other inputs or settings")
            shutil.copyfile(ck[0], out / "ckpt.pt")
        (out / "fingerprint.json").write_text(json.dumps(fp, indent=1))
        cmd = [sys.executable, "-B", str(work / "code/qat_cnn.py"), "train", "--device", DEVICE,
               "--init", str(work / "ref/model.pt"), "--ref-dir", str(work / "ref"),
               "--val-psv", str(work / "data/val.bin"), "--val-labels", str(work / "data/labels_val"),
               "--seq-data", str(work / "data"), "--act-round", "halfup",
               "--steps", str(run["steps"]), "--batch", str(run["batch"]), "--recal", str(run["recal"]),
               "--eval-every", str(run["eval_every"]), "--ckpt-every", str(run["ckpt_every"]),
               "--workers", str(run["workers"]), "--seed", str(run["seed"]), "--deadline", str(deadline),
               "--out", str(out)] + (["--resume"] if ck else [])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0") if DEVICE == "cuda" else dict(os.environ)
        res["cmd"], res["resumed_from"] = cmd[1:], (str(ck[0]) if ck else None)
        save()
        if os.environ.get("KT_SMOKE", "1") != "0":
            res["smoke"] = smoke(cmd, OUT / "smoke", env)
            save()
        stop = threading.Event()
        threading.Thread(target=sampler, args=(stop, OUT / "samples.csv"), daemon=True).start()
        with open(OUT / "train_k2q.log", "w") as log:
            print(f"KT_TRAIN_START k2q {time.strftime('%T')}", flush=True)
            rc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(work / "code"), env=env).wait()
        stop.set()
        shutil.rmtree(out / "pack_tmp", ignore_errors=True)
        res["train_rc"] = rc
        text = (OUT / "train_k2q.log").read_text(errors="replace").splitlines()
        res["train_tail"] = text[-12:]
        try:
            res["summary"] = json.loads((out / "summary.json").read_text())
        except Exception:
            res["summary"] = None
        print(f"KT_TRAIN_END k2q rc={rc} {time.strftime('%T')}", flush=True)
        # a normal end of a session: the whole run (rc 0, "done", all steps), or the planned deadline stop (rc 3,
        # "deadline") with a checkpoint saved in this run's folder (qat_cnn saves every --ckpt-every steps, not at the
        # stop, so the next session repeats the steps after the last save)
        summ = res["summary"] or {}
        res["stopped"] = summ.get("stopped")
        cks = [int(x.split()[-1]) for x in text if x.startswith("QAT_CKPT step ")]
        res["last_ckpt_step"] = cks[-1] if cks else None
        res["ok"] = (rc == 0 and res["stopped"] == "done" and summ.get("steps") == run["steps"]) or (
            rc == 3 and res["stopped"] == "deadline" and (out / "ckpt.pt").exists() and res["last_ckpt_step"] is not None)
        # the output's fingerprints, to compare with the copies downloaded at home and sent to the laptop
        res["output_sha256"] = {f: sha256_file(out / f) for f in ("model.pt", "ckpt.pt", "summary.json", "log.tsv",
                                                                   "qat_eval.json", "fingerprint.json") if (out / f).exists()}
    except SystemExit as e:
        res["ok"], res["error"] = False, str(e)
        print(f"KT_ERROR {e}", flush=True)
    except Exception as e:  # noqa: BLE001
        res["ok"], res["error"] = False, f"{type(e).__name__}: {e}"
        print(f"KT_ERROR {res['error']}", flush=True)
    finally:
        res["t_end"] = time.strftime("%F %T %Z")
        save()
        shutil.rmtree(OUT / "k1work", ignore_errors=True)
        print("KT_RESULT " + json.dumps({k: res.get(k) for k in ("ok", "error", "train_rc", "stopped", "elapsed_secs")}), flush=True)


if __name__ == "__main__":
    main()
