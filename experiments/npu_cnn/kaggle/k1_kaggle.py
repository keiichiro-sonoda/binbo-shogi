"""K1 on Kaggle (reports/npu_k1_rounding.md): run4's QAT fine-tuning again, with the activations rounded half up.

Runs as a script kernel; also runs locally as a test (KT_INPUT=<dataset dir> KT_OUT=<scratch> KT_DEVICE=cpu ...).
What it does: finds the private dataset (k1_manifest.json) under /kaggle/input, checks every file's sha256, installs
cshogi 1.0.9 with pip if missing, lays the flat files out as qat_cnn.py expects (code/, ref/, data/; symlinks), and
runs `qat_cnn.py train` with run4's settings plus --seq-data, --ckpt-every and a --deadline, twice at once: on GPU 0
with --act-round halfup (the K1 net, output k1/) and on GPU 1 with --act-round even (a control with the same batches and
machine as K1, with run4's rounding, output k1even/).
If ckpt.pt files from an earlier run are attached (another input with k1_ckpt/ckpt.pt, k1even_ckpt/ckpt.pt), each
run resumes from its own. Writes to /kaggle/working: per run the qat_cnn output (model.pt, log.tsv, summary.json,
qat_eval.json, argmax_*.npy, ckpt.pt) and train_<run>.log, samples.csv (GPU use every 60 s), result.json. Settings come from the manifest's "run" (Kaggle passes no
env); KT_* env overrides them for local tests.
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
    if os.environ.get("KT_INPUT") and name == "k1_manifest.json":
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(t_start=time.strftime("%F %T %Z"), device=DEVICE)
    resf = OUT / "result.json"

    def save():
        res["elapsed_secs"] = round(time.time() - T0, 1)
        resf.write_text(json.dumps(res, indent=1))
    try:
        hits = find("k1_manifest.json")
        if len(hits) != 1:
            raise SystemExit(f"KT_NO_INPUT k1_manifest.json found {len(hits)} times")
        inp = hits[0].parent
        man = json.loads(hits[0].read_text())
        bad = sorted(k for k, v in man["files"].items() if sha256_file(inp / k) != v["sha256"])
        res["inputs_ok"] = not bad
        if bad:
            raise SystemExit(f"KT_INPUT_SHA_MISMATCH {bad}")
        res["input_sha256"] = {k: v["sha256"] for k, v in man["files"].items()}
        run = dict(man["run"])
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
                os.symlink(inp / k, t)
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
        ngpu = torch.cuda.device_count() if DEVICE == "cuda" else 2
        runs = [("k1", "halfup", 0), ("k1even", "even", 1)][:max(1, min(2, ngpu, int(run.get("runs", 2))))]
        procs = {}
        stop = threading.Event()
        threading.Thread(target=sampler, args=(stop, OUT / "samples.csv"), daemon=True).start()
        res["runs"] = {}
        for name, rnd, gpu in runs:
            out = OUT / name
            out.mkdir(exist_ok=True)
            ck = [p for p in find("ckpt.pt") if p.parent.name == f"{name}_ckpt"]
            if len(ck) > 1:
                raise SystemExit(f"KT_CKPT_MANY {name} {len(ck)}")
            if ck:
                shutil.copyfile(ck[0], out / "ckpt.pt")
            cmd = [sys.executable, "-B", str(work / "code/qat_cnn.py"), "train", "--device", DEVICE,
                   "--init", str(work / "ref/model.pt"), "--ref-dir", str(work / "ref"),
                   "--val-psv", str(work / "data/val.bin"), "--val-labels", str(work / "data/labels_val"),
                   "--seq-data", str(work / "data"), "--act-round", rnd,
                   "--steps", str(run["steps"]), "--batch", str(run["batch"]), "--recal", str(run["recal"]),
                   "--eval-every", str(run["eval_every"]), "--ckpt-every", str(run["ckpt_every"]),
                   "--workers", str(run["workers"]), "--seed", str(run["seed"]), "--deadline", str(deadline),
                   "--out", str(out)] + (["--resume"] if ck else [])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)) if DEVICE == "cuda" else dict(os.environ)
            log = open(OUT / f"train_{name}.log", "w")
            procs[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(work / "code"), env=env), log)
            res["runs"][name] = dict(act_round=rnd, gpu=gpu, cmd=cmd[1:], resumed_from=str(ck[0]) if ck else None)
            print(f"KT_TRAIN_START {name} {rnd} gpu {gpu} {time.strftime('%T')}", flush=True)
        save()
        rcs = {}
        for name, (p, log) in procs.items():
            rcs[name] = p.wait()
            log.close()
            print(f"KT_TRAIN_END {name} rc={rcs[name]} {time.strftime('%T')}", flush=True)
        stop.set()
        for name in procs:
            r = res["runs"][name]
            r["rc"] = rcs[name]
            r["tail"] = (OUT / f"train_{name}.log").read_text(errors="replace").splitlines()[-12:]
            shutil.rmtree(OUT / name / "pack_tmp", ignore_errors=True)
            try:
                r["summary"] = json.loads((OUT / name / "summary.json").read_text())
            except Exception:
                r["summary"] = None
        rc = max(rcs.values())
        res["train_rc"] = rc
        res["ok"] = rc == 0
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
        print("KT_RESULT " + json.dumps({k: res.get(k) for k in ("ok", "error", "train_rc", "elapsed_secs")}), flush=True)


if __name__ == "__main__":
    main()
