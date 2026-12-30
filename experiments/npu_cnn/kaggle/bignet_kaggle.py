"""Big net on Kaggle (reports/npu_bignet.md): k2_kaggle.py (K2) with only the net shape changed and an explicit resume.
Trains a CNN of another --ch / --blocks from scratch on the same data, teacher and code as K2 (the dataset K2 uploaded,
its k2_train.py and train_cnn.py) on both T4s. RUN_OVERRIDE (filled in by make_bignet_bundle.py, not published) replaces the shape and the
session cap in the manifest's "run". EXPECT_RESUME is null for the session from step 0, or the sha256 of the checkpoint
the session must resume from (its own checkpoint attached as another private dataset; the file is found by its name
ckpt.pt anywhere under the inputs and accepted only by its sha256, since Kaggle's CLI may flatten folders). k2_train.py
itself refuses a checkpoint whose data / code / settings fingerprint differs (K2_CKPT_MISMATCH).
Written from k2_kaggle.py, which was written from k1_kaggle.py; the input checks are the same.

Finds the private dataset (k2_manifest.json) under /kaggle/input, checks every file's sha256, installs cshogi 1.0.9
with pip if missing, lays the flat files out (code/, data/; symlinks), and runs k2_train.py with the manifest's "run"
settings and a --deadline. A checkpoint is accepted only as EXPECT_RESUME says (pick_ckpt).
First a short dry run of the GPU-only paths (smoke(); its files go to smoke/, apart from the run's).
Writes to /kaggle/working: k2/ (model.pt, log.tsv, summary.json, ckpt.pt), smoke/, train_k2.log, samples.csv, result.json.
Local test: KT_INPUT=<dataset dir> KT_OUT=<scratch> KT_DEVICE=cpu KT_SKIP_PIP=1 KT_STEPS=... KT_GPUS=2 ...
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
EXPECT_TRAIN_SHA = "@@K2_TRAIN_SHA@@"     # filled in by make_bignet_bundle.py
EXPECT_CNN_SHA = "@@TRAIN_CNN_SHA@@"
RUN_OVERRIDE = "@@RUN_OVERRIDE@@"       # json: {"ch": .., "blocks": .., "cap_min": ..}
EXPECT_RESUME = "@@RESUME@@"           # json: null (from step 0) or {"ckpt_sha256": ...}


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
    if os.environ.get("KT_INPUT") and name == "k2_manifest.json":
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


def smoke(cmd, out, sdir):
    """A few steps through the GPU-only paths (fp16 autocast, GradScaler, 2 ranks, eval, save, resume, the deadline
    stop) before the long run, so a crash like the first session's (11/29: an int for autocast's `enabled`) shows in
    minutes, not hours. Same command as the run but --steps 6 and its own folder (sdir; the run's out/ is untouched)
    and port; the fingerprint holds --steps, so these checkpoints can never be resumed by the run."""
    def arg(c, k, v):
        c = list(c)
        if k in c:
            c[c.index(k) + 1] = v
        else:
            c += [k, v]
        return c
    base = [x for x in cmd if x != "--resume"]
    world = int(cmd[cmd.index("--gpus") + 1])
    for k, v in (("--steps", "6"), ("--eval-every", "3"), ("--ckpt-every", "2")):
        base = arg(base, k, v)
    far = str(time.time() + 3600)
    passes = (("A_six_steps", arg(base, "--deadline", far), "a"),
              ("B_resume", arg(base, "--deadline", far) + ["--resume"], "a"),
              ("C_deadline", arg(base, "--deadline", "1"), "c"))
    rep = {}
    for i, (name, c, d) in enumerate(passes):
        o = sdir / d
        o.mkdir(parents=True, exist_ok=True)
        c = arg(c, "--out", str(o))
        env = dict(os.environ, MASTER_PORT=str(29521 + i))
        t = time.time()
        with open(sdir / f"{name}.log", "w") as log:
            rc = subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(cmd[2]), env=env).wait()
        text = (sdir / f"{name}.log").read_text(errors="replace")
        try:
            summ = json.loads((o / "summary.json").read_text())
        except Exception:
            summ = {}
        if name == "A_six_steps":
            ok = rc == 0 and summ.get("steps") == 6 and summ.get("stopped") == "done" and "K2_CKPT step 4" in text
        elif name == "B_resume":
            ok = rc == 0 and "K2_RESUMED step 4" in text and summ.get("steps") == 6 and summ.get("stopped") == "done"
        else:   # a planned stop is exactly 3 (k2_train.main); a rank that crashed after the save gives 1
            ok = rc == 3 and "K2_CKPT step 1" in text and summ.get("stopped") == "deadline" and (o / "ckpt.pt").exists()
        if DEVICE == "cuda":   # the paths this is for: both T4s, fp16, and updates really applied (not all skipped)
            ok = ok and summ.get("world") == world and summ.get("amp_fp16") is True
            if name != "C_deadline":
                ok = ok and summ.get("updates_applied", 0) >= 4
        rep[name] = dict(rc=rc, ok=ok, secs=round(time.time() - t, 1), summary=summ)
        print(f"KT_SMOKE {name} ok={ok} rc={rc} secs={rep[name]['secs']}", flush=True)
        if not ok:
            raise SystemExit(f"KT_SMOKE_FAILED {name} rc={rc} (see smoke/{name}.log)")
    for f in list(sdir.glob("*/ckpt.pt*")) + list(sdir.glob("*/model.pt")):   # no weights in the output but the run's
        f.unlink()
    return rep


def pick_ckpt(allck, want):
    """The checkpoint to resume from: none for a session from step 0 (want None), else exactly one ckpt.pt under the
    inputs whose sha256 is want["ckpt_sha256"]. Raises SystemExit with a KT_CKPT_* mark otherwise."""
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(t_start=time.strftime("%F %T %Z"), device=DEVICE)
    resf = OUT / "result.json"

    def save():
        res["elapsed_secs"] = round(time.time() - T0, 1)
        resf.write_text(json.dumps(res, indent=1))
    try:
        hits = find("k2_manifest.json")
        if len(hits) != 1:
            raise SystemExit(f"KT_NO_INPUT k2_manifest.json found {len(hits)} times")
        inp = hits[0].parent
        man = json.loads(hits[0].read_text())
        bad = sorted(k for k, v in man["files"].items() if sha256_file(inp / k) != v["sha256"])
        res["inputs_ok"] = not bad
        if bad:
            raise SystemExit(f"KT_INPUT_SHA_MISMATCH {bad}")
        res["input_sha256"] = {k: v["sha256"] for k, v in man["files"].items()}
        # the training code in the dataset must be the version this runner was bundled with (a stale dataset after a
        # code fix would pass the sha256 check above; make_bignet_bundle.py writes the expected value into this file)
        if man["files"]["k2_train.py"]["sha256"] != EXPECT_TRAIN_SHA or man["files"]["train_cnn.py"]["sha256"] != EXPECT_CNN_SHA:
            raise SystemExit("KT_CODE_VERSION_MISMATCH the dataset's training code is not the bundled version")
        run = dict(man["run"])
        run.update(json.loads(RUN_OVERRIDE))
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
        for d in ("code", "data/labels_val"):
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
        out = OUT / "k2"
        out.mkdir(exist_ok=True)
        ck = pick_ckpt(find("ckpt.pt"), json.loads(EXPECT_RESUME))
        if ck:
            shutil.copyfile(ck, out / "ckpt.pt")
        ngpu = torch.cuda.device_count() if DEVICE == "cuda" else int(run.get("gpus", 2))
        cmd = [sys.executable, "-B", str(work / "code/k2_train.py"), "--device", DEVICE, "--data", str(work / "data"),
               "--val-psv", str(work / "data/val.bin"), "--val-labels", str(work / "data/labels_val"),
               "--steps", str(run["steps"]), "--batch", str(run["batch"]), "--eval-every", str(run["eval_every"]),
               "--ckpt-every", str(run["ckpt_every"]), "--workers", str(run["workers"]), "--gpus", str(min(2, ngpu)),
               "--deadline", str(deadline), "--out", str(out)] + (["--resume"] if ck else [])
        for k in ("ch", "blocks"):
            if k in run:
                cmd += [f"--{k}", str(run[k])]
        res["cmd"], res["resumed_from"] = cmd[1:], (str(ck) if ck else None)
        save()
        if os.environ.get("KT_SMOKE", "1") != "0":
            res["smoke"] = smoke(cmd, out, OUT / "smoke")
            save()
        stop = threading.Event()
        threading.Thread(target=sampler, args=(stop, OUT / "samples.csv"), daemon=True).start()
        with open(OUT / "train_k2.log", "w") as log:
            print(f"KT_TRAIN_START k2 gpus {min(2, ngpu)} {time.strftime('%T')}", flush=True)
            rc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(work / "code")).wait()
        stop.set()
        res["train_rc"] = rc
        res["train_tail"] = (OUT / "train_k2.log").read_text(errors="replace").splitlines()[-12:]
        try:
            res["summary"] = json.loads((out / "summary.json").read_text())
        except Exception:
            res["summary"] = None
        print(f"KT_TRAIN_END k2 rc={rc} {time.strftime('%T')}", flush=True)
        # a normal end of a session: the whole run (rc 0, "done"), or the planned deadline stop (rc 3, "deadline") with the
        # checkpoint of the last step saved; anything else is a fault (the K2 record, not in the public repository)
        summ = res["summary"] or {}
        res["stopped"] = summ.get("stopped")
        cks = [int(x.split()[-1]) for x in (OUT / "train_k2.log").read_text(errors="replace").splitlines()
               if x.startswith("K2_CKPT step ")]
        res["last_ckpt_step"] = cks[-1] if cks else None
        res["ok"] = (rc == 0 and res["stopped"] == "done") or (
            rc == 3 and res["stopped"] == "deadline" and (out / "ckpt.pt").exists() and res["last_ckpt_step"] == summ.get("steps"))
        res["output_sha256"] = {f: sha256_file(out / f) for f in ("model.pt", "ckpt.pt", "summary.json", "log.tsv")
                                if (out / f).exists()}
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
