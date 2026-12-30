"""Task 331 on Kaggle: AobaZero 2025 values (TensorRT fp16) on the residue-7 rows of full_thin.bin, part by part, on
Kaggle's two T4s (a script kernel). A copy for the public repository of the tool that was run: only this
text and the way one package's version is written differ (the same value). The plan it cites is not published.

The copy of the cut3000 notebook (reports/relabel_cut3000_kaggle.md) with the home Aoba tools in
place of the home DL tool. The value path is the home tool's own code, verbatim copies in the dataset: aoba_probe.py
(features, build, TrtNet, to_a), relabel_aoba.py (Infer, fields, guard, canary_check, write_atomic, self_sha),
relabel_aoba_res.py (kept_rows, compute_part, save_part), make_t311.py (the hashes). Only the engine differs: built
here on a T4 by aoba_probe.build (the home recipe), so it is not bit-equal to the home engine.

Steps, each recorded in result.json (nothing about games, wins or verdicts):
  1. sha256 of every input against manifest.json (KT_INPUT_SHA_MISMATCH stops); pip install the cut3000 versions
     (cshogi 1.0.9, onnx 1.23.2, tensorrt-cu13 11.5.0.63).
  2. build (GPU 0): aoba_probe.build with DATA_ROOT under /tmp (the engine and the cast ONNX stay outside the output).
  3. agree (GPU 0): AGREE rows of residue 0 (Task 328 part 0's first kept rows; home values uploaded) and the home
     canary's 512 rows, through rl.Infer with this engine; the canary twice (determinism). Lines (fixed before any
     Kaggle value, plan §3) are applied here (KT_AGREE_OUT_OF_LINE stops before any part) and again at home.
  4. relabel: one worker per GPU (a fresh interpreter, CUDA_VISIBLE_DEVICES set first), the manifest's parts dealt in
     turn. Each part is relabel_aoba_res.compute_part on the uploaded rows file (its sha256 and rows checked, the
     rows re-selected by residue and keep rule, the canary against this run's own agree-stage canary values, z, the
     values guard against the DL values in the rows) and relabel_aoba_res.save_part: z_GGGG.f32, then z_GGGG.json
     (the part's last file: its mark of done; self_sha256, settings_fp). A worker starts a part only if the time left
     before the cap (manifest run.cap_min) is more than run.part_secs_max.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("KT_OUT", "/kaggle/working"))
PKGS = ["cshogi==1.0.9", "onnx==1.23.2", "tensorrt-cu13==11.5.0.63"]
CPU_TEST = bool(os.environ.get("KT_CPU_TEST"))   # local test: no pip, no GPU, a made-up net (FakeInfer)
STAGE_CAP = 1800            # build and agree: seconds each
TMP_ROOT = Path(os.environ.get("KT_TMP_ROOT", "/tmp/kt_aoba"))   # DATA_ROOT of the copies: the engine goes here
# agree lines (plan §3, fixed 12/18 before any Kaggle value; home: TensorRT fp16 vs torch fp32 mean 4.22, max 34,
# p99 16 on 20,000 rows, work/task328/probe/check.json). Kaggle fp16 vs home fp16, on a = clip(rint(600 z)).
AGREE_MEAN = (0.5, 12.0)    # mean |a_kaggle - a_home|: below 0.5 is not another engine (a wiring error), above 12 too far
AGREE_MAX = 150             # max |a_kaggle - a_home|
AGREE_CORR_MIN = 0.999      # corr(a_kaggle, a_home) over |a_home| < 30000
AGREE_FLIP_MAX = 0.001      # sign(a_kaggle) != sign(a_home) over |a_home| >= 200
VALUE_CODE = ("relabel_aoba.py", "aoba_probe.py", "make_t311.py")    # relabel_aoba.code_sha's files, in its order
TOOLS = VALUE_CODE + ("relabel_aoba_res.py",)

STAGE = r'''
import json, os, sys, time
from pathlib import Path
a = json.loads(sys.argv[1])
os.environ["DATA_ROOT"] = a["data_root"]       # before the imports: aoba_probe.OUT (the engine) is under /tmp
sys.path.insert(0, a["inp"])
import numpy as np
import aoba_probe as ap
import relabel_aoba as rl
import relabel_aoba_res as rr
ap.MODEL = Path(a["inp"]) / "model.onnx"
res = dict(stage=a["stage"], gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), slot=os.environ.get("KT_SLOT"))


class FakeInfer:                                   # the local test only: z from the packed sfen bytes
    def __call__(self, sfens, plies):
        s = np.asarray(sfens)[:, :8].astype(np.int64).sum(1)
        return ((s % 4001) - 2000).astype(np.float32) / np.float32(600.0)

    def close(self):
        pass


def make_infer():
    return FakeInfer() if a.get("cpu_test") else rl.Infer(a["workers"])


def build():
    if a.get("cpu_test"):
        res.update(engine_sha256="cpu-test", trt="cpu-test")
        return
    import tensorrt as trt
    t = time.time()
    ap.build()                                     # the home recipe: fp16 and fp32 plans under ap.OUT/trt
    plan = ap.OUT / "trt/aoba_fp16_logit.plan"
    res.update(build_secs=round(time.time() - t, 1), engine_sha256=ap.sha256_file(plan),
               engine_bytes=plan.stat().st_size, trt=trt.__version__, plan_dir=str(ap.OUT / "trt"))


def agree():
    inp, out = Path(a["inp"]), Path(a["out"])
    raw = (inp / "agree_rows.bin").read_bytes()
    kr = rr.kept_rows(raw, a["keep"], 0)           # residue 0 and the keep rule: the hash code on this numpy
    if len(kr) != len(raw) // 40:
        raise SystemExit(f"KT_HASH_MISMATCH {len(kr)} of {len(raw) // 40} agree rows are residue 0 here")
    sf, pl, _ = rl.fields(kr)
    csf, cpl = np.load(inp / "canary_sfen.npy"), np.load(inp / "canary_ply.npy")
    inf = make_infer()
    try:
        t = time.time()
        za = np.asarray(inf(sf, pl), dtype="<f4")
        res["agree_secs"] = round(time.time() - t, 1)
        z1 = np.asarray(inf(csf, cpl), dtype="<f4")
        z2 = np.asarray(inf(csf, cpl), dtype="<f4")
    finally:
        inf.close()
    np.savez(out / "agree.npz", z_agree=za, z_canary=z1, z_canary2=z2)
    res.update(rows=int(len(za)), env=rl.env_info())


def relabel():
    inp = Path(a["inp"])
    out = Path(a["out"]) / "z"
    out.mkdir(parents=True, exist_ok=True)
    ag = np.load(Path(a["out"]) / "agree.npz")
    canary = (np.load(inp / "canary_sfen.npy"), np.load(inp / "canary_ply.npy"), np.array(ag["z_canary"]))
    res.update(env=rl.env_info(), engine_sha256="cpu-test" if a.get("cpu_test") else
               ap.sha256_file(ap.OUT / "trt/aoba_fp16_logit.plan"))      # what this worker loads (review r1, MID 4)
    rl.write_atomic(Path(a["out"]) / f"relabel_env_{res['slot']}.json",  # before any part: kept if killed (r2, MID 1)
                    json.dumps(dict(slot=res["slot"], env=res["env"], engine_sha256=res["engine_sha256"])).encode())
    inf = make_infer()
    done = []
    try:
        for j in a["jobs"]:
            left = a["deadline"] - time.time()
            if left < a["part_secs_max"]:
                res["stopped_at_cap"] = dict(part=j["g"], secs_left=round(left))
                print(f"KT_CAP before part {j['g']}", flush=True)
                break
            t = time.time()
            kr, z, num_c, num_v = rr.compute_part(inp / j["file"], dict(rows=j["rows"], sha256=j["kept_sha256"]),
                                                  a["keep"], a["residue"], inf, canary, j["rows"], j["g"])
            prec = rr.save_part(out, j["g"], j["run"], j["k"], dict(src_lo=j["src_lo"], src_hi=j["src_hi"],
                                                                     sha256=j["src_sha256"]),
                                kr, z, a["fp"], num_c, num_v, a["residue"], t)
            done.append([j["g"], prec["rows"], prec["secs"]])
            print("KT_PART " + json.dumps(dict(g=j["g"], rows=prec["rows"], secs=prec["secs"],
                                               rows_per_s=prec["rows_per_s"], corr=num_v["corr_a_d"],
                                               flip=num_v["flip_absd200"], canary_max=num_c["max"])), flush=True)
    finally:
        inf.close()
        res["done"] = done


if __name__ == "__main__":            # the feature pool (spawn) re-imports this file as __mp_main__
    t0 = time.time()
    try:
        {"build": build, "agree": agree, "relabel": relabel}[a["stage"]]()
        res["ok"] = True
    except BaseException as e:
        res["ok"] = False
        res["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        res["wall_secs"] = round(time.time() - t0, 1)
        (Path(a["out"]) / f"stage_{a['stage']}_{res['slot']}.json").write_text(json.dumps(res, indent=1))
'''


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def value_code_sha(d):
    """relabel_aoba.code_sha's recipe over the copies in d (= the home value_code_sha256 when they are the home files)."""
    h = hashlib.sha256()
    for name in VALUE_CODE:
        h.update((Path(d) / name).read_bytes())
    return h.hexdigest()


def parts_list_sha(parts):
    return hashlib.sha256(json.dumps([[p["g"], p["run"], p["k"], p["src_lo"], p["src_sha256"], p["kept_sha256"]]
                                      for p in parts]).encode()).hexdigest()


def agree_stats(zk, zh, to_a):
    """Kaggle values zk against home values zh (same rows), on a = to_a(z)."""
    ak, ah = to_a(np.asarray(zk)).astype(np.int64), to_a(np.asarray(zh)).astype(np.int64)
    d = np.abs(ak - ah)
    nm = np.abs(ah) < 30000
    big = np.abs(ah) >= 200
    corr = float(np.corrcoef(ak[nm], ah[nm])[0, 1]) if nm.sum() > 2 else float("nan")
    return dict(rows=int(len(d)), mean=float(d.mean()), max=int(d.max()), same=float(np.mean(d == 0)), corr=corr,
                flip=float(np.mean(np.sign(ak[big]) != np.sign(ah[big]))) if big.any() else 0.0)


def agree_ok(s):
    """The lines on the raw (unrounded) numbers; nan fails."""
    return bool(AGREE_MEAN[0] <= s["mean"] <= AGREE_MEAN[1] and s["max"] <= AGREE_MAX and s["corr"] >= AGREE_CORR_MIN
                and s["flip"] <= AGREE_FLIP_MAX)


def settings_of(man, eng, trt_v, env, vcode, wsha, zc_sha, ap, rl, mt):
    """The run's settings; their h16 is the settings_fp every part record carries (recomputed at home)."""
    run = man["run"]
    return dict(task="task331_kaggle", route="trt16", place="kaggle", run=run["name"], residue=run["residue"],
                mod=mt.MOD, keep=run["keep"], model_sha256=man["files"]["model.onnx"]["sha256"], engine_sha256=eng,
                trt=trt_v, value_code_sha256=vcode, wrapper_value_sha256=wsha, batch=ap.BATCH, scale=ap.SCALE,
                clamp=ap.CLAMP, input="aoba_probe.feats (ply = PSV gamePly, draw_ply 0)",
                canary=dict(n=rl.CANARY_N, ref="this run's agree stage z_canary", z_ref_sha256=zc_sha,
                            mean_max=rl.CANARY_MEAN_MAX, max_max=rl.CANARY_MAX_MAX),
                guard=dict(corr_min=rl.CORR_MIN, flip_max=rl.FLIP_MAX), parts_list_sha256=parts_list_sha(run["parts"]),
                pkgs=PKGS, env=env)


def read_env(out, slot):
    """relabel_env_<slot>.json, written by the worker of that slot before its first part (None if missing/broken)."""
    try:
        x = json.loads((Path(out) / f"relabel_env_{slot}.json").read_text())
        return x if isinstance(x, dict) else None
    except (OSError, ValueError):
        return None


def slot_of(parts, g, n=2):
    """The worker slot a part was dealt to (main's deal: the i-th part of the manifest goes to i % n)."""
    return [p["g"] for p in parts].index(g) % n


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"ERR {e}"


def find_input():
    if os.environ.get("KT_INPUT"):
        return Path(os.environ["KT_INPUT"])
    hits = sorted(Path("/kaggle/input").glob("**/manifest.json"))
    if len(hits) != 1:
        raise SystemExit(f"KT_NO_INPUT manifest.json found {len(hits)} times under /kaggle/input")
    return hits[0].parent


def run_stage(stage, gpus, cap, **kw):
    """One fresh interpreter per GPU, in parallel; each is killed at `cap` seconds (a hang ends the stage, not the
    session). Returns the return codes and the stage records."""
    script = OUT / "aoba_stage.py"
    script.write_text(STAGE)
    procs = []
    for g, extra in gpus:
        arg = json.dumps(dict(out=str(OUT), stage=stage, **kw, **extra))
        log = open(OUT / f"stage_{stage}_{g}.log", "w")
        procs.append((subprocess.Popen([sys.executable, str(script), arg], stdout=log, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, KT_SLOT=str(g),       # the local test sees no GPU at all
                                                CUDA_VISIBLE_DEVICES="" if CPU_TEST else str(g))), log, g))
    rcs, end = [], time.time() + cap
    for p, log, g in procs:
        try:
            rcs.append(p.wait(timeout=max(1, end - time.time())))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rcs.append("timeout")
        log.close()
    outs = []
    for _, _, g in procs:
        f = OUT / f"stage_{stage}_{g}.json"
        outs.append(json.loads(f.read_text()) if f.exists() else dict(ok=False, error="no stage json"))
    return rcs, outs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = dict(t_start=time.strftime("%F %T %Z"), pkgs=PKGS)

    def save():
        res["elapsed_secs"] = round(time.time() - t0, 1)
        (OUT / "result.json").write_text(json.dumps(res, indent=1))
    try:
        if TMP_ROOT.exists():
            shutil.rmtree(TMP_ROOT)
        inp = find_input()
        man = json.loads((inp / "manifest.json").read_text())
        bad = sorted(k for k, v in man["files"].items() if sha256_file(inp / k) != v["sha256"])
        res["inputs_ok"] = not bad
        res["input_sha256"] = {k: v["sha256"] for k, v in man["files"].items()}
        if bad:
            raise SystemExit(f"KT_INPUT_SHA_MISMATCH {bad}")
        run = man["run"]
        res.update(run_name=run["name"], residue=run["residue"], cap_min=run["cap_min"],
                   part_secs_max=run["part_secs_max"])
        deadline = t0 + run["cap_min"] * 60
        os.environ["DATA_ROOT"] = str(TMP_ROOT)        # before the copies are imported (aoba_probe.OUT under /tmp)
        sys.path.insert(0, str(inp))
        import aoba_probe as ap
        import make_t311 as mt
        import relabel_aoba as rl
        import relabel_aoba_res as rr
        res["host"] = dict(python=sys.version.split()[0], cpu_count=os.cpu_count(), numpy=np.__version__,
                           nvidia_smi="cpu-test" if CPU_TEST else sh(
                               ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,power.limit",
                                "--format=csv,noheader"]))
        if not CPU_TEST:
            p = subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", *PKGS], capture_output=True,
                               text=True)
            (OUT / "pip.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
            res["pip_rc"] = p.returncode
            save()
            if p.returncode:
                raise SystemExit("KT_PIP_FAILED (see pip.log)")
        ngpu = 2 if CPU_TEST else len([x for x in sh(["nvidia-smi", "-L"]).splitlines() if x.startswith("GPU ")])
        if ngpu < 2:                       # the time per run is planned for two T4s
            raise SystemExit(f"KT_NOT_TWO_GPUS nvidia-smi lists {ngpu}")
        gpus = [0, 1]
        cpus = os.cpu_count() or 2
        base = dict(inp=str(inp), data_root=str(TMP_ROOT), cpu_test=CPU_TEST, keep=run["keep"],
                    residue=run["residue"], workers=max(1, cpus // len(gpus)))
        for stage, cap in (("build", STAGE_CAP), ("agree", STAGE_CAP)):
            t = time.time()
            rcs, outs = run_stage(stage, [(0, {})], cap, **base)
            res[stage] = dict(rcs=rcs, outs=outs, secs=round(time.time() - t, 1))
            print(f"KT_STAGE {stage} rcs={rcs} {time.strftime('%T')}", flush=True)
            save()
            if any(rcs):
                raise SystemExit(f"KT_STAGE_FAILED {stage} " + "; ".join(str(o.get("error")) for o in outs))
        z = np.load(OUT / "agree.npz")
        za_home = np.fromfile(inp / "agree_home_z.f32", dtype="<f4")
        zc_home = np.load(inp / "canary_home_z.npy")
        st = dict(agree=agree_stats(z["z_agree"], za_home, ap.to_a), canary=agree_stats(z["z_canary"], zc_home, ap.to_a))
        det_ok, det = rl.canary_check(z["z_canary2"], z["z_canary"])
        res["agree_check"] = dict(st, determinism=det, determinism_ok=det_ok,
                                  ok=bool(agree_ok(st["agree"]) and agree_ok(st["canary"]) and det_ok))
        save()
        print("KT_AGREE " + json.dumps(res["agree_check"]), flush=True)
        if not CPU_TEST and not res["agree_check"]["ok"]:
            raise SystemExit("KT_AGREE_OUT_OF_LINE " + json.dumps(res["agree_check"]))
        b0 = res["build"]["outs"][0]
        settings = settings_of(man, b0["engine_sha256"], b0["trt"], res["agree"]["outs"][0]["env"],
                               value_code_sha(inp), rr.wrapper_value_sha(),
                               hashlib.sha256(np.ascontiguousarray(z["z_canary"], dtype="<f4").tobytes()).hexdigest(),
                               ap, rl, mt)
        fp = rr.h16(settings)
        res.update(settings=settings, settings_fp=fp)
        jobs = run["parts"]
        per = {g: [j for j in jobs if slot_of(jobs, j["g"], len(gpus)) == g] for g in gpus}
        t = time.time()
        rcs, outs = run_stage("relabel", [(g, dict(jobs=per[g])) for g in gpus],
                              max(60, deadline - time.time() + run["part_secs_max"]), **base, deadline=deadline,
                              part_secs_max=run["part_secs_max"], fp=fp)
        res["relabel"] = dict(rcs=rcs, outs=outs, secs=round(time.time() - t, 1))
        zd = OUT / "z"
        done = sorted(int(p.stem.split("_")[1]) for p in zd.glob("z_*.json")) if zd.exists() else []
        res["parts_done"] = [g for g in done if rl.part_ok(zd, g, fp)]      # from the disk: a killed worker too
        res["parts_bad"] = sorted(set(done) - set(res["parts_done"]))
        res["parts_wanted"] = [j["g"] for j in jobs]
        res["worker_stops"] = [o.get("stopped_at_cap") for o in outs]
        res["relabel_env"] = [read_env(OUT, g) for g in gpus]
        res["workers_same_env"] = all(e is not None and e.get("env") == settings["env"] and e.get("engine_sha256") ==
                                      settings["engine_sha256"] for e in res["relabel_env"])
        rows = {j["g"]: j["rows"] for j in jobs}
        res["rows_done"] = sum(rows.get(g, 0) for g in res["parts_done"])
        res["rows_per_s_sum"] = round(res["rows_done"] / max(1.0, res["relabel"]["secs"]), 1)
        res["ok"] = (all(rc == 0 for rc in rcs) and res["parts_done"] == sorted(rows) and not res["parts_bad"]
                     and res["workers_same_env"])
        res["capped"] = any(res["worker_stops"])
    except SystemExit as e:
        res["error"] = str(e)
        res["ok"] = False
    finally:
        for tmp in (OUT / "z").glob("*.tmp") if (OUT / "z").exists() else []:
            tmp.unlink()
        if TMP_ROOT.exists():
            shutil.rmtree(TMP_ROOT)          # the engines (not in the output anyway: outside /kaggle/working)
        res["t_end"] = time.strftime("%F %T %Z")
        save()
        print("KT_RESULT " + json.dumps({k: res.get(k) for k in ("ok", "error", "rows_done", "rows_per_s_sum",
                                                                   "elapsed_secs")}), flush=True)


if __name__ == "__main__":
    main()
