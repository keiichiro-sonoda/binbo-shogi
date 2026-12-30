"""Stage 1d of docs/new_positions_plan_2026-12-10.md: put DL Suisho 15b's value (and top-8 moves) on every row of
stage 1c's output (np_s1c.bin, 299,651,176 rows), on the home GPU through TensorRT fp16. A thin wrapper: the home relabel
tool (relabel_dl15b.py) and the TensorRT runner (trt_speed.py) are imported
and NOT changed; their module globals (SRC, START, PART, PUBLIC, CHECK_START, CHECK, trt_speed.WORK) are set here, the
way the Kaggle notebook (kaggle_relabel_cut.py, not published) sets them.

What a part is: rows [k*PART, (k+1)*PART) of the input, written by the home tool's own write_part with the Labeler's net
swapped for the TensorRT engine: part_KKKK.bin (the same 40-byte rows, only `score` = round(600 x logit) replaced),
part_KKKK.pol (top-8 moves, 32 bytes a row), part_KKKK.json (sha256s, check_mae). After write_part this wrapper reads the
part back and checks that every byte outside `score` (bytes 32-33) is the input's, and the row count; then it writes
part_KKKK.s1d.json (the route: trt, home, GPU, versions, the engine's sha256) LAST: that file is the part's done mark.

The value checks (lines written before the run, docs/new_positions_plan_2026-12-10.md §10):
  agree: before any part, the first AGREE rows of the input (default: the whole first part) through the home tool's
         torch fp16 path (the path that labelled the current 3.197e9 rows) and through TensorRT, on the same GPU:
         mean |diff| of the stored scores <= 20 and top-1 move the same >= 97% (else NP_S1D_AGREE_OUT_OF_LINE, no part).
  check: every part scores the first 512 rows of relabel r1 part 0 (binbo's own rows, home torch values) and records
         check_mae = mean |TensorRT - home torch| over |home| < 3000 (the check of reports/relabel_cut3000_kaggle.md). 5..12 or stop.

Resumable: a part counts as done only if its .s1d.json, .json, .bin and .pol all match (sha256, sizes, this run's
settings fingerprint); anything else is written again (stray *.tmp are deleted). `touch <out>/STOP` stops before the next
part (exit 3, NP_S1D_STOPPED); the same command resumes (a STOP left from before is removed at start, NP_S1D_STOP_CLEARED).
A second start on the same directory stops untouched (flock, exit 4, NP_S1D_ALREADY_RUNNING). The run record (run.json,
written once) holds the settings; a resume with other settings (input, engine, model, code, versions, GPU) stops
(NP_S1D_SETTINGS_CHANGED, exit 5).

    $VENV_PY -I relabel_s1d.py run [--out DIR]       the run (GPU; TensorRT from ~/binbo-shogi-data/trt_pkgs_20261128)
    $VENV_PY -I relabel_s1d.py gpu-check            before the start: engine loads, 2,048 rows both paths
    $VENV_PY -I relabel_s1d.py status --out DIR
    $VENV_PY -I relabel_s1d.py verify --out DIR                    after: every part again + the whole-run record
    $VENV_PY -I relabel_s1d.py selftest                            CPU only (no GPU, no TensorRT): tiny parts
    $VENV_PY -I relabel_s1d.py quicktest                           under a second, no model (the review-1 fixes)
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TDL = HERE.parent / "teacher_dl/dl15b"
sys.path.insert(0, str(TDL))
import relabel_dl15b as r  # noqa: E402  (not changed; its globals are set below)
import trt_speed as ts     # noqa: E402  (not changed; TrtNet reads ts.WORK / model_fp16_logit.plan)

DATA = r.DATA
INPUT = DATA / "work/new_positions_s1c/final/np_s1c.bin"
INPUT_RECORD = DATA / "work/new_positions_s1c/final/np_s1c.json"
OUT = DATA / "work/new_positions_s1d"
ENGINE_DIR = DATA / "work/trt_dl15b"
TRT_PKGS = DATA / "trt_pkgs_20261128"      # tensorrt-cu13 11.5.0, build 63 (11/28). `-I` ignores PYTHONPATH, so it goes on sys.path
ENGINE_SHA256 = "b1ea2f540ee8956ff83d9eeb6e0b012f636250451dfd65c940c6be09c1425584"   # built 11/28 (trt_speed.py build)
MODEL_SHA256 = "4c9e656f01b3ec692478965ee222a2116b73310368ed5aa499f1be1451484c0d"
CHECK_FILE = DATA / "work/relabel_dl15b/r1/part_0000.bin"     # its first 512 rows: binbo's own home torch values
CHECK_FILE_SHA256 = "890c020f440cdcf5bbf9e0c924b0eda9e5f574f20f9da65a2f9c4fa6ddba7dcf"   # = r1/part_0000.json
PART = 5_000_000
CHECK = 512
AGREE = PART
CHECK_LO, CHECK_HI = 5.0, 12.0
AGREE_MEAN_MAX, AGREE_TOP1_MIN = 20.0, 0.97
REC = 40
SCORE = slice(32, 34)


def sha256_file(p, block=1 << 24):
    return r.sha256_file(p, block)


def code_sha():
    h = hashlib.sha256()
    for p in (Path(__file__).resolve(), TDL / "relabel_dl15b.py", TDL / "dl15b_speed.py", TDL / "trt_speed.py"):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def setup(inp, part, check_file, check):
    """The home tool's globals for this run (the tool itself is not changed)."""
    r.SRC = Path(inp)
    r.START = 0
    r.PART = part
    r.PUBLIC = Path(check_file)
    r.CHECK_START = 0
    r.CHECK = check


def gpu_busy():
    """The compute processes nvidia-smi lists (the training must not be running). None if nvidia-smi is not there."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode:
        return None
    return [x.strip() for x in out.stdout.splitlines() if x.strip()]


def trt_version():
    try:
        import tensorrt
        return tensorrt.__version__
    except ImportError:
        return None


def input_record(inp, record):
    """The input's rows and sha256 (read whole, ~1 min for 12 GB), checked against stage 1c's record."""
    inp = Path(inp)
    st = inp.stat()
    if st.st_size % REC:
        raise SystemExit(f"NP_S1D_INPUT_BAD {inp} is not whole 40-byte rows")
    h = sha256_file(inp)
    st2 = inp.stat()
    if (st.st_ino, st.st_size, st.st_mtime_ns) != (st2.st_ino, st2.st_size, st2.st_mtime_ns):
        raise SystemExit(f"NP_S1D_INPUT_CHANGED {inp} changed while it was hashed")
    rows = st.st_size // REC
    if record is not None:
        want = json.loads(Path(record).read_text())
        if want["sha256"] != h or want["rows"] != rows:
            raise SystemExit(f"NP_S1D_INPUT_MISMATCH {inp}: rows {rows} sha256 {h[:12]} vs the record "
                             f"rows {want['rows']} sha256 {want['sha256'][:12]}")
    return dict(input=str(inp), input_rows=rows, input_size=st.st_size, input_sha256=h, input_inode=st.st_ino,
                input_mtime_ns=st.st_mtime_ns, input_record=str(record) if record else None)


def settings(a, inp_rec, cpu_test):
    env = r.env_info()
    return dict(inp_rec, part=a.part, batch=r.BATCH, scale=r.SCALE, check=a.check, check_file=str(a.check_file),
                check_file_sha256=sha256_file(a.check_file), engine=str(Path(a.engine_dir) / "model_fp16_logit.plan"),
                engine_sha256=("cpu-test" if cpu_test else sha256_file(Path(a.engine_dir) / "model_fp16_logit.plan")),
                model_sha256=sha256_file(r.MODEL), code_sha256=code_sha(), env=env, tensorrt=trt_version(),
                route=("cpu-test" if cpu_test else "trt"), place="home", half=True, top_moves=r.TOP,
                pol_bytes=r.POL_DTYPE.itemsize, agree=a.agree, workers=a.workers)


def nparts(rows, part):
    return (rows + part - 1) // part


def check_ok(m, line):
    """A part's recorded check value: a finite number, and in [CHECK_LO, CHECK_HI] on the TensorRT route."""
    return isinstance(m, (int, float)) and bool(np.isfinite(m)) and (not line or CHECK_LO <= m <= CHECK_HI)


def done_ok(out, k, rows_total, fp, line=True):
    """The part's four files match each other and this run (the home tool's part_ok, then the done mark), and its
    recorded check value is in line (review 2: else the part is written again on a resume)."""
    m = out / f"part_{k:04d}.s1d.json"
    if not (m.exists() and r.part_ok(out, k, rows_total, fp)):
        return False
    try:
        rec = json.loads(m.read_text())
        pj = json.loads((out / f"part_{k:04d}.json").read_text())
        return (rec["part"] == k and rec["settings_fp"] == fp and rec["sha256"] == pj["sha256"]
                and rec["pol_sha256"] == pj["pol_sha256"] and rec["outside_score_same"] is True
                and check_ok(pj.get("check_mae"), line))
    except (ValueError, KeyError, TypeError, OSError):
        return False


def input_same(path, rec):
    s = Path(path).stat()
    if (s.st_ino, s.st_size, s.st_mtime_ns) != (rec["input_inode"], rec["input_size"], rec["input_mtime_ns"]):
        raise SystemExit("NP_S1D_INPUT_CHANGED the input changed during the run")


def outside_score_same(inp, out_bin, lo, hi):
    """Every byte but `score` is the input's, row for row (and as many rows)."""
    a = np.fromfile(inp, dtype=np.uint8, count=(hi - lo) * REC, offset=lo * REC).reshape(-1, REC)
    b = np.fromfile(out_bin, dtype=np.uint8).reshape(-1, REC)
    if a.shape != b.shape or a.shape[0] != hi - lo:
        return False
    return bool(np.array_equal(a[:, :32], b[:, :32]) and np.array_equal(a[:, 34:], b[:, 34:]))


def scores(z, what):
    """to_score, but only for finite logits (review 1: a NaN becomes 0 and an Inf 32000 in to_score)."""
    z = np.asarray(z)
    if not np.all(np.isfinite(z)):
        raise SystemExit(f"NP_S1D_BAD_VALUES {what}: {int((~np.isfinite(z)).sum())} non-finite logits of {len(z)}")
    return r.to_score(z).astype(np.int64)


def agree_reusable(out, fp, n):
    """agree.json is this run's and its saved torch scores (written first) are whole and match it."""
    p, q = out / "agree.json", out / "agree_torch_scores.npy"
    if not (p.exists() and q.exists()):
        return None
    try:
        rec = json.loads(p.read_text())
        v = np.load(q)
        nums = all(isinstance(rec.get(k), (int, float)) and np.isfinite(rec[k]) for k in ("mean", "top1_same"))
        if (rec.get("settings_fp") == fp and rec.get("rows") == n and v.dtype == np.int16 and v.shape == (n,)
                and nums and hashlib.sha256(v.tobytes()).hexdigest() == rec.get("torch_scores_sha256")):
            return rec
    except Exception:                                   # a broken record (EOFError, ValueError, ...): made again
        pass
    return None


def stop_requested(out, where):
    if (out / "STOP").exists():
        print(f"NP_S1D_STOPPED at the STOP file, {where} {time.strftime('%F %T')}", flush=True)
        return True
    return False


def agree_stage(lab, torch_net, trt_net, out, fp, n):
    """The first n rows through the torch path and the TensorRT path on the same GPU (written once; reused on a
    resume only if it is this run's and whole). Returns None if a STOP was found between the two paths."""
    rec = agree_reusable(out, fp, n)
    if rec is not None:
        print(f"NP_S1D_AGREE_REUSED {json.dumps({k: rec[k] for k in ('rows', 'mean', 'top1_same')})}", flush=True)
        return rec
    for q in (out / "agree.json", out / "agree_torch_scores.npy"):
        if q.exists():
            q.unlink()
    res = {}
    for name, net in (("torch", torch_net), ("trt", trt_net)):
        if stop_requested(out, f"before the agree stage's {name} path"):
            return None
        lab.net = net
        t = time.time()
        z, pol = lab.logits(r.SRC, 0, n, moves=True)
        res[name] = (scores(z, f"agree {name}"), pol, round(time.time() - t, 1))
    lab.net = trt_net
    d = np.abs(res["trt"][0] - res["torch"][0])
    tp, sp = res["trt"][1], res["torch"][1]
    rec = dict(settings_fp=fp, rows=n, mean=float(d.mean()), max=int(d.max()), same=float(np.mean(d == 0)),
               within2=float(np.mean(d <= 2)), signed_mean=float(np.mean(res["trt"][0] - res["torch"][0])),
               top1_same=float(np.mean(tp["move"][:, 0] == sp["move"][:, 0])),
               top8_order_same=float(np.mean(np.all(tp["move"] == sp["move"], axis=1))),
               secs_torch=res["torch"][2], secs_trt=res["trt"][2],
               torch_scores_sha256=hashlib.sha256(res["torch"][0].astype(np.int16).tobytes()).hexdigest(),
               at=time.strftime("%F %T"))
    with open(out / "agree_torch_scores.npy.tmp", "wb") as f:      # the scores first, then the record naming them
        np.save(f, res["torch"][0].astype(np.int16))
        f.flush()
        os.fsync(f.fileno())
    os.replace(out / "agree_torch_scores.npy.tmp", out / "agree_torch_scores.npy")
    with open(out / "agree.json.tmp", "w") as f:
        f.write(json.dumps(rec, indent=1))
        f.flush()
        os.fsync(f.fileno())
    os.replace(out / "agree.json.tmp", out / "agree.json")
    return rec


def event(out, line):
    """One line appended to <out>/events.log (O_APPEND: two starts never overwrite each other's lines, review 1)."""
    fd = os.open(out / "events.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, f"{time.strftime('%F %T')} pid={os.getpid()} {line}\n".encode())
    finally:
        os.close(fd)


def run(a, cpu_test=False, stop_after=None):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        event(out, "NP_S1D_ALREADY_RUNNING")
        print("NP_S1D_ALREADY_RUNNING another run holds this directory; nothing touched", flush=True)
        return 4
    event(out, "NP_S1D_START_LOCKED")
    if (out / "STOP").exists():
        (out / "STOP").unlink()
        print("NP_S1D_STOP_CLEARED a STOP left from the last stop was removed at this start", flush=True)
    if not cpu_test:
        busy = gpu_busy()
        if busy is None or busy:
            print(f"NP_S1D_GPU_BUSY nvidia-smi lists compute processes {busy}; not started", flush=True)
            return 6
    setup(a.input, a.part, a.check_file, a.check)
    if sha256_file(a.check_file) != a.check_file_sha256:
        raise SystemExit(f"NP_S1D_CHECK_FILE_MISMATCH {a.check_file}")
    if not cpu_test and sha256_file(Path(a.engine_dir) / "model_fp16_logit.plan") != a.engine_sha256:
        raise SystemExit("NP_S1D_ENGINE_MISMATCH the engine is not the 11/28 one")
    if sha256_file(r.MODEL) != MODEL_SHA256:
        raise SystemExit("NP_S1D_MODEL_MISMATCH")
    t0 = time.time()
    inp_rec = input_record(a.input, a.input_record)
    print(f"NP_S1D_INPUT rows={inp_rec['input_rows']} sha256={inp_rec['input_sha256']} "
          f"secs={time.time() - t0:.0f}", flush=True)
    rows = inp_rec["input_rows"]
    st = settings(a, inp_rec, cpu_test)
    fp = hashlib.sha256(json.dumps(st, sort_keys=True).encode()).hexdigest()[:16]
    runj = out / "run.json"
    if runj.exists():
        try:
            first = json.loads(runj.read_text())
        except ValueError:
            raise SystemExit("NP_S1D_RUN_RECORD_BROKEN run.json cannot be read; not resumed") from None
        if {k: v for k, v in first.items() if k not in ("at", "fp")} != st:
            diff = sorted(k for k in set(st) | set(first) - {"at", "fp"} if first.get(k) != st.get(k))
            print(f"NP_S1D_SETTINGS_CHANGED {diff}; not resumed", flush=True)
            return 5
        print(f"NP_S1D_RESUME first start {first['at']} settings {fp}", flush=True)
    else:
        tmp = out / "run.json.tmp"
        with open(tmp, "w") as f:
            f.write(json.dumps(dict(st, fp=fp, at=time.strftime("%F %T")), indent=1))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, runj)
        print(f"NP_S1D_FIRST settings {fp}", flush=True)
    for t in out.glob("*.tmp"):
        t.unlink()
    n = nparts(rows, a.part)
    done = [k for k in range(n) if done_ok(out, k, rows, fp, line=not cpu_test)]
    for k in range(n):                                  # a part without its done mark is written again
        if k not in done:
            for x in ("bin", "pol", "json", "s1d.json"):
                q = out / f"part_{k:04d}.{x}"
                if q.exists():
                    q.unlink()
    print(f"NP_S1D_START {len(done)} of {n} parts done, rows={rows} {time.strftime('%F %T')}", flush=True)
    import torch
    lab = r.Labeler("cpu" if cpu_test else "cuda", a.workers)
    torch_net = lab.net
    trt_net = torch_net if cpu_test else ts.TrtNet(torch, "fp16")
    failed = False
    try:
        ag = agree_stage(lab, torch_net, trt_net, out, fp, min(a.agree, rows))
        if ag is None:
            return 3
        print(f"NP_S1D_AGREE rows={ag['rows']} mean={ag['mean']:.4f} max={ag['max']} top1_same={ag['top1_same']:.5f} "
              f"top8_order_same={ag['top8_order_same']:.4f}", flush=True)
        if not cpu_test and (ag["mean"] > AGREE_MEAN_MAX or ag["top1_same"] < AGREE_TOP1_MIN):
            print(f"NP_S1D_AGREE_OUT_OF_LINE mean {ag['mean']} (<= {AGREE_MEAN_MAX}) top1 {ag['top1_same']} "
                  f"(>= {AGREE_TOP1_MIN}); no part written", flush=True)
            return 7
        lab.net = trt_net
        gpu = "cpu" if cpu_test else torch.cuda.get_device_name(0)
        wrote = 0
        for k in range(n):
            if k in done:
                continue
            if stop_requested(out, f"before part {k}"):
                return 3
            input_same(a.input, inp_rec)
            rec = r.write_part(lab, out, k, rows, fp=fp)
            lo, hi = k * a.part, min((k + 1) * a.part, rows)
            same = outside_score_same(a.input, out / f"part_{k:04d}.bin", lo, hi)
            if not same:
                raise SystemExit(f"NP_S1D_PART_BAD part {k}: bytes outside the score differ from the input")
            if not cpu_test and not CHECK_LO <= rec["check_mae"] <= CHECK_HI:
                raise SystemExit(f"NP_S1D_CHECK_OUT_OF_LINE part {k}: check_mae {rec['check_mae']:.4f} "
                                 f"not in [{CHECK_LO}, {CHECK_HI}]")
            input_same(a.input, inp_rec)                 # also after the part was read (review 1)
            mark = dict(part=k, settings_fp=fp, sha256=rec["sha256"], pol_sha256=rec["pol_sha256"],
                        outside_score_same=True, route=st["route"], place="home", gpu=gpu,
                        engine_sha256=st["engine_sha256"], tensorrt=st["tensorrt"], code_sha256=st["code_sha256"],
                        at=time.strftime("%F %T"))
            mt = out / f"part_{k:04d}.s1d.json.tmp"
            with open(mt, "w") as f:
                f.write(json.dumps(mark))
                f.flush()
                os.fsync(f.fileno())
            os.replace(mt, out / f"part_{k:04d}.s1d.json")
            wrote += 1
            print(f"NP_S1D_PART {k} rows={rec['rows']} secs={rec['secs']} rate={rec['rows'] / max(rec['secs'], 1e-9):.0f}/s "
                  f"check_mae={rec['check_mae']:.4f} {time.strftime('%F %T')}", flush=True)
            if stop_after is not None and k >= stop_after:
                print(f"NP_S1D_PAUSE after part {k}", flush=True)
                return 3
    except BaseException:
        failed = True
        raise
    finally:
        lab.close(failed=failed)
    if stop_requested(out, "before verify"):
        return 3
    code = verify(a, quiet=False)
    if code == 0:
        print(f"NP_S1D_DONE {n} parts {time.strftime('%F %T')}", flush=True)
    return code


def verify(a, quiet=False):
    """Every part again (sha256s, the done mark, bytes outside the score), rows = the input's; writes s1d_done.json."""
    out = Path(a.out)
    first = json.loads((out / "run.json").read_text())
    setup(first["input"], first["part"], first["check_file"], first["check"])
    fp, rows = first["fp"], first["input_rows"]
    n = nparts(rows, first["part"])
    try:
        input_same(first["input"], first)
    except SystemExit as e:
        print(f"NP_S1D_VERIFY_FAIL {e}", flush=True)
        return 8
    line = first["route"] == "trt"
    bad, total, maes, parts = [], 0, [], []
    for k in range(n):
        lo, hi = k * first["part"], min((k + 1) * first["part"], rows)
        ok = done_ok(out, k, rows, fp, line) and outside_score_same(first["input"], out / f"part_{k:04d}.bin", lo, hi)
        if not ok:
            bad.append(k)
            continue
        pj = json.loads((out / f"part_{k:04d}.json").read_text())
        total += pj["rows"]
        maes.append(pj["check_mae"])
        parts.append(dict(part=k, rows=pj["rows"], sha256=pj["sha256"], pol_sha256=pj["pol_sha256"],
                          check_mae=pj["check_mae"]))
    try:
        input_same(first["input"], first)              # again after every part was read (review 2)
    except SystemExit as e:
        print(f"NP_S1D_VERIFY_FAIL {e}", flush=True)
        return 8
    if bad or total != rows:
        print(f"NP_S1D_VERIFY_FAIL bad parts {bad[:20]} ({len(bad)}), rows {total} of {rows}", flush=True)
        return 8
    rec = dict(input=first["input"], input_sha256=first["input_sha256"], rows=total, parts=n, settings_fp=fp,
               engine_sha256=first["engine_sha256"], check_mae_min=min(maes), check_mae_max=max(maes),
               parts_list=parts, at=time.strftime("%F %T"))
    tmp = out / "s1d_done.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, out / "s1d_done.json")
    print(f"NP_S1D_VERIFY_OK parts={n} rows={total} check_mae {min(maes):.4f}..{max(maes):.4f}", flush=True)
    return 0


def status(a):
    out = Path(a.out)
    marks = sorted(out.glob("part_*.s1d.json"))
    rec = [json.loads((out / p.name.replace(".s1d.json", ".json")).read_text()) for p in marks
           if (out / p.name.replace(".s1d.json", ".json")).exists()]
    if not rec:
        print("NP_S1D_STATUS 0 parts")
        return 0
    print(f"NP_S1D_STATUS {len(rec)} parts, rows={sum(x['rows'] for x in rec)}, check_mae "
          f"{min(x['check_mae'] for x in rec):.4f}..{max(x['check_mae'] for x in rec):.4f}, secs/part median="
          f"{sorted(x['secs'] for x in rec)[len(rec) // 2]}")
    return 0


def gpu_check(a):
    """Before the start (the training must be over): the engine loads and 2,048 rows of the input go through both paths
    on the GPU. Writes nothing."""
    busy = gpu_busy()
    if busy is None or busy:
        print(f"NP_S1D_GPU_BUSY {busy}", flush=True)
        return 6
    if sha256_file(Path(a.engine_dir) / "model_fp16_logit.plan") != a.engine_sha256:
        print("NP_S1D_ENGINE_MISMATCH", flush=True)
        return 2
    setup(a.input, a.part, a.check_file, a.check)
    import torch
    lab = r.Labeler("cuda", a.workers)
    try:
        trt_net = ts.TrtNet(torch, "fp16")
        n = 2048
        res = {}
        for name, net in (("torch", lab.net), ("trt", trt_net)):
            lab.net = net
            z, pol = lab.logits(r.SRC, 0, n, moves=True)
            res[name] = (scores(z, f"gpu-check {name}"), pol)
        d = np.abs(res["trt"][0] - res["torch"][0])
        top1 = float(np.mean(res["trt"][1]["move"][:, 0] == res["torch"][1]["move"][:, 0]))
        print(f"NP_S1D_GPU_CHECK rows={n} mean={d.mean():.3f} max={int(d.max())} top1_same={top1:.4f} "
              f"gpu={torch.cuda.get_device_name(0)} trt={trt_version()}", flush=True)
        ok = d.mean() <= AGREE_MEAN_MAX and top1 >= AGREE_TOP1_MIN
        print("NP_S1D_GPU_CHECK_OK" if ok else "NP_S1D_GPU_CHECK_OUT_OF_LINE", flush=True)
        return 0 if ok else 7
    finally:
        lab.close()


def selftest():
    """CPU only, no TensorRT (the torch net stands in for the engine): tiny parts of a copy of np_s1c.bin's first rows.
    Straight run vs stop-and-resume (same bytes), outside-score bytes, rows, the done mark, a second start, changed
    settings, a changed input, a part whose bytes were changed, verify."""
    import tempfile
    rows_n, part = 21, 8
    with tempfile.TemporaryDirectory(dir=os.environ.get("NP_S1D_TMP")) as d:
        d = Path(d)
        src = d / "in.bin"
        src.write_bytes(np.fromfile(INPUT, dtype=np.uint8, count=rows_n * REC).tobytes())
        rec = d / "in.json"
        rec.write_text(json.dumps(dict(rows=rows_n, sha256=sha256_file(src))))

        def args(out, **kw):
            ns = argparse.Namespace(out=str(out), input=str(src), input_record=str(rec), part=part,
                                    check_file=str(CHECK_FILE), check_file_sha256=CHECK_FILE_SHA256, check=16,
                                    engine_dir=str(ENGINE_DIR), engine_sha256=ENGINE_SHA256, agree=part, workers=1)
            for k, v in kw.items():
                setattr(ns, k, v)
            return ns
        a, b = d / "straight", d / "resumed"
        assert run(args(a), cpu_test=True) == 0
        assert (a / "s1d_done.json").exists() and json.loads((a / "s1d_done.json").read_text())["rows"] == rows_n
        assert run(args(b), cpu_test=True, stop_after=0) == 3
        assert (b / "part_0000.s1d.json").exists() and not (b / "part_0001.json").exists()
        (b / "part_0001.bin.tmp").write_bytes(b"half")
        (b / "part_0001.bin").write_bytes(b"x" * REC)          # a part written but not marked: made again
        (b / "STOP").write_text("")                              # left from the last stop: cleared at start
        assert run(args(b), cpu_test=True) == 0
        for k in range(nparts(rows_n, part)):
            for x in ("bin", "pol"):
                assert sha256_file(a / f"part_{k:04d}.{x}") == sha256_file(b / f"part_{k:04d}.{x}"), (k, x)
        # rows and the bytes outside the score
        out = np.concatenate([np.fromfile(a / f"part_{k:04d}.bin", dtype=np.uint8).reshape(-1, REC)
                              for k in range(nparts(rows_n, part))])
        inp = np.fromfile(src, dtype=np.uint8).reshape(-1, REC)
        assert out.shape == inp.shape and np.array_equal(out[:, :32], inp[:, :32]) \
            and np.array_equal(out[:, 34:], inp[:, 34:])
        # a second start while one holds the lock
        lk = open(a / ".lock", "a+")
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run(args(a), cpu_test=True) == 4
        fcntl.flock(lk, fcntl.LOCK_UN)
        lk.close()
        # other settings on resume
        assert run(args(a, agree=4), cpu_test=True) == 5
        # an input that is not its record
        bad = bytearray(src.read_bytes())
        bad[0] ^= 1
        src2 = d / "in2.bin"
        src2.write_bytes(bytes(bad))
        try:
            run(args(d / "c", input=str(src2)), cpu_test=True)
            raise AssertionError("an input not matching its record ran")
        except SystemExit as e:
            assert "NP_S1D_INPUT_MISMATCH" in str(e)
        # a done part whose bytes outside the score were changed: verify fails
        p = a / "part_0001.bin"
        x = bytearray(p.read_bytes())
        x[36] ^= 1
        p.write_bytes(bytes(x))
        assert verify(args(a)) == 8
        assert outside_score_same(src, p, part, 2 * part) is False
    print("NP_S1D_SELFTEST ok", flush=True)
    return 0


def quicktest():
    """Under a second, no model, no GPU (for the regression tests before a push): the review-1 fixes on made-up files."""
    import tempfile
    try:                                                     # 1. non-finite logits stop before to_score
        scores(np.array([0.0, np.nan], np.float32), "t")
        raise AssertionError("NaN passed")
    except SystemExit as e:
        assert "NP_S1D_BAD_VALUES t: 1 non-finite" in str(e)
    assert scores(np.array([1.0, -1.0], np.float32), "t").tolist() == [600, -600]
    with tempfile.TemporaryDirectory(dir=os.environ.get("NP_S1D_TMP")) as d:
        d = Path(d)
        v = np.arange(4, dtype=np.int16)                     # 2. agree reused only with its whole saved scores
        np.save(d / "agree_torch_scores.npy", v)
        rec = dict(settings_fp="f", rows=4, mean=1.0, top1_same=1.0,
                   torch_scores_sha256=hashlib.sha256(v.tobytes()).hexdigest())
        (d / "agree.json").write_text(json.dumps(rec))
        assert agree_reusable(d, "f", 4) is not None and agree_reusable(d, "g", 4) is None
        np.save(d / "agree_torch_scores.npy", v[:3])
        assert agree_reusable(d, "f", 4) is None
        np.save(d / "agree_torch_scores.npy", v)
        (d / "agree.json").write_text(json.dumps(dict(rec, mean=float("nan"), top1_same=1.0)))
        assert agree_reusable(d, "f", 4) is None            # a record with a NaN line value is made again
        (d / "agree.json").write_text(json.dumps(dict(rec, mean=1.0, top1_same=1.0)))
        assert agree_reusable(d, "f", 4) is not None
        (d / "agree_torch_scores.npy").write_bytes(b"")
        assert agree_reusable(d, "f", 4) is None            # an empty scores file (EOFError) is made again
        (d / "agree_torch_scores.npy").unlink()
        assert agree_reusable(d, "f", 4) is None
        event(d, "A")                                         # 3. the event log appends
        event(d, "B")
        assert [x.split()[-1] for x in (d / "events.log").read_text().splitlines()] == ["A", "B"]
        inp = d / "in.bin"                                    # 4. verify: check_mae again, input unchanged
        rows = np.zeros((3, REC), np.uint8)
        rows[:, 0] = [1, 2, 3]
        inp.write_bytes(rows.tobytes())
        st = inp.stat()
        out = d / "o"
        out.mkdir()
        first = dict(input=str(inp), part=3, check_file=str(inp), check=1, fp="f", input_rows=3, route="trt",
                     input_sha256="x", input_inode=st.st_ino, input_size=st.st_size, input_mtime_ns=st.st_mtime_ns,
                     engine_sha256="e", at="t")
        (out / "run.json").write_text(json.dumps(first))
        b = rows.copy()
        b[:, 32] = 7                                          # only the score differs
        (out / "part_0000.bin").write_bytes(b.tobytes())
        (out / "part_0000.pol").write_bytes(b"\0" * 3 * r.POL_DTYPE.itemsize)
        pj = dict(part=0, src_lo=0, src_hi=3, rows=3, sha256=sha256_file(out / "part_0000.bin"),
                  pol_sha256=sha256_file(out / "part_0000.pol"), settings_fp="f", check_mae=8.0)
        (out / "part_0000.json").write_text(json.dumps(pj))
        (out / "part_0000.s1d.json").write_text(json.dumps(dict(part=0, settings_fp="f", sha256=pj["sha256"],
                                                                pol_sha256=pj["pol_sha256"],
                                                                outside_score_same=True)))
        a = argparse.Namespace(out=str(out))
        assert verify(a) == 0
        (out / "part_0000.json").write_text(json.dumps(dict(pj, check_mae=float("nan"))))
        assert verify(a) == 8 and not done_ok(out, 0, 3, "f")   # not done: a resume writes it again
        (out / "part_0000.json").write_text(json.dumps(dict(pj, check_mae=12.5)))
        assert verify(a) == 8
        (out / "part_0000.json").write_text(json.dumps(pj))
        assert verify(a) == 0
        os.utime(inp, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
        assert verify(a) == 8                                 # the input is not the one the run started on
    print("NP_S1D_QUICKTEST ok", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "verify", "gpu-check", "selftest", "quicktest"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--input", type=Path, default=INPUT)
    ap.add_argument("--input-record", type=Path, default=INPUT_RECORD)
    ap.add_argument("--part", type=int, default=PART)
    ap.add_argument("--check-file", type=Path, default=CHECK_FILE)
    ap.add_argument("--check-file-sha256", default=CHECK_FILE_SHA256)
    ap.add_argument("--check", type=int, default=CHECK)
    ap.add_argument("--engine-dir", type=Path, default=ENGINE_DIR)
    ap.add_argument("--engine-sha256", default=ENGINE_SHA256)
    ap.add_argument("--agree", type=int, default=AGREE)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    ts.WORK = Path(a.engine_dir)
    if a.cmd in ("run", "gpu-check") and str(TRT_PKGS) not in sys.path:
        sys.path.append(str(TRT_PKGS))
    if a.cmd == "quicktest":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return quicktest()
    if a.cmd == "selftest":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""          # never touch the GPU (CUDA is not initialised before this)
        return selftest()
    if a.cmd == "status":
        return status(a)
    if a.cmd == "verify":
        return verify(a)
    if a.cmd == "gpu-check":
        return gpu_check(a)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
