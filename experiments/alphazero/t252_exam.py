#!/usr/bin/env python3
"""Task 252: a fresh confirmation set (exam) for type 1 (eval - eval differences), width 256 (reports/task252_exam256.md).

Task 250 used every width-256 confirmation model; any cheap method for type 1 needs unseen models to be confirmed on.
This task only MAKES the models. It plays no games and reads no strength signal from them: the answers (full judgment)
and the cheap method are played later, together, by the confirmation task of a frozen method (the report's 封 rule).

Five bases with D16w_lazy's data and flags (t219_wide.base_args: chunks 0-15 x 4 ranges, 2 epochs, lazy Adam, wdl) and
one change each, every one with its own trainer seed; each base gets the F204 finish (t202_finish.train) with the same
seed. Ten models (docs/MODELS.md §1 names; reviewer-stats R1 widened the far end and added one kind never varied on
public-data bases, picked by random.Random(20520105).choice(["nomirror", "power25"]) -> power25):
    drop3000cp  task252_base_drop3000cp / task252_fin_drop3000cp   --psv-max-abs-cp 3000
    lrdecay     task252_base_lrdecay    / task252_fin_lrdecay      LR 6e-5 decayed linearly to 6e-7 (Task 211's flags)
    power25     task252_base_power25    / task252_fin_power25      --wdl-power 2.5 (loss |p - t|^2.5; 2.0 elsewhere)
    half        task252_base_half       / task252_fin_half         chunks 0-7 only (half the rows), 2 epochs
    quarter     task252_base_quarter    / task252_fin_quarter      chunks 0-3 only (a quarter of the rows), 2 epochs
Sealed (the report's 2.2): the trainer's and the 0cp gate's logs go to $LOGS_DIR/sealed_task252/ (out of the monitor's
*.log glob); this script prints only T252_ markers and never shows a validation value.

    python t252_exam.py verify        chunks 0-15: size and sha256 against docs/suisho5_chunks.tsv
    python t252_exam.py precheck      kept rows of chunks 0-15 at |score| <= 3000 and the expected updates
    python t252_exam.py base ARM      train ARM's base, check its recorded arguments, export + 0cp gate
    python t252_exam.py finish ARM    the F204 finish on it, check, export + 0cp gate
    python t252_exam.py digest        sha256 of the 8 nn.bin files -> logs/task252_models.json (prints no strength)
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t219_wide as w  # noqa: E402
import t242_wide_c32 as t242  # noqa: E402
import t106_filter as t106  # noqa: E402
from t199_lazy import ranges  # noqa: E402

TAG = "task252"
MAX_ABS = 3000
SPLIT = 4                                    # 4 ranges of 15,987,500 rows per chunk file, as D16w_lazy (t199_lazy.SPLIT)
F204_MANIFEST = "work/task205/F204.json"
FINISH_UPDATES = 33_226                      # task205_F204 and task231_fin_s2 record this many (2 epochs of the manifest)
REF_BASE, REF_FIN = "task200_D16w_lazy", "task205_F204"   # the recorded arguments every new run must match
# arm: (chunk ids, extra base flags, trainer seed). Seeds 20520101-04 are new (the trainer default is 20260621; Task 231
# used 20260622, Task 247 20260623-27).
ARMS = {
    "drop3000cp": (range(16), ["--psv-max-abs-cp", str(MAX_ABS)], 20520101),
    "lrdecay": (range(16), ["--lr-schedule", "wsd", "--lr-decay-frac", "1", "--lr-min-frac", "0.01"], 20520102),
    "power25": (range(16), ["--wdl-power", "2.5"], 20520105),
    "half": (range(8), [], 20520104),
    "quarter": (range(4), [], 20520103),
}
ORDER = ("drop3000cp", "lrdecay", "power25", "half", "quarter")
WANT = {"drop3000cp": {"psv_max_abs_cp": MAX_ABS},
        "lrdecay": {"lr_schedule": "wsd", "lr_decay_frac": 1.0, "lr_min_frac": 0.01},
        "power25": {"wdl_power": 2.5},
        "half": {"val_every_chunks": 16},
        "quarter": {"val_every_chunks": 8}}


def names(arm):
    return f"{TAG}_base_{arm}", f"{TAG}_fin_{arm}"


def chunk_paths(data, ids):
    return [t242.chunk_path(data, i) for i in ids]


def specs(data, arm):
    return ranges(chunk_paths(data, ARMS[arm][0]), SPLIT)


def base_flags(data, arm):
    _, extra, seed = ARMS[arm]
    return w.base_args(data, specs(data, arm), 2, [*extra, "--seed", str(seed)])


def dirty_guard(repo):
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments/alphazero", "trainer", "src"],
                           cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise RuntimeError(f"code is dirty; commit first:\n{dirty}")


def verify(repo, data, logs):
    want = t242.table(repo)
    out = {}
    for i in range(16):
        p = t242.chunk_path(data, i)
        size = p.stat().st_size
        if size != t242.t194_scale.N * t242.t194_scale.REC:
            raise RuntimeError(f"chunk {i}: {size} bytes")
        got = t242.sha256(p)
        if got != want[i]:
            raise RuntimeError(f"chunk {i}: sha256 {got} != {want[i]}")
        out[i] = dict(path=str(p), sha256=got)
        print(f"T252_CHUNK_OK {i} {p}", flush=True)
    (logs / f"{TAG}_chunks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def precheck(data, logs):
    """Kept rows (|score| <= MAX_ABS) per range from the PSV score field (bytes 32-33), as Task 231's precheck."""
    rows_out, block = [], 4_000_000
    for spec in specs(data, "drop3000cp"):
        path, lo, hi = spec.rsplit(":", 2)
        lo, hi = int(lo), int(hi)
        kept = 0
        with open(path, "rb") as f:
            mm = np.memmap(f, dtype=np.uint8, mode="r").reshape(-1, 40)
            for a in range(lo, hi, block):
                b = min(hi, a + block)
                score = np.ascontiguousarray(mm[a:b, 32:34]).view("<i2").ravel().astype(np.int32)
                kept += int((np.abs(score) <= MAX_ABS).sum())
            del mm
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        rows_out.append(dict(spec=spec, rows=hi - lo, kept=kept, updates=math.ceil(kept / 1024)))
        print(f"T252_PRECHECK {Path(path).name}:{lo}:{hi} kept {kept:,}/{hi - lo:,}", flush=True)
    rows, kept = sum(r["rows"] for r in rows_out), sum(r["kept"] for r in rows_out)
    res = dict(max_abs_cp=MAX_ABS, ranges=rows_out, rows=rows, kept=kept, frac=kept / rows,
               expected_updates_2_epochs=2 * sum(r["updates"] for r in rows_out))
    (logs / f"{TAG}_precheck.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"T252_PRECHECK_TOTAL kept {kept:,}/{rows:,} = {kept / rows:.4f}; "
          f"updates {res['expected_updates_2_epochs']:,}", flush=True)


def expected_updates(data, logs, arm):
    if arm == "drop3000cp":
        return json.loads((logs / f"{TAG}_precheck.json").read_text(encoding="utf-8"))["expected_updates_2_epochs"]
    rows = 63_950_000 * len(ARMS[arm][0])
    per_range = [math.ceil((63_950_000 // SPLIT) / 1024)] * (SPLIT - 1) + \
                [math.ceil((63_950_000 - (SPLIT - 1) * (63_950_000 // SPLIT)) / 1024)]
    assert sum(per_range) * 1024 >= 63_950_000 and rows > 0
    return 2 * len(ARMS[arm][0]) * sum(per_range)


def check_history(out, want_updates, label):
    hist = json.loads((out / "history.json").read_text(encoding="utf-8"))
    if hist.get("updates") != want_updates:
        raise RuntimeError(f"{label}: {hist.get('updates')} updates, expected {want_updates}")
    vals = [h.get("val_loss") for h in hist.get("history", []) if h.get("val_loss") is not None]
    if vals and not all(math.isfinite(v) for v in vals):        # health only: the value itself is not looked at
        raise RuntimeError(f"{label}: non-finite validation loss")
    return hist


def identity(data, name):
    return json.loads((data / "models" / name / "history.json").read_text(encoding="utf-8"))["run_identity"]


def chunk_keys(ident):
    return [(c["source"]["sha256"], c["lo"], c["hi"]) for c in ident.get("chunks") or []]   # finishes: manifest only


def check_identity(data, name, ref, want, ignore=()):
    """The trainer's recorded arguments equal the reference run's except `want` (key -> value it must have) and
    `ignore`; training data compared by (sha256, lo, hi) of every range in order, not by path (chunks 2-15 moved to the
    external drive after D16w_lazy)."""
    a, b = identity(data, ref), identity(data, name)
    skip = {"out", "decoder_stamp", "val_psv_stamp", "psv_chunks", "chunks", *want, *ignore}
    diff = [k for k in sorted(set(a) | set(b)) if k not in skip and a.get(k) != b.get(k)]
    bad = [f"{k}={b.get(k)!r} (want {v!r})" for k, v in want.items() if b.get(k) != v]
    if diff or bad:
        raise RuntimeError(f"{name}: recorded arguments differ from {ref}: {diff} {bad}")
    return chunk_keys(a), chunk_keys(b)


def check_base(data, arm):
    name, _ = names(arm)
    _, _, seed = ARMS[arm]
    want = {"seed": seed, **WANT[arm]}
    ignore = ("lr_warmup_updates",) if arm == "lrdecay" else ()          # Task 211's D16d records 0 here
    ref_chunks, chunks = check_identity(data, name, REF_BASE, want, ignore)
    n = 4 * len(ARMS[arm][0])
    if chunks != ref_chunks[:n] or len(chunks) != n:
        raise RuntimeError(f"{name}: training ranges are not D16w_lazy's first {n} ranges")


def export_sealed(name, out, data, sealed, py, repo, env):
    """Export with a completion mark (Codex R1: t147.export skips a present nn.bin, so a write cut short on a restart
    would pass). Unless eval_dirs/<name>/T252_EXPORTED holds the sha256 of the nn.bin beside it, the bnnq and nn.bin
    are written again (nn.bin through a .part and os.replace), the 0cp gate runs afresh on the bnnq, and a second
    conversion of the same bnnq must give the same bytes as the deployed nn.bin (the gate converts on its own)."""
    eval_dir, bnnq = data / "eval_dirs" / name, out / "nnue_final.bnnq"
    final, mark = eval_dir / "nn.bin", eval_dir / "T252_EXPORTED"
    if final.exists() and mark.exists() and mark.read_text(encoding="utf-8").split()[0] == file_sha(final):
        return
    mark.unlink(missing_ok=True)
    final.unlink(missing_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    t106.run([py, "-m", "trainer.export_nnue", out, "--weights", "nnue_final.pt", "--out", bnnq],
             sealed / f"{name}_export_t252.log", cwd=repo, env=env)
    template = data / "engines/yaneuraou/eval/nn.bin"
    part = eval_dir / "nn.bin.part"
    t106.run([py, "-m", "trainer.binbo_to_yane", "--from-bnnq", bnnq, "--template", template, "--out", part],
             sealed / f"{name}_yane_t252.log", cwd=repo, env=env)
    os.replace(part, final)
    gate = sealed / f"{name}_0cp_t252.log"
    gate.unlink(missing_ok=True)
    t106.run(["bash", "scripts/binbo_to_yane.sh", bnnq], gate, cwd=repo, env=env)
    text = gate.read_text(encoding="utf-8")
    if "RED" in text or text.count("GREEN") < 2:
        raise RuntimeError(f"{name}: 0cp gate RED")
    again = eval_dir / "nn.bin.check"
    t106.run([py, "-m", "trainer.binbo_to_yane", "--from-bnnq", bnnq, "--template", template, "--out", again],
             sealed / f"{name}_yane_t252.log", cwd=repo, env=env)
    if file_sha(again) != file_sha(final):
        raise RuntimeError(f"{name}: the deployed nn.bin differs from a fresh conversion of the gated bnnq")
    again.unlink()
    mark.write_text(f"{file_sha(final)} bnnq={file_sha(bnnq)}\n", encoding="utf-8")
    print(f"T252_EXPORTED {name} {file_sha(final)[:12]}", flush=True)


def base(arm, data, logs, sealed, py, repo, env):
    name, _ = names(arm)
    out = data / "models" / name
    if not (out / "history.json").exists():
        secs = w.run_train(py, sealed, repo, env, out, base_flags(data, arm), name)
        print(f"T252_BASE_TRAINED {arm} wall_h={secs / 3600:.2f}", flush=True)
    check_base(data, arm)
    hist = check_history(out, expected_updates(data, logs, arm), name)
    export_sealed(name, out, data, sealed, py, repo, env)
    print(f"T252_BASE_DONE {arm} updates={hist.get('updates')}", flush=True)


def finish(arm, data, sealed, py, repo, env):
    from t202_finish import train

    b, f = names(arm)
    if not (data / "eval_dirs" / b / "T252_EXPORTED").exists():
        raise RuntimeError(f"{b} is not exported yet")
    train(py, data, sealed, repo, env, f, data / F204_MANIFEST, b, ["--seed", str(ARMS[arm][2])])
    out = data / "models" / f
    check_history(out, FINISH_UPDATES, f)
    check_identity(data, f, REF_FIN, {"seed": ARMS[arm][2],
                                      "init_weights": str(data / "models" / b / "nnue_final.pt")})
    export_sealed(f, out, data, sealed, py, repo, env)   # t202_finish.train exported it plainly; redone with the mark
    print(f"T252_FINISH_DONE {arm}", flush=True)


def file_sha(p):
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(64 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(data, logs):
    """The 10 models' nn.bin and the answer frame's builds (report 2.3: the confirmation task plays with these or
    stops). The Xeon's runner is pinned by t240's XEON_BINBO_SHA, as Task 250 checked it."""
    import t240_frame_carryover as t240

    repo, _, _, binbo, yane, anchors = std_frame.paths()
    models = {}
    for n in (n for arm in ORDER for n in names(arm)):
        d = data / "eval_dirs" / n
        models[n] = file_sha(d / "nn.bin")
        if (d / "T252_EXPORTED").read_text(encoding="utf-8").split()[0] != models[n]:
            raise RuntimeError(f"{n}: nn.bin does not match its export mark")
    frame = {"binbo-shogi (local)": file_sha(binbo), "binbo-shogi (Xeon, t240.XEON_BINBO_SHA)": t240.XEON_BINBO_SHA,
             "candidate engine": file_sha(yane), "F204 nn.bin": file_sha(data / "eval_dirs" / REF_FIN / "nn.bin")}
    for a in ("tanuki", "aoba"):
        b, e = anchors[a]
        frame[f"{a} engine"] = file_sha(b)
        frame[f"{a} nn.bin"] = file_sha(Path(e) / "nn.bin")
    for n, h in models.items():
        print(f"T252_DIGEST {n} {h[:12]}", flush=True)
    (logs / f"{TAG}_models.json").write_text(json.dumps(dict(models=models, frame=frame), indent=1), encoding="utf-8")


def main():
    repo, data, logs, *_ = std_frame.paths()
    py = Path(os.environ.get("VENV_PY", data / "venv/bin/python"))
    env = dict(os.environ, PYTHONPATH=str(repo))
    sealed = logs / f"sealed_{TAG}"                         # out of the monitor's $LOGS_DIR/*.log glob
    sealed.mkdir(exist_ok=True)
    cmd, arm = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    if cmd in ("base", "finish"):
        dirty_guard(repo)
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm}")
    if cmd == "verify":
        verify(repo, data, logs)
    elif cmd == "precheck":
        precheck(data, logs)
    elif cmd == "base":
        base(arm, data, logs, sealed, py, repo, env)
    elif cmd == "finish":
        finish(arm, data, sealed, py, repo, env)
    elif cmd == "digest":
        digest(data, logs)
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
