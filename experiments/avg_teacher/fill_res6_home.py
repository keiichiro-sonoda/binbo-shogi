"""Task 331: the remaining parts of residue 6 at home, so that residue 6 = the Kaggle runs' parts + the home's parts.

A copy for the public repository of the tool that was run: only this text and one message
differ, and it reads the copies beside it. The pre-records (this fill's and the Kaggle plan, cited by section) are not
published. The Kaggle runs b01-b03 put 441 of residue 6's 640 parts into work/task331_kaggle/res6/out. The
other 199 parts (FILL_SPEC, fixed before the run from those files) are labelled here on the home GPU with the home
relabel's own code and settings: relabel_aoba_res.relabel_res(only=...) with relabel_aoba_res.real_settings (the same
engine, value path, canary, guards, records and run.json as a home `drive` of residue 6 would write; value fp = Task
328's and residues 1..5's). Nothing of relabel_aoba_res.py / relabel_aoba.py / aoba_probe.py / make_t311.py is changed;
this file only calls them. Nothing is written under work/task331/relabel/ (its lock is held while the GPU is used, a
STOP placed there is honoured as by recheck) nor under work/task331_kaggle/ (only read).

One residue may mix Kaggle and home values (decided 12/21). The small extra check: AGREE_PARTS (one part
of each Kaggle run b01 / b02 / b03, each run built its own T4 engine) are labelled at home too, into fill6/agree/res6,
and compared with the Kaggle values on the same rows with the Kaggle plan §3 lines (kaggle_relabel_aoba.agree_stats /
agree_ok, unchanged). Out of line: the fill does not start (FILL6_AGREE_OUT_OF_LINE, exit 5). The agree parts are
never part of the merged residue (Kaggle's values stay for them).

    source scripts/env.sh
    $VENV_PY -I experiments/avg_teacher/fill_res6_home.py selftest     # no GPU, made-up data, a few seconds
    $VENV_PY -I experiments/avg_teacher/fill_res6_home.py plan         # no GPU: the Kaggle parts, the fill list, rows
    scripts/detached.sh t331_fill6 bash -c 'source scripts/env.sh && nice -n 10 taskset -c 4-15 "$VENV_PY" -I \
        experiments/avg_teacher/fill_res6_home.py run'                 # GPU; the same command resumes
    $VENV_PY -I experiments/avg_teacher/fill_res6_home.py inspect      # no GPU: fill6/inspect_fill6.json
    $VENV_PY -I experiments/avg_teacher/fill_res6_home.py merge        # no GPU: fill6/res6_manifest.json
    $VENV_PY -I experiments/avg_teacher/fill_res6_home.py verify       # no GPU: the manifest against the files
    ... fill_res6_home.py recheck --parts G,...                         # GPU: outlier parts again, bytes compared

run exit codes: 0 FILL6_RUN_DONE, 3 stopped (a STOP file in fill6/, fill6/res6/, fill6/agree/res6/ or
work/task331/relabel/; renamed STOP.used-...), 4 disk below 1 GB, 5 FILL6_AGREE_OUT_OF_LINE; any other check failure
exits with its message (RELABEL_AOBA_* from the home tool, FILL6_* from here).

A later reader of residue 6 uses verify_manifest(fill6/res6_manifest.json): 640 entries in part order, each with its
place (home / kaggle), run (home / b01 / b02 / b03), directory, settings fp, rows, kept rows' sha256, z sha256; the z of
part g is <dir>/z_GGGG.f32 (float32, the residue's rows of the part in full_thin.bin's order, as every residue).
"""
import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "teacher_dl"))
sys.path.insert(0, str(HERE / "kaggle"))
import aoba_probe as ap  # noqa: E402
import kaggle_relabel_aoba as kn  # noqa: E402  (agree_stats / agree_ok: the Kaggle plan §3 lines)
import make_t311 as mt  # noqa: E402
import relabel_aoba as rl  # noqa: E402
import relabel_aoba_res as rr  # noqa: E402

R = 6                                                   # the residue
FILL_ROOT = rr.T331 / "fill6"
KDIR = rr.DATA / "work/task331_kaggle/res6/out"         # the Kaggle runs' installed parts (read only)
# the parts the Kaggle runs b01-b03 did not do (from KDIR's records and done.tsv, 12/21; 44 of b02's 2-261, 37 of
# b03's 262-521, and 522-639): 199 parts, 124,026,568 rows (counts.json residue 6)
FILL_SPEC = ("215,217,219,221-261,467,469,471,473,475,477,479,481,483,485,487,489,491,493,495,497,499,501,503-639")
FILL_ROWS = 124026568
AGREE_PARTS = (0, 2, 262)                               # the first part of b01, b02, b03 (one per Kaggle engine)
AGREE_RUNS = {0: "b01", 2: "b02", 262: "b03"}          # checked at the start and at the merge (review r1, code MID 3)
MANIFEST = "res6_manifest.json"


def spec_parts(spec):
    out = []
    for x in spec.split(","):
        a, _, b = x.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


FILL = spec_parts(FILL_SPEC)


def code_sha():
    """This file, the home tool's four files (relabel_aoba_res.code_sha) and kaggle_relabel_aoba.py (the agree lines
    and statistics; review r2, code MID 3)."""
    h = hashlib.sha256(Path(__file__).read_bytes())
    h.update(rr.code_sha().encode())
    h.update(Path(kn.__file__).read_bytes())
    return h.hexdigest()


def part_no(p):
    try:
        return int(Path(p).stem.split("_")[1])
    except (IndexError, ValueError):
        return None


# ---------------------------------------------------------------- the Kaggle parts (read only)

def kaggle_parts(kdir, counts_r, parts, residue=R):
    """The installed Kaggle parts of the residue, each checked: the run's settings (h16 = its fp, residue, place),
    the record (self_sha256, residue, part, fp of a run, rows = counts.json, the DL part's range / run / sha256), the
    z file (size, sha256: relabel_aoba.part_ok), done.tsv (exactly these parts once each, each line naming its
    record's run, fp, rows and z). A .f32 without its .json is not a part (never installed that way). Any other
    failure stops (FILL6_KAGGLE_BAD). Returns {part: dict(rec=..., run=...)}."""
    kdir = Path(kdir)
    runs = {}
    for p in sorted((kdir / "runs").glob("*.json")):
        x = rr.read_json(p) or {}
        s = x.get("settings") or {}
        if rr.h16(s) != x.get("settings_fp") or s.get("run") != p.stem or s.get("residue") != residue or \
                s.get("place") != "kaggle":
            raise SystemExit(f"FILL6_KAGGLE_BAD run settings {p}")
        runs[x["settings_fp"]] = x
    out = {}
    for j in sorted(kdir.glob("z_*.json")):
        g = part_no(j)
        if g is None or not 0 <= g < len(parts):
            raise SystemExit(f"FILL6_KAGGLE_BAD {j}: not a part's record")
        rec = rr.valid_rec(kdir, g)
        r0 = parts[g][3]
        why = None
        if rec is None:
            why = "record self_sha256"
        elif rec.get("residue") != residue or rec.get("part") != g:
            why = "residue or part"
        elif rec.get("settings_fp") not in runs:
            why = "settings fp of no run"
        elif rec.get("rows") != counts_r[g]:
            why = f"rows {rec.get('rows')} != counts {counts_r[g]}"
        elif (rec.get("run"), rec.get("run_part"), rec.get("src_lo"), rec.get("src_hi"), rec.get("src_part_sha256")) \
                != (parts[g][0], parts[g][1], r0["src_lo"], r0["src_hi"], r0["sha256"]):
            why = "not this part's source"
        elif not rl.part_ok(kdir, g, rec["settings_fp"]):
            why = "z size or sha256"
        if why:
            raise SystemExit(f"FILL6_KAGGLE_BAD part {g}: {why}")
        out[g] = dict(rec=rec, run=runs[rec["settings_fp"]]["settings"]["run"])
    seen = set()
    lines = (kdir / "done.tsv").read_text().splitlines()[1:] if (kdir / "done.tsv").exists() else []
    for line in lines:                 # every column as check_aoba_parts.watch (review r1, code MID 2)
        x = line.split("\t")
        try:
            g = int(x[2])
            rec = out[g]["rec"]
            st = runs[rec["settings_fp"]]["settings"]
            v = rec.get("values") or {}
            ok = g not in seen and len(x) == 12 and x[1:8] + [x[11]] == [
                out[g]["run"], str(g), str(rec["rows"]), rec["z_sha256"], rec["kept_sha256"], rec["settings_fp"],
                str(st.get("engine_sha256", ""))[:16], str((rec.get("canary") or {}).get("max"))] and all(
                abs(float(x[i]) - v.get(k, float("nan"))) <= tol for i, k, tol in
                ((8, "corr_a_d", 1e-4), (9, "flip_absd200", 1e-4), (10, "mean_abs_a", 0.01)))
        except (IndexError, ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise SystemExit(f"FILL6_KAGGLE_BAD done.tsv line {line[:80]!r}")
        seen.add(g)
    if seen != set(out):
        raise SystemExit(f"FILL6_KAGGLE_BAD done.tsv parts {len(seen)} are not the records' {len(out)}")
    return out


def fill_of(kp, n):
    return [g for g in range(n) if g not in kp]


def check_plan(kp, n, expect_fill, agree_parts, agree_runs=None):
    fill = fill_of(kp, n)
    if fill != list(expect_fill):
        raise SystemExit(f"FILL6_PLAN_CHANGED the parts not done by Kaggle ({len(fill)}) are not the pre-registered "
                         f"{len(expect_fill)} (new {sorted(set(fill) - set(expect_fill))[:10]}, gone "
                         f"{sorted(set(expect_fill) - set(fill))[:10]}); not started")
    if not set(agree_parts) <= set(kp):
        raise SystemExit(f"FILL6_PLAN_CHANGED agree parts {sorted(set(agree_parts) - set(kp))} are not Kaggle's")
    runs = AGREE_RUNS if agree_runs is None else agree_runs
    if {g: kp[g]["run"] for g in agree_parts} != {g: runs.get(g) for g in agree_parts} or \
            len(set(runs.get(g) for g in agree_parts)) != len({x["run"] for x in kp.values()}):
        raise SystemExit(f"FILL6_PLAN_CHANGED agree parts' runs {[(g, kp[g]['run']) for g in agree_parts]} are not "
                         f"one part of each Kaggle run {dict(runs)}")
    return fill


# ---------------------------------------------------------------- the agree check (home vs Kaggle, same rows)

def agree_core(adir, kdir, kp, agree_parts, fp, residue=R):
    """Home values (adir, the home settings fp) against the Kaggle values of the same parts: the same rows (kept
    sha256, rows), the home canary max 0, kaggle_relabel_aoba.agree_stats(kaggle, home) per part and pooled, each
    within kaggle_relabel_aoba.agree_ok. verdict PASS / OUT_OF_LINE / FAIL (a record missing, other rows)."""
    adir, kdir = Path(adir), Path(kdir)
    per, probs, out_of_line, zk_all, zh_all = {}, [], False, [], []
    for g in agree_parts:
        h = rr.valid_rec(adir, g) if rr.part_ok(adir, g, fp, residue) else None
        k = (kp.get(g) or {}).get("rec")
        if h is None or k is None:
            probs.append(f"part {g}: no valid {'home' if h is None else 'Kaggle'} record")
            continue
        if h["kept_sha256"] != k["kept_sha256"] or h["rows"] != k["rows"]:
            probs.append(f"part {g}: the home and Kaggle records are not of the same rows")
            continue
        zh = np.fromfile(adir / f"z_{g:04d}.f32", dtype="<f4")
        zk = np.fromfile(kdir / f"z_{g:04d}.f32", dtype="<f4")
        s = kn.agree_stats(zk, zh, ap.to_a)
        s["signed_mean"] = float(np.mean(ap.to_a(zk).astype(np.int64) - ap.to_a(zh).astype(np.int64)))  # descriptive
        cmax = (h.get("canary") or {}).get("max")
        ok = kn.agree_ok(s) and cmax == 0
        out_of_line |= not ok
        per[str(g)] = dict(run=kp[g]["run"], stats=s, ok=ok, home_canary_max=cmax, home_z_sha256=h["z_sha256"],
                           kaggle_z_sha256=k["z_sha256"], kaggle_settings_fp=k["settings_fp"])
        zk_all.append(zk)
        zh_all.append(zh)
    pooled = kn.agree_stats(np.concatenate(zk_all), np.concatenate(zh_all), ap.to_a) if zk_all else None
    if pooled is not None:
        pooled["signed_mean"] = float(np.mean(np.concatenate([ap.to_a(z).astype(np.int64) for z in zk_all]) -
                                              np.concatenate([ap.to_a(z).astype(np.int64) for z in zh_all])))
    if pooled is not None and not kn.agree_ok(pooled):
        out_of_line = True
    verdict = "FAIL" if probs else ("OUT_OF_LINE" if out_of_line else "PASS")
    return dict(verdict=verdict, problems=probs, parts=per, pooled=pooled, settings_fp=fp,
                lines=dict(mean=kn.AGREE_MEAN, max=kn.AGREE_MAX, corr_min=kn.AGREE_CORR_MIN,
                           flip_max=kn.AGREE_FLIP_MAX, home_canary_max=0), at=time.strftime("%F %T"))


# ---------------------------------------------------------------- the run (GPU in the real run; fakes in selftest)

def run_core(froot, parts, keep, st, infer, canary, counts_r, kdir, expect_fill, agree_parts, log=print,
             stop_dirs=(), agree_runs=None):
    """The Kaggle parts checked and the fill list = the pre-registered one; the agree parts into froot/agree/res6,
    the agree check (froot/agree.json); if PASS, the fill parts into froot/res6. Both with relabel_res(only=...)
    and the same settings st. Returns 'done', 'stopped', 'disk' or 'agree'."""
    froot = Path(froot)
    kp = kaggle_parts(kdir, counts_r, parts)
    fill = check_plan(kp, len(parts), expect_fill, agree_parts, agree_runs)
    total = sum(counts_r)
    fp = rr.settings_fp(st)
    log(f"FILL6_START res={R} kaggle={len(kp)} fill={len(fill)} fill_rows={sum(counts_r[g] for g in fill)} "
        f"agree={list(agree_parts)} settings {fp} {time.strftime('%F %T')}")
    adir, fdir = froot / "agree" / f"res{R}", froot / f"res{R}"
    stops = [froot, adir, fdir, *stop_dirs]          # every STOP place works in both steps (review r1, code MID 4)
    how = rr.relabel_res(adir, R, parts, keep, st, infer, canary, total, counts_r, log=log, stop_dirs=stops,
                         only=set(agree_parts))
    if how is None or how == "disk":
        return "stopped" if how is None else "disk"
    ag = agree_core(adir, kdir, kp, agree_parts, fp)
    rl.write_atomic(froot / "agree.json", json.dumps(ag, indent=1).encode())
    p = ag["pooled"] or {}
    log(f"FILL6_AGREE verdict={ag['verdict']} pooled_mean={p.get('mean')} max={p.get('max')} corr={p.get('corr')} "
        f"flip={p.get('flip')} parts={ {g: round(x['stats']['mean'], 3) for g, x in ag['parts'].items()} } "
        f"problems={ag['problems']}")
    if ag["verdict"] != "PASS":
        log(f"FILL6_AGREE_OUT_OF_LINE verdict={ag['verdict']}; the fill is not started (report to the maintainer)")
        return "agree"
    how = rr.relabel_res(fdir, R, parts, keep, st, infer, canary, total, counts_r, log=log, stop_dirs=stops,
                         only=set(fill))
    if how is None or how == "disk":
        return "stopped" if how is None else "disk"
    missing = [g for g in fill if not rr.part_ok(fdir, g, fp, R)]
    if missing:
        raise SystemExit(f"FILL6_FAIL parts not good after the run {missing[:20]}")
    log(f"FILL6_RUN_DONE res={R} parts={len(fill)} rows={sum(counts_r[g] for g in fill)} {time.strftime('%F %T')}")
    return "done"


def check_root(froot):
    """The fill root is not Task 328's directory nor the home relabel's (work/task331/relabel) nor below them."""
    f = Path(froot).resolve()
    for bad in (*rr.FORBIDDEN, rr.ROOT):
        b = Path(bad).resolve()
        if f == b or b in f.parents:
            raise SystemExit(f"FILL6_WRONG_DIR {froot} is under {bad}; not started")


def home_value_checks(st, t328, root=rr.ROOT):
    """As drive: the value fp is Task 328's and every started home residue's, the wrapper value sha theirs; the home
    relabel has not started residue 6 (then the fill would overlap it)."""
    vfp, wv = st["value_fp"], st.get("wrapper_value_sha256")
    if rr.value_fp(t328) != vfp:
        raise SystemExit(f"RELABEL_AOBA_SETTINGS_CHANGED value fp {vfp} is not Task 328's; not started")
    for r in rr.RESIDUES:
        rj = rr.read_json(Path(root) / f"res{r}" / "run.json")
        if rj is None:
            continue
        if rr.value_fp(rj) != vfp or not rr.same_wrapper(rr.wrapper_value_of(rj), wv):
            raise SystemExit(f"RELABEL_AOBA_SETTINGS_CHANGED res={r}'s value fp / wrapper differ; not started")
    if (Path(root) / f"res{R}").exists():
        raise SystemExit(f"FILL6_HOME_RES6 the home relabel has started residue {R} ({Path(root) / f'res{R}'}); "
                         "not started")


def real_setup(froot, log):
    check_root(froot)
    lock, t328, full_rec, info, parts, counts = rr.setup(rr.ROOT, log)     # relabel/lock, GPU idle, engine, counts
    flock = rl.take_lock(froot, log)
    st = rr.real_settings(full_rec, info, parts, t328)(R, sum(c[R] for c in counts))
    home_value_checks(st, t328)
    return (lock, flock), full_rec, parts, [c[R] for c in counts], st


def run(froot=FILL_ROOT):
    log = lambda m: print(m, flush=True)  # noqa: E731
    froot = Path(froot)
    locks, full_rec, parts, counts_r, st = real_setup(froot, log)
    with open(froot / "starts.jsonl", "a") as fh:
        fh.write(json.dumps(dict(at=time.strftime("%F %T"), tool_code_sha256=code_sha(),
                                 home_tool_code_sha256=rr.code_sha(), settings_fp=rr.settings_fp(st))) + "\n")
    log(f"FILL6_TOOL {code_sha()[:16]} home tool {rr.code_sha()[:16]} value fp {st['value_fp']}")
    inf = rl.Infer()
    try:
        how = run_core(froot, parts, full_rec["keep"], st, inf, rl.load_canary(), counts_r, KDIR, FILL, AGREE_PARTS,
                       log, stop_dirs=[rr.ROOT])
    finally:
        inf.close()
    sys.exit(dict(done=0, stopped=3, disk=4, agree=5)[how])


# ---------------------------------------------------------------- inspect, recheck, merge, verify (no GPU but recheck)

def inspect_fill(fdir, fill, counts_r, parts, expect_vfp, expect_wv, lock_files, lines=rr.LINES, log=print):
    """The home plan's §7 checklist on the fill parts only (from the records): run.json (fp, residue, value fp =
    Task 328's, wrapper value sha, rows_total), each fill part's record (self sha256, fp, part, residue, rows =
    counts, the DL part's sha256, z size and sha256, finite), no record of another part, the post-run lines
    (relabel_aoba_res.LINES, canary max 0) -> outliers; no lock held and no record changed during the inspection."""
    fdir, probs, outl = Path(fdir), [], []
    if any(rr.lock_held(f) for f in lock_files):
        probs.append("a run / recheck holds a lock at the start of the inspection")
    first = rr.read_json(fdir / "run.json")
    fp = None
    if first is None:
        probs.append("no readable run.json")
    else:
        fp = rr.settings_fp(first)
        if first.get("fp") != fp:
            probs.append("run.json fp field is not its settings' fp")
        if first.get("residue") != R:
            probs.append(f"run.json residue {first.get('residue')}")
        if rr.value_fp(first) != expect_vfp:
            probs.append(f"value fp {rr.value_fp(first)} is not {expect_vfp}")
        if not rr.same_wrapper(rr.wrapper_value_of(first), expect_wv):
            probs.append("wrapper value sha differs")
        if first.get("rows_total") != sum(counts_r):
            probs.append(f"run.json rows_total {first.get('rows_total')}")
    extra = sorted({part_no(j) for j in [*fdir.glob("z_*.json"), *fdir.glob("z_*.f32")]} - set(fill), key=str)
    if extra:
        probs.append(f"files of parts outside the fill list {extra[:20]}")
    nums = {k: [] for k in (*lines, "canary_max", "canary_mean")}
    seen, lst, rows = {}, [], 0
    for g in fill:
        rec = rr.valid_rec(fdir, g)
        if rec is None:
            probs.append(f"part {g}: no record with a valid self_sha256")
            continue
        seen[g] = rec.get("self_sha256")
        bad = []
        if rec.get("settings_fp") != fp:
            bad.append("settings_fp")
        if rec.get("part") != g or rec.get("residue") != R:
            bad.append("part or residue")
        if rec.get("rows") != counts_r[g]:
            bad.append(f"rows {rec.get('rows')} != counts {counts_r[g]}")
        if rec.get("src_part_sha256") != parts[g][3]["sha256"]:
            bad.append("src_part_sha256")
        f = fdir / f"z_{g:04d}.f32"
        if not f.exists() or f.stat().st_size != 4 * int(rec.get("rows", -1)):
            bad.append("z size")
        elif ap.sha256_file(f) != rec.get("z_sha256"):
            bad.append("z sha256")
        v, c = rec.get("values") or {}, rec.get("canary") or {}
        if v.get("finite") is not True:
            bad.append("values not finite")
        if bad:
            probs.append(f"part {g}: {', '.join(bad)}")
            continue
        rows += rec["rows"]
        lst.append([g, rec["rows"], rec["kept_sha256"], rec["z_sha256"]])
        for k, (lo, hi) in lines.items():
            x = v.get(k)
            nums[k].append(x)
            if x is None or not lo <= x <= hi:
                outl.append(dict(part=g, field=k, value=x, line=[lo, hi]))
        nums["canary_max"].append(c.get("max"))
        nums["canary_mean"].append(c.get("mean"))
        if c.get("max") != 0:
            outl.append(dict(part=g, field="canary_max", value=c.get("max"), line=[0, 0]))
    if rows != sum(counts_r[g] for g in fill) and not probs:
        probs.append(f"rows {rows}")
    changed = [g for g, sh in seen.items() if (rr.valid_rec(fdir, g) or {}).get("self_sha256") != sh]
    if changed:
        probs.append(f"part records changed during the inspection {changed[:20]} (inspect again)")
    if any(rr.lock_held(f) for f in lock_files):
        probs.append("a run / recheck holds a lock at the end of the inspection")
    numbers = {k: [min(x), max(x)] if x and None not in x else None for k, x in nums.items()}
    verdict = "FAIL" if probs else ("OUTLIERS" if outl else "PASS")
    for o in outl:
        log(f"FILL6_INSPECT_OUTLIER part={o['part']} {o['field']}={o['value']} line={o['line']}")
    for p in probs[:50]:
        log(f"FILL6_INSPECT_PROBLEM {p}")
    log(f"FILL6_INSPECT verdict={verdict} parts={len(lst)}/{len(fill)} rows={rows} problems={len(probs)} "
        f"outliers={len(outl)} ranges={json.dumps(numbers)}")
    return dict(verdict=verdict, problems=probs, outliers=outl, numbers=numbers, rows=rows, parts=len(lst),
                fill_sha256=hashlib.sha256(json.dumps(lst).encode()).hexdigest(), records={str(g): s for g, s in
                                                                                       seen.items()},
                settings_fp=fp, lines=dict(lines, canary_max=(0, 0)), tool_code_sha256=code_sha(),
                at=time.strftime("%F %T"))


def same_rechecked(froot, fdir, g):
    """A recheck result (froot/recheck/*/result.json, verdict SAME) says SAME for part g's current record."""
    cur = rr.valid_rec(fdir, g)
    for rj in sorted((Path(froot) / "recheck").glob("*/result.json")):
        r = rr.read_json(rj) or {}
        if r.get("residue") == R and r.get("verdict") == "SAME" and \
                Path(r.get("real", "")).resolve() == Path(fdir).resolve() and \
                (r.get("words") or {}).get(str(g)) == "SAME" and \
                rr.same_record((r.get("real_records") or {}).get(str(g)), cur):
            return str(rj)
    return None


def merge_core(froot, kdir, counts_r, parts, expect_fill, agree_parts, expect_vfp, expect_wv, log=print,
               lines=rr.LINES, home_lock=rr.ROOT / "lock", agree_runs=None):
    """One complete residue 6: the Kaggle parts (checked again), the fill list = the pre-registered one, the fill
    inspected again (PASS, or OUTLIERS whose every outlier part has a SAME recheck of its current record), the agree
    check again (its run.json the fill's settings, PASS). Writes froot/res6_manifest.json (entries in part order with
    place, run, dir, settings fp, rows, kept / z sha256, record self sha256; parts_sha256 as done.json's; its own
    self_sha256). Returns the manifest."""
    froot, kdir = Path(froot), Path(kdir)
    fdir, adir = froot / f"res{R}", froot / "agree" / f"res{R}"
    locks = [froot / "lock", fdir / "lock", adir / "lock", Path(home_lock)]     # as inspect (review r1, code MID 5)
    kp = kaggle_parts(kdir, counts_r, parts)
    fill = check_plan(kp, len(parts), expect_fill, agree_parts, agree_runs)
    ins = inspect_fill(fdir, fill, counts_r, parts, expect_vfp, expect_wv, locks, lines=lines, log=log)
    if ins["verdict"] == "FAIL":
        raise SystemExit(f"FILL6_MERGE_REFUSED the fill's inspection fails: {ins['problems'][:5]}")
    accepted = {}
    for o in ins["outliers"]:
        how = same_rechecked(froot, fdir, o["part"])
        if how is None:
            raise SystemExit(f"FILL6_MERGE_REFUSED outlier part {o['part']} has no SAME recheck of its current record")
        accepted[str(o["part"])] = how
    frun, arun = rr.read_json(fdir / "run.json"), rr.read_json(adir / "run.json")
    if arun is None or rr.core(arun) != rr.core(frun):
        raise SystemExit("FILL6_MERGE_REFUSED the agree parts were not made with the fill's settings")
    ag = agree_core(adir, kdir, kp, agree_parts, ins["settings_fp"])
    if ag["verdict"] != "PASS":
        raise SystemExit(f"FILL6_MERGE_REFUSED the agree check is {ag['verdict']} {ag['problems']}")
    entries = []
    for g in range(len(parts)):
        home = g in set(fill)
        rec = rr.valid_rec(fdir, g) if home else kp[g]["rec"]
        if home and rec.get("self_sha256") != ins["records"].get(str(g)):
            raise SystemExit(f"FILL6_MERGE_REFUSED part {g} changed after its inspection")
        entries.append(dict(part=g, place="home" if home else "kaggle", run="home" if home else kp[g]["run"],
                            dir=str(fdir if home else kdir), settings_fp=rec["settings_fp"], rows=rec["rows"],
                            kept_sha256=rec["kept_sha256"], z_sha256=rec["z_sha256"],
                            src_part_sha256=rec["src_part_sha256"], self_sha256=rec["self_sha256"]))
    rows = sum(e["rows"] for e in entries)
    if rows != sum(counts_r):
        raise SystemExit(f"FILL6_MERGE_REFUSED {rows} rows, counts say {sum(counts_r)}")
    lst = [[e["part"], e["rows"], e["kept_sha256"], e["z_sha256"]] for e in entries]
    kruns = {}
    for e in entries:
        if e["place"] == "kaggle":
            k = kruns.setdefault(e["run"], dict(settings_fp=e["settings_fp"], parts=0, rows=0))
            k["parts"] += 1
            k["rows"] += e["rows"]
    man = dict(task="task331_res6_merged", residue=R, parts=len(entries), rows=rows,
               parts_sha256=hashlib.sha256(json.dumps(lst).encode()).hexdigest(),
               home=dict(dir=str(fdir), parts=len(fill), rows=sum(counts_r[g] for g in fill),
                         settings_fp=ins["settings_fp"], value_fp=rr.value_fp(frun),
                         wrapper_value_sha256=rr.wrapper_value_of(frun), tool_code_sha256=rr.tool_now(frun),
                         inspect=dict(verdict=ins["verdict"], numbers=ins["numbers"], fill_sha256=ins["fill_sha256"],
                                      outliers_same_rechecked=accepted)),
               kaggle=dict(dir=str(kdir), parts=len(kp), rows=sum(e["rows"] for e in entries if e["place"] == "kaggle"),
                           runs=kruns),
               agree=dict(verdict=ag["verdict"], pooled=ag["pooled"],
                          parts={g: dict(run=x["run"], mean=x["stats"]["mean"], max=x["stats"]["max"],
                                         signed_mean=x["stats"]["signed_mean"])
                                 for g, x in ag["parts"].items()}),
               entries=entries, tool_code_sha256=code_sha(), at=time.strftime("%F %T"))
    man["self_sha256"] = rl.self_sha(man)
    rl.write_atomic(froot / MANIFEST, json.dumps(man, indent=1).encode())
    log(f"FILL6_MERGED res={R} parts={len(entries)} rows={rows} home={len(fill)} kaggle={len(kp)} "
        f"parts_sha256={man['parts_sha256'][:16]} {froot / MANIFEST}")
    return man


def verify_manifest(path, counts_r=None, check_z=True, log=print, n_parts=rr.N_PARTS):
    """For a later reader: the manifest's own sha256, entries 0..n-1 in order, each entry's record in its dir valid
    and the same (fp, rows, kept / z sha256, self sha256), the z file's size (and sha256 when check_z), rows = counts
    (when given), parts_sha256 recomputed. Returns the manifest; any failure stops (FILL6_MANIFEST_BAD)."""
    man = rr.read_json(path)
    if man is None or man.get("self_sha256") != rl.self_sha(man):
        raise SystemExit(f"FILL6_MANIFEST_BAD {path}: unreadable or its self_sha256 fails")
    if counts_r is None:                 # review r1, code MID 1: always against counts.json, all n_parts parts
        counts_r = [c[R] for c in json.loads(rr.COUNTS.read_text())["per_part"]]
    es = man["entries"]
    if man.get("residue") != R or len(counts_r) != n_parts or len(es) != n_parts or man["parts"] != n_parts or \
            [e["part"] for e in es] != list(range(n_parts)):
        raise SystemExit(f"FILL6_MANIFEST_BAD not residue {R}'s {n_parts} parts 0..{n_parts - 1} in order")
    for e in es:
        d, g = Path(e["dir"]), e["part"]
        rec = rr.valid_rec(d, g) or {}
        if [rec.get(k) for k in ("settings_fp", "rows", "kept_sha256", "z_sha256", "self_sha256", "src_part_sha256",
                                 "part", "residue")] != \
                [e["settings_fp"], e["rows"], e["kept_sha256"], e["z_sha256"], e["self_sha256"], e["src_part_sha256"],
                 g, man["residue"]]:
            raise SystemExit(f"FILL6_MANIFEST_BAD part {g}: the record in {d} is not the manifest's")
        f = d / f"z_{g:04d}.f32"
        if not f.exists() or f.stat().st_size != 4 * e["rows"] or (check_z and ap.sha256_file(f) != e["z_sha256"]):
            raise SystemExit(f"FILL6_MANIFEST_BAD part {g}: {f} size or sha256")
        if e["rows"] != counts_r[g]:
            raise SystemExit(f"FILL6_MANIFEST_BAD part {g}: rows are not counts.json's")
    lst = [[e["part"], e["rows"], e["kept_sha256"], e["z_sha256"]] for e in es]
    if not sum(e["rows"] for e in es) == man["rows"] == sum(counts_r) or \
            hashlib.sha256(json.dumps(lst).encode()).hexdigest() != man["parts_sha256"]:
        raise SystemExit("FILL6_MANIFEST_BAD rows or parts_sha256")
    log(f"FILL6_MANIFEST_OK res={man['residue']} parts={len(es)} rows={man['rows']} "
        f"home={sum(e['place'] == 'home' for e in es)} kaggle={sum(e['place'] == 'kaggle' for e in es)} "
        f"z_checked={check_z}")
    return man


def real_counts_parts():
    _, _, parts = rl.sources()
    counts = rr.load_counts(parts)
    return parts, [c[R] for c in counts]


def plan():
    """No GPU, no lock: the Kaggle parts checked, the fill list against FILL_SPEC, rows."""
    parts, counts_r = real_counts_parts()
    kp = kaggle_parts(KDIR, counts_r, parts)
    fill = check_plan(kp, len(parts), FILL, AGREE_PARTS)
    rows = sum(counts_r[g] for g in fill)
    by_run = {}
    for g, x in kp.items():
        by_run[x["run"]] = by_run.get(x["run"], 0) + 1
    print(f"FILL6_PLAN kaggle={len(kp)} {dict(sorted(by_run.items()))} fill={len(fill)} fill_rows={rows} "
          f"(pre-registered {FILL_ROWS}) agree={[(g, kp[g]['run']) for g in AGREE_PARTS]} "
          f"home_res6={(rr.ROOT / f'res{R}').exists()} fill_root={FILL_ROOT} exists={FILL_ROOT.exists()}", flush=True)
    if rows != FILL_ROWS:
        raise SystemExit("FILL6_PLAN_CHANGED rows")


def inspect(froot=FILL_ROOT):
    froot = Path(froot)
    parts, counts_r = real_counts_parts()
    t328 = rr.read_json(rr.T328_RUN)
    fdir = froot / f"res{R}"
    res = inspect_fill(fdir, FILL, counts_r, parts, rr.value_fp(t328), rr.wrapper_value_sha(),
                       [froot / "lock", fdir / "lock", rr.ROOT / "lock"])
    rl.write_atomic(froot / "inspect_fill6.json", json.dumps(res, indent=1).encode())
    sys.exit({"PASS": 0, "OUTLIERS": 2}.get(res["verdict"], 1))


def merge(froot=FILL_ROOT):
    parts, counts_r = real_counts_parts()
    t328 = rr.read_json(rr.T328_RUN)
    merge_core(froot, KDIR, counts_r, parts, FILL, AGREE_PARTS, rr.value_fp(t328), rr.wrapper_value_sha())
    verify_manifest(Path(froot) / MANIFEST, counts_r)


def verify(froot=FILL_ROOT):
    _, counts_r = real_counts_parts()
    verify_manifest(Path(froot) / MANIFEST, counts_r)


def recheck(ids, froot=FILL_ROOT):
    log = lambda m: print(m, flush=True)  # noqa: E731
    froot = Path(froot)
    if not set(ids) <= set(FILL):
        raise SystemExit(f"FILL6_FAIL recheck parts {sorted(set(ids) - set(FILL))} are not fill parts")
    base, real = froot / "recheck" / time.strftime("%Y%m%d-%H%M%S"), froot / f"res{R}"

    def go():
        (lock, flock), full_rec, parts, counts_r, st = real_setup(froot, log)
        rj = rr.read_json(real / "run.json") or {}
        if rr.core(rj) != rr.core(st):
            raise SystemExit("RELABEL_AOBA_SETTINGS_CHANGED the recheck's settings are not the fill run's")
        inf = rl.Infer()
        try:
            return rr.recheck_core(base / f"res{R}", real, R, ids, parts, full_rec["keep"], st, inf, rl.load_canary(),
                                   counts_r, froot, log, flock)
        finally:
            inf.close()
    verdict, _ = rr.recheck_guarded(base, R, ids, real, go, log)
    sys.exit(dict(SAME=0, DIFF=5, CANARY=6, ABORTED=7)[verdict])


# ---------------------------------------------------------------- self-test (no GPU, made-up data)

def selftest():
    real_free = rr.disk_free
    rr.disk_free = lambda p: 1e12
    try:
        _selftest()
    finally:
        rr.disk_free = real_free
    print("FILL6_SELFTEST_OK", flush=True)


def _selftest():
    rng = np.random.default_rng(6)
    keep = (7, 10)
    quiet = lambda m: None  # noqa: E731
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pre = rng.integers(0, 256, size=(24000, mt.REC), dtype=np.uint8)
        full = pre[mt.third_hash(mt.second_hash(pre)) % np.uint64(keep[1]) < np.uint64(keep[0])]
        n = len(full)
        d_all = rng.integers(-3000, 3000, n)
        full = mt.with_scores(full, d_all)
        parts, size = [], 2000
        for run_, a, b in (("r1", 0, 8000), ("r2", 8000, n)):
            rd = td / run_
            rd.mkdir()
            for k, lo in enumerate(range(a, b, size)):
                hi = min(lo + size, b)
                p = rd / f"part_{k:04d}.bin"
                p.write_bytes(full[lo:hi].tobytes())
                parts.append((run_, k, p, dict(part=k, src_lo=lo, src_hi=hi, rows=hi - lo,
                                               sha256=hashlib.sha256(full[lo:hi].tobytes()).hexdigest())))
        npart = len(parts)
        assert npart >= 8
        counts_r = [rr.part_counts(p.read_bytes())[R] for _, _, p, _ in parts]
        table = {full[i, :32].tobytes(): d_all[i] for i in range(n)}
        calls = []

        def infer(sfen, ply):                         # "home": a fixed function of the position
            calls.append(len(sfen))
            dd = np.array([table.get(bytes(s), 0) for s in sfen], dtype=np.float64)
            return (dd / 600.0 + 0.01 * (ply.astype(np.float64) % 7)).astype(np.float32)

        def kinfer(noise, seed):                      # "Kaggle": the same plus engine noise (a scale)
            r = np.random.default_rng(seed)

            def f(sfen, ply):
                return (infer(sfen, ply) + r.normal(0, noise / 600.0, len(sfen))).astype(np.float32)
            return f
        csf = full[:5, :32].copy()
        cpl = np.ascontiguousarray(full[:5, 36:38]).view("<u2").ravel().copy()
        canary = (csf, cpl, infer(csf, cpl))
        V = dict(v="value")
        st = dict(task="t331", residue=R, rows_total=sum(counts_r), value=V, value_fp=rr.h16(V), tool_code_sha256="A",
                  wrapper_value_sha256="W")
        fp = rr.settings_fp(st)
        kruns = {"b01": [0, 1], "b02": [2, 4, 6]}
        kp_set = sorted(g for v in kruns.values() for g in v)
        fill = [g for g in range(npart) if g not in kp_set]
        agree = (0, 2)
        ar = {0: "b01", 2: "b02"}
        hl = td / "homelock" / "lock"

        def make_kaggle(kdir, noise=5.0):
            kdir = Path(kdir)
            (kdir / "runs").mkdir(parents=True)
            lines = ["at\trun\tpart\trows\tz_sha256\tkept_sha256\tsettings_fp\tengine\tcorr\tflip\tmean_abs_a\t"
                     "canary_max"]
            for i, (run_, gs) in enumerate(kruns.items()):
                ks = dict(task="task331_kaggle", place="kaggle", run=run_, residue=R, engine_sha256=f"e{i}")
                kfp = rr.h16(ks)
                rl.write_atomic(kdir / "runs" / f"{run_}.json", json.dumps(dict(settings=ks, settings_fp=kfp)).encode())
                kf = kinfer(noise, i)
                kcan = (csf, cpl, kf(csf, cpl))
                for g in gs:
                    rn, k, path, rec = parts[g]
                    kr, z, nc, nv = rr.compute_part(path, rec, keep, R, lambda s, p, c=kcan: c[2] if s is csf else kf(s, p),
                                                    kcan, counts_r[g], g)
                    pr = rr.save_part(kdir, g, rn, k, rec, kr, z, kfp, nc, nv, R, time.time())
                    lines.append("\t".join(map(str, ["t", run_, g, pr["rows"], pr["z_sha256"], pr["kept_sha256"], kfp,
                                                     f"e{i}", round(nv["corr_a_d"], 5), round(nv["flip_absd200"], 5),
                                                     round(nv["mean_abs_a"], 2), nc["max"]])))
            (kdir / "done.tsv").write_text("\n".join(lines) + "\n")
            return kdir

        def fails(fn, word):
            try:
                fn()
            except SystemExit as e:
                assert word in str(e), (word, str(e))
                return str(e)
            raise AssertionError(f"no {word}")

        # 1. the Kaggle side: parts and fill list; damage refused
        kdir = make_kaggle(td / "k" / "out")
        kp = kaggle_parts(kdir, counts_r, parts)
        assert sorted(kp) == kp_set and {kp[0]["run"], kp[2]["run"]} == {"b01", "b02"}
        assert check_plan(kp, npart, fill, agree, ar) == fill
        fails(lambda: check_plan(kp, npart, fill[:-1], agree, ar), "FILL6_PLAN_CHANGED")
        fails(lambda: check_plan(kp, npart, fill, (0, 3), ar), "FILL6_PLAN_CHANGED")
        # review r1, code MID 3: the agree parts must be one part of each Kaggle run, as pre-registered
        fails(lambda: check_plan(kp, npart, fill, agree, {0: "b02", 2: "b01"}), "FILL6_PLAN_CHANGED")
        fails(lambda: check_plan(kp, npart, fill, (0, 1), {0: "b01", 1: "b01"}), "FILL6_PLAN_CHANGED")
        bad = td / "kbad"
        import shutil
        for what in ("z", "tsv_missing", "tsv_fp", "tsv_kept", "tsv_cols", "rows", "runjson"):
            if bad.exists():
                shutil.rmtree(bad)
            shutil.copytree(kdir, bad)
            if what == "z":
                f = bad / "z_0002.f32"
                b = bytearray(f.read_bytes())
                b[0] ^= 1
                f.write_bytes(bytes(b))
            elif what == "tsv_missing":
                t = (bad / "done.tsv").read_text().splitlines()
                (bad / "done.tsv").write_text("\n".join(t[:-1]) + "\n")
            elif what == "tsv_fp":
                t = (bad / "done.tsv").read_text().replace("\tb01\t0\t", "\tb02\t0\t")
                (bad / "done.tsv").write_text(t)
            elif what == "tsv_kept":                  # review r1, code MID 2: every column is checked
                t = (bad / "done.tsv").read_text().splitlines()
                x = t[3].split("\t")
                x[5] = "0" * 64
                t[3] = "\t".join(x)
                (bad / "done.tsv").write_text("\n".join(t) + "\n")
            elif what == "tsv_cols":
                t = (bad / "done.tsv").read_text().splitlines()
                t[2] = t[2] + "\textra"
                (bad / "done.tsv").write_text("\n".join(t) + "\n")
            elif what == "rows":
                c2 = list(counts_r)
                c2[4] += 1
                fails(lambda: kaggle_parts(bad, c2, parts), "FILL6_KAGGLE_BAD")
                continue
            elif what == "runjson":
                j = bad / "runs" / "b02.json"
                x = json.loads(j.read_text())
                x["settings"]["residue"] = 7
                j.write_text(json.dumps(x))
            fails(lambda: kaggle_parts(bad, counts_r, parts), "FILL6_KAGGLE_BAD")

        # 2. the run: agree parts, agree check, fill; STOP during the fill; resume computes only the rest
        froot = td / "fill6"
        stopper = {"on": False}

        def infer_stop(sfen, ply):
            if stopper["on"] and len(sfen) > 5 and sum(1 for c in calls if c > 5) >= len(agree) + 2:
                (froot / "agree" / "res6" / "STOP").write_text("")    # review r1, code MID 4: works in the fill too
            return infer(sfen, ply)
        stopper["on"] = True
        calls.clear()
        logs = []
        assert run_core(froot, parts, keep, st, infer_stop, canary, counts_r, kdir, fill, agree, logs.append, agree_runs=ar) == \
            "stopped"
        assert not (froot / "agree/res6/STOP").exists() and any("RELABEL_AOBA_STOPPED res=6" in m for m in logs)
        n1 = len(list((froot / "res6").glob("z_*.json")))
        assert 0 < n1 < len(fill)
        assert sorted(part_no(p) for p in (froot / "agree/res6").glob("z_*.json")) == list(agree)
        stopper["on"] = False
        calls.clear()
        logs.clear()
        assert run_core(froot, parts, keep, st, infer, canary, counts_r, kdir, fill, agree, logs.append, agree_runs=ar) == "done"
        assert len([c for c in calls if c > 5]) == len(fill) - n1            # agree parts and done parts skipped
        assert any(m.startswith("FILL6_AGREE verdict=PASS") for m in logs) and logs[-1].startswith("FILL6_RUN_DONE")
        # review r1, stats MID: one resume logs RESUME twice (agree/res6 and res6), one FILL6_START
        assert sum("RELABEL_AOBA_RESUME res=6" in m for m in logs) == 2 and sum("FILL6_START" in m for m in logs) == 1
        assert sorted(part_no(p) for p in (froot / "res6").glob("z_*.json")) == fill
        assert not (froot / "res6" / "done.json").exists()
        ag = json.loads((froot / "agree.json").read_text())
        assert ag["verdict"] == "PASS" and 0.5 <= ag["pooled"]["mean"] <= 12 and set(ag["parts"]) == {"0", "2"}
        for g in fill:                               # the home values are the home function of the residue's rows
            kr = rr.kept_rows(parts[g][2].read_bytes(), keep, R)
            sf, pl, _ = rl.fields(kr)
            assert np.array_equal(np.fromfile(froot / f"res6/z_{g:04d}.f32", "<f4"), infer(sf, pl))
        rj = json.loads((froot / "res6/run.json").read_text())
        assert rr.core(rj) == rr.core(st) and rj["fp"] == fp

        # 3. agree out of line: the Kaggle values equal the home's (mean 0 < 0.5) or too far: no fill part computed
        for noise, word in ((0.0, "OUT_OF_LINE"), (400.0, "OUT_OF_LINE")):
            k2 = make_kaggle(td / f"k{noise}" / "out", noise)
            f2 = td / f"fill_{noise}"
            logs.clear()
            assert run_core(f2, parts, keep, st, infer, canary, counts_r, k2, fill, agree, logs.append, agree_runs=ar) == "agree"
            assert json.loads((f2 / "agree.json").read_text())["verdict"] == word
            assert not (f2 / "res6").exists() and any("FILL6_AGREE_OUT_OF_LINE" in m for m in logs)

        # 4. inspect: PASS; tight lines -> OUTLIERS; a damaged z or an extra part -> FAIL
        vfp, locks = rr.h16(V), [froot / "lock", froot / "res6" / "lock"]
        wide = dict(corr_a_d=(0.9, 1.0), flip_absd200=(0.0, 0.05), mean_abs_a=(1000.0, 2000.0))   # the fake values
        fdir = froot / "res6"
        assert inspect_fill(fdir, fill, counts_r, parts, vfp, "W", locks, lines=wide, log=quiet)["verdict"] == "PASS"
        tight = dict(wide, corr_a_d=(2.0, 3.0))
        o = inspect_fill(fdir, fill, counts_r, parts, vfp, "W", locks, lines=tight, log=quiet)
        assert o["verdict"] == "OUTLIERS" and len(o["outliers"]) == len(fill)
        assert inspect_fill(fdir, fill, counts_r, parts, "x" * 16, "W", locks, lines=wide, log=quiet)["verdict"] == \
            "FAIL"
        f = fdir / f"z_{fill[0]:04d}.f32"
        keepb = f.read_bytes()
        f.write_bytes(keepb[:-4] + b"\0\0\0\0")
        assert inspect_fill(fdir, fill, counts_r, parts, vfp, "W", locks, lines=wide, log=quiet)["verdict"] == "FAIL"
        fails(lambda: merge_core(froot, kdir, counts_r, parts, fill, agree, vfp, "W", quiet, wide, hl, ar),
              "FILL6_MERGE_REFUSED")
        f.write_bytes(keepb)
        (fdir / "z_0000.f32").write_bytes(b"")
        assert inspect_fill(fdir, fill, counts_r, parts, vfp, "W", locks, lines=wide, log=quiet)["verdict"] == "FAIL"
        (fdir / "z_0000.f32").unlink()
        fl = rl.take_lock(froot, quiet)
        assert inspect_fill(fdir, fill, counts_r, parts, vfp, "W", locks, lines=wide, log=quiet)["verdict"] == "FAIL"
        fl.close()

        # 5. merge: one complete residue, verify; refused on a bad agree run / outliers without a SAME recheck
        man = merge_core(froot, kdir, counts_r, parts, fill, agree, vfp, "W", quiet, wide, hl, ar)
        assert man["parts"] == npart and man["rows"] == sum(counts_r)
        assert [e["place"] for e in man["entries"]] == ["home" if g in fill else "kaggle" for g in range(npart)]
        assert {e["run"] for e in man["entries"] if e["place"] == "kaggle"} == {"b01", "b02"}
        assert man["home"]["settings_fp"] == fp and man["agree"]["verdict"] == "PASS"
        m2 = verify_manifest(froot / MANIFEST, counts_r, log=quiet, n_parts=npart)
        z = np.concatenate([np.fromfile(Path(e["dir"]) / f"z_{e['part']:04d}.f32", "<f4") for e in m2["entries"]])
        want = []
        for g in range(npart):
            src = (froot / "res6") if g in fill else kdir
            want.append(np.fromfile(src / f"z_{g:04d}.f32", "<f4"))
        assert np.array_equal(z, np.concatenate(want)) and len(z) == sum(counts_r)
        # the agree parts are Kaggle's in the merge (the home copies stay in agree/res6 only)
        assert all(m2["entries"][g]["dir"] == str(kdir) for g in agree)
        # tampering: a manifest field, a z file
        mp = froot / MANIFEST
        good = mp.read_bytes()
        x = json.loads(good)
        x["entries"][3]["rows"] += 1
        mp.write_text(json.dumps(x))
        fails(lambda: verify_manifest(mp, counts_r, log=quiet, n_parts=npart), "FILL6_MANIFEST_BAD")
        mp.write_bytes(good)
        g0 = fill[1]
        zf = froot / f"res6/z_{g0:04d}.f32"
        zb = zf.read_bytes()
        zf.write_bytes(zb[:-4] + b"\1\0\0\0")
        fails(lambda: verify_manifest(mp, counts_r, log=quiet, n_parts=npart), "FILL6_MANIFEST_BAD")
        verify_manifest(mp, counts_r, check_z=False, log=quiet, n_parts=npart)          # size only: passes
        zf.write_bytes(zb)
        verify_manifest(mp, counts_r, log=quiet, n_parts=npart)
        # review r2, code MID 1: an entry's src_part_sha256 other than its record's (manifest sha256 made again)
        x = json.loads(good)
        x["entries"][1]["src_part_sha256"] = "0" * 64
        x["self_sha256"] = rl.self_sha(x)
        mp.write_text(json.dumps(x))
        fails(lambda: verify_manifest(mp, counts_r, log=quiet, n_parts=npart), "FILL6_MANIFEST_BAD")
        mp.write_bytes(good)
        # review r1, code MID 1: a manifest missing its last part (all its sha256 made again) is refused
        x = json.loads(good)
        x["entries"], x["parts"] = x["entries"][:-1], x["parts"] - 1
        x["rows"] = sum(e["rows"] for e in x["entries"])
        x["parts_sha256"] = hashlib.sha256(json.dumps([[e["part"], e["rows"], e["kept_sha256"], e["z_sha256"]]
                                                       for e in x["entries"]]).encode()).hexdigest()
        x["self_sha256"] = rl.self_sha(x)
        mp.write_text(json.dumps(x))
        fails(lambda: verify_manifest(mp, counts_r, log=quiet, n_parts=npart), "FILL6_MANIFEST_BAD")
        mp.write_bytes(good)
        # review r1, code MID 5: the merge refuses while the home relabel's lock is held
        hlk = rl.take_lock(hl.parent, quiet)
        fails(lambda: merge_core(froot, kdir, counts_r, parts, fill, agree, vfp, "W", quiet, wide, hl, ar),
              "FILL6_MERGE_REFUSED")
        hlk.close()
        # agree run made with other settings: refused
        aj = froot / "agree/res6/run.json"
        ab = aj.read_bytes()
        y = json.loads(ab)
        y["value_fp"] = "other"
        aj.write_text(json.dumps(y))
        fails(lambda: merge_core(froot, kdir, counts_r, parts, fill, agree, vfp, "W", quiet, wide, hl, ar), "agree parts")
        aj.write_bytes(ab)
        # OUTLIERS: refused without a SAME recheck; accepted with one of the current records
        fails(lambda: merge_core(froot, kdir, counts_r, parts, fill, agree, vfp, "W", quiet, tight, hl, ar), "no SAME recheck")
        # a recheck of every fill part with the home tool's recheck_core (same function): SAME
        rb = froot / "recheck" / "t1"
        v, words = rr.recheck_core(rb / "res6", fdir, R, fill, parts, keep, st, infer, canary, counts_r, froot,
                                   quiet, rl.take_lock(td / "rl", quiet))
        assert v == "SAME" and set(words.values()) == {"SAME"}
        m3 = merge_core(froot, kdir, counts_r, parts, fill, agree, vfp, "W", quiet, tight, hl, ar)
        assert len(m3["home"]["inspect"]["outliers_same_rechecked"]) == len(fill)
        # a part redone after the recheck (another record) is not covered by that recheck
        j = fdir / f"z_{fill[2]:04d}.json"
        rec = json.loads(j.read_text())
        rec["at"] = "2099-01-01 00:00:00"
        rec["self_sha256"] = rl.self_sha(rec)
        j.write_text(json.dumps(rec))
        fails(lambda: merge_core(froot, kdir, counts_r, parts, fill, agree, vfp, "W", quiet, tight, hl, ar), "no SAME recheck")

        # 6. the plan changed (Kaggle got a fill part): run and merge refuse; the home gate and the root guard
        k3 = td / "k3" / "out"
        kruns["b02"] = [2, 4, 6, fill[0]]
        make_kaggle(k3)
        kruns["b02"] = [2, 4, 6]
        kp3 = kaggle_parts(k3, counts_r, parts)
        fails(lambda: check_plan(kp3, npart, fill, agree, ar), "FILL6_PLAN_CHANGED")
        fails(lambda: run_core(td / "f3", parts, keep, st, infer, canary, counts_r, k3, fill, agree, quiet, agree_runs=ar),
              "FILL6_PLAN_CHANGED")
        assert not (td / "f3").exists()
        hroot = td / "home"
        (hroot / "res3").mkdir(parents=True)
        (hroot / "res3" / "run.json").write_text(json.dumps(dict(value=V, wrapper_value_sha256="W")))
        t328 = dict(value=V)
        home_value_checks(st, t328, hroot)
        fails(lambda: home_value_checks(st, dict(value=dict(v="other")), hroot), "SETTINGS_CHANGED")
        (hroot / "res6").mkdir()
        fails(lambda: home_value_checks(st, t328, hroot), "FILL6_HOME_RES6")
        fails(lambda: check_root(rr.ROOT / "x"), "FILL6_WRONG_DIR")
        check_root(td / "anywhere")
        assert spec_parts(FILL_SPEC) == FILL and len(FILL) == 199 and len(set(FILL)) == 199
        assert not set(FILL) & set(AGREE_PARTS) and FILL == sorted(FILL)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["selftest", "plan", "run", "inspect", "merge", "verify", "recheck"])
    a.add_argument("--parts", default="")
    a.add_argument("--root", default=str(FILL_ROOT), help="the fill root (default work/task331/fill6)")
    x = a.parse_args()
    if x.cmd == "selftest":
        selftest()
    elif x.cmd == "plan":
        plan()
    elif x.cmd == "run":
        run(Path(x.root))
    elif x.cmd == "inspect":
        inspect(Path(x.root))
    elif x.cmd == "merge":
        merge(Path(x.root))
    elif x.cmd == "verify":
        verify(Path(x.root))
    elif x.cmd == "recheck":
        recheck(spec_parts(x.parts), Path(x.root))


if __name__ == "__main__":
    main()
