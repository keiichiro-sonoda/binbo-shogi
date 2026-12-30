#!/usr/bin/env python3
"""Task 299's fill of SPRT-stopped chunks on the Xeon, then the one verdict on the filled records
(reports/task299_dl_full.md §6, the fill clause added on 11/26).

11/26 05:27:13: job 472 (`t299_dl_full.py decide`) stopped with `T299_SHORT some pairs were not played (SPRT stops);
no results file written`: yane-vs-yane-ex stops a chunk on an SPRT verdict although its header says "recorded only",
and t299's verdict gives none unless all 9,600 pairs of both evals are there. §6 says to do what Task 287 §6 says:
play only the missing games, with the same openings and colours, with a tool added and reviewed for this; then run the
verdict once on both evals' 9,600 pairs. Missing pairs are never dropped. The fills are played on the Xeon, where the
chunks were played (playing them on this machine was tried first: `replay` did not pass its line, 101 of 200 games
the same on every column but the times; §8).

The fill itself is Task 279's reviewed code, imported unchanged from t279_confirm.py (`fills_needed`, `stack`,
`fill_path`, `rows_of`, `arg`, `fake_tsv`; game g of a chunk with seed s plays opening seed s + g/2 + OPEN_C, the
candidate black on even g; a fill from game k (k even: a stopped chunk is cut to whole pairs) is the chunk's command
with --seed s + k/2 and --games 100 - k, kept as <chunk>_fill<k>.tsv). The games run with t299's reviewed Xeon code
(the lock, the pre-import, the remote run, the eval check), with an anonymous tag per round. The verdict is t299's own
`decide` (results file, O_EXCL lock, `_decide`, `compare`, `verdict`, `widened`, the parts), unchanged, with the one
function that reads a chunk's pair scores (`t246_more_arms.padded_scores`) replaced for that call by `stacked_scores`
(the chunk with its fills, all 100 games).

Nothing that tells which eval stopped, or where, is printed (Task 287 §6; round 1 of both reviews): the rounds' own
output (t250's and t299's lines, rsync, ssh) goes to a sealed file logs/t299_fill_sealed_r<r>.txt, opened only after
the verdict; the queue log gets counts of both evals together, a failure's first word, and the fill files'
fingerprint as a count and one sha256 over the sorted list (no names).

    python t299_fill.py check       how many chunks still need a fill, both evals together, no games
    python t299_fill.py enqueue     queue jobs 473 (xeon) and 474 (decide); only when the Xeon is confirmed free
    python t299_fill.py xeon        (job 473) the fills on the Xeon, up to FILL_ROUNDS rounds
    python t299_fill.py decide      (job 474) once: t299's verdict on the stacked records (logs/task299_results.json)
    python t299_fill.py replay      (done 11/26, did not pass) two of Task 294's chunks played again on this machine
    python t299_fill.py selftest    the stack, stacked_scores against padded_scores, the patch through t299._decide,
                                    the sealed output, a failure's message, enqueue
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t106_filter as t106  # noqa: E402
import t246_more_arms as t246  # noqa: E402
import t257_guarded512 as t257  # noqa: E402
import t279_confirm as t279c  # noqa: E402  (the fill: reviewed for Task 279; never modified)
import t299_dl_full as t299  # noqa: E402  (this task's code; never modified)

FILL_ROUNDS = t279c.FILL_ROUNDS                    # 4, as Task 279: more than that, stop by hand
GAMES = std_frame.CHUNK                            # 100 games a chunk
REPLAY_PICKS = ("_tanuki", "_aoba")                # one of Task 294's chunks per yardstick
JOBS = dict(xeon="473_t299_fill.sh", decide="474_t299_fill_decide.sh")
WATCHED = ("experiments/alphazero", "trainer", "src")


def chunks():
    """Both evals' 192 chunks each, paired (t299.check_pairs: the same commands but the eval and the name)."""
    mine, refs = t299.check_pairs()
    if not all(t106.complete(t) for _, t in mine + refs):
        raise SystemExit("T299F: some chunks are not finished; this tool only fills finished chunks")
    if any(t279c.arg(c, "--games") != GAMES for c, _ in mine + refs):
        raise SystemExit("T299F: a chunk is not 100 games")
    return mine, refs


def remaining(mine, refs):
    return sum(len(t279c.stack(c, t)) != GAMES for c, t in mine + refs)


def here(cmd):
    """A chunk command as run on this machine: the commands start at the subcommand (the Xeon's remote run puts its
    own binbo-shogi in front); here it is this repo's binbo-shogi, the one t257.check_frame checks."""
    return [std_frame.paths()[3], *cmd]


def loaded_code():
    """The repo's Python files this process has loaded (this tool, t279_confirm, t299_dl_full and their imports)."""
    repo = std_frame.paths()[0]
    out = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and os.path.realpath(f).startswith(str(repo) + os.sep) and f.endswith(".py"):
            out.add(os.path.relpath(os.path.realpath(f), repo))
    return sorted(out)


def code_digest():
    repo = std_frame.paths()[0]
    files = loaded_code()
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode() + b"\0" + (repo / f).read_bytes() + b"\0")
    return files, h.hexdigest()


def code_clean():
    """The loaded code is committed (no uncommitted change in those files; other work's files do not matter)
    and, for the queue jobs, the same as when `enqueue` wrote work/task299/fill_code.json."""
    repo, data, *_ = std_frame.paths()
    files, h = code_digest()
    st = subprocess.run(["git", "status", "--porcelain", "--", *files], cwd=repo, capture_output=True, text=True,
                        check=True).stdout
    if st.strip():
        raise SystemExit("T299F: the loaded code differs from HEAD (commit first)")
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True,
                          check=True).stdout.strip()
    rec = data / "work/task299/fill_code.json"
    if rec.exists():
        want = json.loads(rec.read_text(encoding="utf-8"))
        if want["sha256"] != h:
            raise SystemExit("T299F_CODE_CHANGED the loaded code is not the code of enqueue")
    print(f"T299F_CODE HEAD={head} files={len(files)} sha256={h[:16]} clean", flush=True)
    return files, h


def replay_dir():
    return std_frame.paths()[1] / "work/task299/replay"


def time_free(rows_text):
    """The game rows of a TSV with every column whose name holds a time (elapsed_ms, *_avg_ms) removed."""
    lines = rows_text.splitlines()
    head = next(i for i, ln in enumerate(lines) if ln.startswith("game\t"))
    cols = lines[head].split("\t")
    keep = [i for i, c in enumerate(cols) if "ms" not in c]
    out = [[cols[i] for i in keep]]
    for ln in lines[head + 1:]:
        f = ln.split("\t")
        if len(f) != len(cols):
            continue                               # the footer (games_played=..., verdict=...)
        out.append([f[i] for i in keep])
    return out


def replay():
    """Before any fill is played here: two of Task 294's chunks of the adopted eval (Task 294 was judged on 11/24; its
    chunks were played on the Xeon with the same frame) are played again on this machine and compared game by game on
    every column but the times. Prints only how many games are the same; writes replay/ok.json only if all 200 are."""
    import t294_thin_full as t294
    repo, *_ = std_frame.paths()
    t257.check_frame()                             # binbo-shogi, the wide AVX2 build, the yardsticks: as recorded
    picks = [next((c, t) for c, t in t294.core.cand_chunks() if y in t.name) for y in REPLAY_PICKS]
    out_dir = replay_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = [out_dir / t.name for _, t in picks]
    t106.PARALLEL = len(picks)
    t106.run_chunks([here(c) for c, _ in picks], outs, dict(os.environ), repo)
    same = total = 0
    for (_, t), o in zip(picks, outs):
        a, b = time_free(t.read_text(encoding="utf-8")), time_free(o.read_text(encoding="utf-8"))
        if a[0] != b[0] or len(a) != GAMES + 1:
            raise SystemExit("T299F_REPLAY the columns or the number of games differ")
        total += len(a) - 1
        same += sum(x == y for x, y in zip(a[1:], b[1:]))
    print(f"T299F_REPLAY {same} of {total} games the same on every column but the times", flush=True)
    if same != total or total != GAMES * len(picks):
        raise SystemExit("T299F_REPLAY_DIFFERS: do not play the fills on this machine")
    (out_dir / "ok.json").write_text(json.dumps({"games": total, "at": time.strftime("%F %T"),
                                                 "chunks": [t.name for _, t in picks]}), encoding="utf-8")


def digest():
    """The fill files' fingerprint without their names: their count and one sha256 over the sorted
    "<sha256>  <name>" lines."""
    logs = std_frame.paths()[2]
    files = sorted(logs.glob(f"{t299.PREFIX}*_fill*.tsv"))
    lines = sorted(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}" for f in files)
    return len(files), hashlib.sha256("\n".join(lines).encode()).hexdigest()


def same_stacked_openings(mine, refs):
    """Both evals' stacked 100 games: the same opening seed, opening moves and colour game by game (t260.same_openings
    for the chunks with their fills)."""
    for (cm, tm), (cr, tr) in zip(mine, refs):
        key = lambda rows: [(r["opening_seed"], r["opening"], r["color"]) for r in rows]
        if key(t279c.stack(cm, tm)) != key(t279c.stack(cr, tr)):
            raise SystemExit("T299F: a pair of chunks with their fills does not play the same openings")


@contextlib.contextmanager
def sealed(path):
    """Everything written to stdout and stderr inside (this process's prints and its subprocesses': t250's and t299's
    lines, rsync, ssh) goes to `path`, not to the queue log. `path` is logs/t299_fill_sealed_r<r>.txt: a t299_ file of
    an unjudged experiment, opened only after the verdict (and not a .log, so the watch page does not show it)."""
    sys.stdout.flush()
    sys.stderr.flush()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    s1, s2 = os.dup(1), os.dup(2)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(s1, 1)
        os.dup2(s2, 2)
        for x in (s1, s2, fd):
            os.close(x)


def guarded_remote_run(xeon_frame, g, data, name, chunk_list, tag):
    """t299.guarded_remote_run with the remote job's tag as an argument (each fill round needs its own job directory
    on the Xeon). Otherwise the same: the one transfer of the eval is checked; the candidate's is sent, the adopted
    eval's is only checked against its stamp there."""
    real = subprocess.run
    want = ["rsync", "-a", "--relative", f"{data}/./eval_dirs/{name}", f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/"]
    seen = []

    def run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]) == "rsync" and "--relative" in [str(x) for x in cmd]:
            if [str(x) for x in cmd] != want:
                raise RuntimeError(f"T299_XEON_EVAL unexpected transfer {[str(x) for x in cmd][:5]}")
            seen.append(name)
            if name == t299.FIN:
                real(cmd, *a, **k)
            t299.check_xeon_eval(xeon_frame, data, name)
            return subprocess.CompletedProcess(cmd, 0)
        return real(cmd, *a, **k)

    todo = not all(t106.complete(t) for _, t in chunk_list)
    subprocess.run = run
    try:
        g.t250.remote_run(xeon_frame, name, chunk_list, xeon_frame.PARALLEL, tag)
    finally:
        subprocess.run = real
    if todo and seen != [name]:
        raise SystemExit(f"T299_XEON_EVAL {name}: games were sent without the eval check ({seen})")


ATTEMPT = time.strftime("%Y%m%d-%H%M%S")          # this process's start: one set of sealed files per attempt


def sealed_path(what):
    return std_frame.paths()[2] / f"{t299.PREFIX}fill_sealed_{ATTEMPT}_{what}.txt"


def first_word(e):
    """The first word of an exception's text only when it is a marker like T250_XEON_JOB_LEFT or T279C:, else '?'
    (a KeyError's text, for one, can be an eval's name)."""
    import re
    w = (str(e).split() or [""])[0]
    return w if re.fullmatch(r"T\d+[A-Z_]*:?", w) else "?"


def play_round(fills, r):
    """t299.play for one fill round, sealed: each eval's fill chunks under an anonymous tag <TAG>_fill<r>_<i>; all
    output to the sealed file of this attempt and round. A failure is raised with its first word only (T250_XEON_JOB_LEFT, T299_MISSING, ...),
    never a name."""
    import signal
    import xeon_frame
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    g = t257.g
    g.t250.PREFIX = t299.PREFIX                    # pre_import lists t299_*.tsv (fills too)
    data, logs = std_frame.paths()[1:3]
    try:
        with sealed(sealed_path(f"r{r}")):
            print(f"T299F_PLAN {sum(len(f) for _, f in fills)}", flush=True)
            for i, (name, chunk_list) in enumerate(fills):
                if not chunk_list:
                    continue
                tag = f"{t299.TAG}_fill{r}_{uuid.uuid4().hex[:8]}"   # no eval, no order in the name
                t299.no_job_left(xeon_frame, g)
                g.t250.pre_import(xeon_frame, chunk_list, tag)
                guarded_remote_run(xeon_frame, g, data, name, chunk_list, tag)      # after pre_import
    except BaseException as e:                     # noqa: BLE001  (SystemExit too: its text may name the eval)
        keep_sealed(f"r{r}", e)
        raise SystemExit(f"T299F_XEON_FAILED round {r}: {type(e).__name__} {first_word(e)} (details in the sealed file, "
                         f"opened only after the verdict)") from None
    planned = sum(len(f) for _, f in fills)
    missing = sum(not t106.complete(t) for _, f in fills for _, t in f)
    print(f"T299F_ROUND {r} fill chunks={planned} missing={missing} (both evals together)", flush=True)
    if missing:
        raise SystemExit(f"T299F_MISSING fill round {r}: {missing} fill chunks missing after the Xeon job")


def xeon():
    """The fills on the Xeon (queue job 473), up to FILL_ROUNDS rounds (a fill can itself stop)."""
    repo, data, *_ = std_frame.paths()
    sealed_path("start").write_text(time.strftime("%F %T") + "\n", encoding="utf-8")   # every attempt leaves a mark
    code_clean()
    t299.check_code(data, repo)                    # the 96 files of the start are unchanged
    t257.check_frame_xeon()                        # the Xeon's binbo-shogi, wide build and yardsticks as recorded
    t299.check_evals(data, need_fin=True)          # both evals as exported (stamps)
    mine, refs = chunks()
    for r in range(FILL_ROUNDS):
        fills = [(t299.REF, t279c.fills_needed(refs)), (t299.FIN, t279c.fills_needed(mine))]
        if not any(f for _, f in fills):
            break
        print(f"T299F_FILL round {r} {time.strftime('%F %T')}", flush=True)
        play_round(fills, r)
    if remaining(mine, refs):
        raise SystemExit(f"T299F_SHORT after {FILL_ROUNDS} fill rounds; no verdict (stop by hand)")
    print(f"T299F_XEON_DONE {time.strftime('%F %T')}", flush=True)


def stacked_scores(chunk_list):
    """t246.padded_scores' result for chunks whose stops were filled: each chunk stacked with its fills (t279c.stack:
    every game's opening seed and colour checked; each file's rows validated by t106.validate_h2h) must have all 100
    games; its 50 pair scores, in chunk order. A chunk still short stops (no NaN is ever returned)."""
    out = []
    for c, t in chunk_list:
        rows = t279c.stack(c, t)
        if len(rows) != GAMES:
            raise SystemExit("T299F_SHORT a chunk has fewer than 100 games with its fills; no results file written")
        out.extend(np.array([r["score"] for r in rows]).reshape(-1, 2).mean(axis=1))
    return np.array(out)


def with_stacked(fn):
    """fn() with t246.padded_scores -> stacked_scores for the call only."""
    real = t246.padded_scores
    t246.padded_scores = stacked_scores
    try:
        return fn()
    finally:
        t246.padded_scores = real


def decide():
    """Queue job 474: t299's decide once (results file, O_EXCL lock, t299._decide unchanged) on the stacked records,
    with the fill files' fingerprint before and after. Stops (no results file) unless every chunk has its 100 games
    and both evals' stacks play the same openings."""
    repo, data, *_ = std_frame.paths()
    code_clean()
    t299.check_code(data, repo)                    # the 96 files of the start are unchanged
    rc = data / "work/queue/xeon/done" / f"{JOBS['xeon']}.rc"
    if not rc.exists() or rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
        raise SystemExit("T299F_XEON_NOT_OK job 473 has no rc 0 in done/; no results file written")
    mine, refs = chunks()
    if remaining(mine, refs):
        raise SystemExit("T299F_SHORT some chunks lack games with their fills; no results file written")
    same_stacked_openings(mine, refs)
    n, h = digest()
    print(f"T299F_FILL_DIGEST before files={n} sha256={h}", flush=True)
    with_stacked(t299.core.decide)
    n2, h2 = digest()
    print(f"T299F_FILL_DIGEST after files={n2} sha256={h2}", flush=True)
    if (n, h) != (n2, h2):
        raise SystemExit("T299F: the fill files changed during the verdict")
    print(f"T299F_DECIDE_DONE {time.strftime('%F %T')}", flush=True)


def booted_after(path):
    """This machine booted after `path` was last written or moved (uptime -s later than its mtime and ctime; the
    queue's move from pending/ to running/ sets the ctime): the job it records cannot still run."""
    import datetime
    boot = subprocess.run(["uptime", "-s"], capture_output=True, text=True, check=True).stdout.strip()
    st = path.stat()
    return datetime.datetime.strptime(boot, "%Y-%m-%d %H:%M:%S").timestamp() > max(st.st_mtime, st.st_ctime)


MONITOR_OK = "work/task299/monitor_probe.ok"     # monitor_probe passed against the running watch page


def monitor_probe():
    """Against the watch page that is running now (not its source): a probe log names two TSVs open for writing, one
    with the sealed prefix t299_ and one without; the page must show the second and not the first, and must refuse
    a sealed .txt by name. Prints only ok / NOT_OK and three booleans (never the page's address); writes MONITOR_OK
    on ok. Run it after the watch page (not published) was restarted with its fixed code."""
    import secrets
    import urllib.request
    data, logs = std_frame.paths()[1:3]
    tag = secrets.token_hex(4)
    sealed_t = logs / f"{t299.PREFIX}monitorprobe_{tag}.tsv"
    open_t = logs / f"monitorprobe_{tag}.tsv"
    log = logs / f"monitorprobe_{tag}.log"
    txt = logs / f"{t299.PREFIX}fill_sealed_probe{tag}_r0.txt"
    tsv = "yane-vs-yane-ex probe max_games=2\ngame\tW\tD\tL\n1\t1\t0\t0\n"
    hs = []
    try:
        for t in (sealed_t, open_t):
            h = open(t, "w", encoding="utf-8")
            h.write(tsv)
            h.flush()
            hs.append(h)
        h = open(log, "w", encoding="utf-8")
        h.write(f"RUN probe log={sealed_t}\nRUN probe log={open_t}\n")
        h.flush()
        hs.append(h)
        txt.write_text("PROBE_SECRET\n", encoding="utf-8")
        base = os.environ.get("VIEW_URL", f"http://localhost:{os.environ.get('VIEW_PORT', '8770')}")   # the watch page
        get = lambda q: urllib.request.urlopen(base + q, timeout=20).read().decode("utf-8", "replace")
        job, jobs, t = get(f"/api/job?name={log.name}"), get("/api/jobs"), get(f"/api/job?name={txt.name}")
    finally:
        for h in hs:
            h.close()
        for f in (sealed_t, open_t, log, txt):
            if f.exists():
                f.unlink()
    def shown(body):
        """The TSV names the page shows as games (its match lists), not the log's own text (the probe's RUN lines
        name both files; a real queue log of job 473 names none, its round output being sealed)."""
        d = json.loads(body)
        js = [d["job"]] if "job" in d else d.get("jobs", [])
        out = set()
        for j in js:
            for sr in j.get("match_series", []):
                out.add(sr["name"])
                out.update(f["name"] for f in sr.get("files", []))
        return out

    control = open_t.name in shown(job)
    hidden = all(sealed_t.name not in shown(b) and sealed_t.stem not in shown(b) for b in (job, jobs))
    refused = "PROBE_SECRET" not in t and "error" in t
    ok = control and hidden and refused
    print(f"T299F_MONITOR_PROBE {'ok' if ok else 'NOT_OK'} control_seen={control} sealed_hidden={hidden} "
          f"txt_refused={refused}", flush=True)
    if not ok:
        raise SystemExit("T299F_MONITOR_PROBE_NOT_OK: restart the watch page with its fixed code, then probe again")
    (data / MONITOR_OK).parent.mkdir(parents=True, exist_ok=True)
    (data / MONITOR_OK).write_text(time.strftime("%F %T") + "\n", encoding="utf-8")


XEON_FREE = "work/task299/xeon_free.txt"         # written when the Xeon is confirmed free (time)


def enqueue(stale=False):
    """Queue jobs 473 (xeon) and 474 (decide), only when the Xeon is confirmed free. A job already done with rc 0,
    pending or running is left; a done job with rc != 0 is moved aside (.void-<time>) and queued again."""
    _repo, data, *_ = std_frame.paths()
    if not (data / XEON_FREE).exists():
        raise SystemExit(f"T299F_ENQUEUE no {XEON_FREE}: write it when the Xeon is confirmed free (the book "
                         f"games' clocks must not share the Xeon)")
    mo = data / MONITOR_OK
    if not mo.exists() or time.time() - mo.stat().st_mtime > 6 * 3600:
        raise SystemExit(f"T299F_ENQUEUE no {MONITOR_OK} from the last 6 hours: run monitor-probe first")
    rec = data / "work/task299/fill_code.json"
    if rec.exists():
        os.replace(rec, rec.with_name(f"fill_code.json.old-{time.strftime('%Y%m%d-%H%M%S')}"))
    files, h = code_clean()
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps({"files": files, "sha256": h, "at": time.strftime("%F %T")}), encoding="utf-8")
    q = data / "work/queue/xeon"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name, cmd in ((JOBS["xeon"], "xeon"), (JOBS["decide"], "decide")):
        rc = q / "done" / f"{name}.rc"
        if rc.exists() and rc.read_text(encoding="utf-8").split()[:1] != ["0"]:
            for f in (q / "done" / name, rc):
                if f.exists():
                    os.replace(f, f.with_name(f"{f.name}.void-{stamp}"))
            print(f"T299F_ENQUEUE moved the failed record of {name} aside (.void-{stamp})", flush=True)
        for f in (q / "running" / name, q / "done" / name):
            if f.exists() and not rc.exists():     # a job cut without its rc (the queue runner stopped)
                if stale and booted_after(f):
                    os.replace(f, f.with_name(f"{f.name}.void-{stamp}"))
                    print(f"T299F_ENQUEUE moved the record of {name} cut by a reboot aside (.void-{stamp})", flush=True)
                else:
                    print(f"T299F_ENQUEUE {name} has no rc: if this machine was rebooted after it started, rerun "
                          f"with --stale (after rebuilding the queue runner)", flush=True)
        if any((q / d / name).exists() for d in ("pending", "running", "done")):
            print(f"T299F_ENQUEUE already there: {name}", flush=True)
            continue
        job = q / "pending" / name
        tmp = job.with_suffix(".tmp")
        tmp.write_text(f"set -e\n$VENV_PY experiments/alphazero/t299_fill.py {cmd}\n", encoding="utf-8")
        os.replace(tmp, job)
        print(f"T299F_ENQUEUED {job}", flush=True)


def audit():
    """Before the verdict is opened: every sealed file of job 473 (every attempt; an attempt is the time in the name,
    and every attempt leaves a `start` file), read by this tool, which prints one line per attempt with only totals
    over both evals. In each round file: exactly one `T299F_PLAN <P>` line (P = the round's fill chunks); for each job tag, exactly
    one T250_PRE_IMPORT (`<N> finished chunks imported, <M> to play`) and after it either exactly one `<M> chunks sent`
    and one `xargs rc=0 imported=<M> missing=0`, or (M = 0) exactly one `nothing to play`; the N + M over the tags
    add up to P; no Traceback. An earlier (failed) attempt's files may stop early; the last attempt's must all pass
    (it may have no round file: everything had been imported before)."""
    import re
    logs = std_frame.paths()[2]
    files = sorted(logs.glob(f"{t299.PREFIX}fill_sealed_*.txt"))
    starts = {f.name.split("_")[3] for f in files if f.name.endswith("_start.txt")}
    if not starts:
        raise SystemExit("T299F_AUDIT no attempt of job 473 left its start file")
    last = max(starts)
    per = {a: dict(rounds=0, sent=0, bad=0) for a in starts}
    for f in files:
        m = re.match(rf"{t299.PREFIX}fill_sealed_(\d{{8}}-\d{{6}})_r(\d+)\.txt$", f.name)
        if not m:
            continue
        att = m.group(1)
        tot = per.setdefault(att, dict(rounds=0, sent=0, bad=1))  # a round file without a start file: bad
        tot["rounds"] += 1
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        plan = [int(x.split()[1]) for x in lines if re.fullmatch(r"T299F_PLAN \d+", x)]
        tags = {}
        for i, ln in enumerate(lines):
            m2 = re.match(r"^T250_(PRE_IMPORT|REMOTE) (\S+): (.*)$", ln)
            if m2:
                tags.setdefault(m2.group(2), []).append((i, m2.group(1), m2.group(3)))
        good, total, sent_sum = len(plan) == 1 and bool(tags) and not any("Traceback" in x for x in lines), 0, 0
        for tag, ev in tags.items():
            pre = [(i, mm) for i, k, x in ev if k == "PRE_IMPORT"
                   for mm in [re.match(r"(\d+) finished chunks imported, (\d+) to play", x)] if mm]
            rem = [(i, x) for i, k, x in ev if k == "REMOTE"]
            if len(pre) != 1 or any(i < pre[0][0] for i, _ in rem):
                good = False
                continue
            n, mplay = int(pre[0][1].group(1)), int(pre[0][1].group(2))
            total += n + mplay
            sent = [int(mm.group(1)) for _, x in rem for mm in [re.match(r"(\d+) chunks sent", x)] if mm]
            xargs = [mm.groups() for _, x in rem for mm in [re.match(r"xargs rc=(\d+) imported=(\d+) missing=(\d+)", x)] if mm]
            nothing = [x for _, x in rem if x.startswith("nothing to play")]
            if mplay and sent == [mplay] and xargs == [("0", str(mplay), "0")] and not nothing:
                sent_sum += mplay
            elif mplay == 0 and len(nothing) == 1 and not sent and not xargs:
                pass
            else:
                good = False
        if not (good and plan and total == plan[0]):
            if att == last:
                tot["bad"] += 1
        tot["sent"] += sent_sum
    for att in sorted(per):
        a = per[att]
        print(f"T299F_AUDIT attempt={att} rounds={a['rounds']} sent={a['sent']} "
              f"{'last' if att == last else 'earlier'} {'ok' if a['bad'] == 0 or att != last else 'NOT_OK'}",
              flush=True)
    if per[last]["bad"]:
        raise SystemExit("T299F_AUDIT_NOT_OK")


def check():
    mine, refs = chunks()
    print(f"T299F_CHECK chunks needing a fill (both evals together): {remaining(mine, refs)}", flush=True)


def selftest():
    t279c.selftest_fill()                          # Task 279's own test of the stack and the fill commands
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        cmd = ["yane-vs-yane-ex", "--seed", "20843000", "--games", "100", "--isready-each-game", "1"]
        full = d / "t299_cf843_x_aoba20000_c00_seed20843000_n100.tsv"
        t279c.fake_tsv(full, 20843000, 100)
        # a complete chunk: stacked_scores is padded_scores
        assert np.array_equal(stacked_scores([(cmd, full)]), t246.padded_scores([(cmd, full)]))
        cmd2 = ["yane-vs-yane-ex", "--seed", "20843100", "--games", "100", "--isready-each-game", "1"]
        stop = d / "t299_cf843_x_aoba20000_c01_seed20843100_n100.tsv"
        t279c.fake_tsv(stop, 20843100, 100, stop_at=37)
        p = t246.padded_scores([(cmd2, stop)])
        assert len(p) == 50 and int(np.isnan(p).sum()) == 32           # 36 games kept = 18 pairs, 32 NaN
        try:
            stacked_scores([(cmd2, stop)])
            raise AssertionError("a stopped chunk without its fill passed")
        except SystemExit as e:
            assert "T299F_SHORT" in str(e)
        (fc, ft), = t279c.fills_needed([(cmd2, stop)])
        assert ft == t279c.fill_path(stop, 36) and t279c.arg(fc, "--seed") == 20843118 and t279c.arg(fc, "--games") == 64
        # the fill as the Xeon would leave it (played elsewhere, imported here)
        t279c.fake_tsv(ft, 20843100, 64, k0=36)
        s = stacked_scores([(cmd2, stop)])
        assert len(s) == 50 and not np.isnan(s).any()
        assert np.array_equal(s[:18], p[:18])                           # the chunk's own pairs are unchanged
        one = d / "t299_cf843_x_aoba20000_c02_seed20843100_n100.tsv"    # the same games in one go: the same scores
        t279c.fake_tsv(one, 20843100, 100)
        assert np.array_equal(s, stacked_scores([(cmd2, one)]))
        # sealed: this process's prints and a subprocess's output go to the file, none to the real stdout
        out = d / "sealed.txt"
        r, w = os.pipe()
        keep = os.dup(1)
        os.dup2(w, 1)
        try:
            with sealed(out):
                print("SECRET_NAME_A", flush=True)
                subprocess.run(["sh", "-c", "echo SECRET_NAME_B; echo SECRET_NAME_C >&2"], check=True)
            print("after", flush=True)
        finally:
            sys.stdout.flush()
            os.dup2(keep, 1)
            os.close(keep)
            os.close(w)
        shown = os.read(r, 1 << 16).decode()
        os.close(r)
        got = out.read_text(encoding="utf-8")
        assert "SECRET" not in shown and shown.strip() == "after" and all(f"SECRET_NAME_{x}" in got for x in "ABC")
        # a failure inside play_round is raised with its first word only (no eval name)
        import types
        fake_g = types.SimpleNamespace(t250=types.SimpleNamespace(
            PREFIX="", pre_import=lambda *a: (_ for _ in ()).throw(SystemExit("T250_XEON_JOB_LEFT task299_fin_x"))))
        real_g, real_nj, real_paths = t257.g, t299.no_job_left, std_frame.paths
        t257.g, t299.no_job_left = fake_g, lambda *a: None
        std_frame.paths = lambda: (d, d, d, d, d, {})
        sys.modules.setdefault("xeon_frame", types.SimpleNamespace())
        try:
            play_round([("task299_fin_x", [(fc, ft)])], 0)
            raise AssertionError("a failed round passed")
        except SystemExit as e:
            assert "T299F_XEON_FAILED round 0: SystemExit T250_XEON_JOB_LEFT" in str(e) and "fin_x" not in str(e)
        finally:
            t257.g, t299.no_job_left, std_frame.paths = real_g, real_nj, real_paths
        # enqueue: a failed record is moved aside and the job queued again; a good one is left
        qd = d / "work/queue/xeon"
        for x in ("pending", "running", "done"):
            (qd / x).mkdir(parents=True)
        (qd / "done" / JOBS["xeon"]).write_text("x", encoding="utf-8")
        (qd / "done" / f"{JOBS['xeon']}.rc").write_text("1 2026-11-26 x", encoding="utf-8")
        (qd / "done" / JOBS["decide"]).write_text("x", encoding="utf-8")
        (qd / "done" / f"{JOBS['decide']}.rc").write_text("0 2026-11-26 x", encoding="utf-8")
        std_frame.paths = lambda: (d, d, d, d, d, {})
        real_cc = globals()["code_clean"]
        globals()["code_clean"] = lambda: (["a.py"], "0" * 64)
        try:
            import io
            try:
                enqueue()                                                # no xeon_free.txt: stops before anything
                raise AssertionError("enqueue ran without the Xeon-free mark")
            except SystemExit as e:
                assert "T299F_ENQUEUE no" in str(e) and not (qd / "pending" / JOBS["xeon"]).exists()
            (d / XEON_FREE).parent.mkdir(parents=True, exist_ok=True)
            (d / XEON_FREE).write_text("test")
            try:
                enqueue()                                                # no monitor probe: stops too
                raise AssertionError("enqueue ran without the monitor probe")
            except SystemExit as e:
                assert "monitor-probe" in str(e)
            (d / MONITOR_OK).write_text("test")
            with contextlib.redirect_stdout(io.StringIO()):
                enqueue()
        finally:
            std_frame.paths = real_paths
            globals()["code_clean"] = real_cc
        assert json.loads((d / "work/task299/fill_code.json").read_text())["sha256"] == "0" * 64
        assert (qd / "pending" / JOBS["xeon"]).exists() and not (qd / "pending" / JOBS["decide"]).exists()
        assert len(list((qd / "done").glob(f"{JOBS['xeon']}*.void-*"))) == 2
        # the openings of both evals' stacks: the same passes, a changed opening in one fill stops
        same_stacked_openings([(cmd2, stop)], [(cmd2, one)])
        ft.write_text(ft.read_text(encoding="utf-8").replace("\top20\n", "\topX\n"), encoding="utf-8")
        try:
            same_stacked_openings([(cmd2, stop)], [(cmd2, one)])
            raise AssertionError("different openings passed")
        except SystemExit:
            pass
        # the patch reaches t299._decide (its padded_scores is the one it calls), and is undone after
        hit = []

        def probe(chunk_list):
            hit.append(len(chunk_list))
            raise SystemExit("probe")

        real_pairs, real_stacked = t299.check_pairs, stacked_scores
        t299.check_pairs = lambda: ([(cmd, full)], [(cmd, full)])
        globals()["stacked_scores"] = probe
        try:
            with_stacked(lambda: t299._decide(d, d))
            raise AssertionError("the patched _decide did not call stacked_scores")
        except SystemExit as e:
            assert str(e) == "probe" and hit == [1]
        finally:
            t299.check_pairs = real_pairs
            globals()["stacked_scores"] = real_stacked
        assert t246.padded_scores is not probe and t246.padded_scores is not stacked_scores
    # end to end: t299._decide through with_stacked writes t299's verdict on the stacked scores (fakes for the reads)
    import io
    import json as _json
    rng = np.random.default_rng(1)
    x = rng.choice([0.0, 0.5, 1.0], size=t299.N_PAIRS, p=[0.3, 0.2, 0.5])
    y = x.copy()
    y[::7] = 0.0
    saved = (t106.complete, t299.t260.same_openings, stacked_scores)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / t299.WORK).mkdir(parents=True)
        (td / t299.WORK / "exports.json").write_text("{}")
        try:
            t106.complete = lambda t: True
            t299.t260.same_openings = lambda m, r: None
            globals()["stacked_scores"] = lambda ch: x if t299.FIN in ch[0][1].name else y
            with contextlib.redirect_stdout(io.StringIO()):
                with_stacked(lambda: t299._decide(td, td))
            res = _json.loads((td / t299.RESULTS).read_text())
            assert (res["arm"], res["ref"], res["verdict"]) == (t299.FIN, t299.REF, "STRONGER")
            assert res["delta"] == t299.compare(x, y, t299.BOOT_SEED)["delta"]
            os.unlink(td / t299.RESULTS)
            real_paths, real_cp = std_frame.paths, t299.check_pairs
            pairs = t299.check_pairs()                                   # names only, no record is read
            std_frame.paths = lambda: (td, td, td, td, td, {})
            t299.check_pairs = lambda: pairs
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    with_stacked(t299.core.decide)                       # the queue job's entry: writes once
                assert (td / t299.RESULTS).exists() and not (td / t299.LOCK).exists()
                try:
                    with_stacked(t299.core.decide)                       # a second run stops on the results file
                    raise AssertionError("decide ran twice")
                except SystemExit as e:
                    assert "exists; decide runs once" in str(e)
            finally:
                std_frame.paths, t299.check_pairs = real_paths, real_cp
        finally:
            t106.complete, t299.t260.same_openings = saved[:2]
            globals()["stacked_scores"] = saved[2]
        assert t246.padded_scores is not saved[2]
    # xeon(): a fill that stops again leads to a second round; then XEON_DONE (fakes for the Xeon and the checks)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        c = ["yane-vs-yane-ex", "--seed", "20843100", "--games", "100", "--isready-each-game", "1"]
        st = td / "t299_cf843_x_aoba20000_c01_seed20843100_n100.tsv"
        t279c.fake_tsv(st, 20843100, 100, stop_at=37)
        cf = ["yane-vs-yane-ex", "--seed", "20843000", "--games", "100", "--isready-each-game", "1"]
        fu = td / "t299_cf843_y_aoba20000_c00_seed20843000_n100.tsv"
        t279c.fake_tsv(fu, 20843000, 100)
        rounds = []

        def fake_round(fills, r):
            rounds.append(r)
            for _, f in fills:
                for fc_, ft_ in f:
                    k0 = 2 * (t279c.arg(fc_, "--seed") - 20843100)
                    t279c.fake_tsv(ft_, 20843100, t279c.arg(fc_, "--games"), stop_at=21 if r == 0 else None, k0=k0)

        saved = {k: globals()[k] for k in ("code_clean", "chunks", "play_round")}
        saved_t = (t299.check_code, t257.check_frame_xeon, t299.check_evals, std_frame.paths)
        globals().update(code_clean=lambda: None, chunks=lambda: ([(c, st)], [(cf, fu)]), play_round=fake_round)
        t299.check_code, t257.check_frame_xeon, t299.check_evals = (lambda d, r: None), (lambda: None), (lambda d, need_fin: None)
        std_frame.paths = lambda: (td, td, td, td, td, {})              # the start mark goes to the temporary place
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                xeon()
            assert rounds == [0, 1] and "T299F_XEON_DONE" in buf.getvalue() and len(t279c.stack(c, st)) == 100
        finally:
            globals().update(saved)
            t299.check_code, t257.check_frame_xeon, t299.check_evals, std_frame.paths = saved_t
        assert list(td.glob("t299_fill_sealed_*_start.txt"))                # written there, not under the real logs
    assert first_word(KeyError("task299_fin_x")) == "?" and first_word(SystemExit("T250_XEON_JOB_LEFT x")) == \
        "T250_XEON_JOB_LEFT"
    # decide() (job 474) on the happy path: 473's rc 0, the stacks, the digests, t299's verdict written once
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / t299.WORK).mkdir(parents=True)
        (td / t299.WORK / "exports.json").write_text("{}")
        (td / "work/queue/xeon/done").mkdir(parents=True)
        (td / "work/queue/xeon/done" / f"{JOBS['xeon']}.rc").write_text("0 x")
        c = ["yane-vs-yane-ex", "--seed", "20843000", "--games", "100", "--isready-each-game", "1"]
        fa, fb = td / "t299_a_seed20843000_n100.tsv", td / "t299_b_seed20843000_n100.tsv"
        t279c.fake_tsv(fa, 20843000, 100)
        t279c.fake_tsv(fb, 20843000, 100)
        pairs = t299.check_pairs()
        keep = {k: globals()[k] for k in ("code_clean", "chunks", "stacked_scores")}
        keep_t = (t299.check_code, t299.check_pairs, t106.complete, t299.t260.same_openings, std_frame.paths)
        globals().update(code_clean=lambda: None, chunks=lambda: ([(c, fa)], [(c, fb)]),
                         stacked_scores=lambda ch: x if t299.FIN in ch[0][1].name else y)
        t299.check_code, t299.check_pairs = (lambda d_, r_: None), (lambda: pairs)
        t106.complete, t299.t260.same_openings = (lambda t: True), (lambda m, r: None)
        std_frame.paths = lambda: (td, td, td, td, td, {})
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                decide()
            out = buf.getvalue()
            assert out.count("T299F_FILL_DIGEST") == 2 and "T299F_DECIDE_DONE" in out and "T299_RESULT" in out
            assert _json.loads((td / t299.RESULTS).read_text())["verdict"] == "STRONGER"
        finally:
            globals().update(keep)
            t299.check_code, t299.check_pairs, t106.complete, t299.t260.same_openings, std_frame.paths = keep_t
    # first_word hides names; masked writes the full text to a sealed file and raises only a marker
    assert first_word(SystemExit("T279C: t299_cf843_task299_fin_x_c00.tsv has 3 games")) == "T279C:"
    assert first_word(SystemExit("task299_fin_x is short")) == "?"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        real_paths = std_frame.paths
        std_frame.paths = lambda: (td, td, td, td, td, {})
        try:
            try:
                masked("decide", lambda: (_ for _ in ()).throw(SystemExit("T282: task299_fin_x.tsv broken")))
                raise AssertionError("masked passed a stop")
            except SystemExit as e:
                assert str(e).startswith("T299F_FAILED decide: SystemExit T282:") and "fin_x" not in str(e)
            assert "task299_fin_x.tsv broken" in next(td.glob("t299_fill_sealed_*_err_decide.txt")).read_text()
            # decide stops before anything when job 473 has no rc 0
            (td / "work/queue/xeon/done").mkdir(parents=True)
            (td / "work/queue/xeon/done" / f"{JOBS['xeon']}.rc").write_text("1 x")
            real_cc, real_ck = globals()["code_clean"], t299.check_code
            globals()["code_clean"], t299.check_code = (lambda: None), (lambda d, r: None)
            try:
                decide()
                raise AssertionError("decide ran after a failed 473")
            except SystemExit as e:
                assert "T299F_XEON_NOT_OK" in str(e)
            finally:
                globals()["code_clean"], t299.check_code = real_cc, real_ck
            # audit: totals only; a good attempt passes, a bad one does not
            (td / "t299_fill_sealed_20261126-220000_start.txt").write_text("x")
            (td / "t299_fill_sealed_20261126-220000_r0.txt").write_text(
                "T299F_PLAN 2\n"
                "T250_PRE_IMPORT task299_fill0_ab: 0 finished chunks imported, 1 to play\n"
                "T250_REMOTE task299_fill0_ab: 1 chunks sent (HEAD h, parallel 4, run n)\n"
                "T250_REMOTE task299_fill0_ab: xargs rc=0 imported=1 missing=0\n"
                "T250_PRE_IMPORT task299_fill0_cd: 1 finished chunks imported, 0 to play\n"
                "T250_REMOTE task299_fill0_cd: nothing to play\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                audit()
            assert "sent=1" in buf.getvalue() and buf.getvalue().strip().endswith("ok") and "task" not in buf.getvalue()
            assert "pre" not in buf.getvalue() and "nothing" not in buf.getvalue()
            (td / "t299_fill_sealed_20261126-230000_start.txt").write_text("x")
            (td / "t299_fill_sealed_20261126-230000_r0.txt").write_text(
                "T299F_PLAN 1\n"
                "T250_PRE_IMPORT task299_fill0_ef: 0 finished chunks imported, 1 to play\n"
                "T250_REMOTE task299_fill0_ef: 1 chunks sent (HEAD h, parallel 4, run n)\n"
                "T250_REMOTE task299_fill0_ef: xargs rc=1 imported=0 missing=1\n")
            buf2 = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf2):
                    audit()
                raise AssertionError("a bad attempt passed the audit")
            except SystemExit as e:
                assert "T299F_AUDIT_NOT_OK" in str(e)
            assert buf2.getvalue().count("T299F_AUDIT attempt=") == 2       # one line per attempt
            # a doubled tag in the last attempt (the same run's lines twice) does not pass
            (td / "t299_fill_sealed_20261126-230000_r0.txt").write_text(
                "T299F_PLAN 1\n"
                "T250_PRE_IMPORT task299_fill0_gh: 0 finished chunks imported, 1 to play\n"
                "T250_REMOTE task299_fill0_gh: 1 chunks sent (HEAD h, parallel 4, run n)\n"
                "T250_REMOTE task299_fill0_gh: xargs rc=0 imported=1 missing=0\n" * 2)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    audit()
                raise AssertionError("a doubled tag passed the audit")
            except SystemExit as e:
                assert "T299F_AUDIT_NOT_OK" in str(e)
            for bad_text in ("", "T299F_PLAN 1\n",                     # empty, a plan and nothing else
                             "T299F_PLAN 1\nT250_REMOTE task299_fill0_ij: 1 chunks sent (x)\n"      # sent before
                             "T250_PRE_IMPORT task299_fill0_ij: 0 finished chunks imported, 1 to play\n"  # its import
                             "T250_REMOTE task299_fill0_ij: xargs rc=0 imported=1 missing=0\n",
                             "T299F_PLAN 2\nT250_PRE_IMPORT task299_fill0_kl: 0 finished chunks imported, 1 to play\n"
                             "T250_REMOTE task299_fill0_kl: 1 chunks sent (x)\n"                       # plan 2, did 1
                             "T250_REMOTE task299_fill0_kl: xargs rc=0 imported=1 missing=0\n"):
                (td / "t299_fill_sealed_20261126-230000_r0.txt").write_text(bad_text)
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        audit()
                    raise AssertionError(f"a bad round passed the audit: {bad_text!r}")
                except SystemExit as e:
                    assert "T299F_AUDIT_NOT_OK" in str(e)
            (td / "t299_fill_sealed_20261126-230000_r0.txt").unlink()         # the last attempt only imported
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                audit()
            assert "attempt=20261126-230000 rounds=0 sent=0 last ok" in buf3.getvalue()
            # (a) an earlier attempt that failed (xargs rc=1, a Traceback) and a clean last attempt: ok
            (td / "t299_fill_sealed_20261126-230000_r0.txt").write_text(
                "T299F_PLAN 1\nT250_PRE_IMPORT task299_fill0_mn: 0 finished chunks imported, 1 to play\n"
                "T250_REMOTE task299_fill0_mn: 1 chunks sent (x)\n"
                "T250_REMOTE task299_fill0_mn: xargs rc=1 imported=0 missing=1\nTraceback (most recent call last):\n")
            (td / "t299_fill_sealed_20261126-233000_start.txt").write_text("x")
            (td / "t299_fill_sealed_20261126-233000_r0.txt").write_text(
                "T299F_PLAN 1\nT250_PRE_IMPORT task299_fill0_op: 0 finished chunks imported, 1 to play\n"
                "T250_REMOTE task299_fill0_op: 1 chunks sent (x)\n"
                "T250_REMOTE task299_fill0_op: xargs rc=0 imported=1 missing=0\n")
            buf4 = io.StringIO()
            with contextlib.redirect_stdout(buf4):
                audit()
            assert "attempt=20261126-233000 rounds=1 sent=1 last ok" in buf4.getvalue()
            # (b) the last attempt only has its start file (everything imported before), the earlier one failed: ok
            (td / "t299_fill_sealed_20261126-233000_r0.txt").unlink()
            (td / "t299_fill_sealed_20261127-000000_start.txt").write_text("x")
            buf5 = io.StringIO()
            with contextlib.redirect_stdout(buf5):
                audit()
            assert "attempt=20261127-000000 rounds=0 sent=0 last ok" in buf5.getvalue()
            (td / MONITOR_OK).parent.mkdir(parents=True, exist_ok=True)
            (td / MONITOR_OK).write_text("test")
            # enqueue --stale: a record without rc is moved aside only when the machine booted after it
            (td / XEON_FREE).parent.mkdir(parents=True, exist_ok=True)
            (td / XEON_FREE).write_text("test")
            q2 = td / "work/queue/xeon"
            for x in ("pending", "running"):
                (q2 / x).mkdir(parents=True, exist_ok=True)
            run_rec = q2 / "running" / JOBS["xeon"]
            run_rec.write_text("x")
            (q2 / "done" / f"{JOBS['xeon']}.rc").unlink()
            real_cc2 = globals()["code_clean"]
            globals()["code_clean"] = lambda: (["a.py"], "0" * 64)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    enqueue(stale=False)
                assert run_rec.exists() and not (q2 / "pending" / JOBS["xeon"]).exists()
                assert not booted_after(run_rec)                         # moved here after the last boot
                real_ba = globals()["booted_after"]
                globals()["booted_after"] = lambda path: True            # as if this machine booted after it
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        enqueue(stale=True)
                finally:
                    globals()["booted_after"] = real_ba
                assert not run_rec.exists() and (q2 / "pending" / JOBS["xeon"]).exists()
            finally:
                globals()["code_clean"] = real_cc2
        finally:
            std_frame.paths = real_paths
    rt = "x\ny\ngame\tcand_color\topening_seed\tresult\telapsed_ms\tcand_avg_ms\tcand_avg_nodes\n" \
         "1\tblack\t5\twin\t10.5\t2.0\t900\n2\twhite\t5\tloss\t11.0\t3.0\t901\ngames_played=2 elapsed_ms=1\n"
    assert time_free(rt) == [["game", "cand_color", "opening_seed", "result", "cand_avg_nodes"],
                             ["1", "black", "5", "win", "900"], ["2", "white", "5", "loss", "901"]]
    assert t299.RESULTS == "task299_results.json" and t299.core._decide is t299._decide
    assert JOBS == {"xeon": "473_t299_fill.sh", "decide": "474_t299_fill_decide.sh"}
    print("T299F_SELFTEST ok", flush=True)


def keep_sealed(what, e):
    """The full traceback of e into this attempt's sealed file `what`; a failure to write is ignored (and its own
    exception does not chain e's text into the queue log)."""
    import traceback
    try:
        with open(sealed_path(what), "a", encoding="utf-8") as fh:
            fh.write("".join(traceback.format_exception(e)))
    except Exception:                              # noqa: BLE001
        pass


def masked(cmd, fn):
    """The queue jobs: any stop or error is written in full to a sealed file of this attempt and raised with its
    first word only (a stop inside chunks, stack, check_evals or core.decide can name an eval or a record)."""
    try:
        fn()
    except BaseException as e:                     # noqa: BLE001
        if isinstance(e, SystemExit) and e.code in (0, None):
            raise
        keep_sealed(f"err_{cmd}", e)
        msg = str(e)
        if msg.startswith(("T299F_XEON_FAILED", "T299F_SHORT", "T299F_XEON_NOT_OK", "T299F_MISSING")) and \
                first_word(e) != "?" and "task" not in msg and ".tsv" not in msg:
            raise SystemExit(msg) from None
        raise SystemExit(f"T299F_FAILED {cmd}: {type(e).__name__} {first_word(e)} (details in the sealed file, "
                         f"opened only after the verdict)") from None


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("xeon", "decide"):
        return masked(cmd, xeon if cmd == "xeon" else decide)
    if cmd == "check":
        check()
    elif cmd == "replay":
        replay()
    elif cmd == "xeon":
        xeon()
    elif cmd == "decide":
        decide()
    elif cmd == "enqueue":
        enqueue(stale="--stale" in sys.argv)
    elif cmd == "audit":
        audit()
    elif cmd == "monitor-probe":
        monitor_probe()
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:                        # a stop raised inside t299's private core copy says "T282"
        if isinstance(e.code, str):
            raise SystemExit(e.code.replace("T282", "T299")) from None
        raise
