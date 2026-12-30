"""Put DL Suisho 15b's value on binbo's training positions, part by part, resumable
(reports/relabel_dl15b.md).

A copy of the tool that was run (the same code; only the comments and this text differ, so the code sha256 this copy
records is not the one in the reports of the finished runs, and it does not resume them).

Why: a teacher for tournament evals with a clean basis: the positions are the public Suisho5 data (MIT; binbo's
current training rows: duplicates merged, |score| > 3000 dropped, work/task294/thin-both/full_thin.bin), the values
are DL Suisho 15b's model (no written licence; docs/USED_COMPONENTS.md says what its use rests on; the model is not
redistributed). It also gives the first measurement of "only the teacher changed". The first step is the first
1,000,000,000 rows of that file.

What a row becomes: the same 40-byte PackedSfenValue with only `score` replaced by round(600 * z) clamped to
[-32000, 32000], where z is the value head's pre-sigmoid output (logit) for the side to move. 600 is the scale the
public DL-labelled data uses (11/26: public score = 600 x logit(p), fitted 599.06, corr 0.99997 over 512 rows).
Taking the logit before the sigmoid keeps half precision from saturating near p = 0 or 1.
The policy head runs too: each part also gets part_KKKK.pol, one 32-byte row
per position in the same order: 8 little-endian uint16 cshogi move16 values, then 8 uint16 probabilities
round(p x 65535), p being the softmax over the position's legal moves only (dlshogi's way), best first; positions
with fewer than 8 legal moves are padded with move 0, prob 0. The value output (.bin) is the same with or without it.

Resumable: the work is cut into parts of PART rows ([k*PART, (k+1)*PART) of the source).
A part is written to part_KKKK.bin.tmp and part_KKKK.pol.tmp, fsynced, hashed, renamed, and only then gets its
part_KKKK.json (rows, both sha256, source range, the source file's size/mtime, the model's sha256, this code's sha256, the
settings). A rerun of the same command skips every part whose .bin matches its .json, deletes stray .tmp files, and
refuses to go on (RELABEL_SETTINGS_CHANGED) if the model, the code, the source or the settings differ from the run
record (run.json, written once). A file STOP in the output directory makes it stop after the part it is writing.
Each part also scores CHECK rows of the public DL-labelled data (a fixed sample) and records the mean |difference|
with the public scores (the value check, every part). Deterministic: cudnn.deterministic, no benchmark, fixed batch
cuts from the part's start, so a part written twice is the same bytes (selftest and `resume-test`).

    $VENV_PY -I experiments/teacher_dl/dl15b/relabel_dl15b.py run --out DIR [--rows 1000000000]
    $VENV_PY -I experiments/teacher_dl/dl15b/relabel_dl15b.py resume-test --out DIR     2 small parts, stop, resume, compare
    $VENV_PY -I experiments/teacher_dl/dl15b/relabel_dl15b.py status --out DIR
    $VENV_PY -I experiments/teacher_dl/dl15b/relabel_dl15b.py selftest
No download, no install (onnxruntime is not here; the ONNX graph runs in torch, as dl15b_speed.py).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dl15b_speed as sp  # noqa: E402  (the ONNX-in-torch runner and the paths; measured 11/26)

DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
SRC = DATA / "work/task294/thin-both/full_thin.bin"
MODEL = Path(sp.MODEL)
PUBLIC = Path(sp.PSV)                       # public DL-labelled rows (dlsuisho_unique_001.bin), the value check
PART = 5_000_000
START = 0                                   # the first source row (parts are [START + k*PART, ...) up to --rows)
BATCH = 256
CHECK = 512
CHECK_START = 200_000_000                   # the public sample: rows [CHECK_START, CHECK_START + CHECK)
SCALE = 600.0
REC = 40
AHEAD = 64                                  # feature batches computed ahead of the GPU (64 x 256 rows, ~0.6 GB)
WAIT = 600                                  # seconds to wait for one batch's features before giving up


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def code_sha():
    h = hashlib.sha256()
    for p in (Path(__file__).resolve(), HERE / "dl15b_speed.py"):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


class ValueNet(sp.OnnxNet):
    """The ONNX graph pruned to what the value head's pre-sigmoid output needs (and, with policy=True, the policy
    output too); forward returns that logit (and the policy logits)."""

    def __init__(self, path, policy=False):
        super().__init__(path)
        out_v = next(o for o in self.outs if "value" in o)
        out_p = next(o for o in self.outs if "policy" in o)
        last = next(n for n in self.nodes if n[2][0] == out_v)
        assert last[0] == "Sigmoid", last[0]
        self.target = last[1][0]
        self.policy = policy
        self.pol_name = out_p
        need, keep = {self.target, *([out_p] if policy else [])}, []
        for node in reversed(self.nodes):
            if node[2][0] in need:
                keep.append(node)
                need.update(x for x in node[1] if x)
        keep.reverse()
        self.nodes = keep
        last_use = {}
        for i, (_, ins, _, _) in enumerate(self.nodes):
            for n in ins:
                last_use[n] = i
        self.outs = [self.target, *([out_p] if policy else [])]
        self.free = [[n for n in ins if last_use.get(n) == i and n not in self.outs] for i, (_, ins, _, _) in
                     enumerate(self.nodes)]

    def forward(self, x1, x2):
        r = super().forward(x1, x2)
        return (r[0].reshape(-1), r[1]) if self.policy else r[0].reshape(-1)


def feats(rows, legal=False):
    """dlshogi input features of PSV rows as uint8 (0/1); with legal=True also each row's legal moves as policy
    labels (int16, -1 padded) and as move16 (uint16), one row of the batch per position."""
    import cshogi
    import cshogi.dlshogi as dl
    n = len(rows)
    f1 = np.zeros((n, dl.FEATURES1_NUM, 9, 9), dtype=np.float32)
    f2 = np.zeros((n, dl.FEATURES2_NUM, 9, 9), dtype=np.float32)
    b = cshogi.Board()
    labs, m16s = [], []
    for i in range(n):
        b.set_psfen(rows["sfen"][i])
        dl.make_input_features(b, f1[i], f2[i])
        if legal:
            ms = list(b.legal_moves)
            labs.append([dl.make_move_label(m, b.turn) for m in ms])
            m16s.append([cshogi.move16(m) for m in ms])
    if not legal:
        return f1.astype(np.uint8), f2.astype(np.uint8)
    width = max(1, max(len(x) for x in labs))
    lab = np.full((n, width), -1, dtype=np.int16)
    m16 = np.zeros((n, width), dtype=np.uint16)
    for i, (a, c) in enumerate(zip(labs, m16s)):
        lab[i, :len(a)] = a
        m16[i, :len(c)] = c
    return f1.astype(np.uint8), f2.astype(np.uint8), lab, m16


def _feat_job(args):
    path, lo, hi, legal = args
    import cshogi
    mm = np.memmap(path, dtype=cshogi.PackedSfenValue, mode="r")
    return feats(np.array(mm[lo:hi]), legal)


TOP = 8
POL_DTYPE = np.dtype([("move", "<u2", (TOP,)), ("prob", "<u2", (TOP,))])   # 32 bytes a row


def top_moves(pol, lab, m16, torch):
    """The policy's top TOP legal moves of each row: softmax over the row's legal moves only (dlshogi's way), in
    float32; probabilities as round(p x 65535). Rows with fewer legal moves are padded with move 0, prob 0."""
    labt = torch.from_numpy(lab.astype(np.int64)).to(pol.device)
    mask = labt >= 0
    g = pol.float().gather(1, labt.clamp(min=0))
    if not bool(torch.isfinite(g[mask]).all()):          # Codex 4th round: never store probabilities of a NaN/Inf
        raise SystemExit("RELABEL_BAD_MOVES non-finite policy logits on legal moves; the part is not written")
    g = g.masked_fill(~mask, float("-inf"))
    p = torch.softmax(g, dim=1)
    p = torch.nan_to_num(p, nan=0.0)                      # a row with no legal move (none in the data): all 0
    k = min(TOP, p.shape[1])
    val, idx = torch.topk(p, k, dim=1)
    val, idx = val.cpu().numpy(), idx.cpu().numpy()
    out = np.zeros(len(lab), dtype=POL_DTYPE)
    rows = np.arange(len(lab))[:, None]
    legal = lab[rows, idx] >= 0
    out["move"][:, :k] = np.where(legal, m16[rows, idx], 0)
    out["prob"][:, :k] = np.where(legal, np.rint(val * 65535), 0).astype(np.uint16)
    return out


class Labeler:
    def __init__(self, device="cuda", workers=4, policy=True):
        import torch
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_num_threads(1)
        self.torch = torch
        self.dev = torch.device(device)
        self.half = self.dev.type == "cuda"
        self.policy = policy
        net = ValueNet(str(MODEL), policy=policy).to(self.dev).eval()
        self.net = net.half() if self.half else net
        self.pool = get_context("spawn").Pool(workers) if workers > 1 else None

    def logits(self, path, lo, hi, moves=False):
        """The value logits of rows [lo, hi) of `path`, in BATCH cuts from lo (fixed cuts: the same bytes again);
        with moves=True also the policy's top legal moves (POL_DTYPE rows), as a pair."""
        torch = self.torch
        moves = moves and self.policy
        jobs = [(str(path), a, min(a + BATCH, hi), moves) for a in range(lo, hi, BATCH)]
        out, pols = [], []
        dt = torch.float16 if self.half else torch.float32

        def batches():
            """In order, with at most AHEAD batches computed ahead (gpt-6.2-sol, 1st round: an unbounded imap could
            hold a whole part's features, ~48 GB); a worker that dies or hangs raises after WAIT seconds."""
            if not self.pool:
                yield from map(_feat_job, jobs)
                return
            from collections import deque
            q = deque()
            nxt = 0
            while nxt < len(jobs) and len(q) < AHEAD:
                q.append(self.pool.apply_async(_feat_job, (jobs[nxt],)))
                nxt += 1
            while q:
                r = q.popleft().get(timeout=WAIT)
                if nxt < len(jobs):
                    q.append(self.pool.apply_async(_feat_job, (jobs[nxt],)))
                    nxt += 1
                yield r
        with torch.inference_mode():
            for job in batches():
                x1 = torch.from_numpy(job[0]).to(self.dev).to(dt)
                x2 = torch.from_numpy(job[1]).to(self.dev).to(dt)
                r = self.net(x1, x2)
                z = r[0] if self.policy else r
                out.append(z.float().cpu().numpy())
                if moves:
                    pols.append(top_moves(r[1], job[2], job[3], torch))
        z = np.concatenate(out) if out else np.zeros(0, np.float32)
        if moves:
            return z, (np.concatenate(pols) if pols else np.zeros(0, POL_DTYPE))
        return z

    def close(self, failed=False):
        if self.pool:
            if failed:
                self.pool.terminate()               # a dead or hung worker: do not wait for it (2nd round)
            else:
                self.pool.close()
            self.pool.join()


def to_score(z):
    return np.clip(np.rint(SCALE * z.astype(np.float64)), -32000, 32000).astype(np.int16)


def _dist_version(name):
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "?"


def env_info():
    """The inference environment (gpt-6.2-sol, 1st round): a resume must run the same software on the same GPU."""
    import torch
    import cshogi
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=gpu,
                cshogi=_dist_version("cshogi"), numpy=np.__version__, python=sys.version.split()[0])


def settings(rows):
    st = SRC.stat()
    rec = SRC.parent / "full.json"                  # make_full.py's record of the source (its sha256, checked there)
    return dict(src=str(SRC), src_size=st.st_size, src_mtime=int(st.st_mtime),
                src_record_sha256=json.loads(rec.read_text())["sha256"] if rec.exists() else None,
                env=env_info(), model_sha256=sha256_file(MODEL),
                code_sha256=code_sha(), start=START, part=PART, batch=BATCH, scale=SCALE, rows=rows, check=CHECK,
                check_start=CHECK_START, public=str(PUBLIC), half=True, top_moves=TOP, pol_bytes=POL_DTYPE.itemsize)


def part_ok(out, k, rows_total=None, fp=None):
    """The part's .bin matches its .json, and the .json is this part's (number, source range, the run's settings
    fingerprint). An unreadable or incomplete record counts as not done (the part is written again)."""
    b, j, pl = out / f"part_{k:04d}.bin", out / f"part_{k:04d}.json", out / f"part_{k:04d}.pol"
    if not (b.exists() and j.exists()):
        return False
    try:
        rec = json.loads(j.read_text())
        lo = START + k * PART
        hi = lo + PART if rows_total is None else min(lo + PART, rows_total)
        return (rec["part"] == k and rec["src_lo"] == lo and rec["src_hi"] == hi and rec["rows"] == hi - lo
                and (fp is None or rec.get("settings_fp") == fp)
                and b.stat().st_size == rec["rows"] * REC and sha256_file(b) == rec["sha256"]
                and pl.exists() and pl.stat().st_size == rec["rows"] * POL_DTYPE.itemsize
                and sha256_file(pl) == rec["pol_sha256"])
    except (ValueError, KeyError, TypeError, OSError):
        return False


def write_part(lab, out, k, rows_total, src=None, fp=None):
    import cshogi
    src = src or SRC
    lo, hi = START + k * PART, min(START + (k + 1) * PART, rows_total)
    mm = np.memmap(src, dtype=cshogi.PackedSfenValue, mode="r")
    rows = np.array(mm[lo:hi])
    t0 = time.time()
    z, pol = lab.logits(src, lo, hi, moves=True)
    if len(pol) != hi - lo:
        raise SystemExit(f"RELABEL_BAD_MOVES part {k}: {len(pol)} move rows (expected {hi - lo})")
    if len(z) != hi - lo or not np.all(np.isfinite(z)):
        raise SystemExit(f"RELABEL_BAD_VALUES part {k}: {int((~np.isfinite(z)).sum())} non-finite of {len(z)} "
                         f"(expected {hi - lo}); the part is not written")
    rows["score"] = to_score(z)
    pub = np.array(np.memmap(PUBLIC, dtype=cshogi.PackedSfenValue, mode="r")[CHECK_START:CHECK_START + CHECK])
    ps = to_score(lab.logits(PUBLIC, CHECK_START, CHECK_START + CHECK)).astype(np.int64)
    keep = np.abs(pub["score"].astype(np.int64)) < 3000
    mae = float(np.mean(np.abs(ps[keep] - pub["score"].astype(np.int64)[keep])))
    tmp = out / f"part_{k:04d}.bin.tmp"
    with open(tmp, "wb") as f:
        f.write(rows.tobytes())
        f.flush()
        os.fsync(f.fileno())
    h = sha256_file(tmp)
    ptmp = out / f"part_{k:04d}.pol.tmp"
    with open(ptmp, "wb") as f:
        f.write(pol.tobytes())
        f.flush()
        os.fsync(f.fileno())
    ph = sha256_file(ptmp)
    os.replace(tmp, out / f"part_{k:04d}.bin")
    os.replace(ptmp, out / f"part_{k:04d}.pol")
    rec = dict(part=k, src_lo=lo, src_hi=hi, rows=hi - lo, sha256=h, pol_sha256=ph, settings_fp=fp, check_mae=mae, check_rows=int(keep.sum()),
               secs=round(time.time() - t0, 1), at=time.strftime("%F %T"))
    jt = out / f"part_{k:04d}.json.tmp"
    with open(jt, "w") as f:
        f.write(json.dumps(rec))
        f.flush()
        os.fsync(f.fileno())
    os.replace(jt, out / f"part_{k:04d}.json")
    return rec


def run(out, rows, device="cuda", workers=4, max_parts=None, stop_after=None):
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / "lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second start on the same directory stops here
    except BlockingIOError:
        raise SystemExit("RELABEL_RUNNING another run holds this directory") from None
    if (out / "STOP").exists():   # a start is meant to run: a STOP left from the last stop goes (first thing, so a
        (out / "STOP").unlink()   # STOP placed while this start loads the model still stops it)
        print("RELABEL_STOP_CLEARED the STOP file of the last stop was removed at this start", flush=True)
    st = settings(rows)
    fp = hashlib.sha256(json.dumps(st, sort_keys=True).encode()).hexdigest()[:16]
    runj = out / "run.json"
    if runj.exists():
        try:
            first = json.loads(runj.read_text())
        except ValueError:
            raise SystemExit("RELABEL_RUN_RECORD_BROKEN run.json cannot be read; not resumed (ask)") from None
        if {k: v for k, v in first.items() if k not in ("at", "fp")} != st:
            diff = sorted(k for k in st if first.get(k) != st[k])
            raise SystemExit(f"RELABEL_SETTINGS_CHANGED {diff}; not resumed")
        print(f"RELABEL_RESUME first start {first['at']} settings {fp}", flush=True)
    else:
        tmp = out / "run.json.tmp"
        with open(tmp, "w") as f:
            f.write(json.dumps(dict(st, fp=fp, at=time.strftime("%F %T"))))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, runj)
        dfd = os.open(out, os.O_RDONLY)               # the rename itself survives a power cut
        os.fsync(dfd)
        os.close(dfd)
        print(f"RELABEL_FIRST settings {fp}", flush=True)
    for t in out.glob("*.tmp"):
        t.unlink()
    nparts = (rows - START + PART - 1) // PART
    done = [k for k in range(nparts) if part_ok(out, k, rows, fp)]
    print(f"RELABEL_START {len(done)} of {nparts} parts done {time.strftime('%F %T')}", flush=True)
    lab = Labeler(device, workers)
    wrote = 0
    failed = False
    try:
        for k in range(nparts):
            if k in done:
                continue
            if (out / "STOP").exists():
                print(f"RELABEL_STOPPED at the STOP file, before part {k} {time.strftime('%F %T')}", flush=True)
                return
            r = write_part(lab, out, k, rows, fp=fp)
            wrote += 1
            print(f"RELABEL_PART {k} rows={r['rows']} secs={r['secs']} check_mae={r['check_mae']:.2f} "
                  f"{time.strftime('%F %T')}", flush=True)
            if (max_parts and wrote >= max_parts) or (stop_after is not None and k >= stop_after):
                print(f"RELABEL_PAUSE after part {k}", flush=True)
                return
    except BaseException:
        failed = True
        raise
    finally:
        lab.close(failed=failed)                    # also on a STOP or a pause (a return inside the try)
    print(f"RELABEL_DONE {nparts} parts {time.strftime('%F %T')}", flush=True)


def status(out):
    rec = [json.loads(p.read_text()) for p in sorted(out.glob("part_*.json"))]
    if not rec:
        print("RELABEL_STATUS 0 parts")
        return
    print(f"RELABEL_STATUS {len(rec)} parts, rows={sum(r['rows'] for r in rec)}, check_mae max="
          f"{max(r['check_mae'] for r in rec):.2f}, secs/part median={sorted(r['secs'] for r in rec)[len(rec) // 2]}")


def resume_test(out):
    """Two small parts written straight through, then the same two with a stop after the first and a resume
    (and a stray .tmp), into two directories: the parts must be the same bytes."""
    global PART
    PART = 20_000
    a, b = out / "straight", out / "resumed"
    for d in (a, b):
        if d.exists():
            raise SystemExit(f"{d} exists; give an empty --out")
    run(a, 2 * PART)
    run(b, 2 * PART, stop_after=0)
    (b / "part_0001.bin.tmp").write_bytes(b"half written")
    (b / "part_0001.pol.tmp").write_bytes(b"half written")
    (b / "STOP").write_text("")                     # left from the stop: the next start clears it
    import subprocess
    r = subprocess.run([sys.executable, "-I", __file__, "run", "--out", str(b), "--rows", str(2 * PART),
                        "--part", str(PART)], capture_output=True, text=True)
    print(r.stdout, end="", flush=True)
    assert r.returncode == 0 and "RELABEL_STOP_CLEARED" in r.stdout and "RELABEL_RESUME" in r.stdout, r.stderr[-500:]
    same = all(sha256_file(a / f"part_{k:04d}.{x}") == sha256_file(b / f"part_{k:04d}.{x}")
               for k in range(2) for x in ("bin", "pol"))
    print(f"RELABEL_RESUME_TEST {'same bytes' if same else 'DIFFERENT'}", flush=True)
    if not same:
        raise SystemExit("RELABEL_RESUME_TEST_FAILED")


def selftest():
    import tempfile
    assert to_score(np.array([0.0, 1.0, -1.0, 100.0, -100.0])).tolist() == [0, 600, -600, 32000, -32000]
    net = ValueNet(str(MODEL))
    full = sp.OnnxNet(str(MODEL))
    assert len(net.nodes) < len(full.nodes) and net.outs == [net.target]
    import torch
    import cshogi
    rows = np.array(np.memmap(PUBLIC, dtype=cshogi.PackedSfenValue, mode="r")[CHECK_START:CHECK_START + 64])
    f1, f2 = feats(rows)
    with torch.inference_mode():
        z = net(torch.from_numpy(f1).float(), torch.from_numpy(f2).float()).numpy()
        _, v = full(torch.from_numpy(f1).float(), torch.from_numpy(f2).float())
    p = 1 / (1 + np.exp(-z.astype(np.float64)))
    assert np.max(np.abs(p - v.numpy().reshape(-1))) < 1e-5            # the pruned graph's logit is the value's
    keep = np.abs(rows["score"].astype(np.int64)) < 3000
    assert np.mean(np.abs(to_score(z).astype(np.int64)[keep] - rows["score"].astype(np.int64)[keep])) < 20
    # the policy-and-value net: the same value logits, and the top moves are legal, sorted, at most 8 nonzero
    both = ValueNet(str(MODEL), policy=True)
    g1, g2, lab, m16 = feats(rows, legal=True)
    with torch.inference_mode():
        zb, pl = both(torch.from_numpy(g1).float(), torch.from_numpy(g2).float())
        tm = top_moves(pl, lab, m16, torch)
    assert np.array_equal(zb.numpy(), z) and tm.dtype.itemsize == 32
    b = cshogi.Board()
    for i in range(len(rows)):
        b.set_psfen(rows["sfen"][i])
        legal16 = {cshogi.move16(m) for m in b.legal_moves}
        ms, ps = tm["move"][i], tm["prob"][i].astype(int)
        nz = ps > 0
        assert all(int(m) in legal16 for m in ms[nz]) and list(ps) == sorted(ps, reverse=True)
        assert len(set(ms[nz].tolist())) == int(nz.sum()) and 0 < ps.sum() <= 65535 + TOP
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "part_0000.bin").write_bytes(b"x" * REC)
        (d / "part_0000.pol").write_bytes(b"p" * POL_DTYPE.itemsize)
        rec = dict(part=0, src_lo=0, src_hi=1, rows=1, sha256=sha256_file(d / "part_0000.bin"), settings_fp="f",
                   pol_sha256=sha256_file(d / "part_0000.pol"))
        (d / "part_0000.json").write_text(json.dumps(rec))
        assert part_ok(d, 0, 1, "f")
        assert not part_ok(d, 0, 1, "g")                              # another run's settings
        (d / "part_0000.json").write_text(json.dumps(dict(rec, part=1)))
        assert not part_ok(d, 0, 1, "f")                              # another part's record
        (d / "part_0000.json").write_text('{"rows": 1')
        assert not part_ok(d, 0, 1, "f")                              # a broken record: written again
        (d / "part_0000.json").write_text(json.dumps(rec))
        (d / "part_0000.pol").write_bytes(b"q" * POL_DTYPE.itemsize)
        assert not part_ok(d, 0, 1, "f")                              # a changed move file
        (d / "part_0000.pol").write_bytes(b"p" * POL_DTYPE.itemsize)
        assert part_ok(d, 0, 1, "f")
        (d / "part_0000.bin").write_bytes(b"y" * REC)
        assert not part_ok(d, 0, 1, "f")
        # a part whose values are not finite is not written
        global PART
        keep_part, PART = PART, 4

        class Bad:
            def logits(self, path, lo, hi, moves=False):
                z = np.array([0.0, np.nan, np.inf, 1.0][: hi - lo], dtype=np.float32)
                return (z, np.zeros(hi - lo, POL_DTYPE)) if moves else z
        try:
            write_part(Bad(), d, 0, 4, src=PUBLIC)
            raise AssertionError("non-finite values were written")
        except SystemExit as e:
            assert "RELABEL_BAD_VALUES part 0: 2 non-finite" in str(e) and not (d / "part_0000.bin.tmp").exists()
        finally:
            PART = keep_part
    print("RELABEL_SELFTEST ok", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "resume-test", "status", "selftest"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rows", type=int, default=1_000_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--start", type=int, default=0, help="the first source row (a multiple of the part size)")
    ap.add_argument("--part", type=int, default=PART, help="rows a part (tests only; the run uses 5,000,000)")
    a = ap.parse_args()
    globals()["PART"] = a.part
    globals()["START"] = a.start
    if a.start % PART or not 0 <= a.start < a.rows:
        raise SystemExit("--start must be a multiple of the part size and below --rows")
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "status":
        status(a.out)
    elif a.cmd == "resume-test":
        resume_test(a.out)
    else:
        if a.rows > 3_197_210_834:
            raise SystemExit("more rows than the source has")
        run(a.out, a.rows, workers=a.workers)


if __name__ == "__main__":
    main()
