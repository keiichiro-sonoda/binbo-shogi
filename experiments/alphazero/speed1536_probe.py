#!/usr/bin/env python3
"""Trainer speed at the adopted shape SFNN 1536 (reports/trainer_speed_1536.md). Measurement only: nothing here
changes the trainer, and no weights it writes are used for anything.

Runs the real trainer (trainer.train_nnue.main) with Task 313's base command (t313_sfnn_full.base_args: the adopted
base recipe + --halfka-hm --sfnn --feature-dim 1536, the fast path --fused-ft --checkpoint-on-timer --chunk-ahead, the
same 200 ranges of work/task313/data/dk_full.bin in the same order, the same seed and LR plan) into a scratch output
directory, with LazyFTAdam.step wrapped (after the original step) to:
  - time a window of updates inside chunk 2 with torch.cuda.synchronize at both ends (no chunk switch inside),
  - run torch.profiler over a short window in chunk 1 and save the kernel table,
  - count the touched FT rows per update (the fused stash's row count) every 50 updates in chunk 3,
  - record the FT Adam moments' distribution (and, with --ft-state-half, the stored float16 values at the limit),
  - touch the trainer's --stop-file after `--chunks` chunks, so the trainer saves and stops by itself.
Options: --batch (the trainer's --batch), --half (adds --ft-state-half). Output: work/trainer_speed_1536/<name>.*
Task 324 (reports/task324_half_state1536.md, stage (a)): --stats-every N also records the moments every N updates
(outside the timing and profile windows), with the counts each candidate float16 scale would clip or flush
(`cand`), and --half-m-scale-log2 replaces the m scale as --half-v-scale-log2 does v's (diagnostic, this process only).

    source scripts/env.sh; taskset -c 12-15 "$VENV_PY" -B experiments/alphazero/speed1536_probe.py --name base
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "alphazero"))

import torch  # noqa: E402



def process_age() -> float:
    """12/14 (reports/psv_block_stamp.md, review r2): seconds since this process was exec'd (from /proc, so the
    interpreter start and the imports are inside), not since a line of this file ran."""
    start = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])   # field 22: starttime (ticks)
    return float(Path("/proc/uptime").read_text().split()[0]) - start / os.sysconf("SC_CLK_TCK")


def drop_cache(targs: list[str]) -> None:
    """12/14 (review r2): every arm starts with the data and validation files out of the page cache, so no arm
    reads what the arm before it left there (POSIX_FADV_DONTNEED; clean pages, no privilege needed)."""
    files = {s.rsplit(":", 2)[0] for s in targs[targs.index("--psv-chunks") + 1].split(",")}
    files.add(targs[targs.index("--val-psv") + 1].rsplit(":", 2)[0])
    for f in sorted(files):
        fd = os.open(f, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        print(f"PSVBLOCKS_CACHE_DROPPED {f}", flush=True)

DATA = Path(os.path.expanduser(os.environ.get("DATA_ROOT", "~/binbo-shogi-data")))
OUT = Path(os.environ.get("SPEED1536_OUT", str(DATA / "work" / "trainer_speed_1536")))   # the tail runs: .../tail
HIST = DATA / "models" / "task313_base_dk15b-full-sfnn1536-e8" / "history.json"
V_CANDS = range(33, 40)   # Task 324: candidate log2 scales of v (the trainer's is 39) and of m (28)
M_CANDS = range(25, 29)
CHUNK_ROWS = 15987500
REFUSED = 3          # exit code when runs/<name> exists: speed1536_run.sh then leaves that directory alone


def trainer_args(name: str, batch: int, half: bool, stop: Path) -> list[str]:
    import t313_sfnn_full as t313
    a = [str(x) for x in t313.base_args(DATA, REPO, [("X", 100, None)])]
    a[a.index("--psv-chunks") + 1] = json.loads(HIST.read_text())["run_identity"]["psv_chunks"]
    a[a.index("--stop-file") + 1] = str(stop)
    assert a.count("--batch") == 1
    a[a.index("--batch") + 1] = str(batch)
    if half:
        a.append("--ft-state-half")
    return ["--out", str(OUT / "runs" / name), *a]


def moment_stats(state: dict) -> dict:
    """The FT rows' m and v (nonzero entries), in real units, and the share at or near the float16 slot's limit
    (the scales in force: trainer/ft_fused.py's, or --half-v-scale-log2's)."""
    from trainer import ft_fused
    out = {}
    half = state["exp_avg"].dtype == torch.float16
    ms, vs = ft_fused.HALF_M_SCALE, ft_fused.HALF_V_SCALE
    for key, scale, lim in (("exp_avg", ms, 65504.0 / ms), ("exp_avg_sq", vs, 65504.0 / vs)):
        t = state[key]
        stored = t.abs()
        nz = stored[stored != 0]
        real = nz.float() / scale if half else nz.float()
        n = real.numel()
        g = torch.Generator(device=real.device).manual_seed(1)
        sample = real[torch.randint(0, n, (min(n, 4_000_000),), device=real.device, generator=g)] if n else real
        qs = (0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999)
        q = torch.quantile(sample, torch.tensor(qs, device=real.device)).tolist() if n else [0.0] * len(qs)
        d = {"nonzero": n, "total": t.numel(), "max": real.max().item() if n else 0.0,
             **{f"q{p}": v for p, v in zip(qs, q)},
             "over_limit": int((real >= lim).sum().item()), "over_half_limit": int((real >= lim / 2).sum().item()),
             "over_quarter_limit": int((real >= lim / 4).sum().item()), "limit": lim}
        # Task 324: at each candidate scale 2**c, the entries that would be clipped at the float16 maximum (`over`),
        # and for v the ones in the subnormal range whose sqrt still is at least 1e-9 (a tenth of Adam's eps:
        # `sub_matter`) and the ones under the smallest subnormal (`under_min_sub`: stochastically 0 or that value)
        cands = {}
        for c in (V_CANDS if key == "exp_avg_sq" else M_CANDS):
            sc = float(2 ** c)
            e = {"over": int((real >= 65504.0 / sc).sum().item())}
            if key == "exp_avg_sq":
                e["sub_matter"] = int(((real >= 1e-18) & (real < 2.0 ** -14 / sc)).sum().item())
                e["under_min_sub"] = int((real < 2.0 ** -24 / sc).sum().item())
            cands[str(c)] = e
        d["cand"] = cands
        if half:
            d["stored_at_65504"] = int((stored == 65504).sum().item())
        out[key] = d
    if half:   # v stored as 0 where m is not: v underflowed (below ~1e-19 in real units: no effect on the update)
        out["v_zero_m_nonzero"] = int(((state["exp_avg_sq"] == 0) & (state["exp_avg"] != 0)).sum().item())
    return out


def patch_product():
    """QATSFNN.product as an autograd Function over trainer/sfnn_tail.py's two product kernels (the backward's mask
    is all ones here; FusedFT.backward multiplies by the clamp's mask after it, as on the default path)."""
    from trainer import sfnn as S
    from trainer import sfnn_tail as ST

    class Product(torch.autograd.Function):
        @staticmethod
        def forward(ctx, feat, fd):
            k = ST._kernels()
            b = feat.shape[0]
            n = b * fd
            x = torch.empty((b, fd), device=feat.device, dtype=torch.float32)
            k["prod_fwd"][((n + ST.EB - 1) // ST.EB,)](feat, x, n, FD=fd, c_prod=ST._f32(127 / 128.0),
                                                       inv128=ST._inv(128.0), inv127=ST._inv(127), BLOCK=ST.EB)
            ctx.save_for_backward(feat)
            ctx.fd = fd
            return x

        @staticmethod
        def backward(ctx, gx):
            (feat,) = ctx.saved_tensors
            fd, b = ctx.fd, feat.shape[0]
            n = b * fd
            ones = torch.ones_like(feat)
            d = torch.empty_like(feat)
            ST._kernels()["prod_bwd"][((n + ST.EB - 1) // ST.EB,)](gx.contiguous(), feat, ones, d, n, FD=fd,
                                                                   c_prod=ST._f32(127 / 128.0), BLOCK=ST.EB)
            return d, None

    S.QATSFNN.product = lambda self, feats: Product.apply(feats, self.feature_dim)


def call_main(main, keep_exit: bool):
    """The trainer's main(); with keep_exit (--hash), its SystemExit (75 after the stop file: the state is saved) is
    returned as the code, so the hash of the saved state is still written (review r1, high)."""
    try:
        return main()
    except SystemExit as e:
        if not keep_exit:
            raise
        return e.code


def state_hash(path: Path) -> dict:
    """sha256 over the saved model's tensors and the optimizer's tensors (sorted keys, raw bytes)."""
    import hashlib
    st = torch.load(path, map_location="cpu", weights_only=False)
    out = {}
    for part in ("model", "optimizer"):
        h = hashlib.sha256()
        flat = []

        def walk(prefix, obj):
            if torch.is_tensor(obj):
                flat.append((prefix, obj))
            elif isinstance(obj, dict):
                for k in sorted(obj, key=str):
                    walk(f"{prefix}/{k}", obj[k])
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    walk(f"{prefix}/{i}", v)

        walk(part, st[part])
        for k, t in flat:
            h.update(k.encode())
            h.update(t.detach().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
        out[part] = h.hexdigest()
        out[part + "_tensors"] = len(flat)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--chunks", type=int, default=3, help="stop after this many chunks")
    ap.add_argument("--profile-steps", type=int, default=100)
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--lr", help="replace the trainer's --lr (a rounding-only control: 6.00001e-5)")
    ap.add_argument("--half-v-scale-log2", type=int,
                    help="diagnostic only: with --half, store v times 2**this instead of ft_fused's 2**39 (the module's "
                         "constant is replaced in this process; the trainer's file is not changed)")
    ap.add_argument("--half-m-scale-log2", type=int,
                    help="diagnostic only (Task 324): with --half, store m times 2**this instead of ft_fused's 2**28")
    ap.add_argument("--stats-every", type=int, default=0,
                    help="Task 324: also record the moments every this many updates (outside the timing and profile "
                         "windows); 0: only at the fixed points")
    ap.add_argument("--extra", action="append", default=[],
                    help="one more trainer argument per use (--extra=--sfnn-fused-tail --extra=--ft-warps --extra=4,4,16,4)")
    ap.add_argument("--patch-product", action="store_true",
                    help="measurement only: QATSFNN.product as one forward and one backward kernel "
                         "(trainer/sfnn_tail.py's), the rest of the stacks on autograd (the small step of §4)")
    ap.add_argument("--drop-cache", action="store_true",
                    help="12/14: drop the data and validation files from the page cache first (always with "
                         "--psv-block-stamps)")
    ap.add_argument("--hash", action="store_true",
                    help="after the trainer stops: sha256 of the saved state's weights and Adam moments")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "runs" / args.name).exists():   # every measurement starts fresh (no resume across arms; review r1, mid)
        print(f"{OUT / 'runs' / args.name} exists: remove it first (a measurement never resumes)", file=sys.stderr)
        sys.exit(REFUSED)
    stop = OUT / f"{args.name}.STOP"
    stop.unlink(missing_ok=True)
    rec = OUT / f"{args.name}.jsonl"
    rec.unlink(missing_ok=True)
    U = math.ceil(CHUNK_ROWS / args.batch)                     # updates per chunk
    time_a, time_b = U + U // 10, U + (9 * U) // 10          # inside chunk 2
    prof_a = U // 2                                             # inside chunk 1
    rows_a, rows_b = 2 * U + U // 10, 2 * U + (9 * U) // 10   # inside chunk 3
    stats_at = sorted({1000, U, 2 * U, min(args.chunks, 3) * U - 1})
    stop_at = args.chunks * U + 5

    def write(obj):
        obj = {"name": args.name, "batch": args.batch, "half": args.half, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **obj}
        with rec.open("a") as f:
            f.write(json.dumps(obj) + "\n")
        print("SPEED1536 " + json.dumps(obj), flush=True)

    import trainer.lazy_adam as LA
    import trainer.psv_stream as PS
    import trainer.train_nnue as T
    # The trainer records a sha256 of every data file in its run identity (for --resume), reading all 128 GB of
    # dk_full.bin from the HDD (~45 MB/s: ~45 min) at every start. Only that record is replaced here (the file is
    # read-only and its sha256 is in dk_full.json); the training reads the same rows either way.
    known = json.loads((DATA / "work/task313/data/dk_full.json").read_text())["file"]
    orig_stamp = PS.file_stamp

    def stamp(path):
        p = Path(path).resolve()
        if p == Path(known["file"]).resolve():
            s = p.stat()
            return dict(path=str(p), size=s.st_size, mtime_ns=s.st_mtime_ns, sha256=f"not-read:{known['sha256']}")
        return orig_stamp(path)

    PS.file_stamp = stamp
    orig = LA.LazyFTAdam.step
    st = {"n": 0, "t0": None, "prof": None, "rows": []}

    def step(self, closure=None):
        r = orig(self, closure)
        st["n"] += 1
        n = st["n"]
        if n == 1:   # 12/14: start of the process -> the first update done (the data checks at start are inside)
            torch.cuda.synchronize()
            write({"kind": "first_step", "seconds_from_exec": process_age()})
        if n == time_a:
            torch.cuda.synchronize()
            st["t0"] = time.perf_counter()
        elif n == time_b:
            torch.cuda.synchronize()
            dt = time.perf_counter() - st["t0"]
            write({"kind": "window", "from": time_a, "to": time_b, "ms_per_update": dt / (time_b - time_a) * 1e3,
                   "us_per_position": dt / (time_b - time_a) / args.batch * 1e6})
        if not args.no_profile and n == prof_a:
            from torch.profiler import ProfilerActivity, profile
            torch.cuda.synchronize()
            st["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            st["prof"].__enter__()
            st["pt0"] = time.perf_counter()
        elif st["prof"] is not None and n == prof_a + args.profile_steps:
            torch.cuda.synchronize()
            dt = time.perf_counter() - st["pt0"]
            st["prof"].__exit__(None, None, None)
            table = st["prof"].key_averages().table(sort_by="cuda_time_total", row_limit=80, max_name_column_width=90)
            (OUT / f"{args.name}_profile.txt").write_text(table)
            st["prof"].export_chrome_trace(str(OUT / f"{args.name}_trace.json"))   # speed1536_trace.py reads it
            # the kernels' own GPU time per update (self device time of the leaf CUDA events)
            ev = [e for e in st["prof"].key_averages() if getattr(e, "self_device_time_total", 0) > 0]
            tot = sum(e.self_device_time_total for e in ev)
            top = sorted(ev, key=lambda e: -e.self_device_time_total)[:40]
            write({"kind": "profile", "from": prof_a, "steps": args.profile_steps,
                   "wall_ms_per_update_under_profiler": dt / args.profile_steps * 1e3,
                   "gpu_self_ms_per_update": tot / 1e3 / args.profile_steps,
                   "top": [[e.key[:90], e.self_device_time_total / 1e3 / args.profile_steps, e.count // args.profile_steps]
                           for e in top]})
            st["prof"] = None
        if rows_a <= n < rows_b and n % 50 == 0:
            stash = getattr(self.fused_model, "_ft_stash", {})
            if "krow" in stash:
                st["rows"].append(int(stash["krow"][-1].item()))
        if n == rows_b and st["rows"]:
            rs = st["rows"]
            write({"kind": "rows", "samples": len(rs), "mean_touched_rows": sum(rs) / len(rs), "min": min(rs),
                   "max": max(rs)})
        quiet = time_a <= n <= time_b or (not args.no_profile and prof_a <= n <= prof_a + args.profile_steps)
        if n in stats_at or (args.stats_every and n % args.stats_every == 0 and not quiet):
            write({"kind": "moments", "step": n, **moment_stats(self.lazy_state)})
        if n == stop_at:
            stop.touch()
            write({"kind": "stop_file", "step": n})
        return r

    LA.LazyFTAdam.step = step
    # review r3, r4: only the options under measurement (no argparse abbreviations, none of the probe's own)
    allowed = ("--sfnn-fused-tail", "--ft-warps", "--ft-half-scales", "--ft-half-clip-every",   # Task 324: these two
               "--psv-block-stamps")   # 12/14, reports/psv_block_stamp.md
    opts = [x for x in args.extra if x.startswith("-")]
    if any(x.split("=")[0] not in allowed for x in opts):
        sys.exit(f"--extra may only give {allowed} (the probe sets the rest)")
    targs = trainer_args(args.name, args.batch, args.half, stop) + args.extra
    if args.patch_product:
        patch_product()
    if args.lr:
        targs[targs.index("--lr") + 1] = args.lr
    if args.half_v_scale_log2 is not None:
        from trainer import ft_fused
        ft_fused.HALF_V_SCALE = float(2 ** args.half_v_scale_log2)
    if args.half_m_scale_log2 is not None:
        from trainer import ft_fused
        ft_fused.HALF_M_SCALE = float(2 ** args.half_m_scale_log2)
    from trainer import ft_fused
    write({"kind": "start", "patch_product": args.patch_product, "extra": args.extra, "half_scales": [ft_fused.HALF_M_SCALE, ft_fused.HALF_V_SCALE], "trainer_args": [x if len(x) < 300 else x[:120] + "...(200 ranges)" for x in targs],
           "U": U, "time_window": [time_a, time_b], "profile_at": prof_a, "rows_window": [rows_a, rows_b],
           "stats_at": stats_at, "stop_at": stop_at})
    if any(x.split("=")[0] == "--psv-block-stamps" for x in args.extra) or args.drop_cache:   # review r3: both forms
        drop_cache(targs)
    sys.argv = ["train_nnue.py", *targs]
    rc = call_main(T.main, args.hash)
    write({"kind": "end", "rc": rc, "updates": st["n"]})
    if args.hash:
        write({"kind": "hash", **state_hash(OUT / "runs" / args.name / "train_state.pt")})
    if isinstance(rc, int) and rc:
        sys.exit(rc)
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
