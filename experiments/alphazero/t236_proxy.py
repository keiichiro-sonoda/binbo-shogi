#!/usr/bin/env python3
"""Task 236: a deep-oracle regret proxy for search parameters, checked against Task 235's games
(reports/task236_regret_proxy.md).

Positions: 2,995 from the F204 finishing self-play (work/task204 games, one random ply >= 20 per sampled game,
work/task236/positions.tsv). Candidate settings: Task 235's (default and each parameter's two other values) at 12.5k,
100k and 400k nodes, Threads 1, Hash 64. Oracle: the default setting at 6.4M nodes (Hash 256) on the root and on
every child reached by a move some candidate (or the oracle root) chose. Regret = best oracle win rate among those
moves - oracle win rate of the chosen move (win rate = sigmoid(cp / 600), mate = 0 or 1).

    python t236_proxy.py roots       candidate runs + the oracle root on the Xeon
    python t236_proxy.py children    oracle searches of the chosen moves' children on the Xeon
    python t236_proxy.py decide      regret curves and the comparison with logs/task235_results.json
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import std_frame  # noqa: E402
import t235_transfer as t235  # noqa: E402
import xeon_frame  # noqa: E402

POS_SHA = "3298b4784d7ff0c6"   # sha256 prefix of work/task236/positions.tsv
SETTINGS = {"default": {}, **{f"{p}{'-+'[j]}": {opt: vals[i]} for p, (opt, vals) in t235.PARAMS.items()
                               for j, i in enumerate((0, 2))}}
BUDGETS = (12500, 100000, 400000)
ORACLE_NODES, ORACLE_HASH, CAND_HASH = 6_400_000, 256, 64
SCALE = 600.0
DECIDED_CP = 2000
PARALLEL = 26
BOOT, BOOT_SEED = 2000, 20361103
COST_STAGES = (100000, 400000)   # the cost label counts these stages only (amendment 11/2)


def paths():
    _repo, data, logs, *_ = std_frame.paths()
    work = data / "work/task236"
    return data, logs, work, f"{xeon_frame.REMOTE}/work/task236"


def positions(work):
    raw = (work / "positions.tsv").read_bytes()
    if hashlib.sha256(raw).hexdigest()[:16] != POS_SHA:
        raise SystemExit("positions.tsv changed")
    return [l.split("\t") for l in raw.decode().splitlines() if l]


def run_remote(tag, files, lines, expected):
    """Run the shell lines with xargs on the Xeon under the frame lock, in a fresh remote dir <rw>/<tag>/, then fetch
    its out/ to work/<tag>/ and write a manifest. Refuses to start if either dir exists (a rerun is a deliberate
    cleanup). The lock is released only if the remote job never started or has finished."""
    data, _logs, work, rw = paths()
    local, remote = work / tag, f"{rw}/{tag}"
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    rsha = lambda f: xeon_frame.ssh(f"sha256sum {f}", capture=True).stdout.split()[0]
    while xeon_frame.ssh(f"mkdir -p {xeon_frame.REMOTE}/jobs && mkdir {xeon_frame.REMOTE}/jobs/.busy", check=False,
                         capture=True).returncode != 0:
        print(f"T236 {tag}: waiting for the Xeon lock", flush=True)
        time.sleep(120)
    started, job, t0 = False, f"{xeon_frame.REMOTE}/jobs/task236_{tag}", time.time()
    try:
        # checked under the lock; the remote dir is created exclusively (mkdir without -p fails if it exists)
        if local.exists():
            raise SystemExit(f"T236 {tag}: {local} exists; clean up deliberately before a rerun")
        if xeon_frame.ssh(f"mkdir -p {rw} && mkdir {remote} && mkdir {remote}/out", check=False).returncode != 0:
            raise SystemExit(f"T236 {tag}: the remote {remote} exists; clean up deliberately before a rerun")
        xeon_frame.ssh(f"rm -rf {job} && mkdir -p {job}")
        subprocess.run(["rsync", "-a", *map(str, files), f"{xeon_frame.HOST}:{remote}/"], check=True)
        subprocess.run(["rsync", "-a", "--relative", f"{data}/./eval_dirs/{t235.EVAL}",
                        f"{xeon_frame.HOST}:{xeon_frame.REMOTE}/"], check=True)
        subprocess.run(["ssh", xeon_frame.HOST, f"cat > {job}/cmds.sh"], input="\n".join(lines) + "\n", text=True,
                       check=True)
        evalf = f"eval_dirs/{t235.EVAL}/nn.bin"
        ran = dict(tune=rsha(f"{xeon_frame.REMOTE}/{t235.TUNE_BIN}"), eval=rsha(f"{xeon_frame.REMOTE}/{evalf}"),
                   worker=rsha(f"{remote}/t236_search.py"), cmds=rsha(f"{job}/cmds.sh"),
                   inputs={Path(f).name: rsha(f"{remote}/{Path(f).name}") for f in files})
        want = dict(tune=t235.TUNE_SHA, eval=sha(data / evalf), worker=sha(Path(__file__).with_name("t236_search.py")),
                    cmds=hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest(),
                    inputs={Path(f).name: sha(f) for f in files})
        if ran != want:
            raise SystemExit(f"T236 {tag}: the files on the Xeon differ from the ones here: {ran} vs {want}")
        started = True
        xeon_frame.ssh(f"cd {job} && setsid -f bash -c 'xargs -P {PARALLEL} -d \"\\n\" -I CMD bash -c CMD < cmds.sh "
                       f"> xargs.log 2>&1; echo $? > DONE' > /dev/null 2>&1 < /dev/null")
        print(f"T236 {tag}: {len(lines)} commands sent", flush=True)
        while xeon_frame.ssh(f"test -f {job}/DONE", check=False).returncode != 0:
            time.sleep(60)
        rc = xeon_frame.ssh(f"cat {job}/DONE", capture=True).stdout.strip()
        print(f"T236 {tag}: xargs rc={rc}", flush=True)
        if rc != "0":
            raise SystemExit(f"T236 {tag}: some commands failed (see {job}/xargs.log)")
        local.mkdir(parents=True)
        subprocess.run(["rsync", "-a", "--exclude", "*.part", f"{xeon_frame.HOST}:{remote}/out/", f"{local}/"],
                       check=True)
        sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
        got = [json.loads(l)["id"] for f in sorted(local.glob("*.jsonl")) for l in f.read_text(encoding="utf-8").splitlines()]
        if sorted(got) != sorted(expected):
            raise SystemExit(f"T236 {tag}: fetched {len(got)} results, expected {len(expected)}")
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], text=True, capture_output=True).stdout.strip()
        (local / "cmds.sh").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (local / "manifest.json").write_text(json.dumps(dict(
            tag=tag, head=head, commands=len(lines), results=len(got), hours=(time.time() - t0) / 3600,
            sha256_on_xeon_before_run=ran), indent=1), encoding="utf-8")
    finally:
        if not started or xeon_frame.ssh(f"test -f {job}/DONE", check=False).returncode == 0:
            xeon_frame.ssh(f"rmdir {xeon_frame.REMOTE}/jobs/.busy", check=False)
        else:
            print(f"T236 {tag}: the remote job is still running; the Xeon lock is kept", flush=True)


def worker_cmd(rdir, opts, nodes, hsh, tasks, start, end, out):
    data_r = xeon_frame.REMOTE
    return (f"python3 {rdir}/t236_search.py --bin {data_r}/{t235.TUNE_BIN} --eval {data_r}/eval_dirs/{t235.EVAL} "
            f"--opts {shlex.quote(','.join(f'{k}={v}' for k, v in opts.items()))} --nodes {nodes} --hash {hsh} "
            f"--tasks {rdir}/{tasks} --start {start} --end {end} --out {rdir}/out/{out}")


def roots():
    _data, _logs, work, rw = paths()
    pos = positions(work)
    (work / "roots.tsv").write_text("".join(f"{i}\t{p[2]}\n" for i, p in enumerate(pos)), encoding="utf-8")
    rd = f"{rw}/roots"
    lines = [worker_cmd(rd, {}, ORACLE_NODES, ORACLE_HASH, "roots.tsv", a, a + 25, f"oracle_root_{a:05d}.jsonl")
             for a in range(0, len(pos), 25)]
    for s, o in SETTINGS.items():
        for n in BUDGETS:
            lines += [worker_cmd(rd, o, n, CAND_HASH, "roots.tsv", a, a + 100, f"cand_{s}_n{n}_{a:05d}.jsonl")
                      for a in range(0, len(pos), 100)]
    ids = [str(i) for i in range(len(pos))] * (1 + len(SETTINGS) * len(BUDGETS))
    run_remote("roots", [work / "roots.tsv", Path(__file__).with_name("t236_search.py")], lines, ids)
    print("T236_ROOTS_DONE", flush=True)


def load(d, prefix, expected):
    """{id: record} from d/<prefix>*.jsonl; stops unless the ids are exactly `expected` without duplicates."""
    out, n = {}, 0
    for f in sorted(d.glob(f"{prefix}*.jsonl")):
        for l in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            out[r["id"]] = r
            n += 1
    if n != len(out) or set(out) != set(expected):
        raise SystemExit(f"{d.name}/{prefix}: {n} records, {len(out)} distinct ids, {len(set(expected))} expected")
    return out


def chosen(work, n_pos):
    """{(setting, nodes): {id: record}} and the oracle root records."""
    ids = [str(i) for i in range(n_pos)]
    root = load(work / "roots", "oracle_root_", ids)
    cand = {(s, n): load(work / "roots", f"cand_{s}_n{n}_", ids) for s in SETTINGS for n in BUDGETS}
    return cand, root


def move_sets(cand, root, n_pos):
    """Moves to value per position (all candidates' choices and the oracle root's), and the positions excluded
    because some search returned resign / win (pre-registered)."""
    sets, odd = {}, []
    for i in range(n_pos):
        k = str(i)
        moves = {r[k]["bestmove"] for r in cand.values()} | {root[k]["bestmove"]}
        if moves & {"resign", "win"}:
            odd.append(i)
        else:
            sets[i] = sorted(moves)
    return sets, odd


def kept(sets, root):
    """Positions whose oracle root is neither a mate nor beyond +-DECIDED_CP (decided ones get no children)."""
    decided = [i for i in sets if root[str(i)]["mate"] is not None or abs(root[str(i)]["cp"]) > DECIDED_CP]
    return [i for i in sets if i not in set(decided)], decided


def children():
    _data, _logs, work, rw = paths()
    pos = positions(work)
    cand, root = chosen(work, len(pos))
    sets, odd = move_sets(cand, root, len(pos))
    keep, decided = kept(sets, root)
    tasks = [f"{i}|{m}\t{pos[i][2]}\t{m}" for i in keep for m in sets[i]]
    (work / "children.tsv").write_text("\n".join(tasks) + "\n", encoding="utf-8")
    rd = f"{rw}/children"
    lines = [worker_cmd(rd, {}, ORACLE_NODES, ORACLE_HASH, "children.tsv", a, a + 25, f"oracle_child_{a:05d}.jsonl")
             for a in range(0, len(tasks), 25)]
    print(f"T236 children: {len(tasks)} oracle searches ({len(tasks) / max(1, len(keep)):.2f} per position), "
          f"{len(odd)} positions excluded for resign/win, {len(decided)} decided", flush=True)
    run_remote("children", [work / "children.tsv", Path(__file__).with_name("t236_search.py")], lines,
               [t.split("\t", 1)[0] for t in tasks])
    print("T236_CHILDREN_DONE", flush=True)


def wr(r):
    """Win rate of the side to move in the searched position."""
    if r["mate"] is not None:
        return 0.0 if str(r["mate"]).startswith("-") else 1.0
    return 1.0 / (1.0 + math.exp(-r["cp"] / SCALE))


def regrets(work):
    """{(setting, nodes): regret per kept position (percentage points)}, kept indices, exclusions, seconds."""
    pos = positions(work)
    cand, root = chosen(work, len(pos))
    sets, odd = move_sets(cand, root, len(pos))
    keep, decided = kept(sets, root)
    child = load(work / "children", "oracle_child_", [f"{i}|{m}" for i in keep for m in sets[i]])
    value = {i: {m: 1.0 - wr(child[f"{i}|{m}"]) for m in sets[i]} for i in keep}
    reg = {key: np.array([max(value[i].values()) - value[i][r[str(i)]["bestmove"]] for i in keep]) * 100.0
           for key, r in cand.items()}
    sec = {key: sum(x["sec"] for x in r.values()) for key, r in cand.items()}
    sec["oracle"] = sum(x["sec"] for x in root.values()) + sum(x["sec"] for x in child.values())
    nodes = {key: sum((x["nodes"] or key[1]) for x in r.values()) for key, r in cand.items()}
    nodes["oracle"] = sum((x["nodes"] or ORACLE_NODES) for x in root.values()) + sum(
        (x["nodes"] or ORACLE_NODES) for x in child.values())
    sec["nodes"] = nodes
    return reg, keep, dict(resign_or_win=len(odd), decided=len(decided)), sec


def game_hours(logs, p, n):
    """Wall seconds of Task 235's games for parameter p at stage n (sum of per-game elapsed_ms), in hours."""
    tot = 0.0
    for _c, t, _k in t235.chunks(n, [p], aa=False):
        for line in t.read_text(encoding="utf-8").splitlines():
            f = line.split("\t")
            if len(f) == 21 and f[0].isdigit():
                tot += float(f[6])
    return tot / 3.6e6


def game_nodes(logs, p, n):
    """Nodes searched in Task 235's three pairings of parameter p at stage n: sum over games of
    cand_moves * cand_avg_nodes + base_moves * base_avg_nodes (TSV columns 8, 10, 12, 14)."""
    tot = 0.0
    for _c, t, _k in t235.chunks(n, [p], aa=False):
        for line in t.read_text(encoding="utf-8").splitlines():
            f = line.split("\t")
            if len(f) == 21 and f[0].isdigit():
                tot += float(f[7]) * float(f[9]) + float(f[11]) * float(f[13])
    return tot


def curve(r_minus, r_zero, r_plus):
    """Quadratic through regret at x = -1, 0, +1: slope R(+) - R(-), curvature c, x* = -b / 2c (NaN if c <= 0)."""
    b, c = (r_plus - r_minus) / 2.0, (r_plus + r_minus - 2.0 * r_zero) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(c > 0, -b / (2.0 * c), np.nan)
    return r_plus - r_minus, c, x


def decide():
    _data, logs, work, _rw = paths()
    reg, keep, excluded, sec = regrets(work)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(keep), size=(BOOT, len(keep)))
    t235res = json.loads((logs / "task235_results.json").read_text(encoding="utf-8"))
    game = t235res["params"]
    aa_fail = any(v.get("fail") for v in t235res.get("aa", {}).values())
    res = {"n_positions": len(keep), "excluded": excluded,
           "mean_regret": {f"{s} {n}": float(v.mean()) for (s, n), v in reg.items()}}
    cases = []
    cells = len(t235.PARAMS) * len(BUDGETS)
    for p in t235.PARAMS:
        for n in BUDGETS:
            rm, r0, rp = reg[(f"{p}-", n)], reg[("default", n)], reg[(f"{p}+", n)]
            pt = curve(rm.mean(), r0.mean(), rp.mean())
            bs = curve(rm[idx].mean(1), r0[idx].mean(1), rp[idx].mean(1))
            e = dict(slope=float(pt[0]), slope_ci=t235.ci(bs[0]), c=float(pt[1]), c_ci=t235.ci(bs[1]),
                     x=float(pt[2]), x_ci=t235.ci(bs[2]))
            hours = (sec[(f"{p}-", n)] + sec[("default", n)] + sec[(f"{p}+", n)] + sec["oracle"] / cells) / 3600
            se = (e["slope_ci"][1] - e["slope_ci"][0]) / (2 * 1.96)
            e["info_per_hour"] = float((e["slope"] / se) ** 2 / hours) if se > 0 else None
            g = game.get(p, {}).get(str(n))
            if g:
                gs = 1 if g["slope_ci"][0] > 0 else (-1 if g["slope_ci"][1] < 0 else 0)
                ps = -1 if e["slope_ci"][0] > 0 else (1 if e["slope_ci"][1] < 0 else 0)   # lower regret = better
                e["direction"] = None if gs == 0 else ("AGREE" if ps == gs else ("CONFLICT" if ps == -gs else "WEAK"))
                g_id = g["D_ci"][0] > 0 and abs(g["x"]) <= t235.X_RANGE
                p_id = e["c_ci"][0] > 0 and abs(e["x"]) <= t235.X_RANGE
                se_g = (g["x_ci"][1] - g["x_ci"][0]) / 3.92
                se_p = (e["x_ci"][1] - e["x_ci"][0]) / 3.92
                discriminating = abs(g["x"]) > 1.96 * math.hypot(se_g, se_p)   # a proxy saying 0 with this SE would miss
                e["x_check"] = (("XAGREE" if abs(e["x"] - g["x"]) <= 1.96 * math.hypot(se_g, se_p) else "XMISS")
                                if g_id and p_id and discriminating else None)
                gse = (g["slope_ci"][1] - g["slope_ci"][0]) / (2 * 1.96)
                gh = game_hours(logs, p, n)
                e["game_info_per_hour"] = float((g["slope"] / gse) ** 2 / gh) if gse > 0 and gh > 0 else None
                if e["direction"] is not None and n in COST_STAGES:   # cost label (amendment 11/2)
                    z2p = (e["slope"] / se) ** 2 if se > 0 else 0.0
                    z2p = 0.0 if e["direction"] == "CONFLICT" else z2p
                    nd = sec["nodes"]
                    e["cost"] = dict(z2_proxy=z2p, z2_game=(g["slope"] / gse) ** 2 if gse > 0 else 0.0,
                                     nodes_proxy=nd[(f"{p}-", n)] + nd[(f"{p}+", n)] + nd[("default", n)] / len(t235.PARAMS)
                                     + nd["oracle"] / cells, nodes_game=game_nodes(logs, p, n))
                cases.append(e)
            res[f"{p} {n}"] = e
            gtxt = "-" if not g else "{:+.1f} x*={:+.2f}".format(g["slope"], g["x"])
            print(f"T236_CURVE {p} n={n} slope={pt[0]:+.2f} [{e['slope_ci'][0]:+.2f}, {e['slope_ci'][1]:+.2f}] "
                  f"x*={pt[2]:+.2f} game={gtxt} dir={e.get('direction')} x={e.get('x_check')} "
                  f"info/h proxy={e['info_per_hour']} game={e.get('game_info_per_hour')}", flush=True)
    d = [c["direction"] for c in cases if c.get("direction")]
    x = [c["x_check"] for c in cases if c.get("x_check")]
    cc = [c["cost"] for c in cases if c.get("cost")]
    if len(cc) >= 3 and sum(c["nodes_game"] for c in cc) > 0 and sum(c["z2_game"] for c in cc) > 0:
        ratio = ((sum(c["z2_proxy"] for c in cc) / sum(c["nodes_proxy"] for c in cc))
                 / (sum(c["z2_game"] for c in cc) / sum(c["nodes_game"] for c in cc)))
        cost_label = "COST_OK" if ratio >= 5 else "COST_SHORT"
    else:
        ratio, cost_label = None, "COST_UNTESTED"
    n_params = len({p for p in t235.PARAMS for n in BUDGETS if res.get(f"{p} {n}", {}).get("direction")})
    agree, conflict = d.count("AGREE"), d.count("CONFLICT")
    if conflict == 0 and len(d) >= 4 and agree >= 0.75 * len(d):
        verdict = "PROXY_VALID"
    elif conflict >= 2 or (len(d) >= 4 and agree < 0.5 * len(d)):
        verdict = "PROXY_INVALID"
    else:
        verdict = "PARTIAL"
    x_label = "X_UNTESTED" if len(x) < 3 else ("X_AGREES" if x.count("XAGREE") >= 2 / 3 * len(x) else "X_MISSES")
    complete = all(str(n) in game.get(p, {}) for p in t235.PARAMS for n in BUDGETS)
    pre = "" if complete else "INTERIM_"
    if verdict == "PROXY_VALID" and n_params < 3:
        verdict = f"PROXY_VALID ({n_params} params)"
    res.update(verdict=pre + verdict, x_label=pre + x_label, cost_label=pre + cost_label, cost_ratio=ratio,
               t235_aa_fail=aa_fail,
               n_params=n_params, directions=d, x_checks=x)
    (logs / "task236_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"T236_VERDICT {res['verdict']} {res['x_label']} {res['cost_label']} (ratio {ratio}){' T235_AA_FAIL' if aa_fail else ''} directions {agree}/{len(d)} agree, {conflict} conflict; "
          f"x* {x.count('XAGREE')}/{len(x)}; positions {len(keep)} excluded {excluded}", flush=True)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "decide"
    {"roots": roots, "children": children, "decide": decide}.get(cmd, lambda: sys.exit(f"unknown {cmd}"))()


if __name__ == "__main__":
    main()
