"""How close is COCO (a candidate yardstick) to binbo's adopted eval and to the teachers? (11/28) Plan and reading rules: reports/coco_similarity.md.

Positions: SAMPLE rows drawn with a fixed seed from parts 0-3 of the DL Suisho 15b relabel (work/relabel_dl15b/r1,
finished; each part is checked against its .json sha256). The same row of the source file (work/task294/thin-both/
full_thin.bin, the public Suisho5 data) gives Suisho5's value; the relabelled row gives DL Suisho 15b's value
(600 x logit); the part's .pol gives DL's top policy move; the source row's move field gives the data's move.

Engines (all YaneuraOu builds already used here, 1 thread, hash 64 MB, no book; COCO's bundled rshogi is NOT run):
  tanuki  tanuki- Hao        engines/yaneuraou build + engines/yaneuraou/eval          FV_SCALE 16
  aoba    AobaNNUE           its build + its eval                                       FV_SCALE 40 (its default)
  micro   TuyouraOu11micro   SFNN progress8 build + its dir                             FV_SCALE 24
  binbo   task299_fin_dl15b-k175-x8-e8-fx (adopted)  wide-avx2 + eval_dirs/<name>     FV_SCALE 16
  coco    COCO v1.10.2       engines/yaneuraou build + the downloaded eval/nn.bin      FV_SCALE 14
Values: `go depth 1` (quiescence + 1 ply; this build has no static-eval command), side to move, mate -> +-30000.
Moves: `go nodes MOVE_NODES` on the first MOVE_N positions, `usinewgame` before each.

    source scripts/env.sh
    nice -n 19 taskset -c 4-27 $VENV_PY -I experiments/yardstick/coco_similarity.py run --out DIR
    $VENV_PY -I experiments/yardstick/coco_similarity.py analyze --out DIR
    $VENV_PY -I experiments/yardstick/coco_similarity.py selftest
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
R1 = DATA / "work/relabel_dl15b/r1"
SRC = DATA / "work/task294/thin-both/full_thin.bin"
PARTS = (0, 1, 2, 3)
PART = 5_000_000
REC = 40
SAMPLE = 20_000
SEED = 20261128
MOVE_N = 2_000
MOVE_NODES = 10_000
BOOT = 1_000
YANE = DATA / "engines/yaneuraou/source/YaneuraOu-by-gcc"
COCO_EVAL = DATA / "engines/coco_v1.10.2_dl_20261128/coco-v1.10.2/eval"
ADOPTED = "task299_fin_dl15b-k175-x8-e8-fx"
ENGINES = {
    "tanuki": (YANE, DATA / "engines/yaneuraou/eval", 16),
    # FV_SCALE 40 = that build's default, which the yardstick games use (no option passed); 16 was a slip (11/28)
    "aoba": (DATA / "engines/aobannue/AobaNNUE/source/YaneuraOu-by-gcc", DATA / "engines/aobannue/AobaNNUE/eval", 40),
    "micro": (DATA / "engines/yaneuraou980/source/YaneuraOu-SFNN_ka2_2048_8_64_progress8",
              next((DATA / "public/tsuyouraou11").glob("TuyouraOu11micro-*/"), None), 24),
    "binbo": (DATA / "engines/yaneuraou_wide/wide-avx2", DATA / "eval_dirs" / ADOPTED, 16),
    "coco": (YANE, COCO_EVAL, 14),
}
YARDSTICKS = ("tanuki", "aoba", "micro")
MATE = 30000


def sha256_file(p, block=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def sample_rows():
    """The SAMPLE (part, offset) pairs, sorted, from the fixed seed."""
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(PARTS) * PART, SAMPLE, replace=False))
    return [(PARTS[i // PART], int(i % PART)) for i in idx]


def load_positions():
    import cshogi
    out = []
    by_part = {}
    for p, off in sample_rows():
        by_part.setdefault(p, []).append(off)
    b = cshogi.Board()
    for p, offs in by_part.items():
        meta = json.loads((R1 / f"part_{p:04d}.json").read_text(encoding="utf-8"))
        binp, polp = R1 / f"part_{p:04d}.bin", R1 / f"part_{p:04d}.pol"
        if meta["rows"] != PART or sha256_file(binp) != meta["sha256"] or sha256_file(polp) != meta["pol_sha256"]:
            raise SystemExit(f"COCOSIM_PART_CHANGED part {p}")
        with open(binp, "rb") as fb, open(polp, "rb") as fp, open(SRC, "rb") as fs:
            for off in offs:
                fb.seek(off * REC)
                dl = fb.read(REC)
                fs.seek((meta["src_lo"] + off) * REC)
                s5 = fs.read(REC)
                if dl[:32] != s5[:32]:
                    raise SystemExit(f"COCOSIM_ROW_MISMATCH part {p} row {off}")
                fp.seek(off * 32)
                pol = np.frombuffer(fp.read(32), dtype="<u2")
                psv = np.frombuffer(dl, dtype=cshogi.PackedSfenValue)
                b.set_psfen(psv["sfen"][0])
                sfen = b.sfen()
                dmove = cshogi.move_to_usi(b.move_from_psv(int(np.frombuffer(s5[34:36], "<u2")[0])))
                pmove = cshogi.move_to_usi(b.move_from_move16(int(pol[0]))) if pol[0] else ""
                out.append(dict(part=p, row=off, sfen=sfen,
                                suisho5=int(np.frombuffer(s5[32:34], "<i2")[0]),
                                dl15b=int(np.frombuffer(dl[32:34], "<i2")[0]), data_move=dmove, dl_move=pmove))
    return out


class Engine:
    def __init__(self, binary, evaldir, fv):
        self.p = subprocess.Popen([str(binary)], cwd=str(Path(binary).parent), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("usi")
        self.wait("usiok")
        for k, v in (("EvalDir", evaldir), ("FV_SCALE", fv), ("Threads", 1), ("USI_Hash", 64),
                     ("USI_OwnBook", "false"), ("BookFile", "no_book"), ("MinimumThinkingTime", 0),
                     ("NetworkDelay", 0), ("NetworkDelay2", 0)):
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.wait("readyok")
        self.send("usinewgame")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait(self, word):
        lines = []
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise SystemExit(f"COCOSIM_ENGINE_DIED waiting for {word}")
            lines.append(ln.rstrip("\n"))
            if ln.split() and ln.split()[0] == word:
                return lines

    def go(self, sfen, limit):
        self.send(f"position sfen {sfen}")
        self.send(f"go {limit}")
        lines = self.wait("bestmove")
        score = None
        for ln in lines:
            t = ln.split()
            if "score" in t:
                i = t.index("score")
                kind, val = t[i + 1], t[i + 2]
                score = int(val) if kind == "cp" else (-MATE if val.startswith("-") else MATE)
        return score, lines[-1].split()[1]

    def close(self):
        self.send("quit")
        self.p.wait(timeout=30)


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    posf = out / "positions.json"
    if not posf.exists():
        t = time.time()
        pos = load_positions()
        posf.write_text(json.dumps(pos), encoding="utf-8")
        print(f"COCOSIM_POSITIONS {len(pos)} secs={time.time() - t:.0f}", flush=True)
    pos = json.loads(posf.read_text(encoding="utf-8"))
    for name, (binary, evaldir, fv) in ENGINES.items():
        f = out / f"{name}.json"
        if f.exists():
            continue
        t = time.time()
        e = Engine(binary, evaldir, fv)
        vals = [e.go(x["sfen"], "depth 1")[0] for x in pos]
        moves = []
        for x in pos[:MOVE_N]:
            e.send("usinewgame")
            moves.append(e.go(x["sfen"], f"nodes {MOVE_NODES}")[1])
        e.close()
        if any(v is None for v in vals):
            raise SystemExit(f"COCOSIM_NO_SCORE {name}")
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(values=vals, moves=moves, evaldir=str(evaldir), fv=fv,
                                       nn_sha256=sha256_file(Path(evaldir) / "nn.bin"))), encoding="utf-8")
        os.replace(tmp, f)
        print(f"COCOSIM_ENGINE {name} secs={time.time() - t:.0f}", flush=True)
    print("COCOSIM_RUN_DONE", flush=True)


def ranks(v):
    """Average ranks scaled to (0, 1) (ties share their mean rank)."""
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / cnt)[inv] / (len(v) - 1)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def stats(series, moves, pos, idx=None):
    """Everything the plan counts (reports/coco_similarity.md §1) on the positions idx (all when None)."""
    names = list(series)
    sel = np.arange(len(pos)) if idx is None else idx
    u = {k: ranks(np.asarray(series[k])[sel]) for k in names}
    rho = {a: {b: corr(u[a], u[b]) for b in names} for a in names}
    engines = [k for k in ENGINES]
    mean = np.mean([u[k] for k in engines], axis=0)
    resid = {k: u[k] - mean for k in engines}
    shared = {k: corr(resid[k], resid["binbo"]) for k in engines if k != "binbo"}
    lean = {k: rho[k]["suisho5"] - rho[k]["dl15b"] for k in engines}
    return rho, shared, lean


def move_agree(moves, pos):
    ref = {k: moves[k] for k in moves}
    ref["data_move"] = [x["data_move"] for x in pos[:MOVE_N]]
    ref["dl_move"] = [x["dl_move"] for x in pos[:MOVE_N]]
    names = list(ref)
    return {a: {b: float(np.mean([x == y for x, y in zip(ref[a], ref[b])])) for b in names} for a in names}


def boot_ci(fn, n, rng):
    vals = []
    for _ in range(BOOT):
        vals.append(fn(rng.integers(0, n, n)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def analyze(args):
    out = Path(args.out)
    pos = json.loads((out / "positions.json").read_text(encoding="utf-8"))
    eng = {k: json.loads((out / f"{k}.json").read_text(encoding="utf-8")) for k in ENGINES}
    series = {"suisho5": [x["suisho5"] for x in pos], "dl15b": [x["dl15b"] for x in pos]}
    series.update({k: eng[k]["values"] for k in ENGINES})
    moves = {k: eng[k]["moves"] for k in ENGINES}
    rho, shared, lean = stats(series, moves, pos)
    rng = np.random.default_rng(SEED + 1)
    n = len(pos)
    others = [k for k in YARDSTICKS]
    top_other = max(others, key=lambda k: shared[k])
    ci_shared_gap = boot_ci(lambda i: (lambda s: s["coco"] - s[top_other])(stats(series, moves, pos, i)[1]), n, rng)
    ci_lean = {k: boot_ci(lambda i, k=k: stats(series, moves, pos, i)[2][k], n, rng) for k in ("coco", "tanuki")}
    agree = move_agree(moves, pos)
    m = len(moves["coco"])
    mi = np.arange(m)
    eq = {k: np.array([a == b for a, b in zip(moves[k], moves["binbo"])], dtype=float) for k in ENGINES if k != "binbo"}
    top_move = max(YARDSTICKS, key=lambda k: eq[k].mean())
    ci_move_gap = boot_ci(lambda i: float(eq["coco"][mi[i % m]].mean() - eq[top_move][mi[i % m]].mean()), m, rng)
    res = dict(n=n, move_n=m, rho=rho, shared_with_binbo=shared, lean_suisho5_minus_dl=lean,
               coco_minus_best_yardstick_shared=dict(best=top_other, gap=shared["coco"] - shared[top_other],
                                                    ci95=ci_shared_gap),
               lean_ci95=ci_lean, move_agree=agree,
               coco_minus_best_yardstick_move_agree_with_binbo=dict(
                   best=top_move, gap=float(eq["coco"].mean() - eq[top_move].mean()), ci95=ci_move_gap),
               nn_sha256={k: eng[k]["nn_sha256"] for k in ENGINES})
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    keys = list(series)
    print("rho " + " ".join(f"{k:>7}" for k in keys))
    for a in keys:
        print(f"{a:>7} " + " ".join(f"{rho[a][b]:7.3f}" for b in keys))
    print("shared_with_binbo", {k: round(v, 3) for k, v in shared.items()}, "coco-best", res[
        "coco_minus_best_yardstick_shared"])
    print("lean (rho_s5 - rho_dl)", {k: round(v, 3) for k, v in lean.items()}, ci_lean)
    mk = list(agree)
    print("move " + " ".join(f"{k[:7]:>7}" for k in mk))
    for a in mk:
        print(f"{a[:7]:>7} " + " ".join(f"{agree[a][b]:7.3f}" for b in mk))
    print("coco-best move agree with binbo", res["coco_minus_best_yardstick_move_agree_with_binbo"])


def selftest():
    r = ranks([3, 1, 2, 2])
    assert np.allclose(r, [1.0, 0.0, 0.5, 0.5]), r
    s = sample_rows()
    assert len(s) == SAMPLE and s == sorted(s) and len(set(s)) == SAMPLE and s == sample_rows()
    rng = np.random.default_rng(0)
    base = rng.normal(size=500)
    series = {"suisho5": base + rng.normal(size=500) * 0.1, "dl15b": rng.normal(size=500)}
    for k in ENGINES:
        series[k] = base + rng.normal(size=500) * 0.5
    series["coco"] = series["binbo"] + rng.normal(size=500) * 0.05
    rho, shared, lean = stats(series, None, [None] * 500)
    assert shared["coco"] > max(shared[k] for k in YARDSTICKS) and lean["coco"] > 0.3, (shared, lean)
    print("COCOSIM_SELFTEST ok", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "analyze", "selftest"))
    ap.add_argument("--out", default=str(DATA / "work/coco_similarity"))
    a = ap.parse_args()
    {"run": run, "analyze": analyze, "selftest": lambda _a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
