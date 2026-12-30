#!/usr/bin/env python3
"""pb8 (後ろの層を進行度で 8 組に分けた やねうら王のビルド) の確かめ T-a 〜 T-e (Task 269)。

    pb8_tests.py fixtures    確かめ用の評価関数フォルダを作る (元の nn.bin は写すだけで変えない)
    pb8_tests.py ta          探索が変わっていないこと (bestmove・評価値・ノード数の一致)
    pb8_tests.py tb          組の番号: エンジンの "pb8" コマンド 対 trainer/progress.py
    pb8_tests.py tc          選んだ組が本当に使われていること (出力層の bias をずらす)
    pb8_tests.py td          速さ (NPS) の比
    pb8_tests.py te          progress.bin がない・壊れているときに読み込みを拒むこと
    pb8_tests.py tf          探索の中で, 差分更新した z が数え直した z と合うこと (確認用のビルド)
    pb8_tests.py all         上を順に全部
    pb8_tests.py cleanup     作業フォルダの nn.bin の写しを消す (fixtures で作り直せる)

場所は環境変数で変えられる (既定は scripts/env.sh と同じ ~/binbo-shogi-data の下):
    PB8_BUILD         build.sh の出力先           (既定 $DATA_ROOT/engines/yaneuraou_pb8_build)
    PB8_UNPATCHED     無改変の 512 ビルド          (既定 $DATA_ROOT/engines/yaneuraou_wide/wide-avx2)
    PB8_SRC_EVAL      元の評価関数フォルダ          (既定 $DATA_ROOT/eval_dirs/task260_fin_c64x2-lrdecay)
    PB8_WORK          作業フォルダ                 (既定 $DATA_ROOT/work/task269/engine_test)
    PB8_GAMES         自己対局の記録 game_*.json   (既定 $DATA_ROOT/work/task269/games)
    PB8_REAL_PROGRESS 学習した本物の progress.bin  (既定 $DATA_ROOT/work/task269/progress.bin。なければ飛ばす)
    PB8_TRAINER_ROOT  trainer/progress.py のあるリポジトリの根 (既定 このスクリプトのリポジトリ)
    PB8_CPUS          エンジンを置く CPU の並び     (既定 4,6,8,10,16,17,18,19。同時に使うのは最大 6 個)

手本は trainer/progress.py (z_from_board, bucket_of, save)。このスクリプトは trainer/ を読むだけ。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(Path.home() / "binbo-shogi-data")))
BUILD = Path(os.environ.get("PB8_BUILD", str(DATA_ROOT / "engines/yaneuraou_pb8_build")))
UNPATCHED = Path(os.environ.get("PB8_UNPATCHED", str(DATA_ROOT / "engines/yaneuraou_wide/wide-avx2")))
SRC_EVAL = Path(os.environ.get("PB8_SRC_EVAL", str(DATA_ROOT / "eval_dirs/task260_fin_c64x2-lrdecay")))
WORK = Path(os.environ.get("PB8_WORK", str(DATA_ROOT / "work/task269/engine_test")))
GAMES = Path(os.environ.get("PB8_GAMES", str(DATA_ROOT / "work/task269/games")))
TRAINER_ROOT = Path(os.environ.get("PB8_TRAINER_ROOT", str(REPO)))
CPUS = [c for c in os.environ.get("PB8_CPUS", "4,6,8,10,16,17,18,19").split(",") if c]

REAL_PROGRESS = Path(os.environ.get("PB8_REAL_PROGRESS", str(DATA_ROOT / "work/task269/progress.bin")))

PATCHED_BASE = BUILD / "wide-avx2-patched-base"
PB8 = BUILD / "wide-avx2-pb8"                 # 使う版 (z は差分更新)
PB8_SIMPLE = BUILD / "wide-avx2-pb8-simple"   # z を評価のたびに数え直す版
PB8_VERIFY = BUILD / "wide-avx2-pb8-verify"   # 差分更新した z を評価のたびに数え直しと比べる版
EVALS = WORK / "evals"
RESULTS = WORK / "results"
LEDGER = REPO / "docs/floodgate_regret_ledger.tsv"

N_STACKS = 8
SEED = 269
SHIFT_ONE = (3, 4000)                                   # 組 3 の出力層の bias に +4000 (FV_SCALE 16 で評価値 +250)
SHIFT_ALL = {k: 1600 * (k + 1) * (1 if k % 2 == 0 else -1) for k in range(N_STACKS)}   # 組ごとに違う量
EVAL_LIMIT = 29000                                      # これ以上は評価値の上限 (VALUE_MAX_EVAL) に近いので比べない

# 駒が 40 枚そろっていない局面 (駒落ち, 駒の少ない局面)。エンジンの駒の一覧では, 無い駒の席に
# BonaPiece 0 が入る。手本 (盤と持ち駒にある駒だけ数える) と同じ z になることを確かめる。
ODD_SFENS = [
    "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",          # 二枚落ち
    "lnsgkgsnl/1r7/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",        # 角落ち
    "2sgkgs2/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",            # 六枚落ち
    "4k4/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",                # 十枚落ち
    "4k4/9/9/9/9/9/9/9/4K4 b 2R2B4G4S4N4L18P 1",                            # 玉 2 枚と持ち駒だけ
    "4k4/9/9/9/9/9/9/9/4K4 b - 1",                                          # 玉 2 枚だけ
    "7nl/5+P1gk/4S4/9/9/9/9/9/4K4 b RGr 1",                                 # 駒の少ない寄せの局面
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",      # 平手 (比べる相手)
]


# ---------------------------------------------------------------- 小道具

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def import_progress():
    """trainer/progress.py (手本) を読む。trainer/ には書かない。"""
    if not (TRAINER_ROOT / "trainer/progress.py").exists():
        raise SystemExit(f"{TRAINER_ROOT}/trainer/progress.py がない。PB8_TRAINER_ROOT でリポジトリの根を渡す")
    sys.dont_write_bytecode = True
    if str(TRAINER_ROOT) not in sys.path:
        sys.path.insert(0, str(TRAINER_ROOT))
    from trainer import progress
    return progress


def ledger_sfens() -> list[str]:
    """docs/floodgate_regret_ledger.tsv の sfen の列 (重複は除く, 順はそのまま)。"""
    seen: dict[str, None] = {}
    with open(LEDGER, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            s = (row.get("sfen") or "").strip()
            if s:
                seen.setdefault(s, None)
    return list(seen)


def sample_games(n: int) -> list[Path]:
    files = sorted(GAMES.glob("game_*.json"))
    if len(files) < n:
        raise SystemExit(f"{GAMES}: game_*.json が {len(files)} 個しかない (要 {n})")
    return sorted(random.Random(SEED).sample(files, n))


def write_json(name: str, obj) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    return path


def loadavg() -> str:
    return open("/proc/loadavg").read().split()[0]


# ---------------------------------------------------------------- エンジンとの会話

class EngineError(RuntimeError):
    pass


class Engine:
    """USI エンジン 1 つ。taskset で CPU を決めて起こす。止めるときは自分の子を PID で止める。"""

    def __init__(self, binary: Path, eval_dir: Path, cpu: str, options: dict | None = None, name: str = ""):
        self.name = name or binary.name
        run_dir = WORK / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(["taskset", "-c", cpu, str(binary)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  bufsize=1, cwd=run_dir)
        self.q: queue.Queue = queue.Queue()
        self.lines: list[str] = []
        threading.Thread(target=self._reader, daemon=True).start()
        self.options = {"Threads": 1, "USI_Hash": 256, "EvalDir": str(eval_dir), "USI_OwnBook": "false",
                        "BookFile": "no_book", "FV_SCALE": 16, "PvInterval": 0}
        self.options.update(options or {})

    def _reader(self) -> None:
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def send(self, text: str) -> None:
        try:
            self.p.stdin.write(text + "\n")
            self.p.stdin.flush()
        except BrokenPipeError as e:
            raise EngineError(f"{self.name}: engine is gone") from e

    def readline(self, timeout: float) -> str:
        try:
            line = self.q.get(timeout=timeout)
        except queue.Empty as e:
            raise EngineError(f"{self.name}: no output for {timeout} s") from e
        if line is None:
            raise EngineError(f"{self.name}: engine exited (rc={self.p.wait()})")
        self.lines.append(line)
        return line

    def read_until(self, pred, timeout: float = 120.0) -> list[str]:
        out = []
        while True:
            line = self.readline(timeout)
            out.append(line)
            if pred(line):
                return out

    def start(self) -> list[str]:
        self.send("usi")
        self.read_until(lambda l: l == "usiok", 30)
        for k, v in self.options.items():
            self.send(f"setoption name {k} value {v}")
        return self.isready()

    def isready(self) -> list[str]:
        self.send("isready")
        return self.read_until(lambda l: l == "readyok", 180)

    def go_nodes(self, sfen: str, nodes: int) -> dict:
        """置換表を消してから (isready), 1 局面を決まったノード数で読む。"""
        self.isready()
        self.send("usinewgame")
        self.send(f"position sfen {sfen}")
        t0 = time.perf_counter()
        self.send(f"go nodes {nodes}")
        lines = self.read_until(lambda l: l.startswith("bestmove"), 600)
        wall = time.perf_counter() - t0
        infos = [parse_info(l) for l in lines if l.startswith("info ") and " pv " in l + " "]
        last = infos[-1] if infos else {}
        return dict(bestmove=lines[-1].split()[1], score=last.get("score"), nodes=last.get("nodes"),
                    time_ms=last.get("time"), wall=wall, n_info=len(infos),
                    info_sha=hashlib.sha256(json.dumps([[i.get(k) for k in ("depth", "seldepth", "score", "nodes", "pv")]
                                                        for i in infos]).encode()).hexdigest()[:16])

    def quit(self) -> int:
        try:
            self.send("quit")
        except EngineError:
            pass
        try:
            return self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()                      # 自分が起こした子だけ, PID で止める
            return self.p.wait()


def parse_info(line: str) -> dict:
    t = line.split()
    out: dict = {}
    i = 1
    while i < len(t):
        k = t[i]
        if k in ("depth", "seldepth", "nodes", "nps", "time", "hashfull", "multipv"):
            out[k] = int(t[i + 1])
            i += 2
        elif k == "score":
            s = f"{t[i + 1]} {t[i + 2]}"
            i += 3
            if i < len(t) and t[i] in ("lowerbound", "upperbound"):
                s += " " + t[i]
                i += 1
            out["score"] = s
        elif k == "pv":
            out["pv"] = " ".join(t[i + 1:])
            break
        else:
            i += 1
    return out


def parse_pb8(engine: Engine, line: str) -> dict:
    """ "pb8 z=<int> stack=<int> z_scratch=<int> [verify_checks=<int> verify_mismatches=<int>]" """
    f = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
    if not {"z", "stack", "z_scratch"} <= set(f):
        raise EngineError(f"{engine.name}: unexpected reply {line!r}")
    return {k: int(v) for k, v in f.items()}


def query(engine: Engine, position_cmds: list[str], with_eval: bool = False) -> list[tuple]:
    """局面ごとに "pb8" (と "e") を送り, (z, 組) か (z, 組, 評価値) を返す。

    z は評価に使う値 (Accumulator に持っている和), z_scratch は全部の駒について数え直した値。
    1 つでも食い違えば止まる (どちらも手本と比べたことにするため)。"""
    out: list[tuple] = []
    for start in range(0, len(position_cmds), 1000):
        chunk = position_cmds[start:start + 1000]
        engine.send("\n".join(c + "\npb8" + ("\ne" if with_eval else "") for c in chunk))
        for c in chunk:
            f = parse_pb8(engine, engine.read_until(lambda l: l.startswith("pb8 "), 60)[-1])
            if f["z"] != f["z_scratch"]:
                raise EngineError(f"{engine.name}: z={f['z']} but z_scratch={f['z_scratch']} at {c!r}")
            rec = (f["z"], f["stack"])
            if with_eval:
                ev = engine.read_until(lambda l: l.startswith("eval = "), 60)[-1]
                rec += (int(ev.split("=")[1]),)
            out.append(rec)
    return out


# ---------------------------------------------------------------- 確かめ用のフォルダ

def progress_spread(progress):
    """8 組すべてに局面が散るくらいの大きさの乱数の係数 (和の標準偏差が境目の幅くらい)。"""
    import numpy as np
    return np.random.default_rng(SEED * 1000 + 1).integers(-30000, 30001, size=progress.N_COEF, dtype=np.int32)


def progress_wide(progress):
    """係数の大きさの上の端 (約 2^24) の乱数。和が int32 の端に近づいても合うことを確かめる。"""
    import numpy as np
    return np.random.default_rng(SEED * 1000 + 2).integers(-(1 << 24), (1 << 24) + 1, size=progress.N_COEF,
                                                           dtype=np.int32)


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)                      # 作業フォルダの中どうしだけ (元の eval_dirs には張らない)
    except OSError:
        shutil.copyfile(src, dst)


def stack_nn(src: Path, dst: Path, shifts: dict[int, int] | None = None) -> None:
    cmd = [sys.executable, str(HERE / "stack_nn.py"), str(src), str(dst), "--stacks", str(N_STACKS)]
    for k, d in (shifts or {}).items():
        cmd += ["--bias-shift", f"{k}:{d}"]
    print(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip())


def fixtures(_args) -> int:
    progress = import_progress()
    import numpy as np
    EVALS.mkdir(parents=True, exist_ok=True)
    src = SRC_EVAL / "nn.bin"
    src_sha = sha256_file(src)

    def d(name: str) -> Path:
        p = EVALS / name
        p.mkdir(exist_ok=True)
        return p

    base = d("base") / "nn.bin"                 # 元の nn.bin の写し (1 組)
    if not base.exists() or sha256_file(base) != src_sha:
        shutil.copyfile(src, base)
    assert sha256_file(src) == src_sha == sha256_file(base)

    same = d("same8_spread") / "nn.bin"         # 同じ後ろの層を 8 組
    stack_nn(base, same)
    spread = d("same8_spread") / "progress.bin"
    progress.save(str(spread), progress_spread(progress), N_STACKS)

    link_or_copy(same, d("same8_wide") / "nn.bin")
    progress.save(str(d("same8_wide") / "progress.bin"), progress_wide(progress), N_STACKS)

    # 係数がすべて 0 (z はいつも 0 で, いつも同じ組)。速さの測定で, 組を切り替えない場合の比を見る。
    link_or_copy(same, d("same8_zero") / "nn.bin")
    progress.save(str(d("same8_zero") / "progress.bin"), np.zeros(progress.N_COEF, dtype=np.int32), N_STACKS)

    # 学習した本物の progress.bin (あれば写す。元のファイルは読むだけ)。境目は等分とは限らない。
    real_info = None
    if REAL_PROGRESS.exists():
        link_or_copy(same, d("same8_real") / "nn.bin")
        shutil.copyfile(REAL_PROGRESS, d("same8_real") / "progress.bin")
        r_coef, r_thr = progress.load(str(d("same8_real") / "progress.bin"))
        real_info = dict(src=str(REAL_PROGRESS), sha256=sha256_file(d("same8_real") / "progress.bin"),
                         thresholds=[int(x) for x in r_thr], coef_range=[int(r_coef.min()), int(r_coef.max())])
    elif (EVALS / "same8_real").exists():
        shutil.rmtree(EVALS / "same8_real")

    stack_nn(base, d("shift_one") / "nn.bin", {SHIFT_ONE[0]: SHIFT_ONE[1]})
    link_or_copy(spread, d("shift_one") / "progress.bin")
    stack_nn(base, d("shift_all") / "nn.bin", SHIFT_ALL)
    link_or_copy(spread, d("shift_all") / "progress.bin")

    # T-e: progress.bin がない・壊れている。nn.bin は正しい 8 組。
    good = spread.read_bytes()
    n_thr = N_STACKS - 1
    bad: dict[str, bytes | None] = {
        "bad_missing": None,
        "bad_empty": b"",
        "bad_magic": b"XPRG" + good[4:],
        "bad_version": good[:4] + (2).to_bytes(4, "little") + good[8:],
        "bad_ncoef": good[:12] + (progress.N_COEF - 1).to_bytes(4, "little") + good[16:],
        "bad_truncated": good[:-4],
        "bad_trailing": good + b"\0\0\0\0",
        "bad_header_only": good[:16],
        # 境目の 3 番目と 4 番目を入れ替える (昇順でなくなる)
        "bad_thresholds": good[:16 + 8] + good[16 + 12:16 + 16] + good[16 + 8:16 + 12] + good[16 + 16:],
    }
    for name, content in bad.items():
        link_or_copy(same, d(name) / "nn.bin")
        f = d(name) / "progress.bin"
        if f.exists():
            f.unlink()
        if content is not None:
            f.write_bytes(content)
    # 形は正しいが 4 組用の progress.bin
    link_or_copy(same, d("bad_nstacks4") / "nn.bin")
    progress.save(str(d("bad_nstacks4") / "progress.bin"), progress_spread(progress), 4)
    # nn.bin が 1 組のまま (progress.bin は正しい)
    link_or_copy(base, d("bad_nn_single") / "nn.bin")
    link_or_copy(spread, d("bad_nn_single") / "progress.bin")

    coef, thr = progress.load(str(spread))
    info = dict(src_nn=str(src), src_nn_sha256=src_sha, same8_nn_sha256=sha256_file(same),
                progress_spread_sha256=sha256_file(spread),
                progress_wide_sha256=sha256_file(EVALS / "same8_wide/progress.bin"),
                thresholds=[int(x) for x in thr], spread_coef_range=[int(coef.min()), int(coef.max())],
                shift_one=list(SHIFT_ONE), shift_all=SHIFT_ALL, real_progress=real_info,
                trainer_progress_py_sha256=sha256_file(TRAINER_ROOT / "trainer/progress.py"),
                trainer_root=str(TRAINER_ROOT), numpy=np.__version__)
    write_json("fixtures.json", info)
    print(f"FIXTURES dir={EVALS} src_nn_sha256={src_sha[:16]} thresholds={info['thresholds']}")
    if real_info:
        print(f"FIXTURES real progress.bin sha256={real_info['sha256'][:16]} thresholds={real_info['thresholds']} "
              f"coef_range={real_info['coef_range']}")
    else:
        print(f"FIXTURES real progress.bin not found ({REAL_PROGRESS}); the same8_real checks are skipped")
    return 0


def have_real() -> bool:
    return (EVALS / "same8_real/progress.bin").exists()


def cleanup(_args) -> int:
    """nn.bin の写し (1 つ 128MB) を消す。progress.bin と結果は残す。fixtures で作り直せる。"""
    n = 0
    for f in sorted(EVALS.glob("*/nn.bin")):
        f.unlink()
        n += 1
    print(f"CLEANUP removed {n} nn.bin under {EVALS}")
    return 0


# ---------------------------------------------------------------- T-a 探索が変わっていない

def ta(args) -> int:
    sfens = ledger_sfens()[:args.positions] if args.positions else ledger_sfens()
    arms = [("unpatched", UNPATCHED, EVALS / "base"),
            ("patched_base", PATCHED_BASE, EVALS / "base"),
            ("pb8_same8_spread", PB8, EVALS / "same8_spread"),
            ("pb8_same8_wide", PB8, EVALS / "same8_wide"),
            ("pb8_simple_same8_spread", PB8_SIMPLE, EVALS / "same8_spread")]
    if have_real():
        arms.append(("pb8_same8_real", PB8, EVALS / "same8_real"))
    results: dict[str, list] = {}

    def run(i: int, name: str, binary: Path, eval_dir: Path) -> None:
        e = Engine(binary, eval_dir, CPUS[i % len(CPUS)], name=name)
        e.start()
        results[name] = [e.go_nodes(s, args.nodes) for s in sfens]
        e.quit()

    threads = [threading.Thread(target=run, args=(i, *arm)) for i, arm in enumerate(arms)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if set(results) != {a[0] for a in arms}:
        raise SystemExit(f"TA an engine failed: got {sorted(results)}")

    ref = results["unpatched"]
    summary = dict(test="T-a", positions=len(sfens), nodes_limit=args.nodes, hash_mb=256, threads=1,
                   total_nodes_unpatched=sum(r["nodes"] or 0 for r in ref),
                   binaries={n: dict(path=str(b), sha256=sha256_file(b)) for n, b, _ in arms}, arms={})
    ok = True
    for name, _, _ in arms[1:]:
        cmp = dict(bestmove=0, score=0, nodes=0, info_sequence=0)
        diffs = []
        for s, a, b in zip(sfens, ref, results[name]):
            same = dict(bestmove=a["bestmove"] == b["bestmove"], score=a["score"] == b["score"],
                        nodes=a["nodes"] == b["nodes"],
                        info_sequence=a["info_sha"] == b["info_sha"] and a["n_info"] == b["n_info"])
            for k, v in same.items():
                cmp[k] += int(v)
            if not all(same.values()):
                diffs.append(dict(sfen=s, unpatched=a, other=b))
        summary["arms"][name] = dict(identical=cmp, differing_positions=len(diffs), examples=diffs[:5])
        ok = ok and not diffs
        print(f"TA {name} vs unpatched: positions={len(sfens)} identical bestmove={cmp['bestmove']} "
              f"score={cmp['score']} nodes={cmp['nodes']} info_sequence={cmp['info_sequence']}")
    summary["rows"] = [dict(sfen=s, **{k: r[k] for k in ("bestmove", "score", "nodes", "n_info")})
                       for s, r in zip(sfens, ref)]
    summary["pass"] = ok
    write_json("ta.json", summary)
    print(f"TA total_nodes={summary['total_nodes_unpatched']} pass={ok}")
    return 0 if ok else 1


# ---------------------------------------------------------------- T-b 組の番号

def game_positions(n_games: int) -> tuple[list[str], list[Path]]:
    files = sample_games(n_games)
    seen: dict[str, None] = {}
    for f in files:
        for row in json.load(open(f))["rows"]:
            seen.setdefault(row["sfen"], None)
    return list(seen), files


def tb(args) -> int:
    progress = import_progress()
    import cshogi
    import numpy as np
    sfens, files = game_positions(args.games)
    ledger = ledger_sfens()
    summary: dict = dict(test="T-b", games=len(files), unique_game_positions=len(sfens),
                         ledger_positions=len(ledger), odd_positions=len(ODD_SFENS), sets={})
    ok = True
    sets = ["same8_spread", "same8_wide"] + (["same8_real"] if have_real() else [])
    summary["real_progress_checked"] = have_real()
    for set_name in sets:
        eval_dir = EVALS / set_name
        coef, thr = progress.load(str(eval_dir / "progress.bin"))
        summary.setdefault("progress_files", {})[set_name] = dict(
            sha256=sha256_file(eval_dir / "progress.bin"), thresholds=[int(x) for x in thr],
            coef_range=[int(coef.min()), int(coef.max())])
        e = Engine(PB8, eval_dir, CPUS[0], name=f"pb8/{set_name}")
        e.start()

        def ref_z(board) -> int:
            return progress.z_from_board(board, coef)

        def compare(label: str, cmds: list[str], want_z: list[int]) -> dict:
            got = query(e, cmds)
            want_s = [int(x) for x in progress.bucket_of(np.array(want_z, dtype=np.int64), thr)]
            bad_z = sum(g[0] != w for g, w in zip(got, want_z))
            bad_s = sum(g[1] != w for g, w in zip(got, want_s))
            dist = [sum(1 for g in got if g[1] == k) for k in range(N_STACKS)]
            zs = [g[0] for g in got]
            ex = [dict(cmd=c, engine=list(g), python=[wz, ws])
                  for c, g, wz, ws in zip(cmds, got, want_z, want_s) if g != (wz, ws)][:5]
            print(f"TB {set_name} {label}: positions={len(cmds)} z_mismatch={bad_z} stack_mismatch={bad_s} "
                  f"stacks_seen={dist} z_range=[{min(zs)},{max(zs)}]")
            return dict(positions=len(cmds), z_mismatch=bad_z, stack_mismatch=bad_s, stack_counts=dist,
                        z_min=min(zs), z_max=max(zs), examples=ex)

        res = {}
        # (1) 自己対局の局面を sfen で置く
        res["game_sfen"] = compare("game_sfen", [f"position sfen {s}" for s in sfens],
                                   [ref_z(cshogi.Board(s)) for s in sfens])
        # (2) floodgate の反省局面
        res["ledger_sfen"] = compare("ledger_sfen", [f"position sfen {s}" for s in ledger],
                                     [ref_z(cshogi.Board(s)) for s in ledger])
        # (3) 駒落ちなど, 駒が 40 枚そろっていない局面
        res["odd_sfen"] = compare("odd_sfen", [f"position sfen {s}" for s in ODD_SFENS],
                                  [ref_z(cshogi.Board(s)) for s in ODD_SFENS])
        # (4) 初手から指し手を進めて置く (探索と同じく, 駒の一覧が 1 手ずつ更新される道)
        cmds, want, skipped = [], [], 0
        for f in files[:args.replay_games]:
            g = json.load(open(f))
            board = cshogi.Board()
            g_cmds, g_want, replay = ["position startpos"], [ref_z(board)], [board.sfen()]
            for k, m in enumerate(g["moves"]):
                board.push_usi(m)
                g_cmds.append("position startpos moves " + " ".join(g["moves"][:k + 1]))
                g_want.append(ref_z(board))
                replay.append(board.sfen())
            # 記録の局面 (rows[*].sfen, ply = 何手目の前か) が, 平手から指し手を進めた局面と合う対局だけ使う
            if not all(r["ply"] < len(replay) and r["sfen"].split()[:3] == replay[r["ply"]].split()[:3]
                       for r in g["rows"]):
                skipped += 1
                continue
            cmds += g_cmds
            want += g_want
        res["game_moves"] = compare("game_moves", cmds, want)
        res["game_moves"].update(replayed_games=min(args.replay_games, len(files)) - skipped, skipped_games=skipped)
        e.quit()
        summary["sets"][set_name] = res
        ok = ok and all(r["z_mismatch"] == 0 and r["stack_mismatch"] == 0 for r in res.values())
    total = sum(r["positions"] for s in summary["sets"].values() for r in s.values())
    summary["total_comparisons"] = total
    summary["pass"] = ok
    write_json("tb.json", summary)
    print(f"TB total_comparisons={total} pass={ok}")
    return 0 if ok else 1


# ---------------------------------------------------------------- T-c 選んだ組が使われている

def trunc_div(a: int, b: int) -> int:
    q = abs(a) // b
    return q if a >= 0 else -q


def tc(args) -> int:
    progress = import_progress()
    import cshogi
    import numpy as np
    sfens, _ = game_positions(args.games)
    sfens = sorted(random.Random(SEED).sample(sfens, min(args.positions, len(sfens)))) + ledger_sfens()
    coef, thr = progress.load(str(EVALS / "same8_spread/progress.bin"))
    want_z = [progress.z_from_board(cshogi.Board(s), coef) for s in sfens]
    want_s = [int(x) for x in progress.bucket_of(np.array(want_z, dtype=np.int64), thr)]
    cmds = [f"position sfen {s}" for s in sfens]

    def run(eval_name: str, fv_scale: int) -> list[int]:
        e = Engine(PB8, EVALS / eval_name, CPUS[0], options={"FV_SCALE": fv_scale}, name=f"pb8/{eval_name}/fv{fv_scale}")
        e.start()
        got = query(e, cmds, with_eval=True)
        e.quit()
        if [g[1] for g in got] != want_s or [g[0] for g in got] != want_z:
            raise SystemExit(f"TC {eval_name}: the engine's z/stack differs from the reference")
        return [g[2] for g in got]

    raw = run("same8_spread", 1)                  # FV_SCALE 1 なので, 評価値 = 後ろの層の出力そのもの
    max_shift = max(abs(SHIFT_ONE[1]), max(abs(v) for v in SHIFT_ALL.values()))
    usable = [abs(r) + max_shift < EVAL_LIMIT for r in raw]
    summary: dict = dict(test="T-c", positions=len(sfens), usable_positions=sum(usable),
                         excluded_near_eval_limit=len(sfens) - sum(usable), eval_limit=EVAL_LIMIT,
                         stack_counts_usable=[sum(1 for s, u in zip(want_s, usable) if u and s == k)
                                              for k in range(N_STACKS)], cases={})
    ok = sum(usable) > 0 and all(summary["stack_counts_usable"])

    base16 = run("same8_spread", 16)
    bad = sum(1 for r, b, u in zip(raw, base16, usable) if u and b != trunc_div(r, 16))
    summary["cases"]["same8 fv16 = trunc(raw / 16)"] = dict(mismatch=bad)
    ok = ok and bad == 0

    for eval_name, shifts in (("shift_one", {SHIFT_ONE[0]: SHIFT_ONE[1]}), ("shift_all", SHIFT_ALL)):
        for fv in (1, 16):
            got = run(eval_name, fv)
            base = raw if fv == 1 else base16
            per_stack = []
            mismatch = 0
            for k in range(N_STACKS):
                idx = [i for i, (s, u) in enumerate(zip(want_s, usable)) if u and s == k]
                d = shifts.get(k, 0)
                exact = sum(1 for i in idx if got[i] == trunc_div(raw[i] + d, fv))
                changed = sum(1 for i in idx if got[i] != base[i])
                mismatch += len(idx) - exact
                per_stack.append(dict(stack=k, shift=d, positions=len(idx), changed=changed, as_predicted=exact))
            # FV_SCALE 1 なら, ずらした組の局面はすべて変わり, ほかの組は 1 つも変わらないはず
            wrong_change = sum(p["changed"] for p in per_stack if p["shift"] == 0)
            unchanged_target = sum(p["positions"] - p["changed"] for p in per_stack if p["shift"] != 0) if fv == 1 else 0
            summary["cases"][f"{eval_name} fv{fv}"] = dict(shifts=shifts, mismatch=mismatch,
                                                           changed_in_unshifted_stacks=wrong_change,
                                                           unchanged_in_shifted_stacks=unchanged_target,
                                                           per_stack=per_stack)
            ok = ok and mismatch == 0 and wrong_change == 0 and unchanged_target == 0
            print(f"TC {eval_name} FV_SCALE={fv}: mismatch={mismatch} changed_in_unshifted_stacks={wrong_change} "
                  f"unchanged_in_shifted_stacks={unchanged_target} "
                  f"changed/positions per stack={[(p['changed'], p['positions']) for p in per_stack]}")
    summary["pass"] = ok
    write_json("tc.json", summary)
    print(f"TC positions={len(sfens)} usable={sum(usable)} pass={ok}")
    return 0 if ok else 1


# ---------------------------------------------------------------- T-d 速さ

def td(args) -> int:
    all_sfens = ledger_sfens()
    step = max(1, len(all_sfens) // args.positions)
    sfens = all_sfens[::step][:args.positions]
    # 組の選ばれ方で速さが変わりうる (後ろの層 8 組は合わせて約 94KB で, L1 キャッシュに入りきらない) ので,
    # 3 通りの progress.bin で測る: 本物 (近い局面は同じ組になりやすい), 係数 0 (いつも同じ組),
    # 乱数 (局面ごとにばらばらの組。いちばん不利)。
    arms = [("unpatched", UNPATCHED, EVALS / "base")]
    if have_real():
        arms.append(("pb8_same8_real", PB8, EVALS / "same8_real"))
    arms += [("pb8_same8_zero", PB8, EVALS / "same8_zero"),
             ("pb8_same8_spread", PB8, EVALS / "same8_spread"),
             ("pb8_simple_same8_spread", PB8_SIMPLE, EVALS / "same8_spread"),
             ("patched_base", PATCHED_BASE, EVALS / "base")]
    for spec in args.extra_arm:                             # 調べもの用: 名前=バイナリ:評価関数フォルダの名前
        name, rest = spec.split("=", 1)
        binary, eval_name = rest.rsplit(":", 1)
        arms.append((name, Path(binary), EVALS / eval_name))
    if args.arms:
        keep = set(args.arms.split(",")) | {"unpatched"}
        arms = [a for a in arms if a[0] in keep]
    # 同じ CPU 1 つに全部のエンジンを置き, 1 局面ごとに腕を替えて交互に測る (止まっているエンジンは CPU を
    # 使わない)。ぶれの元は 2 つある:
    #   (1) この PC ではほかの仕事も同じ CPU の集まりで動いていて, 腕ごとにまとめて測ると 2 割ぶれることがある
    #       → 1 局面ごとに交互に測る。
    #   (2) 同じバイナリでも, 起こしたプロセスごとに速さが約 1% 違う (メモリの置かれ方など。繰り返しても同じ
    #       向きにずれる) → 繰り返しのたびにエンジンを起こし直し, 繰り返しごとの比の中央値を主にする。
    # 局面ごとに「繰り返しの中でいちばん短い時間」を取った比 (best) も残す。
    cpu = args.cpu
    names = [a[0] for a in arms]
    wall = {n: [[] for _ in sfens] for n in names}          # [腕][局面] -> 繰り返しごとの秒
    nodes = {n: [None] * len(sfens) for n in names}
    loads = []
    for rep in range(args.reps):
        engines = {}
        for name, binary, eval_dir in arms:
            engines[name] = Engine(binary, eval_dir, cpu, name=name)
            engines[name].start()
        loads.append(loadavg())
        for pi, s in enumerate(sfens):
            k = (rep + pi) % len(names)                     # 測る順も回す
            for name in names[k:] + names[:k]:
                r = engines[name].go_nodes(s, args.nodes)
                wall[name][pi].append(r["wall"])
                if nodes[name][pi] not in (None, r["nodes"]):
                    raise SystemExit(f"TD {name}: node count changed between repetitions at position {pi}")
                nodes[name][pi] = r["nodes"]
        for e in engines.values():
            e.quit()
        print(f"TD rep={rep} loadavg={loads[-1]} " + " ".join(
            f"{n}={sum(nodes[n]) / sum(w[rep] for w in wall[n]):.0f}" for n in names))

    def med(xs: list[float]) -> float:
        xs = sorted(xs)
        return xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2

    total_nodes = {n: sum(nodes[n]) for n in names}
    nps_best = {n: total_nodes[n] / sum(min(w) for w in wall[n]) for n in names}
    nps_med = {n: total_nodes[n] / sum(med(w) for w in wall[n]) for n in names}
    nps_rep = {n: [total_nodes[n] / sum(w[rep] for w in wall[n]) for rep in range(args.reps)] for n in names}
    summary: dict = dict(test="T-d", positions=len(sfens), nodes_limit=args.nodes, reps=args.reps, cpu=cpu,
                         threads=1, loadavg_per_rep=loads, total_nodes=total_nodes["unpatched"],
                         nps_best={n: round(v) for n, v in nps_best.items()},
                         nps_median={n: round(v) for n, v in nps_med.items()},
                         nps_per_rep={n: [round(v) for v in vs] for n, vs in nps_rep.items()},
                         wall_seconds=wall, ratios={})
    print(f"TD positions={len(sfens)} nodes={total_nodes['unpatched']} cpu={cpu} reps={args.reps} "
          f"unpatched nps best={nps_best['unpatched']:.0f} median={nps_med['unpatched']:.0f}")
    for name in names[1:]:
        same_nodes = nodes[name] == nodes["unpatched"]
        per_rep = [round(a / b, 4) for a, b in zip(nps_rep[name], nps_rep["unpatched"])]
        summary["ratios"][name] = dict(rep_median=round(med(per_rep), 4), rep_min=min(per_rep), rep_max=max(per_rep),
                                       best=round(nps_best[name] / nps_best["unpatched"], 4),
                                       per_rep=per_rep, same_nodes=same_nodes)
        print(f"TD NPS ratio {name}/unpatched: median of {args.reps} reps={summary['ratios'][name]['rep_median']:.4f} "
              f"(min {min(per_rep):.4f}, max {max(per_rep):.4f}) best-time ratio={summary['ratios'][name]['best']:.4f} "
              f"per_rep={per_rep} same_nodes={same_nodes}")
    write_json(args.out, summary)
    return 0


# ---------------------------------------------------------------- T-e 読み込みを拒む

def te(_args) -> int:
    cases = [("good (same8_spread)", PB8, "same8_spread", True)]
    if have_real():
        cases.append(("good (same8_real, thresholds from the file)", PB8, "same8_real", True))
    cases += [(n, PB8, n, False) for n in ("bad_missing", "bad_empty", "bad_magic", "bad_version", "bad_nstacks4",
                                           "bad_ncoef", "bad_truncated", "bad_trailing", "bad_header_only",
                                           "bad_thresholds", "bad_nn_single")]
    # 逆向き: 無改変のビルドは 8 組の nn.bin を読まない (古いビルドが黙って 1 組目だけで動くことはない)
    cases += [("unpatched + 8-stack nn.bin", UNPATCHED, "same8_spread", False),
              ("patched_base + 8-stack nn.bin", PATCHED_BASE, "same8_spread", False)]
    rows = []
    ok = True
    for label, binary, eval_name, want_ready in cases:
        e = Engine(binary, EVALS / eval_name, CPUS[0], name=label)
        t0 = time.perf_counter()
        try:
            e.start()
            ready = True
        except EngineError:
            ready = False
        rc = e.quit() if ready else e.p.wait(timeout=30)
        msgs = [l for l in e.lines if "rror" in l or "progress" in l or "failed" in l]
        good = (ready == want_ready) and (ready or rc != 0)
        ok = ok and good
        rows.append(dict(case=label, readyok=ready, exit_code=rc, expected_readyok=want_ready, ok=good,
                         seconds=round(time.perf_counter() - t0, 1), messages=msgs))
        print(f"TE {label}: readyok={ready} exit_code={rc} ok={good}")
        for m in msgs:
            print(f"     {m}")
    write_json("te.json", dict(test="T-e", cases=rows, **{"pass": ok}))
    print(f"TE cases={len(rows)} pass={ok}")
    return 0 if ok else 1


# ---------------------------------------------------------------- T-f 探索の中の差分更新

def tf(args) -> int:
    """確認用のビルド (NNUE_PROGRESS_STACKS_VERIFY) で探索する。このビルドは, 評価のたびに
    「差分更新で持っている z」と「全部の駒について数え直した z」を比べて, 回数と食い違いを数える。"""
    sfens = ledger_sfens()[:args.positions] if args.positions else ledger_sfens()
    sets = ["same8_spread", "same8_wide"] + (["same8_real"] if have_real() else [])
    results: dict[str, dict] = {}

    def run(i: int, name: str, binary: Path, eval_dir: Path) -> None:
        e = Engine(binary, eval_dir, CPUS[i % len(CPUS)], name=name)
        e.start()
        rs = [e.go_nodes(s, args.nodes) for s in sfens]
        res = dict(nodes=sum(r["nodes"] or 0 for r in rs),
                   rows=[[r["bestmove"], r["score"], r["nodes"]] for r in rs])
        if binary == PB8_VERIFY:
            e.send("position startpos\npb8")
            f = parse_pb8(e, e.read_until(lambda l: l.startswith("pb8 "), 60)[-1])
            res.update(verify_checks=f.get("verify_checks"), verify_mismatches=f.get("verify_mismatches"),
                       mismatch_lines=[l for l in e.lines if "verify mismatch" in l][:5])
        e.quit()
        results[name] = res

    arms = [("unpatched", UNPATCHED, EVALS / "base")] + [(f"verify/{s}", PB8_VERIFY, EVALS / s) for s in sets]
    threads = [threading.Thread(target=run, args=(i, *arm)) for i, arm in enumerate(arms)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if set(results) != {a[0] for a in arms}:
        raise SystemExit(f"TF an engine failed: got {sorted(results)}")
    ok = True
    summary: dict = dict(test="T-f", positions=len(sfens), nodes_limit=args.nodes,
                         binary=dict(path=str(PB8_VERIFY), sha256=sha256_file(PB8_VERIFY)), sets={})
    for s in sets:
        r = results[f"verify/{s}"]
        same_search = r["rows"] == results["unpatched"]["rows"]
        good = (r["verify_checks"] or 0) > 0 and r["verify_mismatches"] == 0 and same_search
        ok = ok and good
        summary["sets"][s] = dict(nodes=r["nodes"], verify_checks=r["verify_checks"],
                                  verify_mismatches=r["verify_mismatches"], mismatch_lines=r["mismatch_lines"],
                                  same_search_as_unpatched=same_search)
        print(f"TF {s}: positions={len(sfens)} nodes={r['nodes']} verify_checks={r['verify_checks']} "
              f"verify_mismatches={r['verify_mismatches']} same_search_as_unpatched={same_search}")
    summary["pass"] = ok
    write_json("tf.json", summary)
    print(f"TF pass={ok}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fixtures")
    p = sub.add_parser("ta")
    p.add_argument("--nodes", type=int, default=200000)
    p.add_argument("--positions", type=int, default=0, help="0 = 台帳の全局面")
    p = sub.add_parser("tb")
    p.add_argument("--games", type=int, default=300)
    p.add_argument("--replay-games", type=int, default=60)
    p = sub.add_parser("tc")
    p.add_argument("--games", type=int, default=300)
    p.add_argument("--positions", type=int, default=6000)
    p = sub.add_parser("td")
    p.add_argument("--nodes", type=int, default=1000000)
    p.add_argument("--positions", type=int, default=10)
    p.add_argument("--reps", type=int, default=8, help="繰り返しの数 (繰り返しのたびにエンジンを起こし直す)")
    p.add_argument("--cpu", default="6")
    p.add_argument("--out", default="td.json")
    p.add_argument("--arms", default="", help="測る腕の名前 (カンマ区切り)。空なら全部。unpatched はいつも入る")
    p.add_argument("--extra-arm", action="append", default=[], metavar="NAME=BINARY:EVAL",
                   help="調べもの用に腕を足す (EVAL は作業フォルダの evals/ の下の名前)")
    sub.add_parser("te")
    p = sub.add_parser("tf")
    p.add_argument("--nodes", type=int, default=200000)
    p.add_argument("--positions", type=int, default=0, help="0 = 台帳の全局面")
    sub.add_parser("all")
    sub.add_parser("cleanup")
    args = ap.parse_args()
    funcs = {"fixtures": fixtures, "ta": ta, "tb": tb, "tc": tc, "td": td, "te": te, "tf": tf, "cleanup": cleanup}
    if args.cmd == "all":
        rc = 0
        for name in ("fixtures", "te", "tb", "tc", "tf", "ta", "td"):
            rc |= funcs[name](ap.parse_args([name]))
        return rc
    return funcs[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
