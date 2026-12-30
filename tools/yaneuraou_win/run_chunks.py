#!/usr/bin/env python3
"""Dell (Windows) の中で, 対局の進行役 (binbo-shogi.exe yane-vs-yane-ex) を何本か同時に流す。

  python run_chunks.py --runner <binbo-shogi.exe> --dir <置き場> --out <出力フォルダ> --par 8 --games 100 \
      [--cand task279_fin_c64x4-fx] [--hash 128] <物差し:種> [...]
      物差し = tanuki (5.6 万ノード) | aoba (2 万) | micro (2.2 万)。種 = 進行役の --seed。

置き場 (--dir) には, tools/yaneuraou_win/ のビルドの名前で実行ファイル (wide-win-avx2.exe, std-win-avx2.exe,
aoba-win-avx2.exe, micro-win-avx2.exe) と eval\\<名前>\\nn.bin が並んでいること。
出力は <出力フォルダ>\\<物差し>_seed<種>_n<局数>.tsv (進行役の出力そのまま。書いている間は .part)。同じ名前があれば止まる。

読む量を変える・評価関数を本ごとに変える使い方 (2026-11-24 に足した):
  本の書き方を <物差し:種:候補の評価関数の名前> にすると, その本だけ候補の評価関数を替えられる。
  出力の名前は <候補>__<物差し>_x<倍率>_seed<種>_n<局数>.tsv になる。
  --node-mult M      候補も物差しも, ノード数を判定の M 倍にする (既定 1)
  --chunks-file F    本の一覧をファイルから読む (1 行に 1 本, # の行は飛ばす。並びの順に起こす)
  --resume           出力がもうある本は飛ばし, 残りだけ流す (途中で止まったあとの続き。.part は .part.old<番号> に名前を変えて残す)
  --no-start-after "YYYY-MM-DD HH:MM"   その時刻 (Dell の時計) を過ぎたら新しい本を起こさない (動いている本は最後まで指す)
始めに, 使う実行ファイルと評価関数と本の一覧の sha256 を CHUNKS_FILE の行に書く。
1 本は「進行役の終了コード 0, status=ok, 対局の行の数 = 局数」のときだけ .tsv になる (そうでなければ .part のまま, fail に数える)。
1 本を起こすたびに CHUNK_START <本> <時刻> を書く (時刻は起こしたあとの時計。締め切りのあとに起こした本が無いことを, あとからログで見られる)。
--resume のときは, もう出力のある本を CHUNK_ALREADY <本> の行に書く (CHUNKS_START の前)。
60 秒ごとにメモリの空きを 1 行 (CHUNKS_MEM), 1 本終わるたびに 1 行 (CHUNK_DONE), 最後に CHUNKS_DONE を標準出力に書く。
長い仕事は detach.py で起こす (SSH を切っても続く)。待つ側は CHUNKS_DONE (か detach.py の DETACHED_DONE) を見る。
勝敗は読まない・出さない (進行役の出力の終わりの status= の行だけ見る)。標準ライブラリだけ。Linux でも動く。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ENGINES = {  # 名前: (実行ファイル, 評価関数のフォルダ, ノード数)
    "tanuki": ("std-win-avx2.exe", "tanuki", 56000),
    "aoba": ("aoba-win-avx2.exe", "aoba", 20000),
    "micro": ("micro-win-avx2.exe", "micro", 22000),
}
CAND_EXE, CAND_NODES = "wide-win-avx2.exe", 100000


def mem_available_mb() -> float:
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + \
                       [(n, ctypes.c_uint64) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                       "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                       "ullAvailExtendedVirtual")]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2**20
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def status_of(path: str) -> str:
    last = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("status="):
                last = line.strip()
    return last or "status=missing"


def game_rows(path: str) -> int:
    """対局の行の数 (1 列目が数字の行)。中身は読まない。"""
    n = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.split("\t", 1)[0].isdigit():
                n += 1
    return n


def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--par", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--cand", default="task279_fin_c64x4-fx")
    ap.add_argument("--hash", type=int, default=128)
    ap.add_argument("--moves", action="store_true",
                    help="進行役が送った局面とエンジンが返した指し手を moves_<物差し>_seed<種>.{a,b} に写す (usi_tee.py を挟む。"
                         "1 手ごとの照らし用。少し遅くなる)")
    ap.add_argument("--node-mult", type=int, default=1)
    ap.add_argument("--chunks-file", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-start-after", default="", metavar="YYYY-MM-DD HH:MM")
    ap.add_argument("--test-spawn-delay", type=float, default=0.0, help="テスト用: 締め切りを見てから起こすまでに待つ秒")
    ap.add_argument("--tick", type=float, default=2.0, help="見回りの間隔の秒 (既定 2。起こす間隔はその半分。テスト用に短くできる)")
    ap.add_argument("chunks", nargs="*")
    a = ap.parse_args()
    if a.par < 1 or a.par > 12:
        raise SystemExit("--par must be 1..12 (Dell: 12 threads at most)")
    if a.node_mult < 1:
        raise SystemExit("--node-mult must be >= 1")
    specs = list(a.chunks)
    if a.chunks_file:
        with open(a.chunks_file, encoding="utf-8") as f:
            specs += [x.strip() for x in f if x.strip() and not x.startswith("#")]
    if not specs:
        raise SystemExit("no chunks (give <ruler>:<seed>[:<cand>] ... or --chunks-file)")
    if len(set(specs)) != len(specs):
        raise SystemExit("the same chunk is listed twice")
    stop_at = None
    if a.no_start_after:                                   # 秒まで書いてもよい (テスト用)
        fmt = "%Y-%m-%d %H:%M:%S" if a.no_start_after.count(":") == 2 else "%Y-%m-%d %H:%M"
        stop_at = time.mktime(time.strptime(a.no_start_after, fmt))
    d = os.path.abspath(a.dir)
    os.makedirs(a.out, exist_ok=True)
    out_dir = os.path.abspath(a.out)

    def engine_path(side: str, exe: str) -> str:
        """--moves のときは, usi_tee.py を挟む包み (Windows は .cmd, ほかは .sh) を作ってその道を返す。"""
        real = os.path.join(d, exe)
        if not a.moves:
            return real
        tee = os.path.join(os.path.dirname(os.path.abspath(__file__)), "usi_tee.py")
        wrap_dir = os.path.join(out_dir, "wrap")
        os.makedirs(wrap_dir, exist_ok=True)
        if os.name == "nt":
            w = os.path.join(wrap_dir, f"{side}_{exe}.cmd")
            body = f'@"{sys.executable}" "{tee}" --log "%MOVELOG%.{side}" --cwd "{d}" -- "{real}"\r\n'
        else:
            w = os.path.join(wrap_dir, f"{side}_{exe}.sh")
            body = f'#!/bin/sh\nexec "{sys.executable}" "{tee}" --log "$MOVELOG.{side}" --cwd "{d}" -- "{real}"\n'
        with open(w, "w", encoding="utf-8", newline="") as f:
            f.write(body)
        if os.name != "nt":
            os.chmod(w, 0o755)
        return w

    jobs = []
    used_files: dict[str, None] = {}
    skipped_done = 0
    already: list[str] = []
    for cs in specs:
        parts = cs.split(":")
        if len(parts) not in (2, 3) or parts[0] not in ENGINES or not parts[1].isdigit() or (len(parts) == 3 and not parts[2]):
            raise SystemExit(f"bad chunk {cs} (want tanuki|aoba|micro:<seed>[:<cand>])")
        ruler, seed = parts[0], parts[1]
        cand = parts[2] if len(parts) == 3 else a.cand
        exe, ev, nodes = ENGINES[ruler]
        if len(parts) == 3 or a.node_mult != 1:
            base = f"{cand}__{ruler}_x{a.node_mult}_seed{seed}_n{a.games}"
        else:
            base = f"{ruler}_seed{seed}_n{a.games}"
        tsv = os.path.join(out_dir, base + ".tsv")
        need = [os.path.abspath(a.runner), os.path.join(d, CAND_EXE), os.path.join(d, "eval", cand, "nn.bin"),
                os.path.join(d, exe), os.path.join(d, "eval", ev, "nn.bin")]
        for n in need:
            if not os.path.exists(n):
                raise SystemExit(f"missing: {n}")
            used_files.setdefault(n, None)
        if os.path.exists(tsv):
            if not a.resume:
                raise SystemExit(f"{tsv} exists")
            skipped_done += 1
            already.append(cs)
            continue
        if os.path.exists(tsv + ".part"):
            if not a.resume:
                raise SystemExit(f"{tsv}.part exists")
            k = 1
            while os.path.exists(f"{tsv}.part.old{k}"):
                k += 1
            os.replace(tsv + ".part", f"{tsv}.part.old{k}")          # 途中の出力は消さずに残す
        cmd = [os.path.abspath(a.runner), "yane-vs-yane-ex",
               "--a-bin", engine_path("a", CAND_EXE), "--a-eval", os.path.join(d, "eval", cand),
               "--a-nodes", str(CAND_NODES * a.node_mult),
               "--b-bin", engine_path("b", exe), "--b-eval", os.path.join(d, "eval", ev), "--b-nodes", str(nodes * a.node_mult),
               "--seed", seed, "--games", str(a.games), "--opening-plies", "6", "--max-plies", "320",
               "--isready-each-game", "1", "--a-opt", f"USI_Hash={a.hash}", "--b-opt", f"USI_Hash={a.hash}"]
        jobs.append((cs, cmd, tsv, os.path.join(out_dir, "moves_" + base)))

    for n in used_files:
        print(f"CHUNKS_FILE sha256={sha256_file(n)} {n}", flush=True)
    if a.chunks_file:
        print(f"CHUNKS_FILE sha256={sha256_file(a.chunks_file)} {os.path.abspath(a.chunks_file)}", flush=True)
    for cs in already:                                    # --resume: もう出力のある本 (起動のたびに全部書く)
        print(f"CHUNK_ALREADY {cs}", flush=True)
    print(f"CHUNKS_START chunks={len(jobs)} par={a.par} games={a.games} cand={a.cand} hash={a.hash} "
          f"node_mult={a.node_mult} already_done={skipped_done} no_start_after={a.no_start_after or '-'} "
          f"mem_avail_mb={mem_available_mb():.0f} {now()}", flush=True)
    t0 = time.time()
    pending = list(jobs)
    running: list[tuple] = []
    ok = fail = not_started = 0
    mem_min = mem_available_mb()
    next_mem = time.time() + 60
    while pending or running:
        while pending and len(running) < a.par:
            # 締め切りは 1 本起こすたびに見る (起こす直前の時計で)
            if stop_at is not None and time.time() >= stop_at:
                not_started = len(pending)
                print(f"CHUNKS_STOP_STARTING not_started={not_started} {now()}", flush=True)
                pending = []
                break
            cs, cmd, tsv, movelog = pending.pop(0)
            if a.test_spawn_delay:
                time.sleep(a.test_spawn_delay)
            f = open(tsv + ".part", "w", encoding="utf-8", newline="\n")
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, MOVELOG=movelog))
            # 起こしたあとの時計で書く (締め切りの確かめと実際の起動のあいだに時刻をまたいだら, この行の時刻が締め切り以降になる)
            late = stop_at is not None and time.time() >= stop_at
            print(f"CHUNK_START {cs}{' LATE' if late else ''} {now()}", flush=True)
            running.append((cs, p, f, tsv, time.time()))
            time.sleep(a.tick / 2)
        time.sleep(a.tick)
        for item in list(running):
            cs, p, f, tsv, ts = item
            rc = p.poll()
            if rc is None:
                continue
            f.close()
            running.remove(item)
            st = status_of(tsv + ".part")
            rows = game_rows(tsv + ".part")
            if rc == 0 and st == "status=ok" and rows == a.games:
                os.replace(tsv + ".part", tsv)
                ok += 1
            else:
                fail += 1                       # .part のまま残す (途中の出力を消さない)
            print(f"CHUNK_DONE {cs} rc={rc} {st} rows={rows} wall_s={time.time() - ts:.0f} {now()}", flush=True)
        if time.time() >= next_mem:
            m = mem_available_mb()
            mem_min = min(mem_min, m)
            print(f"CHUNKS_MEM avail_mb={m:.0f} running={len(running)} pending={len(pending)} {now()}", flush=True)
            next_mem = time.time() + 60
    print(f"CHUNKS_DONE ok={ok} fail={fail} not_started={not_started} already_done={skipped_done} "
          f"wall_s={time.time() - t0:.0f} mem_avail_min_mb={mem_min:.0f} {now()}", flush=True)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
