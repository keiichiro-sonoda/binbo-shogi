#!/usr/bin/env python3
"""Dell のノートで, 新しい採用の評価関数と前の採用を 8 倍の読む量 (X8) で比べる (事前登録 reports/dell_x8_t294.md)。

母艦で使う道具。fetch は環境変数 BINBO_LAPTOP_HOST (~/.ssh/config に書いたノートの別名) と BINBO_LAPTOP_DIR
(ノートの作業フォルダ binbo-engine の絶対パス) が要る。check も, ログの中のパスを照らすので BINBO_LAPTOP_DIR が要る。
対局そのものは Dell の中で tools/yaneuraou_win/run_chunks.py が指す (この道具は対局を起こさない)。

  python3 dd_x8.py plan [--out <フォルダ>]     本の一覧 (120 本, 決まった順) を書く。何度流しても同じ中身
  python3 dd_x8.py preflight                   組がほかの組と重ならないこと, 計画の数を確かめる (対局の前)
  python3 dd_x8.py fetch                       Dell から記録とログを引き取り, 両方の機械で sha256 を取る (中身は開かない)
  python3 dd_x8.py check                       終わったあとの点検 (ログと指紋だけを見る。対局の記録は開かない)
  $VENV_PY dd_x8.py judge                      判定 (check が通ったあと 1 回だけ。results.json があれば計算し直さない)
  $VENV_PY dd_x8.py selftest [--quick]         作り物の記録で, 計画・点検・判定の計算を確かめる

決まりは事前登録に書いてあるとおり (この道具はそれを実行するだけ):
- 腕: NEW = task294_fin_full-both-e10-fx (11/24 に採用), OLD = task279_fin_c64x4-fx (前の採用)。同じ形・同じ実行ファイル。
- 読む量: 候補 80 万ノード, tanuki- 44.8 万, AobaNNUE 16 万 (判定の 8 倍)。置換表 128MB, 序盤 6 手, 最大 320 手, 1 局ごとに isready。
- 組 dd980: 種 20980000 + 100*i (i = 0..5) の 100 局の本 6 つ分 (序盤 300 種類) を, 20 局ずつの小さい本 (種 +10*j, j = 0..4) に分けて指す。
  進行役は序盤を「種 + 局の番号 // 2」で決めるので, 20 局の本 5 つは 100 局の本 1 つと同じ序盤・同じ先後になる。
- 物差し 2 本 x 腕 2 本 x 30 = 120 本 (2,400 局)。対 = 同じ序盤の先後 2 局。物差しごとに 300 対, まとめて 600 対。
- 判定: まとめた NEW - OLD (Elo) の 95% 区間 (対を単位にしたブートストラップ 200,000 回, 種 20270930。std_frame.delta と同じ式)。
  下限 > 0 -> HELPS_AT_X8, 上限 < 0 -> HURTS_AT_X8, ほか NOT_SHOWN_AT_X8。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

NEW = "task294_fin_full-both-e10-fx"
OLD = "task279_fin_c64x4-fx"
ARMS = (NEW, OLD)
RULERS = {"tanuki": 448_000, "aoba": 160_000}      # 判定の 5.6 万 / 2 万の 8 倍
CAND_NODES = 800_000
MULT = 8
HASH_MB = 128
GAMES = 20                                          # 小さい本 1 つの局数 (序盤 10 種類)
BASE = 20_980_000
N_BIG = 6                                           # 100 局の本 6 つ分
SUBS = 5
DEADLINE = "2026-11-25 07:50"                       # これ以降は新しい本を起こさない (事前登録 4 節)
PAR = 7                                             # 同時の本数 (結果は変えない。メモリの余裕のため 8 でなく 7)
BOOTSTRAP_SAMPLES = 200_000
BOOTSTRAP_SEED = 20270930                           # t103_absolute.PAIRED_SEED と同じ
# 1 倍 (10 万ノード) の主の判定 (reports/task294_thin_full.md §9: 9,600 対)。2 つ目の読みに使う
D1_POINT, D1_LOW, D1_HIGH = 55.46, 46.21, 64.49
D1_SE = (D1_HIGH - D1_LOW) / (2 * 1.959964)
# 同じ 2 つの評価関数の, 一度も指していない組での確認 (同 §10: 800 対)。どちらも置換表は既定の 1GB
C1_POINT, C1_LOW, C1_HIGH = 33.6, 0.5, 67.8
C1_SE = (C1_HIGH - C1_LOW) / (2 * 1.959964)

# 指紋 (流す前に Dell の上のファイルと照らす)
EXPECT_SHA = {
    "binbo-shogi.exe": "3e520af384e4fd10234293fe389f6c196a849763121012815823f51dd2791293",
    "wide-win-avx2.exe": "b7a79af5f822563d11bd8585c948c18fdb9c1209c9e0991c124024aa46361d8d",
    "std-win-avx2.exe": "c9ecb665e7275d6bdde437c3ec832fccb6d82375f07e3f23cdca28b1d39da63c",
    "aoba-win-avx2.exe": "a276da94820886ef6abb7559abd62ac765c2a9b568cc843d96454f75b7341ded",
    f"eval\\{NEW}\\nn.bin": "a04a28ca9b39c3c2cedcbd9256249d460b5527fce4b5a97693830bcb99659eb8",
    f"eval\\{OLD}\\nn.bin": "b63092f42f3837d0ce4d16bdc5b85b7f8e3d5820c204a656c87ea2482e77a1c7",
    "eval\\tanuki\\nn.bin": "1141d275bceec911156801f27303dc9ff5beb24f4f59144cc069306c59e80782",
    "eval\\aoba\\nn.bin": "f8ee839ae8c08537036f23345dd5ed0416958b22425476fc60177942903219b5",
}

DELL = os.environ.get("DD_DELL") or os.environ.get("BINBO_LAPTOP_HOST", "")
DELL_DIR = os.environ.get("BINBO_LAPTOP_DIR") or "C:\\binbo-engine"
DELL_OUT = DELL_DIR + "\\out\\dd_x8"
DELL_LOG = DELL_DIR + "\\out\\dd_x8.log"
REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("DD_WORK", Path(os.environ.get("DATA_ROOT", Path.home() / "binbo-shogi-data")) / "work/dell_x8"))


def seeds() -> list[int]:
    return [BASE + 100 * i + 10 * j for i in range(N_BIG) for j in range(SUBS)]


def plan() -> list[tuple[str, int, str]]:
    """決まった順: 小さい本の種ごとに, 物差し 2 本 x 腕 2 本 (同じ序盤の 4 本が続けて動く)。"""
    return [(ruler, s, arm) for s in seeds() for ruler in RULERS for arm in ARMS]


def spec(ruler: str, seed: int, arm: str) -> str:
    return f"{ruler}:{seed}:{arm}"


def tsv_name(ruler: str, seed: int, arm: str) -> str:
    return f"{arm}__{ruler}_x{MULT}_seed{seed}_n{GAMES}.tsv"


def chunks_text() -> str:
    head = (f"# dd_x8: {NEW} と {OLD} を 8 倍の読む量で比べる。組 dd980 (種 {BASE} + 100*i + 10*j), "
            f"{len(plan())} 本 x {GAMES} 局。experiments/dell_deep/dd_x8.py plan が書いた。手で直さない\n")
    return head + "".join(spec(*p) + "\n" for p in plan())


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- plan / preflight
def cmd_plan(a) -> int:
    out = Path(a.out) if a.out else WORK
    out.mkdir(parents=True, exist_ok=True)
    text = chunks_text()
    p = out / "dd_x8_chunks.txt"
    if p.exists() and p.read_text(encoding="utf-8") != text:
        print(f"DD_PLAN NG: {p} exists with different contents (not overwriting)")
        return 1
    p.write_text(text, encoding="utf-8", newline="\n")
    print(f"DD_PLAN chunks={len(plan())} games={len(plan()) * GAMES} file={p} sha256={sha256_file(p)}")
    return 0


def opening_seeds() -> set[int]:
    return {s + k for s in seeds() for k in range(GAMES // 2)}


def cmd_preflight(_a) -> int:
    bad = []
    pl = plan()
    if len(pl) != 120 or len(set(pl)) != 120:
        bad.append(f"plan has {len(pl)} chunks")
    if len(opening_seeds()) != 300:
        bad.append(f"{len(opening_seeds())} distinct openings, want 300")
    # 100 局の本 6 つ (種 BASE + 100*i, 序盤 50 種類) とちょうど同じ序盤になっていること
    big = {BASE + 100 * i + k for i in range(N_BIG) for k in range(50)}
    if big != opening_seeds():
        bad.append("the 20-game chunks do not cover the same openings as six 100-game chunks")
    lo, hi = BASE, BASE + 100 * 8                      # spaced_set(BASE) の 8 本ぶんを丸ごと空いている範囲として見る
    # (1) リポジトリの文書とコードに, この範囲の種が出てこない (この実験のファイルは除く)
    mine = {"experiments/dell_deep/dd_x8.py", "reports/dell_x8_t294.md"}
    hits = []
    for root in ("experiments", "docs", "reports", "tools", "scripts"):
        for p in (REPO / root).rglob("*"):
            if not p.is_file() or p.suffix not in (".py", ".md", ".sh", ".txt", ".tsv", ".json") or p.stat().st_size > 5_000_000:
                continue
            rel = str(p.relative_to(REPO))
            if rel in mine:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for m in re.finditer(r"(?<![0-9])(20[0-9]{6})(?![0-9])", text):
                if lo <= int(m.group(1)) < hi:
                    hits.append(f"{rel}: {m.group(1)}")
                    break
    if hits:
        bad.append("seeds of this range appear elsewhere: " + "; ".join(hits[:5]))
    # (2) 母艦の対局の記録の名前に, この範囲の種が無い (名前だけを見る。中身は開かない)
    logs = Path(os.environ.get("LOGS_DIR", Path(os.environ.get("DATA_ROOT", Path.home() / "binbo-shogi-data")) / "logs"))
    names = [n for n in os.listdir(logs) if re.search(r"seed(20[0-9]{6})", n)
             and lo <= int(re.search(r"seed(20[0-9]{6})", n).group(1)) < hi] if logs.is_dir() else []
    if names:
        bad.append(f"{len(names)} files in {logs} already use seeds of this range")
    print(f"DD_PREFLIGHT chunks={len(pl)} games={len(pl) * GAMES} openings={len(opening_seeds())} pairs_per_ruler=300 "
          f"range=[{lo},{hi}) repo_hits={len(hits)} log_names={len(names)}")
    for b in bad:
        print("  NG " + b)
    print("DD_PREFLIGHT " + ("PASS" if not bad else "FAIL"))
    return 0 if not bad else 1


# ---------------------------------------------------------------- fetch / check
def run(cmd: list[str], timeout: int = 600) -> str:
    r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if r.returncode != 0:
        raise SystemExit(f"command failed rc={r.returncode}: {' '.join(cmd[:3])} ...")
    return r.stdout.decode("utf-8", "replace")


def remote_ps(ps: str) -> str:
    """Dell の ssh の先は cmd なので, PowerShell の式は全体を二重引用符で包んで 1 つの文字列で渡す (| を cmd に取られない)。"""
    if '"' in ps:
        raise SystemExit("the PowerShell expression must not contain a double quote")
    return f'powershell -NoProfile -ExecutionPolicy Bypass -Command "{ps}"'


def hash_listing(out_dir: str, log: str, log_name: str) -> list[str]:
    ps = (f"Get-ChildItem '{out_dir}\\*.tsv' | ForEach-Object {{ (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower() "
          f"+ '  ' + $_.Name }}; (Get-FileHash '{log}' -Algorithm SHA256).Hash.ToLower() + '  {log_name}'")
    remote = run(["ssh", DELL, remote_ps(ps)])
    return sorted(x.strip() for x in remote.replace("\r", "").split("\n") if x.strip())


def cmd_fetch(_a) -> int:
    """記録とログを引き取る。中身は開かず, ファイルごとの sha256 を Dell の上と母艦で取って並べるだけ。"""
    if not DELL or not os.environ.get("BINBO_LAPTOP_DIR"):
        raise SystemExit("DD_FETCH set BINBO_LAPTOP_HOST and BINBO_LAPTOP_DIR")
    dst = WORK / "fetched"
    dst.mkdir(parents=True, exist_ok=True)
    run(["scp", "-q", f"{DELL}:binbo-engine/out/dd_x8/*.tsv", str(dst) + "/"])
    run(["scp", "-q", f"{DELL}:binbo-engine/out/dd_x8.log", f"{DELL}:binbo-engine/out/dd_x8.log.pid", str(dst) + "/"])
    rl = hash_listing(DELL_OUT, DELL_LOG, "dd_x8.log")
    ll = sorted(f"{sha256_file(p)}  {p.name}" for p in dst.iterdir() if p.suffix == ".tsv" or p.name == "dd_x8.log")
    (WORK / "sha_on_dell.txt").write_text("\n".join(rl) + "\n", encoding="utf-8")
    (WORK / "sha_on_home.txt").write_text("\n".join(ll) + "\n", encoding="utf-8")
    print(f"DD_FETCH files_on_dell={len(rl)} files_on_home={len(ll)} same={rl == ll} dir={dst}")
    return 0 if rl == ll else 1


def kv(line: str) -> dict:
    return dict(m.groups() for m in re.finditer(r"(\w+)=(\S+)", line))


STAMP_RE = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\s*$")


def stamp(line: str) -> float:
    m = STAMP_RE.search(line)
    if not m:
        raise ValueError("no time stamp: " + line[:60])
    return time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))


def split_runs(text: str) -> list[list[str]]:
    """ログを起動ごとに分ける (DETACHED_START の行から次の DETACHED_START の前まで)。"""
    runs: list[list[str]] = []
    for line in text.replace("\r", "").split("\n"):
        if line.startswith("DETACHED_START"):
            runs.append([])
        if runs and line.strip():
            runs[-1].append(line)
    return runs


def check_log(text: str, sha_dell: list[str], sha_home: list[str], chunks_sha: str, expected_runs: int = 1,
              deadline: str = DEADLINE) -> tuple[list[str], dict]:
    """点検。対局の記録の中身は見ない (ログと指紋だけ)。戻り値: (NG の一覧, 要約)。

    ふつうは起動 1 回 (expected_runs=1)。障害のあと --resume で流し直したときは, 起動の回数を expected_runs に書く。
    そのときの通る条件 (事前登録 5 節): i 回目の already_done がそれまでに終わった本の数と同じ, 120 本それぞれに
    「rc=0 status=ok rows=20」の CHUNK_DONE がちょうど 1 回 (終わりの印を書く前に止まった本は, 次の起動の CHUNK_ALREADY の行で
    数える), 最後の起動は fail=0 not_started=0 で正常に終わっている, 指紋はどの起動でも同じ, 時刻の切れ目は起動と起動の
    あいだだけ。締め切りは, ログに書かれた値ではなく deadline (事前登録の値。流し直しで別の時刻を認めたらその値) と照らす。"""
    approved = time.mktime(time.strptime(deadline, "%Y-%m-%d %H:%M"))
    bad: list[str] = []
    want = {spec(*p) for p in plan()}
    runs = split_runs(text)
    if len(runs) != expected_runs:
        bad.append(f"starts: {len(runs)} DETACHED_START (want {expected_runs})")
    ok_count: dict[str, int] = {}
    covered: set = set()             # 終わりの印は無いが, 次の起動が「もうある」と数えた本
    started_before: set = set()      # 前の起動までに起こした印のある本
    mem: list[int] = []
    gap_max = 0.0
    last = {}
    for ri, lines in enumerate(runs):
        tag = f"run {ri + 1}"
        pick = lambda pre: [x for x in lines if x.startswith(pre + " ")]      # noqa: E731
        starts, dones, stops = pick("CHUNKS_START"), pick("CHUNKS_DONE"), pick("CHUNKS_STOP_STARTING")
        final = ri == len(runs) - 1
        # 起動の行と設定
        if not starts and not final and not any(x.startswith(("CHUNK_START ", "CHUNK_DONE ", "CHUNKS_DONE ", "CHUNKS_MEM ")) for x in lines):
            continue                 # 起こした直後に止まった起動 (何も指していない)。回数には数える
        if len(starts) != 1:
            bad.append(f"{tag}: CHUNKS_START lines {len(starts)} (want 1)")
            continue
        already = [x.split()[1] for x in pick("CHUNK_ALREADY")]
        if len(set(already)) != len(already) or set(already) - want or not (set(ok_count) | covered) <= set(already):
            bad.append(f"{tag}: CHUNK_ALREADY lines do not cover the chunks finished before ({len(already)} lines)")
        new_cov = set(already) - set(ok_count) - covered
        if new_cov - started_before:
            bad.append(f"{tag}: CHUNK_ALREADY names chunks that no earlier run started: {sorted(new_cov - started_before)[:3]}")
        covered |= new_cov
        k = kv(starts[0])
        got = (k.get("games"), k.get("hash"), k.get("node_mult"))
        if got != (str(GAMES), str(HASH_MB), str(MULT)):
            bad.append(f"{tag}: CHUNKS_START settings {got}")
        if not (k.get("chunks", "").isdigit() and k.get("already_done", "").isdigit()
                and int(k["chunks"]) + int(k["already_done"]) == 120 and int(k["already_done"]) == len(already)):
            bad.append(f"{tag}: chunks={k.get('chunks')} already_done={k.get('already_done')} (want already_done={len(already)}, sum 120)")
        if not k.get("par", "").isdigit() or not 1 <= int(k["par"]) <= 12:
            bad.append(f"{tag}: par {k.get('par')}")
        m = re.search(r"no_start_after=(\d{4}-\d\d-\d\d \d\d:\d\d)(:\d\d)? ", starts[0])
        stop_at = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M")) + (int(m.group(2)[1:]) if m.group(2) else 0) if m else None
        if stop_at is None or stop_at > approved:
            bad.append(f"{tag}: the deadline in the CHUNKS_START line is missing or later than {deadline}")
            stop_at = approved
        # 指紋: 同じ名前の行が何本あっても, 全部が事前登録の値
        got_sha: dict[str, set] = {}
        for x in pick("CHUNKS_FILE"):
            got_sha.setdefault(x.split()[-1].replace(DELL_DIR + "\\", ""), set()).add(kv(x).get("sha256"))
        for name, h in list(EXPECT_SHA.items()) + [("dd_x8_chunks.txt", chunks_sha)]:
            if got_sha.get(name) != {h}:
                bad.append(f"{tag}: fingerprint of {name}: {sorted(str(v)[:12] for v in got_sha.get(name, []))} (want {h[:12]})")
        # 本ごと: 起こした印と終わりの印
        started: dict[str, float] = {}
        run_ok = run_fail = 0
        for x in lines:
            if x.startswith("CHUNK_START "):
                name = x.split()[1]
                if name in started or name not in want or name in already:
                    bad.append(f"{tag}: chunk started twice, not in the plan, or already done: {name}")
                started[name] = stamp(x)
                if started[name] >= min(stop_at, approved) or " LATE " in x:
                    bad.append(f"{tag}: chunk {name} started after the deadline")
            elif x.startswith("CHUNK_DONE "):
                name = x.split()[1]
                c = kv(x)
                if name not in started:
                    bad.append(f"{tag}: CHUNK_DONE without CHUNK_START: {name}")
                if (c.get("rc"), c.get("status"), c.get("rows")) == ("0", "ok", str(GAMES)):
                    ok_count[name] = ok_count.get(name, 0) + 1
                    run_ok += 1
                else:
                    run_fail += 1
        # 終わりの行
        if len(dones) > 1:
            bad.append(f"{tag}: CHUNKS_DONE lines {len(dones)}")
        if dones:
            d = kv(dones[0])
            if (d.get("ok"), d.get("fail")) != (str(run_ok), str(run_fail)):
                bad.append(f"{tag}: CHUNKS_DONE ok/fail does not match the CHUNK_DONE lines")
        if final:
            dd = [x for x in lines if x.startswith("DETACHED_DONE ")]
            if len(dones) != 1 or len(dd) != 1 or " rc=0 " not in dd[0] + " ":
                bad.append(f"{tag}: the last run did not end with CHUNKS_DONE and DETACHED_DONE rc=0")
            else:
                d = kv(dones[0])
                if (d.get("fail"), d.get("not_started")) != ("0", "0") or stops:
                    bad.append(f"{tag}: the last run has fail/not_started/deadline: " + dones[0][:110])
                last = d
        if expected_runs == 1 and (run_fail or stops):
            bad.append(f"{tag}: failed chunks or the deadline in a single run")
        # 途中で再起動していない: (a) メモリの行 (60 秒ごと) が, 起動の始めからその起動の最後の行まで途切れていない。
        # (b) 時刻のある行のどの隣どうしも 180 秒以下で, 時刻が戻らない。メモリの行が 1 本も無い起動は, 始めから最後の行までが
        # 180 秒以下のときだけ通る (起こしてすぐ止まった起動, 残りが 0 本の流し直し)
        ms = pick("CHUNKS_MEM")
        mem += [int(float(kv(x)["avail_mb"])) for x in ms]
        ts = [stamp(x) for x in lines if x.startswith(("CHUNKS_START ", "CHUNKS_MEM ", "CHUNK_START ", "CHUNK_DONE ", "CHUNKS_DONE "))]
        tm = [stamp(starts[0])] + [stamp(x) for x in ms] + [ts[-1]]
        g = max([b - a for a, b in zip(tm, tm[1:])] + [b - a for a, b in zip(ts, ts[1:])] + [0.0])
        gap_max = max(gap_max, g)
        if g > 180 or any(b < a for a, b in zip(ts, ts[1:])):
            bad.append(f"{tag}: gap of {g:.0f} s between memory lines or stamped lines (want <= 180, never going back)")
        started_before |= set(started)
    # 120 本それぞれに, 正常な終わりがちょうど 1 回
    wrong = [n for n in sorted(want) if ok_count.get(n, 0) + (1 if n in covered else 0) != 1]
    if wrong:
        bad.append(f"{len(wrong)} chunks without exactly one clean finish, e.g. {wrong[:3]}")
    if set(ok_count) - want:
        bad.append(f"unexpected chunks in the log: {sorted(set(ok_count) - want)[:3]}")
    # 記録の指紋が両方の機械で同じ, 本の名前が計画どおり
    names = sorted(tsv_name(*p) for p in plan()) + ["dd_x8.log"]
    if sha_dell != sha_home:
        bad.append("sha256 lists differ between Dell and home")
    if sorted(x.split()[-1] for x in sha_home) != sorted(names):
        bad.append(f"file names are not the planned 120 TSVs + log ({len(sha_home)} files)")
    first = kv([x for x in runs[0] if x.startswith("CHUNKS_START ")][0]) if runs and any(x.startswith("CHUNKS_START ") for x in runs[0]) else {}
    summ = dict(runs=len(runs), chunks_ok=sum(ok_count.values()), chunks_finished_without_done_line=len(covered), mem_avail_min_mb=min(mem) if mem else None,
                max_gap_s=round(gap_max), par=first.get("par", ""), wall_s_last_run=last.get("wall_s", ""))
    return bad, summ


def cmd_check(a) -> int:
    dst = WORK / "fetched"
    text = (dst / "dd_x8.log").read_text(encoding="utf-8", errors="replace")
    sd = (WORK / "sha_on_dell.txt").read_text(encoding="utf-8").split("\n")
    sh = (WORK / "sha_on_home.txt").read_text(encoding="utf-8").split("\n")
    sd, sh = [x for x in sd if x], [x for x in sh if x]
    # 引き取ったあとで手元のファイルが変わっていないことも見る
    now_home = sorted(f"{sha256_file(p)}  {p.name}" for p in dst.iterdir() if p.suffix == ".tsv" or p.name == "dd_x8.log")
    bad, summ = check_log(text, sd, sh, sha256_bytes(chunks_text().encode("utf-8")), expected_runs=a.runs, deadline=a.deadline)
    if now_home != sh:
        bad.append("files in fetched/ changed after the fetch")
    res = dict(passed=not bad, problems=bad, summary=summ, sha_list_sha256=sha256_bytes("\n".join(sh).encode()),
               checked=time.strftime("%Y-%m-%d %H:%M:%S"))
    (WORK / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DD_CHECK summary " + json.dumps(summ, ensure_ascii=False))
    for b in bad:
        print("  NG " + b)
    print("DD_CHECK " + ("PASS" if not bad else "FAIL"))
    return 0 if not bad else 1


# ---------------------------------------------------------------- judge
RULER_EXE = {"tanuki": "std-win-avx2.exe", "aoba": "aoba-win-avx2.exe"}
HEAD_RE = re.compile(r"^yane-vs-yane-ex bin_a=(\S+) eval_dir_a\(cand\)=(\S+) bin_b=(\S+) eval_dir_b\(base\)=(\S+) seed=(\d+) "
                     r"max_games=(\d+) opening_plies=6 max_plies=320 isready_each_game=1$")


def load_tsv(path: Path, ruler: str, arm: str, seed: int) -> list[dict]:
    rows, settings, status = [], "", ""
    text_lines = path.read_text(encoding="utf-8").splitlines()
    m = HEAD_RE.match(text_lines[0]) if text_lines else None
    tail = lambda p: p.replace("/", "\\").rsplit("\\", 1)[-1]          # noqa: E731
    if (not m or tail(m.group(1)) != "wide-win-avx2.exe" or tail(m.group(2)) != arm or tail(m.group(3)) != RULER_EXE[ruler]
            or tail(m.group(4)) != ruler or (m.group(5), m.group(6)) != (str(seed), str(GAMES))):
        raise SystemExit(f"{path.name}: the first line does not name the planned engine, eval, ruler, seed and game count")
    for line in text_lines:
        f = line.split("\t")
        if line.startswith("yane_options="):
            settings = line
        elif line.startswith("status="):
            status = line
        if len(f) != 21 or not f[0].isdigit():
            continue
        score = {"win": 1.0, "draw": 0.5, "loss": 0.0}.get(f[3])
        color = {"black": "b", "white": "w"}.get(f[1])
        if score is None or color is None:
            raise SystemExit(f"{path.name}: unexpected result or colour")
        rows.append(dict(game=int(f[0]) - 1, color=color, score=score, reason=f[4], opening_seed=f[2], opening=f[20]))
    want = (f"yane_options=USI_OwnBook:false,Threads:1,MinimumThinkingTime:0,NetworkDelay:0,NetworkDelay2:0 "
            f"extra_a=[USI_Hash:{HASH_MB}] extra_b=[USI_Hash:{HASH_MB}] go_a='go nodes {CAND_NODES}' go_b='go nodes {RULERS[ruler]}'")
    if settings != want:
        raise SystemExit(f"{path.name}: settings line differs from the preregistered one")
    if status != "status=ok" or len(rows) != GAMES or [r["game"] for r in rows] != list(range(GAMES)):
        raise SystemExit(f"{path.name}: not a complete chunk")
    for i in range(0, GAMES, 2):
        if rows[i]["opening_seed"] != rows[i + 1]["opening_seed"] or (rows[i]["color"], rows[i + 1]["color"]) != ("b", "w"):
            raise SystemExit(f"{path.name}: rows {i}/{i + 1} are not an opening pair")
    if any(r["reason"].startswith(("illegal", "engine_fail", "error")) for r in rows):
        raise SystemExit(f"{path.name}: abnormal game ending")
    first = (seed + 0x9E3779B97F4A7C15) % 2 ** 64         # 進行役は序盤の種を「種 + 局 // 2 + 定数」で作る (src/main.rs)
    if any(int(r["opening_seed"]) != (first + r["game"] // 2) % 2 ** 64 for r in rows):
        raise SystemExit(f"{path.name}: opening seeds are not the ones of seed {seed}")
    return rows


def elo(p: float) -> float:
    p = min(max(float(p), 1e-9), 1 - 1e-9)
    return 400.0 * math.log10(p / (1 - p))


def paired_delta(pa, pb, np) -> dict:
    """t103_absolute.paired_series_delta と同じ式: 対ごとの得点 (先後 2 局の平均) を対の単位で引き直す。"""
    n = len(pa)
    point = elo(pa.mean()) - elo(pb.mean())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    deltas = np.empty(BOOTSTRAP_SAMPLES)
    for start in range(0, BOOTSTRAP_SAMPLES, 10_000):
        end = min(start + 10_000, BOOTSTRAP_SAMPLES)
        idx = rng.integers(0, n, size=(end - start, n))
        sa = np.clip(pa[idx].mean(axis=1), 1e-9, 1 - 1e-9)
        sb = np.clip(pb[idx].mean(axis=1), 1e-9, 1 - 1e-9)
        deltas[start:end] = 400.0 * (np.log10(sa / (1 - sa)) - np.log10(sb / (1 - sb)))
    low, high = np.percentile(deltas, [2.5, 97.5])
    return dict(delta_elo=float(point), ci95=[float(low), float(high)], se=float(deltas.std(ddof=1)), n_pairs=int(n),
                score_new=float(pa.mean()), score_old=float(pb.mean()))


def judge_rows(rows: dict, np) -> dict:
    """rows[(arm, ruler)] = 対局の行 (種の順, 本の中の順)。"""
    per, pa_all, pb_all = {}, [], []
    for ruler in RULERS:
        a, b = rows[(NEW, ruler)], rows[(OLD, ruler)]
        if len(a) != len(b) or any(x["opening"] != y["opening"] or x["color"] != y["color"] or x["opening_seed"] != y["opening_seed"]
                                   for x, y in zip(a, b)):
            raise SystemExit(f"{ruler}: the two arms did not play the same openings and colours")
        pa = np.array([r["score"] for r in a]).reshape(-1, 2).mean(axis=1)
        pb = np.array([r["score"] for r in b]).reshape(-1, 2).mean(axis=1)
        per[ruler] = paired_delta(pa, pb, np)
        pa_all.append(pa)
        pb_all.append(pb)
    total = paired_delta(np.concatenate(pa_all), np.concatenate(pb_all), np)
    low, high = total["ci95"]
    verdict = "HELPS_AT_X8" if low > 0 else "HURTS_AT_X8" if high < 0 else "NOT_SHOWN_AT_X8"
    # 記述 1: 序盤を単位に引き直した幅 (物差し 2 本は同じ序盤を指すので, 序盤ごとに 2 本の対をまとめて引く)。判定には使わない
    n_open = len(pa_all[0])
    if any(len(x) != n_open for x in pa_all + pb_all):
        raise SystemExit("the rulers did not play the same number of openings")
    first = [r["opening_seed"] for r in rows[(NEW, next(iter(RULERS)))]]
    if any([r["opening_seed"] for r in rows[(NEW, ruler)]] != first for ruler in RULERS):
        raise SystemExit("the rulers did not play the openings in the same order")
    ma, mb = np.mean(pa_all, axis=0), np.mean(pb_all, axis=0)          # 序盤ごとの, 物差し 2 本の平均
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    dd = np.empty(BOOTSTRAP_SAMPLES)
    for start in range(0, BOOTSTRAP_SAMPLES, 10_000):
        end = min(start + 10_000, BOOTSTRAP_SAMPLES)
        idx = rng.integers(0, n_open, size=(end - start, n_open))
        sa = np.clip(ma[idx].mean(axis=1), 1e-9, 1 - 1e-9)
        sb = np.clip(mb[idx].mean(axis=1), 1e-9, 1 - 1e-9)
        dd[start:end] = 400.0 * (np.log10(sa / (1 - sa)) - np.log10(sb / (1 - sb)))
    by_opening = dict(se=float(dd.std(ddof=1)), ci95=[float(x) for x in np.percentile(dd, [2.5, 97.5])], n_openings=int(n_open))
    # 記述 2: 8 倍の差 - 1 倍の差を, 数字だけ並べる (名前は付けない。1 倍は置換表も組も違う: 事前登録 2 節)
    def minus(point: float, se1: float) -> dict:
        d = total["delta_elo"] - point
        se = math.sqrt(total["se"] ** 2 + se1 ** 2)
        return dict(x8_minus_x1=d, se=se, ci95=[d - 1.959964 * se, d + 1.959964 * se], x1=point, x1_se=se1)
    return dict(verdict=verdict, pooled=total, per_ruler=per, pooled_by_opening=by_opening,
                x8_minus_x1=dict(vs_main_judgment=minus(D1_POINT, D1_SE), vs_fresh_set_confirmation=minus(C1_POINT, C1_SE)))


def take_judge_lock(work: Path) -> bool:
    """判定は 1 回だけ。印のファイルを「無ければ作る」で取る (同時に起こしても, 取れるのは 1 つ)。"""
    try:
        fd = os.open(work / "judge.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, time.strftime("%Y-%m-%d %H:%M:%S\n").encode())
    os.close(fd)
    return True


def cmd_judge(_a) -> int:
    import numpy as np
    out = WORK / "results.json"
    if out.exists():
        print("DD_JUDGE results.json already exists (not computing again):")
        print(out.read_text(encoding="utf-8"))
        return 0
    if not take_judge_lock(WORK):
        print("DD_JUDGE NG: judge.lock exists (another judge is running, or an earlier one stopped half way: "
              "find out why before removing the lock)")
        return 1
    chk = json.loads((WORK / "check.json").read_text(encoding="utf-8"))
    sh = [x for x in (WORK / "sha_on_home.txt").read_text(encoding="utf-8").split("\n") if x]
    if not chk.get("passed") or chk.get("sha_list_sha256") != sha256_bytes("\n".join(sh).encode()):
        print("DD_JUDGE NG: the check has not passed for these files")
        return 1
    dst = WORK / "fetched"
    now_home = sorted(f"{sha256_file(p)}  {p.name}" for p in dst.iterdir() if p.suffix == ".tsv" or p.name == "dd_x8.log")
    if now_home != sh:
        print("DD_JUDGE NG: files changed after the check")
        return 1
    rows = {(arm, ruler): [] for arm in ARMS for ruler in RULERS}
    for s in seeds():
        for ruler in RULERS:
            for arm in ARMS:
                rows[(arm, ruler)] += load_tsv(dst / tsv_name(ruler, s, arm), ruler, arm, s)
    res = judge_rows(rows, np)
    res.update(new=NEW, old=OLD, set="dd980", games=sum(len(v) for v in rows.values()),
               judged=time.strftime("%Y-%m-%d %H:%M:%S"), sha_list_sha256=chk["sha_list_sha256"])
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DD_JUDGE " + json.dumps(res, ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------- selftest
def fake_tsv(ruler: str, seed: int, scores: list[float], arm: str = NEW) -> str:
    head = (f"yane-vs-yane-ex bin_a={DELL_DIR}\\wide-win-avx2.exe eval_dir_a(cand)={DELL_DIR}\\eval\\{arm} "
            f"bin_b={DELL_DIR}\\{RULER_EXE[ruler]} eval_dir_b(base)={DELL_DIR}\\eval\\{ruler} seed={seed} max_games={len(scores)} "
            "opening_plies=6 max_plies=320 isready_each_game=1\n"
            f"yane_options=USI_OwnBook:false,Threads:1,MinimumThinkingTime:0,NetworkDelay:0,NetworkDelay2:0 "
            f"extra_a=[USI_Hash:{HASH_MB}] extra_b=[USI_Hash:{HASH_MB}] go_a='go nodes {CAND_NODES}' go_b='go nodes {RULERS[ruler]}'\n"
            "sprt x\n" + "\t".join(["game", "cand_color", "opening_seed", "result"] + ["c"] * 16 + ["opening"]) + "\n")
    body = ""
    for g, sc in enumerate(scores):
        res = {1.0: "win", 0.5: "draw", 0.0: "loss"}[sc]
        f = [str(g + 1), "black" if g % 2 == 0 else "white", str((seed + g // 2 + 0x9E3779B97F4A7C15) % 2 ** 64), res, "no_legal_moves", "100"] + ["0"] * 14 + [f"op{seed + g // 2}"]
        body += "\t".join(f) + "\n"
    return head + body + "elapsed_ms=1\nstatus=ok\n"


def fake_run(chunks: list, already: int, t0: float, gap: int = 60, finish: bool = True, late_start: bool = False,
             dup_bad_file: bool = False, already_names: list | None = None, deadline: str = "2026-11-25 07:50",
             drop_last_done: bool = False, tail_gap: int = 0) -> tuple[str, float]:
    f = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))    # noqa: E731
    lines = [f"DETACHED_START pid=1 {f(t0)} cmd=[]"]
    if dup_bad_file:
        lines.append(f"CHUNKS_FILE sha256={'f' * 64} {DELL_DIR}\\binbo-shogi.exe")
    for name, h in EXPECT_SHA.items():
        lines.append(f"CHUNKS_FILE sha256={h} {DELL_DIR}\\{name}")
    lines.append(f"CHUNKS_FILE sha256={sha256_bytes(chunks_text().encode('utf-8'))} {DELL_DIR}\\dd_x8_chunks.txt")
    for p in (already_names or []):
        lines.append(f"CHUNK_ALREADY {spec(*p)}")
    lines.append(f"CHUNKS_START chunks={120 - already} par=7 games={GAMES} cand=x hash={HASH_MB} node_mult={MULT} "
                 f"already_done={already} no_start_after={deadline} mem_avail_mb=5000 {f(t0)}")
    t = t0
    for i, p in enumerate(chunks):
        t += gap
        ts = time.mktime(time.strptime("2026-11-25 07:50:01", "%Y-%m-%d %H:%M:%S")) if late_start and i == len(chunks) - 1 else t - gap // 2
        lines.append(f"CHUNK_START {spec(*p)} {f(ts)}")
        lines.append(f"CHUNKS_MEM avail_mb=600 running=7 pending=1 {f(t)}")
        if drop_last_done and i == len(chunks) - 1:
            continue                                        # 出力はできたが, 終わりの印を書く前に止まった形
        if tail_gap and i == len(chunks) - 1:
            t += tail_gap
        lines.append(f"CHUNK_DONE {spec(*p)} rc=0 status=ok rows={GAMES} wall_s=10 {f(t)}")
    if finish:
        lines.append(f"CHUNKS_DONE ok={len(chunks)} fail=0 not_started=0 already_done={already} wall_s=1 mem_avail_min_mb=600 {f(t + 1)}")
        lines.append(f"DETACHED_DONE rc=0 {f(t + 1)}")
    return "\n".join(lines) + "\n", t + 2


def fake_log(ok: int = 120, gap: int = 60, **kw) -> str:
    t0 = time.mktime(time.strptime("2026-11-24 18:00:00", "%Y-%m-%d %H:%M:%S"))
    return fake_run(plan()[:ok], 0, t0, gap, **kw)[0]


def fake_resumed_log(first: int = 50, wrong_already: bool = False, drop_last_done: bool = False, tail_gap: int = 0,
                     aborted_start: bool = False) -> str:
    """1 回目が途中で消え (終わりの行なし), 2 回目が --resume で残りを指した形。"""
    t0 = time.mktime(time.strptime("2026-11-24 18:00:00", "%Y-%m-%d %H:%M:%S"))
    if aborted_start:                                       # 起こした直後に止まり, 次の起動が全部指した形
        b, _ = fake_run(plan(), 0, t0 + 600)
        return f"DETACHED_START pid=1 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))} cmd=[]\n" + b
    a, t1 = fake_run(plan()[:first], 0, t0, finish=False, drop_last_done=drop_last_done, tail_gap=tail_gap)
    names = plan()[:first]
    n = first + (1 if wrong_already else 0)
    b, _ = fake_run(plan()[first:], n, t1 + 3600, already_names=names)
    return a + b


def cmd_selftest(a) -> int:
    import random
    import tempfile
    ok = True

    def expect(cond: bool, what: str) -> None:
        nonlocal ok
        ok = ok and cond
        print(("  ok  " if cond else "  NG  ") + what)

    pl = plan()
    expect(len(pl) == 120 and len(set(pl)) == 120, "plan: 120 distinct chunks")
    expect(pl[0] == ("tanuki", BASE, NEW) and pl[1] == ("tanuki", BASE, OLD) and pl[2] == ("aoba", BASE, NEW), "plan: order within a block")
    expect(len(opening_seeds()) == 300 and min(opening_seeds()) == BASE and max(opening_seeds()) == BASE + 549, "plan: 300 openings")
    expect(chunks_text() == chunks_text() and chunks_text().count("\n") == 121, "plan: stable text")
    # 点検: 通る場合と, 落ちるべき場合
    names = sorted(f"{'0' * 64}  {tsv_name(*p)}" for p in pl) + [f"{'1' * 64}  dd_x8.log"]
    csha = sha256_bytes(chunks_text().encode("utf-8"))
    expect(check_log(fake_log(), names, names, csha)[0] == [], "check: a clean log passes")
    expect(check_log(fake_log(ok=119), names, names, csha)[0] != [], "check: 119 chunks fails")
    expect(check_log(fake_log() + fake_log(), names, names, csha)[0] != [], "check: two starts fails when one is expected")
    expect(check_log(fake_resumed_log(), names, names, csha, expected_runs=2)[0] == [], "check: a resumed run passes with --runs 2")
    expect(check_log(fake_resumed_log(), names, names, csha)[0] != [], "check: a resumed run fails with --runs 1")
    expect(check_log(fake_resumed_log(wrong_already=True), names, names, csha, expected_runs=2)[0] != [], "check: a resumed run with a wrong already_done fails")
    expect(check_log(fake_log(dup_bad_file=True), names, names, csha)[0] != [], "check: a second, conflicting fingerprint line fails")
    expect(check_log(fake_log(late_start=True), names, names, csha)[0] != [], "check: a chunk started after the deadline fails")
    expect(check_log(fake_log(finish=False), names, names, csha)[0] != [], "check: a run without the end lines fails")
    expect(check_log(fake_resumed_log(drop_last_done=True), names, names, csha, expected_runs=2)[0] == [],
           "check: a chunk finished without its done line is counted through CHUNK_ALREADY of the next run")
    expect(check_log(fake_resumed_log(aborted_start=True), names, names, csha, expected_runs=2)[0] == [], "check: a start that stopped at once, then a full run, passes with --runs 2")
    expect(check_log(fake_resumed_log(tail_gap=240), names, names, csha, expected_runs=2)[0] != [], "check: a gap at the tail of an interrupted run fails")
    expect(check_log(fake_log(deadline="2026-11-25 08:50"), names, names, csha)[0] != [], "check: a later deadline in the log than the registered one fails")
    # 3 回目のレビューの場合
    t0 = time.mktime(time.strptime("2026-11-24 18:00:00", "%Y-%m-%d %H:%M:%S"))
    r1, t1 = fake_run(plan()[:50], 0, t0, finish=False)
    r2, _ = fake_run(plan()[51:], 51, t1 + 3600, already_names=plan()[:51])
    expect(check_log(r1 + r2, names, names, csha, expected_runs=2)[0] != [], "check: CHUNK_ALREADY for a chunk that no earlier run started fails")
    expect(check_log(fake_run(plan()[1:], 1, t0, already_names=plan()[:1])[0], names, names, csha)[0] != [], "check: a single run that claims a chunk as already done fails")
    lg = fake_log().split("\n")
    mi = [i for i, x in enumerate(lg) if x.startswith("CHUNKS_MEM ")][10:14]
    expect(check_log("\n".join(x for i, x in enumerate(lg) if i not in mi), names, names, csha)[0] != [], "check: missing memory lines (a 300 s gap) fail even with chunk lines in between")
    back = fake_log().replace("CHUNKS_MEM avail_mb=600 running=7 pending=1 2026-11-24 18:10:00", "CHUNKS_MEM avail_mb=600 running=7 pending=1 2026-11-24 18:09:28")
    expect(back != fake_log() and check_log(back, names, names, csha)[0] != [], "check: a time stamp that goes back fails")
    f = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))    # noqa: E731
    quick, tq = fake_run(plan()[:7], 0, t0, gap=5, finish=False)             # 7 本を起こして 35 秒で止まった形 (メモリの行なし)
    quick = "\n".join(x for x in quick.split("\n") if not x.startswith(("CHUNKS_MEM ", "CHUNK_DONE "))) + "\n"
    rest, _ = fake_run(plan(), 0, t0 + 900)
    expect(check_log(quick + rest, names, names, csha, expected_runs=2)[0] == [], "check: a run that stopped before its first memory line, then a full run, passes")
    full, tf = fake_run(plan(), 0, t0, finish=False)                         # 120 本とも出力はあるが, 終わりの行の前に止まった形
    zero = (f"DETACHED_START pid=1 {f(tf + 600)} cmd=[]\n" + "".join(x + "\n" for x in fake_run([], 120, tf + 600, already_names=plan())[0].split("\n")[1:] if x))
    expect(check_log(full + zero, names, names, csha, expected_runs=2)[0] == [], "check: a resume with nothing left to play passes")
    expect(check_log(fake_log().replace("CHUNK_START tanuki:20980000:" + NEW, "CHUNK_START tanuki:20980000:" + NEW + " LATE"), names, names, csha)[0] != [],
           "check: a start marked LATE fails")
    expect(check_log(fake_log(gap=400), names, names, csha)[0] != [], "check: a gap in the memory lines fails")
    expect(check_log(fake_log(), names, names[:-2] + names[-1:], csha)[0] != [], "check: differing sha lists fail")
    expect(check_log(fake_log().replace(EXPECT_SHA["wide-win-avx2.exe"], "f" * 64), names, names, csha)[0] != [], "check: a wrong engine fingerprint fails")
    expect(check_log(fake_log(), names, names, "0" * 64)[0] != [], "check: a wrong chunk list fingerprint fails")
    expect(not re.search(r"(^|\s)(win|loss|draw)(\s|$)|candidate_record|W-L-D", fake_log(), re.M), "check: the log carries no results")
    try:
        import numpy as np
    except ImportError:
        print("  --  numpy not available: the judge part is skipped (run with $VENV_PY)")
        print("DD_SELFTEST " + ("ok" if ok else "NG"))
        return 0 if ok else 1
    global BOOTSTRAP_SAMPLES
    keep = BOOTSTRAP_SAMPLES
    if a.quick:
        BOOTSTRAP_SAMPLES = 20_000
    rnd = random.Random(1)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        def make(p_new: float, p_old: float) -> dict:
            rows = {(arm, ruler): [] for arm in ARMS for ruler in RULERS}
            for s in seeds():
                for ruler in RULERS:
                    for arm, p in ((NEW, p_new), (OLD, p_old)):
                        sc = [1.0 if rnd.random() < p else 0.0 for _ in range(GAMES)]
                        path = td / tsv_name(ruler, s, arm)
                        path.write_text(fake_tsv(ruler, s, sc, arm), encoding="utf-8")
                        rows[(arm, ruler)] += load_tsv(path, ruler, arm, s)
            return rows
        r = judge_rows(make(0.85, 0.60), np)
        expect(r["verdict"] == "HELPS_AT_X8" and r["pooled"]["n_pairs"] == 600 and r["per_ruler"]["tanuki"]["n_pairs"] == 300,
               f"judge: a clearly better arm -> HELPS_AT_X8 ({r['pooled']['delta_elo']:+.1f})")
        want = elo(r["pooled"]["score_new"]) - elo(r["pooled"]["score_old"])
        expect(abs(r["pooled"]["delta_elo"] - want) < 1e-9 and r["pooled"]["ci95"][0] < want < r["pooled"]["ci95"][1], "judge: point = Elo(mean) - Elo(mean), inside the interval")
        r2 = judge_rows(make(0.60, 0.85), np)
        expect(r2["verdict"] == "HURTS_AT_X8", "judge: a clearly worse arm -> HURTS_AT_X8")
        r3 = judge_rows(make(0.80, 0.80), np)
        x = r3["x8_minus_x1"]
        expect(r3["verdict"] == "NOT_SHOWN_AT_X8" and "label" not in x["vs_main_judgment"]
               and abs(x["vs_main_judgment"]["x8_minus_x1"] - (r3["pooled"]["delta_elo"] - D1_POINT)) < 1e-9
               and abs(x["vs_fresh_set_confirmation"]["x8_minus_x1"] - (r3["pooled"]["delta_elo"] - C1_POINT)) < 1e-9,
               f"judge: equal arms -> NOT_SHOWN_AT_X8, x8 - x1 as numbers only ({r3['pooled']['delta_elo']:+.1f})")
        expect(r3["pooled_by_opening"]["n_openings"] == 300 and r3["pooled_by_opening"]["se"] > 0, "judge: the by-opening interval is there (descriptive)")
        expect(take_judge_lock(td) and not take_judge_lock(td), "judge: the lock can be taken only once")
        # 進行役の本物の出力の形で読めること (判定の出ている組の記録の 1 つを, 設定の行だけ合わせて読む) は Dell の試しで見る
        def refused(text: str, ruler: str, arm: str, seed: int) -> bool:
            path = td / "bad.tsv"
            path.write_text(text, encoding="utf-8")
            try:
                load_tsv(path, ruler, arm, seed)
                return False
            except SystemExit:
                return True
        good = fake_tsv("tanuki", BASE, [1.0] * GAMES, NEW)
        expect(not refused(good, "tanuki", NEW, BASE), "judge: a well-formed chunk is read")
        expect(refused(good.replace("go nodes 800000", "go nodes 100000"), "tanuki", NEW, BASE), "judge: a chunk with other node counts is refused")
        expect(refused(fake_tsv("tanuki", BASE, [1.0] * GAMES, OLD), "tanuki", NEW, BASE), "judge: a chunk of the other eval under this name is refused")
        expect(refused(fake_tsv("tanuki", BASE + 10, [1.0] * GAMES, NEW), "tanuki", NEW, BASE), "judge: a chunk of another seed is refused")
        expect(refused(fake_tsv("aoba", BASE, [1.0] * GAMES, NEW), "tanuki", NEW, BASE), "judge: a chunk of the other ruler is refused")
    BOOTSTRAP_SAMPLES = keep
    print("DD_SELFTEST " + ("ok" if ok else "NG"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", default="")
    sub.add_parser("preflight")
    sub.add_parser("fetch")
    p = sub.add_parser("check")
    p.add_argument("--runs", type=int, default=1, help="起動の回数 (ふつうは 1。障害のあと --resume で流し直したら, その回数)")
    p.add_argument("--deadline", default=DEADLINE, help="認められた締め切り (既定は事前登録の値。流し直しで別の時刻を認めたときだけ変える)")
    sub.add_parser("judge")
    p = sub.add_parser("selftest")
    p.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    return {"plan": cmd_plan, "preflight": cmd_preflight, "fetch": cmd_fetch, "check": cmd_check,
            "judge": cmd_judge, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
