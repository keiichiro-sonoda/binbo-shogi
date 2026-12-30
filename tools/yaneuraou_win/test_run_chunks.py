#!/usr/bin/env python3
"""run_chunks.py の回帰テスト (作り物の進行役で, 数秒。ネットワークもエンジンも使わない)。

流す前のレビュー (2026-11-24, reports/dell_x8_t294.md 9 節) の指摘を見分ける場合:
- 締め切り (--no-start-after) は 1 本起こすたびに見る。過ぎたあとに起こした本が無い。起こした本には CHUNK_START の行がある
- 過ぎた締め切りでは 1 本も起こさず, not_started に数える
- --resume はもうある本を飛ばし, 途中の .part を名前を変えて残す。--resume なしでは, もうある本で止まる
- 本ごとの評価関数とノード数の倍率が, 進行役の引数と出力の名前に正しく入る
- 局数の足りない出力は .tsv にならない (fail)

push の前の回帰テストでは引数なしで流す (約 1 秒)。時計を待つ 2 つの場合
(途中で来る締め切り, 締め切りをまたぐ起動) は秒の刻みを待つので長く, `--slow` を付けたときだけ流す (約 5 秒, 手で流す):
  python3 tools/yaneuraou_win/test_run_chunks.py --slow
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = '''#!/usr/bin/env python3
import sys, time
a = sys.argv[1:]
g = lambda k: a[a.index(k) + 1]
games = int(g("--games"))
time.sleep(float(__import__("os").environ.get("FAKE_SLEEP", "0.3")))
print("yane-vs-yane-ex args=" + " ".join(a))
print("game\\tcand_color")
short = "short" in g("--a-eval")
for i in range(games - (1 if short else 0)):
    print(f"{i + 1}\\tblack")
print("status=ok")
'''


def main() -> int:
    ok = True
    slow = "--slow" in sys.argv[1:]

    def expect(cond: bool, what: str) -> None:
        nonlocal ok
        ok = ok and bool(cond)
        print(("  ok  " if cond else "  NG  ") + what)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        runner = d / "runner.py"
        runner.write_text(RUNNER, encoding="utf-8")
        runner.chmod(0o755)
        for exe in ("wide-win-avx2.exe", "std-win-avx2.exe", "aoba-win-avx2.exe"):
            (d / exe).write_text("x")
        for ev in ("NEW", "OLD", "short", "tanuki", "aoba"):
            (d / "eval" / ev).mkdir(parents=True)
            (d / "eval" / ev / "nn.bin").write_text(ev)

        def run(out: str, chunks: list[str], *extra: str, sleep: str = "0.05") -> tuple[int, str]:
            cmd = [sys.executable, str(HERE / "run_chunks.py"), "--runner", str(runner), "--dir", str(d), "--out", str(d / out),
                   "--games", "4", "--node-mult", "8", "--tick", "0.1", *extra, *chunks]
            r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, FAKE_SLEEP=sleep), timeout=60)
            return r.returncode, r.stdout + r.stderr

        four = ["tanuki:100:NEW", "tanuki:100:OLD", "aoba:100:NEW", "aoba:100:OLD"]
        # 1) ふつうの流し: 名前, 引数, 印
        rc, log = run("a", four, "--par", "2")
        t = (d / "a" / "NEW__tanuki_x8_seed100_n4.tsv")
        expect(rc == 0 and "CHUNKS_DONE ok=4 fail=0 not_started=0 already_done=0" in log, "plain run: 4 chunks ok")
        expect(t.exists() and (d / "a" / "OLD__aoba_x8_seed100_n4.tsv").exists(), "plain run: output names carry the eval, ruler and multiplier")
        args = t.read_text().splitlines()[0]
        expect(f"--a-eval {d / 'eval' / 'NEW'} --a-nodes 800000" in args and f"--b-eval {d / 'eval' / 'tanuki'} --b-nodes 448000" in args
               and "--seed 100 --games 4" in args and "USI_Hash=128" in args, "plain run: eval, node counts and seed reach the runner")
        a2 = (d / "a" / "OLD__aoba_x8_seed100_n4.tsv").read_text().splitlines()[0]
        expect(f"--a-eval {d / 'eval' / 'OLD'} --a-nodes 800000" in a2 and "--b-nodes 160000" in a2, "plain run: the other arm and ruler")
        expect(log.count("CHUNK_START ") == 4 and log.count("CHUNKS_FILE sha256=") == 8, "plain run: CHUNK_START per chunk, fingerprints once per file")
        expect(not any(w in log for w in ("\twin", "\tloss", "W-L-D")), "plain run: no results in the log")
        # 2) 過ぎた締め切り: 1 本も起こさない
        rc, log = run("b", four, "--par", "2", "--no-start-after", "2020-01-01 00:00")
        expect("CHUNKS_STOP_STARTING not_started=4" in log and "CHUNK_START " not in log and "ok=0 fail=0 not_started=4" in log,
               "deadline in the past: nothing starts")
        if slow:
            # 3) 途中で来る締め切り: 1 本ずつ, 起こす直前に見る (過ぎたあとの CHUNK_START が無い)
            stop = time.localtime(int(time.time()) + 2)                             # 2 秒先 (秒まで書く)
            rc, log = run("c", [f"tanuki:{200 + i}:NEW" for i in range(8)], "--par", "1",
                          "--no-start-after", time.strftime("%Y-%m-%d %H:%M:%S", stop), sleep="0.4")
            starts = [x for x in log.splitlines() if x.startswith("CHUNK_START ")]
            late = [x for x in starts if time.mktime(time.strptime(x[-19:], "%Y-%m-%d %H:%M:%S")) >= time.mktime(stop)]
            expect(0 < len(starts) < 8 and not late and "CHUNKS_STOP_STARTING" in log, f"deadline during the run: {len(starts)} of 8 started, none after it")
            expect(f"ok={len(starts)} fail=0 not_started={8 - len(starts)}" in log, "deadline during the run: counts add up")
            # 3b) 締め切りを見たあと, 起こすまでのあいだに時刻をまたぐ: CHUNK_START の時刻は起こしたあとの時計で, 締め切り以降になる
            stop = time.localtime(int(time.time()) + 1)
            rc, log = run("c2", ["tanuki:400:NEW", "tanuki:401:NEW"], "--par", "1", "--test-spawn-delay", "1.6",
                          "--no-start-after", time.strftime("%Y-%m-%d %H:%M:%S", stop))
            st = [x for x in log.splitlines() if x.startswith("CHUNK_START ")]
            expect(len(st) == 1 and " LATE " in st[0] and time.mktime(time.strptime(st[0][-19:], "%Y-%m-%d %H:%M:%S")) >= time.mktime(stop),
                   "a start that straddles the deadline is stamped after it (and marked LATE)")
        else:       # 速い方: 8 本のうち頭の 3 本だけ先に流して, 続きから流す場合の元にする
            rc, log = run("c", [f"tanuki:{200 + i}:NEW" for i in range(3)], "--par", "3")
            starts = [x for x in log.splitlines() if x.startswith("CHUNK_START ")]
            expect(rc == 0 and len(starts) == 3, "first 3 of 8 chunks played (setup for --resume)")
        # 4) --resume
        rc, log = run("c", [f"tanuki:{200 + i}:NEW" for i in range(8)], "--par", "4")
        expect(rc != 0 and "exists" in log, "without --resume an existing chunk stops the run")
        part = d / "c" / "NEW__tanuki_x8_seed207_n4.tsv.part"
        part.write_text("half")
        rc, log = run("c", [f"tanuki:{200 + i}:NEW" for i in range(8)], "--par", "4", "--resume")
        expect(rc == 0 and f"already_done={len(starts)}" in log and f"CHUNKS_DONE ok={8 - len(starts)} fail=0" in log, "--resume plays only the missing chunks")
        expect(log.count("CHUNK_ALREADY ") == len(starts) and log.index("CHUNK_ALREADY ") < log.index("CHUNKS_START "), "--resume lists the chunks it skips")
        expect((d / "c" / "NEW__tanuki_x8_seed207_n4.tsv.part.old1").read_text() == "half" and not part.exists(), "--resume keeps the old .part under another name")
        # 5) 局数の足りない出力
        rc, log = run("e", ["tanuki:300:short"], "--par", "1")
        expect(rc != 0 and "rows=3" in log and "fail=1" in log and (d / "e" / "short__tanuki_x8_seed300_n4.tsv.part").exists(), "a short chunk is not accepted")
    print("RUN_CHUNKS_TEST " + ("ok" if ok else "NG"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
