#!/usr/bin/env python3
"""regret_runner.py の回帰テスト (作り物のエンジンで, 数秒。ネットワークも本物のエンジンも使わない)。

見分ける場合:
- P・Q を 1 回ずつ読み, P の手が実戦の手と違うときだけ R を読む。R の局面は P の手を指したあと
- 局面は startpos からの手の並びで渡る (手が 0 個のときも)。読みは go nodes で, 一覧の局面数どおり
- 終わっている回は飛ばす (続きから)。途中の記録は名前を変えて残す
- 過ぎた締め切りでは 1 回も起こさない (終了コード 3)
- エンジンが落ちた回は RUN_FAIL で, 次の局面に進む (終了コード 1)。その局面の残りの回は読まない
- 短い試しの局面数は, 名前が _smoke で終わる場所でだけ
- 上限の秒数を過ぎた回は失敗 (PROBE_RUN_DONE を書かない)。続きから流すと飛ばさずに読み直す (レビュー 1 回目)
- 飛ばした回の印 RUN_SKIP に, 記録の局面数と時刻が入る (レビュー 1 回目)
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = '''#!/usr/bin/env python3
import sys
pos = ""
for ln in sys.stdin:
    t = ln.split()
    if not t:
        continue
    if t[0] == "usi":
        print("id name fake"); print("usiok")
    elif t[0] == "isready":
        print("readyok")
    elif t[0] == "position":
        pos = ln.strip()
    elif t[0] == "go":
        if "9i9h" in pos:
            sys.exit(7)
        if "1i1h" in pos and not __import__("os").path.exists(__file__ + ".fast"):
            sys.stdout.flush()
            continue                    # 返事をしない (stop を待つ)
        n = int(t[2])
        print(f"info depth 3 nodes {n // 2} score cp 30 pv 2g2f 3c3d")
        print(f"info depth 4 nodes {n} score cp -40 pv 7g7f 3c3d")
        print("bestmove 7g7f")
    elif t[0] == "stop":
        print("bestmove 7g7f")
    elif t[0] == "quit":
        break
    sys.stdout.flush()
'''
HEAD = "id\tp_nodes\tqr_nodes\tgame_move\tmoves\n"


def main() -> int:
    ok = True

    def expect(cond: bool, what: str) -> None:
        nonlocal ok
        ok = ok and bool(cond)
        print(("  ok  " if cond else "  NG  ") + what)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        eng = d / "fake_engine.py"
        eng.write_text(ENGINE, encoding="utf-8")
        eng.chmod(0o755)
        (d / "eval").mkdir()
        (d / "eval" / "nn.bin").write_text("x")
        plan = d / "plan.tsv"
        plan.write_text(HEAD + "g1p1\t4000\t2000\t7g7f\t\n" + "g1p3\t4000\t2000\t2g2f\t7g7f 3c3d\n", encoding="utf-8")

        def run(out: str, *extra: str, plan_path: Path = plan) -> tuple[int, str]:
            cmd = [sys.executable, str(HERE / "regret_runner.py"), "--engine", str(eng), "--evaldir", str(d / "eval"),
                   "--plan", str(plan_path), "--out", str(d / out), "--threads", "1", "--hash", "16", *extra]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=dict(os.environ))
            return r.returncode, r.stdout + r.stderr

        def text(name: str) -> str:
            return (d / name).read_text(encoding="utf-8")

        rc, log = run("a")
        expect(rc == 0 and "RUNNER_DONE ok=5 skip=0 fail=0 positions_done=2 positions_left=0" in log, "plain run: 5 runs (P Q, P Q R)")
        expect("R_NONE g1p1" in log and not (d / "a" / "g1p1_R.log").exists() and (d / "a" / "g1p3_R.log").exists(),
               "R only when P's move differs from the game move")
        expect("> position startpos\n" in text("a/g1p1_P.log") and "> position startpos moves 7g7f\n" in text("a/g1p1_Q.log"),
               "a position with no moves before it")
        expect("> position startpos moves 7g7f 3c3d\n" in text("a/g1p3_P.log")
               and "> position startpos moves 7g7f 3c3d 2g2f\n" in text("a/g1p3_Q.log")
               and "> position startpos moves 7g7f 3c3d 7g7f\n" in text("a/g1p3_R.log"), "P, Q and R positions")
        expect("> go nodes 4000\n" in text("a/g1p3_P.log") and "> go nodes 2000\n" in text("a/g1p3_Q.log")
               and "> go nodes 2000\n" in text("a/g1p3_R.log"), "node counts from the plan")
        expect(all(text(f"a/{n}.log").rstrip("\n").split("\n")[-1].endswith("\tPROBE_RUN_DONE")
                   for n in ("g1p1_P", "g1p1_Q", "g1p3_P", "g1p3_Q", "g1p3_R")), "every record ends with PROBE_RUN_DONE")
        expect(log.count("RUNNER_FILE sha256=") == 4 and "threads=1 hash=16" in log and "nps=" in log, "fingerprints and settings in the log")
        expect("> setoption name FV_SCALE value 16\n" in text("a/g1p1_P.log") and "> setoption name USI_OwnBook value false\n" in text("a/g1p1_P.log")
               and "> setoption name PvInterval value 0\n" in text("a/g1p1_P.log") and "> setoption name PvInterval value 0\n" in text("a/g1p3_R.log"),
               "fixed options are sent, including PvInterval 0 (info lines are not thinned by time)")
        # 続きから
        (d / "a" / "g1p3_Q.log").write_text("  1.000\tinfo depth 1\n", encoding="utf-8")
        (d / "a" / "g1p3_R.log").unlink()
        rc, log = run("a")
        expect(rc == 0 and "RUNNER_DONE ok=2 skip=3 fail=0 positions_done=2" in log and (d / "a" / "g1p3_Q.log.old1").exists(),
               "resume: finished runs are skipped, a partial record is kept aside")
        expect("RUN_SKIP g1p3_P nodes=4000 20" in log, "resume: RUN_SKIP carries the node count of the record and a time stamp")
        # 過ぎた締め切り
        rc, log = run("b", "--no-start-after", "2020-01-01 00:00")
        expect(rc == 3 and "RUNNER_STOP_STARTING not_started=2" in log and "RUN_START" not in log and "positions_left=2" in log,
               "deadline in the past: nothing starts")
        # エンジンが落ちる局面
        bad = d / "bad.tsv"
        bad.write_text(HEAD + "g2p1\t4000\t2000\t9i9h\t\n" + "g2p3\t4000\t2000\t7g7f\t7g7f 3c3d\n", encoding="utf-8")
        rc, log = run("c", plan_path=bad)
        expect(rc == 1 and "RUN_FAIL g2p1_Q" in log and "RUN_DONE g2p3_Q" in log and "fail=1 positions_done=1 positions_left=1" in log
               and not (d / "c" / "g2p1_Q.log").exists() and (d / "c" / "g2p1_Q.log.fail1").exists(), "a failed run is kept aside and the next position goes on")
        # 上限の秒数を過ぎた回: 失敗で, 続きから流すと読み直す
        slow = d / "slow.tsv"
        slow.write_text(HEAD + "g3p1\t4000\t2000\t1i1h\t\n", encoding="utf-8")
        rc, log = run("t", "--test-limit-s", "0.3", plan_path=slow)
        expect(rc == 1 and "RUN_FAIL g3p1_Q" in log and "RUN_DONE g3p1_Q" not in log and (d / "t" / "g3p1_Q.log.fail1").exists()
               and not (d / "t" / "g3p1_Q.log").exists() and "PROBE_RUN_DONE" not in text("t/g3p1_Q.log.fail1"),
               "a run stopped by the time limit is a failure and leaves no finished record")
        (d / "fake_engine.py.fast").write_text("x")
        rc, log = run("t", "--test-limit-s", "0.3", plan_path=slow)
        expect(rc == 0 and "RUN_SKIP g3p1_P" in log and "RUN_DONE g3p1_Q" in log and "short=0" in log,
               "resume after a time-limit failure reads the run again")
        # 短い試し
        rc, log = run("d", "--nodes-override", "100")
        expect(rc == 2 and "RUNNER_BAD_ARGS" in log, "--nodes-override needs a _smoke directory")
        rc, log = run("d_smoke")
        expect(rc == 2 and "RUNNER_BAD_ARGS" in log, "a _smoke directory needs --nodes-override")
        rc, log = run("d_smoke", "--nodes-override", "100", "--only", "1")
        expect(rc == 0 and "> go nodes 100\n" in text("d_smoke/g1p1_P.log") and "> go nodes 50\n" in text("d_smoke/g1p1_Q.log")
               and "positions_done=1 positions_left=0" in log, "smoke: overridden node counts, first position only")
    print("REGRET_RUNNER_TEST " + ("ok" if ok else "NG"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
