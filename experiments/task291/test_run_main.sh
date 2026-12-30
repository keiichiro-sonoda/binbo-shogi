#!/usr/bin/env bash
# run_t291.sh の main の待ち合わせの回帰テスト (数秒, エンジンなし)。実行役を偽物に差し替えた写しを一時置き場に作って流す。
#   1. 2 本とも正常: 先に rc=0 で終わった本があっても相方に STOP を置かず, 2 本を待って T291_MAIN_DONE まで進む
#   2. 片方が 0 以外で終わる: 相方に STOP を置き (T291_MAIN_STOP_OTHER), 2 本の終了コードを出して T291_MAIN_ABORT で止まる
# 相手のエンジンと評価関数の置き場所が無い環境では, 何もせずに通す (起動役がその有無を見るため)。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
for f in "$DATA_ROOT/engines/yaneuraou/source/YaneuraOu-by-gcc" "$DATA_ROOT/engines/yaneuraou/eval/nn.bin" \
         "$DATA_ROOT/engines/aobannue/AobaNNUE/source/YaneuraOu-by-gcc" "$DATA_ROOT/engines/aobannue/AobaNNUE/eval/nn.bin"; do
  [ -e "$f" ] || { echo "T291_TEST_MAIN SKIP (相手のエンジンがない: $f)"; exit 0; }
done
T=$(mktemp -d)
trap 'rm -rf "${T:?}"' EXIT
mkdir -p "$T/work" "$T/logs"
cat >"$T/stub.py" <<'PYEOF'
import os, sys, time
if sys.argv[1] == "selftest":
    sys.exit(0)
out = sys.argv[sys.argv.index("--out") + 1]
name = os.path.basename(out)
os.makedirs(out, exist_ok=True)
steps = 5 if name.endswith("nobook") else (8 if os.environ.get("STUB_FAIL") is None else 40)
for i in range(steps):
    if name == os.environ.get("STUB_FAIL") and i == 2:
        print("T291_FATAL stub"); sys.exit(5)
    if os.path.exists(os.path.join(out, "STOP")):
        print("T291_STOPPED stub"); sys.exit(3)
    time.sleep(0.2)
print("T291_DONE stub")
PYEOF
sed -e "s#^WORK=.*#WORK=\"$T/work\"#; s#^M=.*#M=\"$T/stub.py\"#; s#^S=.*#S=\"$T/stub.py\"#; s#^PY=.*#PY=(python3)#; s#^PYS=.*#PYS=(python3)#" \
    -e "s#^      sleep 10\$#      sleep 0.3#; s#^source scripts/env.sh\$#source scripts/env.sh; LOGS_DIR=\"$T/logs\"#" \
    -e 's#"\$avail_mb" -gt 16000#"$avail_mb" -gt 0#' experiments/task291/run_t291.sh >"$T/run.sh"
# 空きメモリの関門 (16GB) は, このテストの対象 (2 本の待ち合わせ) ではない。ほかの仕事がメモリを使っている間も通るように外す
grep -q "sleep 0.3" "$T/run.sh" && grep -q "$T/stub.py" "$T/run.sh" && grep -q '"$avail_mb" -gt 0 ' "$T/run.sh" || { echo "T291_TEST_MAIN NG: 写しの差し替えが効いていない" >&2; exit 1; }
fail() { echo "T291_TEST_MAIN NG: $1" >&2; sed "s#$T#<tmp>#g" "$T/out" >&2; exit 1; }
# 1. 正常 (aoba だけ): nobook が先に rc=0 で終わる
rc=0; bash "$T/run.sh" main aoba >"$T/out" 2>&1 || rc=$?
[ "$rc" = 0 ] || fail "正常の流れが rc=$rc"
grep -q "T291_MAIN_DONE" "$T/out" && grep -q "T291_MAIN_OPPONENT_DONE .* opponent=aoba" "$T/out" || fail "完了の印がない"
[ "$(grep -c "T291_MAIN_RC .* opponent=aoba cond=\(book\|nobook\) rc=0" "$T/out")" = 2 ] || fail "rc=0 の行が 2 つでない"
! grep -q "T291_MAIN_STOP_OTHER" "$T/out" || fail "正常なのに STOP を置いた"
[ ! -e "$T/work/X_aoba_book/STOP" ] && [ ! -e "$T/work/X_aoba_nobook/STOP" ] || fail "正常なのに STOP のファイルがある"
grep -q "T291_DONE stub" "$T"/logs/t291_X_aoba_book_*.log || fail "定跡ありの本が最後まで進んでいない"
# 2. 片方が落ちる (tanuki の nobook が rc=5): book に STOP, 次の相手には進まない
rc=0; STUB_FAIL=X_tanuki_nobook bash "$T/run.sh" main tanuki >"$T/out" 2>&1 || rc=$?
[ "$rc" = 1 ] || fail "片方が落ちたのに rc=$rc"
grep -q "T291_MAIN_STOP_OTHER .* opponent=tanuki" "$T/out" && [ -e "$T/work/X_tanuki_book/STOP" ] || fail "相方に STOP を置いていない"
grep -q "T291_MAIN_RC .* opponent=tanuki cond=book rc=3" "$T/out" && grep -q "T291_MAIN_RC .* opponent=tanuki cond=nobook rc=5" "$T/out" || fail "終了コードの行が違う"
grep -q "T291_MAIN_ABORT" "$T/out" && ! grep -q "T291_MAIN_DONE\|T291_MAIN_OPPONENT_DONE" "$T/out" || fail "止まっていない"
# 3. 出力先がもうあるときは始めない
rc=0; bash "$T/run.sh" main aoba >"$T/out" 2>&1 || rc=$?
[ "$rc" = 1 ] && grep -q "出力先がもうある" "$T/out" || fail "出力先があるのに始めた"
echo "T291_TEST_MAIN OK"
