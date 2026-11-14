#!/usr/bin/env bash
# scripts/job_queue.sh — 実験を 1 本ずつ順に流す, ファイルだけで操る待ち行列.
#
# 置き場所 Q (既定 $DATA_ROOT/work/queue/<名前>):
#   Q/pending/NNN_<tag>.sh   これから流すジョブ (bash で実行)。名前の順に 1 本ずつ取る。足す・消す・番号を変えるのは
#                            いつでもよい (取るのは前のジョブが終わったとき)。
#   Q/running/               今流しているジョブ (1 本)
#   Q/done/NNN_<tag>.sh.rc   終わったジョブと終了コード, ログは $LOGS_DIR/q_<名前>_<tag>_<時刻>.log
#   Q/STOP                   置くと, 今のジョブが終わったところで止まる (今のジョブは止めない)
# 待ち合わせは done/ の .rc ファイルで (プロセス名で待たない, AGENTS.md)。
#
# 使い方:  scripts/detached.sh q_main scripts/job_queue.sh main
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=/dev/null
source "$here/env.sh" >/dev/null
name="${1:?queue name}"
Q="${DATA_ROOT:-$HOME/binbo-shogi-data}/work/queue/$name"
logs="${LOGS_DIR:-${DATA_ROOT:-$HOME/binbo-shogi-data}/logs}"
mkdir -p "$Q/pending" "$Q/running" "$Q/done" "$logs"
echo "QUEUE $name start $(date '+%F %T') dir=$Q"
while true; do
  if [ -e "$Q/STOP" ]; then echo "QUEUE $name stop $(date '+%F %T')"; break; fi
  job="$(ls "$Q/pending" 2>/dev/null | grep -E '\.sh$' | sort | head -1 || true)"
  if [ -z "$job" ]; then sleep 30; continue; fi
  mv "$Q/pending/$job" "$Q/running/$job"
  log="$logs/q_${name}_${job%.sh}_$(date +%Y%m%d-%H%M%S).log"
  echo "QUEUE $name run $job $(date '+%F %T') log=$log"
  set +e
  (cd "$here/.." && bash "$Q/running/$job") > "$log" 2>&1
  rc=$?
  set -e
  mv "$Q/running/$job" "$Q/done/$job"
  echo "$rc $(date '+%F %T') $log" > "$Q/done/$job.rc"
  echo "QUEUE $name done $job rc=$rc $(date '+%F %T')"
done
