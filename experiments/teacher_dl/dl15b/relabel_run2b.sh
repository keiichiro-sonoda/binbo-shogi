#!/usr/bin/env bash
# r2 の続き (11/28 の TensorRT の測りで止めたあと)。CPU は 12〜15 (4〜11 と 16〜27 は別の仕事)。
# 流した起動役の公開用の写し: 場所の書き方だけを変え, 公開用の写し relabel_dl15b.py を呼ぶ。
set -euo pipefail
cd "$(dirname "$0")/../../.."
source scripts/env.sh
trap 'echo "RELABEL2_EXIT rc=$? $(date "+%F %T")"' EXIT
echo "=== RELABEL2B_META $(date '+%F %T') HEAD=$(git rev-parse --short HEAD) ==="
nice -n 10 taskset -c 12-15 "$VENV_PY" -I experiments/teacher_dl/dl15b/relabel_dl15b.py run --out "$DATA_ROOT"/work/relabel_dl15b/r2 --start 1000000000 --rows 3197210834 --workers 4
