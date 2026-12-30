#!/usr/bin/env bash
# Stage 1b of docs/new_positions_plan_2026-12-10.md: count the 64 downloaded files (no GPU). Run via scripts/detached.sh.
# CPU 16-27, nice 19, idle I/O. Work files under $DATA_ROOT/work/new_positions_s1b (temporary, removed by hand after).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
W="$DATA_ROOT/work/new_positions_s1b"
SRC="$DATA_ROOT/public/tanuki_nnue_pytorch_20240730_1"
OLD="$DATA_ROOT/work/task294/thin-both/full_thin.bin"
OUT="experiments/new_positions/stage1b_counts.json"
P=(taskset -c 16-27 nice -n 19 ionice -c3 "$VENV_PY" -I "$PWD/experiments/new_positions/count_stage1.py")
cd "$DATA_ROOT/work"   # not the data directory
[ -e "$W/scan.json" ]  || "${P[@]}" scan "$SRC" "$W" --files "$OLDPWD/experiments/new_positions/stage1_files.tsv" --workers 11
[ -e "$W/dedup.json" ] || "${P[@]}" dedup "$W" --workers 8
[ -e "$W/qs.json" ]    || "${P[@]}" qs "$W" --engine "$DATA_ROOT/engines/yaneuraou_binbo/speed-sfnn1536-vnni-pgo" \
                            --evaldir "$DATA_ROOT/eval_dirs/task313_fin_dk15b-full-sfnn1536-e8-ftperm" --threads 12
[ -e "$W/old.json" ]   || "${P[@]}" old "$W" "$OLD" --workers 10
"${P[@]}" report "$W" "$OLDPWD/$OUT"
echo "NP_STAGE1B_DONE $(date '+%F %T')"
