#!/usr/bin/env bash
# Stage 1c of docs/new_positions_plan_2026-12-10.md (§9): the 64 files -> quiescence leaves -> one row per position
# (make_full.py) -> |score| <= 3000 -> without the current rows' positions. Run via scripts/detached.sh.
# CPU 16-27, nice 19, idle I/O. Goes on from where it stopped when run again with the same command.
# touch "$W/STOP" stops it at the next file (qs) or the next stage (exit 3, NP_S1C_STOPPED in the log).
# Environment (the small check before the run sets these): NP_S1C_WORK, NP_S1C_SRC, NP_S1C_FILES, NP_S1C_OLD,
# NP_S1C_STEP (sample step for the stage 1b comparison: 50 for the real files, 1 for the copies of 1b's samples).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source scripts/env.sh
REPO="$PWD"
W="${NP_S1C_WORK:-$DATA_ROOT/work/new_positions_s1c}"
SRC="${NP_S1C_SRC:-$DATA_ROOT/public/tanuki_nnue_pytorch_20240730_1}"
FILES="${NP_S1C_FILES:-$REPO/experiments/new_positions/stage1_files.tsv}"
OLD="${NP_S1C_OLD:-$DATA_ROOT/work/task294/thin-both/full_thin.bin}"
STEP="${NP_S1C_STEP:-50}"
ENGINE="$DATA_ROOT/engines/yaneuraou_binbo/speed-sfnn1536-vnni-pgo"
EVALDIR="$DATA_ROOT/eval_dirs/task313_fin_dk15b-full-sfnn1536-e8-ftperm"
P=(taskset -c 16-27 nice -n 19 ionice -c3 "$VENV_PY" -I)
T=("${P[@]}" "$REPO/experiments/new_positions/make_stage1c.py")
MF=("${P[@]}" "$REPO/experiments/dedup/make_full.py")
echo "NP_S1C_START $(date '+%F %T') W=$W HEAD=$(git rev-parse --short HEAD) code_sha256=$(sha256sum experiments/new_positions/make_stage1c.py experiments/new_positions/run_stage1c.sh experiments/dedup/make_full.py | cut -c1-12 | tr '\n' ' ') files_sha256=$(sha256sum "$FILES" | cut -c1-12)"
mkdir -p "$W"
exec 9>"$W/.run.lock"                         # one run at a time on a work directory
flock -n 9 || { echo "NP_S1C_ALREADY_RUNNING $W $(date '+%F %T')"; exit 4; }
if [ -e "$W/STOP" ]; then echo "NP_S1C_RESUME STOP removed $(date '+%F %T')"; rm -f -- "${W:?}/STOP"; fi   # running again = go on
cd "$W"   # not the data directory
stop() { if [ -e "$W/STOP" ]; then echo "NP_S1C_STOPPED $1 $(date '+%F %T')"; exit 3; fi; }

"${T[@]}" qs "$SRC" "$W" --files "$FILES" --engine "$ENGINE" --evaldir "$EVALDIR" --threads 12 \
    --sample-step "$STEP" --ref "$REPO/experiments/new_positions/stage1b_raw/qs.json"
stop ledger
[ -e "$W/mfsrc.tsv" ] || "${T[@]}" ledger "$W"
stop scan
if [ ! -e "$W/mf/scan.json" ]; then
  rm -rf -- "${W:?}/mf"                     # a scan that stopped in between (this run's own temporary files)
  "${MF[@]}" scan "$W/mf" "$W/mfsrc" --ledger "$W/mfsrc.tsv" --workers 8 --mbps 0
fi
stop decide
if [ ! -e "$W/mf/dec/seal.json" ]; then
  for r in 0 1 2 3 4 5 6 7; do              # a residue that stopped between its arrays and its record
    [ -e "$W/mf/dec/r$r.json" ] || rm -f -- "${W:?}/mf/dec/r$r.keep.npy" "${W:?}/mf/dec/r$r.news.npy"
  done
  "${MF[@]}" decide "$W/mf" --workers 4 --mbps 0
fi
[ -e "$W/mf/dec/seal.json" ] || { echo "NP_S1C_FAIL no seal"; exit 1; }
stop write
if [ ! -e "$W/dd/full.json" ]; then
  rm -rf -- "${W:?}/dd"
  "${MF[@]}" write "$W/mf" "$W/mfsrc" "$W/dd" --cut 3000 --workers 6 --mbps 0
fi
rm -rf -- "${W:?}/mf/keys"                  # write does not read the key files (make_full.py's docstring)
stop index
[ -e "$W/idx/idx.json" ] || "${T[@]}" index "$W" "$W/dd/full_thin.bin"
stop old
[ -e "$W/idx/old.json" ] || "${T[@]}" old "$W" "$OLD" --workers 10
stop final
[ -e "$W/final/np_s1c.json" ] || "${T[@]}" final "$W"
stop verify
"${T[@]}" verify "$W"
echo "NP_S1C_DONE $(date '+%F %T')"
