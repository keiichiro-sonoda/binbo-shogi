#!/usr/bin/env bash
# Task 212 on the Xeon: download shuffled.7z.002 next to .001 on the archive HDD, check sha256. Ends with T212_DL_EXIT.
set -euo pipefail
trap 'echo "T212_DL_EXIT rc=$? $(date)"' EXIT
D=${BINBO_ARCHIVE_ROOT:?set BINBO_ARCHIVE_ROOT to the archive directory on the worker}/public/nodchip_suisho5_depth9
cd "$D"
V=shuffled.7z.002
SHA=7b315a7a00f5677920894cf647df9f198f81c0c2b19489659852c8d78869bf2d
echo "$SHA  $V" > $V.sha256
URL=https://huggingface.co/datasets/nodchip/shogi_suisho5_depth9/resolve/main/$V
echo "START $(date)"
if [ ! -f $V ]; then
  for i in 1 2 3 4 5 6 7 8 9 10; do
    if curl -sS -L --fail --http1.1 --retry 10 --retry-all-errors --retry-delay 30 --speed-limit 100000 --speed-time 300 -C - -o $V.part "$URL"; then break; fi
    echo "curl attempt $i failed $(date), size $(stat -c %s $V.part)"; sleep 60
  done
  sha256sum -c <(echo "$SHA  $V.part")
  mv $V.part $V
fi
ln -sf ../$V vol/$V
echo "DL_OK $(date)"
