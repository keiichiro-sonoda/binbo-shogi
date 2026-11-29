#!/usr/bin/env bash
# Task 258 on the Xeon: download shuffled.7z.003 and .004 of the Suisho5 public data (Hugging Face nodchip/shogi_suisho5_depth9,
# MIT) to the archive HDD, check sha256 (values from the Hugging Face API, 11/7), then scan their LZMA2 resets, keep volume
# 4's carry slice (so volume 5 can later be decoded without 1-4), and extract chunks 33.. onto the SSD with
# t212_suisho5_vol.py. Chunk 32 is skipped (its start lies in the deleted volume 2; the partial from Task 212 stays).
# Ends the log with "T258_VOLS_EXIT rc=N".
set -euo pipefail
trap 'echo "T258_VOLS_EXIT rc=$? $(date)"' EXIT
A=${BINBO_ARCHIVE_ROOT:?set BINBO_ARCHIVE_ROOT to the archive directory on the worker}/public/nodchip_suisho5_depth9
R=${BINBO_WORKER_ROOT:?set BINBO_WORKER_ROOT to the home directory on the worker}/binbo-work/data
C=$R/public/suisho5_chunks
T=$R/bin/t212_suisho5_vol.py
cd "$A"
declare -A SHA=([shuffled.7z.003]=46e2674065b5577f791d8037a38f6e642a027ac2bbdc1393a355c5df57892fc6
                [shuffled.7z.004]=b4427c6de9bc7419920328929b21988ceffc31dd546d281e5d24447340dd4f29)
for V in shuffled.7z.003 shuffled.7z.004; do
  echo "${SHA[$V]}  $V" > $V.sha256
  URL=https://huggingface.co/datasets/nodchip/shogi_suisho5_depth9/resolve/main/$V
  echo "START $V $(date)"
  if [ ! -f $V ]; then
    for i in 1 2 3 4 5 6 7 8 9 10; do
      if curl -sS -L --fail --http1.1 --retry 10 --retry-all-errors --retry-delay 30 --speed-limit 100000 --speed-time 300 -C - -o $V.part "$URL"; then break; fi
      echo "curl attempt $i failed $(date), size $(stat -c %s $V.part)"; sleep 60
    done
    mv $V.part $V
  fi
  [ "$(stat -c %s $V)" = 24159191040 ]
  sha256sum -c $V.sha256            # also a file that was already there (gpt-6.1-sol, 1st round)
  rm -f vol/$V            # the sparse placeholder of the same size
  ln -s ../$V vol/$V
  echo "DL_OK $V $(date)"
done
nice -n 10 python3 "$T" scan --vol vol --index lzma2_index.tsv
nice -n 10 python3 "$T" carry --vol vol --index lzma2_index.tsv --volume 4
nice -n 10 ionice -c3 python3 "$T" extract --vol vol --index lzma2_index.tsv --out "$C" --from-chunk 33
echo "T258_EXTRACT_OK $(date)"
