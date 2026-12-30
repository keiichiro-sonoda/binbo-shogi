#!/usr/bin/env bash
# 11/19, at the author's request: download shuffled.7z volumes of the Suisho5 public data
# (Hugging Face nodchip/shogi_suisho5_depth9, MIT) onto the 1TB SATA SSD of the desktop, one after another, and check
# each against its size and the sha256 from the Hugging Face API (read 11/19). Volumes 2 and 3 are only for chunk 32
# (its first bytes lie in volume 2, its last bytes at the start of volume 3). Ends the log with "T280_DL_EXIT rc=N".
#   bash experiments/alphazero/t280_vols_dl.sh [volume numbers...]   (default: 2 3 5 6 7 8)
set -euo pipefail
trap 'echo "T280_DL_EXIT rc=$? $(date "+%F %T")"' EXIT
A=${BINBO_EXT_SSD:?set BINBO_EXT_SSD to the mount point of the external SSD}/suisho5_vols
declare -A SHA=([002]=7b315a7a00f5677920894cf647df9f198f81c0c2b19489659852c8d78869bf2d
                [003]=46e2674065b5577f791d8037a38f6e642a027ac2bbdc1393a355c5df57892fc6
                [005]=8a7a31a7292b802c66867a129fdb20a0bb41f07fefc11c38ce1f51d261de9eb7
                [006]=f3293a9dbb092b2f976ebdd903c1e0cf94e25cf16ff9b0a156be7ac328ded542
                [007]=b067c5f017028c503394417843fe24771dce46b281725390ae3b4196be145e7c
                [008]=ebe83cbbaf3bf15fca119eb521f15a5989a9be9e000fc40e5eeb46658bc452a9)
declare -A SIZE=([002]=24159191040 [003]=24159191040 [005]=24159191040 [006]=24159191040 [007]=24159191040 [008]=15521841976)
cd "$A"
VOLS=("$@"); [ ${#VOLS[@]} -gt 0 ] || VOLS=(2 3 5 6 7 8)
for n in "${VOLS[@]}"; do
  k=$(printf %03d "$n"); V=shuffled.7z.$k
  echo "${SHA[$k]}  $V" > $V.sha256
  URL=https://huggingface.co/datasets/nodchip/shogi_suisho5_depth9/resolve/main/$V
  echo "START $V $(date '+%F %T')"
  if [ ! -f $V ]; then
    for i in $(seq 1 20); do
      if curl -sS -L --fail --http1.1 --retry 10 --retry-all-errors --retry-delay 30 --speed-limit 100000 --speed-time 300 -C - -o $V.part "$URL"; then break; fi
      echo "curl attempt $i failed $(date '+%F %T'), size $(stat -c %s $V.part 2>/dev/null || echo 0)"; sleep 60
    done
    [ "$(stat -c %s $V.part)" = "${SIZE[$k]}" ]
    mv $V.part $V
  fi
  [ "$(stat -c %s $V)" = "${SIZE[$k]}" ]
  nice -n 10 sha256sum -c $V.sha256
  echo "DL_OK $V $(date '+%F %T')"
done
