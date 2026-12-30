#!/usr/bin/env bash
# 11/19: copy from the Xeon what the desktop lacks for the next base and for chunk 32: chunks 2-15 and 33-64 (were on the
# USB stick, now unplugged), the partial chunks 32 and 65, chunks.tsv, volume 3 (chunk 32's tail), volume 4's carry, and
# the LZMA2 index, onto the 1TB SSD. Checks every chunk against docs/suisho5_chunks.tsv and volume 3 against its sha256.
# Ends the log with "T280_COPY_EXIT rc=N".
set -euo pipefail
trap 'echo "T280_COPY_EXIT rc=$? $(date "+%F %T")"' EXIT
X=${BINBO_WORKER_HOST:-xeon-worker}   # the ssh alias of the worker (defined in ~/.ssh/config)
XC=${BINBO_WORKER_ROOT:?set BINBO_WORKER_ROOT to the home directory on the worker}/binbo-work/data/public/suisho5_chunks
XA=${BINBO_ARCHIVE_ROOT:?set BINBO_ARCHIVE_ROOT to the archive directory on the worker}/public/nodchip_suisho5_depth9
C=${BINBO_EXT_SSD:?set BINBO_EXT_SSD to the mount point of the external SSD}/binbo-shogi-data/public/suisho5_chunks
V=${BINBO_EXT_SSD:?set BINBO_EXT_SSD to the mount point of the external SSD}/suisho5_vols
REPO=$(cd "$(dirname "$0")/../.." && pwd)
files=(chunks.tsv suisho5_c032.partial.bin suisho5_c065.partial.bin)
for i in $(seq 2 15) $(seq 33 64); do files+=(suisho5_c$(printf %03d $i).bin); done
echo "START chunks $(date '+%F %T')"
rsync -a --partial --info=progress2 --no-inc-recursive -e ssh "${files[@]/#/$X:$XC/}" "$C/" | tr '\r' '\n' | grep -E 'to-chk=0/|%' | tail -1 || true
for i in $(seq 2 15) $(seq 33 64); do
  f=suisho5_c$(printf %03d $i).bin
  want=$(awk -F'\t' -v k=$i '$1==k {print $3}' "$REPO/docs/suisho5_chunks.tsv")
  got=$(nice -n 10 sha256sum < "$C/$f" | cut -c1-64)
  [ "$want" = "$got" ] || { echo "SHA_NG $f"; exit 1; }
done
echo "CHUNKS_OK 46 $(date '+%F %T')"
rsync -a --partial -e ssh $X:$XA/lzma2_index.tsv $X:$XA/shuffled.7z.003 $X:$XA/shuffled.7z.003.sha256 "$V/"
rsync -a --partial -e ssh $X:$XA/vol/carry/carry_96578334823.bin $X:$XA/vol/carry/carry_48211229987.bin "$V/carry/"
(cd "$V" && nice -n 10 sha256sum -c shuffled.7z.003.sha256)
echo "VOL3_OK $(date '+%F %T')"
