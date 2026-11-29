#!/usr/bin/env bash
# Task 212 on the Xeon, after t212_dl.sh: index volume 2's LZMA2 resets, keep its carry slice (so volume 3 can later be
# decoded without volumes 1-2), and extract chunks 16.. onto the SSD. Ends the log with "T212_AFTER_EXIT rc=N".
set -euo pipefail
trap 'echo "T212_AFTER_EXIT rc=$? $(date)"' EXIT
A=${BINBO_ARCHIVE_ROOT:?set BINBO_ARCHIVE_ROOT to the archive directory on the worker}/public/nodchip_suisho5_depth9
R=${BINBO_WORKER_ROOT:?set BINBO_WORKER_ROOT to the home directory on the worker}/binbo-work/data
C=$R/public/suisho5_chunks
T=$R/bin/t212_suisho5_vol.py
DL=$R/logs/t212_dl.log
until grep -q T212_DL_EXIT "$DL"; do sleep 60; done
grep -q DL_OK "$DL"
test -f "$A/shuffled.7z.002"
cd "$A"
python3 "$T" scan --vol vol --index lzma2_index.tsv
python3 "$T" carry --vol vol --index lzma2_index.tsv --volume 2
mv "$C/suisho5_c016.partial.bin" "$C/old_t192_c016.partial.bin"
python3 "$T" extract --vol vol --index lzma2_index.tsv --out "$C" --from-chunk 16
# the 7z-made partial chunk 16 (Task 192) must be a prefix of the new chunk 16
cmp -n "$(stat -c %s "$C/old_t192_c016.partial.bin")" "$C/old_t192_c016.partial.bin" "$C/suisho5_c016.bin"
rm "$C/old_t192_c016.partial.bin"
echo "T212_PREFIX_OK"
