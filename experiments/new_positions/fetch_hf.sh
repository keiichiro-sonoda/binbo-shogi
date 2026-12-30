#!/usr/bin/env bash
# Fetch the files listed in a TSV (file, bytes, sha256) from a Hugging Face dataset at a pinned revision.
# Resumable: a finished file (right size) is skipped; a partial <file>.part is continued with curl -C -.
# Every finished file is checked against the sha256 in the list (the LFS sha256 the Hub's API gives) before it is
# renamed to its final name. Nothing is executed from the downloaded data. Nothing outside <dest> is written.
#
#   fetch_hf.sh <list.tsv> <dest dir> <repo id> <revision>
#
# Log lines: FETCH_START, FETCH_SKIP, FETCH_OK <file> <bytes> <sha256> <utc>, FETCH_BAD (sha256 or size mismatch:
# the .part is renamed to .bad and the script stops), FETCH_ALL_DONE n=<files> bytes=<sum>.
# Stop: touch <dest>/STOP (checked between files).
set -euo pipefail
LIST=${1:?list}; DEST=${2:?dest}; REPO=${3:?repo}; REV=${4:?revision}
mkdir -p "$DEST"
echo "FETCH_START repo=$REPO rev=$REV list=$LIST dest=$DEST $(date '+%F %T %Z')"
n=0; sum=0
while IFS=$'\t' read -r f bytes sha; do
  case "$f" in ''|'#'*|file) continue ;; esac
  out="$DEST/$f"
  if [ -e "$DEST/STOP" ]; then echo "FETCH_STOPPED before $f $(date '+%F %T %Z')"; exit 0; fi
  if [ -e "$out" ] && [ "$(stat -c %s "$out")" = "$bytes" ]; then
    echo "FETCH_SKIP $f"; n=$((n+1)); sum=$((sum+bytes)); continue
  fi
  url="https://huggingface.co/datasets/$REPO/resolve/$REV/$f"
  curl -sS -L --fail --retry 5 --retry-delay 10 -A "generic-client" -C - -o "$out.part" "$url"
  got=$(stat -c %s "$out.part")
  h=$(sha256sum "$out.part" | cut -d' ' -f1)
  if [ "$got" != "$bytes" ] || [ "$h" != "$sha" ]; then
    mv "$out.part" "$out.bad"
    echo "FETCH_BAD $f size=$got want=$bytes sha256=$h want=$sha"; exit 1
  fi
  mv "$out.part" "$out"
  echo "FETCH_OK $f $bytes $h $(date -u '+%FT%TZ')"
  n=$((n+1)); sum=$((sum+bytes))
done < "$LIST"
echo "FETCH_ALL_DONE n=$n bytes=$sum $(date '+%F %T %Z')"
