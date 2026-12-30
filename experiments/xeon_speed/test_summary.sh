#!/bin/bash
# speedtest.sh summary: a run without one yardstick (the 11/28 adopted-eval runs had no micro chunks) must still print
# its line (gawk stopped on a division by zero and printed nothing; mawk printed -nan). Synthetic records, no engines.
set -u
T=$(mktemp -d); trap 'rm -rf "${T:?}"' EXIT
mkdir -p "$T/work/speedtest/run" "$T/work/hashtest"
row() { printf '%s\t' "$1" 1 r 100 0 0 1000 10 x 2000 5000 20 x 1500 4000; printf '\n'; }
for k in tanuki aoba; do
  { row 1; row 2; row 3; row 4; echo "elapsed_ms=8000"; } > "$T/work/speedtest/run/x_${k}56000_c00.tsv"
done
echo 4 > "$T/work/speedtest/run/games"
out=$(SPEED_R=$T bash "$(dirname "$0")/speedtest.sh" summary 2>&1)
echo "$out" | grep -q '^SPEEDTEST_SUMMARY run ' || { echo "FAIL no summary line: $out"; exit 1; }
echo "$out" | grep -q 'micro_nps=na ' || { echo "FAIL empty part not na: $out"; exit 1; }
echo "$out" | grep -qi 'nan\|division' && { echo "FAIL nan: $out"; exit 1; }
# 3 of 4 rows in the window: cand 1000*3*10*2000/(3*10*5000)=400, tanuki 1000*20*1500/(20*4000)=375
echo "$out" | grep -q 'cand_nps=400 tanuki_nps=375 aoba_nps=375 ' || { echo "FAIL numbers: $out"; exit 1; }
echo "TEST_SUMMARY PASS"
