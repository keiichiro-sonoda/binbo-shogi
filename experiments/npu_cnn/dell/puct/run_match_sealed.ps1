# Run one match without showing any score until every game is played (K2, RESULT_2026-11-29_kaggle.md). ASCII only.
# Usage: .\run_match_sealed.ps1 -A k2n16p_b1000 -B r5n16p_b1000 -Games 400 -Tag k2_main [-First 0]
# Refuses an existing tag (no appending to an old log). While playing, the log has only "GAME <n> done" lines; the
# scores go to runs\<tag>.jsonl. The result is printed only when match.py ended with rc 0 and --summarize finds games
# First..First+Games-1 exactly once each.
# -NoSummary (a match continued after a pause, reports/npu_bignet.md 5.8): play and stop at SEALED_PLAYED without any
# score; the one result over all parts comes later from summarize_sealed.py.
param([string]$A, [string]$B, [int]$Games = 20, [string]$Tag, [int]$First = 0, [string]$Py = "", [switch]$NoSummary)
# a continued part (First > 0) must not print a result of its own (stats review of the continuation, round 1, mid 3)
if (($First -ne 0) -and (-not $NoSummary)) { "SEALED_REFUSE $Tag First=$First needs -NoSummary"; exit 2 }
$env:PYTHONUTF8 = "1"
if (-not $Py) { $Py = (Get-Content "C:\ProgramData\npu-shogi\npu_python.txt" -TotalCount 1).Trim() }
$runs = Join-Path $PSScriptRoot "runs"
New-Item -ItemType Directory -Force $runs | Out-Null
$log = Join-Path $runs "$Tag.log"; $out = Join-Path $runs "$Tag.jsonl"
$mp = Join-Path $PSScriptRoot "match.py"
. (Join-Path $PSScriptRoot "npu_lock.ps1")
# the shared NPU lock for the whole match; Enter-NpuLock also writes a waiting note to the output, so keep the handle only
$npuLock = Enter-NpuLock -WaitMin 240 -What "sealed match $Tag" | Where-Object { $_ -is [IO.FileStream] } | Select-Object -Last 1
if (-not $npuLock) { "SEALED_FAIL $Tag no NPU lock"; exit 1 }
# the tag check comes after the lock, so two launches with one tag cannot both start
if ((Test-Path $log) -or (Test-Path $out)) { $npuLock.Dispose(); "SEALED_REFUSE tag $Tag exists"; exit 2 }
"SEALED_LOCK $Tag $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Add-Content $log
try {
& $Py -u $mp --config "$PSScriptRoot\engines_gen.json" --a $A --b $B --openings "$runs\openings.txt" --games $Games --first $First --tag $Tag --out $out --sealed *>> $log
$rc = $LASTEXITCODE
} finally { $npuLock.Dispose() }
"SEALED_PLAYED $Tag rc=$rc $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Add-Content $log
if ($rc -ne 0) { "SEALED_FAIL $Tag rc=$rc (no result printed)"; exit 1 }
if ($NoSummary) { "SEALED_HELD $Tag (no result printed; summarize_sealed.py)" | Add-Content $log; exit 0 }
& $Py -u $mp --openings "$runs\openings.txt" --summarize $out --tag $Tag --games $Games --first $First 2>&1 | Tee-Object -FilePath $log -Append
exit $LASTEXITCODE
