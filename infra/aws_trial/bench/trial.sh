#!/usr/bin/env bash
# 借りた機械 (AWS) の中で流す測り (判定ではない)。結果と条件: reports/aws_trial_2026-11-28.md。
# 2026-11-21 の Xeon の測り (reports/xeon_judge_speed_2026-11-21.md) と同じ 40 本 × 16 局 = 640 局を指し直し,
# 速さだけを比べる。対局の中身は指紋 (speedtest.sh summary の games=) で Xeon と同じことを照らす。勝敗は数えない。
#   bash trial.sh env          機械の記録 (型, CPU, メモリ, AZ, spot の印)
#   bash trial.sh list         base.sh (40 本) を作る (speedtest.sh list)
#   bash trial.sh x40          Xeon の A と同じ: 同時 40 本 (32 コアに 40 本)
#   bash trial.sh p32          同時 32 本 (1 コアに 1 本)
#   bash trial.sh resume       止めて続きから流す確かめ (r32): 同時 32 本で流し, KILL_AFTER 本 (既定 4) 済んだら
#                              全部を止め, 途中の .part を捨て, 済んでいない本だけを流し直す
#   bash trial.sh adopt        2026-11-28 の時点の採用の評価関数 (task299_fin_dl15b-k175-x8-e8-fx) と, 同じ時点の物差し (tanuki- 16 万, AobaNNUE 5.6 万)
#                              で 32 本 × 16 局 = 512 局, 同時 32 本, ハッシュ表 128MB。種は判定の組と重ならない 29806000 台。
#                              Xeon に同じ対局の記録は無い (速さの目安だけ)。同じものを 2 回流し (adopt, adopt2) 指紋が同じことを見る
#   bash trial.sh summary      speedtest.sh summary (1 回 1 行) + 止めた記録
#   bash trial.sh all          env から summary までを順に, ssh が切れても続くよう切り離して流す。
#                              進みは trial_all.log, 終わりの印は TRIAL_ALL_DONE rc=<数> (同じログの最後の行)
# 要るもの: 対局の列を流す道具 speedtest.sh (experiments/xeon_speed/) と, 前の測りで作った対局の命令の一覧 chunks_p28.sh (このリポジトリの公開版には無い)。
# 評価関数の土台の学習データ (Hugging Face の washiun/Knowledge_distilled_dataset_by_DLSuisho15b_unique) はライセンスの記載なし。
# 重みとデータは再配布しない。物差しの tanuki- と AobaNNUE は GPL-3.0。出どころの正本: docs/USED_COMPONENTS.md
set -u
R=${TRIAL_R:-$HOME/binbo-work/data}; W=$R/work/speedtest; H=$R/work/hashtest
cd "$W" || exit 2
S="bash $W/speedtest.sh"; G=${GAMES:-16}
ts() { date '+%F %T'; }
case ${1:?} in
env)
  TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
  md() { curl -s -H "X-aws-ec2-metadata-token: $TOKEN" "http://169.254.169.254/latest/meta-data/$1"; }
  { echo "TRIAL_ENV $(ts) type=$(md instance-type) az=$(md placement/availability-zone) life=$(md instance-life-cycle)"
    echo "TRIAL_ENV spot_action=$(md spot/instance-action | head -c 200) (404 の本文なら予告なし)"
    echo "TRIAL_ENV boot=$(cat /var/log/binbo-trial-boot) auto_stop_min=$(cat /var/log/binbo-trial-auto-stop-minutes)"
    echo "TRIAL_ENV nproc=$(nproc) $(grep -m1 'model name' /proc/cpuinfo) mem_kB=$(awk '/MemTotal/{print $2}' /proc/meminfo)"
    lscpu | grep -E 'Thread|Core|Socket|NUMA node\(s\)|L3|MHz' | sed 's/^/TRIAL_ENV   /'
    echo "TRIAL_ENV kernel=$(uname -r) $(. /etc/os-release; echo "$PRETTY_NAME")"
    echo "TRIAL_ENV engine_nodes $(bash "$W/speedtest.sh" nodes "$R/engines/yaneuraou_wide/wide-avx2" "$R/eval_dirs/task279_fin_c64x4-fx")"
  } | tee -a "$W/trial.log" ;;
list)
  $S list | tee -a "$W/trial.log"
  # adopt.sh: tanuki- / AobaNNUE の元の命令の形のまま, 評価関数・物差しのノード数・種・記録の名前だけを替える
  AD=task299_fin_dl15b-k175-x8-e8-fx
  t=$(grep -m1 -- '--b-nodes 56000 ' "$H/chunks_p28.sh"); a=$(grep -m1 -- '--b-nodes 20000 ' "$H/chunks_p28.sh")
  for i in $(seq 0 15); do sd=$((29806000 + 100 * i)); c=$(printf %02d "$i")
    for pair in "tanuki|$t|56000|160000" "aoba|$a|20000|56000"; do
      IFS='|' read -r k line old new <<< "$pair"
      out="$H/h128p28_adopt_${AD}_${k}${new}_c${c}_seed${sd}_n100.tsv"
      printf '%s\n' "$line" | sed -E -e "s#--a-eval [^ ]+ #--a-eval $R/eval_dirs/$AD #" -e "s#--b-nodes $old #--b-nodes $new #" \
        -e "s#--seed [0-9]+ #--seed $sd #" -e "s#$H/h128p28_[^ ]*\.tsv#$out#g"
    done
  done > adopt.sh
  echo "TRIAL_LIST adopt.sh $(wc -l < adopt.sh) commands, eval=$(grep -c "eval_dirs/$AD " adopt.sh) tanuki160k=$(grep -c -- '--b-nodes 160000 ' adopt.sh) aoba56k=$(grep -c -- '--b-nodes 56000 ' adopt.sh) outs=$(grep -o 'h128p28_adopt_[^ ]*\.tsv' adopt.sh | sort -u | wc -l)" | tee -a "$W/trial.log"
  [ "$(wc -l < adopt.sh)" = 32 ] || exit 4 ;;
adopt|adopt2) $S run "$1" GAMES=$G PAR=32 LIST=adopt.sh | tee -a "$W/trial.log" ;;
x40) $S run x40 GAMES=$G PAR=40 | tee -a "$W/trial.log" ;;
p32) $S run p32 GAMES=$G PAR=32 | tee -a "$W/trial.log" ;;
resume)
  name=r32; PAR=${PAR:-32}; K=${KILL_AFTER:-4}
  [ -e "$name" ] && { echo "TRIAL $name exists"; exit 5; }
  mkdir -p "$R/jobs"; mkdir "$R/jobs/.busy" 2>/dev/null || { echo TRIAL_LOCKED; exit 3; }
  trap 'rmdir "$R/jobs/.busy"' EXIT
  mkdir "$name"; echo "$G" > "$name/games"
  sed -e "s/--games 100 /--games $G /" -e "s#$H/h128p28_#$W/$name/#g" base.sh > "$name/chunks.sh"
  [ "$(grep -c "$W/$name/" "$name/chunks.sh")" = 40 ] || { echo TRIAL_BAD_LIST; exit 4; }
  rec() { printf '%s\t%s\n' "$(ts)" "$*" | tee -a "$name/resume_record.txt"; }
  rec "start1 par=$PAR kill_after=$K"
  # 1 回目: 自分の組 (setsid) で流し, K 本が済んだら組ごと止める (予定の中断。勝敗は見ない, 数えるのは済んだ本の数だけ)
  setsid bash -c "tr '\n' '\0' < '$name/chunks.sh' | xargs -0 -P $PAR -I{} bash -c '{}'" &
  sid=$!
  t0=$(date +%s)
  until [ "$(ls "$name"/*.tsv 2>/dev/null | wc -l)" -ge "$K" ] || [ $(( $(date +%s) - t0 )) -gt 1800 ]; do sleep 2; done
  kill -TERM -- "-$sid" 2>/dev/null; wait "$sid" 2>/dev/null
  sleep 3
  left=$(awk -v s="$sid" '$6 == s' /proc/[0-9]*/stat 2>/dev/null | wc -l)
  [ "$left" = 0 ] || { kill -KILL -- "-$sid" 2>/dev/null; sleep 1; }
  done1=$(ls "$name"/*.tsv 2>/dev/null | wc -l); parts=$(ls "$name"/*.part 2>/dev/null | wc -l)
  rec "stop planned done=$done1 discarded_parts=$parts leftover_procs=$left"
  rm -f "$name"/*.part
  # 2 回目: 済んでいない本だけ (済んだ本 = .part から改名された .tsv。命令は 1 回目と同じ行のまま)
  while IFS= read -r line; do out=$(printf '%s\n' "$line" | grep -o -- "&& mv [^ ]* [^ ]*" | awk '{print $4}')
    [ -e "$out" ] || printf '%s\n' "$line"; done < "$name/chunks.sh" > "$name/chunks2.sh"
  rec "start2 todo=$(wc -l < "$name/chunks2.sh")"
  tr '\n' '\0' < "$name/chunks2.sh" | xargs -0 -P "$PAR" -I{} bash -c '{}'
  ok=$(grep -l '^status=ok' "$name"/*.tsv 2>/dev/null | wc -l)
  rec "done2 tsv=$(ls "$name"/*.tsv | wc -l) status_ok=$ok parts=$(ls "$name"/*.part 2>/dev/null | wc -l)"
  ;;
summary) { $S summary; for f in */resume_record.txt; do [ -e "$f" ] && sed "s#^#TRIAL_RESUME $f #" "$f"; done; } | tee -a "$W/trial.log" ;;
all)
  [ -e trial_all.log ] && { echo "TRIAL trial_all.log exists"; exit 5; }
  setsid nohup bash -c 'rc=0; for c in env list x40 p32 resume adopt adopt2 summary; do
      echo "TRIAL_ALL step $c $(date "+%F %T")"; bash trial.sh "$c" || { rc=$?; echo "TRIAL_ALL failed $c rc=$rc"; break; }; done
    echo "TRIAL_ALL_DONE rc=$rc $(date "+%F %T")"' > trial_all.log 2>&1 < /dev/null &
  echo "TRIAL_ALL started (log $W/trial_all.log)" ;;
*) echo "unknown command"; exit 2 ;;
esac
