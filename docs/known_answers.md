# 答えの分かっている問いの台帳 (2026-11-02 〜, 書き換え続ける文書)

目的 (AGENTS.md「方針 (作者)」, 11/2): 今は高い方法 (深い読みの対局, 多い局数) でしか出せない結論を, 安い方法でも同じように出せるかを確かめる。その「正解」をここに並べる。

**11/8 に区切った (作者)**: 安い判定は確かめた範囲でしか使えず (幅 256 の弱い側で合格, 幅 512 では確かめきれず決まらなかった), 使える条件が少なすぎる。評価関数の実験は GPU の学習が律速で, 判定を安くしても速さはほとんど変わらない。今の目的は AGENTS.md (GPU 1 時間あたりの強さで実験を選び, 判定は深い読み)。この台帳は記録として残し, 判定そのものが一番重い場面 (探索の設定の調整など) で安い方法が必要になったら, 下の決まりのまま使う。

## 決まり (作者, 11/2)
- 問いは **型** ごとに **開発用** と **確認用** に分ける。
- 安い方法を作ったり直したりするのは, 開発用の問いだけで行う。決め切ってから, 確認用の問いで 1 回だけ確かめる。確認用に当てたあとで方法を直したら, その確認用の問いは開発用に移り, 新しい確認用の問いが要る。
- 同じ型でも, 条件 (同じノード数か同じ持ち時間か, 深さ, ネットの大きさ) と差の大きさの範囲をそろえる。Task 216 では, L8 は 20 以上離れたものの順序は合ったが, F204 の近く (±20) は並べられなかった。
- 安い方法の事前登録には, どの型・どの範囲の問いに使う方法か, どの問いを開発用・確認用に使うかを書く。
- 問いに使った記録の場所 (対局の TSV など) も書く。安い方法の多くは, 同じ対局の記録を使い直せる。

## 型
| 型 | 問いの形 | 例 | 安い方法の候補 |
|---|---|---|---|
| ① 評価関数どうしの差 | A と B はどちらが強いか, 差はいくつか (条件つき) | F512 − F204 (8 倍の深さ, 同じ持ち時間) = +17.1 | L8, 直接対局, 局数を減らす, 後悔の代理 |
| ② 深さで結論が変わるか | 浅い所での差や最適が, 深くでも同じか | F512 − F204: 1 倍 −23.2 → 4 倍 +6.0 / +10.5 → 8 倍 +17.1 | 浅い段からの外挿, 働く深さの数え上げ |
| ③ 探索のパラメータの最適値 | 数値 P の最適値はどこか (深さ N で) | FV_SCALE は 10 万ノードで 16 が最良 (Task 201) | 浅い対局, 後悔の代理 (Task 236), 働く深さの数え上げ (Task 237) |

## ① 評価関数どうしの差
- 分け方 (11/2 に決めた): **Task 220 までを開発用, Task 221 以降を確認用** にする (時期で分ける)。
- 差の大きさの範囲ごとに分けて使う: 大きな差 (|差| ≥ 20) と近い差 (|差| < 20)。
- 一覧 (11/2 01:30): Claude のエージェント (claude-sonnet-5-5) が Task 142〜234 のレポートから抜き出し, Claude が 7 行を元のレポート・STATUS・全体地図と照らして一致を確かめた (+10.7, +28.6, +51.4, +52.9, −0.4, −98.2, +12.0)。数字は報告の表記のまま。
- TSV はどれも `~/binbo-shogi-data/logs/` にある (名前の作り方は下)。安い方法 (L8, 直接対局, 局数を減らすなど) の多くは, この対局の記録をそのまま使い直して確かめられる。

範囲: 事前登録の主判定・採用前の確認・報告が表に CI つきで載せた比べ。数字は報告の表記のまま (差は Elo, 95% CI)。組ごと・物差しごとの内訳は、決まりに使われたもの (確認の「物差し 2 本」と「micro」) 以外は省いた。`docs/PROJECT_MAP.md` の ID は Task 番号の後ろの括弧。「開発用 = Task 220 まで, 確認用 = Task 221 以降」は `docs/known_answers.md` (11/2) の分け方。

### 枠の略記と TSV の名前

- 共通: 候補は 1 手 10 万ノード固定, 置換表は既定。相手は外部の物差し (tanuki- Háo, AobaNNUE, 確認のときだけ つようら王11micro)。3 組 = s280 / s281 / s282 (seed 20280000 / 20281000 / 20282000 + 100·i, i = 0〜7, 序盤が重ならない)。「4,800 局/腕 (2,400 対)」= 3 組 × 物差し 2 本 × 800 局。差は同じ序盤・先後のペアで bootstrap (`std_frame.delta_sets`)。
- **対局のあいだの状態 (どの枠も共通, 11/2 に分かった)**: 1 チャンク (100 局) を 1 つのエンジンのプロセスで指し, やねうら王は `isready` のときだけ置換表と history を消す (`usinewgame` では消さない)。`isready` はプロセスの最初の 1 回だけなので, チャンクの中の対局のあいだで置換表と history が持ち越される (本番は対局ごとに消える)。この表の答えはどれもこの条件で出したもの。安い方法をこの答えに当てるときは, 同じ条件 (持ち越しあり, 1 チャンク 100 局) にそろえる。持ち越しが差を変えるかは, Task 209 の WSD − C の 1 つだけを下の注で測った。ほかの答えは測っていない (`docs/search_tuning_plan.md` §4c, 対局プログラムの `--isready-each-game`)。
  - 条件の注 (Task 240, 11/2 16:56): Task 209 の WSD − C (+31.6 [+18.2, +44.9] (4 つの腕に共通の引き直しの区間。Task 209 の報告の区間は [+18.2, +45.1])) を, 対局ごとに消して (`--isready-each-game 1`) 同じ序盤・seed で指し直すと +25.1 [+11.5, +38.9]。ずれ −6.5 [−25.5, +12.0] (`NO_SHIFT_SEEN`), 向きは残った (`ANSWER_HOLDS`)。見えるのは約 19 Elo より大きなずれだけで, −6.5 は選び方による平均への戻り (約 −6) と同じ程度。大きな差の 1 つ (256 の土台どうし, 仕上げ前) だけで, 近い差の答えには広げない。① の答えを持ち越しありのまま使い続けるか, 持ち越しなしで出し直すかは作者が決める (`reports/task240_frame_carryover.md`)。
  - 作者の決定 (11/2 18:57): ① は持ち越しなしで統一する。出し直した開発用の答えは下の「開発用・持ち越しなし (Task 243)」の節。この表の答え (持ち越しあり) は記録として残す。
- **R127**: tanuki- 2 万 / AobaNNUE 1 万 / micro 1.1 万 (Task 127 較正, Task 127〜185)。**R186**: tanuki- 4 万 / AobaNNUE 1.4 万 / micro 1.55 万 (Task 186 較正, Task 187〜202)。**R203**: tanuki- 5.6 万 / AobaNNUE 2 万 / micro 2.2 万 (Task 203b 較正, Task 205〜)。
- **R127old** (Task 142 だけ): R127 の物差しで、組が旧 3 組 std (seed 20272001-08) / conf135 (20273501-08) / conf138 (20273601-08)。
- **L8**: R203 の全ノード数を 1/8 (候補 12,500 / tanuki- 7,000 / AobaNNUE 2,500), 置換表 64 MB 両側, 3 組 4,800 局/腕。**X4**: R203 の全ノード数 ×4 (F204 40 万 / tanuki- 22.4 万 / AobaNNUE 8 万), 置換表 既定 1 GiB, 3 組 4,800 局/腕。**X8**: ×8 (F204 80 万 / tanuki- 44.8 万 / AobaNNUE 16 万 / micro 17.6 万), 置換表 既定 1 GiB。
- 確認組 `confNNN` = `std_frame.spaced_set(seed 基準)` (8 チャンク × 100 局, seed 基準 + 100·i, 一度も使っていない序盤)。
- 印: **【256↔512】** = 幅 256 と 512 のネットどうしの比べ。**【等時間】** = 持ち時間をそろえるためにノード数の比をかけた比べ (比と実ノード数を枠に書く)。**【形状】** = 隠れ層の形が違う。
- TSV の場所: `~/binbo-shogi-data/logs/` (= `$LOGS_DIR`)。名前は `<接頭辞>_<評価名>_<tanuki|aoba|micro><物差しのノード数>_c00〜c07_seed<S>_n100.tsv` (1 ファイル = 1 チャンク 100 局。`experiments/alphazero/std_frame.py` の `tsv_names`, L8 は `t216_lowfi.py` の `chunk_list` が組み立てる)。表の最後の列は「接頭辞 : 評価名」だけを書く (評価名は `taskNNN_…` 形式)。接頭辞の `s28x` は s280, s281, s282 の 3 つ。

### 開発用 (Task 142〜220)

| Task (地図 ID) | A − B | 枠・条件 | 結果 | 判定語 | 報告 | TSV (接頭辞 : 評価名) |
|---|---|---|---|---|---|---|
| 142 (T13, §3) | task142_finetune − task129 (採用 eval) | R127old, 1x 同ノード, 旧 3 組, 4,800 局 | +29.5 [+15.4, +43.5] | ADOPT_CANDIDATE | reports/task142_public_suisho5.md | std, conf135, conf138 : task142_finetune, task129_student_64m_qsrel_e12 (tanuki20000, aoba10000) |
| 142 確認 | task142_finetune − task129 | R127, 確認組 conf142 (seed 20273701-08), 物差し 2 本 各 800 局 | +47.3 [+23.5, +71.4] | (確認で点推定 > 0) | 同上 | conf142 : 同上 |
| 142 (T13) | task142_mix − task129 | R127old, 1x, 旧 3 組, 4,800 局 | −11.3 [−25.3, +2.6] | NEUTRAL | 同上 | std, conf135, conf138 : task142_mix, task129_student_64m_qsrel_e12 |
| 143 (F01) | lr5e-6_e2 − task142_finetune | R127, 1x, 3 組 4,800 局 | −9.4 [−23.4, +4.6] | NO_BETTER | reports/task143_finetune_sweep.md | s28x : task143_lr5e-6_e2, task142_finetune |
| 143 (F01) | lr2e-5_e2 − task142_finetune | 同上 | −5.2 [−19.4, +8.8] | NO_BETTER | 同上 | s28x : task143_lr2e-5_e2 |
| 143 (F01) | lr1e-5_e1 − task142_finetune | 同上 | −17.0 [−31.2, −2.8] | NO_BETTER (この腕の CI は上限も負) | 同上 | s28x : task143_lr1e-5_e1 |
| 143 (F01) | lr1e-5_e4 − task142_finetune | 同上 | +7.2 [−7.1, +21.4] | NO_BETTER | 同上 | s28x : task143_lr1e-5_e4 |
| 145 | task142_finetune − task129 | R127, 1x, 3 組 4,800 局 (旧 3 組でなく新しい組での再測定) | +32.5 [+18.7, +46.4] | (記述) | reports/task145_suisho5_student.md | s28x : task142_finetune, task129_student_64m_qsrel_e12 |
| 145b (§3) | 水匠5 の生徒 12 周目 (task145_suisho5_student_final) − task129 | R127, 1x, 3 組 4,800 局 | +102.5 [+87.6, +117.6] | (基準) | 同上 | s28x : task145_suisho5_student_final (tanuki20000, aoba10000) |
| 145b | 水匠5 の生徒 12 周目 − task142_finetune (採用中) | 同上 | +70.1 [+55.0, +85.2] | (基準) | 同上 | 同上 |
| 166 の夜 probe 4 | task145_suisho5_student_final − task154_R_result30 | R127, 1x, 3 組 (既存の対局を使った) | +41.5 [+26.2, +56.8] | (記述) | Task 166 の夜の作業で測った。再集計は右の欄のチャンクで | s28x : task145_suisho5_student_final, task154_R_result30 |
| 147 (T14) | W (task147_wring) − task129 | R127, 1x, 3 組 4,800 局 | −67.6 [−81.3, −53.8] | WORSE | reports/task147_self_relabel_train.md | s28x : task147_wring, task129_student_64m_qsrel_e12 |
| 147 (T14) | WF (task147_wring_finish) − task142 (採用中) | 同上 | −44.9 [−59.1, −30.8] | WORSE | 同上 | s28x : task147_wring_finish, task142_finetune |
| 150 (T15) | A 64M lr 5e-6 − 採用 eval (task142_finetune) | R127, 1x, 3 組 4,800 局 | −8.4 [−22.5, +5.7] | NO_BETTER | reports/task150_wring_warmstart.md | s28x : task150_A_lr5e-6, task142_finetune |
| 150 (T15) | B 64M lr 1e-5 − task142_finetune | 同上 | −14.3 [−28.6, −0.2] | NO_BETTER | 同上 | s28x : task150_B_lr1e-5 |
| 150 (T15) | C 8M lr 1e-5 − task142_finetune | 同上 | −30.5 [−44.4, −16.7] | NO_BETTER | 同上 | s28x : task150_C_8m_lr1e-5 |
| 152 (Task 151 報告) | task142_finetune − task129, micro に対して | R127 の micro @11,000 ノード, 3 組 各 2,400 局 | +24.7 [+4.0, +45.4] | (記述) | reports/task151_tsuyou_ladder.md | s28x : task142_finetune, task129_student_64m_qsrel_e12 (micro11000) |
| 154 (§3) | E (task154_E_eval, 評価値だけ) − task142_finetune | R127, 1x, 3 組 4,800 局 | +17.0 [+2.8, +31.3] | (記述) | reports/task154_selfplay_wring.md | s28x : task154_E_eval, task142_finetune |
| 154 (§3) | R (task154_R_result30, 勝敗 3 割) − task142_finetune | 同上 | +28.6 [+14.3, +42.9] | ADOPT_CANDIDATE | 同上 | s28x : task154_R_result30 |
| 154 確認 | R − task142_finetune | R127, 確認組 conf154 (spaced_set(20287000)), 物差し 2 本 各 800 局 | +19.5 [−5.4, +44.2] | (確認の決まり: 点推定 > 0) | 同上 | conf154 : task154_R_result30, task142_finetune (tanuki20000, aoba10000) |
| 154 確認 | R − task142_finetune, micro @11k | R127, conf154, micro 800 局 | +14.0 [−24.0, +51.9] | (確認の決まり: 点推定 > 0) | 同上 | conf154 : 同上 (micro11000) |
| 155 (T18) | R50 − R30 (task154_R_result30) | R127, 1x, 3 組 4,800 局 | −21.7 [−36.5, −6.9] | NO_BETTER | reports/task155_result_ratio.md | s28x : task155_R50, task154_R_result30 |
| 155 (T18) | R15 − R30 | 同上 | +4.9 [−9.8, +19.7] | NO_BETTER | 同上 | s28x : task155_R15 |
| 159 (S08) | R30_e2 − task154_R_result30 | R127, 1x, 3 組 4,800 局 | +12.0 [−3.3, +27.2] | NO_BETTER | reports/task159_wring_round2.md | s28x : task159_R30_e2, task154_R_result30 |
| 159 | R30_e4 − task154_R_result30 | 同上 | +5.0 [−9.9, +20.0] | NO_BETTER | 同上 | s28x : task159_R30_e4 |
| 160 (S09) | M_e1 − task154_R_result30 | R127, 1x, 3 組 4,800 局 | +2.7 [−11.9, +17.2] | NO_BETTER | reports/task160_wring_merged.md | s28x : task160_M_e1, task154_R_result30 |
| 160 | M_e2 − task154_R_result30 | 同上 | +1.9 [−13.1, +16.8] | NO_BETTER | 同上 | s28x : task160_M_e2 |
| 163 (S10) | X1 (+100 万) − task154_R_result30 | R127, 1x, 3 組 4,800 局 | +4.4 [−10.4, +19.2] | NO_BETTER | reports/task163_changed_relabel.md | s28x : task163_X1, task154_R_result30 |
| 163 (S10) | X3 (+318 万) − task154_R_result30 | 同上 | +5.7 [−9.1, +20.5] | NO_BETTER | 同上 | s28x : task163_X3 |
| 163 (記述) | X1 − task159_R30_e2 (対照) | 同上 | −7.6 [−22.4, +7.2] | — | 同上 | s28x : task163_X1, task159_R30_e2 |
| 163 (記述) | X3 − task159_R30_e2 (対照) | 同上 | −6.3 [−21.1, +8.5] | — | 同上 | s28x : task163_X3, task159_R30_e2 |
| 164 (T03) | D9 − task154_R_result30 | R127, 1x, 3 組 4,800 局 | +5.5 [−9.4, +20.5] | NO_BETTER | reports/task164_deep_labels.md | s28x : task164_D9, task154_R_result30 |
| 164 (T03) | D11 − task154_R_result30 | 同上 | +7.3 [−7.6, +22.3] | NO_BETTER | 同上 | s28x : task164_D11 |
| 164 (T03) | D11 − D9 (深さの効果) | 同上 | +1.8 [−13.2, +16.9] | NO_BETTER | 同上 | s28x : task164_D11, task164_D9 |
| 166 (§3) | S_R1 − 採用 eval (task154_R_result30) | R127, 1x, 3 組 (4,800 局) | +61.9 [+46.6, +77.3] | (probe) | Task 166 の夜の作業で測った。再集計は右の欄のチャンクで | s28x : task166_S_R1, task154_R_result30 |
| 166 (§3) | S_R2 − task154_R_result30 | 同上 | +69.1 [+53.6, +84.7] | (probe) | 同上 | s28x : task166_S_R2 |
| 166 (§3) | S_R1 − 生徒 (task145_suisho5_student_final) | 同上 | +20.4 [+4.4, +36.5] | (probe) | 同上 | s28x : task166_S_R1, task145_suisho5_student_final |
| 166 (§3) | S_R2 − 生徒 | 同上 | +27.6 [+11.8, +43.6] | (probe) | 同上 | s28x : task166_S_R2, task145_suisho5_student_final |
| 168 確認 | S_R2 − task154_R_result30 | R127, 確認組 conf168 (spaced_set(20294000)), 物差し 2 本 | +76.0 [+48.6, +103.6] | CONFIRMED | 同上 (experiments/alphazero/t168_confirm_s_r2.py) | conf168 : task166_S_R2, task154_R_result30 (tanuki20000, aoba10000) |
| 168 確認 | S_R2 − task154_R_result30, micro @11k | R127, conf168, micro | +45.1 [+6.6, +84.0] | CONFIRMED | 同上 | conf168 : 同上 (micro11000) |
| 172 (S11) | R1 − C1 (自己対局を土台に混ぜた効果) | R127, 1x, 3 組 4,800 局 | −29.2 [−43.5, −15.0] | NO_BETTER | reports/task172_rebuild_base.md | s28x : task172_R1, task172_C1 |
| 172 (T16) | W1 − C1 (技巧2 の勝敗を混ぜた効果) | 同上 | −98.2 [−111.7, −84.6] | NO_BETTER | 同上 | s28x : task172_W1, task172_C1 |
| 172 | C1 − task154 (採用 eval) | 同上 | −23.1 [−37.3, −8.8] | NO_BETTER | 同上 | s28x : task172_C1, task154_R_result30 |
| 172 | R1 − task154 | 同上 | −52.3 [−66.9, −37.8] | NO_BETTER | 同上 | s28x : task172_R1 |
| 172 | W1 − task154 | 同上 | −121.3 [−135.3, −107.5] | NO_BETTER | 同上 | s28x : task172_W1 |
| 179 (F02) | F154 − 採用 eval (task154_R_result30) | R127, 1x, 3 組 4,800 局 (対局は Xeon) | −0.8 [−15.7, +14.0] | NO_BETTER | reports/task179_refinish.md | s28x : task179_F154, task154_R_result30 |
| 179 (F02) | F159 − task154_R_result30 | R127, 1x, 3 組 4,800 局 (対局は 14700KF) | +8.4 [−6.4, +23.2] | NO_BETTER | 同上 | s28x : task179_F159 |
| 181 (§3) | M − 採用 eval (task154_R_result30) | R127, 1x, 3 組 4,800 局 | +22.4 [+7.6, +37.4] | ADOPT_CANDIDATE | reports/task181_mixfinish.md | s28x : task181_M, task154_R_result30 |
| 181 確認 | M − task154_R_result30 | R127, 確認組 conf181 (seed 20297000 から 100 ずつ), 物差し 2 本 (報告表記 1,600 ペア) | +18.4 [−6.8, +43.8] | (確認で点推定 > 0) | 同上 | conf181 : task181_M, task154_R_result30 (tanuki20000, aoba10000) |
| 181 確認 | M − task154_R_result30, micro @11k | R127, conf181, micro (報告表記 800 ペア) | +75.8 [+36.6, +115.4] | (確認で点推定 > 0) | 同上 | conf181 : 同上 (micro11000) |
| 182 (§3) | M4 − 採用 eval (task154_R_result30) | R127, 1x, 3 組 4,800 局 | +25.9 [+10.9, +41.1] | (確認の組は指さず) | reports/task182_mixvariants.md | s28x : task182_M4, task154_R_result30 |
| 182 | MR − task154_R_result30 | 同上 | +31.3 [+16.5, +46.2] | (確認の組は指さず) | 同上 | s28x : task182_MR |
| 182 (記述) | M4 − M | 同上 | +3.5 [−11.8, +18.9] | — | 同上 | s28x : task182_M4, task181_M |
| 182 (記述) | MR − M | 同上 | +8.9 [−6.1, +24.1] | — | 同上 | s28x : task182_MR, task181_M |
| 184 (F03) | S_M − S_R2 (task166_S_R2) | R127, 1x, 3 組 4,800 局 | +12.7 [−3.9, +29.4] | — | reports/task184_student_mix.md | s28x : task184_S_M, task166_S_R2 |
| 184 (§3, F03) | S_MR − S_R2 | 同上 | +19.7 [+2.6, +36.9] | ADOPT_CANDIDATE | 同上 | s28x : task184_S_MR, task166_S_R2 |
| 184 確認 | S_MR − S_R2 | R127, 確認組 conf184 (seed 20298000 から 100 ずつ), 物差し 2 本 (報告表記 1,600 ペア) | +28.0 [−0.7, +57.0] | (確認で点推定 > 0) | 同上 | conf184 : task184_S_MR, task166_S_R2 (tanuki20000, aoba10000) |
| 184 確認 | S_MR − S_R2, micro @11k | R127, conf184, micro (報告表記 800 ペア) | +3.6 [−39.7, +47.0] | (確認で点推定 > 0) | 同上 | conf184 : 同上 (micro11000) |
| 187 (S12) | R3M − S_MR (task184_S_MR) | R186, 1x, 3 組 4,800 局 | −2.8 [−16.6, +11.0] | NO_BETTER | reports/task187_wring_smr.md | s28x : task187_R3M, task184_S_MR (tanuki40000, aoba14000) |
| 187 (S12) | R3MR − S_MR | 同上 | −7.5 [−21.4, +6.3] | NO_BETTER | 同上 | s28x : task187_R3MR |
| 188 (§3) | S2_MR − S_MR | R186, 1x, 3 組 4,800 局 | +24.4 [+10.5, +38.3] | ADOPT_CANDIDATE | reports/task188_student2x.md | s28x : task188_S2_MR, task184_S_MR (tanuki40000, aoba14000) |
| 188 確認 | S2_MR − S_MR | R186, 確認組 conf188 (seed 20301000 から 100 ずつ), 物差し 2 本 (報告表記 1,600 ペア) | +20.0 [−4.0, +44.0] | (確認で点推定 > 0) | 同上 | conf188 : task188_S2_MR, task184_S_MR |
| 188 確認 | S2_MR − S_MR, micro @1.55 万 | R186, conf188, micro (報告表記 800 ペア) | +33.8 [−1.6, +69.5] | (確認で点推定 > 0) | 同上 | conf188 : 同上 (micro15500) |
| 188 (記述, 仕上げ前) | S2 (task188_S2) − 生徒 (task145_suisho5_student_final) | R186, 1x, 3 組 4,800 局 | +50.6 [+36.9, +64.3] | — | 同上 | s28x : task188_S2, task145_suisho5_student_final |
| 190 (B06) | b16k_lr24 − 生徒 (仕上げ前) | R186, 1x, 3 組 4,800 局 | −21.1 [−34.3, −8.0] | KEEP_1024 | reports/task190_batch.md | s28x : task190_b16k_lr24, task145_suisho5_student_final |
| 190 | b16k_lr48 − 生徒 | 同上 | −40.9 [−54.1, −27.7] | KEEP_1024 | 同上 | s28x : task190_b16k_lr48 |
| 190 (B07) | b4k_lr12 − 生徒 | 同上 | −5.6 [−19.3, +8.1] | KEEP_1024 | 同上 | s28x : task190_b4k_lr12 |
| 190 (記述) | b16k_lr24_e36 − 生徒 | 同上 | −39.9 [−53.4, −26.6] | — | 同上 | s28x : task190_b16k_lr24_e36 |
| 193 (B03, §3) | wdl10 − 対照 b16k_lr24 (バッチ 16384 どうし, 仕上げ前) | R186, 1x, 3 組 4,800 局 | +14.8 [+1.5, +28.1] | WDL_HELPS | reports/task193_objective.md | s28x : task193_wdl10, task190_b16k_lr24 |
| 193 (記述) | wdl10 − 生徒 | 同上 | −6.3 [−19.9, +7.3] | — | 同上 | s28x : task193_wdl10, task145_suisho5_student_final |
| 194 (B03) | D2w (勝率空間) − S2 (cp) (仕上げ前) | R186, 1x, 3 組 4,800 局 | +4.1 [−9.5, +17.6] | WDL_NOT_SHOWN | reports/task200_scale_lazy.md (判定の記録), 事前登録 reports/task194_scale.md | s28x : task194_D2w, task188_S2 (tanuki40000, aoba14000) |
| 199 (§3) | D2w_lazy − D2w (Adam の更新の仕方だけ違う, 仕上げ前) | R186, 1x, 3 組 4,800 局 | +21.2 [+7.7, +34.8] | LAZY_OK | reports/task199_lazy_adam.md | s28x : task199_D2w_lazy, task194_D2w |
| 200 (§3) | D8w_lazy − D2w_lazy (同じ計算量で新しいデータ 4 倍, 仕上げ前) | R186, 1x, 3 組 4,800 局 | +51.4 [+36.5, +66.3] | SCALE_HELPS | reports/task200_scale_lazy.md | s28x : task200_D8w_lazy, task199_D2w_lazy |
| 200 (D06, 記述) | D16w_lazy − D8w_lazy | 同上 | +10.8 [−4.2, +25.9] | — | 同上 | s28x : task200_D16w_lazy, task200_D8w_lazy |
| 200 (記述) | D2w_lazy − S2 | 同上 | +25.4 [+11.5, +39.1] | — | 同上 | s28x : task199_D2w_lazy, task188_S2 |
| 200 (記述) | D8w_lazy − S2 | 同上 | +76.7 [+62.2, +91.3] | — | 同上 | s28x : task200_D8w_lazy, task188_S2 |
| 200 (記述) | D16w_lazy − S2 | 同上 | +87.5 [+73.1, +102.0] | — | 同上 | s28x : task200_D16w_lazy, task188_S2 |
| 200 (記述) | D8w_lazy − S2_MR (採用 eval) | 同上 | +47.8 [+33.2, +62.3] | — | 同上 | s28x : task200_D8w_lazy, task188_S2_MR |
| 202 (§3) | D16_new − 採用 eval S2_MR | R186, 1x, 3 組 4,800 局 | +108.8 [+93.8, +123.8] | ADOPT_CANDIDATE D16_new | reports/task202_finish.md | s28x : task202_D16_new, task188_S2_MR (tanuki40000, aoba14000) |
| 202 | D16_old − S2_MR | 同上 | +84.1 [+69.4, +99.0] | — | 同上 | s28x : task202_D16_old, task188_S2_MR |
| 202 | D8_old − S2_MR | 同上 | +81.1 [+66.2, +96.1] | — | 同上 | s28x : task202_D8_old, task188_S2_MR |
| 202 確認 | D16_new − S2_MR | R186, 確認組 conf202 (seed 20302000 から 100 ずつ), 物差し 2 本 | +80.0 [+55.5, +104.8] | (確認で点推定 > 0) | 同上 | conf202 : task202_D16_new, task188_S2_MR (tanuki40000, aoba14000) |
| 202 確認 | D16_new − S2_MR, micro @1.55 万 | R186, conf202, micro | +111.1 [+72.2, +151.0] | (確認で点推定 > 0) | 同上 | conf202 : 同上 (micro15500) |
| 202 (記述, 仕上げの上積み) | D16_new − D16w_lazy | R186, 1x, 3 組 4,800 局 | +50.2 [+35.0, +65.4] | — | 同上 | s28x : task202_D16_new, task200_D16w_lazy |
| 202 (記述) | D16_old − D16w_lazy | 同上 | +25.5 [+10.2, +40.9] | — | 同上 | s28x : task202_D16_old |
| 202 (記述) | D8_old − D8w_lazy | 同上 | +33.3 [+17.8, +48.9] | — | 同上 | s28x : task202_D8_old, task200_D8w_lazy |
| 202 (記述) | D16_new − D16_old | 同上 | +24.6 [+8.7, +40.7] | — | 同上 | s28x : task202_D16_new, task202_D16_old |
| 202 (D06, 記述) | D16_old − D8_old | 同上 | +3.0 [−12.7, +18.8] | — | 同上 | s28x : task202_D16_old, task202_D8_old |
| 205 (§3) | F204 − D16_new | R203, 1x, 3 組 4,800 局 | +22.5 [+8.1, +36.9] | ADOPT_CANDIDATE F204 | reports/task205_gen_swap.md | s28x : task205_F204, task202_D16_new (tanuki56000, aoba20000) |
| 205 確認 | F204 − D16_new | R203, 確認組 conf205 (seed 20304000 から 100 ずつ), 物差し 2 本 | +10.7 [−13.3, +34.7] | (確認で点推定 > 0) | 同上 | conf205 : task205_F204, task202_D16_new (tanuki56000, aoba20000) |
| 205 確認 | F204 − D16_new, micro @2.2 万 | R203, conf205, micro | +13.7 [−21.4, +48.8] | (確認で点推定 > 0) | 同上 | conf205 : 同上 (micro22000) |
| 206 (B08) | BU (BulletOu, FV 11) − 対照 D2w_lazy | R203, 1x, 3 組 4,800 局 (BU の側だけ FV_SCALE 11) | −102.9 [−116.2, −89.6] | BU_WORSE | reports/task206_bulletou.md | s28x : task206_BU_fv11, task199_D2w_lazy (tanuki56000, aoba20000) |
| 207 (T17) | W07 (公開データの勝敗 3 割) − C | R203, 1x, 3 組 4,800 局 (仕上げ前) | +4.8 [−8.7, +18.3] | MIX_NOT_SHOWN | reports/task207_result_mix.md | s28x : task207_W07, task207_C |
| 207 (参考) | C − D16_new | 同上 | −31.9 [−45.8, −18.2] | — | 同上 | s28x : task207_C, task202_D16_new |
| 207 (参考) | W07 − D16_new | 同上 | −27.2 [−40.8, −13.5] | — | 同上 | s28x : task207_W07, task202_D16_new |
| 208 (S13) | F208 − F204 | R203, 1x, 3 組 4,800 局 | −13.9 [−27.8, +0.1] | NOT_SHOWN | reports/task208_selfplay_f204.md | s28x : task208_F208, task205_F204 |
| 209 (B13) | WSD − C (学習率を下げた土台 − 一定, 仕上げ前) | R203, 1x, 3 組 4,800 局 | +31.6 [+18.2, +45.1] | DECAY_HELPS | reports/task209_lr_decay.md | s28x : task209_WSD, task207_C |
| 210 (B13) | FW − FC (どちらも F204 と同じ仕上げ後) | R203, 1x, 3 組 4,800 局 | +15.8 [+1.6, +30.1] | DECAY_SURVIVES | reports/task210_decay_finish.md | s28x : task210_FW, task210_FC |
| 210 (B13) | FW − F204 | 同上 | +6.6 [−7.8, +21.1] | KEEP F204 | 同上 | s28x : task210_FW, task205_F204 |
| 211 (B14) | F (task211_F) − F204 | R203, 1x, 3 組 4,800 局 (2,400 組) | −19.9 [−33.9, −5.9] | DECAY_WORSE | reports/task211_scratch_decay.md | s28x : task211_F, task205_F204 |
| 213 (B14) | D16d − D16w_lazy (仕上げ前の土台) | R203, 1x, 3 組 4,800 局 | +28.7 [+15.2, +42.2] | HELPS | reports/task213_finish_decay.md | s28x : task211_D16d, task200_D16w_lazy |
| 213 (B15) | FD − F204 | 同上 | −0.4 [−14.5, +13.7] | NOT_SHOWN | 同上 | s28x : task213_FD, task205_F204 |
| 213 (B14) | FDd − 211_F | 同上 | +16.3 [+2.4, +30.3] | HELPS | 同上 | s28x : task213_FDd, task211_F |
| 213 (参考) | FDd − F204 | 同上 | −3.6 [−18.0, +10.7] | — | 同上 | s28x : task213_FDd, task205_F204 |
| 213 (参考) | F204 − D16w_lazy (仕上げの得, 一定の土台) | 同上 | +57.7 [+44.0, +71.5] | — | 同上 | s28x : task205_F204, task200_D16w_lazy |
| 213 (参考) | FD − D16w_lazy | 同上 | +57.2 [+43.7, +70.9] | — | 同上 | s28x : task213_FD, task200_D16w_lazy |
| 213 (参考) | 211_F − D16d (仕上げの得, 下げた土台) | 同上 | +9.0 [−4.7, +22.7] | — | 同上 | s28x : task211_F, task211_D16d |
| 213 (参考) | FDd − D16d | 同上 | +25.3 [+11.7, +39.1] | — | 同上 | s28x : task213_FDd, task211_D16d |
| 214 (D07) | U − C (DATA_CONST, 新しいデータ − 見たデータ, 仕上げ前) | R203, 1x, 3 組 4,800 局 | −0.2 [−13.6, +13.3] | NOT_SHOWN | reports/task214_unseen.md | s28x : task214_U, task207_C |
| 214 | UD − WSD (DATA_DECAY) | 同上 | −13.0 [−26.7, +0.7] | NOT_SHOWN | 同上 | s28x : task214_UD, task209_WSD |
| 214 (B16) | UD − U (DECAY_UNSEEN) | 同上 | +18.8 [+5.3, +32.4] | HELPS | 同上 | s28x : task214_UD, task214_U |
| 214 (D07) | FU − FC (FIN_CONST, 仕上げ後) | 同上 | +10.2 [−3.8, +24.2] | NOT_SHOWN | 同上 | s28x : task214_FU, task210_FC |
| 214 (B16) | FUD − FW (FIN_DECAY) | 同上 | −3.5 [−17.8, +10.7] | NOT_SHOWN | 同上 | s28x : task214_FUD, task210_FW |
| 214 | FU − F204 | 同上 | +1.0 [−13.5, +15.5] | (記述) | 同上 | s28x : task214_FU, task205_F204 |
| 214 (B16) | FUD − F204 | 同上 | +3.1 [−11.1, +17.2] | (記述) | 同上 | s28x : task214_FUD, task205_F204 |
| 215 (F04) | F1d − F204 (主) | R203, 1x, 3 組 4,800 局 | −0.6 [−14.9, +13.7] | NOT_SHOWN | reports/task215_finish_1ep.md | s28x : task215_F1d, task205_F204 |
| 215 (F04) | F1 − F204 | 同上 | −12.4 [−26.3, +1.5] | NOT_SHOWN | 同上 | s28x : task215_F1, task205_F204 |
| 215 (B14) | F1d − 211_F | 同上 | +19.3 [+5.6, +33.3] | HELPS | 同上 | s28x : task215_F1d, task211_F |
| 215 (参考) | F1d − F1 (仕上げ後) | 同上 | +11.8 [−2.4, +26.1] | — | 同上 | s28x : task215_F1d, task215_F1 |
| 217 | S1 (学習の seed 1) − F204 | R203, 1x, 3 組 4,800 局 | +0.4 [−13.8, +14.6] | (記述) | reports/task217_seed_noise.md | s28x : task217_S1, task205_F204 |
| 217 | S2 (学習の seed 2) − F204 | 同上 | −12.1 [−26.3, +2.0] | (記述) | 同上 | s28x : task217_S2, task205_F204 |
| 217 | S1 − S2 | 同上 | +12.5 [−1.9, +26.9] | (記述) | 同上 | s28x : task217_S1, task217_S2 |
| 217 | S1 − F204 | L8, 3 組 4,800 局 | +6.3 [−10.4, +23.0] | (記述) | 同上 | L8s28x : task217_S1, task205_F204 (tanuki7000, aoba2500) |
| 217 | S2 − F204 | L8 | +3.6 [−13.1, +20.3] | (記述) | 同上 | L8s28x : task217_S2, task205_F204 |
| 217 | S1 − S2 | L8 | +2.6 [−13.9, +19.2] | (記述) | 同上 | L8s28x : task217_S1, task217_S2 |
| 218 (F06) | e4 (仕上げ 4 周) − F204 | R203, 1x, 3 組 4,800 局 | −1.7 [−15.8, +12.3] | (確認に進まず) | reports/task218_finish_screen.md | s28x : task218_e4, task205_F204 |
| 218 (F05) | lr2 (仕上げの学習率 2e-5) − F204 | 同上 | −14.1 [−27.9, −0.4] | (確認に進まず) | 同上 | s28x : task218_lr2, task205_F204 |
| 218 | e4 − F204 | L8, 3 組 4,800 局 | +3.0 [−13.9, +19.8] | (選別) | 同上 | L8s28x : task218_e4, task205_F204 |
| 218 | lr2 − F204 | L8 | +0.8 [−15.7, +17.3] | (選別) | 同上 | L8s28x : task218_lr2 |
| 218 (S14) | 2gen − F204 | L8 | −0.9 [−17.2, +15.4] | (選別) | 同上 | L8s28x : task218_2gen |
| 218 (T19) | r60 − F204 | L8 | −1.9 [−18.4, +14.6] | (選別) | 同上 | L8s28x : task218_r60 |
| 218 (F05) | lr05 − F204 | L8 | −9.7 [−26.1, +6.8] | (選別) | 同上 | L8s28x : task218_lr05 |
| 218 (F07) | noP − F204 | L8 | −12.1 [−28.6, +4.4] | (選別) | 同上 | L8s28x : task218_noP |
| 218 (T19) | r0 − F204 | L8 | −19.2 [−35.6, −2.9] | (選別) | 同上 | L8s28x : task218_r0 |
| 219 (§3, A01) 【256↔512】 | F512 − F204 | R203, 1x 同ノード数 (両者 10 万), 3 組 4,800 局 | +46.9 [+32.2, +61.8] | HELPS | reports/task219_wide.md | s28x : task219_F512, task205_F204 (tanuki56000, aoba20000) |
| 219 【256↔512】 | F512 − F204 | L8 同ノード数 (両者 12,500), 3 組 4,800 局 | +49.1 [+31.9, +66.4] | (参考) | 同上 | L8s28x : task219_F512, task205_F204 |
| 219 【256↔512】 | D16w512 (土台 2 周) − D16w_lazy | L8 同ノード数 | +51.9 [+35.1, +68.7] | (参考) | 同上 | L8s28x : task219_D16w512, task200_D16w_lazy |
| 219 【256↔512】 | D16w512_e1 (1 周目の重み) − D16w_lazy | L8 同ノード数 | +26.5 [+10.0, +43.1] | (途中の読み) | 同上 | L8s28x : task219_D16w512_e1, task200_D16w_lazy |
| 219 【256↔512】 | D16w512_e1 − F204 | L8 同ノード数 | −17.6 [−34.3, −1.0] | (途中の読み) | 同上 | L8s28x : task219_D16w512_e1, task205_F204 |
| 219 | D16w512 − D16w512_e1 (2 周目の得) | L8 (どちらも 512) | +25.3 [+9.0, +41.7] | (参考) | 同上 | L8s28x : task219_D16w512, task219_D16w512_e1 |
| 219 | F512 − D16w512 (仕上げの得) | L8 (どちらも 512) | +41.4 [+23.7, +59.2] | (参考) | 同上 | L8s28x : task219_F512, task219_D16w512 |
| 220 (B05) | soup3 (F204, S1, S2 の重みの平均) − F204 | L8, 3 組 4,800 局 | +1.2 [−15.7, +18.2] | STOP | reports/task220_soup.md | L8s28x : task220_soup3, task205_F204 |
| 220 | soup3 対 F204 の直接対局 | L8 の直接対局 (両者 12,500 ノード, 置換表 64 MB, 組 s280 のみ。報告表記 1,600 局) | −0.4 [−22.4, +21.5] | STOP | 同上 | h2hL8s280 : task220_soup3_vsF204 |
| 220 | S1 対 F204 の直接対局 | 同上 | −6.9 [−31.4, +17.5] | (参考) | 同上 | h2hL8s280 : task217_S1_vsF204 |
| 220 | S2 対 F204 の直接対局 | 同上 | −6.9 [−29.8, +15.9] | (参考) | 同上 | h2hL8s280 : task217_S2_vsF204 |

#### Task 216 の表: モデル − F204 (今の判定 R203 と L8 の点推定。報告に CI は無い)

`reports/task216_fast_judge.md`。判定語: NOT_USABLE (rho>=0.9)。TSV: 今の判定 = `s28x : <評価名>` (tanuki56000, aoba20000), L8 = `L8s28x : <評価名>` (tanuki7000, aoba2500), F204 = `task205_F204`。評価名は `task199_D2w_lazy` (D2w_lazy), `task206_BU_fv11`, `task200_D16w_lazy`, `task214_U`, `task207_C`, `task207_W07`, `task214_UD`, `task211_D16d`, `task209_WSD`, `task202_D16_new`, `task211_F` (211_F), `task208_F208`, `task215_F1`, `task210_FC`, `task213_FDd`, `task215_F1d`, `task213_FD`, `task214_FU`, `task214_FUD`, `task210_FW`。

| モデル | 今の判定 (R203) | L8 |
|---|---|---|
| BU_fv11 | −218.0 | −221.0 |
| D2w_lazy | −115.1 | −88.0 |
| D16w_lazy | −57.7 | −44.2 |
| U | −54.6 | −27.5 |
| C | −54.4 | −36.2 |
| W07 | −49.6 | −32.6 |
| UD | −35.8 | +2.6 |
| D16d | −29.0 | −15.2 |
| WSD | −22.8 | −4.0 |
| D16_new | −22.5 | +1.4 |
| 211_F | −19.9 | −1.7 |
| F208 | −13.9 | +6.4 |
| F1 | −12.4 | +6.1 |
| FC | −9.2 | +6.1 |
| FDd | −3.6 | +6.6 |
| F1d | −0.6 | +5.4 |
| FD | −0.4 | +10.8 |
| FU | +1.0 | +0.8 |
| FUD | +3.1 | +20.1 |
| FW | +6.6 | +16.7 |

#### Task 216b: F204 との直接対局 (L8 のノード数)

`reports/task216_fast_judge.md` の追記 216b。両者 12,500 ノード, 置換表 64 MB, 組 s280 のみ (8 チャンク × 100 局。本文の 1,600 局は 11/1 の訂正で 800 局 = 400 対)。TSV: `h2hL8s280 : <評価名>_vsF204` (例 `h2hL8s280_task200_D16w_lazy_vsF204_c00_seed20280000_n100.tsv`)。右の列は「今の判定 (R203) の同じモデル − F204」。

| A 対 B | 直接対局 L8 (95% CI) | 今の判定 (R203) | 評価名 |
|---|---|---|---|
| D16w_lazy 対 F204 | −37.1 ±23.5 | −57.7 | task200_D16w_lazy |
| U 対 F204 | −57.4 ±24.8 | −54.6 | task214_U |
| WSD 対 F204 | −6.5 ±24.3 | −22.8 | task209_WSD |
| D16_new 対 F204 | −20.9 ±24.6 | −22.5 | task202_D16_new |
| 211_F 対 F204 | +1.3 ±24.0 | −19.9 | task211_F |
| F208 対 F204 | +5.6 ±22.7 | −13.9 | task208_F208 |
| F1 対 F204 | −0.9 ±22.9 | −12.4 | task215_F1 |
| FC 対 F204 | +9.6 ±23.3 | −9.2 | task210_FC |
| FDd 対 F204 | −8.3 ±22.3 | −3.6 | task213_FDd |
| F1d 対 F204 | +15.6 ±23.0 | −0.6 | task215_F1d |
| FD 対 F204 | −19.1 ±23.1 | −0.4 | task213_FD |
| FU 対 F204 | +13.9 ±22.7 | +1.0 | task214_FU |
| FUD 対 F204 | −6.5 ±23.8 | +3.1 | task214_FUD |
| FW 対 F204 | +6.9 ±24.2 | +6.6 | task210_FW |

### 開発用・持ち越しなし (Task 243, 11/2 22:31)

- **条件**: 作者の決定 (11/2 18:57) で, ① は **持ち越しなしで統一する** (`--isready-each-game 1`, 本番と同じく対局ごとに置換表と history を消す)。以後, ① の安い方法はこの節の答えに当てる。上の「開発用 (Task 142〜220)」の答え (持ち越しあり) は記録として残し, この節の答えと混ぜない。
- 枠: R203 (候補 10 万ノード, tanuki- 5.6 万 / AobaNNUE 2 万, 置換表 既定 1 GiB), 3 組 s280〜s282, 1 チャンク 100 局に `--isready-each-game 1`。腕あたり 4,800 局 (2,400 序盤)。5 腕すべてと両方の条件を同じ序盤の引き直しで bootstrap (10,000 回, seed 20431102)。報告 `reports/task243_fresh_answers.md`, 結果 `~/binbo-shogi-data/logs/task243_results.json`。
- **書き方と使い方** (事前登録, reviewer-stats の指摘):
  - 答えは点・95% CI・bootstrap の SD。符号の答えとして使うのは, この節の CI が 0 を外れたもの (`A_ABOVE` / `B_ABOVE`) だけ。`NOT_SHOWN` の答えは **区間の答え** (点が 0 でなければ「差はない」とは読まない)。
  - 安い方法の `NOT_SHOWN` だけでは再現と数えない (雑な方法ほど点が良くなる)。区間の答えに当てるときの精度の条件は, 安い方法の事前登録で決める。
  - 10 の差は 5 腕から出る (自由に動けるのは 4 つ, 同じ腕を含む 2 つの答えの誤差の相関は約 0.5, 大きな差 6 つのうち 4 つが C を含む)。「10 のうちいくつ再現したか」を独立な 10 回と読まず, 腕の並びで見るか, 序盤の引き直しで数の不確かさを出す。
  - 区分 (近い < 10 ≤ 中くらい < 20 ≤ 大きい) は, 持ち越しなしの対局の前に **古い答え** (持ち越しあり) の絶対値で決めた層の名前。持ち越しなしの点とは合わないことがある (F208 − WSD)。
  - 選び方の片寄り: FD は古い差の絶対値がいちばん小さいものとして, F208 は 15 に近いものとして選んだ。F204 の持ち越しありの値は上振れを含みやすい (Task 205 で同じ s28x の対局で採用された)。
  - 確認用の持ち越しなしの答えはまだない。作るときは F204 も別の序盤の組で指す (同じ F204 の腕を使い回すと, 開発用と確認用が F204 の誤差 (SD 約 5) を共有する)。
  - **Task 250 (11/5 10:17 に結果)**: 確認用の持ち越しなしの答え (幅 256, 9 腕 = Task 221 以降の公開データ系の 256x2-32-32 全部 + F204 の指し直し, 新しい組 cf360〜cf362) を作り, L8 に 1 回だけ当てた (L8 は `NOT_CONFIRMED_BIASED`)。答えは下の「確認用・持ち越しなし」。答えは L8 の確認に使ったものとして置き, 別の方法の確認用に回すかはその方法の事前登録で決める。`reports/task250_confirm256.md`。
- **5 腕の物差しに対する Elo** (持ち越しなし, 点 [95% CI], SD): FD +137.6 [+127.5, +148.2], 5.3 / F208 +127.3 [+117.3, +137.4], 5.1 / F204 +124.6 [+114.7, +135.0], 5.2 / WSD +102.6 [+92.8, +112.5], 5.0 / C +77.6 [+67.7, +87.4], 5.0。WSD と C は Task 240 で指した腕 (`t240fresh_`)。

| A − B | 区分 (古い値で) | 持ち越しなし (点 [95% CI], SD) | 判定語 | 古い答え (持ち越しあり, 同じ引き直し) | TSV (接頭辞 : 評価名) |
|---|---|---|---|---|---|
| FD − F204 | 近い | +13.1 [−1.2, +27.3], 7.3 | NOT_SHOWN (区間の答え) | −0.4 [−14.6, +13.9] | t243fresh_s28x : task213_FD, task205_F204 |
| F208 − WSD | 近い | +24.7 [+10.9, +38.4], 7.1 | A_ABOVE | +8.9 [−4.8, +23.1] | t243fresh_s28x : task208_F208, t240fresh_s28x : task209_WSD |
| F208 − F204 | 中くらい | +2.7 [−11.2, +16.9], 7.2 | NOT_SHOWN (区間の答え) | −13.9 [−28.0, +0.2] | t243fresh_s28x : task208_F208, task205_F204 |
| FD − F208 | 中くらい | +10.3 [−4.2, +24.9], 7.4 | NOT_SHOWN (区間の答え) | +13.5 [−0.2, +27.0] | t243fresh_s28x : task213_FD, task208_F208 |
| WSD − F204 | 大きい | −22.0 [−36.1, −8.0], 7.1 | B_ABOVE | −22.8 [−37.0, −8.7] | t240fresh_s28x : task209_WSD, t243fresh_s28x : task205_F204 |
| FD − WSD | 大きい | +35.0 [+20.9, +49.1], 7.2 | A_ABOVE | +22.4 [+8.3, +36.0] | t243fresh_s28x : task213_FD, t240fresh_s28x : task209_WSD |
| WSD − C | 大きい | +25.1 [+11.7, +38.7], 6.9 | A_ABOVE | +31.6 [+18.1, +45.2] | t240fresh_s28x : task209_WSD, task207_C |
| F208 − C | 大きい | +49.7 [+35.8, +63.9], 7.2 | A_ABOVE | +40.5 [+26.5, +54.7] | t243fresh_s28x : task208_F208, t240fresh_s28x : task207_C |
| FD − C | 大きい | +60.1 [+45.8, +74.4], 7.4 | A_ABOVE | +54.0 [+40.0, +67.7] | t243fresh_s28x : task213_FD, t240fresh_s28x : task207_C |
| C − F204 | 大きい | −47.0 [−61.0, −33.2], 7.1 | B_ABOVE | −54.4 [−68.1, −40.7] | t240fresh_s28x : task207_C, t243fresh_s28x : task205_F204 |

- TSV の名前は元の名前 (`s28x_<評価名>_<tanuki56000|aoba20000>_c00〜c07_seed<S>_n100.tsv`) の頭に `t243fresh_` または `t240fresh_` を足したもの。
- 古い答えとの比べ (記述, 判定ではない): 判定語が逆になった差は 0。点の符号が逆になったのは FD − F204 と F208 − F204 で, どちらも両方の条件で `NOT_SHOWN`。差ごとのずれで CI が 0 を外れたものは 0 / 10 (持ち越しの効果は判定していない)。
- **Task 246 で足した 4 腕** (11/3 17:09, `reports/task246_more_arms.md`, 結果 `~/binbo-shogi-data/logs/task246_results.json`): Task 216 の 20 モデルから, 広がりのための遠い 2 腕 (D2w_lazy = `task199_D2w_lazy`, D16w_lazy = `task200_D16w_lazy`) と, F204 の近くの 2 腕 (FU = `task214_FU`, FW = `task210_FW`)。同じ枠・同じ引き直し (seed 20431102) で, 9 腕まとめて bootstrap。1 局目は 192 チャンクすべて持ち越しありの対局と一致。
  - 物差しに対する Elo (持ち越しなし, 点 [95% CI], SD): FW +136.7 [+126.6, +147.0], 5.2 / FU +126.0 [+115.9, +135.9], 5.2 / D16w_lazy +79.8 [+70.1, +89.7], 5.0 / D2w_lazy +24.3 [+15.0, +34.0], 4.9。
  - 選び方の片寄り: 4 腕は Task 216 の持ち越しありの判定 (R203 の列) で選んだ (L8 の列では選んでいない)。
  - 26 の差 (符号の答え 18, 区間の答え 8)。書き方と使い方は上と同じ。9 腕から出る 36 の差で, 自由に動けるのは 8 つ。

| A − B | 持ち越しなし (点 [95% CI], SD) | 判定語 | TSV (接頭辞 : 評価名) |
|---|---|---|---|
| F204 − D2w_lazy | +100.3 [+86.5, +114.4], 7.2 | A_ABOVE | t243fresh_s28x : task205_F204, t246fresh_s28x : task199_D2w_lazy |
| F204 − D16w_lazy | +44.8 [+30.8, +59.0], 7.2 | A_ABOVE | t243fresh_s28x : task205_F204, t246fresh_s28x : task200_D16w_lazy |
| F204 − FU | −1.4 [−15.6, +13.0], 7.3 | NOT_SHOWN (区間の答え) | t243fresh_s28x : task205_F204, t246fresh_s28x : task214_FU |
| F204 − FW | −12.1 [−26.6, +2.1], 7.3 | NOT_SHOWN (区間の答え) | t243fresh_s28x : task205_F204, t246fresh_s28x : task210_FW |
| FD − D2w_lazy | +113.4 [+99.4, +127.3], 7.1 | A_ABOVE | t243fresh_s28x : task213_FD, t246fresh_s28x : task199_D2w_lazy |
| FD − D16w_lazy | +57.9 [+43.8, +71.5], 7.0 | A_ABOVE | t243fresh_s28x : task213_FD, t246fresh_s28x : task200_D16w_lazy |
| FD − FU | +11.7 [−2.5, +26.4], 7.4 | NOT_SHOWN (区間の答え) | t243fresh_s28x : task213_FD, t246fresh_s28x : task214_FU |
| FD − FW | +0.9 [−13.4, +15.2], 7.3 | NOT_SHOWN (区間の答え) | t243fresh_s28x : task213_FD, t246fresh_s28x : task210_FW |
| F208 − D2w_lazy | +103.0 [+89.4, +117.0], 7.0 | A_ABOVE | t243fresh_s28x : task208_F208, t246fresh_s28x : task199_D2w_lazy |
| F208 − D16w_lazy | +47.5 [+33.6, +61.4], 7.1 | A_ABOVE | t243fresh_s28x : task208_F208, t246fresh_s28x : task200_D16w_lazy |
| F208 − FU | +1.3 [−12.8, +15.3], 7.2 | NOT_SHOWN (区間の答え) | t243fresh_s28x : task208_F208, t246fresh_s28x : task214_FU |
| F208 − FW | −9.4 [−23.9, +5.0], 7.4 | NOT_SHOWN (区間の答え) | t243fresh_s28x : task208_F208, t246fresh_s28x : task210_FW |
| WSD − D2w_lazy | +78.3 [+64.8, +91.6], 6.9 | A_ABOVE | t240fresh_s28x : task209_WSD, t246fresh_s28x : task199_D2w_lazy |
| WSD − D16w_lazy | +22.9 [+8.9, +36.5], 7.0 | A_ABOVE | t240fresh_s28x : task209_WSD, t246fresh_s28x : task200_D16w_lazy |
| WSD − FU | −23.4 [−37.1, −9.6], 7.1 | B_ABOVE | t240fresh_s28x : task209_WSD, t246fresh_s28x : task214_FU |
| WSD − FW | −34.1 [−48.3, −20.0], 7.1 | B_ABOVE | t240fresh_s28x : task209_WSD, t246fresh_s28x : task210_FW |
| C − D2w_lazy | +53.3 [+39.6, +66.7], 6.9 | A_ABOVE | t240fresh_s28x : task207_C, t246fresh_s28x : task199_D2w_lazy |
| C − D16w_lazy | −2.2 [−15.6, +11.6], 6.9 | NOT_SHOWN (区間の答え) | t240fresh_s28x : task207_C, t246fresh_s28x : task200_D16w_lazy |
| C − FU | −48.4 [−61.9, −34.5], 7.1 | B_ABOVE | t240fresh_s28x : task207_C, t246fresh_s28x : task214_FU |
| C − FW | −59.2 [−73.3, −44.9], 7.2 | B_ABOVE | t240fresh_s28x : task207_C, t246fresh_s28x : task210_FW |
| D2w_lazy − D16w_lazy | −55.5 [−69.2, −41.6], 7.0 | B_ABOVE | t246fresh_s28x : task199_D2w_lazy, t246fresh_s28x : task200_D16w_lazy |
| D2w_lazy − FU | −101.7 [−115.3, −87.7], 7.0 | B_ABOVE | t246fresh_s28x : task199_D2w_lazy, t246fresh_s28x : task214_FU |
| D2w_lazy − FW | −112.4 [−126.7, −98.4], 7.2 | B_ABOVE | t246fresh_s28x : task199_D2w_lazy, t246fresh_s28x : task210_FW |
| D16w_lazy − FU | −46.2 [−60.0, −32.0], 7.2 | B_ABOVE | t246fresh_s28x : task200_D16w_lazy, t246fresh_s28x : task214_FU |
| D16w_lazy − FW | −57.0 [−70.8, −43.1], 7.0 | B_ABOVE | t246fresh_s28x : task200_D16w_lazy, t246fresh_s28x : task210_FW |
| FU − FW | −10.7 [−24.7, +3.0], 7.1 | NOT_SHOWN (区間の答え) | t246fresh_s28x : task214_FU, t246fresh_s28x : task210_FW |

- **当てた安い方法** (開発用):
  - Task 244 (11/3 03:26, `reports/task244_lowfi_fresh.md`): ノード数を減らした L8 (1/8)・L4 (1/4), 持ち越しなし, 答えと同じ序盤。腕の単位で読む (傾き k, 残差の χ², 費用の比)。L8 `USABLE` (k 0.82 [0.52, 1.12], χ² 2.23, 費用の比 0.27 [0.14, 0.66]), L4 `FLAT` (k 0.75 [0.47, 1.05], χ² 6.19, 費用の比 0.49 [0.25, 1.23])。L8 が L4 より良い逆の並びなので, 事前登録どおりどちらも方法として決めていない。2 段とも差を 2 割前後縮めて見せ, 残差は見えない。L4 では FD が傾きより低い (z −1.78)。k の CI の幅 ±0.3 はこの節の答え (5 腕) で決まる。
  - Task 246 (11/3 17:09, `reports/task246_more_arms.md`): 同じ L8・L4 を 9 腕の答えに当てた。L8 `USABLE` (k 0.87 [0.74, 0.99], χ² 4.58 (自由度 7), 見ていない 4 腕の χ²_oos 2.58, 費用の比 0.23 [0.18, 0.33]), L4 `USABLE` (k 0.96 [0.82, 1.08], χ² 10.59, χ²_oos 6.33, 費用の比 0.30 [0.23, 0.41])。いちばん安い `USABLE` は L8。言えるのは遠い差 (F204 から約 −100〜+12) を k 倍に縮めて崩れが見えないまでで, 近い差は並べられるとは言わない (L4 では近い腕の残差が大きめで, FD の z −2.17)。k は遠い D2w_lazy に引き上げられている (外すと 0.76 / 0.81)。L8 の 1 チャンクが道具の SPRT で 99 局で止まり, その 1 対を 9 腕すべてから落とした。方法として決める前に確認用の答えが要る。
  - Task 254 (11/6 10:42, `reports/task254_two_depth_dev.md`): 2 段目 L16 (1/16) を, この 9 腕と Task 250 の 9 腕 (開発用に移った) に足した。名前で決めた間引いた土台 2 本は, L8 → L16 でほかの腕 (L8 の約 0.8 倍に縮む) のようには縮まず, f 1.29 [1.07, 1.65] `SEES_KIND`。名前を知らない腕に印をつける規則 (|z| ≥ 2.5) は `PARTIAL` (仕上げた 2 本にも印, L16 にはモデルごとの ±20 前後のくせ)。時間の比 L16 0.076, L8 0.132。方法として決めていない。
  - Task 255 (11/6 12:28, `reports/task255_l4_g250.md`): L4 (1/4) を Task 250 の 9 腕に足した。間引いた土台 2 本は L4 でも, ふつうの腕の縮み方 (Task 246 の L4 の傾き 0.957) の 1.56 [1.31, 1.89] 倍に見えた (`REMAINS`)。f は L16 2.81 → L8 2.23 → L4 1.56 と, ノード数を増やすほど少しずつ縮む。仕上げた腕の L4 のくせは小さい (7 腕で SD 3.5 Elo)。時間の比 L4 0.237。方法として決めていない。

### 確認用 (Task 221 以降)

| Task (地図 ID) | A − B | 枠・条件 | 結果 | 判定語 | 報告 | TSV (接頭辞 : 評価名) |
|---|---|---|---|---|---|---|
| 222 (A03) 【256↔512】【等時間】 | F512 − F204 | R203, 1x。F512 は 7.8 万ノード (= 10 万 × 比 0.785 = min(Xeon 0.803, 手元 0.785)), F204 は 10 万。3 組 4,800 局 | −23.2 [−37.0, −9.4] | HURTS_AT_EQUAL_TIME | reports/task222_equal_time.md | E78ks28x : task219_F512 (F512 側), s28x : task205_F204 (F204 側。tanuki56000, aoba20000) |
| 222 【256↔512】【等時間】 | F512 − F204 | L8 の等時間 (F512 9,800 ノード = 12,500 × 0.785, F204 12,500)。報告は「L8 の参考 −42.9」(CI は報告に無い。`logs/task222_l8_results.json` に ci95 あり) | −42.9 | (参考) | 同上 (`docs/evaluation_protocol.md` にも −42.9) | EL8s28x : task219_F512 (F512 側), L8s28x : task205_F204 |
| 223 (B17) | F512_more − F512 (同じチャンク 0〜15 をもう 1 周) | R203, 1x 同ノード (どちらも 512, 10 万), 3 組 4,800 局 | −6.5 [−21.8, +8.7] | NOT_SHOWN | reports/task223_wide_more.md | s28x : task223_F512_more, task219_F512 |
| 223 | D16w512_more − D16w512 (土台) | L8, 3 組 | +9.8 [−7.0, +26.6] | (途中結果) | 同上 | L8s28x : task223_D16w512_more, task219_D16w512 |
| 223 | F512_more − F512 | L8, 3 組 | +5.8 [−13.0, +24.4] | (途中結果) | 同上 | L8s28x : task223_F512_more, task219_F512 |
| 224 (A03b) 【256↔512】【等時間】 | F512 − F204 | X4 の等時間。F512 は 31.4 万ノード (= 40 万 × 0.785 = min(r_xeon_X4 0.811, 0.785)), F204 は 40 万, 物差し tanuki- 22.4 万 / AobaNNUE 8 万, 3 組 4,800 局 | +6.0 [−7.6, +19.6] | NOT_SHOWN | reports/task224_deep_equal_time.md | X4E314ks28x : task219_F512 (F512 側), X4s28x : task205_F204 (F204 側。tanuki224000, aoba80000) |
| 224 【256↔512】 | F512 − F204 (記述) | X4 の同ノード数 (どちらも 40 万), 3 組 4,800 局 | +56.2 [+42.3, +70.0] | (記述) | 同上 | X4s28x : task219_F512, task205_F204 |
| 225 (A04b)【形状】 | fin_h8-96 (256x2-8-96 + F204 と同じ仕上げ) − F204 | L8 同ノード数, 3 組 4,800 局 (今の判定は指さず) | −31.0 [−47.0, −15.0] | DROP (L8 の −30 以下の規則) | reports/task225_h896.md (11/4: Task 249 の関所の試しで「対照の向き」として使った) | L8s28x : task225_fin_h8-96, task205_F204 |
| 225 【形状】 | base_h8-96 − D16w_lazy (土台) | L8 同ノード数 | −8.1 [−23.9, +7.6] | (記述) | 同上 | L8s28x : task225_base_h8-96, task200_D16w_lazy |
| 226 (B07b) | fin_b4096 − F204 | L8, 3 組 4,800 局 | −3.6 [−20.1, +13.0] | GO | reports/task226_batch4096.md | L8s28x : task226_fin_b4096, task205_F204 |
| 226 | base_b4096 − D16w_lazy (土台) | L8 | +6.6 [−9.0, +22.2] | (記述) | 同上 | L8s28x : task226_base_b4096, task200_D16w_lazy |
| 226 (B07b) | fin_b4096 − F204 | R203, 1x, 3 組 4,800 局 (2,400 対) | −9.8 [−23.8, +4.2] | NOT_SHOWN | 同上 | s28x : task226_fin_b4096, task205_F204 |
| 229 (A03c) 【256↔512】【等時間】 | F512 − F204 | X4 の等時間, 本番の速さの比 0.8266: F512 は 33.1 万ノード, F204 は 40 万 (F204 の対局は Task 224 の X4 の対局を対に使用), 3 組 4,800 局 (2,400 対) | +10.5 [−3.1, +24.0] | NOT_SHOWN | reports/task229_prod_ratio.md | X4E331ks28x : task219_F512 (F512 側), X4s28x : task205_F204 (F204 側) |
| 230 (A03d) 【256↔512】【等時間】 | F512 − F204 | X8 の等時間, 本番の速さの比 0.8266: F512 は 66.1 万ノード, F204 は 80 万, tanuki- 44.8 万 / AobaNNUE 16 万, 3 組 4,800 局/腕 (2,400 対) | +17.1 [+4.0, +30.1] | HELPS_AT_X8 | reports/task230_x8_eqtime.md | X8E661ks28x : task219_F512 (F512 側), X8s28x : task205_F204 (F204 側。tanuki448000, aoba160000) |
| 231 (D08b) | fin_drop2000cp − F204 (seed 1) | L8, 3 組 4,800 局 | −1.8 [−18.4, +14.9] | GO | reports/task231_d08_drop_decided.md | L8s28x : task231_fin_drop2000cp, task205_F204 |
| 231 (D08b) | base_drop2000cp − D16w_lazy (土台, 記述) | L8 | −89.1 [−103.8, −74.4] | (記述) | 同上 | L8s28x : task231_base_drop2000cp, task200_D16w_lazy |
| 231 (D08b) | fin_drop2000cp − F204 (seed 1) | R203, 1x, 3 組 4,800 局 (2,400 対) | −11.3 [−25.3, +2.6] | NOT_SHOWN (段 1) | 同上 | s28x : task231_fin_drop2000cp, task205_F204 |
| 231 (D08b) | fin_drop2000cp_s2 − fin_s2 (seed 2 の間引く − 間引かない) | R203, 1x, 3 組 (2,400 対) | +2.9 [−11.1, +17.0] | (段 2) | 同上 | s28x : task231_fin_drop2000cp_s2, task231_fin_s2 |
| 231 (D08b) | 2 つの seed の差の平均 (d1 と d2) | R203, 1x, 4 本を同じ序盤・先後で対にした bootstrap | −4.2 [−14.2, +5.8] | NOT_ADOPTED | 同上 | 上の 3 行のモデル |
| 231 (D08b, 記述) | fin_s2 − F204 (間引かない seed 2) | R203, 1x, 3 組 (2,400 対) | −14.6 [−28.9, −0.4] | (記述) | 同上 | s28x : task231_fin_s2, task205_F204 |
| 232 (A03e) 【256↔512】【等時間】 | F512 − F204 (物差し 2 本) | X8 の等時間 (F512 66.1 万 / F204 80 万), 確認組 conf232 (spaced_set(20332000)), tanuki- 44.8 万 + AobaNNUE 16 万, 800 対 | +8.1 [−14.0, +30.2] | ADOPT_CANDIDATE (点推定が物差し 2 本・micro とも正) | reports/task232_f512_confirm.md | X8E661kconf232 : task219_F512 (F512 側), X8conf232 : task205_F204 (F204 側。tanuki448000, aoba160000) |
| 232 【256↔512】【等時間】 | F512 − F204, micro | 同上, micro 17.6 万, 400 対 | +25.6 [−6.1, +57.5] | 同上 | 同上 | 同上 (micro176000) |
| 232 【256↔512】【等時間】 | F512 − F204 (物差し 3 本, 記述) | 同上, 1,200 対 | +13.9 [−4.1, +31.9] | (記述) | 同上 | 同上 |
| 233 (B17b) | F512_new − F204 | L8 同ノード数 (どちらも 12,500) 【256↔512】, 3 組 4,800 局 | +52.9 [+35.5, +70.5] | (足切りの決まり: −30 以下でないので今の判定へ) | reports/task233_wide_new_data.md | L8s28x : task233_F512_new, task205_F204 |
| 233 (B17b) | F512_new − F512_more (まだ見ていないチャンク 16〜31 の 1 周 − 同じ 0〜15 の 1 周) | R203, 1x (どちらも 512, 10 万), 3 組 4,800 局 | +19.9 [+4.6, +35.3] | NEW_DATA_HELPS | 同上 | s28x : task233_F512_new, task223_F512_more (tanuki56000, aoba20000) |
| 233 (B17b, 記述) | F512_new − F512_more | L8 | −1.9 [−20.5, +16.6] | (記述) | 同上 | L8s28x : task233_F512_new, task223_F512_more |
| 233 (B17b, 記述) | D16w512_new − D16w512_more (土台) | L8 | +12.0 [−5.4, +29.5] | (記述) | 同上 | L8s28x : task233_D16w512_new, task223_D16w512_more |
| 233 (B17b, 記述) | F512_new − F512 | R203, 1x (どちらも 512), 3 組 4,800 局 | +13.4 [−2.1, +28.8] | (記述) | 同上 | s28x : task233_F512_new, task219_F512 |
| 233 (記述) 【256↔512】 | F512_new − F204 | R203, 1x 同ノード数 | +60.4 [+45.3, +75.5] | (記述。採否には使わない) | 同上 | s28x : task233_F512_new, task205_F204 |
| 234 (B17c) | F512_new − F512 (物差し 2 本) | R203, 1x (どちらも 512, 10 万, 同じビルド), 確認組 conf234a〜f (spaced_set(20334000 + 1000·i), i = 0〜5) を 6 組まとめ, 4,800 対 | +3.6 [−6.9, +14.1] | NOT_SHOWN | reports/task234_new_vs_f512.md | conf234a, conf234b, conf234c, conf234d, conf234e, conf234f : task233_F512_new, task219_F512 (tanuki56000, aoba20000) |
| 234 (B17c) | F512_new − F512, micro @2.2 万 (決まりの補助) | 同上, micro, 6 組, 2,400 対 | +23.5 [+8.0, +38.9] | (補助。決まりは物差し 2 本が先) | 同上 | conf234a〜f : 同上 (micro22000) |
| 234 (B17c, 記述) | F512_new − F512 (物差し 3 本) | 同上, 7,200 対 | +10.1 [+1.4, +18.8] | (記述) | 同上 | conf234a〜f : 同上 |

- **Task 242 (11/3 02:53)**: fin_c0-31 − F512 (R203 の 3 組, 持ち越しあり) = +26.8 [+11.0, +42.4] (`STRONGER_THAN_F512`)。L8 (持ち越しあり) では +3.0 [−15.3, +21.4]。作者の依頼の強くする実験で, 確認用の時期の比べとして置く。L8 と R203 の食い違い (L8 では差が見えない) は安い方法の開発に使わない (事前登録の「L8 の勝ちや小さな差は読まない」と同じ扱い。夕方の引き継ぎ §1 の 6 は作者の確認待ち)。新しい組での確認は Task 245 (持ち越しなし)。`reports/task242_wide_c0-31.md`。
- **Task 245 (11/3 04:31)**: fin_c0-31 − F512, 一度も指していない組 conf245fresh (1 組, 持ち越しなし) で いつもの 2 本 −3.7 [−29.7, +22.2] (800 対), micro +21.2 [−16.9, +59.0] (`NOT_CONFIRMED`)。確認用の時期の比べとして置く (Task 242 と同じ扱い)。`reports/task245_confirm_c0-31.md`。

- **Task 247 (11/6 02:39)**: 幅 512 の 16 腕 (F512 の作り方の 3 因子 × 仕上げの周) を一度も使っていない組 f247fresh で 2,400 局ずつ (持ち越しなし, 1 組)。腕の値と因子の効果は `logs/task247_results.json`, 選んだ腕の確認 (conf247fresh) は `logs/task247_confirm.json`。確認用の時期の比べとして置く。Task 249 の対局なしの代理は, この 16 腕に判定より前に計算してある (`reports/task249_internals.md` 7.2, 計算は 11/6 00:04)。差の多くは近い (16 腕の F512 との差は −18.9〜+59.4)。 **使った記録 (Task 257, 11/8 06:30)**: 新しい組 cf570・cf571 を足した 3 組の答えを, 見張りつきの L4 の幅 512 での確認に 1 回使った (`NOT_CONFIRMED_FLAT`, 全体地図 X11h)。**この 16 腕はどの方法にとっても開発用に移った** (下の「確認用・持ち越しなし 3」)。

### 確認用・持ち越しなし (Task 250, 11/5 10:17)

- 枠: 開発用・持ち越しなし (Task 243) と同じ R203 (候補 10 万ノード, tanuki- 5.6 万 / AobaNNUE 2 万, 置換表 既定), `--isready-each-game 1`。一度も指していない 3 組 cf360〜cf362 (`std_frame.spaced_set(20360000 / 20361000 / 20362000)`), 腕あたり 4,800 局 (2,400 序盤)。9 腕を同じ序盤の引き直しで bootstrap (10,000 回, seed 20501104)。報告 `reports/task250_confirm256.md`, 結果 `~/binbo-shogi-data/logs/task250_results.json`。
- 腕 (値を見ずに決まりで): Task 221 以降の公開データ系の 256x2-32-32 全部 8 本と F204 の指し直し。書き方と使い方は開発用・持ち越しなしと同じ (符号の答えは CI が 0 を外れたものだけ, `NOT_SHOWN` は区間の答え)。
- **使った記録: L8 の確認に 1 回使った (`NOT_CONFIRMED_BIASED`, 全体地図 X11d)**。 **L16 の開発に使った (Task 254, 11/6, 開発用として。全体地図 X11e)**。 **L4 の開発に使った (Task 255, 11/6, 開発用として。全体地図 X11f)**。L8 を直したら, この答えは L8 にとって開発用に移る。L8 以外の方法にとっても「見た答え」で, 別の方法の確認用に回すかはその方法の事前登録で決める。
- 選び方の片寄り: 見込みの値 (間引いた土台 約 −147) は L8 の見せ過ぎから作っていて, 答えでは −71 / −99 だった。近い 5 腕 (F204 と 4 本の仕上げ) どうしの 10 の差はどれも `NOT_SHOWN`。
- 物差しに対する Elo (点 [95% CI], SD): F204 +129.0 [+119.0, +139.2], 5.2 / 226 fin_b4096 +126.0 [+116.0, +136.0], 5.1 / 226 base_b4096 +79.5 [+69.9, +89.0], 4.9 / 231 fin_drop2000cp +124.8 [+115.0, +134.6], 5.1 / 231 base_drop2000cp +58.2 [+48.7, +67.4], 4.8 / 231 fin_s2 +120.8 [+111.0, +130.7], 5.0 / 231 base_s2 +69.0 [+59.6, +78.5], 4.9 / 231 fin_drop2000cp_s2 +122.9 [+113.2, +132.7], 5.0 / 231 base_drop2000cp_s2 +30.3 [+21.3, +39.4], 4.6。
- TSV は `t250_cf36x_<評価名>_<tanuki56000|aoba20000>_c00〜c07_seed<S>_n100.tsv` (L8 は `t250_L8cf36x_`)。

| A − B | 持ち越しなし (点 [95% CI], SD) | 判定語 |
|---|---|---|
| F204 − 226 fin_b4096 | +3.0 [-11.1, +17.3], 7.3 | NOT_SHOWN |
| F204 − 226 base_b4096 | +49.5 [+35.9, +63.1], 6.9 | A_ABOVE |
| F204 − 231 fin_drop2000cp | +4.1 [-9.6, +17.9], 7.0 | NOT_SHOWN |
| F204 − 231 base_drop2000cp | +70.8 [+57.4, +84.3], 6.9 | A_ABOVE |
| F204 − 231 fin_s2 | +8.1 [-6.0, +21.9], 7.0 | NOT_SHOWN |
| F204 − 231 base_s2 | +59.9 [+46.4, +73.6], 6.9 | A_ABOVE |
| F204 − 231 fin_drop2000cp_s2 | +6.0 [-7.7, +20.2], 7.2 | NOT_SHOWN |
| F204 − 231 base_drop2000cp_s2 | +98.7 [+85.5, +111.9], 6.8 | A_ABOVE |
| 226 fin_b4096 − 226 base_b4096 | +46.5 [+32.9, +60.1], 7.0 | A_ABOVE |
| 226 fin_b4096 − 231 fin_drop2000cp | +1.2 [-12.7, +14.9], 7.0 | NOT_SHOWN |
| 226 fin_b4096 − 231 base_drop2000cp | +67.8 [+54.0, +81.4], 6.9 | A_ABOVE |
| 226 fin_b4096 − 231 fin_s2 | +5.2 [-8.8, +19.1], 7.1 | NOT_SHOWN |
| 226 fin_b4096 − 231 base_s2 | +57.0 [+43.0, +71.3], 7.2 | A_ABOVE |
| 226 fin_b4096 − 231 fin_drop2000cp_s2 | +3.0 [-10.9, +16.8], 7.1 | NOT_SHOWN |
| 226 fin_b4096 − 231 base_drop2000cp_s2 | +95.7 [+82.2, +109.0], 6.9 | A_ABOVE |
| 226 base_b4096 − 231 fin_drop2000cp | -45.4 [-59.0, -31.8], 7.0 | B_ABOVE |
| 226 base_b4096 − 231 base_drop2000cp | +21.3 [+8.3, +34.5], 6.8 | A_ABOVE |
| 226 base_b4096 − 231 fin_s2 | -41.4 [-55.0, -27.7], 6.9 | B_ABOVE |
| 226 base_b4096 − 231 base_s2 | +10.5 [-2.4, +23.6], 6.7 | NOT_SHOWN |
| 226 base_b4096 − 231 fin_drop2000cp_s2 | -43.5 [-57.0, -29.8], 6.9 | B_ABOVE |
| 226 base_b4096 − 231 base_drop2000cp_s2 | +49.2 [+36.1, +62.0], 6.7 | A_ABOVE |
| 231 fin_drop2000cp − 231 base_drop2000cp | +66.7 [+53.4, +80.2], 6.9 | A_ABOVE |
| 231 fin_drop2000cp − 231 fin_s2 | +4.0 [-9.9, +17.8], 7.2 | NOT_SHOWN |
| 231 fin_drop2000cp − 231 base_s2 | +55.8 [+42.3, +69.8], 7.0 | A_ABOVE |
| 231 fin_drop2000cp − 231 fin_drop2000cp_s2 | +1.9 [-11.4, +15.5], 7.0 | NOT_SHOWN |
| 231 fin_drop2000cp − 231 base_drop2000cp_s2 | +94.6 [+81.4, +107.7], 6.7 | A_ABOVE |
| 231 base_drop2000cp − 231 fin_s2 | -62.7 [-76.3, -49.4], 6.8 | B_ABOVE |
| 231 base_drop2000cp − 231 base_s2 | -10.9 [-23.9, +2.4], 6.7 | NOT_SHOWN |
| 231 base_drop2000cp − 231 fin_drop2000cp_s2 | -64.8 [-78.4, -51.3], 6.9 | B_ABOVE |
| 231 base_drop2000cp − 231 base_drop2000cp_s2 | +27.9 [+15.3, +40.4], 6.4 | A_ABOVE |
| 231 fin_s2 − 231 base_s2 | +51.8 [+38.3, +65.4], 7.0 | A_ABOVE |
| 231 fin_s2 − 231 fin_drop2000cp_s2 | -2.1 [-15.9, +11.6], 7.1 | NOT_SHOWN |
| 231 fin_s2 − 231 base_drop2000cp_s2 | +90.6 [+77.9, +103.3], 6.6 | A_ABOVE |
| 231 base_s2 − 231 fin_drop2000cp_s2 | -53.9 [-67.4, -40.4], 6.9 | B_ABOVE |
| 231 base_s2 − 231 base_drop2000cp_s2 | +38.7 [+25.7, +51.6], 6.7 | A_ABOVE |
| 231 fin_drop2000cp_s2 − 231 base_drop2000cp_s2 | +92.7 [+79.8, +105.5], 6.6 | A_ABOVE |

### 確認用・持ち越しなし 2 (Task 252, 11/6 09:08 にモデル 10 本ができた, 封 → 11/7 06:07 に答え, 開発用に移った)

- 幅 256 の新しいモデル 10 本 (5 つの土台 × 土台と仕上げ) と F204 の指し直しの 11 腕。作り方・封・答えの枠 (cf520〜cf522) は `reports/task252_exam256.md`。
- **封**: ① の安い方法を事前登録で凍らせるまで, この 10 本で対局せず, 評価値も検証の値も見ない。答えと安い方法は確認の task で同じ回に指し, 1 回で使い切る (以後どの方法にとっても開発用)。
- 種類: 知っている種類の作り直しが主 (局面の間引き 3000, 学習率の下げ方, データ半分・4 分の 1) で, 新しい種類は 1 つ (誤差の指数 2.5)。間引きは「既知の失敗の種類」(Task 250 で L8 が外した種類) として分けても報告する。
- 確かめられるのは F204 から約 −110〜0 の範囲 (見込み)。F204 より強いモデルを見分けられるかは確かめない。
- 答えの枠のビルドの指紋 (手元と Xeon の両方, 11/6 09:09 に照らして一致) は `~/binbo-shogi-data/logs/task252_models.json` の `frame` と `frame_xeon`。
- **使った記録: 封を切った (Task 256, 11/6 13:19 から)**。見張りつきの L4 (L4 と L8 の食い違いで印, `reports/task256_guarded.md`) の確認用に 1 回だけ使う。凍らせた方法はこの 1 つ。答え (Xeon) と L4・L8 (手元) を同じ回に指し, `decide` は 1 回だけ。答えを指したら, この 11 腕はどの方法にとっても開発用に移る。
- **答え (11/7 06:07) と使った記録: 見張りつきの L4 の確認に 1 回使った (`CONFIRMED`, 印 0, 全体地図 X11g)**。**この 11 腕はどの方法にとっても開発用に移った**。
- 枠: R203 (候補 10 万ノード, tanuki- 5.6 万 / AobaNNUE 2 万, 置換表 既定), `--isready-each-game 1`。cf520〜cf522, 腕あたり 4,800 局 (2,400 序盤), SPRT で欠けた序盤 0。11 腕を同じ序盤の引き直しで bootstrap (10,000 回, seed 20561106)。Xeon で 11/6 16:00〜11/7 06:07。結果 `~/binbo-shogi-data/logs/task256_results.json` (55 の対の判定語は `pairs`)。下の CI は集計のあとに同じ関数で数え直した記述。
- 見込みとの違い: 仕上げたデータ半分・4 分の 1 は見込み (−8 / −20) より大きく負けた (−42.5 / −64.9)。drop3000cp の土台は見込み −70 に対して −41.8 で, 見張りが「試されていない」線 (40) をわずかに越えた。
- 物差しに対する Elo (点 [95% CI], SD): F204 +125.0 [+115.3, +135.1], 5.1 / 252 base_drop3000cp +83.2 [+73.8, +92.8], 4.9 / 252 fin_drop3000cp +133.3 [+123.3, +143.8], 5.2 / 252 base_lrdecay +97.1 [+87.6, +106.9], 4.9 / 252 fin_lrdecay +120.4 [+110.2, +130.4], 5.2 / 252 base_power25 +52.2 [+42.8, +61.9], 4.9 / 252 fin_power25 +118.3 [+108.7, +128.1], 5.0 / 252 base_half +33.5 [+24.1, +43.1], 4.9 / 252 fin_half +82.5 [+72.6, +92.2], 5.0 / 252 base_quarter −3.1 [−12.3, +6.3], 4.7 / 252 fin_quarter +60.1 [+50.3, +70.1], 5.0。
- TSV は `t256_cf52x_<評価名>_<tanuki56000|aoba20000>_c00〜c07_seed<S>_n100.tsv` (L4 は `t256_L4cf52x_` で物差し tanuki14000 / aoba5000, L8 は `t256_L8cf52x_`)。

| A − B | 持ち越しなし (点 [95% CI], SD) | 判定語 |
|---|---|---|
| F204 − 252 base_drop3000cp | +41.8 [+28.4, +55.3], 6.9 | A_ABOVE |
| F204 − 252 fin_drop3000cp | −8.3 [−22.6, +6.0], 7.2 | NOT_SHOWN |
| F204 − 252 base_lrdecay | +27.9 [+14.3, +41.5], 7.0 | A_ABOVE |
| F204 − 252 fin_lrdecay | +4.6 [−9.0, +18.4], 7.0 | NOT_SHOWN |
| F204 − 252 base_power25 | +72.8 [+59.0, +86.6], 7.0 | A_ABOVE |
| F204 − 252 fin_power25 | +6.7 [−6.8, +20.6], 7.0 | NOT_SHOWN |
| F204 − 252 base_half | +91.4 [+77.6, +105.4], 7.1 | A_ABOVE |
| F204 − 252 fin_half | +42.5 [+28.8, +56.3], 7.1 | A_ABOVE |
| F204 − 252 base_quarter | +128.1 [+114.5, +141.6], 6.9 | A_ABOVE |
| F204 − 252 fin_quarter | +64.9 [+51.2, +79.0], 7.0 | A_ABOVE |

### 確認用・持ち越しなし 3 (Task 247 の 16 腕に Task 257 の 2 組を足した, 11/8 06:30 に答え, 開発用に移った)

- 幅 512 (512x2-8-96) の 16 腕: F512 の作り方の 3 因子 (データ 2 倍 `c0-31`, 学習率を下げる `lrdecay`, 勝敗 0.3 `lam07`) × 仕上げの周 (2 周 / 1 周 `-e1`)。F512 を含む。作り方は `reports/task247_factorial.md`。
- 枠: 候補 10 万ノード, tanuki- 5.6 万 / AobaNNUE 2 万, 置換表 既定, `--isready-each-game 1`, wide AVX2 ビルド。組は f247fresh (Task 247, `spaced_set(20347000)`) と cf570・cf571 (`spaced_set(20570000)` / `(20571000)`, Task 257 で Xeon, 11/7 06:52〜11/8 06:30)。腕あたり 4,800 局 (2,400 序盤), SPRT で欠けた序盤 2 つを全腕から落とした。引き直しは同じ序盤の bootstrap 10,000 回 (seed 20571107)。結果 `~/binbo-shogi-data/logs/task257_results.json` (`arms` の `answer` と `answer_ci`, 120 の対の判定語は `pairs`)。
- 使った記録: 見張りつきの L4 の確認に 1 回 (`NOT_CONFIRMED_FLAT`, 全体地図 X11h)。**どの方法にとっても開発用**。 開発用の使い道 1 つ目: Task 259 (11/8) で L4・L8 を新しい 3 組 cf590〜cf592 (`spaced_set(20590000)` / `(20591000)` / `(20592000)`, 手元) で指し直し, この答えに当てた (`UNDECIDED`, 新しい L4 の傾き 0.708, 6 組まとめで L4 0.683・L8 0.726, 全体地図 X11i)。L4・L8 は 6 組 (`t257_L4<組>_` / `t257_L8<組>_` と `t259_L4cf59x_` / `t259_L8cf59x_`) ある。
- 性質 (使うときの注意): 独立なモデルは土台 8 本で, 同じ土台の 2 腕は仕上げの周だけ違う。差の広がりの 8 割強がデータ 2 倍の対比 (答え +39.4 [+34.0, +44.8])。データ 2 倍の腕は F512 より強い側の腕とほぼ同じ集まり。組ごとの差の相関は 0.933 (15 腕)。採用 eval (データ 2 倍 + 学習率, 2 周) は f247fresh で選んだ腕なので, f247fresh の値 (+60.2) には勝者の呪いが残る (新しい 2 組だけなら +45.8)。
- TSV は Task 247 の f247fresh のチャンクと `t257_cf57x_<評価名>_<tanuki56000|aoba20000>_c00〜c07_seed<S>_n100.tsv` (L4 は `t257_L4<組>_` で物差し tanuki14000 / aoba5000, L8 は `t257_L8<組>_`)。

| A − B | 持ち越しなし, 3 組 (点 [95% CI]) |
|---|---|
| 247 fin_e1 − F512 | −0.9 [−16.5, +14.3] |
| 242 fin_c0-31 − F512 | +24.8 [+9.3, +40.3] |
| 247 fin_c0-31-e1 − F512 | +26.1 [+10.3, +41.8] |
| 247 fin_lrdecay − F512 | −11.8 [−27.2, +3.0] |
| 247 fin_lrdecay-e1 − F512 | −7.4 [−22.8, +7.8] |
| 247 fin_lam07 − F512 | −32.3 [−47.5, −17.5] |
| 247 fin_lam07-e1 − F512 | −16.9 [−31.8, −2.2] |
| 247 fin_c0-31-lrdecay − F512 (11/7 からの採用 eval) | +50.6 [+35.2, +66.1] |
| 247 fin_c0-31-lrdecay-e1 − F512 | +38.5 [+23.0, +54.1] |
| 247 fin_c0-31-lam07 − F512 | +15.5 [+0.1, +30.7] |
| 247 fin_c0-31-lam07-e1 − F512 | +12.4 [−2.5, +27.3] |
| 247 fin_lrdecay-lam07 − F512 | −4.3 [−19.9, +10.4] |
| 247 fin_lrdecay-lam07-e1 − F512 | −6.8 [−21.8, +8.1] |
| 247 fin_c0-31-lrdecay-lam07 − F512 | +19.1 [+4.0, +34.5] |
| 247 fin_c0-31-lrdecay-lam07-e1 − F512 | +47.8 [+32.1, +63.3] |

- 足した答え (Task 258, 11/8 14:21, 記録として): `task258_fin_c64x1-lrdecay` − 採用 eval (`task247_fin_c0-31-lrdecay`) = −6.8 [−22.0, +8.8] (cf570・cf571・conf247fresh × 物差し 2 本, 2,400 対, 同じ枠)。安い方法には当てていない。

### 置けなかった・外したもの

- Task 145 の最初の「水匠5 の生徒」の行 (1 周目の重み, 対 task129 −90.2 [−103.8, −76.6], 対 task142_finetune −122.6 [−136.7, −108.7]) は、重みの選び方の誤りで報告自身が「正しい比較ではない」と書いたので外した (正しい 12 周目は 145b として入れた)。
- Task 171 (水匠5 本体・生徒・S_R2・採用 eval の得点率からの換算, 水匠5 − 生徒 = +371 / +305 など) は、物差しごとの得点率の差で対の CI が無く、水匠5 が一方的に勝つため対局が途中で打ち切られて対にできなかった。Task 201 (D2w の FV 13 − FV 16 = −15.5 [−29.1, −1.8]) と Task 235〜237 は探索のパラメータ (型③) で評価関数どうしの差ではない。
- Task 228 (ゼロから育てた g073・g130 の低ノード数の対 tanuki- と直接対局), Task 158 (binbo 対 技巧2 全力 +217 [+179, +261]), Task 165 (自前探索 対 やねうら王, 約 −500) は枠が違う (エンジン・探索の比べ, または低ノード数の物差し) ので型① に入れなかった。
- Task 221 (置換表 128 MB の速さの測り) は評価関数の比べではなく、報告自身が測りを無効としている。Task 186・203・203b は物差しの較正で A − B ではない。確認の組が決まりで指されなかった比べ (conf179・conf182・conf187・conf208・conf210 など) は確認の行が無い。


## ② 深さで結論が変わるか
- 開発用: F512 − F204 の深さの並び (Task 222 / 224 / 229 / 230, 同じ序盤の組なので独立な点ではない)。
- 確認用: Task 253 (下の行, 11/6 16:00 に答え: 8 倍でも向きは逆にならない)。Task 235 の 4 つのパラメータの深さごとの最適 (③ と兼ねる) は開発用に回る。
- ほかの記録 (Task 250, 11/5): 勝負のついた局面を間引いた 256 の土台 2 本は, ノード数 1/8 (L8) で F204 との差が 10 万ノードの 2.15 倍・1.69 倍だった (L8 −152 / −167, 10 万 −71 / −99, 符号は同じ)。結論が変わったのではなく差の大きさが深さで変わった記録で, ② の答えにはしていない。
- ほかの記録 (Task 267, 11/10 18:34): Task 260 の採用候補 fin_c64x2-lrdecay − 採用 eval (fin_c0-31-lrdecay) を, 8 倍のノード数・持ち越しなし・組 conf253 で比べた (1 倍は主判定 +24.9 [+13.0, +36.4], 確認の組 +18.5 [−9.2, +46.5])。`NOT_SHOWN_AT_X8`: いつもの 2 本 +23.0 [−2.2, +49.0] (800 対)。**② の答えにしない** (事前登録の決まり)。逆になったかは見えなかった。本当に −20 でも見つけられるのは約 3.5 割 (事前の見積もり。実際の範囲の幅からの SE 13.1 では 0.33)。**採用 eval の側の 8 倍の対局は, 下の Task 253 の点と同じデータ (11/6 の 16 本の TSV) で, 2 つの点は独立でない**。採用 eval の conf253 でのぶれは, Task 253 の答え (採用 eval − F512) には足す向き, この記録 (候補 − 採用 eval) には引く向きで入るので, 2 つの誤りは負に相関する。F512 − F204 (形が違う, 持ち越しあり) で作った安い方法の確認には使わない。`reports/task267_x8_t260.md`, 全体地図 B17l。
- ほかの記録 (Task 281, 11/19 15:39): Task 279 の採用候補 fin_c64x4-fx − 採用 eval (fin_c64x2-lrdecay) を, 8 倍のノード数・持ち越しなし・組 conf253 で比べた (1 倍は主判定 +23.2 [+14.5, +31.6], 確認の組 +20.3 [−8.5, +49.3])。`NOT_SHOWN_AT_X8`: いつもの 2 本 **−0.6 [−26.3, +24.9]** (800 対, tanuki +9.6 / aoba −10.7)。点推定は負だが範囲は 0 をまたぎ, 1 倍の得も −20 も含む。**② の答えにしない** (事前登録の決まり)。逆になったかは見えなかった。本当に −20 でも見つけられるのは約 3 割 (事前の見積もりでは 0.32〜0.33)。「向きは逆にならない」とは書かない。1 倍との差は −23.7 (SE 13.7, 主判定), −20.9 (SE 19.7, 確認の組) で, 言えるのは符号まで (約 27 Elo より小さい縮みはぶれと区別できない)。**前の採用 (fin_c64x2-lrdecay) の側の 8 倍の対局は, 上の Task 267 の点と同じデータ (11/10 の 16 本の TSV) で, 2 つの点は独立でない**。前の採用の conf253 でのぶれ (SD 約 9.4 Elo) は, Task 267 の答え (前の採用 − その前の採用) には足す向き, この記録 (今の採用 − 前の採用) には引く向きで入るので, 2 つの誤りは負に相関する (約 −0.5)。F512 − F204 (形が違う, 持ち越しあり) で作った安い方法の確認には使わない。`reports/task281_x8_t279.md` §8, 全体地図 B18e。
- ほかの記録 (Dell の夜の対局, 11/25 09:06): 採用 eval task294_fin_full-both-e10-fx − 前の採用 (task279_fin_c64x4-fx) を, 8 倍のノード数・持ち越しなし・**置換表 128MB**・一度も指していない組 dd980・Dell のノート (Windows 向けのビルド) で比べた (1 倍は主判定 +55.46 [+46.21, +64.49], 確認の組 +33.6 [+0.5, +67.8]。どちらも置換表 1GB)。`HELPS_AT_X8`: いつもの 2 本 **+43.1 [+11.1, +75.5]** (600 対, 標準誤差 16.5, tanuki +52.5 / aoba +33.9)。**8 倍でも向きは同じ** (事前登録の書き方)。言えるのは向きまで: 1 倍との差は −12.3 (SE 17.1, 主判定), +9.5 (SE 23.8, 確認の組) を並べるだけで, 大きさによらず読まない (読む量と置換表の両方が混ざる。「縮んだ」「保たれた」とは書かない)。1 本 対 1 本で学習のぶれは入っていない。両方の腕とも今回新しく指した対局で, 上の Task 267・281 の点とはデータが独立 (ただし置換表と組が違う)。安い方法の研究 (11/8 に区切った) には使わない。`reports/dell_x8_t294.md` §10, 全体地図 D05e の「その後」。

- **確認用 (Task 253, 11/6 に事前登録, 16:00 に答え)**: Task 247 の採用候補 fin_c0-31-lrdecay − F512 を, 8 倍のノード数・持ち越しなし・新しい組 conf253 で (1 倍の答えは conf247fresh の +39.5)。範囲: 同じ形どうし, 持ち越しなし, 同じノード数, 1 倍の差 +40 前後。② の答えにするのは向きが逆になったか (`HURTS_AT_X8`) だけで, 縮みの大きさは記述 (1 倍と 8 倍が別の組で, 差の差の SE 約 18)。F512 − F204 (形が違う, 持ち越しあり, 同じ持ち時間の比) で作った安い方法の確認には, 条件が違うので使わない。`reports/task253_x8_candidate.md`。**答え (11/6 16:00): `HELPS_AT_X8`, いつもの 2 本 +52.0 [+27.9, +76.2], micro +27.0 [−4.8, +59.2] で, 8 倍でも向きは逆にならない**。1 倍との差 +12.5 (SE 18.3) は記述で読まない。

## ③ 探索のパラメータの最適値
- 開発用: Task 235 (FV_SCALE, LMR の表の係数, LMP, ttPv の LMR を 1.25 万 / 10 万 / 40 万ノードで)。Task 236 (後悔の代理) と Task 237 (働く深さの予想) はこれに当てる。
  - 答え (11/2 07:07, `reports/task235_depth_transfer.md`): F512 どうしの自己対局, 1 スレッド・ノード固定, 置換表 64 MB, 20 局のチャンク (持ち越しあり)。40 万ノードでの傾き (+1 の側 − −1 の側, Elo): FV +42.8 [+21.1, +64.5], LMR の表 +36.3 [+14.1, +58.7], LMP −49.1 [−72.3, −27.2], ttPv +16.5 [−3.7, +37.8]。1.25 万 → 40 万の判定: FV `DRIFTS`, LMP `DRIFTS`, LMR の表と ttPv `UNRESOLVED` (`TRANSFERS` なし)。安い方法の正解に使うのは, 傾きの向きがはっきりした FV・LMR の表・LMP の 3 つ (Claude が結果のあとに決めた案, 作者の確認待ち) (最適の位置そのものは, 40 万では FV と LMR の表の CI が広く, LMP と ttPv は D ≤ 0 で定まらない)。
  - 条件の注 (Task 238, 11/2 10:56): 対局ごとに置換表と history を消して 1.25 万の段を指し直すと, 4 つとも傾きは約 16 Elo を超えては動かず (`NO_SHIFT_SEEN`, Δ は −11.5〜+12.5), FV と LMP の浅い側の符号は残った。正解は Task 235 の値 (持ち越しあり, 20 局のチャンク) のまま使う。10 万・40 万の段の持ち越しは測っていない。記述: 100 局のチャンクとは LMR の表 +30.6・LMP +22.5 違った (`reports/task238_carryover.md`)。
  - Task 239 の事前登録 (11/2 11:21 に流し始め, 17:19 に終わった): 新しい開発用の定数 3 つ (`tQfLmr`・`tQsFut`・`tLmrBase`) の 40 万の傾きを足す。正解の再現の数は, 上の作者の確認待ちの選び方 (40 万の傾きの CI が 0 を外れたものだけ) を広げて数える。QFLMR は取り置いた RFP と近い仕組み。
  - Task 239 の結果 (11/2 17:20, `reports/task239_more_params.md`): 3 つとも 40 万の傾きの CI が 0 を含み (QFLMR +0.0, QSFUT +6.5, LMRBASE +8.2, 半幅 20〜23), 向きの正解にはならなかった。H10 のまとめは `UNDECIDED`, 正解の再現の数は数えられない (当てる正解が 0)。記述: 40 万の曲がり D は QFLMR +20.2 [+1.4, +37.7]・LMRBASE +26.9 [+8.0, +46.2] で, 最適は既定の近く (x* +0.00, +0.08)。この形の答え (最適の位置) を正解に足すかは作者が決める。1.25 万の QFLMR の傾きは −54.8 [−66.2, −43.1] (強く刈る側が良い) で, 10 万 +8.5・40 万 0.0。開発用の独立した種類はこれで事実上尽きた (QFLMR は取り置いた RFP と近い)。
  - Task 241 (11/2 15:30): FV・LMR の表・LMP に 2.5 万と 5 万の段を足した。40 万の向きを誤らない一番浅い段は 5 万 (2.5 万は 3 つとも点推定が逆)。0 を横切るのは FV と LMP で約 4 万。5 万で正しく動けたのは LMR の表だけ。段ごとの傾き (開発用の答えとして使える): 2.5 万 FV −10.2, LMR の表 −3.2, LMP +8.6; 5 万 FV +2.9, LMR の表 +21.0, LMP −9.5 (`reports/task241_frontier.md`)。
  - Task 241 の費用の書き方 (11/2 17:06 の事後の記述, 判定ではない): 「境目 5 万 = 1 局あたり 1/8」は 1 局の費用で, 正解の向きを出す費用ではない。局数を足して 40 万の段と同じ費用 (ノード数の比) にそろえると, z は LMR の表で 5 万 +4.9・10 万 +4.1 (40 万 +3.1) と浅い方が強いが, FV は 5 万 +0.7・10 万 +4.6 (40 万 +3.8), LMP は 5 万 −2.2・10 万 −2.5 (40 万 −4.4) で, 浅い所で向きが変わる途中のパラメータは同じ費用なら深く測る方が強い。
  - 当てた安い方法: Task 236 の後悔の代理は `PROXY_INVALID`・`COST_SHORT` (11/2 07:30)。Task 237 の働く深さの予想は, 突き合わせられた LMP の 1 つで外れ (記述だけ)。1.25 万の浅い対局で合わせることは, FV と LMP で向きが逆 (Task 235)。
- 確認用: まだ対局で測っていない。取り置くパラメータは `tRfpMult` (RFP の係数), `tRazorD2` (razoring の深さの係数), `tNmpD` (null move の減らし幅の深さの係数) の 3 つ (Task 237 の 11/2 01:43 の節で, 対局なしの予想を結果の前に記録した)。安い方法を決め切るまで, この 3 つは開発に使わない (浅い対局・後悔の代理・設定の調整のどれにも当てない)。決め切ってから, 深い対局で 1 回だけ測って確かめる。初めの案 (null move の減らし幅, ProbCut のマージン) から ProbCut を外し RFP と razoring を入れた選び方は, 作者に確かめてもらう。
- ほかの記録: Task 118・201 の FV_SCALE (10 万ノード, 物差し)。

## ④ 試みが効くか (Task 251, 11/5)
- 問い: 全体地図 §3・§4 の試み 100 項目が, その時期の主な比べで「はっきり強くなった (+) / はっきり弱くなった (−) / どちらでもない (0)」のどれだったか。答えと項目は `experiments/llm_judge/t251_items.py`, 審判に見せる文は `t251_texts.json`, 決まりは `reports/task251_llm_judge.md`。
- 開発用と確認用は系統ごとに分けた (seed 20511105)。時期では分けない (Task 221 以降の「+」が 2 つしかない)。
- 開発用 (49): T20 L02 L07 B10 B11 B12 T01 L05 B16 D07 L14 L19 T18 T03 T14 T15 L03 A05 A06 S11 X05 X06 S08 S09 S10 B01 L00 L12 D01 D02 D04 T16 T17 T04 L06 L22 D06 B08 L26 B05 L01 B09 A07 L13 X04 L09 T12 S01 L15
- 確認用 (51): T10 L10 T13 F01 T02 L21 F03 T11 L20 F02 D08b L18 T05 T06 S02 S03 S05 S06 A09 X02 A01 L25 L04 L11 L23 S12 S13 L16 B03 B06 B07 B07b L08 T08 T09 L17 B17 B17b B17c A03 A03d A04b T19 S14 F05 F06 F07 B13 B14 B15 F04
- **使った記録: LLM の審判 (Codex gpt-6.1-sol, high, 聞き方 v1) に 1 回使った (11/5 11:33, `ABOVE_CHANCE`, 全体地図 X20)**。確認用は LLM の審判 (Task 251) に 1 回だけ使う。別の方法の確認用に回すかは, その方法の事前登録で決める。全体地図の行が増えたり答えが変わったりしても, この 100 項目の答えは 11/5 の記録のまま固定する。

## 変更の記録
- 2026-11-02 01:16: 作成。型と決まり, ②③の分け方。①の一覧は抜き出し中。
- 2026-11-02 01:30: ①の一覧 (Task 142〜234) を足した。
- 2026-11-02 04:46: ③ の確認用に取り置く 3 つのパラメータと, ① の枠に共通する対局のあいだの持ち越しを書いた (点検役の 2 回目の指摘)。
- 2026-11-02 07:10: ③ の開発用に Task 235 の答えを足した。
- 2026-11-02 07:39: ③ に Task 236・237 の当て結果を足し, 正解の選び方が作者の確認待ちだと書いた (点検役の 3 回目の指摘)。
- 2026-11-02 10:59: ③ に Task 238 (持ち越しなしの指し直し) の条件の注を足した。
- 2026-11-02 11:41: ③ に Task 239 (流している) と, 正解の選び方を広げて使うことを書いた (点検役 drift-checker の指摘)。
- 2026-11-02 15:31: ③ に Task 241 の結果 (境目は 5 万) と 2.5 万・5 万の傾きを足した。
- 2026-11-02 16:57: ① の対局のあいだの状態に Task 240 (持ち越しなしの指し直し) の条件の注を足した。
- 2026-11-02 17:07: ① の確認用に Task 242 (結果待ち) を, ③ に Task 241 の同じ費用での z の記述を足した (点検役 drift-checker の指摘)。
- 2026-11-02 17:21: ③ に Task 239 の結果 (`UNDECIDED`, 40 万で向きが出ず正解にならない) を足した。
- 2026-11-02 22:31: ① に「開発用・持ち越しなし (Task 243)」の節 (5 腕の 10 の答えと腕の Elo) と, 作者の決定 (持ち越しなしで統一) を足した。
- 2026-11-03 02:58: ① の確認用の Task 242 に結果 (+26.8 [+11.0, +42.4], L8 +3.0) を書いた。
- 2026-11-03 03:29: ① の「開発用・持ち越しなし」に, 当てた安い方法 (Task 244 の L8・L4) を書いた。
- 2026-11-03 11:31: ① の確認用に Task 245 (Task 242 の新しい組での確認, `NOT_CONFIRMED`) を足した。
- 2026-11-03 17:11: ① の「開発用・持ち越しなし」に Task 246 の 4 腕 (26 の差と腕の Elo) と, 当てた安い方法 (9 腕の L8・L4) を足した。
- 2026-11-04 02:27: 確認用の Task 225 (fin_h8-96 − F204, L8 −31.0) を, Task 249 の関所の試し (F204 の FT の上で頭だけ学び直す, 判定なし) の「対照の向き」として使ったと書いた。Task 249 の対局なしの代理 (X18) の開発用の結果 (① の開発用・持ち越しなしの 9 腕) と, Task 247 の 16 腕を確認に当てる案は `reports/task249_internals.md` 7 節 (04:38 に足した: 02:55 に X18 を外したので, 16 腕は記述だけで確認には使わない)。
- 2026-11-05 10:19: ① に確認用・持ち越しなしの答え (Task 250, 9 腕 36 の差, L8 に 1 回使った) を足し, ② に間引いた土台の深さの記録を足した。
- 2026-11-05 10:59: ④ 試みが効くか (Task 251) の節を足した (開発用 49, 確認用 51)。
- 2026-11-05 11:34: ④ の確認用を Task 251 の LLM の審判に 1 回使った (`ABOVE_CHANCE`) と書いた。
- 2026-11-07 06:13: ① の「確認用・持ち越しなし 2」(Task 252 の 10 本と F204) に答え (Task 256, 11 腕, 10 の差) を足し, 見張りつきの L4 の確認に 1 回使った (`CONFIRMED`, 全体地図 X11g) と書いた。11 腕はどの方法にとっても開発用に移った。
- 2026-11-08 06:37: ① に「確認用・持ち越しなし 3」(Task 247 の 16 腕に Task 257 の 2 組を足した 3 組の答え) を足し, 見張りつきの L4 の幅 512 での確認に 1 回使った (`NOT_CONFIRMED_FLAT`, 全体地図 X11h) と書いた。16 腕はどの方法にとっても開発用に移った。
- 2026-11-08 11:53: ① の「確認用・持ち越しなし 3」に, 開発用として L4・L8 を新しい 3 組で指し直した記録 (Task 259, `UNDECIDED`, 全体地図 X11i) を足した。
- 2026-11-08 12:43: 冒頭に, 安い判定の研究を区切った (作者) ことと, この台帳の今の使い道を書いた。
- 2026-11-08 14:24: ① の「確認用・持ち越しなし 3」の表の下に, Task 258 の答え (データだけ 2 倍の 1 周 − 採用 eval = −6.8) を記録として足した。
- 2026-11-10 18:44: ② に Task 267 の記録 (採用候補 − 採用 eval の 8 倍, `NOT_SHOWN_AT_X8` +23.0 [−2.2, +49.0]) を足した。答えにはしていない (採用 eval の側は Task 253 と同じデータ)。
- 2026-11-19 19:30: ② に Task 281 の記録 (採用候補 fin_c64x4-fx を 8 倍の深さで前の採用と比べて `NOT_SHOWN_AT_X8` −0.6 [−26.3, +24.9]) を足した。答えにはしていない (前の採用の側は Task 267 と同じデータ)。
- 2026-11-25 09:07: ② に Dell の夜の対局の記録 (採用 eval task294_fin_full-both-e10-fx を 8 倍の深さ・置換表 128MB で前の採用と比べて `HELPS_AT_X8` +43.1 [+11.1, +75.5]) を足した。言えるのは向きまで。
