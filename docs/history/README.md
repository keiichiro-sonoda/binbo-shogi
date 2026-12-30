# binbo の歩み

binbo は 2026-06-20 に始めた将棋 AI の個人開発である。最初の構想から何度も方向を変えており, この文書はその経緯を章ごとにまとめたもの。
数字の根拠と細部は各章に挙げた `reports/taskNNN_*.md` にある。日付順の一覧は [年表](timeline.md) (年表は 2026-10-25 まで), 段階ごとの詳しい記録は [`STATUS.md`](../../STATUS.md)。

効かなかった試みも, 効いたものと同じ形で残している。判定の基準は実行前に決めて固定し (事前登録), 結果を見てから基準を動かさないようにした。

## 第 1 章 自前のエンジン (2026-06-20〜06-25, Task 001〜055)

**最初の構想**: ルール以外の人間の知識を与えず, 家庭用の計算資源で作者より強い将棋 AI を作れるか。

- 合法手生成は `yasai` に任せ, perft の完全一致で正しさを確かめた。その上に USI エンジン, αβ 探索, 置換表, 反復深化, 指し手の順序付け, 時間管理を自前の Rust で書いた (Task 021〜028)。
- 評価関数は KP / HalfKP の NNUE。教師は技巧2 の探索値を蒸留したもの (Task 015〜017)。Python で学習し, Rust の推論と数値が一致することを確かめた (Task 018, 020)。
- 強さの伸び悩みを, 容量・データ量・正則化・特徴量の順に切り分けた (Task 029〜053)。データを増やすと過学習がほぼ消えて初めて勝てたが (Task 041), 表現 (KPP など) を広げても強さは動かなかった (Task 052, 053)。
- dlshogi の公開モデルを使った蒸留も試したが, 素朴な置き換えでは弱くなり採用しなかった (Task 054, 055。モデルは私的使用の条件なので, 学習済みのものはこのリポジトリに含めない)。

報告: [`reports/task021_nnue_engine.md`](../../reports/task021_nnue_engine.md) 〜 [`reports/task053_kav2_kpp.md`](../../reports/task053_kav2_kpp.md)

## 第 2 章 探索をやねうら王に任せる (2026-06-26〜06-30, Task 056〜072)

- 自前の探索で一通りの理解を得たところで, **対局の探索はやねうら王に任せ, 評価関数で勝負する**方針に変えた (Task 056)。自前の探索のコードは `src/` に残している。
- 自作の学習器から, やねうら王の評価関数の形式へ書き出す道具を作り, 整数演算の評価値が **0cp で一致**することを確かめた (Task 058, 059)。
- 技巧2 から蒸留する教師を 800 万 → 1,600 万 → 3,200 万局面と増やすと伸びた (Task 062, 064)。
- 一方, 自分で指した局面を足して教師を育てる「自己強化」は, 量を増やしても, ラベルを自分のものに替えても弱くなった (Task 066〜071)。技巧2 の深さ 8 の探索値が, 蒸留の天井になっていた。

報告: [`reports/task056_yaneuraou_pivot.md`](../../reports/task056_yaneuraou_pivot.md), [`reports/task071_self_anchor.md`](../../reports/task071_self_anchor.md)

## 第 3 章 AlphaZero の寄り道 (2026-07-01〜09-12, Task 073〜103)

技巧2 に無い情報を, 家庭用の GPU で作れるかを試した章。全体の地図は [`docs/PROJECT_MAP_057-085.md`](../PROJECT_MAP_057-085.md)。

- Pgx (JAX) を選び (Task 073〜074), どうぶつ将棋で自己対局の学習が回ることを確かめてから (Task 075), 本将棋へ進んだ。
- 方策も技巧2 から温めて始めると, 自己対局の学習で初期値を有意に超えた (+133 Elo, Task 080)。ただしこの「内部の」強さは, αβ の相手との対局 (外部) には移らなかった (Task 083)。
- 81 マスを 81 トークンとして扱う Transformer (WS-T) を作り, 同じ規模の CNN より方策・価値とも良くなった (Task 087)。
- 自己対局のループの改善を評価関数の教師へ運ぶ経路は, 方策でも価値でも閉じていた (Task 091〜098)。
- 代わりに, **WS-T に 1 手先の探索 (Gumbel MCTS, 8 回) を足したもの**を評価関数の教師にすると, 同じ規模の技巧2 の蒸留より強い評価関数ができた (Task 100〜103)。

報告: [`reports/task080_m4_policy_warmstart.md`](../../reports/task080_m4_policy_warmstart.md), [`reports/task087_t1_transformer_warmstart.md`](../../reports/task087_t1_transformer_warmstart.md), [`reports/task103_scale_8m_sims_absolute.md`](../../reports/task103_scale_8m_sims_absolute.md)

## 第 4 章 教師と測り方を作り直す (2026-09-30〜10-19, Task 104〜143)

- 3,200 万局面の探索ラベルで学習した評価関数が, 技巧2 蒸留の最良に **+134 Elo** で, 初めて蒸留の天井を越えた (Task 104)。データを 6,400 万局面に増やし, 学習率と周数, Factorizer を詰めた (Task 107〜126)。
- **強さの測り方を決めた**: 直接対局は差が大きく出すぎることがあったので, ノード数で強さを合わせた外部の物差し (tanuki-, AobaNNUE) との対局で判定し, 採用の前に新しい組で確かめる (Task 108, 110, 127。[`docs/evaluation_protocol.md`](../evaluation_protocol.md))。
- 駒の取り合いの途中の局面を静止局面に置き換え, **同じ教師でラベルを付け直す**と効いた (Task 128, 129)。置き換えてラベルを引き継ぐだけ, 捨てるだけでは効かなかった (Task 106, 119)。
- 損失の形, 難しい局面の重み付け, 教師の分布の較正, 特徴量の左右反転などは効かず, その結果も残した (Task 111〜132)。
- 公開教師データ (水匠5 depth 9, nodchip 氏, MIT) で最後に軽く仕上げると伸びた (Task 142, 143)。

報告: [`reports/task104_32m_decisive.md`](../../reports/task104_32m_decisive.md), [`reports/task129_qs_relabel_64m.md`](../../reports/task129_qs_relabel_64m.md), [`reports/task142_public_suisho5.md`](../../reports/task142_public_suisho5.md)

## 第 5 章 自己対局と公開データ (2026-10-19〜10-25, Task 145〜188)

- 公開データだけでゼロから学習した「水匠5 の生徒」が, 自前の系統より強かった (Task 145)。
- 自分のソフトどうしを 15 万局, 詰みまで指させ, すべての局面に本当の勝敗を付けたデータで仕上げる「雑巾絞り」が効いた (Task 153〜155)。自分の探索の評価値を付け直すだけでは弱くなった (Task 147, 150)。
- 2 周目の自己対局, データの統合, 深いラベルは追加の改善にならなかった (Task 159〜164)。
- 2026-10-24, **大会の土台を水匠5 の生徒にする**と決めた ([`docs/decision_2026-10-24_student_base.md`](../decision_2026-10-24_student_base.md))。公開データを正面から使い, 独自性はその上に足したものと測り方で示す。技巧2 から育てた系統は止めた。
- 生徒に自己対局と公開データを混ぜて仕上げ (Task 181〜184), 公開データを 2 倍にした生徒が当時 (10/25〜10/27) の採用の評価関数になった (Task 188)。

報告: [`reports/task145_suisho5_student.md`](../../reports/task145_suisho5_student.md), [`reports/task154_selfplay_wring.md`](../../reports/task154_selfplay_wring.md), [`reports/task183_lineage_audit.md`](../../reports/task183_lineage_audit.md), [`reports/task188_student2x.md`](../../reports/task188_student2x.md)

## 第 6 章 第 7 回電竜戦 (2026-10-13〜11-15)

第 7 回世界将棋 AI 電竜戦本戦 (2026-11-14〜15) に binbo として出た。
先手 3 分の時計の使い方 (Task 180) と, 大会用のやねうら王の速いビルド (Task 178, ソースは無改変) もこの時期の作業。大会の本番用の道具と手順書はこの公開には含めていない。

## 第 7 章 10 億局面の土台と幅 512 (2026-10-26〜11-11, Task 189〜269)

- 学習器を lazy Adam (Task 199) で速くし, 公開データの 10.2 億局面で土台を作った。同じ計算量で新しいデータを 4 倍にすると +51.4 [+36.5, +66.3] (Task 200)。この土台に自己対局の仕上げをかけた評価関数は当時の採用に +108.8 [+93.8, +123.8] で, 10/27 に採用した (Task 202)。仕上げの自己対局を新しい世代に替えてさらに +22.5 [+8.1, +36.9] (Task 205, 10/28 に採用)。
- 幅 256 のままでは, 土台をどう変えても仕上げのあとは採用の ±10 ほどに集まった (Task 211〜218)。入力側の幅を 512 に, 隠れ層を 8-96 にした形 (512x2-8-96) を同じデータで作ると, 同じノード数で +46.9 [+32.2, +61.8] (Task 219)。1 手の計算が重いので同じ持ち時間では −23.2 [−37.0, −9.4] だった (Task 222) が, 読みを 8 倍にして本番の速さの比をかけた持ち時間では +17.1 [+4.0, +30.1] (Task 230) で, 11/2 に採用した。
- 幅 512 の作り方の 3 つの因子 (データの量, 学習率の下げ方, 勝敗を混ぜる割合) を要因計画でまとめて測ると, はっきり効いたのはデータ 2 倍 (土台 8 本の平均で +36.3 [+21.2, +51.4]) だった (Task 247)。選んだ 1 本は新しい組で前の採用に +39.5 [+13.0, +66.4], 8 倍の読みでも +52.0 [+27.9, +76.2] で (Task 253), 11/7 に採用した。データをさらに 2 倍 (40.9 億局面) にして更新の回数も 2 倍にした 1 本は +24.9 [+13.0, +36.4] で, 11/11 に採用した (Task 260)。
- 判定を安くする研究 (浅い読みの対局で深い読みの結論を当てる) も進めた。幅 256 の弱い側では確かめられた (Task 256) が, 幅 512 では確かめきれず (Task 257, 259), 使える条件が狭いので 11/8 に区切った。以後は, 実験を「GPU 1 時間あたりにどれだけ強くなるか」で選び, 判定は深い読みの対局で行う。

報告: [`reports/task200_scale_lazy.md`](../../reports/task200_scale_lazy.md), [`reports/task202_finish.md`](../../reports/task202_finish.md), [`reports/task219_wide.md`](../../reports/task219_wide.md), [`reports/task230_x8_eqtime.md`](../../reports/task230_x8_eqtime.md), [`reports/task247_factorial.md`](../../reports/task247_factorial.md), [`reports/task253_x8_candidate.md`](../../reports/task253_x8_candidate.md), [`reports/task256_guarded.md`](../../reports/task256_guarded.md), [`reports/task257_guarded512.md`](../../reports/task257_guarded512.md), [`reports/task260_time2x.md`](../../reports/task260_time2x.md)

## 第 8 章 速い学習器と公開データの全部 (2026-11-11〜11-26, Task 270〜301)

- 学習器の入力層と後ろの層を自作の GPU のカーネル (Triton) にまとめ, 幅 512 の学習が約 3.3 倍速くなった (Task 271, 276。考え方の一部は tatara から借りた, [`docs/USED_COMPONENTS.md`](../USED_COMPONENTS.md) §8)。速くなった分で周を増やすと, 4 周の 1 本が前の採用 (2 周) に +23.2 [+14.5, +31.6] で, 11/19 に採用した (Task 279)。1 周に減らすと学習率を 2 倍にしても −27.1 [−41.8, −12.3] (Task 272) で, この大きさでは更新の回数が主に効いていた。
- 公開データを最後まで取り出した 79.9 億局面を 4 周すると +27.5 [+18.7, +36.3] (Task 283) だったが, 採用前の確認で向きがそろわず採用しなかった。全体の 40.6% が同じ局面の 2 個目以降だったので, 同じ局面を 1 行にまとめ, 評価値の絶対値 3000 超を外した 31.97 億行で同じ更新の回数だけ学ぶと, 全部の行で学んだ 1 本に +32.35 [+22.90, +41.65], 前の採用に +55.46 [+46.21, +64.49] で, 11/24 に採用した (Task 290〜294)。
- やねうら王の評価の計算 (1 手前で評価を飛ばした局面の作り直しなど) を書き換え, 評価値・指し手が全く同じまま, 1 スレッドで +36.6%, 20 スレッドで +31.2% 速くなった。書き換えの差分は GPL-3.0 で, [`engines_patches/yaneuraou/`](../../engines_patches/yaneuraou/README.md) に置いた。
- DL 水匠 15b の値を付けた公開データ (Hugging Face の `washiun/Knowledge_distilled_dataset_by_DLSuisho15b_unique`。**データにライセンスの記載なし**) の 8 ファイルで同じ作り方の土台を作ると, 前の採用に +54.56 [+44.65, +64.76], 新しい組の確認でも +77.3 / micro +96.9 で, 11/26〜12/08 の採用になった (Task 295〜299)。値を付けた DL 水匠 15b のモデルは **明文のライセンスなし** (出どころの正本は [`docs/USED_COMPONENTS.md`](../USED_COMPONENTS.md))。データとそれで学んだ重みは再配布しない。

報告: [`reports/task276_trainer_speed.md`](../../reports/task276_trainer_speed.md), [`reports/task279_four_epochs_fast.md`](../../reports/task279_four_epochs_fast.md), [`reports/task283_all_data_four_epochs.md`](../../reports/task283_all_data_four_epochs.md), [`reports/dedup_count_2026-11-22.md`](../../reports/dedup_count_2026-11-22.md), [`reports/task294_thin_full.md`](../../reports/task294_thin_full.md), [`reports/yane_speedup.md`](../../reports/yane_speedup.md), [`reports/task299_dl_full.md`](../../reports/task299_dl_full.md), [`reports/task299_confirm.md`](../../reports/task299_confirm.md)

## 第 9 章 先生の値と大きい形 (2026-11-26〜12-24, Task 302〜332)

- **先生の値**: 水匠5 の公開データ (MIT) の局面に, DL 水匠 15b のモデル (**明文のライセンスなし**) で自分で値を付け直した (家の GPU と Kaggle の無料の GPU で)。同じ 3.996 億行・同じ更新の回数で, 値だけを水匠5 から DL 水匠 15b に替えると +47.92 [+35.63, +60.13] (Task 311)。
- **形**: 小さい枠 (上の `washiun` の公開データ, **データにライセンスの記載なし**) で形を比べると, 同じノード数で, 玉の位置で分ける入力 HalfKA_hm2 (幅 512) は +24.88 [+11.46, +38.44], 幅 1024 は +81.00 [+66.19, +95.57], やねうら王の大きい形 SFNN 1536 は +153.81 [+138.92, +169.28] で, SFNN 1536 は同じ持ち時間でも +40.77 [+27.21, +54.73] だった (Task 305, 307, 309)。
- SFNN 1536 を自分で付け直した 32 億行で 8 周学んだ 1 本は, 前の採用に同じノード数で +118.89 [+111.49, +126.03], 新しい組の確認で +140.22 / micro +131.62, 家の PC の多スレッドどうしの同じ持ち時間 (30 秒 + 1 秒, 直接対局) で +78.42 [+55.09, +101.75] だった (Task 313, 317)。幅 1536 用に速く書き換えたやねうら王と合わせて 12/8 に採用した。その土台に仕上げ (自己対局) をかけない 1 本の方が +71.27 [+60.32, +82.22] 強く (確認 +77.13 / micro +84.19), 12/11 から仕上げなしの土台を採用している (Task 323)。
- 採用の評価関数が強くなって物差しとの差が開いたので, 11/27 と 12/8 に物差しを較正し直した。12/8 からは COCO と AobaNNUE, 確認に つようら王11micro。12/30 からは COCO を NAGISA_V4 に替え, 読む量も決め直した (Task 302, 306, 318, [`docs/evaluation_protocol.md`](../evaluation_protocol.md))。
- 外した行 (水匠5 の値で絶対値 3000 超, 12.87 億行) を Kaggle の GPU で付け直して戻し, 同じ更新の回数で学んでも, 差は確かめられなかった (−4.04 [−15.41, +7.30], Task 327)。
- **教師に AobaZero 2025 年選手権版のモデルの評価値を使った** (重みはパブリックドメイン, 評価値の利用も制限なし, と 2026-12-20 に開発者が掲示板で答えた。出どころの正本は [`docs/USED_COMPONENTS.md`](../USED_COMPONENTS.md))。先生を DL 水匠 15b と AobaZero の値の平均にすると, 小さい枠で +24.30 [+15.50, +33.01] (Task 328), 今の採用からの続きの学習では +11.28 [−0.05, +22.46] で事前に決めた線に届かず (Task 329), 本番の形で始めから学ぶ途中の 2 つの大きさ (4 億行と 8 億行) を合わせて +16.80 [+9.80, +23.77] (Task 332)。32 億行全部の付け直しを続けている。

報告: [`reports/task311_teacher_value.md`](../../reports/task311_teacher_value.md), [`reports/task313_sfnn_full.md`](../../reports/task313_sfnn_full.md), [`reports/task317_mt_clock.md`](../../reports/task317_mt_clock.md), [`reports/task323_nofinish1536.md`](../../reports/task323_nofinish1536.md), [`reports/task302_recalibrate.md`](../../reports/task302_recalibrate.md), [`reports/task318_recalibrate_sfnn.md`](../../reports/task318_recalibrate_sfnn.md), [`reports/task327_all_rows.md`](../../reports/task327_all_rows.md), [`reports/task328_teacher_avg.md`](../../reports/task328_teacher_avg.md), [`reports/task329_cont_avg.md`](../../reports/task329_cont_avg.md), [`reports/task332_avg1536_scratch.md`](../../reports/task332_avg1536_scratch.md), [`reports/task305_net_shape.md`](../../reports/task305_net_shape.md), [`reports/task307_sfnn512.md`](../../reports/task307_sfnn512.md), [`reports/task309_sfnn1536.md`](../../reports/task309_sfnn1536.md)

## 進め方について

- 開発には AI のコーディングエージェント (Claude Code, Codex CLI) を使った。実装・実験の実行と集計・報告の下書きの多くはエージェントが行い, 何を試し何を捨てるか, 判定の決まり, 採用する評価関数は作者が決めた。報告の中の「Codex の点検」などはその記録。
- エージェントの出力は外部の正解に照らして確かめることを決まりにした (perft の完全一致, やねうら王との評価値の 0cp 一致, 外部の物差しとの対局)。
- 計算に使ったのは自宅の PC (Core i7-14700KF, GPU は RTX 4060 Ti 1 枚) で, 2026-10-24 からは自宅の Xeon 機も判定の対局に使った。11 月からはノート PC も, 深い読みの対局と, NPU で動く小さな CNN の別の実験 (大会の版には入れない, [`docs/USED_COMPONENTS.md`](../USED_COMPONENTS.md) §7) に使った。
- 借りた計算機: Kaggle の無料の枠の GPU (T4) を, 値の付け直しの速さの試し (2026-11-29) と, 外した 12.87 億行の付け直し (12 月) に使った。RunPod の RTX 4090 は, 学習器の速さを測る試し (2026-12-03〜04, 約 1.1 時間, 約 1 USD) に 1 回だけ借り, 家の GPU の約 1.26 倍の速さだった。

## このリポジトリに含めていないもの

学習済みの重み, 教師データ, 外部エンジンの実体, やねうら王の書き換えのうち試しと調整用のもの (速くする差分は [`engines_patches/yaneuraou/`](../../engines_patches/yaneuraou/README.md), 進行度で 8 組に分ける差分は [`tools/yaneuraou_pb8/`](../../tools/yaneuraou_pb8/README.md) にある), 大会の本番用の道具と手順書, 機械に固有の監視の道具。
報告や `STATUS.md` にはそれらへの言及が残っているが, 中身はここには無い。
