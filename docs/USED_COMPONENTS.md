# 使っている外部のソフト・データとライセンス (正本)

binbo-shogi が使っている (または調べや比べに使った) 外部のエンジン, 評価関数, モデル, データ, 定跡, ライブラリの一覧です。
何を, どこから, どのライセンスで, どう使い, 改変したかを書いています。

- 外部のエンジン, 評価関数, モデル, データの本体は, このリポジトリに入れていない。取得元は各行に書いた。
- 自分で学習した評価関数の重みも公開していない。
- このリポジトリに入っている他者の著作物 (Pgx の例を改変したコード, やねうら王への差分) と, 表記の一覧は [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。
- sha256 と取得日は, 外から取った配布物が同じ版かを確かめるためのもの。

## 1. 探索エンジン(土台)

探索は **やねうら王 (YaneuraOu)** を使っている。

| 項目 | 内容 |
|---|---|
| 取得元 | https://github.com/yaneurao/YaneuraOu |
| ライセンス | **GPL-3.0** (`LICENSE` で確かめた) |
| 版 | 本番は 2026-12-25 から `6a8dc2bd18b89c38cea8b3f7c938d4a6d9668632` (2026-12-22, 10.00beta)。それより前の本番と, 判定の対局は `820940e` (9.41git) |
| 改変 | **本番の版は 2026-11-26 から改変あり** (下の表)。それより前の本番と, 判定の対局の版は無改変 |
| 使い方 | 対局の探索, 自己対局, 局面の静止局面への置き換え (`qsearch_psv`) |

**GPL-3.0 の守り方**: やねうら王に手を加えたもの (差分や, それを含む派生物) を公開・配布するときは GPL-3.0 で出し, ソースを提供する義務を満たす。
改変の差分は `engines_patches/yaneuraou/` と `tools/yaneuraou_pb8/` にあり, 元の版・当て方・ビルドの手順はそれぞれの README に書いた。実行ファイルは配っていない。

| 改変 | 元の版 | 使った所 | 差分と記録 |
|---|---|---|---|
| 次の層を, P コアでは密に全部掛ける (1 か所) | `6a8dc2bd` | 2026-12-25 からの本番 | `engines_patches/yaneuraou/0012-latest-dense-next-layer-on-pcore.diff` |
| 評価関数の差分計算と次の層の計算を速くする (14700KF 向けの書き換えを含む) | `820940e` | 2026-12-08〜12-25 の本番 (幅 1536 の形) | `engines_patches/yaneuraou/combined-ABCDE-hm2-dx-speed.diff`, `reports/yane_speedup.md` |
| 評価関数の差分計算を速くする (`nnue_feature_transformer.h` と `affine_transform_sparse_input.h`) | `820940e` | 2026-11-26〜12-08 の本番 (幅 512 の形) | `engines_patches/yaneuraou/`, `experiments/yane_speedup/patch_opt.py`, `reports/yane_speedup.md` |
| 後ろの層を進行度で 8 組に分ける (7 ファイル) | `820940e` | 実験だけ (Task 269) | `tools/yaneuraou_pb8/`, `reports/task269_progress_buckets.md` |
| 探索の定数を USI の設定項目に出す | `820940e` | 探索の設定を調べる実験だけ (Task 235 から) | 差分を作る道具は公開していない |
| 置換表の静的評価の使い回し | `820940e` | 試しただけ (2026-12-23) | 差分は公開していない。考え方の出典は下 |

本番の速くした版は, ノード数を固定した 1 スレッドの読みが, 元の版と変わらない。

- **上流の最新の版の試し**: `6a8dc2bd` (2026-12-23) と `9f96a22c` (2026-11-27, Task 303) を, 無改変のソースに上流にもとからあるビルドの指定を付けて作り, 当時の版と比べた (`experiments/latest_yane/build.sh`, `reports/task333_latest_yane_1536.md`)。
- **評価関数のファイルの並べ替え (2026-11-26 から本番)**: 評価値を変えずに `nn.bin` の入力側の出口の順だけを替えて, 読みを速くする (`experiments/nps_perm/nps_perm.py`, `reports/nps_perm.md`)。考え方は **nnue-pytorch** (https://github.com/official-stockfish/nnue-pytorch, GPL-3.0) の `ftperm.py` から借りた。コードは写していない。
- **置換表の静的評価の使い回しの出典** (どれも GPL-3.0。読んで考え方を借りた): **shogi-autoloop** https://github.com/maguchi0w0/shogi-autoloop の `externals/yaneuraou-patches/0016-e0083-PV-TT-evaluate.patch`, やねうら王のコミット https://github.com/yaneurao/YaneuraOu/commit/e835a89c , **Stockfish** https://github.com/official-stockfish/Stockfish の `src/search.cpp`。
- **Windows 向けのビルド (2026-11-24, ノート PC で判定や読みの対局を流すため。大会の版ではない)**: やねうら王 `820940e` と, §2.3 の物差しのエンジンを, 無改変のまま **mingw-w64** (Ubuntu の `x86_64-w64-mingw32-g++-posix`, GCC 13.2.0 / mingw-w64 11.0.1) で `-static` にしてビルドした。実行ファイルには GCC の実行時ライブラリ (libstdc++・libgcc: GPL-3.0 + GCC Runtime Library Exception) と, mingw-w64 の実行時・winpthreads (それぞれの許す条件のライセンス) が入る。対局の進行役 (`binbo-shogi`) のビルドには, **Rust の標準ライブラリの `x86_64-pc-windows-gnu` 向けの部品** (rustup の公式の配布, stable 1.98.1 用, MIT / Apache-2.0) を使う。どれも実行ファイルは配っていない。手順は `tools/yaneuraou_win/`, 記録は `reports/dell_engine.md`。

## 2. 評価関数(nn.bin)

### 2.1 採用した評価関数 (自作)

評価関数は, 自作の学習器 (`trainer/`, §8) でゼロから学習している。ほかのチームの評価関数の重みは入れていない。

**今の評価関数** (2026-12-25〜, `task334_base_avg-dl15b-aoba25-full-sfnn1536-e8-halfst`):

- 形: SFNN 1536 (入力 HalfKA_hm2, やねうら王が読める形式)。
- 局面: 公開データ **nodchip/shogi_suisho5_depth9** (MIT, §5) の全部から, 重複をまとめ, 評価値の絶対値が 3000 を超えるものを外した 3,197,210,834 局面。
- 教師の値: **DL 水匠 15b** と **AobaZero 2025 年選手権版** のモデル (どちらも §3) で自分で付けた値の平均 (1.75 で割って使う)。
- 仕上げ (自己対局での追加の学習) はしていない。
- 報告: `reports/task334_avg_full.md`。

採用の履歴 (局面の「公開データ」は nodchip/shogi_suisho5_depth9。強さと作り方の細かい所は報告と `docs/MODELS.md`):

| 期間 | モデルの名前 | 局面のデータ | 教師の値 | 報告 |
|---|---|---|---|---|
| 12/25〜 | `task334_base_avg-dl15b-aoba25-full-sfnn1536-e8-halfst` | 公開データの全部から選んだ約 32.0 億 | DL 水匠 15b と AobaZero の平均 (自分で付けた) | `reports/task334_avg_full.md` |
| 12/11〜12/25 | `task313_base_dk15b-full-sfnn1536-e8` | 同じ | DL 水匠 15b (自分で付けた) | `reports/task313_sfnn_full.md` |
| 12/8〜12/11 | `task313_fin_dk15b-full-sfnn1536-e8` | 同じ + 仕上げ | DL 水匠 15b (自分で付けた) | `reports/task313_sfnn_full.md` |
| 11/26〜12/8 | `task299_fin_dl15b-k175-x8-e8-fx` | DL 水匠 15b の値の公開データ (§3) 8 ファイル, 約 39.1 億 + 仕上げ | そのデータの値 | `reports/task299_dl_full.md` |
| 11/24〜11/26 | `task294_fin_full-both-e10-fx` | 公開データの全部から選んだ約 32.0 億 + 仕上げ | 公開データの値 (水匠 5 の深さ 9) | `reports/task294_thin_full.md` |
| 11/19〜11/24 | `task279_fin_c64x4-fx` | 公開データの 40.9 億 + 仕上げ | 同上 | `reports/task279_four_epochs_fast.md` |
| 11/11〜11/19 | `task260_fin_c64x2-lrdecay` | 公開データの 40.9 億 + 仕上げ | 同上 | `reports/task260_time2x.md` |
| 11/7〜11/11 | `task247_fin_c0-31-lrdecay` | 公開データの 20.5 億 + 仕上げ | 同上 | `reports/task247_factorial.md` |
| 11/2〜11/7 | `task219_F512` | 公開データの 10.2 億 + 仕上げ | 同上 | `reports/task219_wide.md` |
| 10/28〜11/2 | `task205_F204` | 公開データの 10.2 億 + 仕上げ | 同上 | `reports/task205_gen_swap.md` |
| 10/27〜10/28 | `task202_D16_new` | 公開データの 10.2 億 + 仕上げ | 同上 | `reports/task202_finish.md` |
| 10/25〜10/27 | `task188_S2_MR` | 公開データの 1.28 億 + 仕上げ | 同上 | `reports/task188_student2x.md` |
| 10/24 午後〜10/25 | `task184_S_MR` | 公開データの 6,395 万 + 仕上げ | 同上 | `reports/task184_student_mix.md` |
| 10/24 午前 | `task166_S_R2` | 公開データの 6,395 万 + 仕上げ (自己対局だけ) | 同上 | `docs/decision_2026-10-24_student_base.md` |

「仕上げ」は, binbo 自身の自己対局の局面 (やねうら王の深さ 9 の読みの値と勝敗) と, 公開データの検証用の 724 万局面を混ぜた, 短い追加の学習。
12/8 からの評価関数の大会での扱いは, §3 のモデルの行のとおり。`task299_fin_dl15b-k175-x8-e8-fx` を大会で使うかは未定。

### 2.1.1 旧系統 (2026-10-24 の午前まで)

形は HalfKP 256x2-32-32 の自作の評価関数。使った外部のもの:

- 局面: **技巧2** (§3) で自分で生成したもの。
- 教師の値: 技巧2 の値と, それで事前学習した自作の Transformer を MCTS で読ませた値。その生成に **Pgx** (将棋の環境), **mctx** (Gumbel MCTS), **JAX / dm-haiku** (どれも Apache-2.0) を使った。Pgx に同梱の学習済みの重みは使っていない。対局には使わない。
- 静止局面への置き換え: やねうら王の `qsearch_psv`。
- 10/19〜10/24 の採用 (`task142_finetune`, `task154_R_result30`) の仕上げ: 公開データ nodchip/shogi_suisho5_depth9 (MIT) の検証用の 724 万局面 (`docs/public_data_survey_2026-10-19.md`) と, 自己対局。
- dlshogi の重み・値は入っていない (ファイル名の `*_dlshogi_evals.npy` は形式の名前で, 中身は自作の Transformer の値)。

### 2.1.2 比べるためだけに使った公開の学習器 (採用した評価関数の学習には使っていない)

| 名称 | 取得元 | ライセンス | 使い方 |
|---|---|---|---|
| **tatara** | https://github.com/SH11235/tatara (commit `89bdd27`, 2026-11-08 に取得) | **MIT** | 改変せずにビルドして, 学習の速さと, 同じデータで学習した土台の強さを比べた (Task 263〜266)。`trainer/tatara_to_binbo.py` は tatara の保存形式から binbo の重みへ写す変換器で, tatara のコードは含まない。`experiments/tatara/t264_check_convert.py` は, 変換の照合のために tatara の検証の損失の式を書き直したもの |
| **BulletOu** | https://github.com/yaneurao/BulletOu | **MIT** | 改変せずにビルドして, 同じデータで binbo の学習器と比べた (Task 206) |

**考え方を参考にしたもの**: 後ろの層を進行度で分ける案 (Task 269, `trainer/progress.py`, `trainer/fit_progress.py`。採用していない) の進行度の形は, tatara の進行度と, その元になった nodchip 氏の記事 (https://nodchip.hatenablog.com/entry/2026/02/04/000000) の考え方にならった。コードは写していない。

### 2.2 動作の確認に使った評価関数 (大会では使わない)

| 項目 | 内容 |
|---|---|
| 名称 | **tanuki- Háo `halfkp_256x2-32-32` (2023-05-08)** の `nn.bin` |
| 取得元 | https://github.com/nodchip/tanuki-/releases/tag/tanuki-.halfkp_256x2-32-32.2023-05-08 |
| ライセンス | **GPL-3.0** (`nodchip/tanuki-` のリポジトリ。配布の 7z にも `gpl-3.0.txt` がある) |
| サイズ / sha256 | 64,217,066 B / `1141d275bceec911156801f27303dc9ff5beb24f4f59144cc069306c59e80782` |
| 使い方 | やねうら王の動作の確認 (Task 056) と, 測定用の対局相手 (§2.3)。改変なし |

### 2.3 測定用の対局相手 (物差し)

自作の評価関数の強さを測る対局の相手。**測定にだけ使い, 学習・教師・定跡・大会の提出物には使わない。再配布しない。** 読む量をノード数で絞って使う。今の組と使い方は `docs/evaluation_protocol.md`。

| 名称 | 取得元 | ライセンス | 使った時期 | 版と改変 |
|---|---|---|---|---|
| **tanuki- Háo** | §2.2 と同じファイル | GPL-3.0 | 12/8 まで | 改変なし |
| **AobaNNUE** v1.1 (作者 yssaya) | https://github.com/yssaya/AobaNNUE (Release の Google Drive) | **GPL-3.0** (リポジトリに明示。`nn.bin` も GPLv3 と作者が明言, 2026-09-27) | 使っている | 改変なし。エンジンも同梱のソース (やねうら王 V9.00 が元, `YANEURAOU_ENGINE_NNUE_HALFKP_768X2_16_64`) からビルドした。`20260103AobaNNUE.zip` sha256 `83d4798d…`, `nn.bin` 192,624,720 B, sha256 `f8ee839a…` |
| **つようら王11micro** (やねうら王の作者) | 評価関数は作者の FANBOX の公開の記事 (2026-10-14), エンジンは https://github.com/yaneurao/YaneuraOu | 評価関数は **MIT**, エンジンは GPL-3.0 | 10/21 から (確認用) | 改変なし。エンジンはやねうら王 `32165a8` (9.80git) を `YANEURAOU_ENGINE_SFNN_ka2_2048_8_64_progress8` でビルドした (`reports/task151_tsuyou_ladder.md`) |
| **COCO v1.10.2** (配布者 sh11235) | https://booth.pm/ja/items/9207970 (無料, 2026-11-28 に取得) | 評価関数は **MIT** (同梱の `LICENSE-EVAL.txt`, Copyright 2026 sh11235) | 12/8〜12/30 | 改変なし。やねうら王 `820940e` で読む。同梱のエンジン **rshogi** (GPL-3.0-or-later) は使っていない。zip sha256 `34d045af…fdfd3c`, `nn.bin` 64,217,089 B, sha256 `0e577d00…223b96` (同梱の `SHA256SUMS.txt` と一致)。条件の調べは `docs/yardstick_candidates_2026-11-28.md` |
| **NAGISA_V4** (配布者 keinoda) | https://github.com/keinoda/YaneuraOu/releases/tag/nagisa-v4 (無料, 2026-12-27 に取得) | 配布の頁の**作者独自の条件** (確かめた): 個人の対局・解析・研究・大会参加と改変は可, 未改変の再配布は禁止, 商用は許可が要る。比べの結果の公開については書かれていない | 12/30 から | 使われない 9 つめの組 (`nn.bin` の終わりの 39,304 バイト) を除いた写しで読む。同梱のエンジンのソース (GPL-3.0) は使っていない。`NAGISA_V4-source-20261030-tournament.tar.gz` 148,896,743 B, sha256 `95afa679…` (配布の頁の値と一致), `nn.bin` `39dd0536…`, `progress.bin` `e7ed0eef…` |
| **p2shogi v9** (配布者 pekoshi) | https://github.com/pekoshi/p2shogi/releases/tag/v9 (無料, 2026-12-27 に取得) | **GPL-3.0** (同梱の `LICENSE.txt` とリポジトリで確かめた) | まだ使っていない (候補) | 改変なし。エンジンは同じリポジトリのソース (コミット `c4ced713`, `src.tar.gz` sha256 `53087e7b…`) からビルドした。`p2shogi_v9_windows_avx2.zip` 200,003,148 B, sha256 `8b5d44b1…` (配布の頁の値と一致), `nn.bin` `a83bf75e…`, `opn.bin` `e8ecccd6…`, `kh.bin` `4186aba3…`。同梱の `progress.bin` は NAGISA v3.1 のもの (配布者の説明) |

使わなかったもの: **水匠5** の評価関数 (一次情報にライセンスの表記が無い), **技巧2** の深さ 8 (対局中に落ちる)。詳細は `docs/yardstick_survey_2026-10-05.md`。

## 3. 教師に使ったエンジンとモデル (学習データの値を付けるもの)

| 名称と取得元 | ライセンス | 使い方 | 大会での扱い |
|---|---|---|---|
| **DL 水匠 15b のモデル** (ONNX, 開発者 たややんさん)。開発者の動画 https://www.youtube.com/watch?v=Z-wpDN-mBHI の説明欄のリンクから 2026-11-23 に取得。`DL_suisho15b.zip` 53,133,225 バイト, sha256 `6d675da7b0b460d7b70b50cd80475b90930a1876c27fbe0d2927545d9bc86944`。中の `model.onnx` 57,135,724 バイト, sha256 `4c9e656f01b3ec692478965ee222a2116b73310368ed5aa499f1be1451484c0d` | **明文のライセンスなし** (配布物に説明書きやライセンスのファイルは無い)。拠り所は, 開発者がこの動画 (2 分 29 秒ごろ) で自由に使ってよいと述べたこと | 改変なし。公開データの局面に値と指し手を自分で付け直した (`experiments/teacher_dl/dl15b/relabel_dl15b.py`)。12/8 からの評価関数の教師。NPU の実験の先生と, 先生の値の比べ (Task 311) にも使った。**モデルは再配布しない** | 付け直したデータで作った評価関数は, 大会にも使う方針 |
| **AobaZero 2025 年選手権版のモデル** (ONNX, 開発者 山下さん, GitHub では yssaya)。https://github.com/yssaya/dlshogi_aoba の Release v1 の本文のリンク (Google Drive) から 2026-12-15 に取得。`20250407_235846_model_resnet30x384_relu_060.onnx` 322,507,250 バイト, sha256 `c461f465eb513f67f79aba60952c85b84f026418ed67c04fec5548bfbac7e744` | **重みはパブリックドメイン, 評価値だけの利用も商用・非商用を問わず制限なし** (2026-12-20 に開発者が掲示板で答えた: http://www.yss-aya.com/bbs/patio.cgi?read=265)。リポジトリのコードは GPL-3.0 | 改変なし。値の精査と, 12/16 から教師の値付け (Task 328・329・332)。12/25 からの評価関数の教師 (DL 水匠 15b の値との平均)。**モデルは再配布しない**。入力の作り方は `yssaya/dlshogi_aoba` (`cppshogi/cppshogi.cpp`) と https://github.com/yssaya/cshogi_aoba (GPL-3.0) を読んで Python で書き直し, https://github.com/nodchip/rshogi の `aobazero_features.rs` (GPL-3.0) とも照らした | 使ってよい (開発者の答え)。この値で学んだ結果を出すときは, 教師に使ったことを明記する (開発者との約束) |
| **DL 水匠 15b の値の公開データ** `washiun/Knowledge_distilled_dataset_by_DLSuisho15b_unique` (Hugging Face, https://huggingface.co/datasets/washiun/Knowledge_distilled_dataset_by_DLSuisho15b_unique)。30 個のうち 1〜8 番を 2026-11-23〜24 に取得。1・2 番の sha256 `85a0930e…`・`cd05959d…` (8 個とも公開側の値と一致) | **データにライセンスの記載なし**。値を付けたモデルについては上の行 | 評価値を 1.75 で割る, 一部の行を除く・混ぜる, の改変をして学習に使った (Task 295〜297・299)。11/26〜12/8 の採用の評価関数の土台。研究の比べと floodgate に使った。**データと, それで学んだ重みは再配布しない**。`reports/task295_teacher_dl.md`, `reports/task299_dl_full.md` | 未定 |
| **技巧2 (Gikou v2.0.2)** https://github.com/gikou-official/Gikou | **GPL-3.0** | 改変なし。旧系統 (§2.1.1) の局面の生成と, 深さ 8 の値付け (`src/teacher/gikou.rs`) | 大会の前に作った教師としてだけ。対局には使わない |
| **dlshogi** の `model-dr2_exhi.onnx` (著作権 dlshogi の作者 TadaoYamaoka) | **私的使用無償**。禁止: 追加学習, パラメータの転用, 直接対局, 定跡化, 再配布 | Task 054・055 の蒸留の実験 (教師の値)。採用しておらず, 今の評価関数には使っていない | 使わない |

## 4. 定跡(opening book)

- **新ペタショック定跡 233 万局面** (やねうら王チームが WCSC35 の決勝で使った定跡)
  - 取得元: https://github.com/yaneurao/YaneuraOu/releases/tag/new_petabook233 の `new_petabook_20250505c.7z` (76,080,406 B。中の `user_book1.db` は 2,252,118 局面)。
  - ライセンス: **MIT** (リリースの説明で確かめた, `docs/opening_book_survey.md`)。
  - 改変: 実験にはそのまま使う。2026-12 の公開の対局 (floodgate, ShogiZone) では, 負けた対局などを読み直して, 一部の手を外した写しを使う (写しは配っていない)。
  - 使い方: 定跡ありと定跡なしの対局の実験 (Task 288, 291), floodgate の試し (2026-10-17 に 5 局), 下の「自分で掘る定跡」の候補の手。
  - 配布元の注意: 公開の場に出すと対策され, 対策されると定跡なしより悪くなりうる。そのままで大会の上位に入るのは難しい。
- **自分で掘る定跡 (Task 300, 2026-11-25 から)**: 後手番の序盤の木を, binbo のエンジンと評価関数で読んで作る。木の値は全部 binbo の読み。外部のものは, どの手の先を読むかの候補にだけ使う: 上の新ペタショック定跡 (評価値は使わない) と, floodgate の公開の棋譜 (2026-11-21 と 11-23 に取得)。大会や floodgate で使うかは未定。
  - 考え方だけ借りたもの (コードは写していない): やねうら王のスクリプト集の **BookMiner** の文書 (MIT), 新ペタショック定跡の作り方の記事 (やねうら王の作者), rshogi の `book_mine` の設計の記録 (GPL-3.0), ペタショック化の論文 (リポジトリにライセンスの表示なし)。出典の URL は `reports/task300_book_mine.md` §13。

## 5. 学習に使った局面と棋譜

- **公開教師データ `nodchip/shogi_suisho5_depth9`** (Hugging Face, https://huggingface.co/datasets/nodchip/shogi_suisho5_depth9, **MIT**, 2026-10-19 から): 水匠 5 の深さ 9 の評価値が付いた, 静止局面に置き換え済みの局面。10/24 からの評価関数の局面はこれ (§2.1。量と値の付け方は時期で違う)。学習用の 7z の 1 本目の sha256 は `c7dd5b39…`。改変: 重複をまとめる, 評価値の大きい局面を外す, 値を付け直す。
- **公開の局面 `nodchip/tanuki-.nnue-pytorch-2024-07-30.1`** (Hugging Face, https://huggingface.co/datasets/nodchip/tanuki-.nnue-pytorch-2024-07-30.1, **MIT** (データの頁の記載で確かめた)): 版 `59fd246d3f85d51707a62c89531564a1a8aeb793` の 64 ファイル, 502,421,001 局面を 2026-12-10 に取得 (一覧と sha256 は `experiments/new_positions/stage1_files.tsv`, 全部一致)。局面だけを使い, 値は DL 水匠 15b のモデルで自分で付け直した (改変: 静止局面への置き換え, 重複をまとめる, 評価値で外す)。Task 325 の実験の学習に使った (`reports/task325_swap_gate.md`)。採用した評価関数には使っていない。大会で使うかは未定。
- **自己対局**: binbo 自身のもの (外部のものはやねうら王の探索だけ)。
- **外部の棋譜**: 学習には使っていない。使ったのは, 自分で掘る定跡の候補の手だけ (floodgate の公開の棋譜, §4)。

## 5b. CSA の対局サーバとの通信 (橋渡し)

| 項目 | 内容 |
|---|---|
| 名称 | **usi-csa-bridge** 1.29.1 (ShogiHome の CLI の道具。USI のエンジンを CSA プロトコルの対局に参加させる) |
| 取得元 | https://github.com/sunfish-shogi/shogihome , npm の `usi-csa-bridge` |
| ライセンス | **MIT** (リポジトリの `LICENSE` と README, npm の `license` 欄で確かめた) |
| 使い方 | CSA の対局サーバ (floodgate など) につなぐ |
| 改変 | npm の版をそのまま使う。**2026-12-28 から, 一部の対局では 2 か所を直した写しを使う** (元の `index.js` の sha256 `5a1966dd…`)。写しは配っていない |

直した 2 か所:

1. エンジンへの `go` を, 対局が終わってから次の対局の準備 (`readyok`) が済むまでの間は受け付けず, 警告を出して捨てる。元の版は, 相手の手と対局の終わりの知らせが同じ受信で届くと, 終わった局の局面を次の局の初めにエンジンへ送ることがあった。
2. 次の対局の準備を始めるときに, 前の局の先読みの予想を消す。

## 6. 大会(電竜戦)のルールと, 使うもの・使わないもの

- **電竜戦のルール** (出典: denryu-sen.jp の大会ルールの PDF): 大会期間中 (委員長の開会〜閉会の宣言) に, 他者が作った将棋ソフト (評価関数・探索・定跡など) を取り込むことを禁止。大会中の棋譜を定跡・学習に取り込むことも禁止 (自戦は除く)。
- **binbo の出し方**: 大会の前に自分で学習した評価関数を, やねうら王 (GPL-3.0) に載せて出す。学習に使ったデータと値は §2.1。
- **大会に使わないもの**: dlshogi のモデルで付けた値 (§3), 測定用の評価関数 (§2.2, §2.3)。

## 7. ノート PC の NPU の実験 (`experiments/npu_cnn/`)

小さな CNN をノート PC の NPU で動かす別の実験で使ったもの。大会の版には入れない。コードは一部だけ公開している。

| 名称 | ライセンス | 版 | 使い方 |
|---|---|---|---|
| **cshogi** (作者 TadaoYamaoka, https://github.com/TadaoYamaoka/cshogi) | GPL-3.0 | 1.0.9 (学習) / 1.1.1 (ノート PC) | 改変なし。盤面, 合法手, dlshogi 形式の入力特徴 (119ch) と指し手ラベル (2,187) |
| cshogi のソース (`_cshogi.pyx` と生成された C++) | GPL-3.0 | 1.1.1 | **読んで参考にした**。探索の Rust 版 (公開していない) の入力特徴・ラベル・千日手の種類・入玉宣言を cshogi と同じにするため |
| **やねうら王 V9.00** の配布バイナリ (NNUE halfkp_256x2-32-32, AVX2, Windows) | GPL-3.0 | V900 git | 改変なし。ノート PC の上の対局の相手 |
| **ONNX Runtime + VitisAI EP, AMD Quark** (Ryzen AI Software) | 各配布物の条件 (AMD の EULA を含む) | 1.7.0 | 改変なし。8 ビット化と NPU での実行 |
| **ShogiHome** の持ち運び版 (開発者 sunfish-shogi, https://github.com/sunfish-shogi/shogihome) | MIT (配布物の `LICENSE.txt` で確かめた) | 1.30.0 (`release-v1.30.0-portable.zip` 105,937,892 バイト, sha256 `91d9972feb4ed597cdec66ec4f0660bbfb0e9a589f14989327736af20d7a8449` = GitHub の記録と一致, 2026-12-12 に取得) | 改変なし。NPU のエンジンで指すときの GUI と, CSA の通信対局 (`reports/npu_floodgate_prep.md`) |

## 8. 学習器 (`trainer/`) が使うライブラリと, 考え方を借りたもの

| 名称 | ライセンス | 版 | 使い方 |
|---|---|---|---|
| **PyTorch** (https://github.com/pytorch/pytorch) | BSD-3-Clause | 2.12.1+cu130 | 改変なし。学習器の土台 |
| **Triton** (https://github.com/triton-lang/triton, PyTorch の配布物に同梱) | MIT | 3.7.1 | 改変なし。自作の GPU のカーネル (`trainer/lazy_adam.py`, `trainer/ft_kernels.py`, `trainer/ft_fused.py`) を書くコンパイラ |
| **TensorRT** (NVIDIA, `tensorrt-cu13`, https://pypi.org/project/tensorrt-cu13/) | **NVIDIA 独自 (Proprietary)** | 11.5.0 (2026-11-28 に取得) | 改変なし。教師のモデル (§3) の推論に使う: 速さと一致の測り (`reports/dl15b_tensorrt_speed.md`) と, 局面の値付け (Task 325, 328 など)。対局には使っていない |
| **tatara** (作者 SH11235, https://github.com/SH11235/tatara) | MIT | commit `89bdd27` | **考え方だけ借りた** (コードは写していない, Task 276): 特徴ごとの逆引きで入力層の勾配を集める形 (`native_kernels.cu` の `build_feature_counts`〜`gather_feature_gradient`), バイアスの加算・活性・2 視点の連結を 1 つのカーネルにまとめる形 (`simple_ft_post_fused_crelu`), 入力層の m・v を尺度つきの半精度で持つ形 (`--fp16-opt-state`)。そのまま動かした比べは §2.1.2 |
| **RunPod の PyTorch のイメージ** (`runpod/pytorch:2.2.0-cu1281-torch2121-ubuntu2404`, https://github.com/runpod/containers) | 定義のリポジトリは MIT (中の PyTorch・CUDA・Ubuntu はそれぞれのライセンス) | 2.2.0 | 改変なし。借りた GPU で学習器の速さを測る試し (`reports/runpod_trial_2026-12-03.md`)。評価関数にも対局にも入らない |

自前の Rust の合法手生成 (yasai, shogi_core など) と, それ以外のライブラリは [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) にある。
