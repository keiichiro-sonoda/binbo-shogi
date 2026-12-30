# 物差しの相手を乗り換える候補: Web で確かめたこと (2026-11-20)

目的: 物差しの読む量を増やすと評価に時間がかかるので, 短時間で良い評価ができる強い物差しの候補があれば, 較正して乗り換えたい。
続きの調べは `docs/yardstick_candidates_2026-11-28.md` (この文書の「NAGISA の評価関数の公開は見つからなかった」は調べ漏れで, 2026-10-30 に公開されていた)。ここでの「向かない」「不向き」は binbo の測定の相手に使うときの話で, 評価関数そのものの良し悪しではない。
2026-11-20 に Web, GitHub, floodgate の集計, AobaZero の開発者の掲示板を読んで確かめた。評価関数のファイルは 1 つも取っていない。

印の決まり:
- 根拠の強さ: **一次** (本人のリリース・ブログ・掲示板・ソース・公式の文書) / **一次 (第三者の測り)** (評価関数の作者ではない人が条件つきで測った数字) / **二次** (まとめ記事, binbo の前の記録の書き写し) / **条件の記載なし** (本人の数字だが条件が書いていない) / **推測** (こちらの読み)。
- 中身の種類: [実測] 数字と条件のある測定, [実践] 文書にある手順や作り, [意見] 本人の見解。
- 数字はどれも各人の条件 (持ち時間 / ノード数, スレッド数, 序盤, エンジンの版) で測ったもので, binbo の数字とそのまま足したり比べたりしない。

## 1. 結論

- **この調べで見つけた, ライセンスの記載がある公開の評価関数のうち, binbo の測定にすぐ使えるのは, 手元にある AobaNNUE と つようら王11 micro / mini だった** (NAGISA_V4 は調べ漏れ。続きの文書を参照)。
  - 次のものは, 有料か, 公開が見つからなかったので対象にしていない: 水匠10・11・11Plus, つようら王11 の本体, 氷彗, tanuki- の SFNNwoP1536, AobaZero の開発者の HalfKA_hm2 768 版。
- **乗り換えで減らせる時間は, 物差しの側の分だけ**。1 局の時間は binbo の側 (10 万ノード) と物差しの側の和で, binbo の側は変わらない。手元の記録の速さで見積もると, 今の 3 本の物差しは 1 手 14〜31 ミリ秒, binbo の側は約 67 ミリ秒 (§8.1)。今の 3 本の中で物差しの側の時間が一番長い tanuki- Háo の組を, 主の組から確認用へ回すと一番縮む。
- 勧める組: **主の組を AobaNNUE + つようら王11 micro にして, tanuki- Háo を確認用へ回す** (新しく取るものはない。両方とも較正し直しは要る)。新しい性格の相手を足すなら, ラム将棋の作者が公開した SFNN-1536 の評価関数 (やねうら王の形式あり) が候補だが, 評価関数のライセンスが書いていない。
- DL 系 (dlshogi, AobaZero) は候補に入れなかった。binbo の測定は CPU で 1 手約 0.07 秒なので, 時間の使い方が合わない。dlshogi のモデルは利用できる用途が配布の頁で決められている (§6)。
- 他の人の測り方で使えるもの: **floodgate には 1 手のノード数を固定した公開の物差しが常駐している** (水匠5・tanuki- Lí・振電3・elmo @100 万, AobaNNUE・振電3 @1,000 万, AobaZero の開発者の運用)。Fishtest は「ノード固定」ではなく, **ベンチの nps で持ち時間を伸び縮みさせる**やり方だった (binbo の 10/5 の調べと食い違う, §9)。

## 2. 問い 1: 公開されている評価関数の一覧 (2024〜2026 中心)

| 名前 | 作者 | 公開 | 形 | ライセンス | 配布 / 大きさ | 出典 |
|---|---|---|---|---|---|---|
| **AobaNNUE v1.1** (v1 は 2025-11-11) | yssaya 氏 (AobaZero の開発者) | 2026-01-03 (GitHub のリリース → Google Drive) | HalfKP 768x2-16-64 (LayerStack なし), FV_SCALE 既定 40 | **GPL-3.0**。nn.bin も GPLv3 と作者が掲示板で答えた (2026-09-27) | zip 74.2MB (nn.bin 192.6MB は binbo の記録)。やねうら王 V9.00 を少し変えたソース同梱 | [実践] 一次 https://github.com/yssaya/AobaNNUE , http://www.yss-aya.com/bbs/patio.cgi?read=210&ukey=0 |
| **つようら王11 micro / mini** | やねうら王氏 | 2026-10-14 (FANBOX, 全体公開) | 入力は実質駒の位置だけ (玉 × 駒をやめ, 入力層を 1/81 に)。micro `SFNN_ka2_2048_8_64_progress8`, mini `SFNN_ka2_4096_8_64_progress8` (binbo の記録), 進行度で 8 組, FV_SCALE 24 | **MIT** (再配布・商用可, 窓の杜) | micro 約 4.5MB, mini 約 8.5MB (progress.bin 込み) | [実践] 一次 https://yaneuraou.yaneu.com/2026/10/14/tsuyou-11-mini-micro-released-under-mit-license/ , https://forest.watch.impress.co.jp/docs/news/2148597.html , 形の名前は二次 `reports/task151_tsuyou_ladder.md` |
| **ラム将棋の公開実験の評価関数** (SFNN-1536 と HalfKP 256 の計 16 本) | SH11235 氏 | 2026-07-17 (GitHub のリリース `nnue-experiments-202607`) | SFNN-1536 = HalfKA_hm, 後ろの層を両玉の段で 9 組 (やねうら王の `SFNN_halfkahm2_1536_15_32_k3k3`)。HalfKP 256x2-32-32 版もある | **評価関数のライセンスは書いていない** (リポジトリ rshogi は GPL-3.0, 教師データは MIT) | SFNN は tatara 形式と**やねうら王形式 (`*-yo.bin`, 約 117〜121MB)** の 2 つ。HalfKP は約 64MB | [実践・実測] 一次 https://github.com/SH11235/rshogi/releases/tag/nnue-experiments-202607 , https://note.com/ramu_shogi_dev/n/ndb0d9f2f2187 |
| **振電3** | たややん氏 (水匠の作者) | 2025-02 (X で告知, 動画で導入を説明) | 512x2-8-64 (AobaZero の開発者の掲示板の書き込み), 振り飛車を指す評価関数。やねうら王 7.70kai の実行ファイル付き | **見つからなかった** (無料と書かれている) | 不明 | 一次 (第三者) http://www.yss-aya.com/bbs/patio.cgi?read=163&ukey=0 , 二次 https://ameblo.jp/shougiayumu/entry-12887275836.html |
| **BLOSSOM Ver.00.02** | Bonta 氏 | 2025-10-13 (X で告知) | 標準 NNUE (HalfKP 256x2-32-32 用のビルドで動かしている), FV_SCALE 36 | 見つからなかった | 不明 | 一次 (第三者) http://www.yss-aya.com/bbs/patio.cgi?read=210&ukey=0 (2025-11-13 の書き込み) |
| **水匠5** (単体の再公開) | たややん氏 | 2024-06-09 (やねうら王のリリース `suisho5`, 元は 2021) | HalfKP 256x2-32-32, FV_SCALE 24 | 書いていない (binbo の 10/5 の調べと同じ) | 7z 24MB | [実践] 一次 https://github.com/yaneurao/YaneuraOu/releases/tag/suisho5 |
| **tanuki- Lí** / Lí-VENGE | nodchip 氏 | 2023-05-04 / 2023-12-03 (Lí-VENGE は同じ評価関数) | HalfKP 1024x2-8-32, FV_SCALE 20 | リポジトリは GPL-3.0 (リリース頁には書いていない) | 7z 70.8MB | [実践] 一次 https://github.com/nodchip/tanuki-/releases/tag/tanuki-wcsc33-2023-05-04 |
| **tanuki- Háo** (今の物差し) | nodchip 氏 | 2023-05-08 | HalfKP 256x2-32-32, FV_SCALE 20。Lí に近い強さ, と作者の文書にある | GPL-3.0 (7z に同梱) | 64MB | [実践] 一次 https://github.com/nodchip/tanuki-/releases |
| zimetu | tanuki- の公式の店 (BOOTH) | 2026-01-26, 無料 | HalfKP 256x2-32-32, FV_SCALE 16。小説の「自滅流」を模した記念版 | 書いていない | zip 34.6MB | 一次 https://booth.pm/ja/items/7916789 (強さを競う目的の配布ではないので, 物差しの候補には入れない) |
| Sirius | yfamate 氏 | 2026-11-19 に掲示板で告知 | 書いていない | 書いていない | zip 185MB。BOOTH の頁は「非公開中」と出た | 一次 http://www.yss-aya.com/bbs/patio.cgi?read=259&ukey=0 , https://yfamate.booth.pm/items/9158204 (中身は確かめられなかった) |

見つからなかったもの・公開されていないもの:
- **tanuki- の 2024 年以降の評価関数** (SFNNwoP1536 など): GitHub のリリースは 2023-12 の Lí-VENGE が最新。Hugging Face の nodchip 氏の頁にもモデルはなく, データだけ (`tanuki-.nnue-pytorch-2024-07-30.1` は depth 9 の学習データ 320GB, MIT)。https://huggingface.co/nodchip , https://huggingface.co/datasets/nodchip/tanuki-.nnue-pytorch-2024-07-30.1
- **水匠10・11・11Plus**: やねうら王の支援者向けの配布 (FANBOX 月 3,500 円以上など)。無料の公開はない [実践] 一次 https://yaneuraou.yaneu.com/2025/05/15/about-the-distribution-of-suisho-10/
- **つようら王11 の本体**: 公開は mini / micro だけ (一次, 上の記事)。
- **氷彗**, **こだぬき / お袖狸**, **奏乗**: 無料の評価関数の公開は見つからなかった。NAGISA は続きの文書を参照。
- **AobaZero の開発者の HalfKA_hm2 768 版**: 公開は見つからなかった。
- やねうら王の配布パック (V9.00 GitHub 版) には評価関数は入っていない [実践] 一次 https://github.com/yaneurao/YaneuraOu/releases/tag/V9.00
- 「Lightweight 系」という名前の公開モデルは見つからなかった。軽い公開の評価関数は つようら王11 mini / micro。

## 3. 問い 2: 強さの目安と読む速さ

floodgate の値は, 2026-11-20 に公開の集計を読んだもの (技巧2 の 1 コアを 3300 に固定した BayesElo)。公開で配布されている評価関数の行だけを引く。毎日更新され, 相手の顔ぶれでも動く。

### 3.1 同じノード数での比べ (= 1 ノードあたりの強さ)

| 比べ | 結果 | 条件 | 印 | 出典 |
|---|---|---|---|---|
| 振電3 − 水匠5 | **+132** (1 手 10 万ノード), **+142** (100 万ノード) | どちらも 7.70kai, 1 スレッド, 各 800 局, 2016 年の互角局面集 24 手目から | [実測] 一次 (第三者: AobaZero の開発者, 2025-02-26) | http://www.yss-aya.com/bbs/patio.cgi?read=163&ukey=0 |
| 振電3 @100 万 − 水匠5 @116 万 (速さをそろえた) | +86 | 同上 | [実測] 一次 (第三者) | 同上 |
| AobaNNUE − 振電3 | **+78** (1 手 100 万ノード固定, 800 局) | Ryzen 9 7900, どちらも 9.00 GitHub 版を gcc で, 8 スレッド, FV_SCALE 40 | [実測] 一次 (作者) | https://github.com/yssaya/AobaNNUE |
| floodgate のノード固定の常駐 (2025 年の BayesElo, 技巧2 1 コアを 3300 に固定) | 100 万ノード: 振電3 3546, tanuki- Lí 3535, 水匠5 3467〜3505。1,000 万ノード: AobaNNUE 3841, Lí 3768, 振電3 3718 | 定跡あり (やねうら王 4.73 の標準), 各 2,000 局以上 (振電3 @100 万は 178 局) | [実測] 一次 (AobaZero の開発者の集計) | http://www.yss-aya.com/floodgate/result2025.html |
| 同 (2026 年, 11/19 更新) | 1,000 万ノード: AobaNNUE 3771, 振電3 3607。100 万ノード: Lí 3443, 水匠5 3400 | 同上 | [実測] 一次 | http://www.yss-aya.com/floodgate/result2026.html |
| binbo の較正 (D16_new @10 万ノードの勝率) | tanuki- Háo @5.6 万 0.649, AobaNNUE @2 万 0.647, micro @2.2 万 0.620 | Xeon, 各 208 局 | [実測] 二次 (自分の記録) | `reports/task203_recalibrate.md` |
| binbo の較正 (task142 @10 万) | micro @1.6 万で 0.510 (ほぼ互角) | 各段 104 局 | [実測] 二次 (自分の記録) | `reports/task151_tsuyou_ladder.md` |

読み [推測]: 同じ強さに要るノード数で見ると, 物差しが 2 万〜6 万ノードを読む binbo の判定の深さでは **AobaNNUE は Háo の約 2.8 倍, micro は約 2.5 倍** 1 ノードあたり強い (203b の 3 段から)。各 208 局の粗い読みで, この判定の深さでの話。

### 3.2 同じ持ち時間での比べ (読む速さ込み)

| 比べ | 結果 | 条件 | 印 | 出典 |
|---|---|---|---|---|
| floodgate の BayesElo 2026, 名前に N150 が付く組 | つようら王11 mini 3952, micro 3951, AobaNNUE 3936 | 時間で指す。各 401〜5,132 局。幅は ±11〜±40 | [実測] 一次 (集計は AobaZero の開発者) | http://www.yss-aya.com/floodgate/result2026.html |
| 同 2025 | AobaNNUE 4034, 水匠5 3943, BLOSSOM v00.02 3883 | 同上 | [実測] 一次 | http://www.yss-aya.com/floodgate/result2025.html , 掲示板 read=210 の 2025-11-24 |
| AobaNNUE − 水匠5 | +137 (勝率 0.689, 800 局) | 1 手 0.1 秒, 8 スレッド | [実測] 一次 (作者) | 掲示板 read=210 の 2025-11-17 |
| AobaNNUE − 振電3 | +23〜+44 (0.1〜2 秒), 互角局面集を替えると −32〜+18 | 同 | [実測] 一次 (作者) | README と 掲示板 read=210 の 2025-11-29 |
| AobaNNUE − BLOSSOM v00.02 | +84 (800 局) | 0.1 秒, 8 スレッド | [実測] 一次 (作者) | 掲示板 read=210 の 2025-11-13 |
| つようら王11 mini / micro − 水匠5 | R+150〜200 | 条件の記載なし | 条件の記載なし | やねうら王の 10/14 の記事 |
| ラム将棋の SFNN-1536 (tatara, 160 億局面) − 水匠5 | +61 ± 22 (rshogi, 1 秒, 1,000 局), やねうら王で +132 ± 68 (0.4 秒, 100 局)。教師を加工した版は +50〜+70 (0.5 秒) | 互角局面集 2025 の 32 手目から, 先後入れ替え | [実測] 一次 | rshogi のリリースと note の記事 |

### 3.3 読む速さ (HalfKP 256 を 1 とした目安)

| 評価関数 | 速さ | 条件 | 印 | 出典 |
|---|---|---|---|---|
| binbo の幅 512 (512x2-8-96) | 0.785〜0.83 | 手元・Xeon | [実測] 二次 | `reports/task229_prod_ratio.md` |
| つようら王11 micro / mini | 112 万 / 75 万 nps (binbo の 256 は約 180 万) = **0.62 / 0.42** | 1 スレッド, 手元, やねうら王 9.80git | [実測] 二次 | `reports/task151_tsuyou_ladder.md` |
| AobaNNUE (768x2-16-64) | 水匠5 の **0.79** (82 万 / 104 万 per 0.1 秒, 8 スレッド)。振電3 の 0.86 (4 スレッド) | 作者の測り | [実測] 一次 | 掲示板 read=210, README |
| 振電3 (512x2-8-64) | 水匠5 の約 1/1.16 = 0.86 | 同 | [実測] 一次 (第三者) | 掲示板 read=163 |
| SFNN-1536 (rshogi) | 水匠5 の 0.81 (56.5 万 / 70.1 万 nps) | rshogi 上, スレッド数の記載なし | [実測] 一次 | note の記事 |
| HalfKP 1024 (Lí の 1024x2-8-32 と同じ幅) | 4 倍の大きさで 1/1.45 (AobaZero の開発者), 1024x2-8-96 は 512x2-8-96 より約 35% 遅い (tanuki-) | | [実測・意見] 一次 | 掲示板 read=195, `docs/nnue_input_survey_2026-11-20.md` §3.3 |

## 4. 問い 3: 手元のやねうら王で動かす条件

手元のやねうら王 `820940e` は 2026-06-24 のコミット (V9.40 の後, V9.70 の前) [実践] 一次 (gh api)。この版の Makefile にある名前 (gh api で読んだ): `YANEURAOU_ENGINE_NNUE` (256), `..._NNUE_HALFKP_1024X2_8_32`, `..._1024X2_8_64`, `..._512X2_16_32`, `..._HALFKPE9`, `..._HALFKP_VM_256X2_32_32`, `..._KP256`, `YANEURAOU_ENGINE_SFNN1536`, `YANEURAOU_ENGINE_SFNN_halfkahm2_1536_15_32_k3k3`。ほかの寸法は `nnue_arch_gen.py` が作る (`PYTHON=python3` の指定が要る) [実践] 一次 https://github.com/yaneurao/YaneuraOu/wiki/やねうら王のビルド手順

| 候補 | 要るビルド | 手元の 820940e で | 印 |
|---|---|---|---|
| AobaNNUE | 同梱の改変版 V9.00 (`YANEURAOU_ENGINE_NNUE_HALFKP_768X2_16_64` 相当) | 既にビルド済み (`engines/aobannue/`) | 二次 (台帳) |
| つようら王11 micro / mini | `YANEURAOU_ENGINE_SFNN_ka2_2048_8_64_progress8` / `..._4096_...` | **読めない**。進行度の組 (progress) は 2026-07-28 に入り V9.70 (07-31) で整理, 2026-09-09 に SFNN の nn.bin と progress.bin の形式を後方互換なしで変えている。micro はその後 (10/14) の公開。binbo は 9.80git (`32165a8`) で別にビルド済み | 一次 https://github.com/yaneurao/YaneuraOu/wiki/やねうら王の更新履歴2026 , 二次 (台帳) |
| ラム将棋の SFNN-1536 (`*-yo.bin`) | `YANEURAOU_ENGINE_SFNN_halfkahm2_1536_15_32_k3k3`, **FV_SCALE 28** を明示 | 読める見込み [推測]: 書き出し側 (tatara の net_to_yo, 2026-07-15) の版の番号 `0x7af32f16` が 820940e の `kVersion` と同じ。820940e は版以外のハッシュの不一致を警告にとどめる (`evaluate_nnue.cpp`)。新しいビルドが要る (今の 256 / 512 のビルドでは読めない) | 一次 (両方のソースを gh api で読んだ) |
| tanuki- Lí | `YANEURAOU_ENGINE_NNUE_HALFKP_1024X2_8_32`, FV_SCALE 20 | 名前は Makefile にある。新しいビルドが要る | 一次 |
| 振電3 | 512x2-8-64 → `YANEURAOU_ENGINE_NNUE_HALFKP_512X2_8_64` (生成) | AobaZero の開発者は 9.00 GitHub 版で動かしている。820940e で読めるかは確かめていない | 一次 (第三者) + 推測 |
| BLOSSOM | `YANEURAOU_ENGINE_NNUE` (256), FV_SCALE 36 | 今の 256 のビルドで読める見込み (AobaZero の開発者は 9.00 の 256 ビルドで動かした) | 一次 (第三者) + 推測 |

- 物差しの側のエンジンの版は binbo 側 (820940e) と違ってよい (今も AobaNNUE は V9.00 改, micro は 9.80git)。ただし版が違えば探索も違うので, 「1 ノードあたりの強さ」には探索の違いも混ざる [推測]。

## 5. 問い 4: 物差しとしての向き・不向き (学習データの出どころ)

| 候補 | 局面の出どころ | 評価値 (教師) の出どころ | binbo (水匠5 の公開データ) との近さ | 出典 |
|---|---|---|---|---|
| tanuki- Háo | 見つからなかった (Háo 自身の学習データの説明は見ていない) | 同左 | 不明 | — |
| AobaNNUE | **Háo が作った depth 9 の局面** (nodchip 氏の shogi_hao_depth9, 80 億) を静止探索で差し替え | **AobaZero** (2025 年版, 人の知識なしの強化学習の DL) の 0 手読みの値 | 遠い。ただし **Háo と局面の分布を共有**する (今の組 Háo + AobaNNUE は局面の面で近い) | 一次 README, 掲示板 read=195 |
| つようら王11 micro / mini | 記載は見つからなかった | 記載は見つからなかった | 不明。入力の形 (駒だけ + 進行度の組) は binbo とも Háo・AobaNNUE とも違う | 一次 (記事) |
| ラム将棋の SFNN-1536 | tanuki- の 2024-07 版エンジンの depth 9 の局面 80 億 (MIT) | 同じデータの depth 9 の値。qsearch 版だけ, 静止探索に**水匠5**を使った (値は元のまま) | 中くらい (tanuki- 系の教師。水匠5 は静止探索だけ) | 一次 (リリース) |
| 振電3 | 不明 | 不明 | 不明。振り飛車を指す | — |
| 水匠5 | — | — | **binbo の教師そのもの**。似た相手 | 台帳 |
| BLOSSOM | 不明 | 不明 | 不明 | — |

- 向き [推測]:
  - **AobaNNUE + micro** は, 作者・入力の形・ライセンス・教師がそれぞれ違い, 局面の分布も重ならない (分かっている範囲で)。
  - 今の **Háo + AobaNNUE** は, AobaNNUE が Háo の局面で学んでいるので, 局面の面では性格が近い。
  - ラム将棋の SFNN-1536 は「HalfKA_hm + 組分け」という binbo と一番違う形で, 教師も tanuki- 系。性格の違う 3 本目の候補になる。
- 今回選ばなかったもの: 水匠5 (教師が同じ, ライセンスが書いていない), 振電3 (ライセンスの記載が見つからなかった, 振り飛車を指すので序盤の組と相性が出るかもしれない), Lí (Háo とほぼ同じ強さで 幅 1024 で 1 手の時間が長くなる見込み), zimetu (小説にちなんだ記念版で, 強さを測る目的のものではない)。

## 6. 問い 5: DL 系 (dlshogi など) を物差しにする案

- **dlshogi のモデル**: 公開の最後のモデルは 2021 年の dr2_exhi。利用は私的使用の範囲で, コンピュータ将棋の大会の用途では「学習用の棋譜を作る」と「勝率を測る」ことだけを認め, 直接の対局, 追加学習, パラメータの転用, 再配布, 商用を禁じる [実践] 一次 https://tadaoyamaoka.hatenablog.com/entry/2021/08/17/000710 。binbo では測定にも使っていない。
- **GPU**: dlshogi には GPU のない PC 向けの OnnxRuntime 版がある [実践] 一次 https://github.com/TadaoYamaoka/DeepLearningShogi/releases/tag/wcsc32 。やねうら王にも `YANEURAOU_ENGINE_DEEP_ORT_CPU` (ふかうら王の CPU 版) がある (820940e の Makefile)。CPU での nps の数字は見つからなかった。
- **AobaZero** (CPU 版あり): README に「CPU は GPU の 10〜100 倍遅い」「CPU 版は 100 プレイアウトで約 5 秒」とある (古い版の記述) [実践] 一次 https://github.com/kobanium/aobazero 。floodgate の `AobaZero_..._n_p800` (1 手 800 プレイアウト固定) は 2026 年の BayesElo で 3400〜3520 (2026-11-20 に読んだ http://www.yss-aya.com/floodgate/result2026.html )。
- binbo の測定に合わない理由 [推測]:
  1. binbo の 1 手 (10 万ノード) は約 0.07 秒。DL 系を CPU で同じくらいの強さまで読ませると 1 手に秒の単位がかかり, 物差しの側の時間が今の何十倍にもなる。
  2. 手元の GPU は学習で埋まり, Xeon には GPU がない。
  3. プレイアウト固定なら再現はしやすいが, 複数スレッドとバッチの推論では順番がずれて再現しないかもしれない (確かめていない)。

## 7. 問い 6: ほかの人の測り方

- **Fishtest (Stockfish)** [実践] 一次: worker が開始時にベンチで nps を測り, **持ち時間に「672,000 ÷ その機械の nps」を掛けて**伸び縮みさせる (SF11 の頃は基準 1.6M nps)。ノード固定ではない。判定は SPRT, 五つ組 (pentanomial) と正規化 Elo。https://github.com/official-stockfish/fishtest/blob/master/worker/games.py (`adjust_tc`, 1651 行目付近, 最後の更新 2026-10-11), https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-FAQ.html
- **AobaZero の開発者** [実践] 一次:
  - 連続対局には AobaZero 付属の `playshogi` を使い, 互角局面集 (2016 年, やねうら王 2025, dlshogi 2021・中盤 2022, たややん終盤 2022) の 24 手目などから先後を入れ替えて 800 局。互角局面集を替えると同じ組で −32〜+18 と動いた。https://github.com/kobanium/aobazero/tree/release/src/playshogi , 掲示板 read=210
  - **floodgate にノード固定の物差しを常駐させ** (elmo・水匠5・Lí @100 万, AobaNNUE・振電3 @1,000 万, Yss @100 万), floodgate の全対局から BayesElo を毎日出している (技巧2 の 1 コアを 3300 に固定)。http://www.yss-aya.com/floodgate/result2026.html
- **ラム将棋 (rshogi)** [実践] 一次: 同じ形どうしはノード固定 (HalfKP は 30 万), 形が違う相手 (SFNN 対 水匠5) は持ち時間 (0.5〜1 秒) で比べ, 「条件が違う行の nElo を比べるな」と明記。結果は五つ組の正規化 Elo (nElo) ± 95%。リリースの頁。
- **tanuki-**: 自己対局の SPRT (8 秒 + 0.08 秒, 1 スレッド) で採否 (`docs/nnue_input_survey_2026-11-20.md` §3.3, 二次)。
- **氷彗**: 損失や一致率は Elo を当てない, 0.2 秒の対局は 1 秒で +15.7 の差を見落とした [実測・意見] (同 §5, 二次)。
- やねうら王の作者の, 強さの測り方そのものの記事は, 今回は見つからなかった。

## 8. binbo に当てはまること

### 8.1 時間の見積もり [推測, binbo の記録の速さから]

1 手あたり (1 スレッド): binbo 512 @10 万 ÷ 約 150 万 nps ≈ **67 ミリ秒**。物差しは
- Háo @5.6 万 ÷ 約 180 万 ≈ **31 ミリ秒**
- AobaNNUE @2 万 ÷ 約 142 万 (256 の 0.79 倍) ≈ **14 ミリ秒**
- micro @2.2 万 ÷ 112 万 ≈ **20 ミリ秒**

今の採用は 0.805 勝つので, 0.65 へ戻すには物差しのノード数をおよそ 1.5〜2 倍にする (203 のはしごでは 2 倍で勝率が約 0.2 下がった)。すると Háo は約 50〜62 ミリ秒, AobaNNUE は約 21〜28, micro は約 30〜39。

- Háo の組 1 局の時間は 98 → 約 120〜130 (binbo + 物差し) に延びる。Háo の代わりに micro を主の組に入れると約 100 で, その組で 2 割ほど, 2 組の合計で 1 割ほど短くなる。
- **binbo の側 (67) は物差しを替えても変わらない**ので, 物差しをどれだけ強くしても 1 局の時間は約 7 割までしか縮まない。
- 1 局ごとの立ち上げ (`--isready-each-game 1`) で大きな nn.bin (AobaNNUE 192MB, SFNN-1536 約 120MB, Lí 約 250MB) を読み直しているなら, その時間も物差しの側に乗る。手元の記録 (1 局 約 4 秒) と比べて一度測るとよい (確かめていない)。

### 8.2 勧める組

1. **主の組 = AobaNNUE + つようら王11 micro, 確認用 = tanuki- Háo** (または mini)。
   - 理由: ライセンスの記載があり, 手元でビルド・較正済みの 2 本。作者・入力の形・教師が違い, 局面の分布も重ならない。どちらも手元にあり, ビルドも済み, binbo で較正したことがある。
   - 要るもの: 新しい取得はない。2 本とも較正し直す (2 倍刻みのはしご)。物差しが変わる前後の Elo は比べない (いつもの決まり)。
   - 不確か: micro の教師の記載は見つからなかったので, binbo との近さは手元の比べで見る。micro は 9.80git の探索で動く。micro の確認用での改善の出方は Task 152 で一度見ただけ。
2. **mini** (確認用か, micro が飽和したときの予備): nps が micro の 2/3 なので, 時間が縮むかは測らないと分からない。手元にビルド済み。
3. **ラム将棋の SFNN-1536 の `*-yo.bin`** (性格の違う 3 本目を新しく足すなら): HalfKA_hm の組分けで tanuki- 系の教師。820940e の SFNN1536 のビルドで読める見込み。評価関数のライセンスの記載が見つからなかったので, 使う前に確かめる。

## 9. 教訓 (根拠の強い順)

1. **この調べで見つけた中で, ライセンスの記載があり手元ですぐ使えるのは AobaNNUE と つようら王11 mini / micro** (NAGISA_V4 は続きの文書を参照)。
2. **同じノード数での強さの差は, 浅い所でも深い所でもほぼ同じ** (振電3 − 水匠5: 10 万で +132, 100 万で +142。一次, 第三者)。binbo の 2 万〜5 万ノードでも外の数字の向きは使える見込み。
3. **ノード固定の物差しは floodgate でも使われている** (AobaZero の開発者の常駐, 一次)。Fishtest はノード固定ではなく, 機械の速さで持ち時間を合わせる (一次のソース)。
4. **同じ組でも互角局面集を替えると 50 くらい動く** (AobaNNUE − 振電3 で −32〜+18, 一次)。物差しの組と序盤の組の相性は小さくない。
5. 測った条件が書かれていない数字は, 条件のある数字と並べて比べない。

## 10. 資料の食い違いと証拠の弱い所

- **Fishtest の測り方**: binbo の `docs/yardstick_survey_2026-10-05.md` §2 は「fishtest はノード数を固定」と書くが, worker のソース (2026-10-11 の版) は持ち時間をベンチの nps で伸び縮みさせるだけで, ノード固定の仕組みは見当たらない。binbo のノード固定は理由 (学習と並走しても結果が変わらない) で正しいので, 出典の書き方だけ直すとよい。
- floodgate の BayesElo は年ごとに相手が替わり, 同じノード固定の常駐でも 2025 年と 2026 年で 30〜110 動いている (例: 振電3 @1,000 万 3718 → 3607)。同じ年の表の中だけで比べた。
- N150 の組は, 名前から同じ種類の機械と読んだもので, 確かめてはいない。
- AobaNNUE の強さは, 作者の測りでは 振電3 に +23〜+78, 互角局面集を替えると −32〜+18 と幅がある。
- 「AobaNNUE が BLOSSOM に +84, 振電3 に +24」(AobaZero の開発者, 0.1 秒, 掲示板 http://www.yss-aya.com/bbs/patio.cgi?read=210&ukey=0) は, 定跡の有無などの条件がほかの比べと違うので並べて比べられない。
- 1 ノードあたりの倍率 (AobaNNUE は Háo の約 2.8 倍など) は binbo の 3 段の較正 (各 208 局) からの粗い読み。
- つようら王11 mini / micro の形の名前は binbo の記録 (task151) で, 公式の記事には書いていない。
- ラム将棋の SFNN-1536 がやねうら王 820940e で読めるかは, 版の番号が合うことからの推測。実際に読ませて静的評価が rshogi と合うかは確かめていない (取ってこないため)。
- 見つからなかったもの: tanuki- Háo の学習データの出どころ, つようら王11 の教師, 振電3 と BLOSSOM のライセンス, 振電3 の配布先, DL 系の CPU での nps, やねうら王の作者の測り方の記事, AobaZero の開発者の HalfKA_hm2 768 版の公開。
