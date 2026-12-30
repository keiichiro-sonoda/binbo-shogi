# NNUE の入力の形 (HalfKP と HalfKA 系) の今: Web で確かめたこと (2026-11-20)

作者の問い: HalfKA と HalfKP のどちらが良いかは, 今も議論されているのか。
調べ役 (claude-opus-5-5, 推論 high) が 2026-11-20 00:50〜01:30 ごろに Web と GitHub (gh api で読むだけ) で確かめた。

印の決まり:
- 根拠の強さ: **一次** (本人のコミット・ブログ・アピール文書・公式の文書) / **二次** (まとめ記事, binbo の前の調べの書き写し) / **条件の記載なし** (本人の数字だが条件が書いていない) / **推測** (調べ役の読み)。
- 中身の種類: [実測] 数字と条件のある測定, [実践] 文書にある手順や作り, [意見] 本人の見解。
- 数字はどれも各チームの条件 (持ち時間, 自己対局か, データ, 学習器) で測ったもので, binbo の数字とそのまま比べない。

断り:
- 大会のアピール文書 3 本 (PDF) は, WebFetch が読めなかった代わりに道具が自動で一時の場所に写しを置いたので, それを読んだ。こちらから落としたものではない。
- 電竜戦の参加者の頁 (denryu-sen.jp) は 403 で読めなかった。第 7 回 (2026-11) の順位は見つからなかった。

## 1. 結論

- **将棋では, 上位はもう HalfKP から HalfKA 系へ移っている。いま割れているのは「HalfKA か HalfKP か」より, その先 (玉の左右反転 hm を使うか, 後ろの層を何で分けるか, 利きなどの入力を足すか, 玉を入力から外すか) の方**。
  - WCSC36 (2026-05) と第 5・6 回電竜戦で勝った氷彗は HalfKA (hm なし)。hm は「将棋では弱くなりそう」として使わず, 後で試して「ほんの少し弱い」。
  - tanuki- は 2026-01 に同じ幅で HalfKA_hm が HalfKP に +21.8 ± 10.1 と測り, 以後は HalfKA_hm の SFNNwoP1536 (後ろの層を進行度で 8 組) へ移った。
  - ラム将棋は Simple 512x2-8-64 で 5 つの入力を総当たりし, hm つきの HalfKA 2 つと HalfKP が「実質的に互角」(1 秒, 1 万局)。
  - 水匠11 は SFNNwithoutPSQT (HalfKAv2-1024_8_64)。奏乗は WCSC36 では HalfKP 512x2_8_64 のままで, 第 6 回電竜戦のあとに「halfkp 以外の有力な型を見つけた」と書く。
- **チェスでも「決着」ではない**。Stockfish は 2021 年に HalfKP → HalfKAv2 → HalfKAv2_hm と移ったが, その後も入力を替え続けている: 2025-11 に利き (Threat Inputs) を足し, 2026-07 にポーンの組, 2026-09 に PSQT を外し, **2026-10 に HalfKAv2_hm を K32Q2 (自玉 32 区分 × 相手のクイーンの有無) に置き換え**, 2026-11 に後ろの層を 192 組にした。HalfKP に戻る話はない。
- **「入力だけを替えた」比べは, 将棋で少なくとも 3 つ見つかった**が, 向きがそろっていない (+21.8 / 互角 / 少し弱い)。どれも 1 つの学習・1 つの持ち時間で, 幅・後ろの層・学習器の差し引きが残る。
- 個人の GPU 1 枚で移るときに一番重いのは入力の形そのものより, **学習器と設定を替えたときの落ち込み** (tanuki- でも学習器を替えた 960 億局面の学習が −95) と, LayerStack まで含めた学習の量 (1536 幅の 400 superbatch で 3080 Ti 30〜48 時間)。

## 2. 問い 1: Stockfish の移り方と時期

| 時期 | 変更 | 数字 (Fishtest) | 印 | 出典 |
|---|---|---|---|---|
| 2021-05-18 | HalfKP 256x2-32-32 → **HalfKAv2** 512x2-16-32, PSQT (駒の数で 8 組), 後ろの層を 8 組。学習器は nnue-pytorch, 約 640 億局面 | 10s+0.1 で +21.74 ± 3.4 (1 万局), 60s+0.6 で +5.85 ± 1.7 (2 万局), 8 スレッドの長い持ち時間は SPRT 通過のみ | [実測] 一次 | https://github.com/official-stockfish/Stockfish/pull/3474 (コミット e8d64af123) |
| 2021-07-27 作, 8 月上旬に入る | **HalfKAv2_hm** (視点ごとに玉が e〜h 筋に来るよう左右反転, 特徴変換が半分) + 1024x2 + 第 2 層 16→8 | STC 約 +2.8, LTC 約 +3.9 (勝敗数から調べ役が計算, 22,480 局 / 9,776 局) | [実測] 一次 (Elo は計算) | https://github.com/official-stockfish/Stockfish/commit/d61d38586e |
| 2025-11-12 | SFNNv10: HalfKAv2_hm に **Full Threat Inputs** (駒が駒に利いている組) を足す | STC 約 +2.0, LTC 約 +3.8, VVLTC 約 +7.0 (勝敗数から計算)。ARM の LTC は推定 13.9 ± 1.9 | [実測] 一次 | https://github.com/official-stockfish/Stockfish/commit/8e5392d79a36aba5b997cf6fb590937e3e624e80 |
| 2026-01-31 | Stockfish 18 公開。SF17 から「最大 +46」(版全体, 入力の分は分からない) | | [実測] 一次 (条件は Fishtest の頁) | https://stockfishchess.org/blog/2026/stockfish-18/ |
| 2026-07-20 | SFNNv16: **ポーンの組の特徴** (同じか隣の筋の 2 つのポーン) を足し, Threat のポーン同士を外す。速さ −3.5% | LTC 約 +1.2 (18.9 万局), VVLTC 約 +2.3 | [実測] 一次 | https://github.com/official-stockfish/Stockfish/commit/f4bcd40409 |
| 2026-09-05 | Stockfish 19 公開 (SFNNv16, SF18 から「最大 +44」) | | 一次 | https://stockfishchess.org/blog/2026/stockfish-19/ |
| 2026-09-30 | SFNNv17: **PSQT を外す** (学習が大きく速くなる) | 非劣性で通過 (LTC 約 +1.9) | [実測] 一次 | https://github.com/official-stockfish/Stockfish/commit/a17c0ce28d |
| 2026-10-13 | SFNNv18: **HalfKAv2_hm を K32Q2 に置き換え** (自玉の位置 32 区分 × 相手のクイーンの有無 2)。後ろの層を 8 → 32 組, 特徴変換の重みを int8 に | STC 約 +4.2, LTC 約 +3.6 (勝敗数から計算)。部品 1 つだけを足した 3 本はどれも非劣性に落ちた | [実測] 一次 | https://github.com/official-stockfish/Stockfish/commit/5c4cef0bfe |
| 2026-10-28 | SFNNv19: K32Q2 を K32H3 (大駒が無いときの第 3 の組) に広げる。Threat とポーンの組の反転を HalfKA の向きにそろえる | STC 約 +2.4, LTC 約 +2.7 | [実測] 一次 | https://github.com/official-stockfish/Stockfish/commit/ff7cee4244 |
| 2026-11-09 | SFNNv20: 後ろの層の選び方に 2 つの鍵を足して **192 組** (半分以上は実戦に出ないので学習前に刈る)。本人は Elo の得を見込まないと書く | STC 約 +2.8, LTC 約 +2.1 | [実測] 一次 | https://github.com/official-stockfish/Stockfish/commit/2664727908 |

- いまの master の `nnue_architecture.h` は, 入力 3 種 (`K32H3` の駒, `FullThreats`, `PP_3Wide` のポーンの組), L1 1024, 後ろの層 192 組, L2・L3 32 [実践] 一次 https://github.com/official-stockfish/Stockfish/blob/master/src/nnue/nnue_architecture.h (2026-11-20 に読んだ)。
- nnue-pytorch の文書 (一次, [意見]): HalfKAv2_hm は「左右対称を仮定する」。チェスでは成り立たないが, 強さの差は「hardly measurable」(ほとんど測れない)。2021 年 8 月上旬から使う。Threat は駒の入力の **足し** として働き, 単独では足りない。HalfKP は「simple, fast, and good enough」と書く。https://github.com/official-stockfish/nnue-pytorch/blob/master/docs/nnue.md
- **HalfKP → HalfKA だけの得の数字は見つからなかった**。2021-05 の +21.7 (短い持ち時間) / +5.9 (長い持ち時間) は, 入力・幅 2 倍・PSQT・後ろの層 8 組・新しい学習器を一度に入れた差。

## 3. 問い 2: 将棋の今

### 3.1 やねうら王

- 対応する入力の名前 (ビルド手順の wiki, 一次 [実践]): `halfkp`, `kp`, `halfkpe9`, `halfkpvm`, `halfka1`, `halfka2`, `halfkahm1`, `halfkahm2`, `ka1`, `ka2`。名前の決まりは `YANEURAOU_ENGINE_NNUE_<入力>_<幅>` と `YANEURAOU_ENGINE_SFNN_<入力>_<幅>_<後ろの層>_<組の分け方>`。https://github.com/yaneurao/YaneuraOu/wiki/やねうら王のビルド手順
  - `SFNN1536` = `SFNN_halfkahm2_1536_15_32_k3k3` (PSQT なしの Stockfish 型, 後ろの層 9 組) を 2026-01-31 から正式に扱う。組の分け方は k3k3 (両玉の段を 3 区分ずつ), k9k9〜k29k29, hand4〜hand1024, progress2〜32 (進行度) まで増えた (V9.70, 2026-07-31)。
  - halfka1 / halfka2 の違い: 2026-02-05 の更新で「両玉の位置を区別する」HalfKA を旧 Stockfish・nnue-pytorch に合わせ, 1 = v1 (玉を別々の駒として持つ), 2 = v2 (両玉を同じ面に合わせる) と名前を分けた。hm = 視点の玉が 6〜9 筋なら左右反転 (玉の位置 81 → 45)。https://github.com/yaneurao/YaneuraOu/wiki/やねうら王の更新履歴2026 , 次元は tatara の README と ラム将棋の記事 (HalfKP 125,388 / halfka-split 138,510 / halfka-merged 131,949 / hm-split 76,950 / hm-merged 73,305)。
  - 2026-05-25 に「A2 特徴」(玉を条件にしない駒だけの入力) を足した [実践] 一次 (同じ更新履歴)。BulletOu の対象にも `NNUE_KA2`, `SFNN_KA2` がある https://github.com/yaneurao/BulletOu
- 作者の見解 (一次 [意見]):
  - finny tables (2026-08) で玉が動いたときの全計算が安くなったので, 今までの最適な形が最適でなくなるかもしれない, 特徴変換を広げる方が良くなる余地, 遅くて捨てた形が戻る余地, と書く。玉を入力から外した NNUE KP は halfKP より R50〜100 弱い, とも。HalfKP と HalfKA を直接比べた記述は見つからなかった。https://yaneuraou.yaneu.com/2026/08/11/finny-tables-implemented-in-yaneuraou/
  - 2024-12 の記事では, 氷彗が「HalfKA 1536-15-64」で Stockfish の最新の形に合わせており, やねうら王はまだ対応していない, と書いていた。https://yaneuraou.yaneu.com/2024/12/09/about-hisui-the-5th-shogi-ai-denryusen-champion/
- **つようら王11 mini / micro** (2026-10-14 公開, MIT): 入力層は「実質的に駒の情報だけ」で, 入力層のパラメータを 1/81 にした (玉 × 駒をやめた)。大きさは 8.5MB / 4.5MB (水匠5 は 63MB)。水匠5 より R150〜200 上, 水匠11Plus には R150 届かない [条件の記載なし]。https://forest.watch.impress.co.jp/docs/news/2148597.html , https://yaneuraou.yaneu.com/2026/10/14/tsuyou-11-mini-micro-released-under-mit-license/
  - 形の名前 (A2 + 進行度の組か) は頁に書いていない。A2 だろうというのは [推測]。

### 3.2 水匠 (たややん)

- WCSC36 の追加のアピール文書 (2026-05-25) [実践] 一次: 評価関数は **SFNNwithoutPSQT, HalfKAv2-1024_8_64**「ある程度軽量なモデル」。教師は Ryfamate・DL 水匠・AobaZero の 3 つの平均。HalfKP の前の版との比べの数字はない。https://www.apply.computer-shogi.org/wcsc36/appeal/Suisho/appeal2.pdf
- 水匠5 (2021-11) は HalfKP 256x2-32-32 (やねうら王の配布の説明で「NNUE HalfKP, 水匠5 内蔵」) 二次 https://www.npmjs.com/package/@mizarjp/yaneuraou.halfkp
- 第 7 回電竜戦では「LayerStack の工夫」で水匠11Plus に +70 程度と書いている (第 7 回電竜戦のアピール文書, 参加者一覧 https://denryu-sen.jp/denryusen/dr7_prd/members.html から, 11/9 に読んだ)。

### 3.3 tanuki- (nodchip 氏)

- **Hao は HalfKP 256x2-32-32** (「tanuki-.halfkp_256x2-32-32.2023-05-08」と本人の記事の中の表記) 一次 https://nodchip.hatenablog.com/search?q=Hao+halfkp 。Li の形は見つからなかった。
- HalfKP の幅 (どれも自己対局, 300 秒 + 2 秒, 5,000 局) [実測] 一次:
  - 1024x2-8-96 が 512x2-8-96 に **+10.1 ± 9.6** (読みは約 35% 遅い, 2025-08-07) https://nodchip.hatenablog.com/entry/2025/08/07/000000 (頁には「有意」と「有意でない」の両方の語がある)
  - 1536x2-8-96 が 1024x2-8-96 に **−46.6 ± 9.7** (乱数の初期値から) / −79.8 (仕上げのあと)。損失は 1536 の方が小さい (2024-05-22) https://nodchip.hatenablog.com/entry/2024/05/22/000000
- **入力だけの比べ** [実測] 一次: halfka_hm_1024x2-8-96 が halfkp_1024x2-8-96 に **+21.80 ± 10.12** (95%)。8 秒 + 0.08 秒, 1 スレッド, SPRT 4,452 局。データは tanuki- が作った 10 億局面 × 8 組 (DL 水匠と AobaZero で蒸留), nnue-pytorch。検証の損失 0.05404 → 0.05266 (2026-01-18)。本人は「表現力が上がり損失が下がった分の得」と読む。https://nodchip.hatenablog.com/entry/2026/01/18/000000
  - 弱い所: 頁の設定の欄の features は「HalfKP」と書かれている。相手は「tanuki-.nnue-pytorch-2025-08-02.0」と書かれ, これが HalfKP 1024 の版だと読めるのは 2025-08-07 の記事と合わせたときだけ [推測]。学習器の設定が同じかは書いていない。
- 移った先 [実測] 一次: SFNNwoP1536 (HalfKA_hm) + 進行度で 8 組, 960 億局面で halfkp_1024x2-8-96 に **+20.56 ± 9.81** (8 秒 + 0.08 秒, 4,636 局, 2026-03-11)。データ量も違うので入力の分は分からない。https://nodchip.hatenablog.com/entry/2026/03/11/000000
  - 組の分け方: 進行度で 8 組が玉の位置の組に +30.72 ± 12.10 (2026-02-04) https://nodchip.hatenablog.com/entry/2026/02/04/000000
  - 移る途中のつまずき: 最初の SFNNwoP1536 は −1199.83 (312 戦全敗, 不具合か形か損失か最適化か分からず, 2025-12-24) https://nodchip.hatenablog.com/entry/2025/12/24/000000 。直したあとも −11.81 ± 9.55 (2026-01-21) https://nodchip.hatenablog.com/entry/2026/01/21/000000 。2048 幅は −57.02 ± 20.02 (2026-04-13) https://nodchip.hatenablog.com/entry/2026/04/13/000000
- 2026-11 は tatara に移って幅を比べている: 1024-8-32 を基準に 1536-8-32 は −7.3〜+8.6 (どれも 0 をまたぐ), 2048 以上は全部負け (4 つの持ち時間 × 4,096 局)。入力の形は頁に書いていない (2026-11-15) https://nodchip.hatenablog.com/entry/20261115-182048-150c526f-ec62-4089-a078-efc1f4d54f22
- nodchip 氏の学習器の枝の名前 (GitHub の nodchip/nnue-pytorch) も, 2025-12-30 `halfka_hm_1024x2-8-96` → 2026-01 以降 `sfnnwop-1536` → 2026-07-24 `SFNN_halfka2_768_7_32_p.progress` と移っている [実践] 一次 (gh api で枝の一覧を読んだ)。

### 3.4 氷彗 (WCSC36 優勝, 第 5・6 回電竜戦優勝)

- 2024-12-06 (第 5 回電竜戦の感想戦) [実践・意見] 一次: **HalfKA 1536-15-64**, 後ろの層を玉の段で 4 組 (入玉を分けたい)。v2 は「強さにほぼ影響がない」と考え実装が面倒なので見送り, **hm は「将棋では弱くなる可能性が高い」** ので使わない。1 回の学習は A100 1 枚で約 2 週間。https://saihyou.hatenadiary.jp/entry/2024/12/06/232603
- 2025-12-10 (第 6 回) 一次: L1 を 2304 まで広げ, それより上は弱くなった。halfka_v2_hm は大きすぎるネットを小さくする手として試したい。学習は約 1 か月かかり律速。https://saihyou.hatenadiary.jp/entry/2025/12/10/200520
- 2026-05-21 (WCSC36) 一次: **HalfKAv2_hm を試し, 「ほんの少し弱くなる程度」**。L1 を広げる余地があるので諦めてはいない。利きを入れた新しい特徴はまだ良くない。特徴を更新しないと NNUE は頭打ちになる, という見方 [意見]。https://saihyou.hatenadiary.jp/entry/2026/05/21/002515
- アピール文書 (2026-04-07): 新しい特徴量をいくつか試したが採用を見送った。学習器は nnue-pytorch。https://www.apply.computer-shogi.org/wcsc36/appeal/hisui/hisui_appeal_v3.pdf

### 3.5 ほかのチーム

- ラム将棋 (2026-07-14 の記事) [実測] 一次: Simple 512x2-8-64, 60 superbatch (約 240 億局面), 1 秒読み, 1 スレッド, 総当たり 1 万局の勝率: halfka-hm-split 51.8% / halfka-hm-merged 51.1% / **halfkp 50.8%** / halfka-merged 48.0% / halfka-split 45.1%。本人は上位 3 つを「実質的に互角です。」と書く。hm つきが hm なしより上。短い学習なので収束後と同じとは限らない, とも。Elo と誤差の幅は書いていない。https://note.com/ramu_shogi_dev/n/n44fa570ac214
  - 大会の形は HalfKA_hm の LayerStack (進行度で 8 組)。Threat は表現力は上がったが遅すぎて見送り (第 7 回電竜戦のアピール文書, 参加者一覧 https://denryu-sen.jp/denryusen/dr7_prd/members.html から, 11/9 に読んだ)。
  - NNUE Lab の学習の損失だけの比べ (512x2-8-64): halfka-hm-merged 0.03105, halfkp 0.03151 (強さではない。公開の NNUE Lab https://nnue-lab.sh11235.com/t/sh11235, 11/9 に読んだ)。
- 奏乗 (WCSC36 のアピール文書, 日付は頁にない) [実測] 一次: HalfKP の幅 512 / 1024 / 1536 (8_64) は水匠 10 に −173.7 / −167.5 / −167.5 で「512x2_8_64 以上に広げてもほぼ伸びない」。第 6 回電竜戦以降, bullet-shogi に移って約 3 倍速くなり, 「halfkp 型以外も模索し有力な型を発見」(形の名前と数字はない)。https://www.apply.computer-shogi.org/wcsc36/appeal/sojo/sojo_WCSC36_appeal.pdf
- 第 7 回電竜戦のアピール文書 (参加者一覧 https://denryu-sen.jp/denryusen/dr7_prd/members.html から, 11/9 に読んだ): こだぬきⅡ は HalfKA_hm 768x2・8 組 (tatara), 水匠は LayerStack, ラム将棋は HalfKA_hm + 進行度 8 組, yuon_teppen は HalfKP 256x2-32-32, Kisou Engine は Threat 入力, Cyfamate は「脅威層」。

### 3.6 HalfKP 対 HalfKA(_hm) を同じ条件で比べた数字 (まとめ)

| 誰 | 形 | 結果 | 条件 | 出典 |
|---|---|---|---|---|
| tanuki- | halfka_hm 対 halfkp, どちらも 1024x2-8-96 | **+21.80 ± 10.12** | 自己対局 8s+0.08, 4,452 局, 80 億局面, nnue-pytorch | 2026-01-18 の記事 (一次) |
| ラム将棋 | hm-split / hm-merged / halfkp / merged / split, 512x2-8-64 | 51.8 / 51.1 / 50.8 / 48.0 / 45.1% (互角) | 総当たり 1 万局, 1 秒, 240 億局面, tatara | 2026-07-14 の記事 (一次) |
| 氷彗 | HalfKAv2_hm 対 HalfKA (HalfKP ではない) | 「ほんの少し弱い」(数字なし) | 書いていない | 2026-05-21 の記事 (一次) |
| Stockfish (チェス) | HalfKAv2_hm 対 HalfKAv2 | 「ほとんど測れない」 | 書いていない | nnue-pytorch の文書 (一次) |
| binbo (fd8 の頃) | HalfKA 対 HalfKP, 800 万局面 | 混ざる (CI なし) | 各 36 局 | `docs/PROJECT_MAP.md` A05 (自分の記録) |

## 4. 問い 3: 学習器と hm の意味

- **tatara** (ラム将棋, MIT, 2026-11-19 にも更新) [実践] 一次: `halfkp`, `halfka-split`, `halfka-merged`, `halfka-hm-split`, `halfka-hm-merged` (既定, Stockfish の HalfKAv2_hm と同じ作り)。Simple と LayerStack (進行度 1〜32 組, kingrank9)。EffectBucket (利きの区分を掛ける), Threat (幅を削れる), PSQT。やねうら王の形式へは LayerStack だけ変換できる。https://github.com/SH11235/tatara , https://github.com/SH11235/tatara/blob/main/docs/partial-threat-width.md
- **BulletOu** (やねうら王の作者, MIT, bullet-shogi の派生) [実践] 一次: KPPT, KPP_KKPT, NNUE_HALFKP, NNUE_KP, NNUE_KA2, NNUE_HALFKPE9, NNUE_HALFKPVM, SFNN_HALFKA1HM, SFNN_HALFKA2HM, SFNN_HALFKA2, SFNN_KA2。組は k3k3〜k29k29, hand64〜1024。CPU だけの学習はできない。https://github.com/yaneurao/BulletOu
- **bullet-shogi** (SH11235, 2026-10 更新) と **nnue-pytorch の将棋向け** (nodchip/nnue-pytorch の shogi.* 枝。halfkp の幅違い, halfkp_hm, halfkp_mobility, halfka_hm_1024, sfnnwop-1536/2048, SFNN_halfka2_768) [実践] 一次 (gh api で読んだ)。
- **hm の意味**: 視点ごとに, 自玉が盤の右半分 (将棋では 6〜9 筋) にいたら盤全体を左右に反転して, 玉が常に片側に来るようにする。玉の位置が 81 → 45 になり, 特徴変換の重みがほぼ半分になる。代わりに「左右反転した局面は同じ評価」と仮定する。将棋の初期配置は飛車と角が左右で違うので, その仮定がどれだけ害になるかが争点 (氷彗は害を見込む, ラム将棋の 512 幅では害が見えない) [推測を含む]。
- **データの量**: HalfKA_hm に要る量を書いた文書は見つからなかった。手がかり:
  - 重みの行は HalfKA_hm2 (73,305) の方が HalfKP (125,388) より少ない。1 局面で効く特徴は 38 → 40 前後 [実践] 一次 (ラム将棋の記事, tatara)。行の数だけで見れば, HalfKP より多くのデータが要るとは言えない [推測]。
  - 比べに使われた量: tanuki- は 80 億, ラム将棋は約 240 億, Stockfish の 2021 年は約 640 億 (チェス)。
- 注意 (一次の記述から):
  - Factorizer は「同じ組の中だけ」で畳む。v2 (両玉を同じ面) で Factorizer を使うときは玉の位置の取り違えに注意 (nnue-pytorch の文書)。
  - やねうら王では 2026-02-05 まで HalfKA が両玉を区別しておらず, hm の版とハッシュが重なっていた (#318, #319)。学習器と読み込み側で v1/v2・hm の定義が合っているかを確かめる必要がある。
  - tatara の書き出しは独自の形式で, やねうら王へは LayerStack だけ変換できる (Simple の HalfKA_hm はそのままでは読めない)。

## 5. 問い 4: 利きなどの新しい入力

- Stockfish: Threat Inputs (2025-11) は短い持ち時間で約 +2, 長いほど大きく約 +7 (勝敗数から計算)。ポーンの組 (2026-07) は約 +1〜2。K32Q2 (2026-10) は「相手のクイーンの有無」という局面の大きな区分を入力の玉の区分に掛けた形で約 +4 (§2 の表, 一次)。
- 氷彗 (2026-11-18 の記事) [実測] 一次: 基準は HalfKA。
  - PE9 (各駒に「自分の利きの数 × 相手の利きの数」(0・1・2 以上) の 9 状態を掛ける) を **+6.0 Elo で採用** (最初の SPRT は −2.7 ± 5.8)。持ち時間と局数は頁に書いていない。
  - 技巧型の 81 マスの利き (Control81Lite) は読みの速さが約 1/3 で, 精度で取り返せない。Threat を簡単にした ThreatLite (588 次元, 毎手作り直し) は速さ約 2/3 で精度はほぼ上がらない。攻め駒 × 守り駒 × 向き (TP) は精度が PE9 と同じで速さ 0.77 倍。玉の周り 3x3 の利き (KE9) は効果 0 (HalfKA の線形和で足りている)。PE9 を手番で分けると −12.6。
  - 本人の見方 [意見]: 特徴を足す工夫は速さの税とのせめぎ合いで, 得を見つけるのは難しい。損失や一致率などの指標は Elo を当てず (8 候補で負の相関), 0.2 秒の対局は 1 秒で +15.7 の差を見落とした。LayerStack は将棋では効きが小さいと思うが少しずつ試している。
  - https://saihyou.hatenadiary.jp/entry/2026/11/18/001418
- tanuki-: HalfKP + Mobility は −47 (損失は良くなった)。HalfKP_vm (筋の反転) は 2021 年に乱数の初期値の HalfKP に +67.5 ± 9.8 (900 秒 + 5 秒, 5,000 局, SGD・Factorizer なし) [実測] 一次 https://nodchip.hatenablog.com/entry/2021/11/14/000000 (Mobility は binbo の 10/12 の調べの書き写し, 二次 `docs/research_survey_2026-10-12.md` §3.5)。
- やねうら王には前から HalfKPE9 (利き) がある。速さが約 2/3 (二次, 同じ 10/12 の調べ)。
- ラム将棋: Threat は遅さが勝って見送り (二次, §3.5)。

## 6. 問い 5: 個人が GPU 1 枚で移るときの難しさ

- **直接「RTX 4060 Ti 級 1 枚で HalfKP から HalfKA_hm へ移った」記事は見つからなかった。**
- 近いもの [実測・実践] 一次:
  - ラム将棋 (RTX 3080 Ti 1 枚): LayerStacks 1536x16x32 を 400 superbatch (約 1,600 億局面ぶん) で FP32 48 時間, 精度を落とす設定で 30 時間。精度を落とした方が −8.34 ± 6.16 nElo だが候補の選別には使える。寝る前に流して朝に見る回し方を勧める。https://note.com/ramu_shogi_dev/n/n44fa570ac214
  - 氷彗 (A100 1 枚): 1 回の学習が 2 週間 (2024) → 1 か月 (2025)。nnue-pytorch の GPU 使用率が約 30% だったのを直して学習時間を約 1/3 にした (2026-05)。
  - tanuki- (GPU は書いていない): 形を移る途中で −1200 (不具合), 学習器を bullet-shogi に替えた 960 億局面の学習が前の版に −95.01 ± 25.70 (2026-05-24)。原因は設定か実装の差で, 切り分けのための基準の学習を組み直した。https://nodchip.hatenablog.com/entry/2026/05/24/000000
  - 奏乗: nnue-pytorch → bullet-shogi で約 3 倍速。
- [推測] RTX 4060 Ti は 3080 Ti よりメモリの帯域がかなり狭い (公称値は本調査では一次資料を開いていない)。疎な特徴変換の学習は帯域に縛られやすいので, 上の時間は 4060 Ti では数倍に延びる見込み。

## 7. 教訓 (根拠の強い順)

1. **チェスでは HalfKP に戻る話はなく, 入力の設計は 2026 年も毎月のように変わっている** (Stockfish のコミット, 一次。各 +2〜+4 の小さな得を積む)。「HalfKA に移って決着」は 2021〜2025 年の話。
2. **将棋の上位の NNUE はほぼ HalfKA 系 + 後ろの層の組分け** (氷彗, 水匠11, tanuki-, ラム将棋, こだぬきⅡ。一次と二次)。HalfKP のまま大会に出ている上位は見つからなかった (奏乗も移行中)。
3. **入力だけの差は小さく, 向きもそろわない** (+21.8 / 互角 / 少し弱い)。大きな得は入力と一緒に入れた組分け (+30.7) やデータ・蒸留の側から出ている。
4. **hm を使うかは割れている** (氷彗は使わない, tanuki- とラム将棋は使う)。
5. 形を移るときの落とし穴は, 学習器・設定・定義の食い違い (tanuki- の −1200 と −95, やねうら王の HalfKA の定義直し)。
6. 利きの入力は将棋では速さの税が重く, 氷彗の PE9 (+6) くらいしか採用の例が見つからなかった。

## 8. binbo に当てはまること

- 作者の問いへの答え: **「HalfKA か HalfKP か」は将棋でもほぼ HalfKA 系に寄っている。ただし入力だけの得は +0〜+20 くらいで, 同じ条件の比べでも結果が割れる**。議論が続いているのは hm・組分け・利き・玉を入力から外すこと (つようら王11 mini) の方。
- binbo の HalfKP 512x2-8-96 は tanuki- が 2024〜2025 年に基準にしていた形と同じ。tanuki- の数字では 1024 幅に +10 (300 秒), HalfKA_hm に替えて +22 (1024 幅, 8 秒)。足し算はできない。
- 移るなら, 入力だけを替えるより「HalfKA_hm + 進行度の組分け」を一度に入れる方が, 上位のやり方と tanuki- の数字 (組分け +30.7) に近い。ただし binbo は tatara で同じデータ・同じ形の土台を学習して −173 / −130 だった (Task 265・266)。**先に学習器と設定の差を切り分けないと, 入力の差が測れない** (tanuki- の −95 と同じ形)。
- binbo の HalfKP_vm (筋の反転) は −33.7 だった (Task 132)。hm も同じ「左右反転」の仮定なので, HalfKA に移るときは hm あり / なしを分けて考える根拠になる (氷彗の見方と合う)。tanuki- の 2021 年の vm +67.5 とは向きが逆。
- 判定について: 氷彗の「損失の改善は Elo を当てない」「短い持ち時間は差を見落とす」は binbo の深い読みでの判定の決まり (`docs/evaluation_protocol.md`) と合う。入力の比べを損失だけで決めない。
- やねうら王で指すなら, `NNUE_halfkahm2_512x2_8_96` のような Simple の形はやねうら王が読めるが, tatara の Simple の HalfKA_hm は変換できない。LayerStack (SFNN) ならやねうら王へ変換できる。

## 9. 資料の食い違いと証拠の弱い所

- hm の向き: 氷彗「将棋では弱くなりそう → 試して少し弱い」(数字なし) 対 ラム将棋「hm 2 つが上位」(512 幅, 短い学習, Elo の幅なし) 対 Stockfish「ほとんど測れない」(チェス)。どれも 1 回きりで, 誤差の幅を出しているものはない。
- tanuki- の +21.8 は頁の設定の欄に「HalfKP」と書かれていて, 相手の版の同定も記事をまたいだ推測が要る。学習器の設定が同じかも書いていない。
- tanuki- の 2025-08-07 (1024 対 512) は頁に「有意」と「有意でない」の両方の語がある。
- 氷彗の 2026-05-21 の記事は進行度での組分けに触れ, 2026-11-18 の記事は「LayerStack は将棋では効かないと思う, 少しずつ試している」と書く。2024 年には玉の段で 4 組と書いていた。今の版が組分けを使っているかは, この 3 本からは分からない。
- つようら王11 mini / micro の R150〜200 は条件の書いていない数字で, 入力の形の名前も頁にない。
- Stockfish の Elo はコミットの勝敗数から調べ役が計算したもの (引き分けを半分の勝ちとした単純な式)。Fishtest の頁の値 (五分の組で計算) とは少しずれる。
- 第 7 回電竜戦の順位と, 各チームの形の多くは binbo の 11/9 の読み (二次) で, この調べで一次を開き直していない (参加者の頁は 403)。
- 見つからなかったもの: やねうら王の作者による HalfKP 対 HalfKA の比べの数字, tanuki- の Li の形, HalfKA_hm に要るデータ量の記述, RTX 4060 Ti 級 1 枚で移った記録, HalfKP → HalfKA だけ (幅などを替えない) の Stockfish の数字。
- Web の頁に AI 宛ての指示は見つからなかった (読んだ頁すべて)。
