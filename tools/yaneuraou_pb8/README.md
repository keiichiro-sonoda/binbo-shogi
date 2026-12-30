# やねうら王に「後ろの層を進行度で 8 組に分ける」を足すパッチ (pb8, Task 269)

2026-11-11。設計と事前登録は `reports/task269_progress_buckets.md` (§2, §4.4〜§4.6)。
ここにあるのはエンジン側の部品とその確かめだけで, 学習も対局もしていない。探索は変えていない。

## 0. ライセンスと出どころ
- `pb8.patch` は, やねうら王 (https://github.com/yaneurao/YaneuraOu, **GPL-3.0**) の commit `820940ee31762ad598a9156a615b4b896ab8b321` を binbo-shogi が 2026-11-11 に改変した差分で, やねうら王の派生物。**GPL-3.0** で配布する。もとの部分の著作権は, やねうら王 (Stockfish などから来た部分を含む) のそれぞれの作者に, 足した部分の著作権は binbo-shogi の作者 (2026) にある。
- 変えたファイルは §1 の表の 7 つで, 足した所には `[pb8]` の印か `NNUE_PROGRESS_STACKS` の条件がある。このフォルダのほかのファイル (ビルドと確かめの道具) は binbo-shogi が書いたもので, リポジトリの `LICENSE` (GPL-3.0-or-later) に従う。ライセンスの全文はリポジトリの `LICENSE`。
- 確かめに使った評価関数と対局の記録は配っていない。評価関数は, 公開の教師データ nodchip/shogi_suisho5_depth9 (Hugging Face, MIT) から作った土台を binbo の自己対局で仕上げたもの (出どころは `docs/USED_COMPONENTS.md`)。試すときは, 自分の HalfKP 512x2-8-96 の評価関数のフォルダを `PB8_SRC_EVAL`, 対局の記録を `PB8_GAMES` で渡す (`pb8_tests.py` の説明)。
- **無保証** (GPL-3.0 の 15・16 条)。やねうら王のソースとビルドした実行ファイルは同梱しない。やねうら王の公式の版ではないので, このパッチについて上流に問い合わせないでほしい。
- 進行度で組を分ける考え方は nodchip の記事 (https://nodchip.hatenablog.com/entry/2026/02/04/000000), 係数の形は公開の学習器 tatara (https://github.com/SH11235/tatara, MIT) による。エンジンのコードは binbo-shogi が書いた。

## 1. 何を足したか
- 相手: やねうら王 820940e (`~/binbo-shogi-data/engines/yaneuraou`, **手を入れていない**)。
- 入力層 (HalfKP 512x2) は 1 つのまま, 後ろの層 (1024→8, 8→96, 96→1) を 8 組持つ。評価のたびに, 局面から整数の和 z を出して 1 組を選ぶ。
- **印 (マクロ) `NNUE_PROGRESS_STACKS=8` を付けたビルドだけ**が変わる。ビルドの名前 (edition) は今の 512 と同じ `YANEURAOU_ENGINE_NNUE_halfkp_512x2_8_96` で, make に `EXTRA_CPPFLAGS=-DNNUE_PROGRESS_STACKS=8` を足す。Makefile と形の生成スクリプトは変えていない。印を付けないビルドは, 今ある `wide-avx2` とビルド ID と日付の 25 バイトだけが違う (§4 の T-a)。

| ファイル (`pb8.patch`, 7 つ, +415 行) | 変更 |
|---|---|
| `source/eval/nnue/nnue_progress.h` (新しい) | 決まりの説明, 係数の表の型, 和と組の番号を出す小さな関数 |
| `source/eval/nnue/evaluate_nnue.h` | 組の数 `kLayerStacks` を 8 に (印のあるときだけ) |
| `source/eval/nnue/evaluate_nnue.cpp` | `progress.bin` の読み込みと検査, 評価で組を選ぶ, `pb8` コマンドの中身 |
| `source/eval/nnue/nnue_accumulator.h` | 差分計算の入れ物に, z を視点ごとに持つ欄 (int64 × 2) |
| `source/eval/nnue/nnue_feature_transformer.h` | 入力層の全計算・差分計算と同じ番号の列で z も更新する |
| `source/usi.cpp` | 確かめ用のコマンド `pb8` |
| `source/config.h` | 印の説明 (コメントだけ) |

### 決まり (学習器 `trainer/progress.py` と同じ)
- `progress.bin` (little endian, 評価関数のフォルダに `nn.bin` と並べる): `"BPRG"`, version u32 = 1, 組の数 u32, 係数の数 u32 (= 125,388), 境目 int32 × 7, 係数 int32 × 125,388。
- z = 先手の向きと後手の向きの HalfKP の番号 (入力層が使う番号そのもの) について係数を足したもの (int64 で足す)。組 = 「z ≥ 境目」である境目の数 (0〜7)。境目は等分とは限らず, ファイルに書いてある昇順の 7 個をそのまま使う。
- `nn.bin`: 今と同じ頭 (version, hash, 構造の文字列) + 入力層 + 後ろの層のブロック × 8。
- 読み込みの検査: magic, version, 組の数 = 8, 係数の数, ファイルの大きさ (501,596 バイト), 境目が昇順 (同じ値も不可)。1 つでも外れたら理由を出して, `nn.bin` が壊れているときと同じ道 (`Error! : failed to read …` → 終了コード 1) で止まる。黙って 1 組で動くことはない。

### z の計算は差分更新 (納めたビルド)
- 初めは評価のたびに全部の駒 (38 × 2) について数え直す単純な形にした。測ると NPS が 4.4% 落ちた (下の T-d: 0.956) ので, 決めてあったとおり差分更新を足した。
- 差分更新: z を視点ごとに差分計算の入れ物 (Accumulator) に持ち, 入力層の差分計算がもう作っている「消えた番号・増えた番号」の列で足し引きする。玉が動いた視点は入力層と同じく数え直す。「入れ物が計算済みなら z も計算済み」という今ある 1 つの印で管理するので, 局面を進める・戻すコード (`position.cpp`) と探索には手を入れていない。
- **納めた `wide-avx2-pb8` は差分更新の版** (NPS の比 0.98)。単純な版は `-DNNUE_PROGRESS_STACKS_SIMPLE` を足すと (`wide-avx2-pb8-simple`), 差分更新を評価のたびに単純な版と比べる確認用は `-DNNUE_PROGRESS_STACKS_VERIFY` を足すと (`wide-avx2-pb8-verify`) ビルドできる。

### 確かめ用のコマンド `pb8`
`isready` のあと, 今の局面について 1 行出す。`z` は評価に使う値 (入れ物の和), `z_scratch` は数え直した値。
```
position sfen <…>
pb8
→ pb8 z=-12345 stack=3 z_scratch=-12345
```
評価値は元からある `e` コマンド (`eval = <値>`) で見る。

## 2. ビルド
```
git clone https://github.com/yaneurao/YaneuraOu <やねうら王の置き場>
PB8_UPSTREAM=<やねうら王の置き場> PB8_OUT=<出力先> tools/yaneuraou_pb8/build.sh
```
ほかに `PB8_JOBS` (既定 8) と `PB8_BUILD_CPUS` (既定の番号は測った機械のもの) を変えられる。もう一度流すと, 出力先の `src/` は作り直される (手で入れた変更は消える)。このスクリプトが作ったのでない `src/` があれば止まる。

下は手元での既定の動き。
820940e の新しい作業ツリーを `~/binbo-shogi-data/engines/yaneuraou_pb8_build/src` に作り, `pb8.patch` を当てて, AVX2・g++ 13.3.0 で 4 つビルドする (`taskset -c 4-11,16-27 nice -n 10`, `-j8`, 合わせて約 2 分)。出力は `~/binbo-shogi-data/engines/yaneuraou_pb8_build/`:

| バイナリ | make に足すもの | 役 |
|---|---|---|
| `wide-avx2-patched-base` | (なし) | パッチを当てても印がなければ変わらないことの確かめ |
| `wide-avx2-pb8` | `EXTRA_CPPFLAGS=-DNNUE_PROGRESS_STACKS=8` | 使う版 |
| `wide-avx2-pb8-simple` | 上 + `-DNNUE_PROGRESS_STACKS_SIMPLE` | z を毎回数え直す版 (比べるため) |
| `wide-avx2-pb8-verify` | 上 + `-DNNUE_PROGRESS_STACKS_VERIFY` | 差分更新を毎回確かめる版 (遅い) |

コマンド, コンパイラ, バイナリの sha256, パッチの sha256 は同じフォルダの `BUILD_INFO.txt`。作業ツリーに当てたあとの差分がパッチ (頭の説明を除く) と同じ sha256 であることもそこに書く。

## 3. 8 組の nn.bin を作る
```
python3 tools/yaneuraou_pb8/stack_nn.py <1 組の nn.bin> <出力 nn.bin> --stacks 8
python3 tools/yaneuraou_pb8/stack_nn.py --info <nn.bin>
```
後ろの層のブロック (11,784 バイト) をそのまま 8 回並べる (重みは変えない)。`--bias-shift K:DELTA` は確かめ用で, 組 K の出力層の bias に DELTA を足す (FV_SCALE 16 なら 16 が評価値 1)。ファイルの並びは `trainer/yane_nnue.py` の読み方と突き合わせてある (後ろの層のブロックがバイト単位で一致)。学習器の書き出し (BNNQ → nn.bin) は別の部品で, ここにはない。

## 4. 確かめ (2026-11-11, 納めたバイナリで)
```
tools/yaneuraou_pb8/build.sh
PB8_TRAINER_ROOT=<trainer/progress.py のあるリポジトリの根> tools/yaneuraou_pb8/run_tests.sh
```
評価関数は `task260_fin_c64x2-lrdecay` の `nn.bin` の写し (元は変えていない)。エンジンは 1 スレッド, 置換表 256MB, 定跡なし, FV_SCALE 16 (T-c の一部だけ 1)。`progress.bin` は 4 通り: 乱数 A (係数 ±3 万, 8 組に散る), 乱数 B (係数 ±2^24, 和が 3 億まで), 係数 0 (いつも同じ組), 学習した本物 (`work/task269/progress.bin` の写し, sha256 `450861ed…153ea81a`, 境目 −62510, −22738, 12858, 45782, 72826, 92749, 110093)。乱数は `trainer.progress.save` で書いた (seed 269001, 269002)。手本はこのリポジトリの `trainer/progress.py` (sha256 `d4a6b3f9…a8298e4d`)。

| 確かめ | 結果 |
|---|---|
| **T-a 探索が変わらない** | 台帳 `docs/floodgate_regret_ledger.tsv` の 160 局面, `go nodes 200000`。無改変の `wide-avx2` + 元の nn.bin と比べて, **bestmove・評価値・ノード数・途中の読み筋の列がすべて 160/160 一致** (合計 32,023,136 ノード): `wide-avx2-patched-base`, `wide-avx2-pb8` (同じ 8 組 × 乱数 A / 乱数 B / 本物), `wide-avx2-pb8-simple`。`wide-avx2-patched-base` は `wide-avx2` とバイナリも 25 バイト (ビルド ID 20 + 日付 5) しか違わない |
| **T-b 組の番号** | エンジンの `pb8` と `trainer.progress.z_from_board` / `bucket_of` を比べて **食い違い 0 / 122,661** (z も組も。乱数 A・乱数 B・本物のそれぞれ 40,887)。内訳は下の表 |
| **T-c 選んだ組が使われる** | 6,160 局面のうち評価値が上限に近くない 3,931 局面 (組ごとに 286〜1,286)。組 3 だけ bias +4000: 組 3 の 330 局面は全部が予想どおりに変わり, ほかの 3,601 局面は 1 つも変わらない。8 組に別々の量 (±1600〜±12800): 3,931 局面すべてが「その局面の組の量」だけ変わる。FV_SCALE 1 と 16 の両方で予想と完全に一致 |
| **T-d 速さ** | 無改変に対する NPS の比 (P コア 1 つ, 1 スレッド): **`wide-avx2-pb8` は 0.981 (本物の progress.bin), 0.982 (いつも同じ組), 0.979 (乱数 A)**。単純な版は 0.956, `patched-base` は 0.9995。詳しくは下 |
| **T-e 読み込みを拒む** | 15 通り。正しいファイル 2 つ (乱数 A, 本物) は `readyok`。`progress.bin` がない・空・magic 違い・version 2・4 組用・係数の数違い・4 バイト短い・4 バイト長い・頭だけ・境目が昇順でない, の 10 通りと, nn.bin が 1 組のまま, の 1 通りは, どれも `readyok` を返さず終了コード 1。逆向きに, 無改変のビルドと `patched-base` は 8 組の nn.bin を読まない (`FileCloseError`) |
| **T-f 探索の中の差分更新** (足した確かめ) | `wide-avx2-pb8-verify` で台帳の 160 局面を 20 万ノードずつ。評価のたびに差分更新の z と数え直しの z を比べて, **食い違い 0 / 24,902,762 回** (乱数 A, 乱数 B, 本物のそれぞれで)。探索の結果も無改変と同じ |

### T-b の内訳
局面は `work/task269/games/` の 2,000 局から seed 269 で選んだ 300 局。

| 局面の集まり | 数 | 乱数 A の組の分布 (組 0〜7) | 本物の組の分布 |
|---|---|---|---|
| 自己対局の局面を sfen で置く (重複なし) | 32,854 | 10125, 4726, 3280, 2757, 2455, 2563, 2878, 4070 | 4966, 5313, 4977, 4777, 4318, 3205, 2845, 2453 |
| 同じ対局のうち 60 局を, 初手から指し手で進めて置く | 7,865 | 2890, 1040, 723, 596, 520, 561, 706, 829 | 2019, 1066, 1032, 963, 949, 733, 636, 467 |
| floodgate の反省局面 (台帳) | 160 | 40, 23, 21, 9, 15, 8, 21, 23 | 12, 35, 53, 35, 20, 3, 2, 0 |
| 駒落ちなど (8 局面。うち 6 つは駒が 40 枚ない) | 8 | 4, 2, 0, 0, 1, 1, 0, 0 | 5, 0, 1, 1, 0, 0, 0, 1 |

乱数 B (係数 ±2^24) でも同じ 40,887 局面で食い違い 0 (z の範囲 −3.4 億〜+3.1 億。ほとんどが組 0 か 7)。

### T-d の詳しい数字
台帳から等間隔に取った 10 局面を `go nodes 1000000` (合計 10,003,211 ノード, どの腕も同じノード数)。全部の腕を同じ CPU 1 つ (CPU 6) に置き, 1 局面ごとに腕を替えて交互に測る。8 回繰り返し, 繰り返しのたびにエンジンを起こし直す。数字は「繰り返しごとの NPS の比」の中央値 (最小〜最大)。無改変の NPS は約 135 万。

| 腕 | progress.bin | NPS の比 (無改変 = 1) |
|---|---|---|
| `wide-avx2-pb8` (納めた版) | 本物 | **0.9812** (0.9781〜0.9856) |
| `wide-avx2-pb8` | 係数 0 (いつも同じ組) | 0.9821 (0.9798〜0.9855) |
| `wide-avx2-pb8` | 乱数 A (局面ごとにばらばらの組) | 0.9785 (0.9772〜0.9810) |
| `wide-avx2-pb8-simple` | 乱数 A | 0.9556 (0.9520〜0.9586) |
| `wide-avx2-patched-base` | (元の nn.bin) | 0.9995 (0.9984〜1.0038) |

同じ測り方を E コア 1 つ (CPU 26, 4 回, 無改変の NPS は約 75 万) でも流した (`results/td_ecore.*`): 納めた版は 本物 0.9839, 係数 0 で 0.9846, 乱数 A で 0.9832。単純な版 0.9599, `patched-base` 1.0008。

- 事前登録の門 G5 (比が 0.97 以上なら同じノード数で判定) は, 手元の P コアでは通る (0.98)。
- 測り方について: 初めは腕ごとにまとめて 20 局面を流す形 (腕の単位で交互に 3〜5 回) にしたが, ほかの仕事が同じ CPU の集まりで動いていて, 中身が同じ 2 つのバイナリ (`wide-avx2` と `patched-base`) の比が 0.93〜1.34 にぶれて使えなかった (`results/td_run1_armlevel.*`)。局面ごとに交互にすると ±0.3% に収まった。さらに, エンジンを起こしたまま繰り返すと, 同じ中身の 2 つの比が 5 回とも 1.010 前後にそろってずれる回があった (`results/td_run3_same_processes.*`。起こしたプロセスごとの差) ので, 繰り返しのたびに起こし直す形にした。
- 残りの 2% の中身 (参考, 作業中の測定で, 納めたバイナリの数字ではない): 8 組を持つだけ (z を出さない) なら比は 1.003〜1.007 で差がない。差分更新の足し引きを入れると 0.98。足し引きを入力層の更新より前に置くと 0.967, 視点ごとのループの中に置くと 0.976, あとにまとめて置くと 0.982 だったので, あとにまとめる形にした。係数の表 (500KB) の読み込みを小さな表に替えると 0.991 だった (表のキャッシュ外れが約 1%)。

### T-e で出る文の例
```
info string Error! : progress.bin : file not found
Error! : failed to read progress.bin : FileNotFound
info string Error! : progress.bin : n_stacks 4, this binary needs 8
Error! : failed to read progress.bin : FileMissMatch
info string Error! : progress.bin : thresholds are not ascending at index 2
Error! : failed to read progress.bin : FileMissMatch
```
(`FileMissMatch` はやねうら王の元の綴り。)

## 5. 作りながら決めたこと
1. **駒が 40 枚そろっていない局面** (駒落ちなど): エンジンの駒の一覧では, 無い駒の席に番号 0 (BonaPiece 0) が入り, 入力層はその列も足す。手本 (`z_from_board`) は盤と持ち駒にある駒だけを数える。食い違わないように, 読み込みのときに番号 0 の席の係数 (玉の位置ごとに 1 つ, 81 個) を 0 にしている。平手から始まる対局では駒は必ず 40 枚あるので, 違いは出ない。駒の足りない 6 局面でも手本と一致 (T-b)。
2. **境目の検査**: 昇順で, 同じ値も不可 (手本の `load` と同じ)。等分は仮定しない。
3. **和の幅**: int64 で足す。係数が int32 のどの値でも溢れない。
4. **`pb8` コマンドの出力**: 初めの形 (`pb8 z=<int> stack=<int>`) のあとに `z_scratch=<int>` を足した。
5. **評価関数を実行ファイルに埋め込むビルド** (EvalDir が `<internal>`) では `progress.bin` の置き場がないので, 読み込みを失敗させる。
6. **確かめを 1 つ足した (T-f)**: `pb8` コマンドで見る局面は, 置いた直後なので全部の駒について数え直した値になる。探索の中で差分更新した値は見えないので, 確認用のビルドで全部の評価について比べた。

## 6. 置き場所
- このフォルダ: `pb8.patch`, `build.sh`, `stack_nn.py`, `pb8_tests.py`, `run_tests.sh`, この README。
- ビルド: `~/binbo-shogi-data/engines/yaneuraou_pb8_build/` (バイナリ 4 つ, `BUILD_INFO.txt`, `logs/`, パッチを当てたソース `src/`)。
- 手を入れたソースの作業ツリー (パッチの元。差分はパッチと同じ): `~/binbo-shogi-data/engines/yaneuraou_pb8/`。
- 確かめの作業フォルダ: `~/binbo-shogi-data/work/task269/engine_test/` (`results/*.json` と `*.log`, `evals/*/progress.bin`)。nn.bin の写し (1 つ 128MB, 4 種類) は `pb8_tests.py cleanup` で消してある。`pb8_tests.py fixtures` で作り直せる。

## 7. 確かめていないこと
- 8 組が別々の重みを持つ nn.bin (学習器の書き出し) での評価値の一致 (事前登録の門 G3)。ここで確かめたのは「同じ組 × 8」と「出力層の bias だけ変えた組」。
- AVX2 以外のビルド (AVXVNNI の PGO など), 複数スレッド, 時間で切る対局, floodgate の条件。
- 速さは手元の 14700KF だけ (1 スレッド)。判定の対局を指す Xeon では測っていない。
