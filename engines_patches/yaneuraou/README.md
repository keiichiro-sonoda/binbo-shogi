# やねうら王を速くする差分 (GPL-3.0)

やねうら王 (https://github.com/yaneurao/YaneuraOu) に binbo-shogi が加えた, **読みの結果を変えずに速くする**書き換えです。フォークは作らず, 元の版への差分で置いています。やねうら王のソースと, ビルドした実行ファイルは入れていません。

## 1. ライセンスと, 改変の表示

- やねうら王は **GPL-3.0**。ここの差分はその派生物で, **GPL-3.0** で配布します。ライセンスの全文はリポジトリの [`LICENSE`](../../LICENSE)。
- もとの部分の著作権は, やねうら王 (Stockfish などから来た部分を含む) のそれぞれの作者にあります。足した部分の著作権は binbo-shogi の作者 (2026) にあります。
- **これは改変した版です** (GPL-3.0 の 5 条 a)。改変した人は binbo-shogi, 日付は §2 の表の「作った日」。0002〜0007 と `combined-*` の差分の中には日付を書いていないので, 当てたソースを人に渡すときは, この README も一緒に渡してください。
- **無保証** (GPL-3.0 の 15・16 条)。やねうら王の公式の版ではないので, この差分について上流に問い合わせないでください。
- 考えを借りた先 (コードは写していません):
  - 計算済みの祖先の局面から差分で足し込みを作る (0002): Stockfish の NNUE (https://github.com/official-stockfish/Stockfish, GPL-3.0) にも同じ考えがあります。
  - 玉の位置ごとの表 (0004, 0009 の一部): Stockfish の finny tables と同じ考え。やねうら王の上流にも, このあと同じ考えの印 (`USE_FINNY_TABLES`・`USE_FINNY_RESET`) があります。
  - 0007 の特徴の番号の式は, やねうら王の `HalfKA_hm2::MakeIndex` の写しです (同じ GPL-3.0 のソースの中)。
  - 0009 の案の多くは, 外部の AI のモデル (Codex, gpt-6.2-sol) に測りの結果とコードを見せて出させたものです (`reports/engine_speed_1536.md`)。
- ほかの人の差分を取り込んだものは, この中にはありません。

## 2. 差分の一覧

元の版は 2 つです。

- **旧**: `820940ee31762ad598a9156a615b4b896ab8b321`
- **新**: `6a8dc2bd18b89c38cea8b3f7c938d4a6d9668632` (2026-12-22, 10.00beta)

| 差分 | 元 | 作った日 | 中身 | sha256 (頭 16 桁) |
|---|---|---|---|---|
| `0002-accumulator-from-ancestor.diff` (A) | 旧 | 2026-11-26 | 1 手前の足し込みが未計算なら, 計算済みの祖先 (4 手前まで) から手ごとの差分で作る | `c7853573f8293b6f` |
| `0003-prev-accumulator-by-reference.diff` (B) | A まで | 2026-11-26 | 1 手前の足し込みを写さずに参照で読む | `8a3baed67afb0657` |
| `0004-refresh-cache-per-king-square.diff` (C) | B まで | 2026-11-26 | 自分の玉が動いた側を, 玉の位置ごとの表から違う駒だけ差し引いて作る | `10d657974522c540` |
| `0005-sparse-layer-four-accumulators.diff` (D) | C まで | 2026-11-26 | 次の層の足し込みを 4 本に分ける | `0daab51c174940ba` |
| `0006-single-pass-accumulator-updates.diff` (E) | D まで | 2026-11-26 | 足し込みの更新を 1 回の読み書きで | `7dc1c0268a1c17e8` |
| `0007-ancestor-and-cache-for-halfka-hm2.diff` | E まで | 2026-11-29 | A・C・E を入力 HalfKA_hm2 (SFNN) でも使えるように | `6ac277a1ce3b10ab` |
| `0008-sparse-explicit-four-accumulators.diff` | 0007 まで | 2026-12-02 | D を SFNN の次の層にも | `f7821162d9fc2d50` |
| `0009-speed-dense-sort-direct.diff` | 0008 まで | 2026-12-03 | Core i7-14700KF 向け: P コアでは次の層を密に掛ける, 静かな手の並べ替え, 差分の更新など | `4d1cf95c30bfa294` |
| `combined-ABC.diff` | 旧 | 2026-11-26 | 0002〜0004 を合わせたもの | `f262297683deecaf` |
| `combined-ABCDE.diff` | 旧 | 2026-11-26 | 0002〜0006 | `6a6fa033fbc3fa62` |
| `combined-ABCDE-hm2.diff` | 旧 | 2026-11-29 | 0002〜0007 | `59b18d63e0a6c7c4` |
| `combined-ABCDE-hm2-dx.diff` | 旧 | 2026-12-02 | 0002〜0008 | `a220051cbaa7c24e` |
| `combined-ABCDE-hm2-dx-speed.diff` | 旧 | 2026-12-03 | 0002〜0009 | `3f9b1aee7dc2e269` |
| `0012-latest-dense-next-layer-on-pcore.diff` | 新 | 2026-12-24 | 0009 のうち, P コアで次の層を密に掛ける所だけを新しい版に移したもの。`-DBINBO_DENSE` を付けたときだけ働く | `ea39ba0c667d251c` |

- 番号の抜け (0001, 0010, 0011, 0013〜) は, 時間を測るための数えの差分と, 探索の中身を変える試しなどで, ここには入れていません。
- 「結果を変えない」の意味: 深さかノード数を固定して 1 スレッドで読んだとき, 評価値・指し手・読み筋・ノード数が全く同じ。持ち時間で止める対局や多スレッドでは, 速くなった分だけ手が変わりえます。

## 3. どの比べで使ったか

g++ はどれも 13.3.0 (Ubuntu)。sha256 は, その比べで使った実行ファイルのもの。

| 比べ (報告の節) | 前 | 後 (差分) | ビルド | 測った道具 |
|---|---|---|---|---|
| `reports/yane_speedup.md` §2 (1 つずつ) | 旧, 無改変 | 0002・0003・0004 を足した木 | `experiments/yane_speedup/build.sh`, `plain` | `experiments/yane_speedup/speed_engines.sh`, `check_same.sh` |
| 同 §3 (A〜C) | 旧, 無改変, PGO | `combined-ABC.diff`, `7d4cb584…` | 同, `pgo` | 同 |
| 同 §4 (A〜E, 11/26〜12/8 の本番) | 旧, 無改変, PGO | `combined-ABCDE.diff`, `5691ee61…` | 同, `pgo` | 同 |
| `reports/task303_latest_vs_rewrite.md` | 上流 9f96a22c, 無改変, `-DUSE_LAZY_EVALUATE=4 -DUSE_FINNY_TABLES -DUSE_FINNY_RESET` | `combined-ABCDE.diff`, `9925dced…` | `TARGET_CPU=AVX2`, `make normal` | 対局 (報告を参照) |
| `reports/engine_speed_1536.md` §5 (幅 1536 の版は 12/8〜12/25 の本番) | 結果の照らしの手本は旧の無改変。速さの比の相手は, その前の対局のエンジン (書き換えの途中の版, AVX2, PGO なし) と前の一番速い版 | `combined-ABCDE-hm2-dx-speed.diff`: 幅 1536 `ed4129bf…`, 幅 512 `c4a93c90…` | `experiments/engine_speed/build_fast.sh` | `experiments/engine_speed/` の `speed_ab.sh`, `load20.sh`, `mt_ratio.sh`, `gate.sh` |
| `reports/task333_latest_yane_1536.md` の `cur` | — | `combined-ABCDE-hm2-dx-speed.diff`, `3eaaa596…` | `experiments/latest_yane/build.sh` (種類 `cur`) | 速さの測りと, 静的評価の照らし (`check_eval.sh`)。対局の相手は `cur-tt` |
| `experiments/latest_yane/speed/PLAN_2026-12-24_latest_speed.md` §9 (12/25 からの本番) | 新, 無改変, 上と同じ印 3 つ `ff56a87f…`。前の本番 `ed4129bf…` とも比べた | `0012-…`, `fd634557…` | `experiments/latest_yane/speed/build_pcore.sh` | `experiments/latest_yane/speed/` の `ly_run.py`, `check_same.sh` |

- A〜C と A〜E の PGO の実行ファイルは, 置いてある差分より少し前のソースから作りました。違いは, 形の合わない評価関数を断る型の確かめ (A〜C) と, 幅 512 以外でも通るようにした塊の大きさの式 (A〜E) だけで, 幅 512 での計算は同じです。
- `reports/task333_latest_yane_1536.md` と `reports/task335_latest_yane_mt.md` の相手 `cur-tt` には, 置換表の静的評価を使い回す差分 (0010・0011) も要ります。結果を変えうる探索の試しなので, ここには入れていません。**この 2 つの対局は, 公開しているものだけでは再現できません。**

## 4. 再現の手順

命令はどれも**リポジトリの根**で打ちます。初めに `export DATA_ROOT=${DATA_ROOT:-$HOME/binbo-shogi-data}`。

### 4.1 用意するもの

評価関数・定跡・対局の記録は配っていないので, 自分で用意してください。

| 要るもの | 置き場 (`DATA_ROOT` の既定は `~/binbo-shogi-data`) |
|---|---|
| やねうら王の写し | `git clone https://github.com/yaneurao/YaneuraOu "$DATA_ROOT/engines/yaneuraou"` |
| 評価関数 | 幅 512 は HalfKP 512x2-8-96, 幅 1536 は SFNN `halfkahm2_1536_15_32_k3k3` の形の `nn.bin` を入れたフォルダ。形が合えばどれでもよいが, 速さの比は評価関数で少し動く |
| 局面 (`engine_run.py` 用) | 1 行 1 局面。**SFEN だけ** (頭に `sfen` を付けない)。静的評価の照らし用 5,000 行, 深さ固定の照らし用 20 行, 速さの測り用 40 行。`gate.sh` は `$DATA_ROOT/work/nps_perm/{static5000,search20}.sfen` を読む |
| 局面 (`usi_probe.py` 用) | ちょうど 24 行。行ごとに **`sfen <SFEN>` か `startpos …`** (USI の `position` の後ろの形)。`gate.sh` と `speed_ab.sh` は `$DATA_ROOT/work/task312/positions_24.txt` を読む |

手元で使った 24 局面には公開の対局場での対局の局面が入っているので, 局面のファイルは配っていません。**報告と同じ数字 (ノード数の合計など) は出ませんが, 前後の比と「全部同じ」の確かめはできます。**

### 4.2 元の版を取り, 差分を当てる

§4.3 の道具は自分で元の版を取り出して差分を当てるので, ここは手で当てたいとき用です。

```
W=$(mktemp -d); P=$PWD/engines_patches/yaneuraou
git -C <やねうら王の写し> archive --prefix=x/ 820940ee31762ad598a9156a615b4b896ab8b321 source | tar -x -C "$W"
( cd "$W/x" && git apply --check -p1 "$P/combined-ABCDE-hm2-dx-speed.diff" && git apply -p1 "$P/combined-ABCDE-hm2-dx-speed.diff" )
```

- 旧の版への差分は `-p1`, 新しい版への 0012 は `-p2` (`source tools/build` も `git archive` に入れる)。
- 1 つずつ当てるときは 0002 → 0009 の順。最後まで当てると `combined-ABCDE-hm2-dx-speed.diff` と同じソースになります。
- `experiments/yane_speedup/patch_opt.py <source> A|AB|ABC|ABCD|ABCDE` は 0002〜0006 と同じ書き換えを直に行う道具です。

### 4.3 ビルド

```
# A〜E (幅 512)。名前, 種類 (none A AB ABC ABCD ABCDE), 作り方 (plain か pgo)
YS_EVAL_DIR=<評価関数> experiments/yane_speedup/build.sh E1 ABCDE pgo
# 手本にする無改変の旧の版 (幅 512 / 幅 1536)
experiments/yane_speedup/build.sh ref512 none plain
YS_EDITION=SFNN_halfkahm2_1536_15_32_k3k3 experiments/yane_speedup/build.sh ref1536 none plain
# 14700KF 向け (幅 1536 か 512, PGO)
experiments/engine_speed/build_fast.sh NAME SFNN_halfkahm2_1536_15_32_k3k3 <評価関数>
# 新しい版 + 0012 (先に固めたソースを作る。pack は写し 2 つから git archive するだけ)
LY_LATEST_DIR=<新しい版を含む写し> experiments/latest_yane/build.sh pack
mkdir -p "$DATA_ROOT/work/latest_yane_pcore_20261224/src"
cp "$DATA_ROOT/work/latest_yane_20261223/src/latest.tar" "$DATA_ROOT/work/latest_yane_pcore_20261224/src/"
LP_EVAL_DIR=<評価関数> experiments/latest_yane/speed/build_pcore.sh D1 D pgo       # 前は L (無改変)
```

- できる場所: `build.sh` は `$DATA_ROOT/work/yane_speedup/build/yane-名前`, `build_fast.sh` は `$DATA_ROOT/work/speed1536/bin/名前`, `build_pcore.sh` は `$DATA_ROOT/work/latest_yane_pcore_20261224/bin/名前`。
- CPU の番号 (`taskset`) は 14700KF のもの (0〜15 が P コア, 16〜27 が E コア)。違う機械では直してください。
- PGO は作るたびに速さが 1% から数 % ぶれるので, 実行ファイルの sha256 は同じになりません。`plain` は, 新しい版 + 0012 では 12/24 のものとバイト単位で同じになりました (`9039de8e…`, 12/30 に確かめた)。旧の版は, 実行ファイルに入る作った日付と g++ の版の文字だけが変わります。

### 4.4 結果が元と同じことの確かめ

```
# A〜E: 無改変のビルドを手本にする
YS_EVAL_DIR=<評価関数> YS_STATIC=<5,000 行> YS_SEARCH=<20 行> experiments/yane_speedup/check_same.sh <後のエンジン> <出力先> <CPU> <手本のエンジン>
# 14700KF 向け (局面は $DATA_ROOT/work/nps_perm/{static5000,search20}.sfen と $DATA_ROOT/work/task312/positions_24.txt に置く)
experiments/engine_speed/gate.sh <出力先> <手本> <後のエンジン> <評価関数>
```

0012 の照らしも `gate.sh` でできます (手本は `build_pcore.sh NAME L plain`)。`experiments/latest_yane/speed/check_same.sh` は, P コアの道を E コアで通す差し込み (`pcore_shim.c`) を使って同じことを見る道具で, ほかに 38 行の局面のファイル (`sfen` つき) が要ります。

`ALL_SAME` か `GATE_OK` が出れば同じです。

### 4.5 速さの測り

```
YS_EVAL_DIR=<評価関数> YS_SPEED=<40 行> experiments/yane_speedup/speed_engines.sh <出力先> 5 1 4 "depth 17" <前> <後>
experiments/engine_speed/speed_ab.sh <出力先> 5 8 1000000 before=<前>:<評価関数> after=<後>:<評価関数>
```

`speed_ab.sh` は回の中央値の nps と, 読みが同じかを出します。`speed_engines.sh` は回ごとの JSON (実行ファイルの名前で分ける) を書くだけなので, 前と後のファイルの名前を変え, 比は自分で計算してください。ほかの仕事が動いていない機械で, 前と後を交互に何回も測ってください。

### 4.6 公開しているものだけでは動かないもの

- `experiments/latest_yane/speed/ly_run.py` (12/24 の速さの測り): 相手の 1 つ (A) に 0010・0011 の差分が要り, 使った実行ファイルの sha256 を照らすので, そのままでは動きません。測り方と順は読めます。前と後の 2 つだけなら `speed_ab.sh` で測れます。呼んでいる `experiments/search_change/sc_run.py` も, 0010 の測りの起動役なので同じです (その中で名前の出る計画の文書は公開していません)。
- 対局の比べ (`reports/task303_latest_vs_rewrite.md` など): 出だしの一覧 (公開の棋譜から数えたもの) を配っていないので, 同じ対局は再現できません。
- 入玉宣言の境目の確かめ (報告の「7/7」): 大会用の道具を使ったので入れていません。`check_same.sh` ではその道具が無ければ飛ばし, 飛ばしたと出します。
- `reports/yane_speedup.md` §1 の時間の内訳 (`stage0.sh`): 数えの差分 0001 が要ります。

## 5. 確かめたこと (2026-12-30)

- どの差分も, 上の版の `git archive` に `git apply --check` で当たる。
- 0002 から順に当てた木と `combined-*` を当てた木は同じ。`combined-ABCDE-hm2-dx-speed.diff` の木は 12/3 の実行ファイルを作ったソースと, 0012 の木は 12/24 の実行ファイルを作ったソースと同じ。
