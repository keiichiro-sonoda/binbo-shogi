# データ・環境の保存方針(正本) — 永続/一時の分類

「再起動(WSL の `/tmp` 消去)で失うと痛いもの」を永続領域に置き、「一瞬で再生成できるもの」だけ
一時領域に置く、という分類の正本。**判断基準は『消えたときの再取得/再生成コスト』**。

> ⚠️ Task 044 の教訓: 夜間にマシンがスリープ/再起動して **WSL の `/tmp` が全消去**された。
> 教師データ・モデルは `~/binbo-shogi-data/`(永続)にあって無事だったが、**技巧2 本体・venv・KP
> キャッシュを `/tmp` に置いていたため消失**。特に技巧2 は再ダウンロード+ビルドが必要で、教師生成が
> 止まった。→ **再取得コストの高いもの(技巧2・venv・cargo registry)は必ず永続領域へ**。

## 分類(再取得コストで決める)

| 種類 | 置き場 | git 追跡 | コスト/理由 |
|---|---|---|---|
| 教師データ(hcpe + manifest) | `~/binbo-shogi-data/teacher/` | ❌ | 技巧2 で再生成=超高コスト(1M/12分〜)。最優先で永続 |
| 学習済みモデル/重み | `~/binbo-shogi-data/models/` | ❌ | 学習で再生成可だがデータ+時間が要る。永続 |
| **技巧2(本体+param 4ファイル+ソース+zip)** | `~/binbo-shogi-data/engines/gikou/` | ❌ | **clone+make+175MB DL が必要=高コスト。Task 044 の最大教訓。永続必須** |
| **やねうら王(クローン+g++ビルド+smoke eval)** | `~/binbo-shogi-data/engines/yaneuraou/` | ❌ | clone+make が必要=中コスト。Task 056 方向転換の土台(GPL-3.0)。`eval/nn.bin`(64MB)も永続 |
| **Python venv(torch+cu130, numpy, cshogi)** | `~/binbo-shogi-data/venv/` | ❌ | torch CUDA ~2.5GB DL=高コスト。永続(旧方針「必要時再構築」は誤り) |
| **cargo registry(CARGO_HOME)** | `~/binbo-shogi-data/cargo/` | ❌ | クレート再取得を避ける。永続 |
| スクリプト(env / 起動 glue) | リポジトリ `scripts/` | ✅ | 版管理+永続。`scripts/env.sh` が正準パスの一元定義 |
| 残したい**数値・結論** | リポジトリ `reports/*.md` | ✅ | 蒸留済みで小さい。比較の正本 |
| 比較用の**生ログ** | `~/binbo-shogi-data/logs/` | ❌ | 大きく揮発的。結論は reports |
| **KP キャッシュ `.npy`** | `/tmp`(一時で可) | ❌ | 教師データから `prepare_data` で再生成=確定的・分単位(1M ~40秒, 8M ~5分)。消えても痛くない |
| ビルド中間物・使い捨て小実験 | `/tmp` | ❌ | 一瞬で作れる |

- **永続データはどの git リポジトリにも含めない**(`~/binbo-shogi-data` は repo の外。`git clean` の巻き添えも無い)。
- **`/tmp` に置いてよいのは「消えても数分で確定的に再生成できるもの」だけ**(KP キャッシュ等)。数時間の再計算や
  ネットワーク再取得を要するものは絶対に `/tmp` に置かない。

## `~/binbo-shogi-data/` のレイアウト

```
~/binbo-shogi-data/
  README.md
  teacher/run1m run1m_b run2m_c run4m_d   # 教師データ(depth8。shard+manifest+expected.tsv)
  models/model_shared_fd8_mirror_8m/      # 現行の推奨重み(BNN3 本物正準, Task 048。nnue_f32.bin 5.7MB)
  models/model_cp_fd8_mirror_8m/          # 旧推奨(naive BNN1。比較用に保持)
  models/...                              # 過去の比較用モデル
  engines/gikou/                          # 技巧2 v2.0.2: gikou(bin) + params/book/probability/progress.bin
                                          # (10/21 Xubuntu で取り直し。g++ 13 では softmax の未定義動作で落ちるので 1 行修正してビルド, reports/task158_gikou_full.md)
  engines/gikou-src/                      # 技巧2 ソース(make release で再ビルド可)
  engines/gikou2_win.zip                  # 配布 zip(param 再抽出用に保持)
  engines/yaneuraou/                      # やねうら王(Task 056): clone(upstream) + source/YaneuraOu-by-gcc + eval/nn.bin(smoke)
  engines/dlshogi/                        # dlshogi model-dr2_exhi.onnx(私的使用のみ・封印, Task 054)
  venv/                                   # Python venv(torch 2.12.1+cu130, numpy, cshogi)
  cargo/                                  # CARGO_HOME(クレートキャッシュ)
  logs/                                   # 生ログ(任意・非追跡)
```

## 正準パス(スクリプトはここを参照。`/tmp` をハードコードしない)

`scripts/env.sh` が一元定義。新しい生成/学習スクリプトは必ずこれを `source` するか同じパスを使う。

| 変数 | パス |
|---|---|
| `GIKOU` | `~/binbo-shogi-data/engines/gikou/gikou` |
| `VENV` (python) | `~/binbo-shogi-data/venv/bin/python` |
| `DATA` | `~/binbo-shogi-data/teacher` |
| `MODELS` | `~/binbo-shogi-data/models` |
| `CARGO_HOME` | `~/binbo-shogi-data/cargo` |
| `BINBO` | `<repo>/target/release/binbo-shogi` |

- ShogiHome に渡す重み = `~/binbo-shogi-data/models/<推奨モデル>/nnue_f32.bin`(現行は **`model_shared_fd8_mirror_8m`**, BNN3 本物正準, Task 048)。`EvalFile` に絶対パス。
- `reports/task0NN_*.md` は実施当時の記録なので旧 `/tmp` 表記のまま残す(履歴)。**現在の場所の正本はこのファイル**。

## 万一失ったときの再取得/再生成(コスト順)

1. **技巧2**(高): `git clone --branch v2.0.2 https://github.com/gikou-official/Gikou` → `make release`(g++ で `bin/release` 生成、~数分)。
   param は `gikou2_win.zip`(v2.0.2 リリース, 175MB)から `params.bin book.bin probability.bin progress.bin` を `engines/gikou/` へ展開。
   **検証**: `id name Gikou 2 (v2.0.2)` と、既存教師データの高 |eval| 局面で再評価し符号一致(同一エンジン=同一 param の証拠)。
2. **venv**(中): `python3 -m venv ~/binbo-shogi-data/venv && venv/bin/pip install torch==2.12.1 numpy cshogi`(torch CUDA ~2.5GB)。`torch.cuda.is_available()`=True を確認。
3. **教師データ**(超高): `gen-teacher`(Task 016 基盤、技巧2 が要る)。最優先で保持(失わない)。
4. **KP キャッシュ**(低): `python -m trainer.prepare_data <teacher_run> <cache>`(確定的、分単位)。一時で可。
5. **重み**(中): `trainer/train_nnue.py`(seed 固定で決定的)→ `trainer/export_nnue.py`。
6. **やねうら王**(中, Task 056): `git clone https://github.com/yaneurao/YaneuraOu engines/yaneuraou` → `cd source && make -j normal COMPILER=g++ YANEURAOU_EDITION=YANEURAOU_ENGINE_NNUE TARGET_CPU=AVX2`(g++ 11.4 でビルド可、`source/YaneuraOu-by-gcc` 生成)。
   smoke eval: tanuki- Háo `halfkp_256x2-32-32` の `nn.bin`(GPL-3.0)を `eval/nn.bin` に展開。**検証**: `id name YaneuraOu NNUE ... 64AVX2`、`isready`→`readyok`(eval ロード)、`go depth 18`→ `bestmove`+`score cp`、mate-in-1 で `score mate 1`。詳細 `reports/task056_yaneuraou_pivot.md`。

## 再発防止
- 重要物を `/tmp` に新規に置かない(上表の分類に従う)。スクリプトは `scripts/env.sh` の正準パスを使う。
- マシンのスリープ/再起動で `/tmp` は消える。**長時間の無人ジョブを回す前に Windows 側のスリープ無効化を確認**(WSL 内からは制御不可=作者対応)。

## 置き場所 (ディスクごと, 2026-11-07 時点)

| マシン | ディスク | 使い方 | 空き (11/7 の片付けのあと) |
|---|---|---|---|
| 手元 14700KF | SATA の SSD 256 GB (`/`, Linux) | `~/binbo-shogi-data/` とリポジトリ | 約 43 GB |
| 手元 14700KF | 外付けの USB メモリ 118 GB (FAT32 なので 1 ファイル 4 GB まで) | 公開データのチャンク 2〜15 (11/2 に置いた, 34 GB, 本体に置けなかった分。11/7 に 14 本とも sha256 が `docs/suisho5_chunks.tsv` と一致。学習が読む, `experiments/alphazero/t242_wide_c32.py` の `EXT_DIR`) | 約 85 GB |
| Xeon | SSD (`<worker>/binbo-work/data`) | 公開データのチャンク 0〜32, 判定の eval_dirs, 採用 eval の仕上げの対局 `work/task204` | 約 118 GB |
| Xeon | HDD (`<archive>`) | 退避, 公開データの 7z の置き場と区切りの一覧・carry | 約 266 GB |

## 片付けの決まり (2026-11-07, 作者の依頼)

残すのは, 採用 eval に要るものと研究に要るもの。キャッシュ・学習の途中の重み・取り直せるものは消し, 記録は git に残す。消したものは戻らないので, 下の「残すもの」に当たらないことを毎回確かめる。

### 残すもの (Claude は消さない)
- **採用 eval とその前の版**:
  - 採用 eval と前の採用の重み一式 (`models/`) と `eval_dirs/`: `task260_fin_c64x2-lrdecay` (採用, 11/11〜), `task247_fin_c0-31-lrdecay` (11/7〜11/11), `task219_F512`, `task205_F204` (3 つ前まで残す)。その土台 `task260_base_c64x2-lrdecay`, `task247_base_c0-31-lrdecay`, `task219_D16w512`, `task200_D16w_lazy` と, 仕上げの自己対局を作った `task202_D16_new`。
  - 対局用のエンジンとビルドの記録 (`engines/`), `venv/`, `cargo/`。
  - 採用 eval の教師データの写しを 1 つ以上: 公開データのチャンク 0〜31 と 33〜64 (Xeon の SSD に全部 = 11/11 に 64 本あることを見た。手元は本体に 0・1・16〜31, USB メモリ に 2〜15 と 33〜64), 仕上げのデータ (手元の `work/task204/cache*`, `caches/public_suisho5_val7m*`, Xeon の `work/task204` の生の対局と葉)。
- **研究**:
  - 答えの分かっている問い (`docs/known_answers.md`) に出る評価関数の `nn.bin` (手元と Xeon の `eval_dirs/`), 物差しのエンジン, 生の対局の記録 (`logs/` の TSV。小さく, 答えを集計し直すのに要る)。
  - 動いているジョブや待ち行列のジョブが読むもの, 次に使うと決まっているもの (例: 公開データの続きを取るための区切りの一覧と carry, 次の学習で読むチャンク)。
  - `models/*/history.json` と `model_config.json` (名前の表 `scripts/model_registry.py` が読む, 小さい)。
- binbo の外のもの (作者のファイル, ほかのアプリ, Xeon の別の作業)。

### Claude が自分で消してよいもの
条件: 上の「残すもの」に当たらない, 読んでいるジョブがない, そのタスクの結果をレポートに書き終えた。
1. **作り直せるキャッシュ**: compact のキャッシュ, 特徴の `.npy`, 窓のキャッシュなど, 元のデータと道具が残っていて数時間以内に作り直せるもの。
2. **写し**: 同じものが別の場所にあるもの (両側の sha256 が一致することを確かめてから)。判定のときに作った `nn.bin` の写し (`work/*/gate_*/eval/nn.bin`, `eval_dirs/` と同じ中身) など。
3. **採用でない評価関数の学習用の重み** (`nnue_best.pt`, `nnue_final.pt`, `.bnnq`): 結果を記録し終えたタスクのもの。対局に使う `nn.bin` (`eval_dirs/`) と `history.json`・`model_config.json` は残す。`nn.bin` がどこにもないものは, 消す前にレポートの記録を確かめる。
4. **取り直せる公開データの圧縮ファイル**: 取り出したチャンクの sha256 が記録と一致していること。区切りの一覧と carry は残す。
5. **打ち切った系統・試し運転・速さの測り・テストの出力**。
6. **「あとで比べるかも」くらいのもの**: やめた系統の作業データ, 古い自己対局やラベル。作り直せず, 作るのに 1 日以上の計算がかかったものは, 1 回目 (11/7) は作者に一覧を見せてから消し, そのあとは同じ種類なら自分で消して次の報告で伝える。

### 作者に聞いてから消すもの
- 上の「残すもの」に当たるもの。
- 続けるかどうかを作者が決めていない系統の材料 (例: ゼロから育てる学習 Task 228 の続きの材料)。
- 1 回で 100 GB を超える削除。
- 迷ったとき。

### 手順
1. 読んでいるジョブがないかを見る (待ち行列 `work/queue/*/running`, 動いているプロセス, 錠のファイル)。
2. 「残すもの」と照らす。写しを消すときは両側の sha256 を比べる。
3. 消したディレクトリには `DELETED.txt` (いつ, 何を, なぜ, 作り直し方) を残す (名前の一覧が変わらないように。中身を全部消すときはディレクトリごと消してよい)。
4. このファイルの「片付けの記録」に 1 項 (いつ, 何を, 大きさ, なぜ, 作り直し方) を足してコミットする。作者には次の報告でまとめて伝える。
- いつ: 手元の空きが 30 GB を切ったとき, 大きな学習やダウンロードの前, タスクの結果を記録したあと。
- 消す前に, Xeon の HDD へ退避する方が安く済むなら, それでもよい。

## 片付けの記録
- 2026-10-22 (作者承認): 結果を報告済みの中間データを削除 (約 21.6GB, 空き 6.1GB → 28GB)。
  `work/task163/{cache,cache_compact,novel}` (付け直したラベル `novel_labels` と道具の記録 `relabel` は残す), `work/task160` (task154 と task159 から作り直せる),
  `work/task162`, `work/task146_full`, `work/task149_dryrun` (広いネットの専用ビルドのエンジンを含む, Task 149 の手順で作り直せる), `work/task144_dryrun`。
  モデル (`models/`, `eval_dirs/`) と自己対局の本体 (`work/task154`, `work/task159`) は残した。
- 2026-10-23 (作者承認): 水匠5 の生徒の学習用データ (`caches/public_suisho5_train64m` 19GB と `_compact` 9.3GB, 特徴の番号を展開したもの) を削除 (空き 8.2GB → 36GB)。
  元データ `public/nodchip_suisho5_depth9/train_first64m.bin` (2.56GB, PackedSfenValue 6,395 万局面) は残したので, Task 144 の道具 (静止局面への置き換え → 学習用へ変換 → compact) で作り直せる (ダウンロード不要, CPU で 1 時間前後の見込み)。
  軽い仕上げに使う `caches/public_suisho5_val7m` と compact は残した。
- 2026-10-24 (作者承認, 土台を水匠5 の生徒にする決定のあと): 技巧2 の系統の学習用の素材を **Xeon の HDD へ退避** (消していない, 約 46GB, 手元の空き 22GB → 65GB)。
  退避先 `<archive>/binbo-shogi-data/` (`ssh xeon-worker`, 作者が binbo 用に作った場所)。手元と同じ相対パスで置いた。
  移したもの: `caches/shared_64m_qs129/train_*` (技巧2 の局面 6,400 万 + WS-T のラベル), `caches/compact_qs129/train_*`, `work/task129/{parts,changed.npy}`, `teacher/` 全部 (技巧2 の自己対局の hcpe)。
  コピー → 両側の sha256 照合 (15,789 ファイル全部一致, 一覧 `work/xeon/archive_gikou_sha256.txt`) → 手元から削除。各ディレクトリに `ARCHIVED.txt` (戻し方と sha256)。
  **手元に残したもの**: 検証用 5 万局面 (`caches/shared_64m/val_*` と各キャッシュの val のリンク, `compact_qs129/val_*`, `work/task107/rescore_search/val_dlshogi_evals.npy`) と `meta.json` / `compact.json`, `work/task129/labels`。
  生徒の系統の学習 (Task 181/182/184 の束ね) が読むのは検証用の部分だけで, 退避後も読めることを確かめた。技巧2 の系統を学習し直すときは `ARCHIVED.txt` の rsync で戻す。
  道具 `experiments/alphazero/archive_gikou.sh` (このときの手順の記録)。
- 2026-10-28 (作者承認): 空き 20GB → 62GB。
  - 消したもの (写しが Xeon にある, またはもう使わない): `work/task204` と `work/task208` の `games/` `qs/` (Xeon の `<worker>/binbo-work/data/work/` に同じ件数), `work/task208/{cache,cache_compact}` (打ち切った F208 の仕上げ用, Xeon の対局から作り直せる), `public/suisho5_chunks/suisho5_c016.partial.bin` (途中で切れたもの, 完全なチャンク 16 は Xeon)。各ディレクトリに `ARCHIVED.txt`。
  - Xeon の HDD `<archive>/binbo-shogi-data/` へ退避 (手元と同じ相対パス, 983 ファイルの sha256 が両側で一致, 一覧 `work/xeon/archive_1028_{paths,sha256}.txt`): `models/task129〜task194` の 55 本 (対局に使う nn.bin は `eval_dirs/` に残る), 試し運転の作業データ `work/task198_wide`, `work/task206_bulletou/smoke*`, `work/task164/sample`, `work/task172/task172_pilot_R_2000`, `work/task191/{smoke_wrap,smoke_wdl07,conc_test}`。
  - 残したもの: 公開データのチャンク 2〜15 (幅 512 の比較で手元の GPU が読む。終わったら消してよい, 元は Xeon), `work/task204/cache*` (F204 の仕上げ), `work/task196/cache*` (D16_new の仕上げ)。
- 2026-10-31 20:33〜20:47 (作者承認): 空き 14GB → 91GB。
  - 消したもの (写しがある, 作り直せる, または使い道がない):
    - 公開データのチャンク `public/suisho5_chunks/suisho5_c002〜c015.bin` (35.8GB)。Xeon の SSD の写しの sha256 を消す直前に計算し直し, `docs/suisho5_chunks.tsv` と 14 本とも一致 (`public/suisho5_chunks/ARCHIVED.txt`)。c000 / c001 は `public/nodchip_suisho5_depth9/` の元のファイルへのリンクで, 残した。**手元の GPU で土台を学習する前に, 使うチャンクを Xeon から戻す** (`t194_scale.py` は手元の `public/suisho5_chunks/` を読む)。
    - Task 228 の窓のキャッシュ `work/task228/win/` (4.4GB, `t228_zero.py` が `keep/` から作り直す)。
    - 速さの確かめの短い学習の重み `work/task226/speed`, `work/task231/speed` (2.8GB, 測った時間はレポートにある)。
    - D16_new の仕上げのキャッシュ `work/task196/cache*` (4.5GB, 読むのは `t202_finish.py` だけ。元の対局は Xeon)。
  - Xeon の HDD `<archive>/binbo-shogi-data/` へ退避 (手元と同じ相対パス, 266 ディレクトリ・37,836 ファイル・34.2GB の sha256 が両側で一致, 一覧 `work/xeon/archive_1031_{paths,files,sha256}.txt`, 道具 `work/xeon/archive_1031.sh`):
    - `models/task200〜task231` の 178 本の重み (.pt / .bnnq)。`history.json` と `model_config.json` は手元に残したので `scripts/model_registry.py` の表は変わらない (確かめた)。手元に重みを残したのは F204 (`task205_F204`), その土台 `task200_D16w_lazy`, `task202_D16_new`, F512 (`task219_F512`) とその土台 `task219_D16w512`, `task228_base_g130`。
    - Task 228 の `eval_dirs/task228_base_gNNN` 86 本 (レポートか STATUS に名前の出る世代と 10 の倍数の 47 本と, g054 の学び直し 2 本は手元)。重みを消した世代では, この nn.bin が唯一の記録。
    - `work/task180_clock` (古い対局の生の記録), `work/task228/keep_all` (g064〜g073, g130 から続けるときは使わない)。
  - どのディレクトリにも戻し方と sha256 を書いた `ARCHIVED.txt` を残した (ディレクトリ自体は残したので, 名前の一覧は変わらない)。Task 228 を g130 から続ける材料 (`work/task228/keep/` の g110〜g130 と g130 の重み) は手元にある。
- 2026-11-07 12:45〜12:48 (作者の承認, 「片付けの決まり」の 1 回目): 手元の空き 13GB → 43GB, Xeon の HDD 57GB → 266GB, Xeon の SSD 104GB → 118GB。
  - 手元:
    - 採用でない 32 本の学習用の重み (`nnue_best.pt`, `nnue_final.pt`, `nnue_final.bnnq`, 約 23GB): Task 247 の 18 本, Task 242 の 2 本, Task 233 の 2 本, Task 252 の 10 本。対局に使う `eval_dirs/<名前>/nn.bin` は 32 本とも残り, `history.json` と `model_config.json` も残した。各ディレクトリに `DELETED.txt` (nn.bin の sha256 の頭つき)。
    - 判定のときの `nn.bin` の写し `work/*/gate_*/eval/nn.bin` 33 本 (約 3.8GB, どれも `eval_dirs/` と sha256 が一致)。
    - テストと速さの測りの出力 `work/task174_fast_wst/tests`, `work/task199/prof` (約 0.85GB)。
    - ゼロから育てる学習 (Task 228) の `eval_dirs/task228_base_gNNN` 129 本 (約 2.8GB)。**再開に要るものは残した**: `work/task228/keep/` の g110〜g130 (直近 20 世代の窓), `lr_state.json`, `work/task228/g129`・`g130`, `models/task228_base_g130` の重み, `eval_dirs` の g005・g020 (比べの相手)・g129・g130。
  - Xeon の HDD (`<archive>/`): 7z の 1・2 本目 (48GB, 中身はチャンク 0〜32 として SSD にあり 32 本の大きさを確かめた, Hugging Face から取り直せる, `.sha256`・`lzma2_index.tsv`・`vol/carry/` は残した), 退避してあった `binbo-shogi-data/` の models (古い学習用の重み 233 本, 62GB。対局用の nn.bin がないのは task172_C・R・W と task219_check_w256 の 4 本), caches (技巧2 系統の学習用キャッシュ 28GB), teacher (技巧2 の自己対局の教師データ 14GB), work (古い自己対局・ラベル・試し運転 48GB), eval_dirs (Task 228 の 86 世代 5.2GB), `task228_pt` (Task 228 の古い世代の重み 8.5GB)。手元の `ARCHIVED.txt` 190 個に「退避先の写しは消した」と書き足した。
  - Xeon の SSD: `work/task208` (打ち切った F208 の仕上げの対局), `work/task196` (D16_new を仕上げたときの対局), `work/task180_clock` (古い対局の生の記録), 計 約 14GB。`work/task204` (採用 eval の仕上げの対局) は残した。
- 2026-11-10 00:56 (Claude, 片付けの決まりの範囲): Task 264 の確かめの重み `work/task264/{run,conv60,fin60,gate60}` (約 3.5GB, tatara の短い学習の保存・変換したネット・仕上げの試し・書き出しの確かめ) を削除 (空き 16GB → 18GB)。強さの判定に使うものではなく, `experiments/tatara/t264_short_train.sh` と `t264_finish_smoke.sh` で 15 分ほどで作り直せる。照合の結果と記録は `logs/tatara/t264_records/` に残した。
- 2026-11-10 01:17〜01:2x (Claude, 片付けの決まりの範囲, 空き 18 → 29 GB): Task 262 (仕上げ 16 本, 計 約 18 GB を書く) が朝に自動で始まる前に空きを作った (Task 265 の Codex 1 回目の指摘)。
  - 消した (約 5 GB): `work/stream_scratch/psv-86xw3r4q` (11/7 の Task 258 の学習の読み込みの残り, 2.4 GB, 作り直せる), `work/task258/gate_*`・`work/task260/gate_*` (中の nn.bin は `eval_dirs/` と sha256 が同じ写し, 0.5 GB), `models/task258_base_c64x1-lrdecay`・`task258_fin_c64x1-lrdecay`・`task202_D16_new` の `nnue_best.pt`・`nnue_final.pt`・`.bnnq` (結果は記録済み, 2.2 GB。`eval_dirs/` の nn.bin と history.json・model_config.json は残した。各ディレクトリに `DELETED.txt`)。
  - Xeon の HDD `<archive>/binbo-shogi-data/` へ退避 (約 5.8 GB, 全ファイルの sha256 を両側で照らして一致してから手元を消した): `work/task228` (ゼロから育てる学習の続きの材料, 作者が続けるかを決めていない, ファイル 680 本 + リンク 46 本, 3.2 GB) と, 前の採用たち (`task219_F512`, `task219_D16w512`, `task205_F204`, `task200_D16w_lazy`) の `nnue_best.pt`・`nnue_final.pt`・`.bnnq` (2.6 GB)。手元には `MOVED.txt` (戻し方つき) を置き, 対局用の `eval_dirs/*/nn.bin` は手元に残した (「残すもの」は Xeon の HDD に残っている)。

## 水匠5 の公開データの巻 (Task 212, 2026-10-27)
- 7z の巻は Xeon の HDD `<archive>/public/nodchip_suisho5_depth9/` に置く (.001 と .002, 各 24.2 GB, 配布元の sha256 を `.sha256` に保存)。 **11/7 に .001 と .002 は消した** (中身はチャンクとして取り出し済み。`.sha256` は残した)。`vol/` は 7z 用の置き場で, 無い巻は中身の空いた同じ大きさのファイル。
- 中身は 1 本の LZMA2 (辞書 64 MiB) で, 展開後 256 MiB ごとに辞書を空にする区切りがある。区切りの一覧 `lzma2_index.tsv` と, 各巻の最後の区切りから巻の終わりまでの写し `vol/carry/carry_<位置>.bin` (最大 約 160 MB) があれば, **次の巻はそれより前の巻なしで展開できる**。道具 `experiments/alphazero/t212_suisho5_vol.py` (scan / carry / extract)。
- 3 本目以降を取るとき: その巻をダウンロード → `vol/` に置く → scan (前回の続きから) → carry → extract。前の巻の 7z は消してよい (目録と carry を残すこと)。
- 区切りの一覧はリポジトリにも写す (`docs/suisho5_lzma2_index.tsv`, 2 本目まで, 次は 3 本目の中の frontier から)。写しは HDD の `vol/carry/` と手元の `~/binbo-shogi-data/public/suisho5_carry/` の 2 か所 (2 本目の分 107 MB)。写しだけで展開できることは Task 212 で確かめた。
- 取り出したチャンク (6,395 万局面ずつ, 番号は通し) は Xeon の SSD `public/suisho5_chunks/` に置く (10/28 時点で 0〜31 と 32 の途中, sha256 は `docs/suisho5_chunks.tsv`)。
- 2026-11-11 04:33〜04:35 (Claude, 片付けの決まりの範囲。手元の空き 4.4GB → 15GB): ディスクの空きが 5GB を切って見張りが Task 262 の学習を止めた (02:28) ので, 次を消した。(1) `work/task261/games/` (Task 261 の生の対局 150,000 局, 5.4GB, 写し): 同じものが Xeon の `work/task261/games` にあり, 両側で名前の順につないだ中身の sha256 が一致 (`61b5c0a7…1ef305a`, 150,000 本ずつ)。戻すときは Xeon から rsync。(2) `work/task269/data/` (進行度の係数の学習用に取り出した特徴, 1.3GB) と `work/task269/games/` の 2,001 本目から先 (Xeon から写した生の対局の一部, 約 1.4GB): 係数は作り終えて記録済み (`reports/task269_progress_buckets.md` §4.1), `trainer/fit_progress.py extract` と Xeon からの写しで数分で作り直せる。頭の 2,000 局はエンジンの確かめ用に残した。(3) `models/task265_fin_tatara-c0-31x2` と `models/task266_fin_tatara-polish-c24-31` の学習用の重み (`nnue_best.pt`, `nnue_final.pt`, `nnue_final.bnnq`, 合わせて約 1.7GB): 採用でない評価関数で結果は記録済み (Task 265・266)。対局用の `nn.bin` (`eval_dirs/`) と `history.json`・`model_config.json` は残した。土台 2 本 (`task265_base_…`, `task266_base_…`) は `nn.bin` がないので消していない。各ディレクトリに `DELETED.txt` を置いた。これから: Task 262 の仕上げ 16 本の学習用の重み (約 14GB) は, 結果を記録したあとに消す。
- 2026-11-11 06:05〜06:11 (Claude, 退避。手元の空き 13GB → 19GB): Task 262 の仕上げ 16 本の `models/task262_fin_*/nnue_best.pt` (1 本 368MB, 合わせて約 5.9GB) を Xeon の HDD `<archive>/binbo-shogi-data/` の同じ相対パスへ写し, 16 本とも両側の sha256 が一致してから手元を消した (一覧 `work/task269/archive_t262_best.{local,remote}.sha`, 各ディレクトリに `ARCHIVED.txt`)。理由: 進行度で分ける案 (Task 269) の土台の学習 (約 7 時間) の途中で, また空きが 10GB を切らないようにするため。Task 262 の残りの手順 (対局と判定) はこのファイルを読まない (`history.json` と `eval_dirs/` の `nn.bin` だけ)。`nnue_final.pt`・`nnue_final.bnnq`・`history.json` は手元に残した。戻すときは rsync。Task 262 の結果を記録したあと, 採用しない腕の分は決まりどおり消す。
- 2026-11-11 13:02 (Claude, 片付けの決まりの範囲。手元の空き 17GB → 17GB 台, 約 0.7GB): `models/task266_base_tatara-polish-c24-31/` の学習の重み `nnue_best.pt` と `nnue_final.pt` (1 本 368MB)。採用でない評価関数の重みで, 道は閉じた (採用 eval に −130)。`history.json` と `model_config.json` は残した。仕上げ後の `eval_dirs/task266_fin_tatara-polish-c24-31` (答えの分かっている問いの nn.bin) は残した。作り直し方: `reports/task266_tatara_polish.md` の手順で tatara の土台から磨き直す。消した理由: Task 269 の段 2 の学習 3 本 (1 本あたり約 2GB) の前に空きを作るため。
- 2026-11-12 03:38 (Claude, 片付けの決まりの範囲。手元の空き 8.9GB → 19GB, 約 10.8GB): Task 262 の結果 (`NOT_SHOWN`) をレポートに書いたあと, 仕上げ 16 本の学習用の重み `models/task262_fin_*/nnue_final.pt`・`nnue_final.bnnq` (3 の採用でない評価関数の重み) と, 判定のときの写し `work/task262/gate_*/eval/nn.bin` 16 本 (2 の写し, `eval_dirs/` と 16 本とも sha256 が一致) を消した。対局に使う `eval_dirs/task262_*/nn.bin` と `history.json`・`model_config.json` は残した。`nnue_best.pt` は 11/11 に Xeon の HDD へ退避したものがある (各 `ARCHIVED.txt` に追記)。
- 2026-11-12 13:11 (Claude, 片付けの決まりの範囲。手元の空き 20.1GB → 28.0GB, 約 7.8GB): Task 269 の段 2 の結果 (`NOT_SHOWN`) をレポートに書いたあと, 8 本 (土台 4, 仕上げ 4) の学習用の重み `models/task269_*/nnue_best.pt`・`nnue_final.pt`・`nnue_final.bnnq` と, 書き出しの確かめの写し `work/task269/gate_task269_*/eval/nn.bin` を消した (採用でない評価関数の重み)。残したもの: 対局用の `eval_dirs/task269_*/` (nn.bin と progress.bin, 答えの分かっている問いの材料), 各モデルの history.json と model_config.json, 対局の記録。作り直し方: `reports/task269_progress_buckets.md` の手順で学習し直す (土台 1 本 約 6.4 時間)。各モデルのフォルダの ARCHIVED.txt にも書いた。
- 2026-11-13 01:02 (Claude, 片付けの決まりの範囲。手元の空き 16.4GB → 26.2GB, 約 9.7GB): Task 272 の結果 (`HALF_TIME_FAILS`) をレポートに書いたあと, 10 本 (土台 5, 仕上げ 5) の学習用の重み `models/task272_*/nnue_best.pt`・`nnue_final.pt`・`nnue_final.bnnq` と, 書き出しの確かめの写し `work/task272/gate_task272_*/eval/nn.bin` を消した (採用でない評価関数の重み)。残したもの: 対局用の `eval_dirs/task272_*/nn.bin` (答えの分かっている問いの材料), 各モデルの history.json と model_config.json, 対局の記録。作り直し方: `reports/task272_lr_half_time.md` の手順で学習し直す (1 周の土台 約 1.4 時間, 2 周 約 2.8 時間)。各モデルのフォルダの ARCHIVED.txt にも書いた。
- 2026-11-13 08:18 (Claude, 片付けの決まりの範囲。手元の空き 21.8GB → 25.7GB, 約 3.9GB): Task 273 の結果 (`NOT_SHOWN`) をレポートに書いたあと, 4 本 (土台 2, 仕上げ 2) の学習用の重み `models/task273_*/nnue_best.pt`・`nnue_final.pt`・`nnue_final.bnnq` と `work/task273/gate_task273_*/eval/nn.bin` を消した (採用でない評価関数の重み)。残したもの: 対局用の `eval_dirs/task273_*/nn.bin`, 各モデルの history.json と model_config.json, 対局の記録。作り直し方: `reports/task273_lr2x_two_epochs.md` の手順 (土台 約 2.7 時間)。各モデルのフォルダの ARCHIVED.txt にも書いた。
