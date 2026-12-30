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

- **floodgate のサイトから取った棋譜 (11/20, 作者の承認を得て)**: `~/binbo-shogi-data/floodgate_kifu/` (binbo の 79 局, CSA, 約 2MB)。取り直せる (公開の棋譜, 1 局ずつ 2 秒おき) が小さいので残す。外から取ったファイルなので, 読む道具は別の場所に置き `python3 -I` で動かす。

## 置き場所 (ディスクごと, 2026-11-07 時点。11/19 に SATA の SSD 1TB を足した)

- **11/19 から, 手元の `~/binbo-shogi-data` は, 足した SSD 1TB の上の `binbo-shogi-data/` へのシンボリックリンク** (作者の依頼で, 移せるものは全部 1TB の方へ移した)。パスは前と同じなので, スクリプトも `scripts/env.sh` もそのまま動く。SSD は fstab で UUID 指定・`nofail` なので, つながらずに起動すると `~/binbo-shogi-data` の先がなくなる (venv も cargo も止まる)。そのときは `findmnt` で SSD のマウントを見る。
- 公開データの 7z の巻と carry は, 同じ SSD の `suisho5_vols/` (`~/binbo-shogi-data` の外。11/19 から。取り出しが済んだ巻は決まり 4 で消す)。

| マシン | ディスク | 使い方 | 空き (11/7 の片付けのあと) |
|---|---|---|---|
| 手元 14700KF | SATA の SSD 256 GB (`/`, Linux) | `~/binbo-shogi-data/` とリポジトリ | 約 43 GB |
| 手元 14700KF | **SATA の SSD 1 TB (WD Blue, ext4, 11/19 に足した)** | `binbo-shogi-data/` 全部 (`~/binbo-shogi-data` はここへのリンク) と, 公開データの巻 `suisho5_vols/` | 約 916 GB (11/19 の移す前) |
| 手元 14700KF | ~~外付けの USB メモリ 118 GB~~ (11/19 から使わない: チャンク 2〜15・33〜64 は Xeon から SSD に写した) | 以下は 11/19 までの記録 (FAT32 なので 1 ファイル 4 GB まで)。公開データのチャンク 2〜15 (11/2 に置いた, 34 GB, 本体に置けなかった分。11/7 に 14 本とも sha256 が `docs/suisho5_chunks.tsv` と一致。学習が読む, `experiments/alphazero/t242_wide_c32.py` の `EXT_DIR`) | 約 85 GB |
| 手元 14700KF | NAS (CIFS) | 11/23 から, 作者の承認を得て, しばらく使わないデータの置き場に使う。885GB のうち空き 772GB (11/23)。再起動のあと自動でつながる設定かは未確認。binbo は NAS の中の `binbo-archive/` だけを使う。つないだ直後の測り: 1GiB の書き込み 60 MiB/秒, 読み出し 91 MiB/秒, 指紋は一致。11/2 の測りでは書き 52〜62・読み 107〜111 MiB/s, 試しの書き込みの途中で 1 度切れた。写したら指紋 (sha256) を照らしてから手元を消す。学習は NAS から直接は読まない | 約 770 GB (11/7 の時点) |
| 手元 14700KF | **USB の外付け HDD 1 TB (ext4, 11/29 に足した。作者の承認を得て中身を消し, binbo 専用に作り直した)** | binbo が自由に使ってよい。空き 916GB (11/29)。fstab は `nofail` なので, つないでいないときはマウントの場所は空のフォルダに見える: **書く前に `findmnt` でマウントを確かめる** (確かめずに書くと起動ディスクに入る)。USB の HDD で遅い (12/12 の測り: 読み 46 MB/s, 書き 17 MB/s) ので, 主には退避 (古い重み, 済んだ実験の記録, 取り直しに時間のかかるデータの控え) に使う。**学習のデータは, 次を全部満たすときだけ置いて読んでよい (12/12, 作者)**: (1) 学習器が先読み (`--chunk-ahead`) で読み, 学習が要る読みの速さが HDD の読みより十分遅い (目安: 半分以下。1536 の土台は約 9.4 MB/s) / (2) 事前登録に HDD から読むことと, 起動のたびの全部の読み (179 GB で約 1 時間) の時間を書く / (3) 実行中に読みの待ち (`prepare` の秒) を見張り, 待ちが続いたら止めて報告する。**対局が読むもの (エンジン, 評価関数, 定跡) と, 読みが毎秒 20 MB を超えるもの・ばらばらの場所を読むものは置かない** | |
| Xeon | SSD (`<worker>/binbo-work/data`) | 判定の eval_dirs, 採用 eval の仕上げの対局 `work/task204`, `work/task261` (公開データのチャンクは 12/26 に消した。写しは NAS) | 約 183 GB (12/26) |
| Xeon | HDD (`<archive>`) | 退避, 公開データの 7z の置き場と区切りの一覧・carry | 約 266 GB |

**空きの測り直し (2026-12-21, `df` の値。単位は GiB)**:

| ディスク | 大きさ | 空き | 使用 |
|---|---|---|---|
| 手元の SSD 1 TB (`binbo-shogi-data/` 全部) | 916 | **13** | 99% |
| 手元の SSD 256 GB (`/`) | 234 | 101 | 55% |
| 手元の USB の外付け HDD 1 TB (binbo 専用) | 916 | 582 | 37% |
| NAS (binbo はその中の 1 つの置き場だけを使う) | 885 | 365 | 59% |
| Xeon の SSD | 434 | 28 (12/26 にチャンクを消して 183) | 94% (12/26 は 56%) |
| Xeon の HDD | 947 | 207 | 79% |

- 合わせて空き 約 1.3 TB。ただし学習が読む速い置き場 (手元の SSD 1 TB, Xeon の SSD) は少なく, 空きの大半は HDD と NAS。
- 手元の SSD 1 TB の大きいもの (`du`, GiB): `work/relabel_dl15b` 284, `work/task294` 142, `work/task298` 110, `models` 43, `work/task295` 38, `teacher/dlsuisho15b_unique` 37, `work/task328` 34, `work/kaggle_npu` 33, `eval_dirs` 32。
- ノート (Dell) と古い USB メモリは置き場に数えない。

**手元の SSD から外付けの HDD へ移す候補 (下調べ, 2026-12-21, 作者の依頼で。この時点ではまだ何も移していない)**:
どれも結果を報告し終えた実験のもので, 今動いている仕事 (AobaZero の値付け: `relabel_dl15b/r1`・`r2` を読む) と, 12/26 からの Kaggle の続き (`task331_kaggle`, もう外付けの HDD) は読まない。どのプロセスも開いていないことを `/proc/*/fd` で見た。

| 置き場 | GiB | 中身 | 作り直せるか |
|---|---|---|---|
| `work/task298/dk/` | 110 | Task 298 の学習データ (DL 水匠 15b の値の 6 本) | できる (`make_dk6.py`) |
| `work/relabel_dl15b/cut3000/kaggle/` | 49 | 3000 超の行の付け直しで Kaggle に上げた組 k01〜k08 (結果は `out/` に入り済み) | できる (`make_cut_bundle.py`) |
| `work/task295/dk/` | 37 | Task 295 の学習データ (2 本) | できる (`make_dk.py`) |
| `work/task328/data/` | 30 | 4 億行の組 `dk.bin`・`av.bin` (Task 332 の判定まで済み) | できる (`make_t328.py`) |
| `work/kaggle_npu/` の `k2_data`・`k2_bundle`・`k3_bundle` | 26 | NPU の網の Kaggle の学習の組 (K3 の判定まで済み) | できる |
| `work/task294/full/dec/` | 23 | 重複をまとめたときの決めの配列 (`full_thin.bin` を作り直すのに要る) | 作り直しは重い |

- 合わせて 約 275 GiB。移すと SSD の空きは 約 13 → 288 GiB, 外付けの HDD は 582 → 約 307 GiB。
- 移し方の案: `ionice -c3` で 1 つずつ写し, 両側の sha256 が一致してから元を消し, 元の場所に外付けの HDD へのリンクを置く (`work/task332/data8` と同じ形。道具の道は変わらない)。
- SSD に残すもの: `relabel_dl15b/r1`・`r2` (値付けが読む), `task294/thin-both/full_thin.bin` (全部のデータの元, 次のデータ作りが読む), `relabel_dl15b/cut3000/out/` (付け直しの結果), `models/`, `eval_dirs/`, `teacher/`, `work/task331/`。

## 片付けの決まり (2026-11-07, 作者の依頼)

残すのは, 採用 eval に要るものと研究に要るもの。キャッシュ・学習の途中の重み・取り直せるものは消し, 記録は git に残す。消したものは戻らないので, 下の「残すもの」に当たらないことを毎回確かめる。
- **Xeon の共有メモリの残り (12/11, 作者)**: Xeon の `/dev/shm` の `sf_*` (binbo の利用者が持ち主, エンジンが評価関数の重みを対局どうしで分け合うために置くメモリ上のファイル) は, 対局が全部終わり Xeon で binbo のエンジンが動いていないことを確かめたうえで, 毎回消してよい。ほかの持ち主のファイル, `sf_` で始まらない名前, 0 バイトの `sfshm_*` には触らない。判定の道具は対局のあとにこれをする (新しい道具から)。 実施の記録: 12/12 06:34 に Claude が Xeon で binbo のエンジンが 0 本なのを `/proc` で確かめて 4 個 482 MB を消した (仕上げの作り直しの判定のあと)。


### 残すもの (Claude は消さない)
- **採用 eval とその前の版**:
  - 採用 eval と前の採用の重み一式 (`models/`) と `eval_dirs/`: `task279_fin_c64x4-fx` (採用, 11/19〜), `task260_fin_c64x2-lrdecay` (11/11〜11/19), `task247_fin_c0-31-lrdecay` (11/7〜11/11), `task219_F512`, `task205_F204` (3 つ前まで残す)。その土台 `task279_base_c64x4-fx`, `task260_base_c64x2-lrdecay`, `task247_base_c0-31-lrdecay`, `task219_D16w512`, `task200_D16w_lazy` と, 仕上げの自己対局を作った `task202_D16_new`。
  - 対局用のエンジンとビルドの記録 (`engines/`), `venv/`, `cargo/`。
  - 採用 eval の教師データの写しを 1 つ以上: 公開データのチャンク 0〜31 と 33〜64 (**12/26 から, 全部そろった写しは NAS の 1 か所だけなので消さない**。手元には 0 と 1 だけ。Xeon の SSD の写しは 12/26 に消した。それまでの経緯: 手元の写しは 11/19 に USB メモリから SSD へ移し (USB メモリはそれから使っていない), 11/24 にチャンク 2 から先は退避用の置き場 (NAS) へ移した), 仕上げのデータ (手元の `work/task204/cache*`, `caches/public_suisho5_val7m*`, Xeon の `work/task204` の生の対局と葉)。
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

### 消すかを作者が決めるもの
- 上の「残すもの」に当たるもの。
- 続けるかどうかを作者が決めていない系統の材料 (例: ゼロから育てる学習 Task 228 の続きの材料)。
- 1 回で 100 GB を超える削除。
- 迷ったとき。

### 手順
1. 読んでいるジョブがないかを見る (待ち行列 `work/queue/*/running`, 動いているプロセス, 錠のファイル)。
2. 「残すもの」と照らす。写しを消すときは両側の sha256 を比べる。**その前に, 両側が別の実ファイルであること (どちらもシンボリックリンクでなく, `stat -L -c %i` の番号が違う) を見る** (11/19: c000・c001 がリンクだったのに気づかず, 同じファイルどうしを比べて実体を消した。Xeon から戻した)。
3. 消したディレクトリには `DELETED.txt` (いつ, 何を, なぜ, 作り直し方) を残す (名前の一覧が変わらないように。中身を全部消すときはディレクトリごと消してよい)。
4. このファイルの「片付けの記録」に 1 項 (いつ, 何を, 大きさ, なぜ, 作り直し方) を足してコミットする。作者には次の報告でまとめて伝える。
- いつ: 手元の空きが 30 GB を切ったとき, 大きな学習やダウンロードの前, タスクの結果を記録したあと。
- 消す前に, NAS・外付けの HDD・Xeon の HDD へ退避する方が安く済むなら, それでもよい。

## 片付けの記録
- 2026-10-22 (作者承認): 結果を報告済みの中間データを削除 (約 21.6GB, 空き 6.1GB → 28GB)。
  `work/task163/{cache,cache_compact,novel}` (付け直したラベル `novel_labels` と道具の記録 `relabel` は残す), `work/task160` (task154 と task159 から作り直せる),
  `work/task162`, `work/task146_full`, `work/task149_dryrun` (広いネットの専用ビルドのエンジンを含む, Task 149 の手順で作り直せる), `work/task144_dryrun`。
  モデル (`models/`, `eval_dirs/`) と自己対局の本体 (`work/task154`, `work/task159`) は残した。
- 2026-10-23 (作者承認): 水匠5 の生徒の学習用データ (`caches/public_suisho5_train64m` 19GB と `_compact` 9.3GB, 特徴の番号を展開したもの) を削除 (空き 8.2GB → 36GB)。
  元データ `public/nodchip_suisho5_depth9/train_first64m.bin` (2.56GB, PackedSfenValue 6,395 万局面) は残したので, Task 144 の道具 (静止局面への置き換え → 学習用へ変換 → compact) で作り直せる (ダウンロード不要, CPU で 1 時間前後の見込み)。
  軽い仕上げに使う `caches/public_suisho5_val7m` と compact は残した。
- 2026-10-24 (作者承認, 土台を水匠5 の生徒にする決定のあと): 技巧2 の系統の学習用の素材を **Xeon の HDD へ退避** (消していない, 約 46GB, 手元の空き 22GB → 65GB)。
  退避先 `<archive>/binbo-shogi-data/` (`ssh <worker>`, 作者が binbo 用に作った場所)。手元と同じ相対パスで置いた。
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

- 2026-11-17 14:28 (Claude, 片付けの決まりの範囲。手元の空き 8.2GB → 14GB, 約 6GB): 学習器が止められたときに残った復号の一時ファイル `work/stream_scratch/psv-*` 4 つ (11/12 の 61MB, 11/17 13:09 の 2.4GB = ディスクの見張りに止められた測りの残り, 14:27 の 2.4GB = 止めた見張りの学習の残り, 空のもの 1 つ。動いている学習器がないのを確かめてから) と, 途中で止めた見張りの土台の途中保存 `models/task277_base_e3-fused-s1/` (1.1GB, Task 277 の 1 回目。`reports/task277_fused_check.md` §6)。どれも流し直せば作り直せる。
- 2026-11-17 23:22 (Claude, 片付けの決まりの範囲。手元の空き 8.9GB → 15GB, 約 5.2GB): 結果を記録し終えた 6 本 (`models/task274_{base,fin}_e3-s{1,2}`, `models/task277_{base,fin}_e3-fx-s1`) の学習用の重み (`nnue_best.pt`, `nnue_final.pt`, `nnue_final.bnnq`)。採用でない評価関数の重み (決まりの 3)。対局用の `eval_dirs/<名前>/nn.bin` と `history.json`・`model_config.json` は残した。各ディレクトリに `DELETED.txt`。空きが新しい仕事を止める線 (10GB) を下回っていて, 別の実験の正解づくり (約 1.7GB) の前に空けた。作り直し: `docs/MODELS.md` の作り方で学習し直す (速い学習器で 1 本 約 1.5 時間)。
- 2026-11-18 00:29 (Claude, 片付けの決まりの範囲。手元の空き 14GB → 17GB, 約 3GB): Task 278 の結果を記録したあと, `models/task277_{base,fin}_e3-fx-s2` の学習用の重み (決まりの 3, 約 1.75GB。`DELETED.txt` あり) と, 判定のときの `nn.bin` の写し `work/task27{4,5,7}/gate_*/eval/nn.bin` 10 本 (決まりの 2, どれも `eval_dirs/` と sha256 が一致するのを確かめてから, 約 1.2GB)。Task 279 の学習 (山で約 4.75GiB) と別の実験の正解づくり (約 2.1GB) の前に空けた。
- 2026-11-24 18:06 (Claude, 作者の承認を得て):
  - **NAS に移して手元から消した**: 水匠 5 の公開データを取り出したチャンク `public/suisho5_chunks/suisho5_c002.bin`〜`suisho5_c123.bin` と `suisho5_c124.partial.bin` (123 個, 約 315GB)。写しは NAS の `binbo-archive/suisho5_chunks/` (125 個すべて。c000 と c001 も入れた)。1 個ずつ, NAS に書いたものを NAS から読み直して sha256 を取り, `docs/suisho5_chunks.tsv` と同じであることを確かめてから, 手元を消した (消す前に, 大きさ・リンクでないこと・NAS 側の確認済みの印 `.ok` も見た)。1 個ごとの記録は NAS の同じ場所の `move.log`。写しは 13:43〜16:19 (道具は git の外), 消したのは 15:11・16:06・18:06 の 3 回。最後の 1 個は名前が `.partial.bin` で道具が見つけられず, 18:06 に手で同じ手順で写した。
  - **手元に残したもの**: `suisho5_c000.bin` と `suisho5_c001.bin` (`public/nodchip_suisho5_depth9/train_{first,second}64m.bin` とリンクでつながっている。11/19 に誤って消した組), 一覧 `chunks.tsv`, 置き場の覚え書き `ARCHIVED.txt`。
  - なぜ: 全データで作る土台はもうできていて (重複を除き勝負のついた局面を外した行は `work/task294/thin-both/` に残してある), 元のチャンクを読むのは作り直すときだけ。手元の SSD を次の大きい土台のために空けた。空き 65〜74GB (13:29) → 257GB (18:06)。
  - 戻し方: NAS から写して (全部で約 1.5 時間, 毎秒 70MB ほど) sha256 を `docs/suisho5_chunks.tsv` と照らす。NAS から直接は学習しない。NAS を失ったときは公開元から取り直す (7z の巻 8 本 × 24.2GB と取り出しで半日ほど。下の「水匠5 の公開データの巻」)。(12/26 追記: Xeon の SSD にあった 0〜64 の写しは消した。)
- 2026-12-11 23:1x (Claude, 片付けの決まりの「取り直せるもの」): Task 325 の学習のデータ `work/task325/data/c.bin`・`m.bin` (16 GB ずつ, 32 GB)。学習は済み, C は使い回しで学習に読まず, どちらも `make_t325.py build` (約 1 時間) で同じ sha256 に作り直せる (`data.json` は残した)。データの SSD の空き 71 GB → 約 101 GB。
- 2026-12-26 16:18 (Claude, 作者の承認を得て。Xeon の SSD の空き 28GB → 183GB, 約 156GB):
  - **消した**: Xeon の SSD の `public/suisho5_chunks/` の `.bin` 66 本 (チャンク 0〜31・33〜64 と, 途中までの `suisho5_c032.partial.bin`・`suisho5_c065.partial.bin`)。一覧 `chunks.tsv` と `7z_stderr.log` は残した。
  - **消す前に確かめたこと**: NAS の写し 0〜65 の 66 本を NAS から読み直し, sha256 が `docs/suisho5_chunks.tsv` と全部一致。途中までの 2 本は, NAS の完全な 32・65 の先頭と sha256 が一致。Xeon で開いているプロセスとリンクは無かった。
  - 戻し方: NAS から写して sha256 を `docs/suisho5_chunks.tsv` と照らす (Xeon で前に使った道具で読ませるときも, 先に写しが要る)。NAS を失ったら公開元から取り直す。

## 水匠5 の公開データの巻 (Task 212, 2026-10-27)
- 7z の巻は Xeon の HDD `<archive>/public/nodchip_suisho5_depth9/` に置く (.001 と .002, 各 24.2 GB, 配布元の sha256 を `.sha256` に保存)。 **11/7 に .001 と .002 は消した** (中身はチャンクとして取り出し済み。`.sha256` は残した)。`vol/` は 7z 用の置き場で, 無い巻は中身の空いた同じ大きさのファイル。
- 中身は 1 本の LZMA2 (辞書 64 MiB) で, 展開後 256 MiB ごとに辞書を空にする区切りがある。区切りの一覧 `lzma2_index.tsv` と, 各巻の最後の区切りから巻の終わりまでの写し `vol/carry/carry_<位置>.bin` (最大 約 160 MB) があれば, **次の巻はそれより前の巻なしで展開できる**。道具 `experiments/alphazero/t212_suisho5_vol.py` (scan / carry / extract)。
- 3 本目以降を取るとき: その巻をダウンロード → `vol/` に置く → scan (前回の続きから) → carry → extract。前の巻の 7z は消してよい (目録と carry を残すこと)。
- **11/19 に全部そろった**: 5〜8 本目を手元に取り (Hugging Face, sha256 は API の値で照合), 区切りを最後まで読み (`end`, 1,192 か所), チャンク 66〜123 と最後の端 124 (6,310 万 6,415 局面) を取り出した。32 は 2 本目を取り直して埋め (途中まで取ってあった分と頭が一致, 続けて取り出した 33 が今の 33 と同じ), 65 は前の途中までの分と 4 本目の carry からの読み直しをつないだ (つなぐ道具で: 重なる 1 億バイトが一致, 続きが 66 の頭と一致)。**チャンクは 0〜123 の 124 本 + 124 の端で, 合わせて 7,992,906,415 局面** (`docs/suisho5_chunks.tsv`, 125 行。新しい 60 本はディスクから読み直して sha256 一致)。置き場所は手元の SSD `~/binbo-shogi-data/public/suisho5_chunks/`。取り出しが済んだ巻 (2・3・5〜8) は決まり 4 で消し, 区切りの一覧と carry と `.sha256` は手元の SSD の `suisho5_vols/` に残した (一覧の写しは `docs/suisho5_lzma2_index.tsv`)。
- 区切りの一覧はリポジトリにも写す (`docs/suisho5_lzma2_index.tsv`, 2 本目まで, 次は 3 本目の中の frontier から)。写しは HDD の `vol/carry/` と手元の `~/binbo-shogi-data/public/suisho5_carry/` の 2 か所 (2 本目の分 107 MB)。写しだけで展開できることは Task 212 で確かめた。
- 取り出したチャンク (6,395 万局面ずつ, 番号は通し) は Xeon の SSD `public/suisho5_chunks/` に置く (10/28 時点で 0〜31 と 32 の途中, sha256 は `docs/suisho5_chunks.tsv`)。**12/26 に Xeon の写しは消した。今の置き場は NAS の `binbo-archive/suisho5_chunks/` (0〜124)**。
- 2026-11-11 04:33〜04:35 (Claude, 片付けの決まりの範囲。手元の空き 4.4GB → 15GB): ディスクの空きが 5GB を切って見張りが Task 262 の学習を止めた (02:28) ので, 次を消した。(1) `work/task261/games/` (Task 261 の生の対局 150,000 局, 5.4GB, 写し): 同じものが Xeon の `work/task261/games` にあり, 両側で名前の順につないだ中身の sha256 が一致 (`61b5c0a7…1ef305a`, 150,000 本ずつ)。戻すときは Xeon から rsync。(2) `work/task269/data/` (進行度の係数の学習用に取り出した特徴, 1.3GB) と `work/task269/games/` の 2,001 本目から先 (Xeon から写した生の対局の一部, 約 1.4GB): 係数は作り終えて記録済み (`reports/task269_progress_buckets.md` §4.1), `trainer/fit_progress.py extract` と Xeon からの写しで数分で作り直せる。頭の 2,000 局はエンジンの確かめ用に残した。(3) `models/task265_fin_tatara-c0-31x2` と `models/task266_fin_tatara-polish-c24-31` の学習用の重み (`nnue_best.pt`, `nnue_final.pt`, `nnue_final.bnnq`, 合わせて約 1.7GB): 採用でない評価関数で結果は記録済み (Task 265・266)。対局用の `nn.bin` (`eval_dirs/`) と `history.json`・`model_config.json` は残した。土台 2 本 (`task265_base_…`, `task266_base_…`) は `nn.bin` がないので消していない。各ディレクトリに `DELETED.txt` を置いた。これから: Task 262 の仕上げ 16 本の学習用の重み (約 14GB) は, 結果を記録したあとに消す。
- 2026-11-11 06:05〜06:11 (Claude, 退避。手元の空き 13GB → 19GB): Task 262 の仕上げ 16 本の `models/task262_fin_*/nnue_best.pt` (1 本 368MB, 合わせて約 5.9GB) を Xeon の HDD `<archive>/binbo-shogi-data/` の同じ相対パスへ写し, 16 本とも両側の sha256 が一致してから手元を消した (一覧 `work/task269/archive_t262_best.{local,remote}.sha`, 各ディレクトリに `ARCHIVED.txt`)。理由: 進行度で分ける案 (Task 269) の土台の学習 (約 7 時間) の途中で, また空きが 10GB を切らないようにするため。Task 262 の残りの手順 (対局と判定) はこのファイルを読まない (`history.json` と `eval_dirs/` の `nn.bin` だけ)。`nnue_final.pt`・`nnue_final.bnnq`・`history.json` は手元に残した。戻すときは rsync。Task 262 の結果を記録したあと, 採用しない腕の分は決まりどおり消す。
- 2026-11-11 13:02 (Claude, 片付けの決まりの範囲。手元の空き 17GB → 17GB 台, 約 0.7GB): `models/task266_base_tatara-polish-c24-31/` の学習の重み `nnue_best.pt` と `nnue_final.pt` (1 本 368MB)。採用でない評価関数の重みで, 道は閉じた (採用 eval に −130)。`history.json` と `model_config.json` は残した。仕上げ後の `eval_dirs/task266_fin_tatara-polish-c24-31` (答えの分かっている問いの nn.bin) は残した。作り直し方: `reports/task266_tatara_polish.md` の手順で tatara の土台から磨き直す。消した理由: Task 269 の段 2 の学習 3 本 (1 本あたり約 2GB) の前に空きを作るため。
- 2026-11-12 03:38 (Claude, 片付けの決まりの範囲。手元の空き 8.9GB → 19GB, 約 10.8GB): Task 262 の結果 (`NOT_SHOWN`) をレポートに書いたあと, 仕上げ 16 本の学習用の重み `models/task262_fin_*/nnue_final.pt`・`nnue_final.bnnq` (3 の採用でない評価関数の重み) と, 判定のときの写し `work/task262/gate_*/eval/nn.bin` 16 本 (2 の写し, `eval_dirs/` と 16 本とも sha256 が一致) を消した。対局に使う `eval_dirs/task262_*/nn.bin` と `history.json`・`model_config.json` は残した。`nnue_best.pt` は 11/11 に Xeon の HDD へ退避したものがある (各 `ARCHIVED.txt` に追記)。
- 2026-11-12 13:11 (Claude, 片付けの決まりの範囲。手元の空き 20.1GB → 28.0GB, 約 7.8GB): Task 269 の段 2 の結果 (`NOT_SHOWN`) をレポートに書いたあと, 8 本 (土台 4, 仕上げ 4) の学習用の重み `models/task269_*/nnue_best.pt`・`nnue_final.pt`・`nnue_final.bnnq` と, 書き出しの確かめの写し `work/task269/gate_task269_*/eval/nn.bin` を消した (採用でない評価関数の重み)。残したもの: 対局用の `eval_dirs/task269_*/` (nn.bin と progress.bin, 答えの分かっている問いの材料), 各モデルの history.json と model_config.json, 対局の記録。作り直し方: `reports/task269_progress_buckets.md` の手順で学習し直す (土台 1 本 約 6.4 時間)。各モデルのフォルダの ARCHIVED.txt にも書いた。
- 2026-11-13 01:02 (Claude, 片付けの決まりの範囲。手元の空き 16.4GB → 26.2GB, 約 9.7GB): Task 272 の結果 (`HALF_TIME_FAILS`) をレポートに書いたあと, 10 本 (土台 5, 仕上げ 5) の学習用の重み `models/task272_*/nnue_best.pt`・`nnue_final.pt`・`nnue_final.bnnq` と, 書き出しの確かめの写し `work/task272/gate_task272_*/eval/nn.bin` を消した (採用でない評価関数の重み)。残したもの: 対局用の `eval_dirs/task272_*/nn.bin` (答えの分かっている問いの材料), 各モデルの history.json と model_config.json, 対局の記録。作り直し方: `reports/task272_lr_half_time.md` の手順で学習し直す (1 周の土台 約 1.4 時間, 2 周 約 2.8 時間)。各モデルのフォルダの ARCHIVED.txt にも書いた。
- 2026-11-13 08:18 (Claude, 片付けの決まりの範囲。手元の空き 21.8GB → 25.7GB, 約 3.9GB): Task 273 の結果 (`NOT_SHOWN`) をレポートに書いたあと, 4 本 (土台 2, 仕上げ 2) の学習用の重み `models/task273_*/nnue_best.pt`・`nnue_final.pt`・`nnue_final.bnnq` と `work/task273/gate_task273_*/eval/nn.bin` を消した (採用でない評価関数の重み)。残したもの: 対局用の `eval_dirs/task273_*/nn.bin`, 各モデルの history.json と model_config.json, 対局の記録。作り直し方: `reports/task273_lr2x_two_epochs.md` の手順 (土台 約 2.7 時間)。各モデルのフォルダの ARCHIVED.txt にも書いた。
- 2026-11-19 12:43 (Claude, 作者の依頼で, 移せるものを全部 SSD 1TB へ移し, 要らないデータを消した):
  - 消した: `work/task261/{cache,cache_compact,qs}` (5.9GB, 終わった系統 Task 262 の材料, 元の対局は Xeon), `models/task275_{base,fin}_c64x3-lrdecay` の学習用の重み (約 1.75GB, `DELETED.txt`), `work/task279/gate_*/eval/nn.bin` (eval_dirs と同じ写し)。
  - **誤って消して戻したもの**: `public/nodchip_suisho5_depth9/train_{first,second}64m.bin` を c000・c001 の写しと見て消したが, c000・c001 の方がそれらへのリンクだった (同じファイルどうしを比べていた)。ほかの作業で気づき, Xeon から c000・c001 を実ファイルで戻して sha256 一致を確かめた (10:31)。手順 2 に「リンクでないかを見る」を足した。
  - 移した: `~/binbo-shogi-data` 全部を SSD へ (rsync, 中身をチェックサムで照らして一致してから元を消した。手元の空き 13GB → 109GB)。USB メモリにあったチャンク 2〜15・33〜64 は Xeon から SSD へ写した (sha256 一致)。
  - 公開データの巻: 2・3・5〜8 本目を使ってチャンクを取り出したあと消した (計 約 136GB, 取り直せる。sha256 と区切りの一覧と carry は残す)。
- 2026-11-23 09:41 (Claude, 片付けの決まり: 取り直せる途中のファイル):
  - 消した: `work/task294/full/keys/` (164GB, 125 個)。全データの重複を除く道具の 1 段目が書く, 行ごとの指紋。2 段目 (どの行を残すか) が終わって封 (`dec/seal.json`) が済んだので, 3 段目 (書き出し) には要らない。消した理由は, 書き出しの出力 (128〜183GB) の置き場所を空けるため (空き 205GB → 369GB)。作り直し方: 同じ道具の `scan` の段 (約 27 分)。同じ日の 08:59 に, 2 段目の途中の出力 `work/task294/full/dec/` (約 9GB, 古いコードで作った分) も消して流し直した (`reports/task294_thin_full.md` §8)。
- 2026-11-23 11:01 (Claude, 片付けの決まり: 採用でない方の, 取り直せるデータ):
  - 消した: `work/task294/thin-dedup/` (183GB: 全データで重複を除いただけのデータ `full_thin.bin` と記録 `full.json`)。全データの段で作るデータは判定で「両方かけたデータ」(`work/task294/thin-both/`, 128GB) に決まり, こちらは使わない。判定を待つ間に両方を先に書き出してあった。作り直し方: 同じ道具の `write` の段を `--keep 956794/1000000 --res0 596680219:94f7311b…` で (約 43 分。どの行を残すかの結果 `work/task294/full/dec/` 約 24GB は残してある)。空き 80GB → 247GB。
- 2026-11-30 04:52 (Claude, 片付けの決まり: 取り直せるデータの退避。SSD の空きが 35GB まで減ったため):
  - **外付けの HDD に移して手元から消した**: 判定の済んだ実験の学習データ 4 本, 計 約 55GB。写したあと sha256 を両側で照らし, HDD 側をキャッシュを通さずに読み直して一致を確かめた。元のデータから作り直せる。
  - 空き: SSD 35GB → 87GB。
- 2026-11-30 22:18 (Claude, 片付けの決まり: 学習が読まないデータの退避。SSD の空きが 40GB まで減ったため):
  - **外付け HDD に移して手元から消した**: 値と指し手の付け直しの 2 回目の出力 (局面は水匠5 の公開データ (MIT), 値と指し手は DL 水匠 15b のモデルで自分で付け直したもの。出どころとライセンスの状態は `docs/USED_COMPONENTS.md`) のうち, 指し手の上位 8 手のファイル `work/relabel_dl15b/r2/part_0000.pol`〜`part_0439.pol` の 440 個, 計 約 66GB → 外付け HDD の `binbo-shogi-data/work/relabel_dl15b/r2/` (手元と同じ相対パス)。先頭の 170 個は 21:32, 残りの 270 個は 22:18 に消した。
  - 確かめ: 1 個ずつ, 手元の sha256 と, HDD 側をキャッシュを通さずに読み直した sha256 が一致, 大きさも同じ (440 個とも。記録 `~/binbo-shogi-data/logs/move_r2_pol_to_hdd_20261130-210603.log` の `OKPOL` の行と `MOVEPOL_VERIFIED n=440`)。
  - 手元に残したもの: 値つきの行 `part_*.bin` 440 個と記録 `part_*.json` (学習と比べの道具が読む), 1 回目の出力 `r1/` の全部 (指し手のファイルを小さい網の実験の道具が読む)。指し手のファイルを学習に使うときは HDD から読むか SSD に戻す。
  - 空き: SSD 40GB → 80GB, HDD 800GB。
- 2026-12-04 19:15 (Claude, 作者の承認を得て。SSD の空き 50GB → 282GB, 約 232GB):
  - 消した (学習データ, 結果を記録し終えた小さい枠の比べのもの。元の公開データと道具から作り直せる): 重複を除く・勝負のついた局面を外す比べ (Task 290・292) の 3 本 `work/task290/slice/slice_{all,cut,dedup}.bin` と行ごとの指紋 `keys/` (計 約 109GB), 両方かけた比べ (Task 293) の `work/task293/slice_both.bin` (約 17GB), 自分で付け直した値の小さい枠の比べ (Task 311) の `work/task311/data/{s5,dk}.bin` (約 30GB。全データの付け直しの出力から `experiments/teacher_dl/make_t311.py` で取り出し直せる)。記録 (`finish.json`, `scan.json`, `both.json`, `data.json`, sha256 入り) とレポートは残した。各置き場に `DELETED.txt`。
  - 消した (採用でない評価関数の学習用の重み `nnue_best.pt`・`nnue_final.pt`・`nnue_final.bnnq`, 決まりの 3): Task 282・283・285・287 の 8 本, Task 289 の 12 本, Task 290・292・293 の 28 本, Task 311 の 8 本 ほか, 計 76 本・約 66GB。対局用の `eval_dirs/<名前>/nn.bin` は 76 本ともあることを確かめてから消し, `history.json` と `model_config.json` は残した。各ディレクトリに `DELETED.txt` (nn.bin の sha256 の頭つき)。
  - 残した: 今の採用と前の採用たち, 判定を待っている評価関数, 流れている同じ持ち時間の指し比べが使う形の実験の評価関数 (Task 305・307・309・313) の学習用の重み。値を付け直した生の出力と全データの行 (読んでいないものは, 対局が終わってから外付けの HDD へ移す予定)。
  - 確かめ: 消す前に, 消す置き場を開いているプロセスが無いこと, 流れている仕事と事前登録済みの仕事の道具がこれらの道を読まないことを見た。
- 2026-12-11 03:01 (Claude, 片付けの決まりの 1 = 作り直せる途中のもの。SSD の空き 154GB → 192GB, 約 38GB): 新しい局面の段 1c の途中のもの `work/new_positions_s1c/` の置き換えた 64 ファイル `qs/f*.bin`, 索引 `idx/{h1,h2,in_old}.npy`, まとめた出力 `dd/full_thin.bin`, まとめの決まり `mf/dec/r*.npy` を消した。最後の 1 本 `final/` と小さい記録の JSON は残した (`DELETED.txt`)。結果は段 1c の結果の JSON と新しい局面の計画 (12/10 の版) §9.1 に写したあと。消す前に段の錠 (`.run.lock`) が空いていること, 段 1d は `final/` だけを読むことを見た。作り直しは段 1c の実行役をもう一度流す (約 2 時間)。取得した元の 64 ファイル (`public/tanuki_nnue_pytorch_20240730_1/`) は消していない。
- 2026-12-21 00:12〜04:17 (Claude, 作者の依頼で SSD から外付けの HDD へ移した。消してはいない。SSD の空き 13GB → 228GB, HDD の空き 582GB → 307GB):
  - 移した 8 か所: `work/task298/dk` (110GB), `work/relabel_dl15b/cut3000/kaggle` (49GB), `work/task295/dk` (37GB), `work/task328/data` (30GB), `work/kaggle_npu/{k2_data,k2_bundle,k3_bundle}` (各 9GB), `work/task294/full/dec` (23GB)。行き先は `<archive>/` の同じ相対パスで, 元の場所には行き先へのリンクを置いた (読む道具はそのまま動く)。
  - 確かめ: 1 か所ずつ, 開いているプロセスが無いことを見てから `ionice -c3` で写し, 両側の sha256 の一覧を照らして一致してから元を消した (8 か所とも `VERIFIED`, 失敗 0。実行役は `~/binbo-shogi-data/work/storage_move_20261221/move.sh`, ログは `~/binbo-shogi-data/logs/storage_move_20261221-001235.log`)。
  - 空きが見込み (約 290GB) より約 60GB 少なかったわけ: `cut3000/kaggle` の 125 ファイル (約 48GB) は `cut3000/src` の, `kaggle_npu` の束の一部 (約 11GB) は `k1_data`・`k3_data` などのハードリンクだった。写しはリンクを保たない (`rsync -a`, `-H` なし) ので, HDD には別のファイルとして増え, SSD の側は元の名前が残って空かなかった。中身はどちらも同じ。次に移すときは, 先に `find -links +1` でハードリンクを見て, 束ねて移すか `-H` を付ける。
  - 残したもの (SSD): 値の付け直しが読む `relabel_dl15b/r1`・`r2`, `task294/thin-both/full_thin.bin`, `cut3000/out`, モデル, eval_dirs, 教師データ, 流れている値の付け直し (`task331`)。
