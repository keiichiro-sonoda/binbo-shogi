# 第三者のソフトウェアとデータ

binbo-shogi の作者が書いた部分は GPL-3.0-or-later (`LICENSE`) で配布する。
次のものは他者の著作物で, それぞれ元のライセンスに従う。来歴と使い方の詳細は `docs/USED_COMPONENTS.md`。

## このリポジトリに含まれるもの

| もの | 場所 | ライセンス | 備考 |
|---|---|---|---|
| Pgx の AlphaZero の例 (Copyright 2023 The Pgx Authors) | `experiments/alphazero/network.py` の `AZNet` / `BlockV1` / `BlockV2`, `train_m0.py`, `train_m1.py` | Apache-2.0 (`LICENSES/Apache-2.0.txt`) | 将棋・どうぶつ将棋向けに改変した。各ファイルの先頭に帰属と改変を記載 |
| やねうら王 (YaneuraOu) の改変の差分 (https://github.com/yaneurao/YaneuraOu の `820940e`, 著作権はやねうら王のそれぞれの作者, 足した部分は binbo-shogi の作者 2026) | `tools/yaneuraou_pb8/pb8.patch` | GPL-3.0 (全文は `LICENSE`) | 2026-11-11 に binbo-shogi が改変した差分だけ。変えたファイルとビルドの手順は同じフォルダの `README.md`。やねうら王の本体は同梱しない |
| やねうら王 (YaneuraOu) を速くする差分 (同じく `820940e` と `6a8dc2bd` への差分, 著作権は上の行と同じ) | `engines_patches/yaneuraou/*.diff`, `experiments/yane_speedup/patch_opt.py` | GPL-3.0 (`LICENSE`) | 2026-11-26〜12-24 に改変。元の版・日付・作り方は `engines_patches/yaneuraou/README.md` |

## 依存するが同梱しないもの

| もの | 取得元 | ライセンス | 使い方 |
|---|---|---|---|
| やねうら王 (YaneuraOu) | https://github.com/yaneurao/YaneuraOu | GPL-3.0 | 対局時の探索部 (ネットの形はビルドの指定で選ぶ)。2026-11-26 から判定のほかの対局で使うのは binbo が改変したもの (2026-12-25 からは上流の 2026-12-22 の版 `6a8dc2bd` に, 評価関数の次の層の計算を速くする手当てを 1 つ足したもの。それまでは `820940e` の評価関数の足し込みを速くする書き換え。深さ・ノード固定・1 スレッドで結果は上流と同じことを確かめた。差分と作り方は `engines_patches/yaneuraou/` (GPL-3.0)。詳細は `docs/USED_COMPONENTS.md` §1)。判定の対局は無改変のビルド。評価関数の形式, 静止局面への置き換え |
| yasai | https://github.com/sugyan/yasai | GPL-3.0 | 自前の Rust 探索の合法手生成 (`Cargo.toml` で rev を固定) |
| shogi_core / shogi_usi_parser | crates.io | MIT | 同上 |
| Pgx / mctx / JAX / dm-haiku / optax | PyPI | Apache-2.0 | 自作の Transformer の学習と探索ラベルの生成 |
| cshogi | https://github.com/TadaoYamaoka/cshogi | GPL-3.0 | 局面の検証・対局の審判 |
| PyTorch / NumPy | PyPI | BSD 系 | 評価関数の学習器 |
| RunPod の PyTorch のイメージ (runpod/pytorch) | https://github.com/runpod/containers | MIT (定義) | 借りた GPU で学習器の速さを測る試しの実行環境 (同梱しない) |
| ShogiHome (持ち運び版 1.30.0) | https://github.com/sunfish-shogi/shogihome | MIT | ノートの NPU のエンジンの対局用の GUI (改変なし, 同梱しない) |
| usi-csa-bridge 1.29.1 (ShogiHome の CLI の道具) | https://github.com/sunfish-shogi/shogihome, npm | MIT | USI のエンジンを CSA の対局サーバにつなぐ (同梱しない。改変なしの版と, 終わった局の `go` を次の局に持ち越す誤りを手元で直した写しを使い分ける。直した所と使う範囲は `docs/USED_COMPONENTS.md` §5b) |
| Triton (PyTorch の配布物に同梱) | https://github.com/triton-lang/triton | MIT | 学習器の自作の GPU カーネルを書くコンパイラ |
| TensorRT (`tensorrt-cu13`) | https://pypi.org/project/tensorrt-cu13/ | NVIDIA 独自 (Proprietary) | DL 水匠 15b の推論の速さと一致を測り, 公開の局面の値付けに使った (その行を Task 325 の学習に使った。対局には使っていない) |
| ONNX Runtime + VitisAI EP, AMD Quark (Ryzen AI Software 1.7.0) | AMD の配布物 | 各配布物の条件 (AMD の EULA を含む) | ノートの NPU の実験の 8 ビット化と実行 |
| mingw-w64 と GCC の実行時ライブラリ (libstdc++・libgcc・winpthreads) | Ubuntu の `mingw-w64` パッケージ | GPL-3.0 + GCC Runtime Library Exception ほか, それぞれの許す条件のライセンス | Windows 向けのやねうら王・物差しのエンジンの `-static` のビルド (実行ファイルは配っていない) |
| Rust の標準ライブラリの `x86_64-pc-windows-gnu` 向けの部品 | rustup の公式の配布 | MIT / Apache-2.0 | 対局の進行役 (`binbo-shogi`) の Windows 向けのビルド |
| 新ペタショック定跡 233 万局面 (`new_petabook_20250505c.7z`) | https://github.com/yaneurao/YaneuraOu/releases/tag/new_petabook233 | MIT | 定跡ありと定跡なしの対局の実験, 自分で掘る定跡の候補の手の選び (改変なし, 同梱しない) |

## 学習に使った他者のデータ (同梱しない)

| もの | ライセンス | 使い方 |
|---|---|---|
| 公開教師データ nodchip/shogi_suisho5_depth9 (Hugging Face) | MIT | 2026-10-24 からの評価関数の土台と仕上げ |
| 公開の局面 nodchip/tanuki-.nnue-pytorch-2024-07-30.1 (Hugging Face) | MIT | 2026-12-10 に一部を取得。局面だけを使い, 値は自分で付け直して Task 325 の学習に使った |
| 技巧2 (Gikou v2.0.2) | GPL-3.0 | それ以前の系統で, 教師にする局面の生成と蒸留元 |
| DL 水匠 15b の値の公開データ (washiun/Knowledge_distilled_dataset_by_DLSuisho15b_unique, Hugging Face) | データにライセンスの記載なし | 2026-11-26〜12-08 の採用の評価関数の土台の学習 (8 ファイル, 値を 1.75 で割った)。データとそれで学んだ重みは配らない |
| DL 水匠 15b のモデル | 明文のライセンスなし (拠り所は開発者のたややんさんの公開の動画での発言, `docs/USED_COMPONENTS.md`) | 2026-12-08 からの評価関数の学習の行の値付け (上の公開データの局面に自分で値を付け直した)。モデルは配らない |
| AobaZero 2025 年選手権版のモデル (`20250407_235846_model_resnet30x384_relu_060.onnx`, sha256 `c461f465…`) | パブリックドメイン (2026-12-20 に開発者の山下さんが掲示板で答えた: http://www.yss-aya.com/bbs/patio.cgi?read=265。評価値だけの利用も商用・非商用を問わず制限なし。リポジトリのコードは GPL-3.0) | 精査と, 2026-12-16 から教師の値として学習に使っている (2026-12-25 からの採用の評価関数の教師。DL 水匠 15b の値との平均)。この値で学んだ結果には教師に使ったことを明記する。モデルは配らない |

## 比べるためだけに使った公開の学習器 (同梱しない, 採用した評価関数の学習には使っていない)

| もの | 取得元 | ライセンス | 使い方 |
|---|---|---|---|
| tatara | https://github.com/SH11235/tatara | MIT | 改変せずにビルドして速さと強さを比べた (`experiments/tatara/`)。`trainer/tatara_to_binbo.py` は tatara の保存形式を読む変換器で, tatara のコードは含まない |
| BulletOu | https://github.com/yaneurao/BulletOu | MIT | 改変せずにビルドして強さを比べた (`experiments/alphazero/t206_bulletou.py`) |

## 調べにだけ使ったもの (同梱しない, 学習・教師には使っていない)

| もの | 取得元 | ライセンス | 使い方 |
|---|---|---|---|
| dlshogi_aoba / cshogi_aoba の入力の作り方 | https://github.com/yssaya/dlshogi_aoba, https://github.com/yssaya/cshogi_aoba | GPL-3.0 | 入力の作り方を読んで Python で書き直した |
| shogi-autoloop (やねうら王への差分), Stockfish | https://github.com/maguchi0w0/shogi-autoloop, https://github.com/official-stockfish/Stockfish | GPL-3.0 | 探索の速さの試しで「置換表の静的評価を使い回す」考えを読んで借りた (2026-12-23, 本番では使っていない) |
| nnue-pytorch | https://github.com/official-stockfish/nnue-pytorch | GPL-3.0 | 評価関数のファイルの入力側の出口の並べ替え (`ftperm.py`) の考えを借りた (`experiments/nps_perm/nps_perm.py`, 2026-11-26 から本番で使う評価関数の写しを作る)。コードは写していない |

## 強さの測定にだけ使ったもの (同梱しない, 学習・教師には使っていない)

tanuki- (GPL-3.0), AobaNNUE (GPL-3.0), つようら王11micro (MIT), COCO v1.10.2 の評価関数 (MIT, 配布者 sh11235, 同梱のエンジンは使っていない)。
NAGISA_V4 の評価関数 (配布者 keinoda, https://github.com/keinoda/YaneuraOu/releases/tag/nagisa-v4 , 2026-12-30 から)。GPL などの決まったライセンスではなく, 配布の頁にある作者独自の利用条件による (未改変の再配布は禁止, 商用は許可が要る)。測定にだけ使い, 再配布しない。使っていない 9 つめの組を除いて読み込む。同梱のエンジンは使っていない (詳細は `docs/USED_COMPONENTS.md` §2.3)。

学習済みの重み・教師データ・外部エンジンの実体はこのリポジトリに含まない。
