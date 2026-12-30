# binbo-shogi

binbo (びんぼう) は将棋 AI の個人開発です。
**自宅の PC と公開されているデータやモデルを使って, どこまで強い評価関数を作れるか**を試しています。

名前は「貧乏」から取りました。手元の PC で学習できる範囲で作っている, という意味です。とはいえ, 今は判定用の Xeon 機もあり, 開発には有料の AI (Claude Code と Codex) も使っています。公開のデータやモデル, 無料で使える計算の枠にも助けられているので, 少し不適当な名前になってきたかもしれません。

今の binbo は次の組み合わせです (2026-12)。

- **探索**: やねうら王。読みの結果を変えずに速くする書き換えだけをしています (深さかノード数を固定した 1 スレッドで, 元と同じ結果になることを確かめました。差分と再現の手順は `engines_patches/yaneuraou/` にあります)。
- **評価関数**: 自作の学習器で学習した NNUE (やねうら王の SFNN 1536 の形: 入力 HalfKA_hm2, 幅 1536)。
- **学習データ**: 局面は公開データ (水匠5 depth 9, nodchip さん, MIT) から, 重複をまとめ, 評価値の大きい行を外した約 32 億局面です。評価値は, 公開されている深層学習のモデル 2 つ (DL 水匠 15b と AobaZero 2025 年選手権版) で自分で付け直した値の平均です。DL 水匠 15b に明文のライセンスはありませんが, 開発者のたややんさんが[公開の動画](https://www.youtube.com/watch?v=Z-wpDN-mBHI&t=149s)で「ご自由にお使いください」と話しているので, それを拠り所に使っています。AobaZero 2025 年選手権版 (https://github.com/yssaya/dlshogi_aoba の Release v1) の重みはパブリックドメインで, 評価値の利用にも制限はないと, 開発者の山下さんが[掲示板](http://www.yss-aya.com/bbs/patio.cgi?read=265)で答えてくださいました (詳細は [docs/USED_COMPONENTS.md](docs/USED_COMPONENTS.md))。どちらのモデルも配りません。
- **計算機**: 学習は自宅の PC (GPU 1 枚), 強さの判定は自宅の Xeon 機。有料で借りた計算機は短い速さの試しだけで, ほかに Kaggle の無料の枠を, 評価値付けなどの実験に使っています。

強さは, 手元でのほかの将棋 AI との対局で測っています (方法は [docs/evaluation_protocol.md](docs/evaluation_protocol.md))。公開の対局場の floodgate と ShogiZone でも指しています。

## 記録の読み方

効いたことも, 効かなかったことも, 条件と誤差の幅をつけて残しています。人が読むときも AI に調べさせるときも, 次の順がおすすめです。

1. [docs/history/README.md](docs/history/README.md) の第 9 章: 今の評価関数の形と作り方, そこに至る比べの数字 (詳しくは [reports/task313_sfnn_full.md](reports/task313_sfnn_full.md) と [reports/task323_nofinish1536.md](reports/task323_nofinish1536.md)。2026-12-25 からの採用は, 先生の値を 2 つのモデルの平均に替えたもの: [reports/task334_avg_full.md](reports/task334_avg_full.md))
2. [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md): 何を試して, どうなったかの一覧
3. `reports/`: 実験ごとの報告 (条件, 結果, 言えないこと)
4. [docs/evaluation_protocol.md](docs/evaluation_protocol.md): 強さの判定の方法

結果は, そのときの評価関数の形とデータでの話です。古い報告の結論は, 今の形には当てはまらないことがあります。
方向を何度か変えてきた経緯は [docs/history/README.md](docs/history/README.md) にまとめています。

この開発は AI (Claude) と一緒に進めています。`STATUS.md` や `docs/`, `reports/` の多くは, 作業しながら AI が書き足してきた記録をほぼそのまま載せているので, 長くて読みにくい所や, 手元でしか通じない言い方が残っています。少しずつ整えています。文中の「作者」はこのリポジトリの持ち主 (「〇〇の作者」はそのソフトの作者), 「母艦」は学習に使っている自宅の PC のことです。

## 中身

| 場所 | 内容 |
|---|---|
| `src/` | 自前の Rust 実装: USI エンジン, αβ 探索, NNUE の推論, 教師データの生成 |
| `trainer/` | 評価関数の学習器 (PyTorch, 量子化を意識した学習), やねうら王形式への書き出し |
| `experiments/` | 実験ごとのドライバ (AlphaZero / Transformer の寄り道, 判定の対局, 時計の実験など) |
| `reports/` | 実験ごとの報告。効かなかったものも含む |
| `docs/` | 設計, 判定の方法 (`docs/evaluation_protocol.md`), 使っている部品とライセンス (`docs/USED_COMPONENTS.md`), [経緯](docs/history/README.md), [年表](docs/history/timeline.md) |
| `STATUS.md` | 段階ごとの詳しい作業記録 |

学習済みの重み, 教師データ, 外部エンジンの実体は含みません。

## 公開前の検査

push の前に, 鍵・同定情報・非公開の情報が入っていないかを `tools/publish_lint.py` で機械的に確かめています。
クローンしたら `git config core.hooksPath .githooks` で pre-push フックを有効にしてください。詳細は [docs/publish_check.md](docs/publish_check.md)。
この案内は公開版のクローン向けです。維持者の手元の作業場所 (非公開版) では, その場所の決まりにあるフックの場所を使い, この設定で置き換えません。

## ライセンス

作者が書いた部分は GPL-3.0-or-later (`LICENSE`)。他者の著作物とデータは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 自前の Rust 実装

合法手生成には `yasai` を使い, ローカルの perft オラクル検証との完全一致を確かめています。依存は git revision で固定しています。

```toml
yasai = { git = "https://github.com/sugyan/yasai.git", rev = "51c23780109a4ac7258c27d8965640d4f8b78e9e", features = ["simd"] }
```

### ビルド

```sh
cargo build --release
```

`.cargo/config.toml` で `target-cpu=native` を指定し、release profile では LTO を有効化しています。

WSL/Linux では `target/release/binbo-shogi` ができます。Windows ネイティブの `.exe` が必要な場合は、Windows 側に Rust MSVC toolchain と Visual Studio Build Tools を入れてビルドします。

```powershell
cargo build --release
```

Windows バイナリは `target\release\binbo-shogi.exe` です。

### 実行

USI エンジンとして起動:

```sh
cargo run --release
```

基本ハンドシェイク確認:

```sh
printf 'usi\nisready\nquit\n' | cargo run --release
```

perft オラクル検証:

```sh
cargo run --release -- verify
```

単発 perft / divide:

```sh
cargo run --release -- perft 5
cargo run --release -- divide 2
```

ベンチマーク:

```sh
cargo run --release -- bench 5 5
```

ランダム自己対戦スモークテスト:

```sh
cargo run --release -- selfplay 512 1
```

### ShogiHome

ShogiHome にはビルド済みバイナリを USI エンジンとして登録します。ShogiHome から実行できる環境でなければ、Windows ネイティブ `.exe` を MSVC toolchain で作って登録します。

USI の stdout は UTF-8 のプロトコル出力専用です。独自 `d` コマンドの盤面表示など、デバッグ出力は stderr に出します。
