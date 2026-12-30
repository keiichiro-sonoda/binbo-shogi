# ノート PC の NPU のエンジン (網は K2) を floodgate で指せる形にする準備 (2026-12-12)

## 0. 要約

- 作者の依頼で, ノート PC (Dell, NPU) で動く小さな CNN のエンジンを, floodgate の持ち時間 (5 分 + 1 手ごとに 10 秒加算, `floodgate-300-10F`) で指せる形にした。網は NPU の実験でいちばん強かった K2 (`reports/npu_k2_distill.md`) に固定した。**floodgate にはつないでいない**。
- 探索と網の計算は対局の実験で使ったもの (`puct_engine.py`) と同じで, 持ち時間の使い方・`stop`・`setoption`・`gameover`・`position` の手の照らし・網の指紋の照らしを足した別のファイル `fg_engine.py` にした (`puct_engine.py` は変えていない。前の対局の記録にその sha256 が書いてあるため)。
- 手元の通し試験 (ノートの上で, 実際の時計で測る持ち時間, 12/12 13:34〜12/13 01:50): 34 局 (1 分 + 2 秒の K2 どうし 4 局, 5 分 + 10 秒の K2 どうし 20 局, 5 分 + 10 秒の K2 対 CPU のやねうら王 10 局), **時間切れ 0, 非合法手 0, エンジンが落ちたこと 0**。5 分 + 10 秒で K2 が 1 手に使った最大は 15.89 秒 (初手の目安 15.7 秒), 指したあとの残りの最小は 77 秒。
- 橋渡し: 作者の許しを得て, CSA の通信対局ができる GUI の ShogiHome 1.30.0 (持ち運び版, MIT) をノートに取り, 大きさと sha256 を照らしてから展開した。ShogiHome に登録する起動役 `fg_k2.exe` も作った。**ShogiHome の画面での対局の確かめはまだ** (§4)。

## 1. 条件

### 1.1 使ったデータと部品, ライセンスの状態

| もの | 取得元 | ライセンス | 確かめたか | 使い方 |
|---|---|---|---|---|
| 網 K2 (`k2n`, 8 ビット, 詰め込みの形) | 自作 (先生は DL 水匠 15b, 局面は水匠 5 の公開データ。`reports/npu_k2_distill.md` §2.1) | 先生の DL 水匠 15b は**明文のライセンスなし** (同 §2.1) | 確かめた (無いことを) | エンジンの網 |
| cshogi | https://github.com/TadaoYamaoka/cshogi | GPL-3.0 | 確かめた | 盤面, 合法手, 入玉宣言の判定, 入力 |
| ONNX Runtime + VitisAI EP | Ryzen AI Software 1.7.0 | 各配布物の条件 | 確かめた | NPU での実行 |
| 通し試験の相手: やねうら王 (Windows 向けのビルド, ソースは無改変) と自作の評価関数 (幅 512) | https://github.com/yaneurao/YaneuraOu | GPL-3.0 | 確かめた | CPU のエンジン (1 手 1 万ノード) |

DL 水匠 15b のモデルの拠り所は, 開発者の公開の動画での発言 (出どころの正本は `docs/USED_COMPONENTS.md`)。モデルとそれで付けたデータは再配布しない。DL 水匠 15b の値で学んだ網なので, 書いた時点ではこの報告を `pending` にしていた (`reports/npu_k2_distill.md` と同じ)。自分で DL 水匠 15b のモデルで値を付け直したデータで学んだ結果は公開する, という 2026-11-30 の作者の決定で公開する。局面は `nodchip/shogi_suisho5_depth9` (MIT, 確かめた)。NPU で小さい網を回す向きは, Tachyon のアピール文書を参考にした (`reports/npu_k2_distill.md` §1)。

### 1.2 網の指紋 (sha256)

| ファイル | sha256 |
|---|---|
| `k2n_xint8.onnx` (NPU 用の 8 ビットの網, 7,043,613 バイト) | `4ab5c118363bc9a426a13a2e7b7f9013d28c4368f05da7a8451de3ee8cfda173` |
| `k2n_vhead.npz` (値の出口の後ろの全結合, CPU で計算, 167,418 バイト) | `81a30a86728256cd714bf490a0c11e3a3ec86fc91cf7cfc0207eeb28fe28e72f` |

`reports/npu_k2_distill.md` §5 の「NPU 用の 8 ビットの網 4ab5c118363bc9a4…」と同じ。エンジンは最初の `isready` でこの 2 つの sha256 を計算して照らし, 違えば `readyok` を返さずに終わる (`--expect-model`, `--expect-vhead`)。

### 1.3 機械

ノート PC (AMD Ryzen の NPU 付き, 8 コア 16 スレッド, 16GB, Windows)。計算用の非特権の利用者で動かした。

## 2. エンジン (`experiments/npu_cnn/dell/puct/fg_engine.py`)

- USI の名前: 起動役 (`fg_k2.exe`, `fg_k2.cmd`) が `--name` で名前を渡す。通し試験の道具は `npu-k2` の名前で起こした (名前のほかは同じ)。
- 探索: `puct_engine.py` と同じ PUCT (16 局面を詰めて 1 回で NPU に流す, 次のバッチを NPU が動く間に集める, cpuct 1.5, fpu 0.2, 勝率 2% 未満で投了)。網の計算のコードも同じ。
- 持ち時間: `go` の行を読んだ時刻から数える。
  - 余白 `MarginMs` (既定 1.5 秒, 残りが少ないときは残りの半分) は決して使わない。加算 (10 秒) は当てにしない (サーバーでは指したあとに足されるため)。上限は「残り − 余白」。
  - 1 手の目安 = (残り − 余白 − `ReserveMs` 30 秒) / 35 + 加算の 80%。5 分 + 10 秒の初手は 15.7 秒。1 手で使うのは加算より少し少ないので, 残りは 30 秒より上で落ち着く (ネットの遅れが数秒あっても時間切れにならないように)。
  - 秒読み (`byoyomi`) と `movetime` も受ける。`go infinite` と `go ponder` (`ponderhit` から時間を数える) も受けるが, エンジンは `USI_Ponder` を名乗らない。
- NPU の起動の遅れ: 最初の `isready` で網を読み, 64 局面を流して温める (グラフの読み込みはここで済む)。2 回目からの `isready` はすぐ `readyok`。
- `stop` は別の糸で読み, 探索のバッチの切れ目ごとに見る (止まるまで 0.02 秒ほど)。探索が終わったあとに届いた `stop` は捨て, 次の探索を切らない。
- `setoption`: 知っているもの (`MarginMs`, `ReserveMs`, `MovesToGo`, `MinThinkMs`, `IncUse`, `MaxThinkMs`) だけ受け, ほかは無視する。
- `position`: 手を 1 つずつ, 今の局面の合法手の USI の文字列と照らして進める。合わない手があれば, そこから先を捨ててログに書く。
- 返す手: 合法手の中からだけ。合法手が無ければ `resign`。入玉宣言の条件 (cshogi の `is_nyugyoku`) を満たしていれば `bestmove win` (橋渡しが `%KACHI` に替える)。
- 千日手: 探索の中では, 同じ局面が 1 回現れたら引き分け, 連続王手の千日手は王手をかけた側の負けとして値を付ける (`puct_engine.py` と同じ)。
- stdout は USI だけで, 1 行ごとに flush。診断は `--log` のファイルにだけ書き, stderr には書かない (stderr を読まない橋渡しでも詰まらないように)。

### 2.1 パイプの試験 (`fg_smoke.py`)

ノートの NPU で, 16 項目すべて通った (12/12 13:33)。項目: 知らないオプションを無視, 2 回目の `isready` がすぐ返る, 5 分 + 10 秒の初手が 15.77 秒 (目安 15.7 秒) で合法, 残り 2 秒・加算なしで 0.21 秒, 秒読み 1 秒で 0.51 秒, `position` の中の非合法手で残りを捨てて合法手を返す, `go infinite` から 1 秒後の `stop` で 1.02 秒, 遅れて届いた `stop` が次の探索を切らない, `go ponder` + `ponderhit`, 入玉宣言の局面で `win`, 詰んだ局面で `resign`, 王手の局面で合法手, `gameover` のあとの `isready`, `quit` で 0.11 秒で終わる。

## 3. 通し試験 (`fg_clock_match.py`, `fg_series.py`)

- 時計: 進行役が `go` を送ってから `bestmove` を読むまでの実際の時間に, ネットの遅れの代わりの 0.2 秒を足し, **秒に切り上げて**指した側の残りから引く (サーバーは秒で数える。切り上げは安全な側)。引く時間が残りより多ければ時間切れ負け。そのあと加算を足す。`go` には `btime wtime binc winc` を送る。
- 決まり: `match.py` と同じ (非合法手は負け, `win` は宣言の条件で照らす, 同じ局面 4 回で引き分け, 連続王手の千日手は王手の側の負け, 320 手で引き分け)。エンジンが落ちたら負け (`crash`), 残り + 10 秒たっても答えなければ時間切れ負け。
- 開始局面: 4 組に 1 組は平手の初期局面, ほかは K2 の対局と同じ開始局面のファイル (`runs/openings.txt`, 12 手)。同じ開始局面で先後を入れ替えて 2 局。
- 3 つの部分 (`runs/fg_clock.jsonl` に 1 局 1 行):
  - 短い持ち時間 (1 分 + 2 秒) の K2 どうし 4 局: 持ち時間の少ない端を早く見る。
  - 5 分 + 10 秒の K2 どうし 20 局。
  - 5 分 + 10 秒の K2 対 やねうら王 (幅 512, 1 スレッド, 1 手 1 万ノード, CPU) 10 局。
- 止めても, 同じコマンドで続きから流せる (済んだ局は飛ばす)。

### 3.1 結果

`runs/fg_clock.jsonl` (34 行, sha256 `862c3634a89723820329f52fbb7807560d19c8a69a9fa80e553bc87f01b228bd`)。進みのログの終わりは `FG_SERIES_DONE rc=0`, `DETACHED_DONE rc=0` (12/13 01:50:25)。どの部分も局の番号が 0 から抜けなく 1 回ずつ。

| 部分 | 局数 | 決着 | K2 の手数 | K2 の 1 手の最大 (実時間) | K2 の残りの最小 (指したあと, 加算の前) |
|---|---|---|---|---|---|
| 1 分 + 2 秒, K2 どうし | 4 | 投了 4 | 530 | 2.44 秒 | 34 秒 |
| 5 分 + 10 秒, K2 どうし | 20 | 投了 18, 千日手 2 | 3,073 | 15.89 秒 | 77 秒 |
| 5 分 + 10 秒, K2 対 やねうら王 (1 万ノード) | 10 | 投了 10 (K2 の 10 勝) | 551 | 15.82 秒 | 88 秒 |

- 時間切れ 0, 非合法手 0, 宣言の誤り 0, エンジンが落ちた・答えなかった 0。エンジンの起動は部分ごとに 1 回ずつ (エンジンのログの `READY` が 5 行 = 1 分の部分 2 本, 5 分の自己対局 2 本, やねうら王戦 1 本) で, 途中で起こし直していない。
- エンジンのログ (4,154 手): 目安の時間を超えた分は平均 18 ミリ秒, 最大 254 ミリ秒 (余白 1.5 秒の内)。`position` の中の非合法手 (`ILLEGAL_IN_POSITION`) 0, 指紋の不一致 0。
- 5 分 + 10 秒の 1 局は平均 161 手 (自己対局), 1 局の実時間は 12〜42 分。
- 千日手の 2 局は同じ開始局面の先後を入れ替えた 2 局 (どちらも 63 手, 同じ局面 4 回で進行役が引き分けにした)。連続王手の千日手と入玉宣言は対局の中では起きなかった (宣言はパイプの試験 §2.1 でだけ確かめた。連続王手の千日手は確かめていない)。
- 勝敗は記述 (やねうら王 1 万ノードに 10 勝は, K2 の報告の 80 局 77.5% と同じ向き)。

## 4. 対局の画面での確かめ

対局の画面 (ShogiHome) と floodgate では確かめていない。ShogiHome には `fg_k2.exe` を登録する (Node で作った GUI は `.cmd` をそのままでは起こせないことがあるため, 同じ中身を `.exe` にした)。初めに `usi` / `isready` を 1 回通して NPU のグラフの写しを作る (数分かかることがある)。

## 5. 足りないもの, 確かめていないこと

- 橋渡し: 初めはノートに USI と CSA の橋渡しが無かった。作者の許しを得て (12/12), **ShogiHome 1.30.0 の持ち運び版**を専用の空の場所に取った: `release-v1.30.0-portable.zip`, 取得元 https://github.com/sunfish-shogi/shogihome/releases/download/v1.30.0/release-v1.30.0-portable.zip , 105,937,892 バイト, sha256 `91d9972feb4ed597cdec66ec4f0660bbfb0e9a589f14989327736af20d7a8449` (GitHub の記録と一致してから展開した)。中身は `ShogiHome 1.30.0.exe` (sha256 `501169cfbf6086e6fdfb3cab729b8ce70373513630a81696e17b0c747a220197`), `LICENSE.txt` (MIT), 第三者のライセンスの一覧。インストール版は取らず, 管理者の権限は使っていない。`docs/USED_COMPONENTS.md` §7 と `THIRD_PARTY_NOTICES.md` に足した。
- **ShogiHome の画面での確かめはしていない**: 確かめたのは, 起動役 `fg_k2.exe` と `fg_k2.cmd` がパイプで `usi` に正しく答え (`id name` から `usiok` まで, 終了コード 0), 余計なものを stdout に出さないことまで。ShogiHome の中の対局と CSA の通信対局の画面の設定は確かめていない。
- ShogiHome が `.cmd` を起こせるかは確かめていない (そのため `.exe` の起動役を作った)。

## 6. 読み方と限り

- 通し試験は手元の時計で, ネットの遅れは 0.2 秒を足しただけ。本物の floodgate の遅れの揺れ (数秒の詰まり) は, 残りの最小と余白 (`ReserveMs` 30 秒) で受ける作り。
- 強さは測っていない (通し試験の勝敗は記述で, 判定に使わない)。
- 通し試験は, エンジンの置き場 `%USERPROFILE%\npu_cnn_puct\` の網 (sha256 は §1.2 と同じ) を使った。`fg_k2.cmd` は同じ `fg_engine.py` と同じ網を同じ引数で起こすもの (違うのは置き場, グラフの写しの場所, USI の名前)。`fg_k2.exe` と `fg_k2.cmd` を起こして確かめたのは `usi` の答えまで (NPU を使う `isready` と対局は確かめていない)。

## 7. 再現の材料

- エンジン: `experiments/npu_cnn/dell/puct/fg_engine.py`, 起動役: `fg_k2.cmd` と `fg_k2.exe` (ソース `fg_k2_launcher.c`, `x86_64-w64-mingw32-gcc -O2 -municode` で作った。sha256 `d44403f4a0fe10e7e3275a8b4358e2f90847a74da08f32ac8ab4f08a8df4c383`), パイプの試験: `fg_smoke.py`, 時計つきの対局: `fg_clock_match.py`, 3 つの部分をまとめて流す: `fg_series.py`。
- ノートでの流し方 (計算用の利用者): `detach.py --log %USERPROFILE%\npu-work\fg_run.log --cwd %USERPROFILE%\npu-work\puct -- powershell -NoProfile -ExecutionPolicy Bypass -File Dell の共有のフォルダの `npu_job.ps1` -WaitMin 1 -Script %USERPROFILE%\npu-work\puct\fg_series.py`。記録 `%USERPROFILE%\npu-work\puct\runs\fg_clock.jsonl`, エンジンのログ `runs\engine_a.log`・`runs\engine_b.log`, 進みのログ `%USERPROFILE%\npu-work\fg_run.log`。 母艦への写しは `~/binbo-shogi-data/work/npu_fg/` (記録, 進みのログ, エンジンのログ 2 つ)。
