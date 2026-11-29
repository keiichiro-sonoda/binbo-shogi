# Task 199: FT の行だけ更新する lazy Adam

2026-10-26。GPU は未使用。速度・棋力の判定は未実施、既定は無効。

## 変更

- `--fast --lazy-ft-adam` を追加（`--weight-decay 0` 必須）。既存の
  `_touched_features` で tie/collapse 適用後に unique にした行を
  `F.embedding(..., sparse=True)` で取り、FT 全表の dense 勾配を作らない。
- `trainer/lazy_adam.py` は使用行の重み・m・v だけを `index_select` → Adam →
  `index_copy_`。Factorizer、bias、後段は従来の fused dense Adam。
  両者の LR/betas/eps は同じ param group から取り、epoch/update の schedule に追従。
- bias correction は **行の訪問回数でなく全更新の step**：
  `m̂=m/(1-β1^step)`, `v̂=v/(1-β2^step)`, `w-=lr*m̂/(sqrt(v̂)+eps)`。
  step の数え方は SparseAdam と同様。epsilon の位置は dense Adam に合わせた
  （SparseAdam 実装の epsilon の位置とは異なる）。
- checkpoint の optimizer 内 `lazy_ft` に全行の m/v と Python 整数 step を保存。
  既存の再開処理に乗せ、dense/lazy 間の誤った `--resume` は拒否。
  export は更新した元の FT 表を従来どおり fold/tie/量子化する。
- 無効時は従来の演算・保存形式を維持し、run identity に無効フラグも増やさない。

## 正確性（CPU、PyTorch 2.12.1、torch/BLAS/デコーダ各 2 threads）

下記の unittest **36 件すべて成功**。

- 19×7 の表を全行使い、60 歩、非既定 betas/eps、小さい勾配、変動 LR で
  `torch.optim.Adam` をオラクルに比較。通常・fused とも **最大絶対差 0**。
- 未使用行の重み・m/v がビット一致。再訪行の更新を独立した float64 の式と照合し、
  訪問数でなく global step を使うことも確認。
- QAT on/off、tie on/off、Factorizer ありで従来 fast と forward/全勾配が完全一致。
  FT の sparse 行は collapse 後の unique と一致し、他の勾配は dense。
- 既存の PSV テストを lazy でも再利用。cp/wdl、mirror、dropout、compact/manifest/
  chunk-manifests/PSV、wsd/cosine-updates/epoch schedule、上限、途中停止・境界での再開を照合。
  中断なしと最終・best 重みのファイルがバイト一致し、lazy m/v/step も完全一致。
  3 入力経路からの export バイナリも一致。
- `trainer.test_chunked_cache` の HEAD 比較で、無効時の重み・config・history のバイト一致を確認。

再現:
```sh
source scripts/env.sh
CARGO_BUILD_JOBS=2 cargo build --release --locked --offline
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  "$VENV_PY" -m unittest trainer.test_lazy_adam trainer.test_psv_stream trainer.test_chunked_cache -v
```

## 速度の見込みと制限

依頼時の profile は Adam 70%、dense FT backward 13%、zero-fill 5%。
使用行は約 8% なので、Adam の表走査と FT の dense 勾配生成を減らせる。
Adam 部分だけが 8% になる理想計算では `1/(.30+.70*.08)≈2.8` 倍だが、
gather/scatter、多数の小 kernel、unique、GPU 共有の影響があり、**約 2 倍は予測でしかない**。
m/v は全表を確保して初回だけゼロ化するため、moment の容量は減らない。
追加の `.item()`、coalesce、CUDA 独自ビルドはない。現行の 1 forward/backward/step を前提に
unique COO の indices/values をそのまま使うため、複数 forward の勾配蓄積は非対応。
未使用行の m/v と重みを止める点で dense Adam とは別の学習であり、採否には対局が必要。
CUDA での再開のビット一致と実効速度は未測定。

作者実行用（PSV decode・転送・20 歩の warmup は時間外。順序・初期値・鏡像乱数をそろえ、
200 歩の rows/s と損失の区間平均を表示。逆順の再測定は `--order lazy-first`）:
```sh
source scripts/env.sh
"$VENV_PY" -m trainer.bench_lazy_adam --psv /path/data.bin:0:2000000 --steps 200
```
`--objective cp` も可。小さい CPU 設定で両目的関数のベンチ疎通を確認済み。

API は [embedding](https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.embedding.html)、
[Adam](https://docs.pytorch.org/docs/2.12/generated/torch.optim.Adam.html) の一次資料と
インストール済み PyTorch の Adam/SparseAdam 実装を確認。

## GPU の速さ (Claude, 10/26 08:10, 別の学習と並走のまま)

`trainer/bench_lazy_adam.py`, 水匠5 の検証用ファイルの先頭 200 万局面, バッチ 1024, 300 歩, 勝率空間。

| 順番 | lazy | dense | 倍率 |
|---|---|---|---|
| dense が先 | 131,349 行/秒 | — | 2.34 |
| lazy が先 | — | 55,220 行/秒 | 2.38 |

損失の区間平均は lazy が少し高い (300 歩の平均で +0.0005)。触らない行が勢いで動かない分の違いで, 強さは対局で判定する。

## 判定 (事前登録, 10/26 08:20)

- 腕: `task199_D2w_lazy` = Task 194 の D2w (チャンク 0〜1 × 12 周, バッチ 1024, 6e-5 一定, 勝率空間, Factorizer, 鏡像, QAT) に `--lazy-ft-adam` だけを足す。
- 対照: `task194_D2w` (dense Adam)。新しい物差し (Task 186), 3 組まとめて。
- **D2w_lazy − D2w の点推定が −5 Elo 以上なら `LAZY_OK`** (Task 190 と同じ線), でなければ `LAZY_WORSE`。
- `LAZY_OK` なら以後の学習は lazy を既定にする (Task 200)。実行役 `experiments/alphazero/t199_lazy.py`。

## 結果 (10/26 15:25, 新しい物差し, 3 組まとめて, 対局の失敗 0) = `LAZY_OK` (しかも強い)

| 比べ方 | 差 | 95% CI | tanuki- | AobaNNUE |
|---|---|---|---|---|
| **D2w_lazy − D2w** (同じデータ・周・目的関数, Adam の更新の仕方だけ違う) | **+21.2** | **[+7.7, +34.8]** | +32.5 | +9.0 |

- 規則 (−5 以上) を大きく超え, 95% CI の下限も 0 より上。lazy Adam は速いだけでなく強かった。
- 速さ: 1 周 739 秒 (dense 1,219 秒) = 1.65 倍 (CPU を固定した 2 周目)。損失の値はほぼ同じ (検証 0.0193 対 0.0192)。
- 見立て: dense Adam では, 触らない行も勢い (m) で動き続ける。まれな特徴の行ほど古い勾配の向きに流されるので, それが雑音になっていた可能性がある (確かめてはいない)。
- **以後の学習は `--lazy-ft-adam` を既定にする。** 仕上げ (続き学習) で効くかは別に確かめる。
