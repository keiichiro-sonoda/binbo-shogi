# Task 191: PSV から直接学習 (2026-10-26)

Rust の `psv-compact INPUT OUTPUT_DIR --lo N --hi N --threads N` を追加した。std のみ、追加 crate なし。256-entry Huffman LUT から、既存と同じ sorted shared HalfKP の codes/kings と生の int16 eval/int8 WDL を出す。OUTPUT_DIR は新規専用。不正な王・38 枚でない局面・escape が必要な固定長表現は行番号つきで失敗し、途中の出力を消す。

`train_nnue.py --psv-chunks path[:lo:hi],...` は既存のチャンク学習ループを共有する。順番は各 epoch とも指定順、チャンク内は従来の randperm。`$DATA_ROOT/work/stream_scratch/psv-<run id>/` に作り、特徴・ラベルの常駐コピー後に削除してから、次の 1 チャンクだけを背景デコードする。終了・中断・デコード失敗時も scratch を片付ける。`--psv-threads` は既定 8。manifest/compact/chunk-manifests と排他。PSV のみで train/val を渡す場合は位置引数 cache_dir を省略できる。

`--val-psv path:lo:hi` は検証局面とラベル/WDL を置換する。`--val-every-chunks K` は epoch をまたぐ通算 K, 2K, … 番目のチャンク後にも検証し、`history[].chunks[].validation` と `val_every_chunks` に残す (epoch 末の検証も継続、既定 off)。追加しない既存経路は HEAD との成果物バイト比較を通した。

更新ごとの `wsd` / `cosine-updates` を追加した。予定更新数は `epochs × sum(ceil(学習行数 / batch))` を `max_steps` で上限化。warmup は更新 1..W で lr/W..lr (既定 W=0)。WSD は末尾 ceil(予定数×F) 更新を線形減衰 (F 既定 .1)、cosine-updates は warmup 後に cosine、最終更新は lr×lr-min-frac。W は予定更新数未満で、warmup と末尾の減衰が重なる場合は warmup を優先する。1 更新だけの予定では最終 LR を使う。再開は保存済み更新数から同じ LR を復元し、Adam と乱数状態も継続する。従来 none/cosine/step は不変。

## 関門

A/B 各 **63,950,000 行**を 200 万行ずつデコードし、既存 codes/kings/evals/wdl を mmap で逐次比較した。全要素不一致 0、escape 0。比較総量 **20,336,100,000 bytes**。SHA-256 は NPY header を除く配列 payload (C 順、little endian) で、下表は参照と新デコードの両方に一致した値。元データ・既存キャッシュは読み取りのみ。

| chunk | array | bytes | SHA-256 (参照 = 新) |
|---|---|---:|---|
| A | codes | 9,848,300,000 | `e7f8ced18afa1f7789fad2731b746f1a7a065585191b201199059b3b2afed05d` |
| A | kings | 127,900,000 | `15e84f710073de2eedb01a65b688b0f1524f36499c61558be890d0dc12f53e12` |
| A | evals | 127,900,000 | `3ef4ec982b384644a526af0b19210bacfe8e2c31143776e677169b3564e95930` |
| A | wdl | 63,950,000 | `2b64614622dbb385b4f4ed5af65de90b0eadd1d4e05fdad477ce2bcd5daa64ea` |
| B | codes | 9,848,300,000 | `8806936115ea0c1516d432fd4c8ad2cd42009b0132bddf5455164ef38518654c` |
| B | kings | 127,900,000 | `679f91f90a02f981f703c1a461277f93e1e03d169e298d0184c3e96a5acbfeb2` |
| B | evals | 127,900,000 | `d5196529710427b93763c90711cc562d726cb2ad17324d385c6a0c0daa31978c` |
| B | wdl | 63,950,000 | `4ec2cdfe0ad0c8315b803fc9d25be2cc8a75389f76a6e3857cdbe350fc463d7c` |

`shuffled.bin` の重複なし無作為 **100,000 行** (seed 191) は、デコード → canonical_shared_row_to_sfen の先頭 3 フィールドが cshogi の盤面 SFEN と全件一致。再実行: `source scripts/env.sh` 後、`$VENV_PY -B -m trainer.verify_psv`。生の証拠は `$DATA_ROOT/work/task191/{gates.json,gates.log}`。

CPU fixture は cshogi で作った同じ局面を既存 convert/part_record と PSV の両方に渡す。cp/WDL/勝敗混合/ミラー/Factorizer/QAT/dropout/fast、旧 LR 2 種と新 LR 2 種で、重みファイルと数値履歴をバイト比較。history.json の入力ファイル由来の `chunks` と `run_identity` は別物なので比較対象外 (計測時間は固定)。境界・途中停止・max-steps 到達後の検証中断からの再開も一致し、Adam 状態・LR 列・乱数状態を確認した。

検証: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $VENV_PY -B -m unittest trainer.test_psv_stream trainer.test_chunked_cache` (20 件)、`cargo test --release --locked --offline` (26 件)、`cargo run --release --locked --offline -- verify` (perft 深さ 1–5 = 30 / 900 / 25,470 / 719,731 / 19,861,490、完全一致)。GPU 実行はしていない。

## 速度・容量・限界

共有機で静まるのを待たず、A の先頭 400 万行を NPY 書き出しまで測定 (プロセス起動を含む、fsync なし、page cache が効く短い測定)。

| threads | 秒 | rows/s | decoder peak RSS |
|---:|---:|---:|---:|
| 4 | 0.772 | 5,182,868 | 26.9 MiB |
| 8 | 0.492 | 8,124,713 | 51.0 MiB |
| 16 | 0.294 | 13,614,387 | 100.4 MiB |

実サイズの A 全体を 8 threads で一度に出力すると **50.004 秒、1,278,890 rows/s**、decoder peak RSS **51.0 MiB**。短い測定ほど速くはなく、長い書き出しはディスク・他の作業の負荷に左右される。

63.95M 行の scratch 実測は **10,168,050,542 bytes (約 9.47 GiB)**。4 配列 159 bytes/行 + header/marker。背景分を含めディスク上は最大 1 チャンクで、val の scratch も train 前に削除する。デコーダは各 thread 32,768 行の入出力 buffer (約 6.2 MiB/thread)、チャンク全体のヒープ保持はない。

学習側は特徴を CPU の大配列へ展開せず、常駐テンソルに分割コピーする。63.95M 行の特徴常駐量は 9,976,200,000 bytes、target は 255,800,000 bytes、必要時 WDL も同量 (GPU は計算値、実機測定なし)。CPU は shuffle 約 488 MiB と mask 約 61 MiB、ラベル/target の一時領域が中心で、約 0.6–1.5 GiB + PyTorch/モデル/val が目安 (推計)。scratch の OS page cache はこれとは別に最大約 9.47 GiB、再利用可能。

1 チャンクと val、モデル/Adam が GPU に収まるよう record range を切る。原 PSV は全 epoch と再開でアクセス可能にする。起動時の元 PSV と decoder の fingerprint を保存し、入力・引数変更時の resume を拒否する。新しいデータのダウンロード、GPU の速度/VRAM 検証は本タスクの実施範囲に含めていない。

使用例 (実行していない):

```bash
source scripts/env.sh
PSV_DIR="$DATA_ROOT/public/nodchip_suisho5_depth9"
"$VENV_PY" -m trainer.train_nnue --out "$MODELS_DIR/psv_example" \
  --psv-chunks "$PSV_DIR/train_first64m.bin,$PSV_DIR/train_second64m.bin" \
  --val-psv "$PSV_DIR/shuffled.bin:0:100000" --val-every-chunks 1 \
  --qat --qat-tie --factorize --augment-mirror --fast --device cuda \
  --feature-dim 256 --hidden-dim 32 --batch-size 16384 --epochs 2 \
  --lr 6e-5 --lr-schedule wsd --lr-warmup-updates 100 --lr-decay-frac .2 \
  --checkpoint-minutes 10 --resume
```

## 取り込み時の追記 (Claude, 10/26)

- 手元のディスクの空きが少ない (約 16GB) ので, scratch の置き場所を環境変数 `BINBO_STREAM_SCRATCH` で替えられるようにした (例: RAM の `/dev/shm`)。既定は今までどおり `$DATA_ROOT/work/stream_scratch`。
- CPU のテスト 20 件を取り込み前に再実行して通った。GPU での確かめは GPU が空いてから (Task 190 / 193 の学習中)。
