# Task 198: wideネットのPSV学習・配備準備 (2026-10-26)

**CPUのみのcp/WDL学習 → BNQ2 → nn.bin → 専用エンジンが全件0cpでGREEN。既定256の採用重みも再exportでバイト一致。** wide PGOの本番256比は、深さ15 benchでThreads 1 / 8 = **0.740 / 0.807**、200局面・10万ノードで **0.732 / 0.785**。今回の重みではwide AVX2の方が速い。これは疎通用の小規模学習重みでの速度であり、棋力判定ではない。

保存先は `$DATA_ROOT/work/task198_wide/` (以下 `W`)。GPUは `CUDA_VISIBLE_DEVICES=''` と `--device cpu` で使用せず。trainer/変換器/探索のソース、本番のエンジンと設定は変更なし。コミットなし。

## ビルド

元ソース HEAD `820940ee31762ad598a9156a615b4b896ab8b321`、g++ 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04.1)。コピー後の元ソース174ファイル (.cpp/.h/.py/Makefile) はSHA256一致。新しいwideヘッダはMakefileが生成した。実行スクリプトは `build-avx2.sh` / `build-pgo.sh`、生ログは `logs/build-*.log`。

```bash
source scripts/env.sh
W="$DATA_ROOT/work/task198_wide"
mkdir -p "$W/tmp"
export TMPDIR="$W/tmp"
cp -a "$YANE_DIR/source" "$W/source"
cd "$W/source"
make -j8 clean COMPILER=g++ TARGET_CPU=AVX2 PYTHON=python3 YANEURAOU_EDITION=YANEURAOU_ENGINE_NNUE_halfkp_512x2_8_96
make -j8 normal COMPILER=g++ TARGET_CPU=AVX2 PYTHON=python3 YANEURAOU_EDITION=YANEURAOU_ENGINE_NNUE_halfkp_512x2_8_96
cp YaneuraOu-by-gcc ../wide-avx2
# 以下はcpの学習・export・AVX2ゲートの完了後。
mkdir -p "$W/build"
ln -s "$W/gate-cp-avx2/eval" "$W/build/eval"
make -j8 clean COMPILER=g++ TARGET_CPU=AVXVNNI PYTHON=python3 YANEURAOU_EDITION=YANEURAOU_ENGINE_NNUE_halfkp_512x2_8_96
make -j8 pgo COMPILER=g++ TARGET_CPU=AVXVNNI PYTHON=python3 YANEURAOU_EDITION=YANEURAOU_ENGINE_NNUE_halfkp_512x2_8_96 .DEFAULT_GOAL=YaneuraOu-by-gcc
cp YaneuraOu-by-gcc ../wide-avxvnni-pgo
```

PGOはupstreamの `profgen → bench → profuse`。既定benchは4局面×15秒、60,001 ms / 50,209,417 nodes。`.DEFAULT_GOAL` は再帰makeによるプロファイル削除を防ぐTask178と同じ指定。gcda 48本、プロファイル欠落・不一致警告0、`vpdpbusd` 命令あり。

| binary | SHA256 |
|---|---|
| A: 本番 `engines/yaneuraou_fast/YaneuraOu-avxvnni-pgo` | `38f89c23c2117863ff832b16546d34ba435aeb607c589ebb36969e23f3d6940f` |
| B: `W/wide-avx2` | `d18183f630c6fcf10a964fb483234d45f0a3dca8873363f112dfb722bb505942` |
| C: `W/wide-avxvnni-pgo` | `eedc9f65c7d710e1dfd8d29abf23bdfab03a7fc9f91bdcd3bfc7c1f52d56499c` |

## 現行trainerでの疎通

デコーダは `cargo build --release --locked --offline` で生成。`prepare.sh` に実行引数と標準256の再export手順、`finish.sh` にPGOゲートと測定起動を保存。下記はrepoルートから (`W`, `PSV_DIR` を設定)。cp/WDLともtrain 50,000 / val 5,000行、1 epoch = **196更新**、途中停止なし。`--objective wdl` は勝率空間のMSE、`wdl-lambda=1` (評価値のみ) の既定。

```bash
source scripts/env.sh
W="$DATA_ROOT/work/task198_wide"
PSV_DIR="$DATA_ROOT/public/nodchip_suisho5_depth9"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$W/tmp" BINBO_STREAM_SCRATCH="$W/scratch"
for objective in cp wdl; do
  "$VENV_PY" -u -B -m trainer.train_nnue --out "$W/$objective" \
    --psv-chunks "$PSV_DIR/train_first64m.bin:0:50000" --val-psv "$PSV_DIR/shuffled.bin:0:5000" \
    --qat --qat-tie --factorize --augment-mirror --mirror-cache "$W/mirror_perm.npy" \
    --fast --device cpu --feature-dim 512 --hidden-dim 8 --hidden-dim2 96 \
    --epochs 1 --batch-size 256 --objective "$objective" --lr 6e-5 --seed 198
  "$VENV_PY" -B -m trainer.export_nnue "$W/$objective" --weights nnue_final.pt --out nnue_final.bnnq
  scripts/nnue_gate.sh --from-bnnq "$W/$objective/nnue_final.bnnq" \
    --engine "$W/wide-avx2" --work-dir "$W/gate-$objective-avx2"
  # PGOビルド完成後、同じゲートを --engine "$W/wide-avxvnni-pgo" と
  # --work-dir "$W/gate-$objective-pgo" でも実行。
done
```

BNQ2 magicと寸法512/8/96を確認。ゲートがtemplateなしの `binbo_to_yane.write_nn_bin` でnn.binを生成する。cp/WDL × AVX2/PGOの4実行すべて、`tools/parity_positions.sfen` 全32局面で次の同じ出力。各ゲートの整数列とengine生ログも保存。

```text
source BNNQ vs engine: exact=32/32 max|d|=0 -> GREEN(0cp)
written nn.bin vs engine: exact=32/32 max|d|=0 -> GREEN(0cp)
```

| nn.bin | SHA256 |
|---|---|
| cp (PGO・速度測定に使用、128,410,325 bytes) | `db7b6bd9716861bedd20c5d220a43aab7841f6c1b587888008ef2fe9ec7969d9` |
| wdl | `a977623b2b63ff4a379cbebfed1184b7816a69ff8aa4e566e265fe1655a17c38` |
| 採用256再生成 = 採用済み | `6f0fffd7f7e974200b6cbe40fa369ec261d6b1d501dea80a0c3ccaa0f16d7e6e` |

既定256は `models/task188_S2_MR/nnue_final.pt` とmodel_configを読み、出力をW内に作った。BNNQは既存 `nnue_final.bnnq` と `cmp` 完全一致 (SHA256 `39a507a2b6ac67a328c8bcced74b24b94e25e50b16f9ec75a201780f35d3c7fc`)。nn.binも従来どおり `--template "$DATA_ROOT/eval_dirs/task188_S2_MR/nn.bin"` を渡して書き出すと `cmp` 完全一致。template省略版は生成ヘッダの構造文字列が異なるためバイト一致せず、`default256/nn-generated-header.bin` として記録した。構造文字列後の全payloadも一致 (`default256/header_comparison.json`)。重みの回帰はtemplateを保持した従来経路で確認した。

## 探索速度

i7-14700KF、Hash **256 MiB**、FV_SCALE=16、定跡なし、CPU固定配置なし。Aは採用 `task188_S2_MR`、B/Cは同一の `gate-cp-avx2/eval`。負荷待ちなし、各測定種別・Threadsごとに **ABCABC…を5ラウンド**、計60 bench実行。各benchは新しいエンジンプロセスで起動。NPSはbenchの総nodes / 総探索ms (起動・ロード時間を除外)。表は5ラウンドの中央値とmin–max、比は同ラウンドのwide/Aの中央値とmin–maxで、信頼区間ではない。

深さ固定: `bench 256 <1|8> 15 default depth` (upstream既定4局面)。

| Threads | build | NPS中央値 [最小, 最大] (百万/秒) | 同ラウンドA比の中央値 [最小, 最大] |
|---:|---|---:|---:|
| 1 | A: 本番256 PGO | 1.521 [1.515, 1.630] | 1.000 [1.000, 1.000] |
| 1 | B: wide AVX2 | 1.230 [1.207, 1.263] | 0.810 [0.741, 0.834] |
| 1 | C: wide AVXVNNI PGO | 1.142 [1.126, 1.147] | 0.740 [0.704, 0.754] |
| 8 | A: 本番256 PGO | 11.363 [9.587, 12.073] | 1.000 [1.000, 1.000] |
| 8 | B: wide AVX2 | 9.386 [9.274, 9.544] | 0.826 [0.768, 0.996] |
| 8 | C: wide AVXVNNI PGO | 8.727 [8.649, 9.170] | 0.807 [0.718, 0.902] |

固定ノード: `bench 256 <1|8> 100000 "$W/positions200.sfen" nodes`。既存parity全32局面 + `vm_mirror_check_a.sfen` から重複を除いた168局面 (seed198)。同じ200局面、SHA256 `185d74f33a49bcc011064b224d1e46ca1321d3e04a7f05bcb9f77abaabd72af8`。これは診断用の局面集合で、対局の分布を保証しない。詰み等では10万未満で終わり、8 threadsでは超過もあるため、指定値ではなく実nodesで計算した。

| Threads | build | NPS中央値 [最小, 最大] (百万/秒) | 同ラウンドA比の中央値 [最小, 最大] |
|---:|---|---:|---:|
| 1 | A: 本番256 PGO | 1.630 [1.609, 1.646] | 1.000 [1.000, 1.000] |
| 1 | B: wide AVX2 | 1.318 [1.306, 1.331] | 0.808 [0.801, 0.827] |
| 1 | C: wide AVXVNNI PGO | 1.195 [1.191, 1.203] | 0.732 [0.724, 0.745] |
| 8 | A: 本番256 PGO | 10.939 [10.474, 11.473] | 1.000 [1.000, 1.000] |
| 8 | B: wide AVX2 | 9.861 [8.519, 10.344] | 0.902 [0.775, 0.942] |
| 8 | C: wide AVXVNNI PGO | 8.621 [8.227, 9.126] | 0.785 [0.751, 0.834] |

1 threadではwide AVX2/PGOの全ラウンドで総nodesと全bestmoveが一致 (深さ15は12,585,905 nodes、固定ノード200局面は19,916,097 nodes)。`verify_measurements.py` で全60件の件数・ABC順序・単スレッド探索の一致を確認し、`search_consistency.json` に保存。

再測定はrepoルートで `source scripts/env.sh` 後 `"$VENV_PY" -B -u "$W/measure.py"`。`measurements.json` に全実測・uptime、`speed_summary.json` に集計、`measurement_metadata.json` にbinary/eval/局面SHAと環境、`logs/*-t*-r*.{input,log}` に入力と生ログ。`artifact_checks.json` は学習更新数・SHA・ソース照合・ゲート・PGOの検査結果。

## 同じ時間で公平に比べるには

今回のwideは5万行×1周の疎通用で、採用256とは学習量・評価値の分布・探索木が異なる。NPSはその組合せの実測であり、構造だけの定数倍率や時間制の棋力を示さない。256/wideを同じデータ・目的関数・seed・更新条件で十分学習し、各exportを0cpゲートに通した上で、同一CPU・Threads・Hash・定跡/ponder/時計条件、同じ開始局面の先後ペアで時間制対局を行う必要がある。共有負荷は順序を交互にして対応させ、既定の物差しと新しいseedで確認する。固定ノード判定ではwide側ノード上限を実測NPS比に応じて下げると時間の近似になるが、実際の時間制確認も要る。学習後は活性化が変わるのでNPSを測り直す。

GPUでの学習速度・VRAM・CUDA更新は未測定。動作コード・ルール変更なしのためRust回帰/perftは対象外 (デコーダのrelease buildは成功)。
