"""Task 251: LLM の審判に当てる「試み」の一覧 (全体地図 §3・§4 から, 結果を伏せて書き直したもの)。

label: "+" はっきり強くなった / "-" はっきり弱くなった / "0" どちらでもない (全体地図の記録から, 事前に決めた)。
group: 同じ系統の試み (開発用と確認用に分けるときにまとめて動かす)。
cat: 種類 (教師 T, 自己対局 S, 土台の学習 B, 仕上げ F, 構造 A, データ D, その他 X)。カテゴリの事前確率の比べに使う。
文には結果を匂わせる言葉を書かない (check_leak で機械的に確かめる)。各項目は単独で審判に見せる。
"""

# 時期の状態 (その試みの直前の状態だけを書く。その試み自身が決めたことは書かない)
AB = "自前の Rust の探索 (αβ, 置換表, 反復深化)。評価関数は KP / HalfKP 型の小さなネット (100 万〜800 万局面, float の推論), 教師は技巧2 の depth 8 の評価値。"
C = "探索はやねうら王。評価関数は自作の HalfKP 256x2-32-32 (量子化を考えた学習), 教師は技巧2 の depth 8 の評価値 (蒸留)。"
C_AZ = "主な系統 (やねうら王 + 自作の NNUE, 教師は技巧2 の評価値) とは別に, AlphaZero 方式 (CNN の方策と価値, MCTS, 自己対局ループ) を試している。CNN は技巧2 の評価値の蒸留などで温めてから始める。"
D1 = "探索はやねうら王, 評価関数は HalfKP 256x2-32-32。教師は技巧2 の depth 8 の評価値, 局面は技巧2 の自己対局。別に, 大きな Transformer の評価ネットと MCTS も持っている。"
D2 = "探索はやねうら王, 評価関数は HalfKP 256x2-32-32。教師は, Transformer の評価ネットと MCTS で付けた探索入りのラベル (局面は技巧2 の自己対局)。"
D2F = D2 + " その土台に, 水匠5 の公開データで仕上げの学習をかけたものが採用版。"
D2FS = D2F + " 採用版には, さらに採用版どうしの自己対局のデータで仕上げ (目標に勝敗を 3 割混ぜる) をかけている。"
S11CTX = "探索はやねうら王, 評価関数は HalfKP 256x2-32-32。自前の土台 (技巧2 の局面 6,395 万に Transformer のラベル) をゼロから作り直す比べで, どの腕にも同じ軽い仕上げ (水匠5 の公開データ) をかける。"
E1 = "探索はやねうら王, 評価関数は HalfKP 256x2-32-32。教師は水匠5 の公開データ (depth 9 の評価値) で, 6,395 万局面から土台を学習する。"
E2 = "探索はやねうら王, 評価関数は HalfKP 256x2-32-32。土台は水匠5 の公開データ (depth 9 の評価値) 6,395 万局面で学習し, そのあと自己対局のデータで仕上げの学習をかける。"
F0 = "探索はやねうら王, 評価関数は HalfKP 256x2-32-32。土台は水匠5 の公開データで学習し, そのあと自己対局と公開データを混ぜた仕上げをかける。"
F = "探索はやねうら王, 評価関数は HalfKP 256x2-32-32。土台は水匠5 の公開データ 10.2 億局面を 2 周 (勝率空間の目的関数, lazy Adam, バッチ 1024), そのあと自己対局と公開データを混ぜた仕上げをかける。"

# 測り方
J_AB = "技巧2 のレベル別の相手との数十局, または検証データの指標。信頼区間はないことが多い。"
J_IND = "検証データの指標 (教師との相関や損失)。"
J_C = "前の採用版との直接対局 (数百局) など。"
J_D = "外部の物差しのエンジンに対する Elo (数百〜数千局, 95% 信頼区間), または前の採用版との直接対局。"
J_E = "外部の物差しのエンジン 2 本に対する Elo の差 (序盤 3 組, 約 4,800 局, 95% 信頼区間)。1 手 10 万ノード, 1 スレッド。"
J_L8 = "ノード数を 1/8 にした対局で, 外部の物差しに対する Elo の差 (95% 信頼区間)。"
J_AZ = "外部の相手 (別のエンジン) との対局。"

ITEMS = [
    # ---- 全体地図 §3 (効いたもの) から ----
    dict(id="L00", cat="X", group="engine", label="+", ctx=AB, j="同じ評価関数での直接対局 (数十局)。",
         change="自前の Rust の探索をやめ, 公開の探索エンジン (やねうら王) に自作の評価関数を載せて使う。",
         base="同じ評価関数を自前の探索で使ったもの。"),
    dict(id="L01", cat="B", group="lr_C", label="+", ctx=C, j=J_C,
         change="学習率を 1e-3 から 1e-5 に下げる (800 万局面)。", base="学習率 1e-3 で同じデータを学習したもの。"),
    dict(id="L02", cat="B", group="lr_D", label="+", ctx=D2, j=J_D,
         change="学習率を 1e-5 から 3e-5 と 6e-5 に上げる (3,200 万局面)。", base="学習率 1e-5。"),
    dict(id="L03", cat="D", group="data_C", label="+", ctx=C, j=J_C,
         change="同じ教師で, 学習データを 800 万局面から 1,600 万, 3,200 万局面に増やす。", base="800 万局面。"),
    dict(id="L04", cat="D", group="data_D", label="+", ctx=D2, j=J_C,
         change="学習データを 3,200 万局面から 6,400 万局面に増やす。", base="3,200 万局面。"),
    dict(id="L05", cat="D", group="data_E", label="+", ctx=E2, j=J_E,
         change="土台の学習データ (公開データ) を 6,395 万局面から 1.28 億局面に増やし, 同じ仕上げをかける。",
         base="6,395 万局面の土台に同じ仕上げをかけたもの。"),
    dict(id="L06", cat="D", group="data_F", label="+", ctx=F0, j=J_E,
         change="更新の回数をほぼ同じに保ったまま, 1.28 億局面を 12 周する代わりに, 新しいデータを 4 倍 (5.12 億局面) にして 3 周する。仕上げ前の土台どうしで比べる。",
         base="1.28 億局面 × 12 周の土台。"),
    dict(id="L07", cat="B", group="lr_D", label="+", ctx=D2, j=J_C,
         change="同じ 6,400 万局面で, 学習の周数を 12 周から 24 周に増やす。", base="12 周。"),
    dict(id="L08", cat="T", group="searchlabel", label="+", ctx=D1, j=J_C,
         change="教師を, 技巧2 の depth 8 の評価値から, 自前の Transformer の評価ネットと MCTS (探索) で付けた評価値に替える (同じ局面, 3,200 万局面)。",
         base="技巧2 の評価値を教師にしたもの。"),
    dict(id="L09", cat="T", group="quiet", label="+", ctx=D2, j=J_D,
         change="学習の局面を, 静止探索の末端の静かな局面に置き換え, 置き換えた局面にラベルを付け直す。",
         base="元の局面と元のラベル。"),
    dict(id="L10", cat="F", group="public_finish", label="+", ctx=D2, j=J_D,
         change="その時の土台に, 水匠5 の公開データ (depth 9 の評価値) 724 万局面 × 2 周で仕上げの学習をかける。",
         base="仕上げをかけない土台。"),
    dict(id="L11", cat="T", group="public_scratch", label="+", ctx=D2, j=J_D,
         change="水匠5 の公開データ 6,395 万局面だけで, ゼロから評価関数を学習する (自前のラベルを使わない)。",
         base="自前のラベルだけで学習した評価関数。"),
    dict(id="L12", cat="D", group="exclude", label="+", ctx=D2, j=J_C,
         change="学習の局面から, 王手がかかっている局面と駒を取れる局面を外す。", base="外さないもの。"),
    dict(id="L13", cat="B", group="mirror", label="+", ctx=AB, j=J_IND,
         change="学習データに, 盤面を左右反転した局面を足す (鏡像の水増し)。", base="水増ししないもの。"),
    dict(id="L14", cat="B", group="factorizer", label="+", ctx=D2, j=J_D,
         change="学習のときだけ, HalfKP の特徴に玉の位置によらない粗い特徴を足して重みを共有させ (Factorizer), 推論のネットには畳み込んで戻す。",
         base="Factorizer なし。"),
    dict(id="L15", cat="B", group="lazy", label="+", ctx=F0, j=J_E,
         change="学習器の Adam を, 疎な入力の重みについてはその局面で使われた行だけを更新する lazy Adam に替える (同じ 1.28 億局面 × 12 周, 勝率空間の目的関数)。",
         base="普通の (密な) Adam。"),
    dict(id="L16", cat="B", group="batch_obj", label="+", ctx=F0, j=J_E[:-1] + " 仕上げ前の土台どうしで, どちらもバッチ 16384 で比べる。",
         change="学習の目的関数を, 評価値 (cp) の Huber 回帰から, 評価値を勝率に変換した空間での誤差に替える (バッチ 16384)。",
         base="cp の Huber 回帰 (バッチ 16384)。"),
    dict(id="L17", cat="A", group="w512", label="+", ctx=F, j="1 手 10 万ノード (両方同じノード数) の対局で, 外部の物差しに対する Elo の差 (95% 信頼区間)。",
         change="評価関数の形を 256x2-32-32 から 512x2-8-96 に替える (入力の特徴変換の幅を 2 倍, 隠れ層も 8-96 に)。データと作り方は同じ。",
         base="256x2-32-32 の採用版。"),
    dict(id="L18", cat="S", group="az", label="+", ctx=C_AZ, j=J_AZ,
         change="AlphaZero 方式の自己対局ループで, 方策の学習の目標に, 教師 (技巧2) の手を半分混ぜる。", base="混ぜないループ。"),
    dict(id="L19", cat="F", group="sp_finish1", label="+", ctx=D2F, j=J_E,
         change="採用版どうしの自己対局 (15 万局, 詰みを読み切るまで指す) のデータで, 採用版に仕上げの学習をかける。目標には対局の勝敗を 3 割混ぜる。",
         base="この仕上げをかける前の採用版。"),
    dict(id="L20", cat="F", group="sp_finish3", label="+", ctx=E1, j=J_E,
         change="公開データで学んだ評価関数 (仕上げなし) に, 自前の系統の採用版が指した自己対局のデータで仕上げの学習をかける。",
         base="仕上げをかけない評価関数。"),
    dict(id="L21", cat="F", group="sp_finish4", label="+", ctx=E2, j=J_E,
         change="自己対局のデータと公開データを混ぜて, 仕上げを 1 回の学習で行う。", base="その時の採用版 (仕上げを順に別々にかけたもの)。"),
    dict(id="L22", cat="D", group="data_F", label="+", ctx=F0, j=J_E,
         change="土台を公開データ 10.2 億局面 × 2 周に大きくし, 自己対局と公開データを混ぜた仕上げをかける。",
         base="前の採用版 (1.28 億局面規模の土台に同じ種類の仕上げ)。"),
    dict(id="L23", cat="S", group="sp_gen", label="+", ctx=F, j=J_E,
         change="仕上げに使う自己対局を, 今の評価関数で指し直した別の世代にする。", base="古い世代の自己対局で仕上げたもの。"),
    dict(id="L25", cat="X", group="time", label="+", ctx=E2, j="自己対局での先手の得点。",
         change="先手のときの持ち時間の使い方を変える (やねうら王の SlowMover を 70 に, 序盤に使う時間に上限)。", base="既定の設定。"),
    dict(id="L26", cat="X", group="ownsearch", label="+", ctx=AB, j=J_AB,
         change="自前の探索に静止探索・PVS・LMR を入れ, HalfKP の特徴の実装を正準の形に差し替える。", base="それらがない自前の探索と特徴。"),
    # ---- 全体地図 §4 (効かなかったもの・決まらなかったもの) から ----
    dict(id="T01", cat="T", group="T01", label="-", ctx=AB, j=J_AB,
         change="教師の技巧2 の読みを depth 8 から 10〜12 に深くする。", base="depth 8 の教師。"),
    dict(id="T02", cat="T", group="T02", label="-", ctx=C, j=J_C,
         change="自前のエンジンで付けた一部のラベルの読みを depth 12 から 14 に深くする。", base="depth 12 のラベル。"),
    dict(id="T03", cat="T", group="relabel_E", label="0", ctx=D2FS, j=J_E,
         change="自己対局の仕上げのデータの一部の局面のラベルを, depth 9 でなく depth 11 で読み直して仕上げる。",
         base="同じ局面を depth 9 で読み直して仕上げた版。"),
    dict(id="T04", cat="T", group="T04", label="-", ctx=AB, j=J_AB,
         change="教師を, 深層学習のエンジン dlshogi の静的な価値 (勝率) に替える。", base="技巧2 の評価値の教師。"),
    dict(id="T05", cat="T", group="az", label="-", ctx=C + " " + C_AZ, j=J_C,
         change="3,200 万局面の教師の評価値を, AlphaZero 方式の CNN の価値の出力で上書きする (その CNN は技巧2 の蒸留で作ったもの)。",
         base="技巧2 の評価値の教師 (同じ局面)。"),
    dict(id="T06", cat="T", group="az", label="-", ctx=C + " " + C_AZ, j=J_C,
         change="教師を, 自己対局ループを 100 世代回したあとの AlphaZero 方式の CNN の価値に替える。", base="技巧2 の評価値の教師。"),
    dict(id="T08", cat="T", group="searchlabel", label="0", ctx=D1, j="100 万局面で学習した評価関数どうしの対局。",
         change="探索入りのラベルを作るときの MCTS の探索量を, 1 局面あたり 8 から 32 に増やす。", base="探索量 8。"),
    dict(id="T09", cat="T", group="searchlabel", label="0", ctx=D2, j=J_D,
         change="教師を, 技巧2 の評価値と探索入りのラベルの 1:1 の平均にする。", base="探索入りのラベルだけ。"),
    dict(id="T10", cat="T", group="T10", label="0", ctx=D2, j=J_D,
         change="探索入りのラベルの値の分布を, 技巧2 の評価値の分布に合わせて較正する。", base="較正しないラベル。"),
    dict(id="T11", cat="T", group="T11", label="0", ctx=D2, j="外部の物差し 2 本に対する Elo (計 1,600 局, 95% 信頼区間)。",
         change="激しい局面 (駒の取り合いの途中など) だけ, ラベルを付け直す。", base="付け直さないもの。"),
    dict(id="T12", cat="T", group="quiet", label="0", ctx=D2, j=J_D,
         change="学習の局面を静止探索の末端の局面に置き換えるが, ラベルは元の局面のものをそのまま使う。", base="元の局面と元のラベル。"),
    dict(id="T13", cat="T", group="public_finish", label="0", ctx=D2, j=J_D,
         change="自前のラベルの 6,400 万局面に, 水匠5 の公開データを 1 割混ぜて, ゼロから学習する。", base="自前の 6,400 万局面だけ。"),
    dict(id="T14", cat="T", group="relabel_E", label="-", ctx=E1, j=J_E,
         change="技巧2 の自己対局の局面に, 自前のエンジン (やねうら王 + 自作の評価関数, depth 9) でラベルを付け, ゼロから学習する。",
         base="水匠5 の公開データで学習した評価関数。"),
    dict(id="T15", cat="T", group="relabel_E", label="-", ctx=E1, j=J_E,
         change="公開データで学習した評価関数の続きを, 自前のエンジン (depth 9) で付けたラベル (技巧2 由来の局面) で学習する。",
         base="続きを学習しない評価関数。"),
    dict(id="T16", cat="T", group="wdl_mix", label="-", ctx=D2, j=J_D,
         change="土台の学習の目標に, その局面が出た対局 (技巧2 どうし) の勝敗を混ぜる。", base="評価値だけの目標。"),
    dict(id="T17", cat="T", group="wdl_mix", label="0", ctx=F, j=J_E,
         change="土台の続きを 1 周学習するとき, 目標に水匠5 の公開データの勝敗を 3 割混ぜる。", base="勝敗を混ぜずに続きを 1 周学習したもの。"),
    dict(id="T18", cat="F", group="sp_finish1", label="-", ctx=D2FS, j=J_E,
         change="自己対局の仕上げで目標に混ぜる勝敗の割合を, 3 割から 5 割または 1.5 割に変える。", base="3 割の採用版。"),
    dict(id="T19", cat="F", group="f218", label="-", ctx=F, j=J_L8,
         change="仕上げで目標に混ぜる勝敗の割合を, 3 割から 0 (勝敗なし) または 6 割に変える。", base="3 割。"),
    dict(id="T20", cat="X", group="T20", label="-", ctx=F, j=J_E,
         change="評価関数の出力をエンジンの評価値に直す倍率 (FV_SCALE) を, 今の 16 から変える。", base="16。"),
    dict(id="S01", cat="S", group="S01", label="-", ctx=C, j=J_C,
         change="採用版の評価関数で自己対局し, 採用版自身の探索の評価値をラベルにして再学習するループを回す。",
         base="ループ前の採用版。"),
    dict(id="S02", cat="S", group="az", label="-", ctx=C_AZ, j="ループ前の CNN との対局 (同じ探索量)。",
         change="AlphaZero 方式の自己対局ループを, 価値の頭だけ蒸留で温め, 方策は乱数の CNN から 150 世代回す。", base="ループ前の CNN。"),
    dict(id="S03", cat="S", group="az", label="0", ctx=C_AZ, j=J_AZ,
         change="AlphaZero 方式の自己対局ループを, さらに長く回す。", base="延長する前のループの到達点。"),
    dict(id="S05", cat="S", group="az", label="-", ctx=C_AZ, j=J_AZ,
         change="方策だけを学ぶ AlphaZero 方式の自己対局ループを回す。", base="ループ前の方策。"),
    dict(id="S06", cat="S", group="az", label="0", ctx=D2 + " " + C_AZ, j="NNUE の生徒どうしの対局。",
         change="AlphaZero 方式のループで育てた価値を, NNUE の教師として使う。", base="ループ前の価値を教師にした NNUE。"),
    dict(id="S08", cat="S", group="sp_finish2", label="0", ctx=D2FS, j=J_E,
         change="新しい採用版どうしで自己対局を指し直し (2 周目), そのデータで同じ仕上げをかける。", base="1 周目の自己対局で仕上げた採用版。"),
    dict(id="S09", cat="S", group="sp_finish2", label="0", ctx=D2FS, j=J_E,
         change="1 周目と 2 周目の自己対局のデータを合わせ (2 倍), 自己対局で仕上げる前の評価関数から仕上げをかけ直す。", base="1 周目の自己対局で仕上げた採用版。"),
    dict(id="S10", cat="S", group="sp_finish2", label="0", ctx=D2FS, j=J_E,
         change="自己対局のデータから捨てていた末端の局面に, 採用版の depth 9 でラベルを付け直して足し, 仕上げをかける。", base="末端の局面を足さない同じ仕上げ (2 周目) の版。"),
    dict(id="S11", cat="S", group="S11", label="-", ctx=S11CTX, j=J_E,
         change="土台の学習データに, 採用版の自己対局のデータ (勝敗つき) を最初から混ぜる。",
         base="自前のラベルだけの土台 (同じ仕上げ)。"),
    dict(id="S12", cat="S", group="sp_gen", label="0", ctx=E2, j=J_E,
         change="仕上げを, 一段弱い世代の評価関数で指した自己対局で作り直す。", base="今の仕上げ。"),
    dict(id="S13", cat="S", group="sp_gen", label="0", ctx=F, j=J_E,
         change="今の採用版どうしの自己対局で次の世代のデータを作り, それで仕上げ直す。", base="今の採用版。"),
    dict(id="S14", cat="S", group="f218", label="0", ctx=F, j=J_L8,
         change="仕上げに, 今の世代に加えて前の世代の自己対局も足す。", base="今の世代だけ。"),
    dict(id="B01", cat="B", group="B01", label="-", ctx=AB, j=J_IND,
         change="学習の損失を MSE から Huber (δ600) に替え, 評価値の切り詰めを 5000 から 2000 にする。", base="MSE, 切り詰め 5000。"),
    dict(id="B03", cat="B", group="batch_obj", label="-", ctx=AB, j=J_AB,
         change="目的関数を, 評価値を勝率に変換した空間, または勝ち・引き分け・負け (WDL) の形にする (200 万局面の小さなネット, のちに技巧2 寄りのラベルでも試した)。",
         base="評価値 (cp) の回帰。"),
    dict(id="B05", cat="B", group="B05", label="0", ctx=D2, j=J_D,
         change="学習の終わりの重みを平均して使う (SWA)。", base="最後の重み。"),
    dict(id="B06", cat="B", group="batch_obj", label="-", ctx=E2, j=J_E,
         change="学習のバッチを 1024 から 16384 に大きくする (6,395 万局面 × 12 周, cp の回帰)。", base="バッチ 1024。"),
    dict(id="B07", cat="B", group="batch_obj", label="0", ctx=E2, j=J_E,
         change="学習のバッチを 1024 から 4096 に大きくする (6,395 万局面 × 12 周, cp の回帰)。", base="バッチ 1024。"),
    dict(id="B07b", cat="B", group="batch_obj", label="0", ctx=F, j=J_E,
         change="土台の学習のバッチを 1024 から 4096 にし, 学習率を √4 倍にする。同じ仕上げをかける。", base="バッチ 1024 の採用版。"),
    dict(id="B08", cat="B", group="B08", label="-", ctx=F, j=J_E,
         change="学習器を, 公開されている別の学習器 (BulletOu) に替える (同じデータ)。", base="自作の学習器。"),
    dict(id="B09", cat="B", group="lr_C", label="0", ctx=C, j=J_IND,
         change="高い学習率から始めて cosine で下げる。", base="一定の学習率。"),
    dict(id="B10", cat="B", group="lr_D", label="0", ctx=D2, j="外部の物差しに対する Elo (800 局, 95% 信頼区間)。",
         change="学習の最後の 4 周だけ, 学習率を cosine で下げる。", base="一定の学習率。"),
    dict(id="B11", cat="B", group="lr_D", label="0", ctx=D2, j=J_D,
         change="6,400 万局面で, 学習率を 6e-5 に上げ, 周数を 24 から 12 に半分にする。", base="学習率 3e-5, 24 周。"),
    dict(id="B12", cat="B", group="lr_D", label="0", ctx=D2, j=J_D,
         change="6,400 万局面, 学習率 6e-5 で 24 周学習し, 検証の損失が最良の重みではなく最後の周の重みを使う。",
         base="採用版 (学習率 3e-5, 24 周, 検証の損失が最良の重み)。"),
    dict(id="B13", cat="B", group="lr_F", label="+", ctx=F, j=J_E,
         change="一定の学習率で作った土台の続きを, 学習率を下げて学習し, 同じ仕上げをかける。", base="学習率を下げずに続きを学習した土台に同じ仕上げ。"),
    dict(id="B14", cat="B", group="lr_F", label="-", ctx=F, j=J_E,
         change="土台をゼロから, 学習率を終わりに向けて下げる予定で作り, 同じ仕上げをかける。", base="一定の学習率の土台に同じ仕上げ。"),
    dict(id="B15", cat="B", group="lr_F", label="0", ctx=F, j=J_E,
         change="一定の学習率の土台にかける仕上げの学習率を下げる。", base="今の仕上げの学習率。"),
    dict(id="B16", cat="B", group="data_F2", label="0", ctx=F, j=J_E,
         change="土台の続きをまだ使っていない新しいデータで学習しながら学習率を下げ, 同じ仕上げをかける。", base="新しいデータで続けるだけ (学習率は下げない) に同じ仕上げ。"),
    dict(id="B17", cat="B", group="w512", label="0", ctx=F + " 評価関数の形は 512x2-8-96 に替えたところ。", j=J_E,
         change="幅 512 の土台を, 同じデータでもう 1 周学習し, 同じ仕上げをかける。", base="1 周少ない土台に同じ仕上げ。"),
    dict(id="B17b", cat="B", group="w512", label="+", ctx=F + " 評価関数の形は 512x2-8-96 に替えたところ。", j=J_E,
         change="幅 512 の土台の続きを, まだ使っていないデータで 1 周学習し, 同じ仕上げをかける。",
         base="同じデータでもう 1 周学習した土台に同じ仕上げ (学習率と更新の回数はそろえる)。"),
    dict(id="B17c", cat="B", group="w512", label="0", ctx=F + " 評価関数の形は 512x2-8-96 に替えたところ。",
         j="一度も使っていない序盤 6 組で, 外部の物差し 2 本に対する Elo の差 (各腕 9,600 局, 95% 信頼区間)。1 手 10 万ノード, 1 スレッド。",
         change="幅 512 の土台の続きを, まだ使っていないデータで 1 周学習し, 同じ仕上げをかける。",
         base="続きを学習しない 512 の採用版。"),
    dict(id="F01", cat="F", group="public_finish", label="-", ctx=D2, j=J_D,
         change="公開データでの仕上げの周数と学習率を変える (2 周を 4 周または 1 周に, 学習率も変える)。", base="2 周の仕上げ。"),
    dict(id="F02", cat="F", group="sp_finish3", label="0", ctx=D2FS, j=J_E,
         change="自己対局での仕上げのあとに, 公開データでもう一度学習をかける。", base="採用版。"),
    dict(id="F03", cat="F", group="sp_finish4", label="0", ctx=E2, j=J_E,
         change="自己対局と公開データを混ぜた仕上げから, 1 周目の自己対局のデータを外す。", base="外さない混ぜた仕上げ。"),
    dict(id="F04", cat="F", group="lr_F", label="0", ctx=F, j=J_E,
         change="一定の学習率の土台にかける仕上げを, 2 周から 1 周にする。", base="2 周の仕上げ。"),
    dict(id="F05", cat="F", group="f218", label="-", ctx=F, j="外部の物差しに対する Elo の差 (一部はノード数 1/8 の安い対局, 95% 信頼区間)。",
         change="仕上げの学習率を, 今の値の 2 倍または半分にする。", base="今の仕上げの学習率。"),
    dict(id="F06", cat="F", group="f218", label="0", ctx=F, j=J_E,
         change="仕上げを 2 周から 4 周にする。", base="2 周の仕上げ。"),
    dict(id="F07", cat="F", group="f218", label="0", ctx=F, j=J_L8,
         change="仕上げのデータから公開データを外し, 自己対局だけで仕上げる。", base="自己対局と公開データを混ぜた仕上げ。"),
    dict(id="A01", cat="A", group="A01", label="0", ctx=AB, j=J_AB,
         change="入力の特徴変換の幅を広げる (KP の 32 を 256 に, 8 を 64 に)。float の推論なので, 幅は速さに直結する。", base="狭い幅。"),
    dict(id="A03", cat="A", group="w512", label="-", ctx=F, j="同じ持ち時間の対局 (512 は計算が重いので, 1 手 10 万ノードに速さの比 0.785 をかけた 7.8 万ノード), 外部の物差しに対する Elo の差 (95% 信頼区間)。",
         change="評価関数の形を 256x2-32-32 から 512x2-8-96 に替える (データと作り方は同じ)。", base="256x2-32-32 の採用版 (10 万ノード)。"),
    dict(id="A03d", cat="A", group="w512", label="+", ctx=F, j="同じ持ち時間で深さ 8 倍の対局 (256 は 80 万ノード, 512 は速さの比 0.827 をかけた 66.1 万ノード), 外部の物差し (同じく 8 倍) に対する Elo の差 (95% 信頼区間)。",
         change="評価関数の形を 256x2-32-32 から 512x2-8-96 に替える (データと作り方は同じ)。", base="256x2-32-32 の採用版。"),
    dict(id="A04b", cat="A", group="w512", label="-", ctx=F, j=J_L8,
         change="隠れ層の形を 32-32 から 8-96 に替える (入力の幅は 256 のまま)。同じ仕上げをかける。", base="256x2-32-32 の採用版。"),
    dict(id="A05", cat="A", group="features_B", label="-", ctx=AB, j=J_AB,
         change="入力の特徴を HalfKP から HalfKA / HalfKAv2 (玉そのものも駒の特徴に含める) に替える (幅 8, 800 万局面)。", base="HalfKP。"),
    dict(id="A06", cat="A", group="features_B", label="-", ctx=AB, j=J_AB,
         change="玉の周りの駒の組の特徴 (king-zone KPP) を足す。", base="足さないもの。"),
    dict(id="A07", cat="A", group="A07", label="-", ctx=D2, j=J_D,
         change="特徴を HalfKP_vm (左右の鏡像をまとめて数を減らす形) に替え, 重みの共有で実装する。", base="HalfKP。"),
    dict(id="A09", cat="A", group="az", label="-", ctx=D1, j="評価ネットどうしの比べ (200 万局面, 8〜14 周の学習)。",
         change="Transformer の評価ネットを大きくする (7.6M / 14.4M パラメータ)。", base="小さい Transformer。"),
    dict(id="D01", cat="D", group="exclude", label="-", ctx=D2, j=J_D,
         change="王手と駒取りの局面に加えて, 駒得できる局面も学習から外す。", base="王手と駒取りの局面だけ外したもの。"),
    dict(id="D02", cat="D", group="exclude", label="-", ctx=D2, j=J_D,
         change="2 つの教師 (技巧2 と探索入りのラベル) の評価が大きく食い違う局面を学習から外す。", base="外さないもの。"),
    dict(id="D04", cat="D", group="exclude", label="0", ctx=D2, j=J_D,
         change="2 つの教師の評価が大きく食い違う局面の, 学習の重みを上げる。", base="重みを変えないもの。"),
    dict(id="D06", cat="D", group="data_F", label="0", ctx=F0, j=J_E,
         change="土台の学習データを 5.12 億局面 (3 周) から 10.2 億局面 (2 周) に増やす。土台どうしと, 同じ仕上げのあとで比べる。",
         base="5.12 億局面の土台。"),
    dict(id="D07", cat="D", group="data_F2", label="0", ctx=F, j=J_E,
         change="できあがった土台の続きを, まだ使っていない新しいデータで 1 周学習する (Adam は作り直す)。同じ仕上げをかける。",
         base="続きを学習しない土台に同じ仕上げ。"),
    dict(id="D08b", cat="D", group="D08b", label="0", ctx=F, j=J_E,
         change="勝負がついた局面 (評価値 ±2000 の外) を土台の学習から間引き, 同じ仕上げをかける。",
         base="間引かない土台に同じ仕上げ。"),
    dict(id="X02", cat="X", group="az", label="0", ctx=C_AZ, j=J_AZ,
         change="AlphaZero 方式の CNN で対局するときの MCTS の探索量 (1 手あたりの sims) を増やす。", base="少ない sims。"),
    dict(id="X04", cat="X", group="X04", label="0", ctx=AB, j=J_AB,
         change="自前の探索で, 1 手あたりの持ち時間を増やす。", base="短い持ち時間。"),
    dict(id="X05", cat="X", group="policy", label="0", ctx=E2, j="やねうら王の探索の効率の指標と対局。",
         change="GPU の方策ネットの予測 (線形の予測器を通す) で, やねうら王の探索の読みの配分を決める。", base="やねうら王の既定の探索。"),
    dict(id="X06", cat="X", group="policy", label="0", ctx=E2, j="方策ネットの手の一致率と対局。",
         change="方策ネットを, 自己対局のデータで学習し直す。", base="学習し直す前の方策ネット。"),
]

# 延長 = 既にある作り方の数値 (データ量, 周数, 学習率とその下げ方, バッチ, 幅や層の大きさ, 探索量・読みの深さ・持ち時間, 割合や倍率) を変えるか,
# 同じ作り方を繰り返す・世代を替える, または既に使っている種類のデータを足す・減らすだけの試み (reviewer-stats 2 回目: 決まりを 1 つにそろえた)
EXT = set("L01 L02 L03 L04 L05 L06 L07 L17 L22 L23 L25 T01 T02 T03 T08 T18 T19 T20 S03 S08 S09 S12 S13 S14 "
          "B06 B07 B07b B09 B10 B11 B13 B14 B15 B16 B17 B17b B17c F01 F03 F04 F05 F06 F07 "
          "A01 A03 A03d A04b A09 D06 D07 X02 X04".split())
# 各行の最初の Task の番号。時期 (0 = A/B ≤ 056, 1 = C 057〜085, 2 = D 086〜140, 3 = E 141〜190, 4 = F 191〜) はこれで決める
TASK = dict(L00=56, L01=61, L02=120, L03=62, L04=107, L05=188, L06=200, L07=109, L08=100, L09=128, L10=142, L11=145, L12=106,
            L13=36, L14=125, L15=199, L16=193, L17=219, L18=94, L19=154, L20=166, L21=181, L22=202, L23=205, L25=180, L26=47,
            T01=43, T02=70, T03=164, T04=55, T05=84, T06=84, T08=103, T09=105, T10=130, T11=134, T12=119, T13=142, T14=146,
            T15=150, T16=50, T17=207, T18=155, T19=218, T20=118,
            S01=66, S02=78, S03=81, S05=91, S06=98, S08=159, S09=160, S10=162, S11=172, S12=187, S13=208, S14=218,
            B01=33, B03=51, B05=138, B06=190, B07=190, B07b=226, B08=206, B09=61, B10=110, B11=122, B12=124, B13=209,
            B14=211, B15=213, B16=214, B17=223, B17b=233, B17c=234,
            F01=143, F02=179, F03=184, F04=215, F05=218, F06=218, F07=218,
            A01=34, A03=222, A03d=230, A04b=225, A05=52, A06=48, A07=132, A09=89,
            D01=114, D02=115, D04=117, D06=200, D07=214, D08b=231, X02=83, X04=30, X05=167, X06=173)
assert set(TASK) == {i["id"] for i in ITEMS}
for _it in ITEMS:
    _it["ext"] = _it["id"] in EXT
    _t = TASK[_it["id"]]
    _it["era"] = 0 if _t <= 56 else 1 if _t <= 85 else 2 if _t <= 140 else 3 if _t <= 190 else 4

LEAK_WORDS = ["改善", "悪化", "勝ち", "負け", "効い", "効か", "採用され", "見えない", "頭打ち", "失敗", "成功",
              "強くな", "弱くな", "以後", "やめた", "落とし", "上回", "下回", "Elo +", "Elo −", "CI"]


def check_leak():
    bad = []
    for it in ITEMS:
        text = it["ctx"] + it["change"] + it["base"] + it["j"]
        for w in LEAK_WORDS:
            if w in text.replace("勝ち・引き分け・負け", ""):
                bad.append((it["id"], w))
    return bad


if __name__ == "__main__":
    import collections
    ids = [it["id"] for it in ITEMS]
    assert len(ids) == len(set(ids))
    print(len(ITEMS), collections.Counter(it["label"] for it in ITEMS))
    print("leak:", check_leak())
