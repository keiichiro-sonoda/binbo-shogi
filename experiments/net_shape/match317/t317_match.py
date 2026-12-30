#!/usr/bin/env python3
"""Task 317 (reports/task317_mt_clock.md): Task 313 §3.2 の実行役 experiments/net_shape/match313/t313c_match.py の写し。替えたのは:
多スレッドの盤 (1 盤 = CPU 12 個, 2 本のエンジンが同じ 12 個を Threads 12 で使う, ポンダーなし, 盤は登録の 2 つ: CPU 4-9,16-21 と
10-15,22-27), 登録の腕を M の 1 本 (基準 = 今の採用の並べ替えた写し task299_fin_dl15b-k175-x8-e8-fx-ftperm + f_hp512,
腕 = Task 313 の 1 本の並べ替えた写し task313_fin_dk15b-full-sfnn1536-e8-ftperm + f_sf1536, 時計 S = 30 秒 + 1 秒 (倍率 0.1),
種 2031700000, 400 組, 置換表 2,048 MB), 手ごとの nps を局の記録に入れる (読む速さの点検), 試しに nps の下限の線,
名前 (T313C -> T317)。下の説明は元のまま (「1 枠 = CPU 2 個」は「1 盤 = CPU 12 個を 2 本で」と読む)。

Task 313 §3.2 (reports/task313_sfnn_full.md): Task 312 の実行役 experiments/net_shape/match/t312_match.py の写し。替えたのは:
登録の腕を 1 本 (C: 基準 = 今の採用 task299_fin_dl15b-k175-x8-e8-fx (並べ替える前の写し, 12/4 の §3.2 の変更) + HalfKP 512 の一番速い版 f_hp512, 腕 = Task 313 の 1 本
task313_fin_dk15b-full-sfnn1536-e8 + SFNN 1536 の一番速い版 f_sf1536, 時計 L = 60 秒 + 2 秒, 種 2031500000, 400 組) にし, 時間切れの
割合の上限 TIMEOUT_RATE を 1.0 にした (§3.2: 時間切れは何局あっても障害に数えず負けとして数えるので, 割合では止まらない),
名前 (T312 -> T317)。下の説明は元のまま。

Task 312 (reports/task312_equal_time_home.md): 母艦 (14700KF) で, 持ち時間をそろえて評価関数の形 (腕) と今の形 (基準 DK) を指し比べる実行役。
Task 301 の実行役 experiments/yane_speedup/match/t301_match.py の写し。替えたのは: 腕の評価関数 (--arm-eval-dir。腕と基準でエンジンも評価関数も違う),
登録の値 (腕ごとの表 ARMS: 時計の倍率・種・エンジン 2 本と評価関数 2 本の sha256, --arm-id で選ぶ), 枠と使える CPU (母艦の 10 枠, Task 288 と同じ),
「腕が先手の局は腕に基準の設定を渡す」(Task 300 の後手番だけの定跡の名残り) を外した, 全部の枠の試しを腕ごとに (時計の余裕の線は倍率に比例), 名前 (T301 -> T312)。
下の説明は元のまま (定跡を腕のエンジンと読む)。

Task 301 (reports/task303_latest_vs_rewrite.md): 書き換えたやねうら王 (基準) 対 上流の最新のやねうら王 (腕) の対局の実行役。
Task 300 の実行役 experiments/book_mine/match/t300_match.py の写し。替えたのは: 腕 = 定跡の設定ではなく別のエンジン (--arm-engine, 旧 --book の席。
腕の設定は基準と同じ), 登録の値 (エンジン 2 本・評価関数・出だしの一覧の sha256, 種), 名前 (T300 -> T301)。下の説明は元のまま (定跡を腕のエンジンと読む)。

Task 300: 持ち時間つき・ポンダーありの対局で, 「自分で掘った定跡 (後手番だけ)」を使う設定と定跡なしの設定を比べる実行役。
(Task 288 の実行役 experiments/task288/t288_match.py の写し。事前登録 reports/task300_book_match.md。替えたのは:
 腕の定跡と設定 (FlippedBook false: 後手番だけで引く), 登録の値 (エンジン・評価関数・定跡の sha256, 種), 枠と使える CPU (Xeon の
 27 枠: 1 枠 = 同じ物理コアの 2 本 k と k+28, k = 1〜27), 置き場の道 (この道具は Xeon の写しの置き場でも動く), 名前の頭 (T288 -> T301)。)

  source scripts/env.sh
  $VENV_PY -B experiments/net_shape/match317/t317_match.py selftest
  $VENV_PY -B experiments/net_shape/match317/t317_match.py run --out <出力先> --pairs N --seed S --scale 0.2 \
      --slots 4,5 6,7 8,9 10,11 16,17 18,19 20,21 22,23 24,25 26,27 --arm-engine <腕のエンジン> --openings <出だしの一覧>
  $VENV_PY -B experiments/net_shape/match317/t317_match.py openings --csa <棋譜の置き場> --out <出だしの一覧>     (1 回だけ。棋譜を全部読む)

決まり (事前登録 reports/task300_book_match.md):
- 1 組 (pair) = 同じ出だし (平手からの最初の 4 手) で 2 局。腕 (定跡を使う側) の先後を入れ替える。出だしは, floodgate の公開の棋譜の
  強い対局 (両者のレーティング 3600 以上) の最初の 4 手を, 実戦の頻度どおりに重複ありで引く (同じ出だしが何組も出てよい)。
- 対局は平手の初手から時計を動かす。最初の 4 手は, 手番の側のエンジンに普通に考えさせて (先読みは送らない) かかった時間を時計から
  引き, 返ってきた手は捨てて決めた手を指す (投了・宣言・時間切れ・非合法手は差し替えより先に普通に裁定)。5 手目からは普通に指す。組の 2 局は同じ枠 (slot) で続けて指す。
- 1 枠 = CPU 2 個。1 局のあいだ, 2 本のエンジン (Threads 1) を 1 個ずつに固定する (taskset)。腕がどちらの CPU を使うかは
  組の番号と組の中の番号で入れ替える (腕は各 CPU を半分ずつ使う)。
- 両側とも同じエンジン・同じ評価関数で, 同じ中継 (experiments/clock/usi_opening_slowmover_proxy.py) を通す。SlowMover は
  両側とも 100 のまま (中継は 100 を 1 回送るだけ)。腕のエンジンの設定にだけ定跡の設定を足す (book_options)。
  --arm-plies は, 序盤の消費の比を見る窓の手数としてだけ使う。
- 時計は monotonic_ns。手番が来た時刻 (相手の bestmove を受けた時刻) から自分の bestmove を受けた時刻までを消費とする。
  先読みが外れたときの stop の待ちも自分の消費に入る (本番と同じ)。--scale 1 のときは消費を秒へ切り捨てる (CSA のサーバと同じ)。
- 反則・時間切れ・投了・宣言・千日手・512 手の裁定は experiments/clock/clock_match.py (Task 180) の Rules と同じ。
- エンジンの異常 (起動しない, 途中で落ちる) の局は INVALID で, 強さの集計に入れない。指し直さない。
- 途中で止めたら, 同じコマンドでもう一度流すと, 終わっていない局だけを指す (終わった局の記録は読むだけ)。
  <出力先>/STOP を置くと, 指している局が終わったところで止まる。

依存: 標準ライブラリと cshogi。対局中の info の行はログに残さない (最後の評価値だけを局の記録に入れる)。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import re
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiments/clock"))
# Xeon には venv がない: cshogi の置き場は起動役が PYTHONPATH で渡す
import cshogi                                   # noqa: E402
import clock_match as CM                        # noqa: E402  (Task 180: Engine, Rules, debit)

PROXY = REPO / "experiments/clock/usi_opening_slowmover_proxy.py"
GEN_CONFIG = REPO / "tools" / "denryusen" / "gen_config.py"      # 本番の設定の作り手 (公開していない)。自己テストの照らしだけが読み, 無ければその照らしを飛ばす
# 事前登録 (reports/task300_book_match.md §2〜§4) の値。--stage A / B のときは, 引数がこれと同じでなければ始めない
OPENINGS_SHA = "a1f32ea83cbc92fdffd5698880116f7cdc3b0f7171bf7301d025235d84b0d3e0"    # 出だしの一覧: Task 288 と同じ (floodgate の強い対局の最初の 4 手, 195 手順, 5,933 局)
MIN_RATE = 3600             # 出だしの一覧: 両者のレーティングがこれ以上の対局だけを数える
# Task 317: 母艦の 2 盤。1 盤 = P コア 3 個 (HT で 6 本) と E コア 6 個 = CPU 12 個。2 本のエンジンが同じ 12 個を使う (2 つの欄に同じ範囲)。
# 範囲はカーネルの Cpus_allowed_list と同じ書き方 (局の終わりの置き場所の点検が文字列で比べる)。0〜3 は対局に使わない
SLOTS10 = [["4-9,16-21", "4-9,16-21"], ["10-15,22-27", "10-15,22-27"]]     # 名前は元のまま (登録の盤)
THREADS = 12               # Task 317: 1 本のエンジンのスレッド数 (盤の CPU の数)
PONDER = False             # Task 317: ポンダーなし (同じ盤の 2 本が同じ CPU を使うので, 相手の手番に読ませない)
COMMON = {"arm_opening": 100, "arm_plies": 40, "opening_plies": 4, "max_plies": 512, "max_invalid": 20}
REGISTERED = {
    "A": dict(COMMON, pairs=400, hash_mb=2048, threads=12),         # 時計の倍率 (scale) と種 (seed) は腕ごと (ARMS)。Task 317: 400 組 800 局, 置換表 2,048 MB
}
NPS_FLOOR = {"f_hp512": 4_000_000, "f_sf1536": 2_500_000}   # Task 317: 試しの読む速さの線 (1 局の 1 本の手ごとの nps の中央値)。本文 §3.6
# 事前登録 reports/task312_equal_time_home.md §2 の腕。engine = 基準のエンジン, eval = 基準の評価関数 (DK), book = 腕のエンジン, arm_eval = 腕の評価関数
_E = {  # エンジン (820940e + 書き換え A〜E, AVX2, PGO なし, Linux。~/binbo-shogi-data/work/net_shape/build/)
    "abcde512": "4ef8d1f7e001b0dc20449f808ad53686902d7d16bf722df1251cb9a735429e94",      # abcde-halfkp_512x2_8_96-linux-avx2
    "abcde1024": "e4e1e5691e868163da8142548b3ab784424a2d1509e5dbcd725612afeda884c2",     # abcde-halfkp_1024x2_8_96-linux-avx2
    "hm_hp512": "b9c56b90576dcbf6e22f7568f877747496f3b55267a990c8cf848d97d7f26e31",      # abcdehm-halfkp_512x2_8_96-linux-avx2
    "hm_hm512": "b1fcc9ea3517ef2a368d240391f075788b01fd55f4e16de741dded7a1ab0c8cd",      # abcdehm-halfkahm2_512x2_8_96-linux-avx2
    "hm_sf1536": "1b0670fe967ae2a34b41d4c60f40e06e696b95f0a72e40b04eaa5908eda9c3d4",     # abcdehm-SFNN_halfkahm2_1536_15_32_k3k3-linux-avx2 (12/2 夜: D を移した版 a5dc389e… より速いので, §2.4 の決まりでこちら)
    # §2.5 (12/3): X と H は両側とも一番速い版 (reports/engine_speed_1536.md §5: 820940e + combined-ABCDE-hm2-dx-speed.diff,
    # AVX-VNNI, LTO, PGO, 網は共有メモリ。experiments/engine_speed/build_fast.sh)。W は済んだので A〜E の AVX2 のまま
    "f_hp512": "c4a93c90439ad70dbcbba29d8b2b62e1b8204d13bfce6a2c4b91817074f49355",      # speed-halfkp512-vnni-pgo (速さの実験で作った, PGO の網 DK1)
    "f_sf1536": "ed4129bfc9106bbb4733fcba77388decddbaf2ffc117a9eddc7ff4bde4da9919",     # speed-sfnn1536-vnni-pgo (同, PGO の網 X1)
    "f_hm512": "7ba38bfa25e09033486f991d616da111c8d59eb1db8c77d070ab152af0d488ae",      # speed-halfkahm2-512-vnni-pgo (12/3 に同じ作り方で作った, PGO の網 H1)
}
_N = {  # 評価関数 (nn.bin)
    "DK1": "190164645cf2c5282b96ca959e20c5f7f4b8a7cdb8d5fa9edb3a708073f9a17c",   # task295_fin_dl15b-k175-e3-s1
    "DK2": "42d3b7eb15b5446e6a7f65b46ade9b6395ef580c3499cc935e5eb9601ffd022a",   # task295_fin_dl15b-k175-e3-s2
    "W1": "a579fc8b330103589fd7d1af2828f90731d0743652b11706b7641172d0b45a03",    # task305_fin_dl15b-k175-w1024-e3-s1
    "W2": "3c416681c7e1b04bbc9d58c0d6b00b517f412682cfcbacd961f10a0a8b59cec0",    # task305_fin_dl15b-k175-w1024-e3-s2
    "H1": "2fdbfceff8075e60ffd2b5da6b9f35be0cfa8709ccb7e47ba74101b7a02b35fd",    # task305_fin_dl15b-k175-hm512-e3-s1
    "H2": "ebe3007390d8b7fb3f1bae3d2b211551d2a514ddc1d395677bf80bdd9fb64caa",    # task305_fin_dl15b-k175-hm512-e3-s2
    "X1": "c474a581cddb8168d08797311eeb82c7979a9d038dfb57b4480aee217d892496",    # task309_fin_dl15b-k175-sfnn1536-e3-s1 (12/2 追記)
    "X2": "27671e50ec988990aae80452ac02cc993080dbec833728fc3597c265f7043987",    # task309_fin_dl15b-k175-sfnn1536-e3-s2 (12/2 追記)
    "ADOPT": "1b1a8aff156019d451e76f9adba44e24ffdadf4d7b10b21194f6d358f0082b9d",  # Task 313: 今の採用 task299_fin_dl15b-k175-x8-e8-fx (並べ替える前の写し。12/4 §3.2 の変更: 腕と同じく並べ替えなし, 統計 k1 高 1)
    "T313": "254002ad0eddb6fd663b8fd283da9b0f37b15d9c856d15ff4150bba44d2f37cf",   # Task 313: task313_fin_dk15b-full-sfnn1536-e8 (exports.json)
    # Task 317: 両側とも並べ替えた写し (値は元と同じ。reports/nps_perm.md §9・§10)。元の 2 本 (上) は門の照らしにだけ使う
    "ADOPTP": "e29017fee5e79a196ec990183bc06abe3e7027bbc0b45b09d46b57cd5f47a995",  # task299_fin_dl15b-k175-x8-e8-fx-ftperm (本番の既定の網)
    "T313P": "bc908cd3d31d3e2934df9733edf3d9afaec19b072f4662fbb4d35603d17022fe",   # task313_fin_dk15b-full-sfnn1536-e8-ftperm
}
SCALES = {"S": 0.1, "L": 0.2}      # S = 30 秒 + 1 秒, L = 60 秒 + 2 秒
ARMS = {}
for _shape, (_be, _ae) in {"W": ("abcde512", "abcde1024"), "H": ("f_hp512", "f_hm512"), "X": ("f_hp512", "f_sf1536")}.items():
    for _sd in (1, 2):
        for _k, (_tc, _sc) in enumerate(SCALES.items()):
            ARMS[f"{_shape}{_sd}{_tc}"] = dict(
                scale=_sc, seed=2031200000 + 100000 * ("WHX".index(_shape)) + 10000 * _sd + 1000 * _k,
                engine_sha=_E[_be], eval_sha=_N[f"DK{_sd}"], book_sha=_E[_ae], arm_eval_sha=_N[f"{_shape}{_sd}"])
# 幅 1536 (Task 309) の腕 X は, Task 309 の判定 (12/2 14:19) のあとで §2.3 の手順で足した (X1S, X1L, X2S, X2L)
# Task 313 §3.2: 登録の腕は C の 1 本だけ (Task 312 の腕は登録しない)。種は Task 312 の式の続き (形の番号 3: 2031500000, 試しは + 950)
ARMS = {"C": dict(scale=SCALES["L"], seed=2031500000, engine_sha=_E["f_hp512"], eval_sha=_N["ADOPT"], book_sha=_E["f_sf1536"],
                  arm_eval_sha=_N["T313"])}
ARMS_313 = ARMS              # Task 317: 元の確かめ (selftest_inherited) だけが使う
# Task 317: 登録の腕は M の 1 本だけ (時計 S = 30 秒 + 1 秒, 種 2031700000, 試しは + 950)
ARMS = {"M": dict(scale=SCALES["S"], seed=2031700000, engine_sha=_E["f_hp512"], eval_sha=_N["ADOPTP"], book_sha=_E["f_sf1536"],
                  arm_eval_sha=_N["T313P"])}
RATIO_AT = 40               # 序盤の消費の比 (腕 ÷ 基準。記述だけで, 止める条件には使わない) を途中で出すのは, 使える局がこの数になってから
BOOK_INFO = re.compile(r"info depth 0 multipv 1 score .* nodes 0 nps 0 ")     # 定跡の手を返すときの, bestmove の直前の info の形


def is_book_reply(last_info, answer):
    """エンジンが定跡の手を返したか。last_info = bestmove の直前の info の行 (0 か 1 個), answer = bestmove の行。
    宣言勝ち (bestmove win)・投了 (bestmove resign) のときもエンジンは探索を省いて同じ形の info を出すので, 数えない。"""
    tok = answer.split()
    return bool(last_info and BOOK_INFO.match(last_info[0])) and len(tok) > 1 and tok[1] not in ("win", "resign")
TIMEOUT_RATE, TIMEOUT_FROM = 1.0, 40     # Task 313 §3.2: 上限 1.0 (時間切れの割合では止まらない。元は 0.02)


def pin_moved(r):
    """有効な局で, 局の終わりのエンジンの CPU か nice が, 枠の CPU 1 個・nice 0 と違っていたか。"""
    return r["result"] != "INVALID" and any(
        w is not None and (p is None or p != [w, 0])
        for p, w in zip(r.get("pin") or [None, None], r.get("pin_want") or [None, None]))


def usable(r):
    """集計に使える局: 有効で, エンジンの置き場所が変わっていない。使えない局のある組は, 組ごと除く。"""
    return r["result"] != "INVALID" and not pin_moved(r)


def opening_charged(r, side, arm_plies):
    """1 局の片側 (0 = 先手, 1 = 後手) が, arm_plies 手目までに時計から引かれた時間の合計 (ms)。"""
    first = r["opening_plies"] + 1 + ((side - r["opening_plies"]) % 2)
    spent = r.get("charged_ms") or r["used_ms"]
    return sum(u for i, u in enumerate(spent[side]) if first + 2 * i <= arm_plies)


def pair_ok_rows(rows):
    """使えない局 (INVALID, 置き場所が変わった局) を 1 つでも含む組の局を除いた残り。相方がまだ指されていない組の局は残る。
    全部終わったあとは「2 局とも使える組の局」と同じ。段 A の得点・終わりの比・段 B の中央値は, みなこの局で数える。"""
    bad = {r["pair"] for r in rows if not usable(r)}
    return [r for r in rows if r["pair"] not in bad]


def opening_ratio(rows, arm_plies):
    """(序盤の消費の比 = 腕の中央値 ÷ 基準の中央値 (丸めない), {腕の中央値, 基準の中央値})。数えられなければ比は None。"""
    import statistics
    arm, base = [], []
    for r in rows:
        for side in (0, 1):
            (arm if (side == 0) == r["arm_black"] else base).append(opening_charged(r, side, arm_plies))
    ms = {"arm": statistics.median(arm) if arm else None, "base": statistics.median(base) if base else None}
    return (ms["arm"] / ms["base"] if rows and ms["base"] else None), ms


def had_foul(r):
    """非合法手か不正な宣言があった局か。同じ局でエンジンの異常も起きて INVALID になっていても, foul の欄で分かる。"""
    return bool(r.get("foul")) or r["reason"] in ("illegal_move", "invalid_declaration")


def blind_state(rows, arm_plies):
    """勝敗を見ない点検の数 (事前登録 §6)。実行役が 1 局ごとに数え, 集計の health も同じ関数を使う。
    記録だけから数え直せる (途中で止まっても, 続きから流したときに同じ値になる):
    - ratio = 使えない局を含む組を除いた局での, 序盤の消費の比。
    - ratio_at_40 = 終わった順 (記録の seq) で最初の 40 個の使える局での比 (40 個そろうまでは None。そろったあとは変わらない)。"""
    use = [r for r in rows if usable(r)]
    ratio, ms = opening_ratio(pair_ok_rows(rows), arm_plies)
    first = sorted(use, key=lambda r: r.get("seq") or 10 ** 9)[:RATIO_AT]
    return {"done": len(rows), "usable": len(use), "in_ok_pairs": len(pair_ok_rows(rows)),
            "invalid": sum(r["result"] == "INVALID" for r in rows),
            "pin_moved": sum(pin_moved(r) for r in rows), "timeouts": sum(r["reason"] == "time_forfeit" for r in rows),
            "fouls": sum(had_foul(r) for r in rows), "opening_ms": ms, "ratio": ratio,
            "ratio_at_40": opening_ratio(first, arm_plies)[0] if len(first) == RATIO_AT else None,
            # 最初の 40 個のうち最後の局の番号。これより前の番号の局がまだ記録待ち (片付け中) なら, 40 個はまだ確定していない
            "seq_at_40": (first[-1].get("seq") if len(first) == RATIO_AT else None)}


def parse_ack(kv):
    """--ack-pause の 1 項目 "excluded=<局数>" / "timeouts=<割合>" を (名前, 値) に。値は, 局数なら 0 以上の整数,
    割合なら 0 より大きく 1 以下の小数 (3% は 0.03)。それ以外は ValueError。"""
    k, _, v = kv.partition("=")
    if k == "excluded" and re.fullmatch(r"\d{1,6}", v):
        return k, int(v)
    if k == "timeouts" and re.fullmatch(r"(0(\.\d+)?|1(\.0+)?)", v) and 0 < float(v) <= 1:
        return k, float(v)
    raise ValueError(f"--ack-pause は excluded=<0 以上の整数> か timeouts=<0 より大きく 1 以下の割合>: {kv!r}")


def pause_limits(max_excluded, acks=None):
    """「止まって調べる」旗の上限。調べたあとで続けると決めたときだけ, 確かめた旗の上限を acks (出力先の acks.json) で上げられる。
    acks の値がおかしければ ValueError (おかしな上限で旗を外さない)。"""
    acks = acks or {}
    ex, tr = acks.get("excluded", 0), acks.get("timeouts", 0)
    if not (isinstance(ex, int) and not isinstance(ex, bool) and 0 <= ex <= 999999):
        raise ValueError(f"acks.json の excluded がおかしい: {ex!r}")
    if not (isinstance(tr, (int, float)) and not isinstance(tr, bool) and 0 <= tr <= 1):
        raise ValueError(f"acks.json の timeouts がおかしい: {tr!r}")
    return {"excluded": max(max_excluded, ex), "timeouts": max(TIMEOUT_RATE, float(tr))}


def check_ack(k, v, state, lim, total):
    """--ack-pause の 1 項目を受け付けてよいか (だめなら ValueError)。上限を上げられるのは, その旗がいま (記録の上で, 今の上限で)
    立っているときだけ。立っていない旗を先回りして外すことはできない。"""
    if k == "excluded":
        n_ex = state["invalid"] + state["pin_moved"]
        if not n_ex > lim["excluded"]:
            raise ValueError(f"除いた局の旗は立っていない ({n_ex} 局, 上限 {lim['excluded']})。excluded は上げられない")
        if not n_ex <= v <= total:
            raise ValueError(f"excluded={v} は, 今の除いた局の数 {n_ex} 以上, 全部の局数 {total} 以下で")
    else:
        rate = state["timeouts"] / state["done"] if state["done"] else 0.0
        if not (state["done"] >= TIMEOUT_FROM and rate > lim["timeouts"]):
            raise ValueError(f"時間切れの旗は立っていない ({state['timeouts']}/{state['done']}, 上限 {lim['timeouts']})。timeouts は上げられない")
        if not rate <= v:
            raise ValueError(f"timeouts={v} は, 今の割合 {rate:.4f} 以上で")


def margin(rows, marker=None, scale=0.2):
    """時計の余裕の点検 (全部の枠の試し用, 勝敗を出さない): 指した直後の残り (ms) の, 全部の手での最小と, 小さい方の分布。
    合格 (ok) は全部を満たすとき: 決めた枠 (既定は登録の 13 枠) のそれぞれがちょうど 1 局を指し終えた /
    全部の局が同時に対局していた時間 (エンジンの起動と片付けを含まない) が 120 秒以上 /
    異常・時間切れ・反則・エンジンの CPU か nice の変化がどれも 0 / 残りの最小 >= 112 ms
    (段 A の時計では, エンジンは残りを NetworkDelay2 = 224 ms までしか使わないので, 最小はその少し上になるはず)。"""
    import statistics

    def stats(rs):
        rem = sorted(x for r in rs for side in (0, 1) for x in r["remain_ms"][side])
        if not rem:
            return None
        return {"moves": len(rem), "min_ms": rem[0], "p0.1_ms": rem[int(0.001 * len(rem))], "p1_ms": rem[int(0.01 * len(rem))],
                "below_112ms": sum(x < 112 for x in rem), "below_224ms": sum(x < 224 for x in rem)}
    use = [r for r in rows if r["result"] != "INVALID"]
    slots = sorted(list(r["slot"]) for r in rows)
    timed = (bool(rows) and all(r.get("play_start") is not None and r.get("play_end") is not None for r in rows)
             and len({r.get("run_id") for r in rows}) == 1 and rows[0].get("run_id") is not None)      # 同じプロセスの単調時計だけ比べる
    overlap = min(r["play_end"] for r in rows) - max(r["play_start"] for r in rows) if timed else 0.0
    out = {"games": len(rows), "invalid": len(rows) - len(use), "time_forfeits": sum(r["reason"] == "time_forfeit" for r in rows),
           "fouls": sum(had_foul(r) for r in rows), "pin_moved_games": sum(pin_moved(r) for r in rows),
           "slots_used": slots, "all_playing_together_s": round(overlap, 1), "all": stats(use),
           # Task 317: 盤ごと (元の P コアの枠 / E コアの枠の欄は, 盤が P と E を半分ずつ持つので外した)
           "by_board": {s_[0]: stats([r for r in use if r["slot"][0] == s_[0]]) for s_ in SLOTS10},
           "wall_s_mean": round(statistics.mean([r["wall_s"] for r in use]), 1) if use else None}
    # Task 317: 読む速さの点検 (勝敗を出さない)。有効な局のそれぞれの側で, 手ごとの nps の中央値がエンジンごとの線 (NPS_FLOOR) 以上か。
    # Threads が効いていない・置き場所の誤り (1 盤に 1 個の CPU など) を見る線で, 普通のぶれでは外れない高さ (本文 §3.6)
    out["nps_median"] = [{"game_id": r.get("game_id"), "engine": [engine_of(r, 0), engine_of(r, 1)],
                          "nps": [side_nps(r, 0), side_nps(r, 1)]} for r in use]
    nps_ok = NPS_FLOOR is None or bool(use) and all(x["nps"][k] is not None and x["nps"][k] >= NPS_FLOOR[x["engine"][k]]
                               for x in out["nps_median"] for k in (0, 1))
    a = stats([r for r in use if r["reason"] != "time_forfeit"])   # Task 313 (Codex k2 中): 時間切れの局は残りの最小に入れない
    out["checks"] = {"each_slot_played_one_game": slots == sorted(SLOTS10),  # 合格の基準はいつも登録の枠 (Task 317: 盤の名前は文字列なので並べて比べる)
                     "played_together_120s": overlap >= 120 * scale / 0.2,       # Task 312: 線は時計の倍率に比例 (S は 60 秒)
                     # Task 313 §3.2 (統計 k1 中 1): 時間切れは障害でないので, 試しの合格の条件から外す (名前は元のまま)
                     "no_invalid_timeout_foul_pin": out["invalid"] == out["fouls"] == out["pin_moved_games"] == 0,
                     # Task 313 (Codex k3 中): 時間切れでない局が 0 なら, 残りの最小は測れないので条件にしない
                     "min_remain_at_least_112ms": (a is None and bool(use)) or (bool(a) and a["min_ms"] >= 112 * scale / 0.2),     # Task 312: 線は時計の倍率に比例 (0.1 なら 56 ms)
                     "no_invalid_run_marker": not marker,          # marker = invalid_marker(出力先)
                     # Task 313 (統計 k3 中): 時間切れは 1 局では落とさないが, 10 局のうち 3 局以上 (3 割以上) なら時計の余裕の障害として落とす
                     # (どちらの側かは数えない)
                     "timeouts_below_30pct": out["time_forfeits"] < 0.3 * max(1, len(rows)),
                     "nps_at_least_floor": nps_ok}                 # Task 317: 読む速さの線
    out["ok"] = all(out["checks"].values())
    return out


LOAD_KEYS = ("engine_sha256", "eval_sha256", "options", "arm_options", "book_sha256", "arm_eval_sha256", "openings_sha256", "clock_ms",
             "script_sha256", "slots")
# 全部の枠の試しの登録の形 (起動役の loadtest): 段 A と同じ時計・置換表・腕。種は段 A と別
LOADTEST = dict({k: v for k, v in COMMON.items() if k != "max_invalid"}, pairs=2, hash_mb=2048, threads=12,      # Task 317: 2 盤 × 1 局, 置換表と Threads は段 A と同じ
                stage="test", one_game_per_slot=True, opponent=None, opponent_engine=None,
                opponent_eval_dir=None, allow_any_cpu=False)


def loadtest_seed(arm):
    """全部の枠の試しの種: 段 A の種 + 950 (段 A と別の出だし)。"""
    return arm["seed"] + 950


def unclean(out):
    """後片付けなしで終わった印 (RUNNING) が残っているか。残っている出力先は, 関門も判定も通さない。"""
    return (Path(out) / "RUNNING").exists()


def check_loadtest(lt_dir, meta):
    """段 A を初めて始めてよいか: 全部の枠の試しが, 今と同じ条件 (エンジン・評価関数・設定・時計・枠・道具のコード) で流されて, 合格しているか。
    だめな理由の一覧を返す (空ならよい)。"""
    d = Path(lt_dir)
    try:
        run_ = json.loads((d / "run.json").read_text())
        rows = list(load_rows(d).values())
    except (OSError, ValueError) as exc:
        return [f"全部の枠の試しの記録が読めない ({type(exc).__name__})"]
    bad = [f"全部の枠の試しと {k} が違う" for k in LOAD_KEYS if run_.get(k) != meta.get(k)]
    args = run_.get("args", {})
    arm = ARMS.get(meta.get("args", {}).get("arm_id"))
    if arm is None:
        return ["腕 (--arm-id) が登録の腕でない"]
    want_lt = dict(LOADTEST, arm_id=meta["args"]["arm_id"], scale=arm["scale"], seed=loadtest_seed(arm))   # Task 312: 腕ごとの試し
    bad += [f"全部の枠の試しの {k} が登録と違う: {args.get(k)!r} (登録 {v!r})" for k, v in want_lt.items() if args.get(k) != v]
    try:
        plan = json.loads((d / "plan.json").read_text())
    except (OSError, ValueError):
        plan = None
    want_plan = schedule(LOADTEST["pairs"], want_lt["seed"], LOADTEST["opening_plies"])
    if plan != want_plan:
        bad.append("全部の枠の試しの序盤の割り当てが登録と違う")
    # 指した局が, 登録の割り当ての「各組の 1 局目」そのものか (局の名前, 序盤, 腕の先後, 腕の CPU)
    first = {games[0]["game_id"]: games[0] for games in want_plan}
    got = {r.get("game_id"): r for r in rows}
    if set(got) != set(first) or len(rows) != len(first):
        bad.append("全部の枠の試しの局が, 登録の各組の 1 局目と違う")
    else:
        for gid, g in first.items():
            r = got[gid]
            if (r.get("opening") != " ".join(g["opening"]) or r.get("arm_black") != g["arm_black"]
                    or r.get("arm_cpu") != (r.get("slot") or [None, None])[g["arm_cpu"]]):
                bad.append(f"全部の枠の試しの局 {gid} の序盤・先後・CPU が登録と違う")
                break
    if unclean(d):
        bad.append("全部の枠の試しの出力先に, 後片付けなしで終わった印 (RUNNING) が残っている")
    m = margin(rows, invalid_marker(d), arm["scale"])
    if not m["ok"]:
        bad.append("全部の枠の試しが不合格: " + ", ".join(k for k, v in m["checks"].items() if not v))
    return bad


def blind_flags(state, stage, lim, final=False, at40_settled=True):
    """止める条件 (事前登録 §6)。(全部を無効にする旗, 止まって調べる旗) を返す。lim = pause_limits(...)。
    全部を無効: 反則が 1 局でもある。(Task 284 の「腕の序盤の消費が基準の 85% を超えたら無効」は外した: 時間が浮かなかった場合も
      答えの一部。比は記述として出すだけ。stage・final・at40_settled の引数は, 呼ぶ側の形を変えないために残してある。)
    止まって調べる: 除いた局 (INVALID と, 置き場所が変わった局) が上限を超えた / 時間切れの割合が上限を超えた (40 局から)。"""
    invalid_run, pause = [], []
    if state["fouls"]:
        invalid_run.append("反則 (非合法手か不正な宣言) があった")
    if state["invalid"] + state["pin_moved"] > lim["excluded"]:
        pause.append(f"除いた局 (INVALID {state['invalid']}, 置き場所が変わった局 {state['pin_moved']}) が {lim['excluded']} を超えた")
    if state["done"] >= TIMEOUT_FROM and state["timeouts"] / state["done"] > lim["timeouts"]:
        pause.append(f"時間切れ {state['timeouts']}/{state['done']} が {lim['timeouts']:.0%} を超えた")
    return invalid_run, pause


def record_foul(out, game_id, stamp, what, moves):
    """反則 (非合法手か不正な宣言) を見つけた時点で, 証拠を fouls/ に書く。fouls/ に何か 1 つでもあること (書きかけの一時ファイルでも)
    が「この出力先は全部無効」の根拠で, 続き・health・判定・関門はみな invalid_marker で同じものを読む。
    書けなかったら印 INVALID_RUN を書く。それも書けなかったら, ログに T317_FOUL_NOT_SAVED を出す (出力先を確かめるまで続きを流さない)。
    例外は出さない (反則が, 書き込みの失敗のせいで「エンジンの異常」に化けないように)。書けたら True。"""
    text = json.dumps({"game_id": game_id, "time": time.strftime("%F %T"), "what": what, "moves": " ".join(moves)}, ensure_ascii=False)
    try:
        d = Path(out) / "fouls"
        d.mkdir(exist_ok=True)
        write_atomic(d / f"{game_id}_{stamp}.json", text + "\n")
        return True
    except OSError as exc:
        err = f"{type(exc).__name__}: {exc}"
    try:
        with open(Path(out) / "INVALID_RUN", "a") as f:
            f.write(time.strftime("%F %T ") + "反則 (非合法手か不正な宣言) があった。証拠は書けなかった: " + text + "\n")
        return True
    except OSError:
        print(f"T317_FOUL_NOT_SAVED {time.strftime('%F %T')} {err} {text}", flush=True)
        return False


def invalid_marker(out):
    """この出力先が「全部無効」と決まっていれば, その理由の文。決まっていなければ None。
    根拠は 2 つ: 反則の証拠 (fouls/ に何かある。書きかけでも) と, 印 INVALID_RUN (腕が効いていない, 証拠が書けなかった反則)。
    印や証拠の置き場所が読めないときも, 無効として扱う (読めないことを「印がない」と取り違えない)。"""
    out = Path(out)
    try:
        if (out / "fouls").exists():
            n = len(list((out / "fouls").iterdir())) if (out / "fouls").is_dir() else 1
            if n:
                return f"反則 (非合法手か不正な宣言) があった (証拠は fouls/ に {n} 個)"
        if (out / "INVALID_RUN").exists():
            return (out / "INVALID_RUN").read_text().strip() or "INVALID_RUN"
    except (OSError, UnicodeError) as exc:
        return f"無効の印か反則の証拠が読めない ({type(exc).__name__})"
    return None


def read_acks(out):
    p = Path(out) / "acks.json"
    return json.loads(p.read_text()) if p.exists() else {}


def check_registered(stage, args, slots, engine_sha, eval_sha, book_sha, openings_sha, arm_eval_sha=None):
    """段 A の引数が事前登録の値と同じか。違いの一覧を返す (空なら同じ)。Task 312: 腕ごとの値は ARMS[args["arm_id"]]。"""
    bad = [f"{k}: {args.get(k)!r} (登録 {v!r})" for k, v in REGISTERED[stage].items() if args.get(k) != v]
    arm = ARMS.get(args.get("arm_id"))
    if arm is None:
        return bad + [f"腕 {args.get('arm_id')!r} が登録の腕でない"]
    bad += [f"{k}: {args.get(k)!r} (登録 {arm[k]!r})" for k in ("scale", "seed") if args.get(k) != arm[k]]
    if [list(s_) for s_ in slots] != SLOTS10:
        bad.append("枠が登録の 10 枠と違う")
    if engine_sha != arm["engine_sha"]:
        bad.append("基準のエンジンの sha256 が登録と違う")
    if eval_sha != arm["eval_sha"]:
        bad.append("基準の評価関数の sha256 が登録と違う")
    if book_sha != arm["book_sha"]:
        bad.append("腕のエンジンの sha256 が登録と違う")
    if arm_eval_sha != arm["arm_eval_sha"]:
        bad.append("腕の評価関数の sha256 が登録と違う")
    if openings_sha != OPENINGS_SHA:
        bad.append("出だしの一覧の sha256 が登録と違う")
    return bad


COND_KEYS = ("engine_sha256", "eval_sha256", "options", "arm_options", "book_sha256", "arm_eval_sha256", "openings_sha256", "clock_ms",
             "script_sha256", "plan_sha256", "slots")
COND_ARGS = ("stage", "arm_id", "pairs", "seed", "scale", "hash_mb", "arm_opening", "arm_plies", "opening_plies", "max_plies", "threads")


def run_condition_sha(run_):
    """run.json のうち, 対局の条件を決める欄のハッシュ。判定 (verdict.json) に入れて, 「どの条件の実行の判定か」を結び付ける。"""
    cond = {k: run_.get(k) for k in COND_KEYS}
    cond["args"] = {k: run_.get("args", {}).get(k) for k in COND_ARGS}
    return hashlib.sha256(json.dumps(cond, sort_keys=True).encode()).hexdigest()


BASE_MS, INC_MS = 300_000, 10_000               # floodgate: 300 秒 + 1 手 10 秒
STOP = threading.Event()
LOG_FAIL = []          # USI のログが書けなかった記録。1 つでもあれば全体を止め, その局は記録せず, 枠の FATAL にする
RUN_ID = f"{os.getpid()}-{time.time():.3f}"       # この実行役のプロセスの名前 (局の記録に入れる)


CHILDREN = []          # この実行役が起こしたプロセス (taskset → 中継 → エンジン。1 本ごとに 1 つのプロセスグループ)
CHILD_LOCK = threading.Lock()


def kill_group(p, sig):
    """自分が起こしたプロセスグループ (中継とエンジン) にだけシグナルを送る。"""
    try:
        os.killpg(p.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def kill_children():
    """自分が起こしたプロセスだけを止める (グループごと: 中継とその子のエンジン)。"""
    with CHILD_LOCK:
        procs = list(CHILDREN)
    for p in procs:
        kill_group(p, signal.SIGTERM)
    end = time.monotonic() + 3
    while time.monotonic() < end and any(p.poll() is None for p in procs):
        time.sleep(0.1)
    for p in procs:
        kill_group(p, signal.SIGKILL)          # 中継が先に終わってエンジンだけ残っていても, グループごと止める


class Engine(CM.Engine):
    """Task 180 の Engine の send / wait を使う。起こし方と片付けはこの task のもの:
    起こした直後に止める対象として覚える (起動のやりとりの途中でも止められる), 中継とエンジンを 1 つのプロセスグループにして
    片付けはグループごと, info と position の行をログへ書かない。"""

    def __init__(self, spec, log_path):
        self.q = queue.Queue()
        try:
            self.log = open(log_path, "x", buffering=1)
        except OSError as exc:
            LOG_FAIL.append(f"{type(exc).__name__}: {exc}")
            STOP.set()
            raise CM.EngineError("usi log not writable")
        self.lock = threading.Lock()
        self.p = subprocess.Popen(spec["argv"], cwd=spec.get("cwd"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, text=True, bufsize=1, start_new_session=True,
                                  env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        with CHILD_LOCK:
            CHILDREN.append(self.p)

        def reader():
            for raw in self.p.stdout:
                stamp = time.monotonic_ns()
                line = raw.rstrip()
                self.q.put((stamp, line))          # 先に待っている側へ渡す (ログへの書き込みで遅らせない)
                self.record("<", line, stamp)
            self.q.put((time.monotonic_ns(), None))
        self.reader = threading.Thread(target=reader, daemon=True)
        self.reader.start()
        try:
            if STOP.is_set():
                raise CM.EngineError("stopping")
            self.send("usi")
            offered = {}
            for line in self.wait("usiok", 60)[2]:
                m = re.match(r"option name (.*?) type (\w+)(.*)", line)
                if m:
                    offered[m[1]] = (m[2], m[3])
            for name, value in spec.get("options", {}).items():
                if name not in offered:
                    raise CM.EngineError("unknown option: " + name)
                kind, tail = offered[name]
                if kind == "spin":
                    bounds = re.search(r"min (-?\d+) max (-?\d+)", tail)
                    if bounds and not int(bounds[1]) <= int(value) <= int(bounds[2]):
                        raise CM.EngineError("option out of range: " + name)
                if kind == "check" and str(value).lower() not in ("true", "false"):
                    raise CM.EngineError("bad check option: " + name)
                self.send(f"setoption name {name} value {value}")
            self.send("isready")
            self.wait("readyok", 120)
            self.send("usinewgame")
        except BaseException:
            self.close()
            raise

    def wait(self, prefix, timeout, start=None, grace=1.0):
        """prefix で始まる行を, start から timeout 秒の締め切りまで待つ。(受けた時刻, 行, それまでの行) を返す。
        締め切りの判定は, 行を受けた時刻 (読み手のスレッドが付けた時刻) でする: 締め切りまでに受けた行は, この関数に届くのが
        少し遅れても採る。締め切りのあとに受けた行は採らない。
        エンジンが終わっていたら EngineError (締め切りを過ぎてから分かった場合も: 落ちた局を時間切れと取り違えない)。
        締め切りを過ぎたら, grace 秒だけ, 遅れて届く行と「終わった」の知らせを待ってから TimeoutError。"""
        start = start or time.monotonic_ns()
        deadline = start + int(timeout * 1e9)
        end = deadline + int(grace * 1e9)
        lines = []
        while True:
            now = time.monotonic_ns()
            limit = deadline if now < deadline else end
            try:
                stamp, line = self.q.get(timeout=max(0, (limit - now) / 1e9))
            except queue.Empty:
                if time.monotonic_ns() >= end:
                    break
                continue
            if line is None:
                raise CM.EngineError("engine exited")
            if stamp <= deadline:
                if line.startswith(prefix):
                    return stamp, line, lines
                lines.append(line)
            # 締め切りのあとに受けた行は採らない (捨てて読み続ける)
            if time.monotonic_ns() >= end:
                break
        # 時間切れと決める前に, もう届いている行を全部見る: 「終わった」があれば異常, 締め切りまでに受けた着手があれば採る
        while True:
            try:
                stamp, line = self.q.get_nowait()
            except queue.Empty:
                break
            if line is None:
                raise CM.EngineError("engine exited")
            if stamp <= deadline and line.startswith(prefix):
                return stamp, line, lines
        if self.p.poll() is not None:
            raise CM.EngineError("engine exited")
        raise TimeoutError(prefix)

    def gone(self):
        """エンジン (中継ごと) がもう終わっているか。まだ読んでいない行の中に「終わった」の知らせがあるかも見る
        (行は捨てる: 局が終わったあとにだけ呼ぶ)。"""
        if self.p.poll() is not None:
            return True
        while True:
            try:
                _, line = self.q.get_nowait()
            except queue.Empty:
                return False
            if line is None:
                return True

    def record(self, direction, line, stamp=None):
        if direction == "<" and line.startswith("info ") and not line.startswith("info string"):
            return
        if direction == ">" and line.startswith("position "):
            return                      # 手の列は局の記録にある。ログが手数の 2 乗で太るのを避ける
        try:
            super().record(direction, line, stamp)
        except (OSError, ValueError) as exc:
            # ログが書けない (ディスクがいっぱいなど): 例外は出さず (受信を止めない, 子を止める処理を妨げない),
            # 全体を止める合図を出して覚えておく。枠はこの局を記録せずに FATAL で終わる
            LOG_FAIL.append(f"{type(exc).__name__}: {exc}")
            STOP.set()

    def close(self):
        if self.p.poll() is None:
            try:
                self.send("quit")
                self.p.wait(timeout=2)
            except (subprocess.TimeoutExpired, CM.EngineError):
                pass
        kill_group(self.p, signal.SIGKILL)     # quit で終わっていれば誰もいない。残っていれば中継もエンジンも止める
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self.reader.join(timeout=2)
        for stream in (self.p.stdout, self.p.stdin, self.log):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        with CHILD_LOCK:
            if self.p in CHILDREN:
                CHILDREN.remove(self.p)


def engine_options(scale, eval_dir, hash_mb):
    """本番 (GEN_CONFIG の ENGINE_OPTIONS) と同じ設定。時間の定数だけ --scale で縮める。"""
    return {
        "Threads": str(THREADS), "USI_Hash": str(hash_mb), "EvalDir": eval_dir,      # Task 317: Threads 12
        "USI_OwnBook": "false", "BookFile": "no_book", "EnteringKingRule": "CSARule27", "MaxMovesToDraw": "512",
        "USI_Ponder": "true" if PONDER else "false", "Stochastic_Ponder": "false",    # Task 317: ポンダーなし
        "NetworkDelay": str(round(120 * scale)), "NetworkDelay2": str(round(1120 * scale)),
        "MinimumThinkingTime": str(max(1, round(2000 * scale))),
        "RoundUpToFullSecond": "true" if scale == 1 else "false",
        "ResignValue": "99999", "FV_SCALE": "16",
    }


def book_options(book):
    """Task 301: 腕は別のエンジンで, 定跡の設定は足さない (腕の設定 = 基準の設定)。"""
    return {}


def arm_options(scale, eval_dir, hash_mb, book):
    """腕の設定 = 基準の設定 (engine_options) の USI_OwnBook と BookFile を替え, 定跡の設定を足したもの。"""
    return {**engine_options(scale, eval_dir, hash_mb), **book_options(book)}


POOL = None        # 出だしの一覧 [(USI の手の列, 局数)] (手順の文字列の順)。run は --openings のファイルから読む (load_pool)


def count_openings(csa_dir, plies, min_rate=MIN_RATE):
    """floodgate の公開の棋譜 <csa_dir>/<日付>/*.csa のうち, 両者のレーティングが min_rate 以上の対局の, 最初の plies 手の
    手順ごとの局数。棋譜は信頼しないテキストとして読むだけ (experiments/book/fg_scripts.py の read_game: 10 手に満たない対局,
    レーティングのない対局, 非合法な手のある対局は None)。({手順の文字列: 局数}, 棋譜のファイルの数, 読めた対局の数) を返す。"""
    import glob
    sys.path.insert(0, str(REPO / "experiments/book"))
    import fg_scripts
    counts, files, read = {}, 0, 0
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(str(csa_dir)), "*", "*.csa"))):
        files += 1
        g = fg_scripts.read_game(path, max(10, plies))
        if g is None:
            continue
        read += 1
        if g[0] >= min_rate and g[1] >= min_rate:
            line = " ".join(g[2][:plies])
            counts[line] = counts.get(line, 0) + 1
    return counts, files, read


def write_pool(path, csa_dir, plies):
    """棋譜を読んで出だしの一覧を作り, ファイルに書く (openings)。同じ棋譜からは同じ中身 (同じ sha256) になる。"""
    counts, files, read = count_openings(csa_dir, plies)
    write_atomic(path, json.dumps({"min_rate": MIN_RATE, "plies": plies, "csa_files": files, "games_read": read,
                                   "games": sum(counts.values()), "openings": sorted(counts.items())}, sort_keys=True) + "\n")
    return len(counts), sum(counts.values())


def load_pool(path, plies=None, want_sha=None):
    """出だしの一覧を読んで POOL に置き, ファイルの sha256 を返す。手数・ファイルの sha256 が渡された値と違うか, 一覧の手順が
    平手からの合法な手順でないか, 局数が正の整数でないか, 手順の文字列の順に並んでいなければ始めない。"""
    global POOL
    d = json.loads(Path(path).read_text())
    got = sha256(path)
    if plies is not None and d.get("plies") != plies:
        raise SystemExit(f"出だしの一覧の手数 {d.get('plies')} が --opening-plies {plies} と違う")
    if d.get("min_rate") != MIN_RATE:
        raise SystemExit("出だしの一覧のレーティングの下限が違う")
    if want_sha is not None and got != want_sha:
        raise SystemExit("出だしの一覧が, 実行のときのものと違う")
    pool = []
    for line, n in d["openings"]:
        mv = line.split()
        b = cshogi.Board()
        for m in mv:
            if m not in {cshogi.move_to_usi(x) for x in b.legal_moves}:
                raise SystemExit(f"出だしの一覧に非合法な手順がある: {line}")
            b.push_usi(m)
        if len(mv) != d["plies"] or not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
            raise SystemExit(f"出だしの一覧の行がおかしい: {line!r} {n!r}")
        pool.append((mv, n))
    if not pool or [" ".join(mv) for mv, _ in pool] != sorted({" ".join(mv) for mv, _ in pool}):
        raise SystemExit("出だしの一覧が空か, 手順の文字列の順でない (か, 同じ手順が 2 回ある)")
    POOL = pool
    return got


def make_opening(seed, plies):
    """(selftest の偽の一覧用。対局の出だしは棋譜から作った一覧から取る。)
    平手から, 合法手を一様に plies 手 (seed で決まる)。同じ局面の繰り返しは引き直しの対象。"""
    rng = random.Random(seed)
    rules = CM.Rules()
    moves = []
    for _ in range(plies):
        legal = sorted(cshogi.move_to_usi(m) for m in rules.board.legal_moves)
        move = rng.choice(legal)
        if rules.push(move) is not None:
            return None
        moves.append(move)
    if not list(rules.board.legal_moves):
        return None
    return moves


def position_key(moves):
    """出だしの手を指したあとの局面 (盤・手番・持ち駒)。集計が, 同じ出だしの組をまとめるのに使う。"""
    b = cshogi.Board()
    for m in moves:
        b.push_usi(m)
    return " ".join(b.sfen().split()[:3])


def schedule(pairs, seed, opening_plies):
    """組ごとの出だしと, 2 局の割り当て。出だしは, 出だしの一覧 (POOL) から random.Random(seed) で, 局数を重みにして,
    重複ありで組の数だけ引く (実戦の頻度どおり。同じ出だしが何組も出てよい)。"""
    if POOL is None or any(len(mv) != opening_plies for mv, _ in POOL):
        raise SystemExit("出だしの一覧を読んでいないか, 手数が違う")
    picks = random.Random(seed).choices(range(len(POOL)), weights=[n for _, n in POOL], k=pairs)
    out = []
    for j, k in enumerate(picks):
        games = []
        for g in (0, 1):
            arm_black = (g == 0) == (j % 2 == 0)          # 組の 1 局目の腕の先後を, 組ごとに入れ替える
            arm_cpu = (g + j // 2) % 2                     # 枠の 2 個の CPU のどちらを腕が使うか (先後とは別に入れ替える)
            games.append({"pair": j, "g": g, "game_id": f"p{j:05d}g{g}", "opening": list(POOL[k][0]), "opening_seed": k,      # opening_seed = 一覧での番号
                          "arm_black": arm_black, "arm_cpu": arm_cpu})
        out.append(games)
    return out


def nps_of(info):
    """Task 317: 最後の nps の入った info の nps。なければ None (定跡の手・宣言などは nps 0 を返しうる)。"""
    for line in reversed(info):
        t = line.split()
        if t[:1] == ["info"] and "nps" in t and t[1:2] != ["string"]:
            try:
                return int(t[t.index("nps") + 1])
            except (IndexError, ValueError):
                return None
    return None


def side_nps(r, side):
    """Task 317: 1 局の片側の手ごとの nps の中央値 (0 と None を除く, 決めた手の間を含む)。数えられなければ None。"""
    import statistics
    xs = [x for x in (r.get("nps") or [[], []])[side] if x]
    return statistics.median(xs) if xs else None


def engine_of(r, side):
    """Task 317: 1 局の片側のエンジンの名前 (腕 = f_sf1536, 基準 = f_hp512)。"""
    return "f_sf1536" if (side == 0) == r["arm_black"] else "f_hp512"


def score_of(info):
    """最後の info の評価値 (手番側から見た cp。詰みは ±30000)。なければ None。"""
    for line in reversed(info):
        t = line.split()
        if t[:1] == ["info"] and "score" in t and t[1:2] != ["string"]:
            i = t.index("score")
            try:
                if t[i + 1] == "cp":
                    return int(t[i + 2])
                if t[i + 1] == "mate":
                    return -30000 if t[i + 2].startswith("-") else 30000
            except (IndexError, ValueError):
                return None
    return None


def pin_state(pid):
    """起こしたプロセス (taskset → 中継) の子 = エンジンの, 全部のスレッドの「使える CPU」(違うものがあれば ; でつなぐ) と nice の最大。
    読めなければ None。見張りのスクリプトにエンジンを動かされていないかを局の終わりに見るため。"""
    try:
        kids = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        if len(kids) != 1:
            return None
        if Path(f"/proc/{kids[0]}/stat").read_text().rsplit(")", 1)[1].split()[0] in ("Z", "X"):
            return None                 # エンジンはもう終わっている (中継がまだ片付けていないだけ) → 置き場所は読めない扱い
        cpus, nices = set(), []
        for task in Path(f"/proc/{kids[0]}/task").iterdir():
            cpus.add(re.search(r"^Cpus_allowed_list:\s*(\S+)", (task / "status").read_text(), re.M)[1])
            nices.append(int((task / "stat").read_text().rsplit(")", 1)[1].split()[16]))
        return [";".join(sorted(cpus)), max(nices)]
    except (OSError, TypeError, ValueError, IndexError):
        return None


def play(game, a, slot, specs, seq_fn=None):
    """1 局。specs = {"arm": spec, "base": spec} (argv, cwd, options)。slot = (cpu0, cpu1)。"""
    out = Path(a.out)
    gid = game["game_id"]
    rules = CM.Rules()
    moves = []                       # 平手の初手から時計を動かす
    forced = list(game["opening"])   # 最初の len(forced) 手は決めた手: エンジンに考えさせて時間を引き, 返った手は捨ててこの手を指す
    replied = [[], []]               # その間に各側が返した手 (捨てた手)
    book = [[], []]                  # 手ごとに, エンジンが定跡の手として返したか (bestmove の直前の info の形で見る)
    who = ["arm", "base"] if game["arm_black"] else ["base", "arm"]      # 先手, 後手
    cpu = {"arm": slot[game["arm_cpu"]], "base": slot[1 - game["arm_cpu"]]}
    quantum = 1000 if a.scale == 1 else 0
    base_ms, inc = round(BASE_MS * a.scale), round(INC_MS * a.scale)
    clocks = [float(base_ms), float(base_ms)]
    used, charged, remain, scores, hits, misses = [[], []], [[], []], [[], []], [[], []], [0, 0], [0, 0]
    npss = [[], []]                  # Task 317: 手ごとの nps (bestmove の前の最後の info の nps。無ければ None)
    ponder = [None, None]            # 先読みしている相手の予想手 (していなければ None)
    winner, reason, errors = -1, "max_plies", ""
    foul = False                     # 非合法手か不正な宣言があったか (このあと異常の局になっても残す)
    engines = []
    wall0 = time.monotonic()
    play_t = [None, None]
    stamp_tag = time.strftime("%Y%m%d-%H%M%S")

    def go_line():
        return (f"go btime {max(0, int(clocks[0]))} wtime {max(0, int(clocks[1]))} binc {inc} winc {inc}")

    def pos_line(extra=()):
        ms = moves + list(extra)
        return "position startpos" + (" moves " + " ".join(ms) if ms else "")

    try:
        for name in who:
            spec = dict(specs[name])
            # Task 312: 「腕が先手の局は基準の設定を渡す」(Task 300 の後手番だけの定跡) は外した。腕はいつも腕の評価関数
            if cpu[name] is not None:
                spec["argv"] = ["taskset", "-c", str(cpu[name])] + spec["argv"]
            engines.append(Engine(spec, out / "usi" / f"{gid}_{name}_{stamp_tag}.usi.log"))
        pending = None                 # (側, 予想手): 次の手番の指示を送った直後に先読みを始める
        play_t[0] = time.monotonic()   # 2 本とも準備が済んで, 対局を始める時刻 (単調時計。時計合わせの影響を受けない)
        turn_start = time.monotonic_ns()
        last_move = moves[-1] if moves else None
        while rules.board.move_number - 1 < a.max_plies:
            side = rules.board.turn
            if not list(rules.board.legal_moves):
                winner, reason = 1 - side, "no_legal_move"
                break
            eng = engines[side]
            budget = clocks[side] + inc
            deadline_s = max(0.0, budget + quantum) / 1000     # 切り捨ての消費では端数ぶんだけ長く待てる
            try:
                if ponder[side] is not None and ponder[side] == last_move:
                    eng.send("ponderhit")
                    hits[side] += 1
                    hit = True
                elif ponder[side] is not None:
                    eng.send("stop")
                    misses[side] += 1
                    hit = False
                else:
                    eng.send(pos_line())
                    eng.send(go_line())
                    hit = True
                if pending is not None:
                    ps, pm = pending
                    engines[ps].send(pos_line([pm]))
                    engines[ps].send("go ponder " + go_line()[3:])
                    ponder[ps] = pm
                    pending = None
                if not hit:
                    eng.wait("bestmove", deadline_s, turn_start)        # 外れた先読みの bestmove は捨てる
                    eng.send(pos_line())
                    eng.send(go_line())
                ponder[side] = None
                stamp, answer, info = eng.wait("bestmove", deadline_s, turn_start)
                elapsed = (stamp - turn_start) / 1e6
            except TimeoutError:
                elapsed = deadline_s * 1000        # 締め切りまで返事がなかった (そのあとの見分けの待ちは消費に入れない)
                clocks[side], ch = CM.debit(clocks[side], inc, elapsed, 0, quantum)
                charged[side].append(round(ch, 1))
                used[side].append(round(elapsed, 1))
                remain[side].append(round(clocks[side], 1))
                scores[side].append(None)          # 返事のない手も, 消費と残りの列に残す (評価値はなし)
                book[side].append(False)
                winner, reason = 1 - side, "time_forfeit"
                break
            clocks[side], ch = CM.debit(clocks[side], inc, elapsed, 0, quantum)
            charged[side].append(round(ch, 1))
            used[side].append(round(elapsed, 1))
            remain[side].append(round(clocks[side], 1))
            scores[side].append(score_of(info))
            npss[side].append(nps_of(info))           # Task 317: 読む速さの点検 (勝敗に関わらない)
            last_info = [x for x in info if x.startswith("info ") and not x.startswith("info string")][-1:]
            # 定跡の手の印。エンジンは宣言勝ち・投了のときも探索を省いて同じ形の info を出すので, 普通の手を返したときだけ数える
            # (宣言勝ちを定跡の手に数えると, 点検の合計から勝った側が分かってしまう)。決めた手の間
            # (最初の forced_plies 手) に返して捨てられた定跡の手も True になる (集計は盤に指した手だけを数える)。
            book[side].append(is_book_reply(last_info, answer))
            if clocks[side] < 0:
                winner, reason = 1 - side, "time_forfeit"
                break
            tok = answer.split()
            move = tok[1] if len(tok) > 1 else ""
            if move == "resign":
                winner, reason = 1 - side, "resign"
                break
            if move == "win":
                valid = rules.declaration(clocks[side])
                winner, reason = (side, "declaration_27") if valid else (1 - side, "invalid_declaration")
                if not valid:
                    foul = True
                    STOP.set()                                                           # まず全体を止める。証拠の保存はそのあと
                    record_foul(out, gid, stamp_tag, "invalid_declaration", moves)       # 片付けより先に残す
                break
            fixed = forced[len(moves)] if len(moves) < len(forced) else None
            try:
                if fixed is not None:
                    # 決めた手の間: 返った手が合法かだけ確かめ (非合法なら普通に反則), 捨てて決めた手を指す
                    if move not in {cshogi.move_to_usi(m_) for m_ in rules.board.legal_moves}:
                        raise ValueError(move)
                    replied[side].append(move)
                    terminal = rules.push(fixed)
                    move = fixed
                else:
                    terminal = rules.push(move)
            except ValueError:
                winner, reason, errors = 1 - side, "illegal_move", move
                foul = True
                STOP.set()                                                               # まず全体を止める。証拠の保存はそのあと
                record_foul(out, gid, stamp_tag, "illegal_move " + move, moves)          # 片付けより先に残す
                break
            moves.append(move)
            last_move = move
            turn_start = stamp
            if rules.board.move_number - 1 >= a.max_plies:
                winner, reason = -1, "max_plies"
                break
            if terminal:
                winner, reason = terminal
                break
            if PONDER and fixed is None and len(tok) >= 4 and tok[2] == "ponder":      # 決めた手の間は先読みを送らない (Task 317: ポンダーなしなら送らない)
                legal = {cshogi.move_to_usi(m) for m in rules.board.legal_moves}
                if tok[3] in legal:
                    pending = (side, tok[3])
    except (CM.EngineError, TimeoutError, OSError) as exc:
        reason, errors = "engine_error", f"{type(exc).__name__}: {exc}"
    finally:
        play_t[1] = time.monotonic()   # 対局が終わって, 片付けに入る直前の時刻
        seq = seq_fn() if seq_fn else None      # 終わった順の番号は, 片付けの前に決める (片付けの遅れで順が入れ替わらない)
        pins = [pin_state(e.p.pid) for e in engines]
        # 局が終わった時点で落ちていたエンジンがあれば, 勝敗が付いていても異常の局にする (先読み中に落ちた側は, 相手に
        # 本来より多く時間を与えていたかもしれない)。置き場所が読めないエンジンも同じ扱い
        if reason != "engine_error":
            for i, e in enumerate(engines):
                if e.gone() or (cpu[who[i]] is not None and pins[i] is None):
                    reason, errors = "engine_error", f"engine {who[i]} gone at game end"
                    break
        for e in engines:
            try:
                e.close()
            except Exception:  # noqa: BLE001 - 片方の片付けの失敗で, もう片方を残さない
                pass
    arm_side = 0 if game["arm_black"] else 1
    if reason == "engine_error":
        result, arm_score = "INVALID", None
    else:
        result = "draw" if winner == -1 else ("arm" if winner == arm_side else "base")
        arm_score = 0.5 if winner == -1 else (1.0 if winner == arm_side else 0.0)
    n_open = 0          # 局の記録の opening_plies は「時計の記録に入らない手の数」。初手から時計を動かすので 0 (決めた手の数は forced_plies)
    row = {
        "game_id": gid, "pair": game["pair"], "g": game["g"], "opening": " ".join(game["opening"]),
        "opening_seed": game["opening_seed"], "arm_black": game["arm_black"], "arm_cpu": cpu["arm"], "base_cpu": cpu["base"],
        "slot": list(slot), "result": result, "arm_score": arm_score, "reason": reason, "error": errors, "foul": foul,
        "plies": rules.board.move_number - 1, "opening_plies": n_open, "moves": " ".join(moves),
        "forced_plies": len(forced), "forced_reply": replied,      # 決めた手の数と, その間に各側が返した手 (捨てた手)
        "book_move": book,                                         # 手ごとに, 定跡の手として返したか (used_ms と同じ並び)
        # 先手・後手それぞれの, 読んだ手ごとの値 (決めた手のぶんも入る)。先手の i 番目の手の手数は, 序盤の手数と先後から決まる
        # used_ms = 実際にかかった時間, charged_ms = 時計から引いた時間 (本番の時計では秒へ切り捨てたあと)。残り = 前の残り + 加算 − charged
        "used_ms": used, "charged_ms": charged, "remain_ms": remain, "score_cp": scores,
        "ponder_hit": hits, "ponder_miss": misses,
        "nps": npss,                                               # Task 317: 先手・後手の手ごとの nps (時間切れの手は入らない)
        # 局の終わりのエンジンの [使える CPU, nice] (先手, 後手)。枠の CPU と nice 0 のままかを点検で見る
        "pin": pins, "pin_want": [None if cpu[n] is None else str(cpu[n]) for n in who], "final_ms": [round(c, 1) for c in clocks],
        # 対局そのものの始めと終わり (エンジンの起動と片付けを含まない, 単調時計の秒)。全部の枠の試しで「同時に対局していた時間」を数える。
        # 比べてよいのは, 同じ実行役のプロセス (run_id) の局どうしだけ
        "play_start": play_t[0], "play_end": play_t[1], "run_id": RUN_ID, "seq": seq,
        "wall_s": round(time.monotonic() - wall0, 1), "started": stamp_tag, "ended": time.strftime("%Y%m%d-%H%M%S"),
    }
    return row


def write_atomic(path, text):
    """一時ファイルに書き終えてから差し替える (書いている途中で落ちても, 前の中身か新しい中身のどちらかが残る)。"""
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_row(out, row):
    path = Path(out) / "games" / f"{row['game_id']}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_rows(out):
    rows = {}
    for p in sorted((Path(out) / "games").glob("p*.json")):
        r = json.loads(p.read_text())
        rows[r["game_id"]] = r
    return rows


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# 外の相手 (物差し) との試し用。エンジンと評価関数は, いつもの判定の道具 (experiments/alphazero/std_frame.py の paths) と同じ置き場所。
# 設定も判定の道具に合わせる: FV_SCALE はエンジンの既定のまま (tanuki- 16, AobaNNUE 40), Threads 1, 定跡なし。時間の設定は採用と同じ。
OPPONENTS = {"tanuki": ("engines/yaneuraou/source/YaneuraOu-by-gcc", "engines/yaneuraou/eval"),
             "aoba": ("engines/aobannue/AobaNNUE/source/YaneuraOu-by-gcc", "engines/aobannue/AobaNNUE/eval")}


# 外の相手との測定の登録の形 (起動役の yardstick)。集計は, この形で流した記録からだけ勝率を出す
YARDSTICK = dict({k: v for k, v in COMMON.items() if k != "max_invalid"}, pairs=20, seed=2030010960, scale=0.2, hash_mb=256,
                 stage="test", one_game_per_slot=False, allow_any_cpu=False)


def check_yardstick(run_, plan, rows, out):
    """外の相手との測定の記録から勝率を出してよいか。だめな理由の一覧 (空ならよい): 登録の形 (20 組 40 局, 段 A と同じ時計) で,
    登録の割り当ての 40 局がそろい, 反則の証拠・無効の印・反則のあった局・後片付けなしの印のどれもないこと。"""
    args = run_.get("args", {})
    bad = [f"{k} が登録と違う" for k, v in YARDSTICK.items() if args.get(k) != v]
    if args.get("opponent") not in OPPONENTS or (run_.get("opponent") or {}).get("name") != args.get("opponent"):
        bad.append("相手が登録の物差しでない")
    if run_.get("slots") != SLOTS10:
        bad.append("枠が登録の 13 枠と違う")
    want = schedule(YARDSTICK["pairs"], YARDSTICK["seed"], YARDSTICK["opening_plies"])
    if plan != want:
        bad.append("序盤の割り当てが登録と違う")
    if sorted(r.get("game_id") for r in rows) != sorted(g["game_id"] for games in want for g in games):
        bad.append("登録の 40 局がそろっていない")
    if invalid_marker(out):
        bad.append("全部無効: " + invalid_marker(out))
    if any(had_foul(r) for r in rows):
        bad.append("反則のあった局がある")
    if unclean(out):
        bad.append("後片付けなしで終わった印 (RUNNING) が残っている")
    return bad


def opponent_options(name, scale, eval_dir, hash_mb):
    """物差しの相手の設定。採用の設定 (engine_options) から FV_SCALE を外す (エンジンの既定のまま = 判定の道具と同じ)。
    AobaNNUE (やねうら王 9.00 系) は MinimumThinkingTime の下限が 1000 で, RoundUpToFullSecond の設定がない
    (秒への切り上げは外せない) ので, その 2 つだけ採用と違う。縮めた時計では, AobaNNUE の時間の使い方は採用ほど細かくない。"""
    o = engine_options(scale, eval_dir, hash_mb)
    del o["FV_SCALE"]
    if name == "aoba":
        o["MinimumThinkingTime"] = str(max(1000, int(o["MinimumThinkingTime"])))
        del o["RoundUpToFullSecond"]
    return o


def build_specs(a):
    opts = engine_options(a.scale, a.eval_dir, a.hash_mb)
    cwd = str(Path(a.out) / "cwd")
    if a.opponent:
        # 外の相手との試し: 「腕」の席に相手を座らせる (同じ中継を通すが, どちらも SlowMover 100 のまま)。採用は「基準」の席
        def side(engine, options):
            return {"argv": [sys.executable, "-B", str(PROXY), "--plies", str(a.arm_plies), "--opening", "100", "--normal", "100",
                             "--verbose", "--", engine], "cwd": cwd, "options": options}
        return {"arm": side(a.opponent_engine, opponent_options(a.opponent, a.scale, a.opponent_eval_dir, a.hash_mb)),
                "base": side(a.engine, dict(opts))}

    def spec(opening, options, engine):
        return {"argv": [sys.executable, "-B", str(PROXY), "--plies", str(a.arm_plies), "--opening", str(opening),
                         "--normal", "100", "--verbose", "--", engine], "cwd": cwd, "options": dict(options)}
    # 腕 = 定跡の設定つき, 基準 = 定跡なし。SlowMover は両側とも 100 (--arm-opening の登録の値は 100)
    # Task 301: 腕 = 上流の最新のエンジン (旧 --book の席), 基準 = 書き換えたエンジン。設定は両側とも同じ
    # Task 312: 腕 = 腕のエンジンと腕の評価関数 (--arm-eval-dir), 基準 = 基準のエンジンと DK
    return {"arm": spec(a.arm_opening, arm_options(a.scale, a.arm_eval_dir, a.hash_mb, a.book), a.book), "base": spec(100, opts, a.engine)}


def cpu_set(spec):
    """Task 317: CPU の範囲の文字列 (4-9,16-21) を CPU の番号の並びに。"""
    xs = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        xs += list(range(int(lo), int(hi or lo) + 1))
    return xs


def cpu_spec(cpus):
    """Task 317: CPU の番号の並びを, カーネルの Cpus_allowed_list と同じ書き方 (続く番号は 4-9, 間は ,) に。"""
    xs, parts, i = sorted(set(cpus)), [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        parts.append(str(xs[i]) if i == j else f"{xs[i]}-{xs[j]}")
        i = j + 1
    return ",".join(parts)


def run(a):
    global THREADS
    THREADS = a.threads           # Task 317: 段 A は登録の 12 だけ (check_registered)。selftest の偽のエンジンでは小さく
    out = Path(a.out)
    for d in ("games", "usi", "cwd"):
        (out / d).mkdir(parents=True, exist_ok=True)
    # Task 317: 1 盤 = CPU の範囲 1 つ (例 4-9,16-21)。2 本のエンジンが同じ範囲を使う (枠の 2 つの欄に同じ範囲)
    slots = []
    for s in a.slots:
        if not re.fullmatch(r"\d+(-\d+)?(,\d+(-\d+)?)*", s):
            raise SystemExit(f"盤は CPU の範囲 (例 4-9,16-21): {s}")
        c_ = cpu_spec(cpu_set(s))            # カーネルの Cpus_allowed_list と同じ書き方にそろえる (置き場所の点検が文字列で比べる)
        slots.append((c_, c_))
    flat = [c for s in slots for c in cpu_set(s[0])]
    if len(set(flat)) != len(flat):
        raise SystemExit("同じ CPU が 2 つの盤に入っている")
    if any(len(cpu_set(s[0])) != THREADS for s in slots):
        raise SystemExit(f"盤の CPU の数が Threads ({THREADS}) と違う")
    if not a.allow_any_cpu:
        bad = [c for c in flat if not (4 <= c <= 27)]
        if bad:
            raise SystemExit(f"CPU {bad} は使わない決まり (使えるのは母艦の 4〜27)")
        allowed = os.sched_getaffinity(0)
        miss = [c for c in flat if c not in allowed]
        if miss:
            raise SystemExit(f"CPU {miss} はこのプロセスに許されていない")
    import fcntl
    lock_f = open(out / "lock", "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"同じ出力先でもう流れている: {out}")
    engine_sha, eval_sha = sha256(a.engine), sha256(Path(a.eval_dir) / "nn.bin")
    book_sha = sha256(a.book)
    arm_eval_sha = sha256(Path(a.arm_eval_dir) / "nn.bin")
    openings_sha = load_pool(a.openings, a.opening_plies)      # 出だしの一覧 (POOL) を読む
    args_now = {k: v for k, v in vars(a).items() if k != "fn"}
    if a.stage in ("A", "B"):          # 割り当てを書く前に照らす (違う条件の plan.json を出力先に残さない)
        bad = check_registered(a.stage, args_now, slots, engine_sha, eval_sha, book_sha, openings_sha, arm_eval_sha)
        if a.allow_any_cpu:
            bad.append("--allow-any-cpu は段 A / B では使えない")
        if a.one_game_per_slot:
            bad.append("--one-game-per-slot は段 A / B では使えない")
        if bad:
            raise SystemExit("事前登録の値と違うので始めない: " + " / ".join(bad))
    ppath = out / "plan.json"
    fresh = schedule(a.pairs, a.seed, a.opening_plies)
    if ppath.exists():
        plan = json.loads(ppath.read_text())       # 続きから: 最初に決めた割り当てを使う
        if plan != fresh:
            raise SystemExit("前の実行と出だしの割り当てが違う (種, 組の数, 出だしの一覧のどれかが変わった)。別の出力先を使う")
    else:
        plan = fresh
        write_atomic(ppath, json.dumps(plan) + "\n")
    meta = {
        "args": args_now,
        "engine_sha256": engine_sha, "eval_sha256": eval_sha,
        "options": engine_options(a.scale, a.eval_dir, a.hash_mb),
        "arm_options": arm_options(a.scale, a.arm_eval_dir, a.hash_mb, a.book),      # 腕の設定 (Task 312: 腕の評価関数)
        "book_sha256": book_sha, "arm_eval_sha256": arm_eval_sha, "openings_sha256": openings_sha,
        "clock_ms": [round(BASE_MS * a.scale), round(INC_MS * a.scale)],
        "script_sha256": {p.name: sha256(p) for p in (Path(__file__), PROXY, Path(CM.__file__))},
        "head": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "cshogi": cshogi.__version__ if hasattr(cshogi, "__version__") else "?",
        "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "slots": [list(s_) for s_ in slots],
    }
    if a.opponent:
        if a.stage != "test" or not (a.opponent_engine and a.opponent_eval_dir):
            raise SystemExit("--opponent は段 test だけ。--opponent-engine と --opponent-eval-dir が要る")
        meta["opponent"] = {"name": a.opponent, "engine_sha256": sha256(a.opponent_engine),
                            "eval_sha256": sha256(Path(a.opponent_eval_dir) / "nn.bin"),
                            "options": opponent_options(a.opponent, a.scale, a.opponent_eval_dir, a.hash_mb)}
    if a.expect_engine_sha and meta["engine_sha256"] != a.expect_engine_sha:
        raise SystemExit("エンジンの sha256 が違う")
    if a.expect_eval_sha and meta["eval_sha256"] != a.expect_eval_sha:
        raise SystemExit("評価関数の sha256 が違う")
    if a.plan_only:
        # 引数の照らしと序盤の割り当てまで (起動役の dry)。エンジンは起こさず, 対局の記録も条件の記録も書かない
        print(f"T317_PLAN_OK {time.strftime('%F %T')} stage={a.stage} pairs={len(plan)} openings={len({' '.join(g[0]['opening']) for g in plan})}", flush=True)
        return 0
    if a.stage == "A" and not load_rows(out):
        # 段 A を初めて始める前に: 全部の枠の試し (run_t300.sh loadtest) が, 今と同じ条件で合格していること
        if not a.loadtest_dir:
            raise SystemExit("段 A を始めるには --loadtest-dir (合格した 全部の枠の試しの出力先) が要る")
        bad = check_loadtest(a.loadtest_dir, meta)
        if bad:
            raise SystemExit("段 A は始めない: " + " / ".join(bad))
    mpath = out / "run.json"
    if mpath.exists():
        old = json.loads(mpath.read_text())
        keys = COND_KEYS
        diff = [k for k in keys if old.get(k) != meta[k]]
        if old.get("opponent") != meta.get("opponent"):
            diff.append("opponent")           # 外の相手との試し: 相手の名前・エンジンと評価関数の sha256・設定が前と同じこと
        same_args = all(old["args"].get(k) == meta["args"].get(k)
                        for k in COND_ARGS)          # Task 317: threads も (COND_ARGS と同じ欄)
        if diff or not same_args:
            raise SystemExit(f"前の実行と条件が違う ({diff or 'args'})。別の出力先を使う")
        meta["resumed"] = old.get("resumed", []) + [time.strftime("%F %T")]
    write_atomic(mpath, json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    if invalid_marker(out):
        raise SystemExit(f"この出力先は全部無効と決まっている ({invalid_marker(out)})。新しい出力先と種で始める")
    # 前の実行が後片付けなしで終わった印 (RUNNING が残っている: 落ちた, kill -9, 再起動, 記録や反則の証拠が書けずに止まった)。
    # ログに T317_FOUL_NOT_SAVED や T317_ABORT FATAL が無いこと, 出力先に書けることを確かめてから, --ack-unclean を付けて続ける
    sentinel = out / "RUNNING"
    if sentinel.exists() and not a.ack_unclean:
        raise SystemExit(f"前の実行が後片付けなしで終わっている ({sentinel.read_text().strip()})。ログを確かめてから --ack-unclean で続ける")
    specs = build_specs(a)
    done = load_rows(out)
    work = queue.Queue()
    own = {s_: [] for s_ in slots}        # 1 局だけ終わっている組は, その局を指した枠に戻す (組の 2 局は同じ枠)
    for games in plan:
        todo = [g for g in games if g["game_id"] not in done]
        if not todo:
            continue
        played = [tuple(done[g["game_id"]]["slot"]) for g in games if g["game_id"] in done]
        if played:
            if played[0] not in own:
                raise SystemExit(f"終わっている局の枠 {played[0]} が今の枠にない")
            own[played[0]].append(todo)
        else:
            work.put(todo)
    total = 2 * a.pairs
    want = {g["game_id"] for games in plan for g in games}
    print(f"T317_START {time.strftime('%F %T')} pid={os.getpid()} pairs={a.pairs} games={total} done={len(done)} slots={len(slots)} "
          f"scale={a.scale} arm={a.arm_id} SlowMover{a.arm_opening}", flush=True)
    lock = threading.Lock()
    count = [len(done)]
    all_rows = dict(done)              # 終わった局の記録 (勝敗を見ない点検を 1 局ごとに数えるため)
    next_seq = [max([r.get("seq") or 0 for r in done.values()], default=0) + 1]    # 終わった順の番号 (記録に残す)
    seq_lock = threading.Lock()

    in_flight = set()          # 終わった順の番号をもらったが, まだ記録されていない (片付け中の) 局の番号

    def take_seq():
        """局が終わった時点 (片付けの前) で呼ばれ, 終わった順の番号を返す。記録されなかった局の番号は欠番になる。"""
        with seq_lock:
            n = next_seq[0]
            next_seq[0] += 1
            in_flight.add(n)
            return n

    def settle(row):
        with seq_lock:
            in_flight.discard(row.get("seq"))
    # 調べたあとで続けると決めた旗の上限 (--ack-pause excluded=N timeouts=R)。出力先の acks.json に残し, 集計も同じものを読む
    acks = read_acks(out)
    try:
        new = [parse_ack(kv) for kv in a.ack_pause]            # 全部の項目を確かめてから書く
        pause_limits(a.max_invalid, acks)                      # 前に書いたものも確かめる
        st0 = blind_state(list(done.values()), a.arm_plies)
        for (k, v), kv in zip(new, a.ack_pause):
            check_ack(k, v, st0, pause_limits(a.max_invalid, acks), total)
            acks[k] = max(acks.get(k, 0), v)
            acks.setdefault("log", []).append(f"{time.strftime('%F %T')} {kv}")
        lim = pause_limits(a.max_invalid, acks)
        if a.opponent:
            # 外の相手との試し (設計のための測定): 止まるのは反則のときだけ。時間切れや除いた局の数では止めない (数は出す)
            lim = {"excluded": total, "timeouts": 1.0}
    except ValueError as exc:
        raise SystemExit(str(exc))
    if a.ack_pause:
        write_atomic(out / "acks.json", json.dumps(acks, ensure_ascii=False, indent=1) + "\n")
    shown = [False]

    def evaluate():
        """止める条件 (事前登録 §6) を, 記録だけから数える。当たれば止める合図を出して True。錠の中か, 始める前に呼ぶ。"""
        st_ = blind_state(list(all_rows.values()), a.arm_plies)
        final = set(all_rows) == want
        # 序盤の消費の比 (T317_RATIO) は記述として出すだけ (止める条件ではない)
        with seq_lock:
            # 最初の 40 個の比は, それより前の番号の局が全部記録されてから (か, 記録されないと決まってから) 見る
            settled = st_["seq_at_40"] is None or not any(n < st_["seq_at_40"] for n in in_flight)
        inv_run, pause = blind_flags(st_, "B" if a.opponent else a.stage, lim, final=final, at40_settled=settled)
        if settled and st_["ratio_at_40"] is not None and not shown[0]:
            shown[0] = True
            print(f"T317_RATIO {time.strftime('%F %T')} at_40={st_['ratio_at_40']:.3f}", flush=True)
        if final and st_["ratio"] is not None:
            print(f"T317_RATIO {time.strftime('%F %T')} final={st_['ratio']:.3f}", flush=True)
        if inv_run and not invalid_marker(out):
            write_atomic(out / "INVALID_RUN", time.strftime("%F %T ") + " / ".join(inv_run) + "\n")
        if inv_run or pause:
            kind = "INVALID_RUN (この出力先は全部無効)" if inv_run else "PAUSE (調べる。確かめた旗だけ --ack-pause で上限を上げて続きから)"
            print(f"T317_ABORT {time.strftime('%F %T')} {kind}: {' / '.join(inv_run + pause)}", flush=True)
            STOP.set()
            return True
        return False

    fatal = []

    def worker(slot):
        """枠の仕事。記録が書けないなど, 思わぬ失敗をしたら, 全体を止める (1 枠だけ落ちて, ほかが指し続けることがないように)。"""
        try:
            worker_body(slot)
        except BaseException as exc:  # noqa: BLE001
            STOP.set()
            fatal.append(f"{type(exc).__name__}: {exc}")
            print(f"T317_ABORT {time.strftime('%F %T')} FATAL (記録が書けないなどの失敗。出力先を確かめるまで続きを流さない): "
                  f"{type(exc).__name__}: {exc}", flush=True)

    def worker_body(slot):
        while True:
            if own[slot]:
                games = own[slot].pop(0)
            else:
                try:
                    games = work.get_nowait()
                except queue.Empty:
                    return
            for g in games:
                if STOP.is_set() or (out / "STOP").exists():      # 1 局ごとに見る (組の 2 局目の前でも止まる)
                    return
                row = play(g, a, slot, specs, take_seq)
                if LOG_FAIL:
                    settle(row)
                    raise RuntimeError("USI のログが書けない: " + LOG_FAIL[0])       # → 枠の FATAL (この局は記録しない)
                if row["foul"]:
                    # 反則の証拠は, 見つけた時点で play が fouls/ に書いてある (それが「全部無効」の根拠)。ここでは止めるだけ。
                    # この局を対局の記録に入れるかどうか (止める合図と重なったか) には依らない
                    STOP.set()                  # まず全体を止める (印の読み取りやログより先)
                    settle(row)
                    why = invalid_marker(out)
                    if not why:
                        why = "反則があったが, 証拠を出力先に書けなかった (T317_FOUL_NOT_SAVED)。出力先を確かめるまで続きを流さない"
                        fatal.append(why)       # 後片付けの印 (RUNNING) を残して, 次の起動で断らせる
                    print(f"T317_ABORT {time.strftime('%F %T')} INVALID_RUN (この出力先は全部無効): {why}", flush=True)
                    return
                if row["result"] == "INVALID":
                    time.sleep(1.5)             # 止める合図 (シグナル) と同時に落ちたのかを見分けるために少し待つ
                with lock:
                    if STOP.is_set():
                        settle(row)
                        return                  # 止める合図のあいだに終わった局は, 結果が何でも記録しない (続きで指し直す)
                    write_row(out, row)
                    count[0] += 1
                    all_rows[row["game_id"]] = row
                    settle(row)
                    # 勝敗が分かるもの (局の名前, 終わり方, 手数) は出さない。進んだ数と所要時間と, 勝敗を見ない点検の数だけ
                    print(f"T317_GAME {time.strftime('%F %T')} {count[0]}/{total} board={slot[0]} wall={row['wall_s']}s "
                          f"invalid={sum(r['result'] == 'INVALID' for r in all_rows.values())} "
                          f"moved={sum(pin_moved(r) for r in all_rows.values())}", flush=True)
                    # Task 313 (統計 k1 高 3): 時間切れの数は出さない (上限 1.0 で止める役が無く, 負けの一部を表すだけになった)
                    evaluate()
                if a.one_game_per_slot:
                    return                      # 時計の余裕の試し: 各枠はちょうど 1 局だけ指す

    def on_term(signum, _frame):
        print(f"T317_SIGNAL {signum}: 止める", flush=True)
        STOP.set()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    # 前の実行が, 局を記録した直後・止める条件を見る前に落ちていても取りこぼさないよう, 始める前に記録から数え直す
    if all_rows and evaluate():
        print(f"T317_STOPPED {time.strftime('%F %T')} games={len(all_rows)}/{total} (始める前の点検で止まった)", flush=True)
        return 4
    write_atomic(sentinel, f"pid={os.getpid()} started={time.strftime('%F %T')}\n")     # 後片付けまで済んだら消す
    threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in slots]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        if STOP.is_set():
            # 自分が起こしたエンジンだけを PID で止める (止められた局は INVALID になるが, 記録しない)
            kill_children()
            break
        time.sleep(0.5)
    for t in threads:
        t.join(timeout=30)
    kill_children()                                 # 念のため (残っていれば止める。普通は誰もいない)
    with CHILD_LOCK:
        left = [p_ for p_ in CHILDREN if p_.poll() is None]
    if any(t.is_alive() for t in threads) or left:
        fatal.append(f"枠か子の終わりを確かめられない (枠 {sum(t.is_alive() for t in threads)}, 子 {len(left)})")
    if LOG_FAIL and not fatal:
        fatal.append("USI のログが書けない: " + LOG_FAIL[0])
    if fatal:
        print(f"T317_FATAL {time.strftime('%F %T')} {' / '.join(fatal)} (印 RUNNING を残す)", flush=True)
        return 5
    rows = load_rows(out)
    state = "DONE" if set(rows) == want and not STOP.is_set() else "STOPPED"
    sentinel.unlink(missing_ok=True)                # 後片付けまで済んだ (止める合図・STOP・旗で止まった場合も)
    print(f"T317_{state} {time.strftime('%F %T')} games={len(rows)}/{total} "
          f"invalid={sum(r['result'] == 'INVALID' for r in rows.values())}", flush=True)
    return 0 if state == "DONE" else 3


# ---------------- selftest ----------------
FAKE = r'''
import sys, time, cshogi
mode, delay = sys.argv[1], float(sys.argv[2]) / 1000
b = cshogi.Board()
sm = "?"
bk = 1.0
def legal(board):
    return sorted(cshogi.move_to_usi(m) for m in board.legal_moves)
def pick(board, k):
    # 先手は 5i5h と 5h5i, 後手は 5a5b と 5b5a を行き来する (千日手になるまで)。なければ k 番目の合法手
    l = legal(board)
    for m in ("5i5h", "5h5i", "5a5b", "5b5a"):
        if m in l:
            return m
    return l[min(k, len(l) - 1)] if l else None
def answer():
    m = pick(b, 0)
    if m is None:
        return "bestmove resign"
    b2 = cshogi.Board(b.sfen()); b2.push_usi(m)
    if mode == "wrong":
        l2 = legal(b2); p = l2[-1] if l2 else None       # わざと外れる予想手
    else:
        p = pick(b2, 0)
    return "bestmove " + m + (" ponder " + p if p else "")
pondering = False
for raw in sys.stdin:
    line = raw.strip()
    if line == "usi":
        print("id name t288 fake")
        for o in ("Threads type spin default 1 min 1 max 64", "USI_Hash type spin default 1 min 1 max 4096",
                  "EvalDir type string default x", "USI_OwnBook type check default false", "BookFile type string default no_book",
                  "EnteringKingRule type string default x", "MaxMovesToDraw type spin default 0 min 0 max 1000",
                  "USI_Ponder type check default false", "Stochastic_Ponder type check default false",
                  "NetworkDelay type spin default 120 min 0 max 10000", "NetworkDelay2 type spin default 1120 min 0 max 10000",
                  "MinimumThinkingTime type spin default 2000 min 1 max 100000", "RoundUpToFullSecond type check default true",
                  "ResignValue type spin default 99999 min 0 max 99999", "FV_SCALE type spin default 16 min 1 max 128",
                  "SlowMover type spin default 100 min 1 max 1000", "BookDir type string default book",
                  "IgnoreBookPly type check default false", "FlippedBook type check default true",
                  "BookOnTheFly type check default false", "BookMoves type spin default 16 min 0 max 10000",
                  "BookEvalDiff type spin default 30 min 0 max 99999", "BookDepthLimit type spin default 16 min 0 max 99999"):
            print("option name " + o)
        print("usiok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("setoption name SlowMover value "):
        sm = line.split()[-1]
    elif line == "setoption name USI_OwnBook value true":
        bk = 0.1                                          # 偽の「定跡」: 定跡を使う側は 1/10 の時間で指す
    elif line.startswith("position "):
        b.set_position(line[9:])
    elif line.startswith("go ponder"):
        pondering = True
        nponder = globals().get("nponder", 0) + 1
        if mode == "pdie" and nponder >= 2:
            sys.exit(9)                                   # 先読みを始めたところで落ちる
        print("info string SM ply=%d value=%s ponder" % (b.move_number, sm), flush=True)
    elif line.startswith("go"):
        print("info string SM ply=%d value=%s" % (b.move_number, sm), flush=True)
        if mode == "illegal":
            print("bestmove 9a9i", flush=True)                # 非合法手
            continue
        if mode == "resign":
            print("bestmove resign", flush=True)
            continue
        if mode == "crash" and b.move_number >= 5:
            sys.exit(7)                                   # 読んでいる最中に落ちる
        time.sleep(bk * delay * (int(sm) if sm.isdigit() else 100) / 100)      # SlowMover に比例して「考える」
        if bk < 1:                                        # 偽の「定跡」の手: 本物のエンジンが定跡の手を返すときと同じ形の info
            print("info depth 3 multipv 2 score cp -9 nodes 0 nps 0 hashfull 0 time 0 pv y")
            print("info string BookEvalDiff = 0 , BookEvalBlackLimit = 0 , 2 moves to 1 moves.")
            print("info depth 0 multipv 1 score cp 44 nodes 0 nps 0 hashfull 0 time 1 pv x")
        else:
            print("info depth 1 score cp 12 nodes 4800 nps 4800000 pv x")       # Task 317: nps も出す
        print(answer(), flush=True)
    elif line == "ponderhit":
        pondering = False
        if mode == "crash" and b.move_number >= 5:
            sys.exit(7)                                   # 読んでいる最中に落ちる
        time.sleep(bk * delay * (int(sm) if sm.isdigit() else 100) / 100)
        print("info depth 0 multipv 1 score cp 44 nodes 0 nps 0 hashfull 0 time 1 pv x" if bk < 1 else "info depth 1 score cp 34 pv x")
        print(answer(), flush=True)
    elif line == "stop":
        if pondering:
            pondering = False
            print(answer(), flush=True)
    elif line == "quit":
        break
'''


def selftest(quick=False):
    """quick = 出だしの一覧の作り方と引き方, 腕の設定だけ (1 秒以内, エンジンなし)。
    Task 317: 元の確かめ (ポンダーあり・1 スレッドの仕組み) は PONDER = True, THREADS = 1 にして流し, 最後に戻して
    この写しの確かめ (selftest_317) を流す。"""
    global PONDER, THREADS, SLOTS10, ARMS, REGISTERED, NPS_FLOOR, LOADTEST
    keep = (PONDER, THREADS, SLOTS10, ARMS, REGISTERED, NPS_FLOOR, LOADTEST)
    # 元の確かめは, 元 (Task 313) の登録の値で流す (10 枠, 腕 C, 置換表 256, 読む速さの線なし)
    PONDER, THREADS, NPS_FLOOR = True, 1, None
    SLOTS10 = [[4, 5], [6, 7], [8, 9], [10, 11], [16, 17], [18, 19], [20, 21], [22, 23], [24, 25], [26, 27]]
    ARMS = ARMS_313
    REGISTERED = {"A": dict(COMMON, pairs=400, hash_mb=256)}
    LOADTEST = {k: v for k, v in dict(LOADTEST, pairs=10, hash_mb=256).items() if k != "threads"}
    try:
        selftest_inherited(quick)
    finally:
        PONDER, THREADS, SLOTS10, ARMS, REGISTERED, NPS_FLOOR, LOADTEST = keep
    if not quick:
        selftest_317()


def selftest_inherited(quick=False):
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="t288_selftest_"))
    fake = tmp / "fake.py"
    fake.write_text(FAKE)

    def args(**kw):
        d = dict(out=str(tmp / "o"), scale=0.01, max_plies=40, hash_mb=16, eval_dir="x", engine="x",
                 arm_opening=50, arm_plies=10, opening_plies=4)
        d.update(kw)
        return argparse.Namespace(**d)

    def specs(mode_arm, mode_base, delay_arm=5, delay_base=5, plies=10):
        def spec(opening, mode, delay):
            return {"argv": [sys.executable, "-B", str(PROXY), "--plies", str(plies), "--opening", str(opening), "--normal", "100",
                             "--", sys.executable, str(fake), mode, str(delay)], "cwd": str(tmp),
                    "options": engine_options(0.01, "x", 16)}
        return {"arm": spec(50, mode_arm, delay_arm), "base": spec(100, mode_base, delay_base)}

    # 0. 出だしの一覧 (棋譜から) と, 重みつきの引き方。偽の小さな棋譜で確かめる (本物の棋譜は読まない)
    global POOL
    fb = tmp / "fakebook.db"
    fb.write_text("#YANEURAOU-DB2016 1.00\n")           # 定跡のファイルは sha256 を取るだけ (偽のエンジンは読まない)

    def csa_game(name, first, rates=(3700, 3650), n_moves=12, junk=""):
        b = cshogi.Board()
        lines = ["V2.2", "N+a", "N-b"] + [f"'{c}_rate:x:{r}" for c, r in zip(("black", "white"), rates) if r is not None]
        for i in range(n_moves):
            mv = b.move_from_usi(first[i]) if i < len(first) else sorted(b.legal_moves)[0]
            lines.append(("+" if b.turn == cshogi.BLACK else "-") + cshogi.move_to_csa(mv))
            b.push(mv)
        (tmp / "csa" / "20260101").mkdir(parents=True, exist_ok=True)
        (tmp / "csa" / "20260101" / f"{name}.csa").write_text("\n".join(lines) + "\n" + junk)
    la, lb = ["7g7f", "3c3d", "2g2f", "8c8d"], ["2g2f", "8c8d", "7g7f", "3c3d"]
    for i in range(3):
        csa_game(f"a{i}", la)
    csa_game("b0", lb)
    csa_game("low", la, rates=(3700, 3599))              # 片方が 3600 未満 → 数えない
    csa_game("norate", la, rates=(3700, None))           # レーティングがない → 読めない対局
    csa_game("short", la, n_moves=8)                     # 10 手に満たない → 読めない対局
    csa_game("at3600", lb, rates=(3600, 3600))           # ちょうど 3600 は数える
    (tmp / "csa" / "20260101" / "junk.csa").write_text("__import__('os').system('x')\n%TORYO\n")   # 棋譜でないテキスト → 読めない対局
    assert count_openings(tmp / "csa", 4) == ({" ".join(la): 3, " ".join(lb): 2}, 9, 6)
    assert count_openings(tmp / "csa", 2)[0] == {"7g7f 3c3d": 3, "2g2f 8c8d": 2}
    assert write_pool(tmp / "fakepool.json", tmp / "csa", 4) == (2, 5)
    first_sha = sha256(tmp / "fakepool.json")
    assert write_pool(tmp / "fakepool2.json", tmp / "csa", 4) == (2, 5) and sha256(tmp / "fakepool2.json") == first_sha   # 同じ棋譜 → 同じ中身
    assert load_pool(tmp / "fakepool.json", 4, first_sha) == first_sha and POOL == [(lb, 2), (la, 3)]     # 手順の文字列の順
    # 引き方: 種で決まる。局数を重みにして重複ありで引く (標準の random.Random(seed).choices と同じ列)。同じ出だしが何組も出る
    pl = schedule(4000, 7, 4)
    assert pl == schedule(4000, 7, 4) and pl != schedule(4000, 8, 4) and pl[:50] == schedule(50, 7, 4)
    assert [g[0]["opening_seed"] for g in pl] == random.Random(7).choices([0, 1], weights=[2, 3], k=4000)
    n_a = sum(g[0]["opening"] == la for g in pl)
    assert 0.57 < n_a / 4000 < 0.63 and {tuple(g[0]["opening"]) for g in pl} == {tuple(la), tuple(lb)}, n_a   # 重み 3 : 2
    assert all(g[0]["opening"] == g[1]["opening"] == POOL[g[0]["opening_seed"]][0] for g in pl)

    def pool_file(name, openings, plies=4, min_rate=MIN_RATE):
        (tmp / name).write_text(json.dumps({"min_rate": min_rate, "plies": plies, "openings": openings}))
        return tmp / name
    for bad_call in (lambda: load_pool(tmp / "fakepool.json", 6), lambda: load_pool(tmp / "fakepool.json", 4, "x"),
                     lambda: schedule(3, 1, 6),
                     lambda: load_pool(pool_file("b1.json", [["7g7f 3c3d 2g2f 8c8e", 1]])),            # 非合法な手
                     lambda: load_pool(pool_file("b2.json", [["7g7f 3c3d 2g2f", 1]])),                 # 手数が足りない
                     lambda: load_pool(pool_file("b3.json", [[" ".join(la), 0]])),                     # 局数 0
                     lambda: load_pool(pool_file("b4.json", [[" ".join(la), 1], [" ".join(lb), 1]])),  # 順でない
                     lambda: load_pool(pool_file("b5.json", [[" ".join(la), 1], [" ".join(la), 1]])),  # 同じ手順が 2 回
                     lambda: load_pool(pool_file("b6.json", [])),
                     lambda: load_pool(pool_file("b7.json", [[" ".join(la), 1]], min_rate=3000))):
        try:
            bad_call()
            raise AssertionError("通ってはいけない")
        except SystemExit:
            pass
    # 定跡の手の印: 本物のエンジン (wide-avxvnni-pgo) が定跡の手を返すときの bestmove の直前の info (11/21 に実際の出力で確かめた形)
    assert BOOK_INFO.match("info depth 0 multipv 1 score cp 44 nodes 0 nps 0 hashfull 0 time 10 pv 2g2f 8c8d")
    assert not BOOK_INFO.match("info depth 19 seldepth 22 multipv 1 score cp 80 lowerbound nodes 282408 nps 1568933 hashfull 2 time 180 pv 1d1e")
    assert not BOOK_INFO.match("info depth 5 multipv 30 score cp -177 nodes 0 nps 0 hashfull 0 time 0 pv 8g8f")     # 候補の一覧の行ではない
    book_line = ["info depth 0 multipv 1 score cp 44 nodes 0 nps 0 hashfull 0 time 10 pv 2g2f 8c8d"]
    assert is_book_reply(book_line, "bestmove 2g2f ponder 8c8d") and is_book_reply(book_line, "bestmove 2g2f")
    assert not is_book_reply(book_line, "bestmove win") and not is_book_reply(book_line, "bestmove resign")     # 宣言勝ち・投了は定跡の手ではない
    assert not is_book_reply([], "bestmove 2g2f") and not is_book_reply(book_line, "bestmove")
    # Task 301: 腕の設定は基準の設定と同じ (定跡の設定は足さない。腕と基準の違いはエンジンだけ)
    ob, oa_ = engine_options(0.2, "E", 256), arm_options(0.2, "E", 256, "/some/engine")
    assert oa_ == ob and book_options("/some/engine") == {} and ob["USI_OwnBook"] == "false" and ob["BookFile"] == "no_book"
    # このあとの割り当ての試し用に, 偽の一覧 (平手から無作為の NP 手, 違う手順 120 個, 局数 1〜5) を置く
    NP = COMMON["opening_plies"]
    fake_lines = {}
    for i in range(400):
        mv_ = make_opening(1000 + i, NP)
        if mv_ is not None and len(fake_lines) < 120:
            fake_lines.setdefault(" ".join(mv_), 1 + i % 5)
    assert len(fake_lines) == 120
    poolf = tmp / "poolf.json"
    poolf.write_text(json.dumps({"min_rate": MIN_RATE, "plies": NP, "openings": sorted(fake_lines.items())}, sort_keys=True) + "\n")
    load_pool(poolf, NP)
    if quick:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        print("t317_match selftest (quick) OK")
        return
    # 1. 割り当て: 組の 2 局で先後が入れ替わる。腕は先手・各 CPU を半分ずつ。同じ seed なら同じ (同じ出だしが 2 回出てもよい)
    plan = schedule(40, 284, NP)
    assert plan == schedule(40, 284, NP) and plan != schedule(40, 285, NP)
    assert all(g[0]["opening"] in [mv for mv, _ in POOL] and len(g[0]["opening"]) == NP for g in plan)
    flat = [g for games in plan for g in games]
    assert all(games[0]["arm_black"] != games[1]["arm_black"] and games[0]["arm_cpu"] != games[1]["arm_cpu"]
               and games[0]["opening"] == games[1]["opening"] for games in plan)
    assert sum(g["arm_black"] for g in flat) == 40 and sum(g["arm_cpu"] for g in flat) == 40
    combos = {(g["arm_black"], g["arm_cpu"]) for g in flat}
    assert len(combos) == 4, combos                       # 先後と CPU の 4 通りが全部出る
    assert position_key(["7g7f", "3c3d"]) == position_key(["7g7f", "3c3d"]) != position_key(["2g2f", "3c3d"])
    assert position_key(la) == position_key(lb)           # 手順が違っても同じ局面 (集計は局面でまとめる)
    # 2. 設定: 縮めた時計と本番の時計
    o1, o2 = engine_options(1, "E", 512), engine_options(0.2, "E", 256)
    assert (o1["MinimumThinkingTime"], o1["NetworkDelay"], o1["NetworkDelay2"], o1["RoundUpToFullSecond"]) == ("2000", "120", "1120", "true")
    assert (o2["MinimumThinkingTime"], o2["NetworkDelay"], o2["NetworkDelay2"], o2["RoundUpToFullSecond"]) == ("400", "24", "224", "false")
    assert o1["USI_Ponder"] == "true" and o1["Threads"] == "1" and "SlowMover" not in o1
    # 本番の設定の作り方と, 時間と資源のほかは同じ値
    if GEN_CONFIG.exists():
        sys.path.insert(0, str(GEN_CONFIG.parent))
        import gen_config
        prod = {n: v for n, _, v in gen_config.ENGINE_OPTIONS}
        for k, v in o1.items():
            if k in ("Threads", "USI_Hash", "EvalDir"):
                continue
            assert prod[k] == v, (k, prod[k], v)
        assert set(prod) == set(o1) - {"Threads", "USI_Hash"}
    else:
        print("t317_match selftest: 本番の設定の作り手 (gen_config.py) が無いので, 本番の設定との照らしを飛ばした", flush=True)
    # 3. 評価値の読み取り
    assert score_of(["info depth 3 score cp -45 pv x", "info string foo"]) == -45
    assert score_of(["info score mate -3"]) == -30000 and score_of(["info score mate 5"]) == 30000 and score_of([]) is None
    # 4. 先読みが当たる対局 (同じ偽エンジンどうし): 千日手で終わる。ponderhit が出る。中継が手数で SlowMover を替える
    (tmp / "o" / "usi").mkdir(parents=True)
    g = dict(plan[0][0]); g["opening"] = []
    row = play(g, args(), (None, None), specs("same", "same"))
    assert row["result"] == "draw" and row["reason"] == "sennichite", row
    assert sum(row["ponder_hit"]) >= 8 and sum(row["ponder_miss"]) == 0, row
    assert all(s in (12, 34) for side in row["score_cp"] for s in side)
    assert all(len(row["used_ms"][i]) == len(row["remain_ms"][i]) == len(row["score_cp"][i]) for i in (0, 1))
    # 5. 先読みが外れる対局: stop → 捨てる bestmove → 読み直し。手はずれない (全部が合法手で, 千日手まで進む)
    g = dict(plan[0][1]); g["opening"] = []; g["game_id"] = "miss"
    row = play(g, args(), (None, None), specs("wrong", "wrong"))
    assert row["reason"] == "sennichite" and sum(row["ponder_miss"]) >= 8 and sum(row["ponder_hit"]) == 0, row
    # 6. 中継が腕にだけ序盤の値を送る (10 手目まで 50, 11 手目から 100。今の設定の側は 100 だけ)
    g = dict(plan[1][0]); g["game_id"] = "sm"; g["opening"] = list(la)
    row = play(g, args(max_plies=30), (None, None), specs("same", "same"))
    assert row["plies"] >= 14, row
    seen = {"arm": [], "base": []}
    for name in seen:
        for p in (tmp / "o" / "usi").glob(f"sm_{name}_*.usi.log"):
            for line in p.read_text().splitlines():
                m = re.search(r"info string SM ply=(\d+) value=(\S+)", line)
                if m:
                    seen[name].append((int(m[1]), m[2]))
    assert seen["arm"] and seen["base"]
    assert all(v == ("50" if ply <= 10 else "100") for ply, v in seen["arm"]), seen["arm"]
    assert any(ply <= 10 for ply, _ in seen["arm"]) and any(ply > 10 for ply, _ in seen["arm"])
    assert all(v == "100" for _, v in seen["base"]), seen["base"]
    # 6b. 最初の 4 手は決めた手: エンジンには普通に考えさせ (go, 先読みなし), 時間を引き, 返った手は捨てて決めた手を指す
    def sm_lines(gid):
        out_ = {"arm": [], "base": []}
        for name in out_:
            for p_ in (tmp / "o" / "usi").glob(f"{gid}_{name}_*.usi.log"):
                out_[name] += [(int(m_[1]), bool(m_[2])) for m_ in re.finditer(r"info string SM ply=(\d+) value=\S+( ponder)?", p_.read_text())]
        return out_
    g = dict(plan[1][0]); g["game_id"] = "fx"; g["opening"] = list(la); g["arm_black"] = True
    row = play(g, args(max_plies=30), (None, None), specs("same", "same", delay_arm=40, delay_base=40))
    assert row["moves"].split()[:4] == la and row["plies"] >= 12 and row["result"] != "INVALID", row
    assert row["forced_plies"] == 4 and row["opening_plies"] == 0 and row["opening"] == " ".join(la)
    # 偽のエンジンは 5i5h / 5a5b を行き来する手を返す: 返した手は記録に残り, 盤には決めた手が指されている
    assert row["forced_reply"] == [["5i5h", "5i5h"], ["5a5b", "5a5b"]], row["forced_reply"]
    # 時計は初手から: 消費と残りの列は初手のぶんから入り, 決めた手の間も考えた時間 (腕 20 ms, 基準 40 ms) が引かれている
    n_b, n_w = (row["plies"] + 1) // 2, row["plies"] // 2
    assert [len(row[k][0]) for k in ("used_ms", "charged_ms", "remain_ms", "score_cp", "book_move")] == [n_b] * 5
    assert [len(row[k][1]) for k in ("used_ms", "charged_ms", "remain_ms", "score_cp", "book_move")] == [n_w] * 5
    assert all(u >= 15 for u in row["used_ms"][0][:2]) and all(u >= 35 for u in row["used_ms"][1][:2]), row["used_ms"]
    assert row["remain_ms"][0][0] == round(3000 + 100 - row["charged_ms"][0][0], 1)
    assert opening_charged(row, 0, 4) == sum(row["charged_ms"][0][:2]) and opening_charged(row, 1, 4) == sum(row["charged_ms"][1][:2])
    # その間は go ponder を送らない: 先読みは, 5 手目を指したあと (7 手目の局面) から。1〜4 手目の go は普通の go
    sm = sm_lines("fx")
    assert [x for x in sm["arm"] if x[0] <= 5] == [(1, False), (3, False), (5, False)], sm["arm"]
    assert [x for x in sm["base"] if x[0] <= 6] == [(2, False), (4, False), (6, False)], sm["base"]
    assert any(pd for _, pd in sm["arm"]) and all(ply >= 7 for ply, pd in sm["arm"] + sm["base"] if pd)
    assert row["ponder_hit"][0] + row["ponder_miss"][0] == n_b - 3 and not any(row["book_move"][0] + row["book_move"][1])
    # 決めた手の間でも, 投了・時間切れ・非合法手は差し替えより先に普通に裁定する
    g = dict(g, game_id="fx_resign")
    row = play(g, args(), (None, None), specs("resign", "same"))
    assert row["reason"] == "resign" and row["result"] == "base" and row["plies"] == 0 and row["forced_reply"] == [[], []], row
    g = dict(g, game_id="fx_resign2", arm_black=False)
    row = play(g, args(), (None, None), specs("resign", "same"))
    assert row["reason"] == "resign" and row["result"] == "base" and row["moves"] == "7g7f" and row["forced_reply"] == [["5i5h"], []], row
    g = dict(g, game_id="fx_tf", arm_black=True)
    row = play(g, args(), (None, None), specs("same", "same", delay_arm=8000))      # 腕 (先手) は初手に 4 秒かかる: 3.1 秒の締め切りで時間切れ
    assert row["reason"] == "time_forfeit" and row["result"] == "base" and row["plies"] == 0 and row["used_ms"][0] == [3100.0], row
    assert row["book_move"] == [[False], []] and row["score_cp"] == [[None], []]
    # 7. 時間切れ: 遅い側が負ける (持ち時間 3 秒 + 0.1 秒, 腕が 1 手 4 秒)
    g = dict(plan[2][0]); g["game_id"] = "tf"; g["opening"] = []
    row = play(g, args(), (None, None), specs("same", "same", delay_arm=8000))      # 腕は SlowMover 50 で 4 秒
    assert row["reason"] == "time_forfeit" and row["result"] == "base", row
    assert all(len(row["used_ms"][i]) == len(row["remain_ms"][i]) == len(row["score_cp"][i]) for i in (0, 1)), row
    assert row["score_cp"][0 if row["arm_black"] else 1] == [None]            # 返事のなかった手は評価値 None で残る
    assert all(len(row["charged_ms"][i]) == len(row["used_ms"][i]) for i in (0, 1))
    assert row["used_ms"][0 if row["arm_black"] else 1] == [3100.0]            # 締め切り (3 秒 + 0.1 秒) ちょうどを消費とする
    # 8. エンジンが起動しない: INVALID
    g = dict(plan[2][1]); g["game_id"] = "inv"
    bad = specs("same", "same"); bad["arm"] = dict(bad["arm"], argv=[sys.executable, "-c", "import sys; sys.exit(1)"])
    row = play(g, args(), (None, None), bad)
    assert row["result"] == "INVALID" and row["arm_score"] is None, row
    # 8b. 中継の先のエンジンが対局の途中で落ちる: 時間切れではなく INVALID (中継が終わって, 実行役に伝わる)
    g = dict(plan[3][1]); g["game_id"] = "crash"; g["opening"] = []
    t0 = time.monotonic()
    row = play(g, args(scale=0.2), (None, None), specs("crash", "same"))      # 持ち時間 60 秒: 待ち続けたら 60 秒かかる
    assert row["result"] == "INVALID" and row["reason"] == "engine_error" and time.monotonic() - t0 < 20, row
    # 8c. 待ち: 締め切りのあとに「終わった」が届いても EngineError (時間切れと取り違えない)。遅い bestmove は採らない
    class _P:
        def __init__(self, rc):
            self.rc = rc

        def poll(self):
            return self.rc
    e = Engine.__new__(Engine)
    e.q, e.p = queue.Queue(), _P(None)
    now = time.monotonic_ns()
    e.q.put((now + int(0.3e9), None))                       # 締め切り (0.1 秒) を過ぎた時刻の「終わった」
    try:
        e.wait("bestmove", 0.1, now, grace=0.2)
        raise AssertionError("落ちたのに例外が出ない")
    except CM.EngineError:
        pass
    e.q = queue.Queue(); e.q.put((now + int(0.3e9), "bestmove 7g7f"))   # 締め切りのあとの bestmove
    try:
        e.wait("bestmove", 0.1, now, grace=0.2)
        raise AssertionError("遅い bestmove を採った")
    except TimeoutError:
        pass
    # 締め切りのあとの info に続いて「終わった」が届いていたら, 時間切れではなく異常
    e.q = queue.Queue(); e.p = _P(None)
    now = time.monotonic_ns()
    threading.Timer(0.15, lambda: e.q.put((time.monotonic_ns(), "info late"))).start()
    threading.Timer(0.25, lambda: e.q.put((time.monotonic_ns(), None))).start()
    try:
        e.wait("bestmove", 0.1, now, grace=0.4)
        raise AssertionError("落ちたのに時間切れ")
    except CM.EngineError:
        pass
    # もう届いている「終わった」は, 待ちを抜ける間際でも見落とさない (締め切りと grace を過ぎてから呼ばれた形)
    e.q = queue.Queue(); e.p = _P(None)
    now = time.monotonic_ns() - int(2e9)
    e.q.put((now + int(1.2e9), "info late")); e.q.put((now + int(1.3e9), None))
    try:
        e.wait("bestmove", 1.0, now, grace=0.1)
        raise AssertionError("落ちたのに時間切れ")
    except CM.EngineError:
        pass
    e.q = queue.Queue(); e.q.put((1, "info")); assert e.gone() is False
    e.q.put((1, "info")); e.q.put((2, None)); assert e.gone() is True
    e.q = queue.Queue(); e.p = _P(0); assert e.gone() is True; e.p = _P(None)
    # 締め切りまでに受けた bestmove は, 届くのが締め切りのあとになっても採る (読み手がログを書く間に締め切りを過ぎた場合)
    e.q = queue.Queue()
    now = time.monotonic_ns()
    threading.Timer(0.2, lambda: e.q.put((now + int(0.05e9), "bestmove 2g2f"))).start()   # 受けた時刻 0.05 秒, 届くのは 0.2 秒後
    assert e.wait("bestmove", 0.1, now, grace=0.5)[1] == "bestmove 2g2f"
    # 締め切りのあとに info が続いても (先読み中のエンジン), grace で抜けて時間切れ
    e.q = queue.Queue()
    now = time.monotonic_ns()
    for i in range(1, 60):
        threading.Timer(0.02 * i, lambda: e.q.put((time.monotonic_ns(), "info x"))).start()
    t0 = time.monotonic()
    try:
        e.wait("bestmove", 0.1, now, grace=0.3)
        raise AssertionError("時間切れにならない")
    except TimeoutError:
        assert time.monotonic() - t0 < 1.0
    time.sleep(1.0)
    e.q = queue.Queue(); e.p = _P(1)                         # 何も届かないが, プロセスは終わっている
    try:
        e.wait("bestmove", 0.05, None, grace=0.1)
        raise AssertionError("終わっているのに時間切れ")
    except CM.EngineError:
        pass
    e.q = queue.Queue(); e.p = _P(None)
    t = time.monotonic_ns(); e.q.put((t, "info x")); e.q.put((t, "bestmove 7g7f ponder 3c3d"))
    assert e.wait("bestmove", 5, t)[1:] == ("bestmove 7g7f ponder 3c3d", ["info x"])
    # 8c2. 外の相手の設定: FV_SCALE は送らない (エンジンの既定)。AobaNNUE は下限 1000 と, 秒への切り上げの設定なし
    ot, oa = opponent_options("tanuki", 0.2, "E", 256), opponent_options("aoba", 0.2, "E", 256)
    assert "FV_SCALE" not in ot and "FV_SCALE" not in oa and ot["MinimumThinkingTime"] == "400" and ot["RoundUpToFullSecond"] == "false"
    assert oa["MinimumThinkingTime"] == "1000" and "RoundUpToFullSecond" not in oa and oa["NetworkDelay2"] == "224"
    assert {k: v for k, v in ot.items()} == {k: v for k, v in engine_options(0.2, "E", 256).items() if k != "FV_SCALE"}
    # 8c3. USI のログが書けない: 例外は出さず, 全体を止める合図と記録。片付け (子を止める) は最後まで進む
    class _BadLog:
        def write(self, _x):
            raise OSError(28, "No space left on device")

        def close(self):
            pass
    e = Engine(specs("same", "same")["arm"], tmp / "o" / "usi" / "badlog.usi.log")
    e.log.close(); e.log = _BadLog()
    assert not LOG_FAIL and not STOP.is_set()
    e.send("isready")                                       # ログへの書き込みが失敗する
    assert LOG_FAIL and STOP.is_set() and e.wait("readyok", 10)[1] == "readyok"     # 受信は止まらない
    e.close()
    assert e.p.poll() is not None and CHILDREN == []        # quit のログが書けなくても, 子は止まっている
    LOG_FAIL.clear(); STOP.clear()
    try:
        Engine(specs("same", "same")["arm"], tmp / "no_such_dir" / "x.usi.log")      # ログのファイルが作れない
        raise AssertionError("作れないのに進んだ")
    except CM.EngineError:
        assert LOG_FAIL and STOP.is_set()
    LOG_FAIL.clear(); STOP.clear()
    # 8c4. 反則が確定したら, 証拠を書く前・片付けの前に, 全体を止める合図が立つ
    seen_stop = []
    real_record = globals()["record_foul"]
    globals()["record_foul"] = lambda *a_, **k_: (seen_stop.append(STOP.is_set()), real_record(*a_, **k_))[1]
    g = dict(plan[5][0]); g["game_id"] = "foulstop"; g["opening"] = []
    row = play(g, args(), (None, None), specs("illegal", "same"))
    globals()["record_foul"] = real_record
    assert row["foul"] and seen_stop == [True] and invalid_marker(tmp / "o"), (row, seen_stop)
    STOP.clear()
    g = dict(plan[5][1]); g["game_id"] = "foulfixed"; g["opening"] = list(la); g["arm_black"] = True      # 決めた手の間の非合法手も反則
    row = play(g, args(), (None, None), specs("illegal", "same"))
    assert row["foul"] and row["reason"] == "illegal_move" and row["result"] == "base" and row["plies"] == 0, row
    STOP.clear()
    import shutil as _sh
    _sh.rmtree(tmp / "o" / "fouls")
    # 8d. 事前登録の値との照らし
    # Task 312: 腕ごとの登録 (ARMS)。W1L で照らし, 腕を取り違えたら (別の腕の評価関数・エンジン・時計・種) 通らない
    w1l = ARMS["C"]          # Task 313: 登録の腕は C だけ (変数の名前は元のまま)
    regA = dict(REGISTERED["A"], arm_id="C", scale=w1l["scale"], seed=w1l["seed"])
    ok = (regA, [tuple(x) for x in SLOTS10], w1l["engine_sha"], w1l["eval_sha"], w1l["book_sha"], OPENINGS_SHA, w1l["arm_eval_sha"])
    assert check_registered("A", *ok) == []
    assert check_registered("A", dict(regA, pairs=1), *ok[1:]) and check_registered("A", dict(regA, scale=0.05), *ok[1:])
    assert check_registered("A", dict(regA, pairs=200), *ok[1:]) and check_registered("A", dict(regA, scale=0.1), *ok[1:])
    assert check_registered("A", dict(regA, opening_plies=6), *ok[1:]) and check_registered("A", regA, [(1, 29)], *ok[2:])
    assert check_registered("A", *ok[:2], "x", *ok[3:]) and check_registered("A", *ok[:3], "x", *ok[4:])
    assert check_registered("A", *ok[:4], "x", *ok[5:]) and check_registered("A", *ok[:5], "x", ok[6])
    assert check_registered("A", *ok[:6], "x") and check_registered("A", *ok[:6])
    assert check_registered("A", dict(regA, arm_id="X1L"), *ok[1:]) and check_registered("A", dict(regA, arm_id="nope"), *ok[1:])
    assert check_registered("A", dict(regA, seed=2031500950), *ok[1:])          # 種が違う (試しの種)
    assert set(REGISTERED) == {"A"} and REGISTERED["A"] == dict(pairs=400, hash_mb=256, opening_plies=4,
                                                                max_plies=512, max_invalid=20, arm_plies=40, arm_opening=100)
    assert sorted(ARMS) == ["C"] and loadtest_seed(ARMS["C"]) == 2031500950 and ARMS["C"]["scale"] == 0.2
    assert ARMS["C"]["engine_sha"] == _E["f_hp512"] and ARMS["C"]["book_sha"] == _E["f_sf1536"]
    assert ARMS["C"]["eval_sha"] == _N["ADOPT"] and ARMS["C"]["arm_eval_sha"] == _N["T313"]
    assert len(set(_E.values())) == len(_E) and all(len(v) == 64 for v in _E.values())
    assert len(set(_N.values())) == len(_N) and all(len(v) == 64 for v in _N.values())
    # Task 313 §3.2: 時間切れの割合では止まらない (50% でも 100% でも旗が立たず, 上限は上げられない)
    assert TIMEOUT_RATE == 1.0 and pause_limits(20)["timeouts"] == 1.0
    _st = {"done": 100, "timeouts": 50, "invalid": 0, "pin_moved": 0, "fouls": 0}
    assert blind_flags(dict(_st, ratio_at_40=None, ratio=None, excluded=0), "A", pause_limits(20), final=True) == ([], [])
    assert blind_flags(dict(_st, timeouts=100, ratio_at_40=None, ratio=None, excluded=0), "A", pause_limits(20),
                       final=True) == ([], [])          # k1 低: 戻り値そのものを照らす
    r1 = {"args": dict(regA, stage="A"), "options": {"a": 1}, "clock_ms": [1, 2]}
    assert run_condition_sha(r1) == run_condition_sha(dict(r1, resumed=["x"], head="y"))  # 条件でない欄は効かない
    assert run_condition_sha(r1) != run_condition_sha(dict(r1, clock_ms=[1, 3]))
    for k_ in ("arm_options", "book_sha256", "openings_sha256"):                          # 腕の設定と定跡と出だしの一覧も条件
        assert run_condition_sha(r1) != run_condition_sha(dict(r1, **{k_: "x"})) and k_ in LOAD_KEYS
    # 8f. 書き込みは差し替え (途中の一時ファイルを残さない)
    write_atomic(tmp / "w.json", "{}\n")
    assert (tmp / "w.json").read_text() == "{}\n" and not list(tmp.glob("w.json.tmp*"))
    # 8g. 先読み中の側が, 相手の最後の手の前に落ちる: 勝敗が付く終わり方でも INVALID
    #     ("pdie": 2 回目の先読みで落ちる。相手は 1 手 0.3 秒かけるので, 落ちたあとに局が進む)
    g = dict(plan[4][0]); g["game_id"] = "pdie"; g["opening"] = []
    row = play(g, args(), (None, None), specs("pdie", "same", delay_base=300))
    assert row["result"] == "INVALID" and row["reason"] == "engine_error", row
    # 8h. 勝敗を見ない点検と旗
    def br(i, reason="resign", result="arm", pin_ok=True, arm_ms=1000, base_ms=2000, pair=None, foul=False):
        return {"game_id": f"g{i}", "pair": i if pair is None else pair, "seq": i + 1, "result": result, "reason": reason,
                "arm_black": True, "opening_plies": 4, "foul": foul,
                "charged_ms": [[arm_ms] * 30, [base_ms] * 30], "used_ms": [[9] * 30, [9] * 30],
                "pin": [["16", 0], ["17", 0 if pin_ok else 19]], "pin_want": ["16", "17"]}
    lim = pause_limits(20)
    rows_ = [br(i) for i in range(40)]
    st_ = blind_state(rows_, 40)
    assert st_["ratio"] == 0.5 == st_["ratio_at_40"] and st_["usable"] == 40 and st_["opening_ms"] == {"arm": 18000, "base": 36000}
    assert blind_flags(st_, "A", lim, final=True) == ([], [])
    assert blind_state(rows_[:39], 40)["ratio_at_40"] is None
    # 40 局の時点の比は, 終わった順の最初の 40 個で決まり, あとの局では変わらない (途中で止まっても, 記録から同じ値になる)
    slow40 = [br(i, arm_ms=1800) for i in range(40)]
    later = slow40 + [br(100 + i, arm_ms=100) for i in range(200)]
    s40, s240 = blind_state(slow40, 40), blind_state(later, 40)
    assert s40["ratio_at_40"] == s240["ratio_at_40"] == 0.9 and s240["ratio"] < 0.85
    # 腕の序盤の消費が基準の 85% を超えていても (0.9), 止める条件にはしない (Task 284 の見張りは外した。比は記述だけ)
    assert blind_flags(s240, "A", lim) == ([], []) and blind_flags(s240, "test", lim) == ([], [])
    assert blind_flags(s40, "A", lim, final=True) == ([], []) and s240["seq_at_40"] == 40
    # 例: 40 番の局の記録が遅れ, 41 番が先に記録された。40 番が届くまでは確定させない。届いたあとは終わった順の比で決まる
    fast, slow_ = [br(i, arm_ms=1600) for i in range(39)], br(39, arm_ms=100)
    early = blind_state(fast + [br(40, arm_ms=3000)], 40)          # 記録済み 40 個 (1〜39 番と 41 番)
    assert early["seq_at_40"] == 41 and blind_flags(early, "A", lim, at40_settled=False) == ([], [])
    full = blind_state(fast + [br(40, arm_ms=3000), slow_], 40)    # 40 番が届いた: 最初の 40 個は 1〜40 番
    assert full["seq_at_40"] == 40 and full["ratio_at_40"] == 0.8 and blind_flags(full, "A", lim) == ([], [])
    assert blind_state(list(reversed(later)), 40)["ratio_at_40"] == 0.9                    # 読み込む順には依らない
    # 反則は無効
    assert blind_flags(blind_state(rows_ + [br(99, reason="illegal_move")], 40), "A", lim)[0]
    # 終わりの比は, 使えない局を含む組を除いて数える
    pr = [br(i, pair=i // 2) for i in range(8)] + [br(8, pair=4, arm_ms=9000), br(9, "engine_error", "INVALID", pair=4)]
    assert blind_state(pr, 40)["ratio"] == 0.5 and blind_state(pr, 40)["in_ok_pairs"] == 8 and blind_state(pr, 40)["usable"] == 9
    # 反則と異常が同じ局で起きても, 反則は数える
    assert blind_state([br(0, "engine_error", "INVALID", foul=True)], 40)["fouls"] == 1
    # 止まって調べる旗と, 確かめたあとの上限
    _tr = TIMEOUT_RATE                    # Task 313: 旗の仕組みは元の上限 2% で確かめる (この写しの上限 1.0 は上の 8d で確かめた)
    globals()["TIMEOUT_RATE"] = 0.02
    lim = pause_limits(20)
    mv = blind_state(rows_ + [br(50 + i, pin_ok=False) for i in range(11)] + [br(70 + i, "engine_error", "INVALID") for i in range(10)], 40)
    assert mv["pin_moved"] == 11 and mv["invalid"] == 10 and mv["usable"] == 40 and len(blind_flags(mv, "A", lim)[1]) == 1
    tf = blind_state(rows_[:39] + [br(99, reason="time_forfeit")], 40)
    assert len(blind_flags(tf, "A", lim)[1]) == 1
    assert blind_flags(blind_state(rows_[:38] + [br(99, reason="time_forfeit")], 40), "A", lim) == ([], [])   # 39 局ではまだ見ない
    # 除いた局の上限だけ上げても, 時間切れの旗は消えない (確かめた旗だけ)
    both = blind_state(rows_[:38] + [br(98, reason="time_forfeit"), br(99, reason="time_forfeit")]
                       + [br(200 + i, pin_ok=False) for i in range(21)], 40)
    assert len(blind_flags(both, "A", lim)[1]) == 2
    assert len(blind_flags(both, "A", pause_limits(20, {"excluded": 40}))[1]) == 1
    assert blind_flags(both, "A", pause_limits(20, {"excluded": 40, "timeouts": 0.05}))[1] == []
    assert pause_limits(20, {"excluded": 5, "timeouts": 0.001}) == {"excluded": 20, "timeouts": 0.02}       # 下げることはできない
    # 上限の入力: 局数は 0 以上の整数, 割合は 0 より大きく 1 以下 (3% のつもりの 3 や, inf は断る)
    assert parse_ack("excluded=40") == ("excluded", 40) and parse_ack("timeouts=0.03") == ("timeouts", 0.03)
    for bad_kv in ("timeouts=3", "timeouts=0", "timeouts=inf", "timeouts=nan", "timeouts=-0.1", "timeouts=1e-2", "excluded=inf",
                   "excluded=-1", "excluded=1.5", "excluded=", "other=1", "excluded"):
        try:
            parse_ack(bad_kv)
            raise AssertionError("通ってはいけない: " + bad_kv)
        except ValueError:
            pass
    for bad_acks in ({"timeouts": 3}, {"excluded": float("inf")}, {"excluded": 1.5}, {"timeouts": "0.1"}, {"excluded": True}):
        try:
            pause_limits(20, bad_acks)
            raise AssertionError("通ってはいけない")
        except ValueError:
            pass
    # 時計の余裕の試しの合否と, 段 A の前の照らし
    def lrow(k, t0=1000.0, t1=1360.0, **kw):
        r_ = br(k, **kw)
        r_.update(slot=SLOTS10[k], remain_ms=[[300, 250, 5000], [4000, 260, 3000]], wall_s=370.0, play_start=t0, play_end=t1, run_id="r",
                  pin=[[str(SLOTS10[k][0]), 0], [str(SLOTS10[k][1]), 0]], pin_want=[str(SLOTS10[k][0]), str(SLOTS10[k][1])])
        return r_
    lt = [lrow(k) for k in range(10)]
    mg = margin(lt)
    assert mg["ok"] and mg["all"]["min_ms"] == 250 and mg["all"]["moves"] == 60 and sum(v_["moves"] for k_, v_ in mg["by_board"].items() if k_ < 16) == 24
    assert mg["all_playing_together_s"] == 360.0 and not any(k in json.dumps(mg) for k in ('"score"', "result", "wdl"))

    def not_ok(rows__, key):
        m_ = margin(rows__)
        return m_["ok"] is False and m_["checks"][key] is False
    assert not_ok(lt[:9], "each_slot_played_one_game") and not_ok(lt[:9] + [lrow(8)], "each_slot_played_one_game")
    assert not_ok(lt[:9] + [lrow(9, t0=1243.0)], "played_together_120s")                 # 同時に対局していたのは 117 秒
    assert margin(lt[:9] + [lrow(9, t0=1240.0)])["ok"]                                   # 120 秒ちょうどは合格
    # Task 312: 時計 0.1 倍では, 同時の時間の線は 60 秒, 残りの線は 56 ms
    assert margin(lt[:9] + [lrow(9, t0=1243.0)], scale=0.1)["ok"] and not margin(lt[:9] + [lrow(9, t0=1301.0)], scale=0.1)["ok"]
    low56 = lrow(9); low56["remain_ms"] = [[60], [4000]]
    assert margin(lt[:9] + [low56], scale=0.1)["ok"] and not margin(lt[:9] + [low56])["ok"]
    no_t = lrow(9); no_t["play_start"] = None
    assert not_ok(lt[:9] + [no_t], "played_together_120s")
    other = lrow(9); other["run_id"] = "another"                                         # 別のプロセスの時刻とは比べない
    assert not_ok(lt[:9] + [other], "played_together_120s")
    # 上限を上げてよいのは, その旗が立っているときだけ
    def ack_ok(k, v, st__, lim__=None, total=2000):
        try:
            check_ack(k, v, st__, lim__ or pause_limits(20), total)
            return True
        except ValueError:
            return False
    assert not ack_ok("excluded", 2000, blind_state([], 40)) and not ack_ok("timeouts", 1.0, blind_state([], 40))   # 初回には上げられない
    assert ack_ok("excluded", 40, mv) and not ack_ok("excluded", 20, mv) and not ack_ok("excluded", 3000, mv)
    assert not ack_ok("timeouts", 0.05, mv) and ack_ok("timeouts", 0.05, tf) and not ack_ok("timeouts", 0.01, tf)
    assert not ack_ok("excluded", 40, tf) and not ack_ok("excluded", 60, mv, pause_limits(20, {"excluded": 40}))    # 上げたあとは, また当たるまで上げられない
    globals()["TIMEOUT_RATE"] = _tr
    lim = pause_limits(20)
    low = lrow(9); low["remain_ms"] = [[100], [4000]]
    assert not_ok(lt[:9] + [low], "min_remain_at_least_112ms") and margin(lt[:9] + [low])["by_board"][26]["below_112ms"] == 1
    assert not_ok(lt[:9] + [lrow(9, pin_ok=False)], "no_invalid_timeout_foul_pin") is False   # br の pin は lrow が上書きする
    pm = lrow(9); pm["pin"] = [["16-27", 19], ["27", 0]]
    assert not_ok(lt[:9] + [pm], "no_invalid_timeout_foul_pin") and not_ok([pm], "each_slot_played_one_game")
    assert not not_ok(lt[:9] + [lrow(9, reason="time_forfeit")], "no_invalid_timeout_foul_pin")   # Task 313: 時間切れでは落ちない
    tfz = lrow(9, reason="time_forfeit"); tfz["remain_ms"] = [[3000, -40], [4000]]               # 時間切れの局の残りは 0 か負
    assert margin(lt[:9] + [tfz])["checks"]["min_remain_at_least_112ms"] and margin(lt[:9] + [tfz])["ok"]   # Codex k2 中
    alltf = [dict(lrow(k, reason="time_forfeit"), remain_ms=[[3000, -40], [4000]]) for k in range(10)]
    assert margin(alltf)["checks"]["min_remain_at_least_112ms"] and not margin(alltf)["ok"]               # Codex k3 中 / 統計 k3 中
    two = lt[:8] + [dict(lrow(k, reason="time_forfeit"), remain_ms=[[3000, -40], [4000]]) for k in (8, 9)]
    three = lt[:7] + [dict(lrow(k, reason="time_forfeit"), remain_ms=[[3000, -40], [4000]]) for k in (7, 8, 9)]
    assert margin(two)["checks"]["timeouts_below_30pct"] and not margin(three)["checks"]["timeouts_below_30pct"]   # 2/10 合格, 3/10 不合格
    assert not_ok(lt[:9] + [lrow(9, foul=True)], "no_invalid_timeout_foul_pin")
    ld = tmp / "lt_ok"
    (ld / "games").mkdir(parents=True)
    cond = {"engine_sha256": "e", "eval_sha256": "v", "options": {"a": 1}, "clock_ms": [60000, 2000], "script_sha256": {"x": "y"},
            "slots": SLOTS10, "arm_options": {"a": 1, "b": 2}, "book_sha256": "b", "arm_eval_sha256": "ae", "openings_sha256": "o"}
    lt_args = dict(LOADTEST, arm_id="C", scale=ARMS["C"]["scale"], seed=loadtest_seed(ARMS["C"]))
    cond["args"] = {"arm_id": "C"}          # Task 312: 試しは腕ごと (段 A の meta の arm_id で照らす)
    (ld / "run.json").write_text(json.dumps(dict(cond, args=lt_args)))
    (ld / "plan.json").write_text(json.dumps(schedule(10, loadtest_seed(ARMS["C"]), NP)))
    lt_plan = schedule(10, loadtest_seed(ARMS["C"]), NP)

    def write_lt(which=0, **over):
        for f_ in (ld / "games").glob("*.json"):
            f_.unlink()
        for k, r_ in enumerate(lt):
            g_ = lt_plan[k][which]
            row_ = dict(r_, game_id=g_["game_id"], opening=" ".join(g_["opening"]), arm_black=g_["arm_black"],
                        arm_cpu=SLOTS10[k][g_["arm_cpu"]])
            row_.update(over)
            (ld / "games" / f"{g_['game_id']}.json").write_text(json.dumps(row_))
    write_lt()
    assert check_loadtest(ld, cond) == []
    (ld / "RUNNING").write_text("pid=1\n")                                              # 後片付けなしで終わった印が残る試しは通らない
    assert unclean(ld) and any("RUNNING" in x for x in check_loadtest(ld, cond))
    os.unlink(ld / "RUNNING")
    # 外の相手との測定: 登録の形 (20 組 40 局) でなければ勝率を出さない
    yplan = schedule(20, YARDSTICK["seed"], NP)
    yrows = [dict(br(i), game_id=g_["game_id"]) for i, g_ in enumerate(g2 for games in yplan for g2 in games)]
    yrun = {"args": dict(YARDSTICK, opponent="tanuki"), "opponent": {"name": "tanuki"}, "slots": SLOTS10}
    assert check_yardstick(yrun, yplan, yrows, tmp / "none") == []
    assert check_yardstick(yrun, yplan, yrows[:-1], tmp / "none") and check_yardstick(yrun, yplan[:1], yrows[:2], tmp / "none")
    assert check_yardstick({**yrun, "args": dict(yrun["args"], pairs=1)}, yplan, yrows, tmp / "none")
    assert check_yardstick(yrun, yplan, yrows[:-1] + [dict(yrows[-1], foul=True)], tmp / "none")
    (ld / "RUNNING").write_text("x"); assert any("RUNNING" in x for x in check_yardstick(yrun, yplan, yrows, ld)); os.unlink(ld / "RUNNING")
    write_lt(which=1)                                                                    # 各組の 2 局目を指した記録は通らない
    assert any("1 局目" in x for x in check_loadtest(ld, cond))
    write_lt(opening="7g7f 3c3d 2g2f 8c8d")                                              # 序盤が登録と違う
    assert any("序盤・先後・CPU" in x for x in check_loadtest(ld, cond))
    write_lt(arm_cpu=99)
    assert any("序盤・先後・CPU" in x for x in check_loadtest(ld, cond))
    write_lt()
    assert check_loadtest(ld, dict(cond, script_sha256={"x": "z"})) and check_loadtest(ld, dict(cond, clock_ms=[15000, 500]))
    assert check_loadtest(ld, dict(cond, arm_options={"a": 1})) and check_loadtest(ld, dict(cond, book_sha256="x"))
    assert check_loadtest(ld, dict(cond, openings_sha256="x")) and check_loadtest(ld, dict(cond, arm_eval_sha256="x"))
    assert check_loadtest(ld, dict(cond, args={"arm_id": "W2L"})) and check_loadtest(ld, dict(cond, args={"arm_id": "nope"}))
    assert check_loadtest(tmp / "no_such", cond)
    # 登録と違う試しは通らない: 腕の SlowMover が 100 でない, 段 A と同じ種, 別の割り当て, 各枠 1 局でない形, 「全部無効」の印
    for k_, v_ in (("arm_opening", 50), ("seed", ARMS["C"]["seed"]), ("arm_id", "W2L"), ("one_game_per_slot", False), ("scale", 0.05), ("pairs", 1),
                   ("opponent", "tanuki"), ("allow_any_cpu", True)):
        (ld / "run.json").write_text(json.dumps(dict(cond, args=dict(lt_args, **{k_: v_}))))
        assert check_loadtest(ld, cond), k_
    (ld / "run.json").write_text(json.dumps(dict(cond, args=lt_args)))
    (ld / "plan.json").write_text(json.dumps(schedule(10, ARMS["C"]["seed"], NP)))
    assert any("割り当て" in x for x in check_loadtest(ld, cond))
    (ld / "plan.json").write_text(json.dumps(schedule(10, loadtest_seed(ARMS["C"]), NP)))
    assert check_loadtest(ld, cond) == []
    assert record_foul(ld, "p00000g0", "x", "illegal_move 9a9i", ["7g7f"]) is True
    assert invalid_marker(ld) and any("no_invalid_run_marker" in x for x in check_loadtest(ld, cond))
    assert margin(lt, invalid_marker(ld))["ok"] is False and margin(lt)["ok"] is True
    os.unlink(ld / "fouls" / "p00000g0_x.json")
    (ld / "fouls" / "p00000g0_x.json.tmp123").write_text("{")                           # 書きかけの証拠も無効の根拠
    assert invalid_marker(ld)
    os.unlink(ld / "fouls" / "p00000g0_x.json.tmp123")
    os.rmdir(ld / "fouls")
    (ld / "fouls").write_text("not a directory")                                         # 証拠の置き場所が作れない → 印に書く。例外は出さない
    assert record_foul(ld, "p00001g0", "x", "illegal_move 9a9i", []) is True and invalid_marker(ld)
    assert "証拠は書けなかった" in (ld / "INVALID_RUN").read_text()
    os.unlink(ld / "fouls"); os.unlink(ld / "INVALID_RUN")
    assert record_foul(tmp / "no_such_dir" / "deeper", "p0", "x", "illegal_move", []) is False   # どこにも書けない → False (ログに出す)
    (ld / "INVALID_RUN").write_text("x\n")
    assert invalid_marker(ld) == "x" and check_loadtest(ld, cond)
    os.unlink(ld / "INVALID_RUN")
    assert invalid_marker(ld) is None
    os.unlink(ld / "games" / "p00009g0.json")
    assert check_loadtest(ld, cond)                                                      # 9 枠しか指していない試しでは始めない
    # 9. 記録の読み書きと, 終わった局を飛ばすこと
    (tmp / "o" / "games").mkdir()
    for games in plan[:3]:
        for gg in games:
            write_row(tmp / "o", {"game_id": gg["game_id"], "result": "draw"})
    assert set(load_rows(tmp / "o")) == {gg["game_id"] for games in plan[:3] for gg in games}
    assert pin_state(2 ** 22 + 12345) is None                 # ない PID は None
    # 9b. 起こしたものはグループごと止まる (中継の子のエンジンも)。片付けたあとは覚えていない
    e = Engine(specs("same", "same")["arm"], tmp / "o" / "usi" / "grp.usi.log")
    kid = int(Path(f"/proc/{e.p.pid}/task/{e.p.pid}/children").read_text().split()[0])
    assert os.getpgid(kid) == e.p.pid and e.p in CHILDREN
    kill_children()
    time.sleep(0.3)
    assert e.p.poll() is not None
    try:
        os.kill(kid, 0)
        raise AssertionError("エンジンが残った")
    except ProcessLookupError:
        pass
    e.close()
    assert e.p not in CHILDREN and CHILDREN == []
    # 9c. 止める合図が出ているときは, エンジンを起こしてもすぐ片付けて INVALID (記録はしない側の扱い)
    STOP.set()
    g = dict(plan[3][0]); g["game_id"] = "stopping"
    row = play(g, args(), (None, None), specs("same", "same"))
    STOP.clear()
    assert row["result"] == "INVALID" and CHILDREN == [], row
    # 10. エンジンの CPU と nice の読み取り (taskset で CPU を 1 個に固定した子)
    me = sorted(os.sched_getaffinity(0))[0]
    p = subprocess.Popen(["taskset", "-c", str(me), sys.executable, "-c",
                          "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(5)'])"])
    time.sleep(1.0)
    assert pin_state(p.pid) == [str(me), 0], pin_state(p.pid)
    p.kill()
    # 子 (エンジン) が終わっていて, 親 (中継) がまだ片付けていないとき: 置き場所は読めない扱い (= その局は異常になる)
    p = subprocess.Popen([sys.executable, "-c",
                          "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'pass']); time.sleep(5)"])
    time.sleep(1.5)
    assert pin_state(p.pid) is None
    p.kill()
    # 11. 実行役を端から端まで (偽のエンジン, 段は test): 終わった順の番号, 続きから, 各枠 1 局だけ, 反則で止まる, 上限の記録
    def wrapper(name, mode):
        w = tmp / name
        w.write_text(f"#!/bin/sh\nexec {sys.executable} {fake} {mode} 40\n")
        w.chmod(0o755)
        return str(w)
    (tmp / "ev").mkdir()
    (tmp / "ev" / "nn.bin").write_text("x")
    (tmp / "aev").mkdir()
    (tmp / "aev" / "nn.bin").write_text("arm")            # Task 312: 腕の評価関数 (基準と中身が違う)
    cpus = sorted(os.sched_getaffinity(0))[:4]

    def run_cli(out_, engine, *extra, slots=1):
        sl = [f"{cpus[2 * i]},{cpus[2 * i + 1]}" for i in range(slots)]
        r = subprocess.run([sys.executable, "-B", __file__, "run", "--out", str(out_), "--pairs", "3", "--seed", "77", "--scale", "0.01",
                            "--slots", *sl, "--engine", engine, "--eval-dir", str(tmp / "ev"), "--hash-mb", "16", "--max-plies", "40",
                            "--arm-engine", ARM_ENGINE[0], "--arm-eval-dir", str(tmp / "aev"), "--openings", str(poolf),
                            "--allow-any-cpu", "--threads", "2", *extra], capture_output=True, text=True, timeout=300)
        return r.returncode, r.stdout + r.stderr
    good = wrapper("good.sh", "same")
    ARM_ENGINE = [wrapper("arm.sh", "same")]          # Task 301: 腕のエンジン (偽のエンジン, 基準とは別のファイル)
    Path(ARM_ENGINE[0]).write_text(Path(ARM_ENGINE[0]).read_text() + "# arm\n")   # 基準と中身 (sha256) も違う
    rc, log = run_cli(tmp / "r1", good)
    assert rc == 0 and "T317_DONE" in log and log.count("T317_GAME") == 6, log
    assert not re.search(r"p0000\dg\d|sennichite|plies=", log)                    # 進みのログに局の名前・終わり方・手数を出さない
    rows1 = load_rows(tmp / "r1")
    # 条件の記録: 腕の設定 (定跡の設定つき) と, 定跡・序盤の局面の一覧の sha256。腕のエンジンにだけ定跡の設定が送られる
    run1 = json.loads((tmp / "r1" / "run.json").read_text())
    assert run1["book_sha256"] == sha256(ARM_ENGINE[0]) and run1["openings_sha256"] == sha256(poolf)
    # Task 312: 腕と基準の設定の違いは評価関数の置き場だけ。腕の評価関数の sha256 も記録する
    assert {k: v for k, v in run1["arm_options"].items() if run1["options"].get(k) != v} == {"EvalDir": str(tmp / "aev")}
    assert run1["arm_eval_sha256"] == sha256(tmp / "aev" / "nn.bin") != run1["eval_sha256"]
    sent = {n: "".join(p_.read_text() for p_ in (tmp / "r1" / "usi").glob(f"*_{n}_*.usi.log")) for n in ("arm", "base")}
    for gid_, r_ in rows1.items():                                                     # 腕が先手でも後手でも, 腕の席は腕のエンジン
        arm_log = "".join(p_.read_text() for p_ in (tmp / "r1" / "usi").glob(f"{gid_}_arm_*.usi.log"))
        base_log = "".join(p_.read_text() for p_ in (tmp / "r1" / "usi").glob(f"{gid_}_base_*.usi.log"))
        assert arm_log and base_log, gid_
        # Task 312: 腕の席にはいつも腕の評価関数, 基準の席には基準の評価関数 (腕が先手の局も)
        assert f"setoption name EvalDir value {tmp / 'aev'}" in arm_log and f"EvalDir value {tmp / 'ev'}\n" not in arm_log, gid_
        assert f"setoption name EvalDir value {tmp / 'ev'}" in base_log and "aev" not in base_log, gid_
    plan1 = json.loads((tmp / "r1" / "run.json").read_text())
    assert plan1["book_sha256"] == sha256(ARM_ENGINE[0]) != plan1["engine_sha256"]
    for side_ in ("arm", "base"):
        assert "setoption name USI_OwnBook value false" in sent[side_] and "USI_OwnBook value true" not in sent[side_]
    assert all(r["opening"].split() in [mv for mv, _ in POOL] and r["opening_plies"] == 0 and r["forced_plies"] == NP
               and r["moves"].split()[:NP] == r["opening"].split() and sum(map(len, r["forced_reply"])) == NP for r in rows1.values())
    # Task 301: どちらにも定跡の設定がないので, 定跡の手の印はどの局にも出ない
    for r in rows1.values():
        assert not any(r["book_move"][0]) and not any(r["book_move"][1]), r["book_move"]
    assert sorted(r["seq"] for r in rows1.values()) == [1, 2, 3, 4, 5, 6] and all(r["foul"] is False for r in rows1.values())
    assert all(r["pin"] == [[str(c), 0] for c in (r["pin_want"])] for r in rows1.values())
    rc, log = run_cli(tmp / "r1", good)                                              # もう一度: 指す局はない
    assert rc == 0 and "T317_GAME" not in log and "done=6" in log, log
    os.unlink(tmp / "r1" / "games" / "p00002g1.json")                               # 1 局欠けた形から続き: 番号は続きから
    rc, log = run_cli(tmp / "r1", good)
    rows1 = load_rows(tmp / "r1")
    seqs = [r["seq"] for r in rows1.values()]
    assert rc == 0 and log.count("T317_GAME") == 1 and len(set(seqs)) == 6 and rows1["p00002g1"]["seq"] == max(seqs), log
    if len(cpus) >= 4:
        rc, log = run_cli(tmp / "r2", good, "--one-game-per-slot", slots=2)         # 2 枠が 1 局ずつ (組の 1 局目だけ)
        assert rc == 3 and sorted(load_rows(tmp / "r2")) == ["p00000g0", "p00001g0"], log
    bad_engine = wrapper("bad.sh", "illegal")
    rc, log = run_cli(tmp / "r3", bad_engine)                                        # 反則 → 全部無効で止まる。続きも断る
    assert rc == 3 and "T317_ABORT" in log and "INVALID_RUN" in log, log
    assert invalid_marker(tmp / "r3") and len(list((tmp / "r3" / "fouls").glob("*.json"))) == 1     # 証拠のファイルが無効の根拠
    assert len(load_rows(tmp / "r3")) == 0                                           # 反則の局は fouls/ に残し, 対局の記録には入れない
    rc, log = run_cli(tmp / "r3", bad_engine)
    assert rc != 0 and "全部無効" in log and len(load_rows(tmp / "r3")) == 0, log      # 印があるので, 続きは断る
    # 後片付けなしで終わった印: 残っていると断り, --ack-unclean で続けられる。普通に終わると残らない
    assert not (tmp / "r1" / "RUNNING").exists()
    (tmp / "r1" / "RUNNING").write_text("pid=1 started=x\n")
    os.unlink(tmp / "r1" / "games" / "p00002g1.json")
    rc, log = run_cli(tmp / "r1", good)
    assert rc != 0 and "後片付けなし" in log and len(load_rows(tmp / "r1")) == 5, log
    rc, log = run_cli(tmp / "r1", good, "--ack-unclean")
    assert rc == 0 and len(load_rows(tmp / "r1")) == 6 and not (tmp / "r1" / "RUNNING").exists(), log
    # 対局の記録が書けない: その枠だけ落ちるのではなく, 全体が止まり, 印が残って次の起動を断る
    rc, log = run_cli(tmp / "r5", good, "--plan-only")
    (tmp / "r5" / "games").mkdir(exist_ok=True)
    os.chmod(tmp / "r5" / "games", 0o555)
    rc, log = run_cli(tmp / "r5", good, slots=2 if len(cpus) >= 4 else 1)
    os.chmod(tmp / "r5" / "games", 0o755)
    assert rc == 5 and "T317_ABORT" in log and "FATAL" in log and (tmp / "r5" / "RUNNING").exists(), log
    assert len(load_rows(tmp / "r5")) == 0
    rc, log = run_cli(tmp / "r5", good, slots=2 if len(cpus) >= 4 else 1)
    assert rc != 0 and "後片付けなし" in log, log
    # 読めない印は無効として扱う
    (tmp / "unread").mkdir(); (tmp / "unread" / "INVALID_RUN").mkdir()
    assert invalid_marker(tmp / "unread") and invalid_marker(tmp / "r4_none") is None
    rc, log = run_cli(tmp / "r4", good, "--plan-only")
    assert rc == 0 and "T317_PLAN_OK" in log and not (tmp / "r4" / "run.json").exists() and (tmp / "r4" / "plan.json").exists(), log
    rc, log = run_cli(tmp / "r1", good, "--ack-pause", "timeouts=3")                 # 3% のつもりの 3 は断り, 何も書かない
    assert rc != 0 and not (tmp / "r1" / "acks.json").exists(), log
    rc, log = run_cli(tmp / "r1", good, "--ack-pause", "excluded=6", "timeouts=0.5")  # 旗が立っていないのに上限は上げられない
    assert rc != 0 and "立っていない" in log and not (tmp / "r1" / "acks.json").exists(), log
    rc, log = run_cli(tmp / "r1", good, "--ack-pause", "bogus=1")
    assert rc != 0
    rc, log = run_cli(tmp / "r6", good, "--stage", "B")                               # 段 B は作らない (引数で断る)
    assert rc != 0 and not (tmp / "r6").exists(), log
    ARM_ENGINE[0] = wrapper("arm2.sh", "same") ; Path(ARM_ENGINE[0]).write_text(Path(ARM_ENGINE[0]).read_text() + "# other\n")
    rc, log = run_cli(tmp / "r1", good)                                              # 別の腕のエンジンでは続きを流せない
    ARM_ENGINE[0] = str(tmp / "arm.sh")
    assert rc != 0 and "条件が違う" in log and "book_sha256" in log, log
    pool2 = tmp / "pool2.json"; pool2.write_text(poolf.read_text() + "\n")
    rc, log = run_cli(tmp / "r1", good, "--openings", str(pool2))                     # 別の出だしの一覧でも流せない
    assert rc != 0 and "openings_sha256" in log, log
    kill_children()
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("t317_match selftest OK")


PERM_PAIRS = {("ADOPT", "ADOPTP"), ("T313", "T313P")}      # Task 317: 門で照らす (元の網, 並べ替えた写し)


def perm_same(ref, other):
    """Task 317 の門: 同じエンジンで元の網 (ref) と並べ替えた写し (other) を読んだ usi_probe の出力が, 局面ごとの欄
    (compare_probe.FIELDS: 局面・指し手・評価値・ノード数・深さ・読み筋の列の指紋) で全部同じか。頭の行は網の指紋だけが違い,
    その 2 つが登録の組 (_N) であること。エンジンも同じ。だめな理由の一覧を返す (空なら同じ)。"""
    sys.path.insert(0, str(REPO / "tools/yaneuraou_win"))
    import compare_probe as CP
    rh, rr, rf = CP.load(ref)
    h, r, f = CP.load(other)
    bad = [k for k in CP.HEAD_SAME if k != "nn_sha256" and h.get(k) != rh.get(k)]
    if h.get("engine_sha256") != rh.get("engine_sha256"):
        bad.append("engine_sha256")
    names = {v: k for k, v in _N.items()}
    if (names.get(rh.get("nn_sha256")), names.get(h.get("nn_sha256"))) not in PERM_PAIRS:
        bad.append("網の組が登録の (元, 並べ替えた写し) でない")
    if len(r) != len(rr) or not rr:
        bad.append(f"局面の数 {len(r)} != {len(rr)}")
    bad += [f"{i}:{k}" for i, (x, y) in enumerate(zip(rr, r)) for k in CP.FIELDS if x.get(k) != y.get(k)][:5]
    if rf.get("engine_rc") != 0 or f.get("engine_rc") != 0:
        bad.append("engine_rc")
    return bad


def selftest_317():
    """Task 317 の写しの確かめ (エンジンは偽のもの)。"""
    import tempfile
    import shutil
    # 1. 登録の値: 2 盤 (各 12 個, P の 6 本と E の 6 個, 重ならない, 0〜3 を含まない), 腕 M, 置換表 2,048, Threads 12, 400 組
    assert THREADS == 12 and PONDER is False
    assert SLOTS10 == [["4-9,16-21", "4-9,16-21"], ["10-15,22-27", "10-15,22-27"]]
    cs = [cpu_set(b[0]) for b in SLOTS10]
    assert all(len(c) == 12 and sum(x < 16 for x in c) == 6 and min(c) >= 4 and max(c) <= 27 for c in cs) and not set(cs[0]) & set(cs[1])
    assert all(cpu_spec(cpu_set(b[0])) == b[0] for b in SLOTS10) and cpu_spec([4, 5]) == "4-5" and cpu_spec([7, 4, 6, 20]) == "4,6-7,20"
    assert REGISTERED == {"A": dict(COMMON, pairs=400, hash_mb=2048, threads=12)}
    assert sorted(ARMS) == ["M"] and ARMS["M"]["scale"] == 0.1 and ARMS["M"]["seed"] == 2031700000 and loadtest_seed(ARMS["M"]) == 2031700950
    assert ARMS["M"]["engine_sha"] == _E["f_hp512"] and ARMS["M"]["book_sha"] == _E["f_sf1536"]
    assert ARMS["M"]["eval_sha"] == _N["ADOPTP"] and ARMS["M"]["arm_eval_sha"] == _N["T313P"]
    assert LOADTEST["pairs"] == 2 and LOADTEST["hash_mb"] == 2048 and LOADTEST["threads"] == 12 and LOADTEST["one_game_per_slot"]
    assert set(NPS_FLOOR) == {"f_hp512", "f_sf1536"} and BASE_MS * 0.1 == 30000 and INC_MS * 0.1 == 1000
    # 2. 設定: Threads 12, ポンダーなし。ほかは本番の設定と同じ (時間の定数は倍率 1 で比べる)
    o = engine_options(1, "E", 2048)
    assert o["Threads"] == "12" and o["USI_Ponder"] == "false" and o["USI_Hash"] == "2048"
    o01 = engine_options(0.1, "E", 2048)
    assert (o01["MinimumThinkingTime"], o01["NetworkDelay"], o01["NetworkDelay2"], o01["RoundUpToFullSecond"]) == ("200", "12", "112", "false")
    if GEN_CONFIG.exists():
        sys.path.insert(0, str(GEN_CONFIG.parent))
        import gen_config
        prod = {n: v for n, _, v in gen_config.ENGINE_OPTIONS}
        assert {k for k in o if k in prod and prod[k] != o[k]} == {"USI_Ponder", "EvalDir"} and set(prod) == set(o) - {"Threads", "USI_Hash"}
    else:
        print("t317_match selftest: 本番の設定の作り手 (gen_config.py) が無いので, 本番の設定との照らしを飛ばした", flush=True)
    # 3. 段 A の照らし: 登録どおりなら通り, Threads・盤・倍率・種・網が違えば断る
    m_ = ARMS["M"]
    regA = dict(REGISTERED["A"], arm_id="M", scale=m_["scale"], seed=m_["seed"])
    ok = (regA, [tuple(x) for x in SLOTS10], m_["engine_sha"], m_["eval_sha"], m_["book_sha"], OPENINGS_SHA, m_["arm_eval_sha"])
    assert check_registered("A", *ok) == []
    for bad_ in (dict(regA, threads=1), dict(regA, hash_mb=256), dict(regA, scale=0.2), dict(regA, seed=2031700950), dict(regA, pairs=200),
                 dict(regA, arm_id="C")):
        assert check_registered("A", bad_, *ok[1:]), bad_
    assert check_registered("A", regA, [("4-15", "4-15"), ("16-27", "16-27")], *ok[2:])
    assert check_registered("A", *ok[:3], _N["ADOPT"], *ok[4:]) and check_registered("A", *ok[:6], _N["T313"])
    # 4. nps の読み取りと, 局の記録からの中央値
    assert nps_of(["info depth 3 score cp 1 nodes 9 nps 1234 pv x", "info string nps 5"]) == 1234 and nps_of(["info depth 1 pv x"]) is None
    assert nps_of([]) is None and nps_of(["info nps x"]) is None
    r0 = {"arm_black": True, "nps": [[0, 5, 7, None, 9], [None]]}
    assert side_nps(r0, 0) == 7 and side_nps(r0, 1) is None and engine_of(r0, 0) == "f_sf1536" and engine_of(r0, 1) == "f_hp512"
    assert engine_of(dict(r0, arm_black=False), 0) == "f_hp512"
    # 5. 試しの合否の読む速さの線: 各局の各側の中央値が線以上なら通り, 1 つでも下 (か無い) なら落ちる
    def lrow(k, nps_arm=3_000_000, nps_base=5_000_000, arm_black=True):
        a_, b_ = [nps_arm] * 30, [nps_base] * 30
        return {"game_id": f"p{k:05d}g0", "pair": k, "seq": k + 1, "result": "draw", "reason": "sennichite", "arm_black": arm_black,
                "opening_plies": 0, "foul": False, "slot": SLOTS10[k], "remain_ms": [[300, 250], [4000, 260]], "wall_s": 200.0,
                "play_start": 1000.0, "play_end": 1200.0, "run_id": "r", "charged_ms": [[9] * 2, [9] * 2], "used_ms": [[9] * 2, [9] * 2],
                "pin": [[SLOTS10[k][0], 0], [SLOTS10[k][1], 0]], "pin_want": list(SLOTS10[k]),
                "nps": [a_, b_] if arm_black else [b_, a_]}
    lt = [lrow(0), lrow(1, arm_black=False)]
    mg = margin(lt, scale=0.1)
    assert mg["ok"] and mg["checks"]["nps_at_least_floor"] and set(mg["by_board"]) == {b[0] for b in SLOTS10}, mg
    assert not margin([lrow(0, nps_arm=2_000_000), lt[1]], scale=0.1)["checks"]["nps_at_least_floor"]       # 腕 (幅 1536) が線より下
    assert not margin([lt[0], lrow(1, nps_base=3_000_000, arm_black=False)], scale=0.1)["checks"]["nps_at_least_floor"]   # 基準が下
    assert margin([lrow(0, nps_arm=2_600_000, nps_base=4_100_000), lt[1]], scale=0.1)["checks"]["nps_at_least_floor"]
    nonps = lrow(1); nonps["nps"] = [[None] * 3, [0] * 3]
    assert not margin([lt[0], nonps], scale=0.1)["checks"]["nps_at_least_floor"]                              # 数えられない側は落ちる
    assert not margin([lt[0]], scale=0.1)["ok"] and not margin([lt[0], lrow(0)], scale=0.1)["ok"]              # 各盤 1 局ずつ
    assert not any(k in json.dumps(mg) for k in ('"score"', "result", "wdl"))
    # 6. ポンダーなしの対局 (偽のエンジン, Threads 12 を受けるもの): go ponder を送らない, 先読みの数は 0, nps は手ごとに入る
    tmp = Path(tempfile.mkdtemp(prefix="t317_selftest_"))
    try:
        fake = tmp / "fake.py"
        fake.write_text(FAKE)
        (tmp / "o" / "usi").mkdir(parents=True)

        def spec(opening):
            return {"argv": [sys.executable, "-B", str(PROXY), "--plies", "10", "--opening", str(opening), "--normal", "100",
                             "--", sys.executable, str(fake), "same", "5"], "cwd": str(tmp), "options": engine_options(0.01, "x", 16)}
        a_ = argparse.Namespace(out=str(tmp / "o"), scale=0.01, max_plies=40, hash_mb=16, eval_dir="x", engine="x",
                                arm_opening=100, arm_plies=10, opening_plies=4)
        g = {"game_id": "np", "pair": 0, "g": 0, "opening": ["7g7f", "3c3d", "2g2f", "8c8d"], "opening_seed": 0, "arm_black": True,
             "arm_cpu": 0}
        row = play(g, a_, (None, None), {"arm": spec(100), "base": spec(100)})
        assert row["result"] != "INVALID" and row["plies"] >= 12, row
        assert row["ponder_hit"] == [0, 0] and row["ponder_miss"] == [0, 0], row
        logs = "".join(p_.read_text() for p_ in (tmp / "o" / "usi").glob("np_*.usi.log"))
        assert "go ponder" not in logs and "setoption name Threads value 12" in logs and "setoption name USI_Ponder value false" in logs
        assert all(len(row["nps"][i]) == len(row["used_ms"][i]) for i in (0, 1)) and side_nps(row, 0) == 4_800_000
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # 7. 門の perm_same: 網の指紋だけが違い (登録の組), 局面ごとの欄が全部同じなら通る
    tmp = Path(tempfile.mkdtemp(prefix="t317_perm_"))
    try:
        def probe_file(name, nn, bestmove="7g7f", eng="e1", n=3, opts=None):
            head = {"kind": "header", "tag": name, "engine": "x", "engine_sha256": eng, "platform": "linux", "nn_sha256": nn,
                    "positions_sha256": "p", "nodes": 300000, "n_positions": n, "options": opts or {"a": 1}}
            rows = [{"kind": "pos", "position": f"s{i}", "bestmove": bestmove, "score": 10, "nodes": 300000, "depth": 12, "info_sha": "h"}
                    for i in range(n)]
            (tmp / name).write_text("\n".join(json.dumps(x) for x in [head] + rows + [{"kind": "footer", "total_nodes": 1, "engine_rc": 0}]) + "\n")
            return str(tmp / name)
        a0, a1 = probe_file("a0", _N["ADOPT"]), probe_file("a1", _N["ADOPTP"])
        assert perm_same(a0, a1) == [] and perm_same(probe_file("t0", _N["T313"]), probe_file("t1", _N["T313P"])) == []
        assert perm_same(a0, probe_file("a2", _N["ADOPTP"], bestmove="2g2f"))                  # 指し手が違う
        assert perm_same(a0, probe_file("a3", _N["T313P"]))                                     # 組が違う
        assert perm_same(a0, probe_file("a4", _N["ADOPT"]))                                     # 同じ網どうしは組でない
        assert perm_same(a0, probe_file("a5", _N["ADOPTP"], eng="e2"))                         # エンジンが違う
        assert perm_same(a0, probe_file("a6", _N["ADOPTP"], n=2))                              # 局面の数が違う
        assert perm_same(a0, probe_file("a7", _N["ADOPTP"], opts={"a": 2}))                    # 設定が違う
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("t317_match selftest_317 OK")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest").add_argument("--quick", action="store_true", help="序盤の局面の一覧と腕の設定の試しだけ (数秒)")
    pg = sub.add_parser("permsame", help="Task 317 の門: 元の網と並べ替えた写しの読みが同じか")
    pg.add_argument("ref")
    pg.add_argument("other")
    o = sub.add_parser("openings", help="floodgate の公開の棋譜を読んで, 出だしの一覧を作る (1 回だけ)")
    o.add_argument("--csa", required=True, help="棋譜の置き場 (<日付>/*.csa)")
    o.add_argument("--out", required=True)
    o.add_argument("--plies", type=int, default=COMMON["opening_plies"])
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--stage", choices=["A", "test"], default="test", help="この出力先の段。判定 (t317_summary.py verdict) は A だけ (段 B は作らない)")
    r.add_argument("--pairs", type=int, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--scale", type=float, required=True, help="1 = 300 秒 + 10 秒。0.2 = 60 秒 + 2 秒 (時間の定数も同じ倍率で縮める)")
    r.add_argument("--slots", nargs="+", required=True, help="Task 317: 盤ごとの CPU の範囲 (例 4-9,16-21 10-15,22-27)。2 本のエンジンが同じ範囲を使う")
    r.add_argument("--engine", required=True)
    r.add_argument("--eval-dir", required=True, help="基準の評価関数 (DK)")
    r.add_argument("--arm-eval-dir", required=True, help="腕の評価関数 (Task 312)")
    r.add_argument("--arm-id", help="登録の腕 (ARMS の名前, 例 W1L)。段 A と全部の枠の試しで要る")
    r.add_argument("--expect-engine-sha")
    r.add_argument("--expect-eval-sha")
    r.add_argument("--hash-mb", type=int, default=256)
    r.add_argument("--threads", type=int, default=12, help="Task 317: 1 本のエンジンのスレッド数 = 盤の CPU の数 (段 A は 12 だけ)")
    r.add_argument("--arm-engine", "--book", dest="book", required=True, help="腕のエンジン (Task 301: 上流の最新)")
    r.add_argument("--openings", required=True, help="出だしの一覧 (openings で作ったファイル)")
    r.add_argument("--arm-opening", type=int, default=100)
    r.add_argument("--arm-plies", type=int, default=40)
    r.add_argument("--opening-plies", type=int, default=COMMON["opening_plies"])
    r.add_argument("--max-plies", type=int, default=512)
    r.add_argument("--max-invalid", type=int, default=20, help="除いた局 (INVALID と, 置き場所が変わった局) がこれを超えたら止まる")
    r.add_argument("--ack-pause", nargs="*", default=[], metavar="KEY=VALUE",
                   help="「止まって調べる」旗で止まったあと, 調べて続けると決めた旗だけ上限を上げる: excluded=<局数> timeouts=<割合>")
    r.add_argument("--opponent", choices=sorted(OPPONENTS), help="外の相手 (物差し) との試し: 腕の席に相手を座らせる (段 test だけ)")
    r.add_argument("--opponent-engine")
    r.add_argument("--opponent-eval-dir")
    r.add_argument("--plan-only", action="store_true", help="引数の照らしと序盤の割り当てだけして終わる (エンジンを起こさない)")
    r.add_argument("--loadtest-dir", help="段 A を初めて始めるとき必須: 合格した 全部の枠の試しの出力先")
    r.add_argument("--ack-unclean", action="store_true",
                   help="前の実行が後片付けなしで終わった (印 RUNNING が残っている) あと, ログと出力先を確かめて続けると決めたときに付ける")
    r.add_argument("--one-game-per-slot", action="store_true", help="時計の余裕の試し用: 各枠 1 局だけ (段 A / B では使えない)")
    r.add_argument("--allow-any-cpu", action="store_true")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest(a.quick)
    if a.cmd == "permsame":
        bad = perm_same(a.ref, a.other)
        print("PERM_SAME" if not bad else "PERM_DIFFER " + " / ".join(bad), flush=True)
        return 0 if not bad else 1
    if a.cmd == "openings":
        n, games = write_pool(a.out, a.csa, a.plies)
        print(f"T317_OPENINGS_OK {time.strftime('%F %T')} plies={a.plies} openings={n} games={games} sha256={sha256(a.out)}", flush=True)
        return 0
    if a.pairs < 1 or not 0 < a.scale <= 1 or a.opening_plies < 0 or a.opening_plies % 2:
        ap.error("pairs >= 1, 0 < scale <= 1, 序盤の手数は 0 以上の偶数")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
