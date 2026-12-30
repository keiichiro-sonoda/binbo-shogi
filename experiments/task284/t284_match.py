#!/usr/bin/env python3
"""Task 284: 持ち時間つき・ポンダーありの対局で, 「序盤だけ SlowMover を下げる」設定と今の設定を比べる実行役。

  source scripts/env.sh
  $VENV_PY -B experiments/task284/t284_match.py selftest
  $VENV_PY -B experiments/task284/t284_match.py run --out <出力先> --pairs N --seed S --scale 0.2 \
      --slots 4,5 6,7 8,9 10,11 16,17 18,19 20,21 22,23 24,25 26,27 [--arm-opening 50 --arm-plies 40]

決まり (事前登録 reports/task284_opening_time.md):
- 1 組 (pair) = 同じ序盤で 2 局。腕 (序盤を軽くした側) の先後を入れ替える。組の 2 局は同じ枠 (slot) で続けて指す。
- 1 枠 = CPU 2 個。1 局のあいだ, 2 本のエンジン (Threads 1) を 1 個ずつに固定する (taskset)。腕がどちらの CPU を使うかは
  組の番号と組の中の番号で入れ替える (腕は各 CPU を半分ずつ使う)。
- 両側とも同じエンジン・同じ評価関数・同じ設定で, 同じ中継 (experiments/clock/usi_opening_slowmover_proxy.py) を通す。
  腕は --arm-plies 手目まで SlowMover を --arm-opening に, 今の設定の側は 100 のまま (中継は 100 を 1 回送るだけ)。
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
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "clock"))
import cshogi                                   # noqa: E402
import clock_match as CM                        # noqa: E402  (Task 180: Engine, Rules, debit)

PROXY = REPO / "experiments/clock/usi_opening_slowmover_proxy.py"
GEN_CONFIG = REPO / "tools" / "denryusen" / "gen_config.py"      # 本番の設定の作り手 (公開していない)。自己テストの照らしだけが読み, 無ければその照らしを飛ばす
# 事前登録 (reports/task284_opening_time.md §2〜§4) の値。--stage A / B のときは, 引数がこれと同じでなければ始めない
ENGINE_SHA = "eedc9f65c7d710e1dfd8d29abf23bdfab03a7fc9f91bdcd3bfc7c1f52d56499c"      # 本番と同じビルド
EVAL_SHA = "b63092f42f3837d0ce4d16bdc5b85b7f8e3d5820c204a656c87ea2482e77a1c7"        # task279_fin_c64x4-fx
SMOKE_RUNS = ["2026284900:2", "2026284910:2", "2026284920:1", "2026284930:2", "2026284940:1", "2026284950:10",
              "2026284960:20"]   # 試しの種:組の数 (…950 = 10 枠の時計の試し, …960 = 外の相手との試し)
SLOTS10 = [[4, 5], [6, 7], [8, 9], [10, 11], [16, 17], [18, 19], [20, 21], [22, 23], [24, 25], [26, 27]]
COMMON = {"arm_opening": 50, "arm_plies": 40, "opening_plies": 4, "max_plies": 512, "max_invalid": 20}
REGISTERED = {
    "A": dict(COMMON, pairs=1000, seed=2028410000, scale=0.2, hash_mb=256),
    "B": dict(COMMON, pairs=10, seed=2028420000, scale=1.0, hash_mb=512),      # 本番の時計での仕組みの確かめ (勝敗は読まない)
}
RATIO_MAX = 0.85            # 腕の序盤の消費 ÷ 基準の序盤の消費 がこれを超えたら「腕が効いていない」
RATIO_AT = 40               # 上の比を途中で見るのは, 使える局がこの数になったときの 1 回だけ (あとは終わりに 1 回)
TIMEOUT_RATE, TIMEOUT_FROM = 0.02, 40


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


def margin(rows, marker=None):
    """時計の余裕の点検 (10 枠の試し用, 勝敗を出さない): 指した直後の残り (ms) の, 全部の手での最小と, 小さい方の分布。
    合格 (ok) は全部を満たすとき: 決めた枠 (既定は登録の 10 枠) のそれぞれがちょうど 1 局を指し終えた /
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
           "slot_P": stats([r for r in use if r["slot"][0] is not None and r["slot"][0] < 16]),
           "slot_E": stats([r for r in use if r["slot"][0] is not None and r["slot"][0] >= 16]),
           "wall_s_mean": round(statistics.mean([r["wall_s"] for r in use]), 1) if use else None}
    a = out["all"]
    out["checks"] = {"each_slot_played_one_game": slots == SLOTS10,          # 合格の基準はいつも登録の 10 枠
                     "played_together_120s": overlap >= 120,
                     "no_invalid_timeout_foul_pin": out["invalid"] == out["time_forfeits"] == out["fouls"] == out["pin_moved_games"] == 0,
                     "min_remain_at_least_112ms": bool(a) and a["min_ms"] >= 112,
                     "no_invalid_run_marker": not marker}          # marker = invalid_marker(出力先)
    out["ok"] = all(out["checks"].values())
    return out


LOAD_KEYS = ("engine_sha256", "eval_sha256", "options", "clock_ms", "script_sha256", "slots")
# 10 枠の試しの登録の形 (起動役の loadtest): 段 A と同じ時計・置換表・腕。種は段 A・B と別 (SMOKE_RUNS に入っている)
LOADTEST = dict({k: v for k, v in COMMON.items() if k != "max_invalid"}, pairs=10, seed=2026284950, scale=0.2, hash_mb=256,
                stage="test", one_game_per_slot=True, exclude_run=[], exclude_plan=[], opponent=None, opponent_engine=None,
                opponent_eval_dir=None, allow_any_cpu=False)


def unclean(out):
    """後片付けなしで終わった印 (RUNNING) が残っているか。残っている出力先は, 関門も判定も通さない。"""
    return (Path(out) / "RUNNING").exists()


def check_loadtest(lt_dir, meta):
    """段 A を初めて始めてよいか: 10 枠の試しが, 今と同じ条件 (エンジン・評価関数・設定・時計・枠・道具のコード) で流されて, 合格しているか。
    だめな理由の一覧を返す (空ならよい)。"""
    d = Path(lt_dir)
    try:
        run_ = json.loads((d / "run.json").read_text())
        rows = list(load_rows(d).values())
    except (OSError, ValueError) as exc:
        return [f"10 枠の試しの記録が読めない ({type(exc).__name__})"]
    bad = [f"10 枠の試しと {k} が違う" for k in LOAD_KEYS if run_.get(k) != meta.get(k)]
    args = run_.get("args", {})
    bad += [f"10 枠の試しの {k} が登録と違う: {args.get(k)!r} (登録 {v!r})" for k, v in LOADTEST.items() if args.get(k) != v]
    try:
        plan = json.loads((d / "plan.json").read_text())
    except (OSError, ValueError):
        plan = None
    want_plan = schedule(LOADTEST["pairs"], LOADTEST["seed"], LOADTEST["opening_plies"])
    if plan != want_plan:
        bad.append("10 枠の試しの序盤の割り当てが登録と違う")
    # 指した局が, 登録の割り当ての「各組の 1 局目」そのものか (局の名前, 序盤, 腕の先後, 腕の CPU)
    first = {games[0]["game_id"]: games[0] for games in want_plan}
    got = {r.get("game_id"): r for r in rows}
    if set(got) != set(first) or len(rows) != len(first):
        bad.append("10 枠の試しの局が, 登録の各組の 1 局目と違う")
    else:
        for gid, g in first.items():
            r = got[gid]
            if (r.get("opening") != " ".join(g["opening"]) or r.get("arm_black") != g["arm_black"]
                    or r.get("arm_cpu") != (r.get("slot") or [None, None])[g["arm_cpu"]]):
                bad.append(f"10 枠の試しの局 {gid} の序盤・先後・CPU が登録と違う")
                break
    if unclean(d):
        bad.append("10 枠の試しの出力先に, 後片付けなしで終わった印 (RUNNING) が残っている")
    m = margin(rows, invalid_marker(d))
    if not m["ok"]:
        bad.append("10 枠の試しが不合格: " + ", ".join(k for k, v in m["checks"].items() if not v))
    return bad


def blind_flags(state, stage, lim, final=False, at40_settled=True):
    """止める条件 (事前登録 §6)。(全部を無効にする旗, 止まって調べる旗) を返す。lim = pause_limits(...)。
    全部を無効: 反則が 1 局でもある / 腕が効いていない (比 > 0.85。見るのは, 使える局が 40 になった時点の比と, 全部終わった時点の比)。
      段 B (仕組みの確かめ) では, 比は合否の条件そのものなので, 無効にはしない。
    止まって調べる: 除いた局 (INVALID と, 置き場所が変わった局) が上限を超えた / 時間切れの割合が上限を超えた (40 局から)。"""
    invalid_run, pause = [], []
    if state["fouls"]:
        invalid_run.append("反則 (非合法手か不正な宣言) があった")
    if stage != "B":
        # at40_settled: 最初の 40 個が確定しているか (終わった順で先の局が, まだ片付け中で記録されていないことがある)
        if at40_settled and state["ratio_at_40"] is not None and state["ratio_at_40"] > RATIO_MAX:
            invalid_run.append("腕の序盤の消費が基準の 85% より多い (腕が効いていない, 使える局が 40 の時点)")
        if final and state["ratio"] is not None and state["ratio"] > RATIO_MAX:
            invalid_run.append("腕の序盤の消費が基準の 85% より多い (腕が効いていない, 全部終わった時点)")
    if state["invalid"] + state["pin_moved"] > lim["excluded"]:
        pause.append(f"除いた局 (INVALID {state['invalid']}, 置き場所が変わった局 {state['pin_moved']}) が {lim['excluded']} を超えた")
    if state["done"] >= TIMEOUT_FROM and state["timeouts"] / state["done"] > lim["timeouts"]:
        pause.append(f"時間切れ {state['timeouts']}/{state['done']} が {lim['timeouts']:.0%} を超えた")
    return invalid_run, pause


def record_foul(out, game_id, stamp, what, moves):
    """反則 (非合法手か不正な宣言) を見つけた時点で, 証拠を fouls/ に書く。fouls/ に何か 1 つでもあること (書きかけの一時ファイルでも)
    が「この出力先は全部無効」の根拠で, 続き・health・判定・関門はみな invalid_marker で同じものを読む。
    書けなかったら印 INVALID_RUN を書く。それも書けなかったら, ログに T284_FOUL_NOT_SAVED を出す (出力先を確かめるまで続きを流さない)。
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
        print(f"T284_FOUL_NOT_SAVED {time.strftime('%F %T')} {err} {text}", flush=True)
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


def check_registered(stage, args, slots, exclude_run, engine_sha, eval_sha):
    """段 A / B の引数が事前登録の値と同じか。違いの一覧を返す (空なら同じ)。"""
    bad = [f"{k}: {args.get(k)!r} (登録 {v!r})" for k, v in REGISTERED[stage].items() if args.get(k) != v]
    if [list(s_) for s_ in slots] != SLOTS10:
        bad.append("枠が登録の 10 枠と違う")
    if sorted(exclude_run) != sorted(SMOKE_RUNS):
        bad.append("除く試しの種が登録と違う")
    if engine_sha != ENGINE_SHA:
        bad.append("エンジンの sha256 が登録と違う")
    if eval_sha != EVAL_SHA:
        bad.append("評価関数の sha256 が登録と違う")
    return bad


COND_KEYS = ("engine_sha256", "eval_sha256", "options", "clock_ms", "script_sha256", "plan_sha256", "slots")
COND_ARGS = ("stage", "pairs", "seed", "scale", "hash_mb", "arm_opening", "arm_plies", "opening_plies", "max_plies", "exclude_run")


def run_condition_sha(run_):
    """run.json のうち, 対局の条件を決める欄のハッシュ。判定 (verdict.json) に入れて, 「どの条件の実行の判定か」を結び付ける。"""
    cond = {k: run_.get(k) for k in COND_KEYS}
    cond["args"] = {k: run_.get("args", {}).get(k) for k in COND_ARGS}
    return hashlib.sha256(json.dumps(cond, sort_keys=True).encode()).hexdigest()


def check_stage_a(a_dir):
    """段 B を始めてよいか: 段 A の出力先が事前登録どおりの段 A で, 判定が「強い」で, 判定がその割り当てに対するものか。
    だめな理由の一覧を返す (空ならよい)。"""
    d = Path(a_dir)
    try:
        run_ = json.loads((d / "run.json").read_text())
        plan = json.loads((d / "plan.json").read_text())
        res = json.loads((d / "verdict.json").read_text())
    except (OSError, ValueError) as exc:
        return [f"段 A の記録が読めない ({type(exc).__name__})"]
    args = run_.get("args", {})
    bad = []
    if args.get("stage") != "A":
        bad.append("出力先の段が A でない")
    bad += check_registered("A", args, run_.get("slots", []), args.get("exclude_run", []),
                            run_.get("engine_sha256"), run_.get("eval_sha256"))
    reg = REGISTERED["A"]
    if run_.get("clock_ms") != [round(BASE_MS * reg["scale"]), round(INC_MS * reg["scale"])]:
        bad.append("段 A の実際の時計が登録と違う")
    if run_.get("options") != engine_options(reg["scale"], args.get("eval_dir"), reg["hash_mb"]):
        bad.append("段 A のエンジンの設定が登録と違う")
    sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    if not (res.get("plan_sha256") == run_.get("plan_sha256") == sha):
        bad.append("判定が段 A の割り当てと合わない")
    if res.get("run_sha256") != run_condition_sha(run_):
        bad.append("判定が段 A の実行の条件と合わない")
    if unclean(d):
        bad.append("段 A の出力先に, 後片付けなしで終わった印 (RUNNING) が残っている")
    if res.get("health", {}).get("invalid_run") != [] or invalid_marker(d):
        bad.append("段 A に「全部を無効にする」旗がある (か, 点検の記録がない)")
    if len(plan) != REGISTERED["A"]["pairs"]:
        bad.append("段 A の組の数が登録と違う")
    v = res.get("verdict", {})
    if v.get("stage") != "A" or v.get("verdict") != "STRONGER":
        bad.append("段 A の判定が「強い」でない")
    return bad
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
        "Threads": "1", "USI_Hash": str(hash_mb), "EvalDir": eval_dir,
        "USI_OwnBook": "false", "BookFile": "no_book", "EnteringKingRule": "CSARule27", "MaxMovesToDraw": "512",
        "USI_Ponder": "true", "Stochastic_Ponder": "false",
        "NetworkDelay": str(round(120 * scale)), "NetworkDelay2": str(round(1120 * scale)),
        "MinimumThinkingTime": str(max(1, round(2000 * scale))),
        "RoundUpToFullSecond": "true" if scale == 1 else "false",
        "ResignValue": "99999", "FV_SCALE": "16",
    }


def make_opening(seed, plies):
    """平手から, 合法手を一様に plies 手 (seed で決まる)。同じ局面の繰り返しは引き直しの対象。"""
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
    """序盤の手を指したあとの局面 (盤・手番・持ち駒)。"""
    b = cshogi.Board()
    for m in moves:
        b.push_usi(m)
    return " ".join(b.sfen().split()[:3])


def plan_keys(plan):
    return {position_key(games[0]["opening"]) for games in plan}


def schedule(pairs, seed, opening_plies, exclude=()):
    """組ごとの序盤 (どれも違う局面で, exclude の局面とも違う) と, 2 局の割り当て。"""
    out, seen, k = [], set(exclude), 0
    while len(out) < pairs:
        mv = make_opening(seed + k, opening_plies)
        k += 1
        if k > pairs * 50 + 1000:
            raise SystemExit("違う序盤が足りない")
        if mv is None:
            continue
        key = position_key(mv)
        if key in seen:
            continue
        seen.add(key)
        j = len(out)
        games = []
        for g in (0, 1):
            arm_black = (g == 0) == (j % 2 == 0)          # 組の 1 局目の腕の先後を, 組ごとに入れ替える
            arm_cpu = (g + j // 2) % 2                     # 枠の 2 個の CPU のどちらを腕が使うか (先後とは別に入れ替える)
            games.append({"pair": j, "g": g, "game_id": f"p{j:05d}g{g}", "opening": mv, "opening_seed": seed + k - 1,
                          "arm_black": arm_black, "arm_cpu": arm_cpu})
        out.append(games)
    return out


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
    読めなければ None。見張りのスクリプトなどにエンジンを動かされていないかを局の終わりに見るため。"""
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
    moves = list(game["opening"])
    for m in moves:
        rules.push(m)
    who = ["arm", "base"] if game["arm_black"] else ["base", "arm"]      # 先手, 後手
    cpu = {"arm": slot[game["arm_cpu"]], "base": slot[1 - game["arm_cpu"]]}
    quantum = 1000 if a.scale == 1 else 0
    base_ms, inc = round(BASE_MS * a.scale), round(INC_MS * a.scale)
    clocks = [float(base_ms), float(base_ms)]
    used, charged, remain, scores, hits, misses = [[], []], [[], []], [[], []], [[], []], [0, 0], [0, 0]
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
        return "position startpos moves " + " ".join(moves + list(extra))

    try:
        for name in who:
            spec = dict(specs[name])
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
                winner, reason = 1 - side, "time_forfeit"
                break
            clocks[side], ch = CM.debit(clocks[side], inc, elapsed, 0, quantum)
            charged[side].append(round(ch, 1))
            used[side].append(round(elapsed, 1))
            remain[side].append(round(clocks[side], 1))
            scores[side].append(score_of(info))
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
            try:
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
            if len(tok) >= 4 and tok[2] == "ponder":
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
    n_open = len(game["opening"])
    row = {
        "game_id": gid, "pair": game["pair"], "g": game["g"], "opening": " ".join(game["opening"]),
        "opening_seed": game["opening_seed"], "arm_black": game["arm_black"], "arm_cpu": cpu["arm"], "base_cpu": cpu["base"],
        "slot": list(slot), "result": result, "arm_score": arm_score, "reason": reason, "error": errors, "foul": foul,
        "plies": rules.board.move_number - 1, "opening_plies": n_open, "moves": " ".join(moves),
        # 先手・後手それぞれの, 読んだ手ごとの値 (序盤の手は入らない)。先手の i 番目の手の手数は, 序盤の手数と先後から決まる
        # used_ms = 実際にかかった時間, charged_ms = 時計から引いた時間 (本番の時計では秒へ切り捨てたあと)。残り = 前の残り + 加算 − charged
        "used_ms": used, "charged_ms": charged, "remain_ms": remain, "score_cp": scores,
        "ponder_hit": hits, "ponder_miss": misses,
        # 局の終わりのエンジンの [使える CPU, nice] (先手, 後手)。枠の CPU と nice 0 のままかを点検で見る
        "pin": pins, "pin_want": [None if cpu[n] is None else str(cpu[n]) for n in who], "final_ms": [round(c, 1) for c in clocks],
        # 対局そのものの始めと終わり (エンジンの起動と片付けを含まない, 単調時計の秒)。10 枠の試しで「同時に対局していた時間」を数える。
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
YARDSTICK = dict({k: v for k, v in COMMON.items() if k != "max_invalid"}, pairs=20, seed=2026284960, scale=0.2, hash_mb=256,
                 stage="test", one_game_per_slot=False, exclude_run=[], exclude_plan=[], allow_any_cpu=False)


def check_yardstick(run_, plan, rows, out):
    """外の相手との測定の記録から勝率を出してよいか。だめな理由の一覧 (空ならよい): 登録の形 (20 組 40 局, 段 A と同じ時計) で,
    登録の割り当ての 40 局がそろい, 反則の証拠・無効の印・反則のあった局・後片付けなしの印のどれもないこと。"""
    args = run_.get("args", {})
    bad = [f"{k} が登録と違う" for k, v in YARDSTICK.items() if args.get(k) != v]
    if args.get("opponent") not in OPPONENTS or (run_.get("opponent") or {}).get("name") != args.get("opponent"):
        bad.append("相手が登録の物差しでない")
    if run_.get("slots") != SLOTS10:
        bad.append("枠が登録の 10 枠と違う")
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

    def spec(opening):
        return {"argv": [sys.executable, "-B", str(PROXY), "--plies", str(a.arm_plies), "--opening", str(opening),
                         "--normal", "100", "--verbose", "--", a.engine], "cwd": cwd, "options": dict(opts)}
    return {"arm": spec(a.arm_opening), "base": spec(100)}


def run(a):
    out = Path(a.out)
    for d in ("games", "usi", "cwd"):
        (out / d).mkdir(parents=True, exist_ok=True)
    slots = []
    for s in a.slots:
        c = s.split(",")
        if len(c) != 2 or c[0] == c[1]:
            raise SystemExit(f"枠は CPU 2 個 (例 16,17): {s}")
        slots.append((int(c[0]), int(c[1])))
    flat = [c for s in slots for c in s]
    if len(set(flat)) != len(flat):
        raise SystemExit("同じ CPU が 2 つの枠に入っている")
    if not a.allow_any_cpu:
        bad = [c for c in flat if not (4 <= c <= 11 or 16 <= c <= 27)]
        if bad:
            raise SystemExit(f"CPU {bad} は使わない決まり (使えるのは 4〜11 と 16〜27)")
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
    args_now = {k: v for k, v in vars(a).items() if k != "fn"}
    if a.stage in ("A", "B"):          # 割り当てを書く前に照らす (違う条件の plan.json を出力先に残さない)
        bad = check_registered(a.stage, args_now, slots, a.exclude_run, engine_sha, eval_sha)
        if a.allow_any_cpu:
            bad.append("--allow-any-cpu は段 A / B では使えない")
        if a.one_game_per_slot:
            bad.append("--one-game-per-slot は段 A / B では使えない")
        if a.stage == "A" and a.exclude_plan:
            bad.append("段 A に --exclude-plan は要らない")
        if bad:
            raise SystemExit("事前登録の値と違うので始めない: " + " / ".join(bad))
    if a.stage == "B":
        if not a.stage_a_dir:
            raise SystemExit("段 B には --stage-a-dir (段 A の出力先) が要る")
        bad = check_stage_a(a.stage_a_dir)
        if bad:
            raise SystemExit("段 B は始めない: " + " / ".join(bad))
        want_plan = str(Path(a.stage_a_dir) / "plan.json")
        if [str(Path(x)) for x in a.exclude_plan] != [want_plan]:
            raise SystemExit(f"段 B の --exclude-plan は段 A の割り当て ({want_plan}) だけ")
    # ほかの実行 (試し, 前の段) と同じ序盤の局面を使わない
    exclude = set()
    for spec_ in a.exclude_run:
        sd, n = spec_.split(":")
        exclude |= plan_keys(schedule(int(n), int(sd), a.opening_plies))
    for path in a.exclude_plan:
        exclude |= plan_keys(json.loads(Path(path).read_text()))
    ppath = out / "plan.json"
    fresh = schedule(a.pairs, a.seed, a.opening_plies, exclude)
    if ppath.exists():
        plan = json.loads(ppath.read_text())       # 続きから: 最初に決めた割り当てを使う
        if plan != fresh:
            raise SystemExit("前の実行と序盤の割り当てが違う (種, 組の数, 除く局面のどれかが変わった)。別の出力先を使う")
    else:
        plan = fresh
        write_atomic(ppath, json.dumps(plan) + "\n")
    keys = plan_keys(plan)
    if len(keys) != a.pairs or keys & exclude:
        raise SystemExit("序盤の局面が重なっている")
    meta = {
        "args": args_now,
        "engine_sha256": engine_sha, "eval_sha256": eval_sha,
        "options": engine_options(a.scale, a.eval_dir, a.hash_mb),
        "clock_ms": [round(BASE_MS * a.scale), round(INC_MS * a.scale)],
        "script_sha256": {p.name: sha256(p) for p in (Path(__file__), PROXY, Path(CM.__file__))},
        "head": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "cshogi": cshogi.__version__ if hasattr(cshogi, "__version__") else "?",
        "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "slots": [list(s_) for s_ in slots], "excluded_positions": len(exclude),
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
        print(f"T284_PLAN_OK {time.strftime('%F %T')} stage={a.stage} pairs={len(plan)} excluded_positions={len(exclude)}", flush=True)
        return 0
    if a.stage == "A" and not load_rows(out):
        # 段 A を初めて始める前に: 10 枠の試し (run_t284.sh loadtest) が, 今と同じ条件で合格していること
        if not a.loadtest_dir:
            raise SystemExit("段 A を始めるには --loadtest-dir (合格した 10 枠の試しの出力先) が要る")
        bad = check_loadtest(a.loadtest_dir, meta)
        if bad:
            raise SystemExit("段 A は始めない: " + " / ".join(bad))
    mpath = out / "run.json"
    if mpath.exists():
        old = json.loads(mpath.read_text())
        keys = ("engine_sha256", "eval_sha256", "options", "clock_ms", "script_sha256", "plan_sha256", "slots")
        diff = [k for k in keys if old.get(k) != meta[k]]
        if old.get("opponent") != meta.get("opponent"):
            diff.append("opponent")           # 外の相手との試し: 相手の名前・エンジンと評価関数の sha256・設定が前と同じこと
        same_args = all(old["args"].get(k) == meta["args"].get(k)
                        for k in ("stage", "pairs", "seed", "scale", "arm_opening", "arm_plies", "opening_plies", "hash_mb", "max_plies"))
        if diff or not same_args:
            raise SystemExit(f"前の実行と条件が違う ({diff or 'args'})。別の出力先を使う")
        meta["resumed"] = old.get("resumed", []) + [time.strftime("%F %T")]
    write_atomic(mpath, json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    if invalid_marker(out):
        raise SystemExit(f"この出力先は全部無効と決まっている ({invalid_marker(out)})。新しい出力先と種で始める")
    # 前の実行が後片付けなしで終わった印 (RUNNING が残っている: 落ちた, kill -9, 再起動, 記録や反則の証拠が書けずに止まった)。
    # ログに T284_FOUL_NOT_SAVED や T284_ABORT FATAL が無いこと, 出力先に書けることを確かめてから, --ack-unclean を付けて続ける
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
    print(f"T284_START {time.strftime('%F %T')} pid={os.getpid()} pairs={a.pairs} games={total} done={len(done)} slots={len(slots)} "
          f"scale={a.scale} arm=SlowMover{a.arm_opening}@ply<={a.arm_plies}", flush=True)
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
        # 外の相手との試しでは, 「腕」の席は相手なので, 序盤の消費の比は旗にしない (段 B と同じ扱い)
        with seq_lock:
            # 最初の 40 個の比は, それより前の番号の局が全部記録されてから (か, 記録されないと決まってから) 見る
            settled = st_["seq_at_40"] is None or not any(n < st_["seq_at_40"] for n in in_flight)
        inv_run, pause = blind_flags(st_, "B" if a.opponent else a.stage, lim, final=final, at40_settled=settled)
        if settled and st_["ratio_at_40"] is not None and not shown[0]:
            shown[0] = True
            print(f"T284_RATIO {time.strftime('%F %T')} at_40={st_['ratio_at_40']:.3f}", flush=True)
        if final and st_["ratio"] is not None:
            print(f"T284_RATIO {time.strftime('%F %T')} final={st_['ratio']:.3f}", flush=True)
        if inv_run and not invalid_marker(out):
            write_atomic(out / "INVALID_RUN", time.strftime("%F %T ") + " / ".join(inv_run) + "\n")
        if inv_run or pause:
            kind = "INVALID_RUN (この出力先は全部無効)" if inv_run else "PAUSE (調べる。確かめた旗だけ --ack-pause で上限を上げて続きから)"
            print(f"T284_ABORT {time.strftime('%F %T')} {kind}: {' / '.join(inv_run + pause)}", flush=True)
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
            print(f"T284_ABORT {time.strftime('%F %T')} FATAL (記録が書けないなどの失敗。出力先を確かめるまで続きを流さない): "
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
                        why = "反則があったが, 証拠を出力先に書けなかった (T284_FOUL_NOT_SAVED)。出力先を確かめるまで続きを流さない"
                        fatal.append(why)       # 後片付けの印 (RUNNING) を残して, 次の起動で断らせる
                    print(f"T284_ABORT {time.strftime('%F %T')} INVALID_RUN (この出力先は全部無効): {why}", flush=True)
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
                    print(f"T284_GAME {time.strftime('%F %T')} {count[0]}/{total} slot={slot[0]},{slot[1]} wall={row['wall_s']}s "
                          f"invalid={sum(r['result'] == 'INVALID' for r in all_rows.values())} "
                          f"moved={sum(pin_moved(r) for r in all_rows.values())} "
                          f"timeouts={sum(r['reason'] == 'time_forfeit' for r in all_rows.values())}", flush=True)
                    evaluate()
                if a.one_game_per_slot:
                    return                      # 時計の余裕の試し: 各枠はちょうど 1 局だけ指す

    def on_term(signum, _frame):
        print(f"T284_SIGNAL {signum}: 止める", flush=True)
        STOP.set()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    # 前の実行が, 局を記録した直後・止める条件を見る前に落ちていても取りこぼさないよう, 始める前に記録から数え直す
    if all_rows and evaluate():
        print(f"T284_STOPPED {time.strftime('%F %T')} games={len(all_rows)}/{total} (始める前の点検で止まった)", flush=True)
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
        print(f"T284_FATAL {time.strftime('%F %T')} {' / '.join(fatal)} (印 RUNNING を残す)", flush=True)
        return 5
    rows = load_rows(out)
    state = "DONE" if set(rows) == want and not STOP.is_set() else "STOPPED"
    sentinel.unlink(missing_ok=True)                # 後片付けまで済んだ (止める合図・STOP・旗で止まった場合も)
    print(f"T284_{state} {time.strftime('%F %T')} games={len(rows)}/{total} "
          f"invalid={sum(r['result'] == 'INVALID' for r in rows.values())}", flush=True)
    return 0 if state == "DONE" else 3


# ---------------- selftest ----------------
FAKE = r'''
import sys, time, cshogi
mode, delay = sys.argv[1], float(sys.argv[2]) / 1000
b = cshogi.Board()
sm = "?"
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
        print("id name t284 fake")
        for o in ("Threads type spin default 1 min 1 max 4", "USI_Hash type spin default 1 min 1 max 4096",
                  "EvalDir type string default x", "USI_OwnBook type check default false", "BookFile type string default no_book",
                  "EnteringKingRule type string default x", "MaxMovesToDraw type spin default 0 min 0 max 1000",
                  "USI_Ponder type check default false", "Stochastic_Ponder type check default false",
                  "NetworkDelay type spin default 120 min 0 max 10000", "NetworkDelay2 type spin default 1120 min 0 max 10000",
                  "MinimumThinkingTime type spin default 2000 min 1 max 100000", "RoundUpToFullSecond type check default true",
                  "ResignValue type spin default 99999 min 0 max 99999", "FV_SCALE type spin default 16 min 1 max 128",
                  "SlowMover type spin default 100 min 1 max 1000"):
            print("option name " + o)
        print("usiok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("setoption name SlowMover value "):
        sm = line.split()[-1]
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
        if mode == "crash" and b.move_number >= 5:
            sys.exit(7)                                   # 読んでいる最中に落ちる
        time.sleep(delay * (int(sm) if sm.isdigit() else 100) / 100)      # SlowMover に比例して「考える」
        print("info depth 1 score cp 12 pv x")
        print(answer(), flush=True)
    elif line == "ponderhit":
        pondering = False
        if mode == "crash" and b.move_number >= 5:
            sys.exit(7)                                   # 読んでいる最中に落ちる
        time.sleep(delay * (int(sm) if sm.isdigit() else 100) / 100)
        print("info depth 1 score cp 34 pv x")
        print(answer(), flush=True)
    elif line == "stop":
        if pondering:
            pondering = False
            print(answer(), flush=True)
    elif line == "quit":
        break
'''


def selftest():
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="t284_selftest_"))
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

    # 1. 割り当て: 組の 2 局で先後が入れ替わる。腕は先手・各 CPU を半分ずつ。序盤はどれも違う。同じ seed なら同じ
    plan = schedule(40, 284, 4)
    assert plan == schedule(40, 284, 4) and plan != schedule(40, 285, 4)
    assert len({" ".join(g[0]["opening"]) for g in plan}) == 40
    flat = [g for games in plan for g in games]
    assert all(games[0]["arm_black"] != games[1]["arm_black"] and games[0]["arm_cpu"] != games[1]["arm_cpu"]
               and games[0]["opening"] == games[1]["opening"] for games in plan)
    assert sum(g["arm_black"] for g in flat) == 40 and sum(g["arm_cpu"] for g in flat) == 40
    combos = {(g["arm_black"], g["arm_cpu"]) for g in flat}
    assert len(combos) == 4, combos                       # 先後と CPU の 4 通りが全部出る
    # 除く局面: 種が近いと元は重なる (284 と 290 の 40 組)。除くと重ならず, 数はそろう
    other = schedule(40, 290, 4)
    assert plan_keys(plan) & plan_keys(other)
    ex = schedule(40, 290, 4, plan_keys(plan))
    assert len(ex) == 40 and not (plan_keys(ex) & plan_keys(plan)) and len(plan_keys(ex)) == 40
    assert position_key(["7g7f", "3c3d"]) == position_key(["7g7f", "3c3d"]) != position_key(["2g2f", "3c3d"])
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
        print("t284_match selftest: 本番の設定の作り手 (gen_config.py) が無いので, 本番の設定との照らしを飛ばした", flush=True)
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
    g = dict(plan[1][0]); g["game_id"] = "sm"; g["opening"] = plan[1][0]["opening"]
    row = play(g, args(max_plies=30), (None, None), specs("same", "same"))
    assert row["plies"] >= 16, row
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
    import shutil as _sh
    _sh.rmtree(tmp / "o" / "fouls")
    # 8d. 事前登録の値との照らし
    regA = dict(REGISTERED["A"])
    ok = (regA, [tuple(x) for x in SLOTS10], list(SMOKE_RUNS), ENGINE_SHA, EVAL_SHA)
    assert check_registered("A", *ok) == []
    assert check_registered("A", dict(regA, pairs=1), *ok[1:]) and check_registered("A", dict(regA, scale=0.05), *ok[1:])
    assert check_registered("A", regA, [(4, 5)], *ok[2:]) and check_registered("A", regA, ok[1], [], *ok[3:])
    assert check_registered("A", *ok[:3], "x", EVAL_SHA) and check_registered("A", *ok[:4], "x")
    assert check_registered("B", *ok) and REGISTERED["B"]["scale"] == 1.0 and REGISTERED["B"]["pairs"] == 10
    # 8e. 段 B の関門: 段 A の出力先が登録どおりで, 判定が「強い」で, 割り当てと合うときだけ通る
    def stage_a(name, args=None, verdict_="STRONGER", vstage="A", plan_n=1000, sha_ok=True, slots=None, clock=None,
                opts=None, flags=(), cond_ok=True):
        d = tmp / name
        d.mkdir()
        plan_ = [[{"game_id": f"p{i:05d}g0"}] for i in range(plan_n)]
        sha = hashlib.sha256(json.dumps(plan_, sort_keys=True).encode()).hexdigest()
        ar = dict(regA, stage="A", exclude_run=list(SMOKE_RUNS))
        ar.update(args or {})
        (d / "plan.json").write_text(json.dumps(plan_))
        ar.setdefault("eval_dir", "E")
        run_ = {"args": ar, "slots": slots or SLOTS10, "engine_sha256": ENGINE_SHA, "eval_sha256": EVAL_SHA, "plan_sha256": sha,
                "clock_ms": clock or [60000, 2000], "options": opts or engine_options(0.2, "E", 256), "script_sha256": {"x": "y"}}
        (d / "run.json").write_text(json.dumps(run_))
        (d / "verdict.json").write_text(json.dumps({"verdict": {"stage": vstage, "verdict": verdict_},
                                                     "plan_sha256": sha if sha_ok else "x", "health": {"invalid_run": list(flags)},
                                                     "run_sha256": run_condition_sha(run_) if cond_ok else "x"}))
        return d
    assert check_stage_a(stage_a("ga")) == []
    assert check_stage_a(tmp / "nothing")
    assert check_stage_a(stage_a("gb", verdict_="INDISTINGUISHABLE")) and check_stage_a(stage_a("gc", vstage="B"))
    assert check_stage_a(stage_a("gd", args={"scale": 0.05, "pairs": 1}, plan_n=1))      # 小さい試しの「強い」は通らない
    assert check_stage_a(stage_a("ge", sha_ok=False)) and check_stage_a(stage_a("gf", args={"stage": "test"}))
    assert check_stage_a(stage_a("gg", slots=[[4, 5]])) and check_stage_a(stage_a("gh", args={"seed": 1}))
    assert check_stage_a(stage_a("gi", clock=[15000, 500]))                              # 引数は登録どおりでも, 実際の時計が違う
    assert check_stage_a(stage_a("gj", opts=engine_options(0.05, "E", 256)))             # 実際のエンジンの設定が違う
    assert check_stage_a(stage_a("gk", flags=["反則 (非合法手か不正な宣言) があった"]))   # 最後の点検に旗がある
    assert check_stage_a(stage_a("gl", cond_ok=False))                                   # 判定が別の条件の実行のもの
    r1 = {"args": dict(regA, stage="A"), "options": {"a": 1}, "clock_ms": [1, 2]}
    assert run_condition_sha(r1) == run_condition_sha(dict(r1, resumed=["x"], head="y"))  # 条件でない欄は効かない
    assert run_condition_sha(r1) != run_condition_sha(dict(r1, clock_ms=[1, 3]))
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
    assert blind_flags(s240, "A", lim)[0] and blind_flags(s240, "test", lim)[0]
    assert blind_flags(s240, "A", lim, at40_settled=False) == ([], []) and s240["seq_at_40"] == 40
    # 例: 40 番の局の記録が遅れ, 41 番が先に記録された。40 番が届くまでは確定させない。届いたあとは終わった順の比で決まる
    fast, slow_ = [br(i, arm_ms=1600) for i in range(39)], br(39, arm_ms=100)
    early = blind_state(fast + [br(40, arm_ms=3000)], 40)          # 記録済み 40 個 (1〜39 番と 41 番)
    assert early["seq_at_40"] == 41 and blind_flags(early, "A", lim, at40_settled=False) == ([], [])
    full = blind_state(fast + [br(40, arm_ms=3000), slow_], 40)    # 40 番が届いた: 最初の 40 個は 1〜40 番
    assert full["seq_at_40"] == 40 and full["ratio_at_40"] == 0.8 and blind_flags(full, "A", lim) == ([], [])
    assert blind_state(list(reversed(later)), 40)["ratio_at_40"] == 0.9                    # 読み込む順には依らない
    # 段 B では比で無効にしない (合否の条件として判定に出す)。反則は段 B でも無効
    assert blind_flags(s240, "B", lim, final=True) == ([], [])
    assert blind_flags(blind_state(rows_ + [br(99, reason="illegal_move")], 40), "B", lim)[0]
    # 終わりの比は, 使えない局を含む組を除いて数える
    pr = [br(i, pair=i // 2) for i in range(8)] + [br(8, pair=4, arm_ms=9000), br(9, "engine_error", "INVALID", pair=4)]
    assert blind_state(pr, 40)["ratio"] == 0.5 and blind_state(pr, 40)["in_ok_pairs"] == 8 and blind_state(pr, 40)["usable"] == 9
    # 反則と異常が同じ局で起きても, 反則は数える
    assert blind_state([br(0, "engine_error", "INVALID", foul=True)], 40)["fouls"] == 1
    # 止まって調べる旗と, 確かめたあとの上限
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
    assert mg["ok"] and mg["all"]["min_ms"] == 250 and mg["all"]["moves"] == 60 and mg["slot_P"]["moves"] == 24
    assert mg["all_playing_together_s"] == 360.0 and not any(k in json.dumps(mg) for k in ('"score"', "result", "wdl"))

    def not_ok(rows__, key):
        m_ = margin(rows__)
        return m_["ok"] is False and m_["checks"][key] is False
    assert not_ok(lt[:9], "each_slot_played_one_game") and not_ok(lt[:9] + [lrow(8)], "each_slot_played_one_game")
    assert not_ok(lt[:9] + [lrow(9, t0=1243.0)], "played_together_120s")                 # 同時に対局していたのは 117 秒
    assert margin(lt[:9] + [lrow(9, t0=1240.0)])["ok"]                                   # 120 秒ちょうどは合格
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
    low = lrow(9); low["remain_ms"] = [[100], [4000]]
    assert not_ok(lt[:9] + [low], "min_remain_at_least_112ms") and margin(lt[:9] + [low])["slot_E"]["below_112ms"] == 1
    assert not_ok(lt[:9] + [lrow(9, pin_ok=False)], "no_invalid_timeout_foul_pin") is False   # br の pin は lrow が上書きする
    pm = lrow(9); pm["pin"] = [["16-27", 19], ["27", 0]]
    assert not_ok(lt[:9] + [pm], "no_invalid_timeout_foul_pin") and not_ok([pm], "each_slot_played_one_game")
    assert not_ok(lt[:9] + [lrow(9, reason="time_forfeit")], "no_invalid_timeout_foul_pin")
    assert not_ok(lt[:9] + [lrow(9, foul=True)], "no_invalid_timeout_foul_pin")
    ld = tmp / "lt_ok"
    (ld / "games").mkdir(parents=True)
    cond = {"engine_sha256": "e", "eval_sha256": "v", "options": {"a": 1}, "clock_ms": [60000, 2000], "script_sha256": {"x": "y"},
            "slots": SLOTS10}
    lt_args = dict(LOADTEST)
    (ld / "run.json").write_text(json.dumps(dict(cond, args=lt_args)))
    (ld / "plan.json").write_text(json.dumps(schedule(10, LOADTEST["seed"], 4)))
    lt_plan = schedule(10, LOADTEST["seed"], 4)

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
    yplan = schedule(20, YARDSTICK["seed"], 4)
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
    assert check_loadtest(tmp / "no_such", cond)
    # 登録と違う試しは通らない: 両側とも SlowMover 100, 段 A と同じ種, 別の割り当て, 各枠 1 局でない形, 「全部無効」の印
    for k_, v_ in (("arm_opening", 100), ("seed", REGISTERED["A"]["seed"]), ("one_game_per_slot", False), ("scale", 0.05), ("pairs", 1),
                   ("opponent", "tanuki"), ("allow_any_cpu", True)):
        (ld / "run.json").write_text(json.dumps(dict(cond, args=dict(lt_args, **{k_: v_}))))
        assert check_loadtest(ld, cond), k_
    (ld / "run.json").write_text(json.dumps(dict(cond, args=lt_args)))
    (ld / "plan.json").write_text(json.dumps(schedule(10, REGISTERED["A"]["seed"], 4)))
    assert any("割り当て" in x for x in check_loadtest(ld, cond))
    (ld / "plan.json").write_text(json.dumps(schedule(10, LOADTEST["seed"], 4)))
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
    cpus = sorted(os.sched_getaffinity(0))[:4]

    def run_cli(out_, engine, *extra, slots=1):
        sl = [f"{cpus[2 * i]},{cpus[2 * i + 1]}" for i in range(slots)]
        r = subprocess.run([sys.executable, "-B", __file__, "run", "--out", str(out_), "--pairs", "3", "--seed", "77", "--scale", "0.01",
                            "--slots", *sl, "--engine", engine, "--eval-dir", str(tmp / "ev"), "--hash-mb", "16", "--max-plies", "40",
                            "--allow-any-cpu", *extra], capture_output=True, text=True, timeout=300)
        return r.returncode, r.stdout + r.stderr
    good = wrapper("good.sh", "same")
    rc, log = run_cli(tmp / "r1", good)
    assert rc == 0 and "T284_DONE" in log and log.count("T284_GAME") == 6, log
    assert not re.search(r"p0000\dg\d|sennichite|plies=", log)                    # 進みのログに局の名前・終わり方・手数を出さない
    rows1 = load_rows(tmp / "r1")
    assert sorted(r["seq"] for r in rows1.values()) == [1, 2, 3, 4, 5, 6] and all(r["foul"] is False for r in rows1.values())
    assert all(r["pin"] == [[str(c), 0] for c in (r["pin_want"])] for r in rows1.values())
    rc, log = run_cli(tmp / "r1", good)                                              # もう一度: 指す局はない
    assert rc == 0 and "T284_GAME" not in log and "done=6" in log, log
    os.unlink(tmp / "r1" / "games" / "p00002g1.json")                               # 1 局欠けた形から続き: 番号は続きから
    rc, log = run_cli(tmp / "r1", good)
    rows1 = load_rows(tmp / "r1")
    seqs = [r["seq"] for r in rows1.values()]
    assert rc == 0 and log.count("T284_GAME") == 1 and len(set(seqs)) == 6 and rows1["p00002g1"]["seq"] == max(seqs), log
    if len(cpus) >= 4:
        rc, log = run_cli(tmp / "r2", good, "--one-game-per-slot", slots=2)         # 2 枠が 1 局ずつ (組の 1 局目だけ)
        assert rc == 3 and sorted(load_rows(tmp / "r2")) == ["p00000g0", "p00001g0"], log
    bad_engine = wrapper("bad.sh", "illegal")
    rc, log = run_cli(tmp / "r3", bad_engine)                                        # 反則 → 全部無効で止まる。続きも断る
    assert rc == 3 and "T284_ABORT" in log and "INVALID_RUN" in log, log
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
    assert rc == 5 and "T284_ABORT" in log and "FATAL" in log and (tmp / "r5" / "RUNNING").exists(), log
    assert len(load_rows(tmp / "r5")) == 0
    rc, log = run_cli(tmp / "r5", good, slots=2 if len(cpus) >= 4 else 1)
    assert rc != 0 and "後片付けなし" in log, log
    # 読めない印は無効として扱う
    (tmp / "unread").mkdir(); (tmp / "unread" / "INVALID_RUN").mkdir()
    assert invalid_marker(tmp / "unread") and invalid_marker(tmp / "r4_none") is None
    rc, log = run_cli(tmp / "r4", good, "--plan-only")
    assert rc == 0 and "T284_PLAN_OK" in log and not (tmp / "r4" / "run.json").exists() and (tmp / "r4" / "plan.json").exists(), log
    rc, log = run_cli(tmp / "r1", good, "--ack-pause", "timeouts=3")                 # 3% のつもりの 3 は断り, 何も書かない
    assert rc != 0 and not (tmp / "r1" / "acks.json").exists(), log
    rc, log = run_cli(tmp / "r1", good, "--ack-pause", "excluded=6", "timeouts=0.5")  # 旗が立っていないのに上限は上げられない
    assert rc != 0 and "立っていない" in log and not (tmp / "r1" / "acks.json").exists(), log
    rc, log = run_cli(tmp / "r1", good, "--ack-pause", "bogus=1")
    assert rc != 0
    kill_children()
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("t284_match selftest OK")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--stage", choices=["A", "B", "test"], default="test", help="この出力先の段。判定 (t284_summary.py verdict) は A か B だけ")
    r.add_argument("--pairs", type=int, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--scale", type=float, required=True, help="1 = 300 秒 + 10 秒。0.2 = 60 秒 + 2 秒 (時間の定数も同じ倍率で縮める)")
    r.add_argument("--slots", nargs="+", required=True, help="枠ごとの CPU 2 個 (例 4,5 6,7 16,17)")
    r.add_argument("--engine", required=True)
    r.add_argument("--eval-dir", required=True)
    r.add_argument("--expect-engine-sha")
    r.add_argument("--expect-eval-sha")
    r.add_argument("--hash-mb", type=int, default=256)
    r.add_argument("--arm-opening", type=int, default=50)
    r.add_argument("--arm-plies", type=int, default=40)
    r.add_argument("--opening-plies", type=int, default=4)
    r.add_argument("--max-plies", type=int, default=512)
    r.add_argument("--max-invalid", type=int, default=20, help="除いた局 (INVALID と, 置き場所が変わった局) がこれを超えたら止まる")
    r.add_argument("--ack-pause", nargs="*", default=[], metavar="KEY=VALUE",
                   help="「止まって調べる」旗で止まったあと, 調べて続けると決めた旗だけ上限を上げる: excluded=<局数> timeouts=<割合>")
    r.add_argument("--opponent", choices=sorted(OPPONENTS), help="外の相手 (物差し) との試し: 腕の席に相手を座らせる (段 test だけ)")
    r.add_argument("--opponent-engine")
    r.add_argument("--opponent-eval-dir")
    r.add_argument("--plan-only", action="store_true", help="引数の照らしと序盤の割り当てだけして終わる (エンジンを起こさない)")
    r.add_argument("--loadtest-dir", help="段 A を初めて始めるとき必須: 合格した 10 枠の試しの出力先")
    r.add_argument("--ack-unclean", action="store_true",
                   help="前の実行が後片付けなしで終わった (印 RUNNING が残っている) あと, ログと出力先を確かめて続けると決めたときに付ける")
    r.add_argument("--one-game-per-slot", action="store_true", help="時計の余裕の試し用: 各枠 1 局だけ (段 A / B では使えない)")
    r.add_argument("--allow-any-cpu", action="store_true")
    r.add_argument("--exclude-run", nargs="*", default=[], help="種:組の数。その実行の序盤の局面を使わない (試しなど)")
    r.add_argument("--exclude-plan", nargs="*", default=[], help="ほかの実行の plan.json。その序盤の局面を使わない (前の段)")
    r.add_argument("--stage-a-dir", help="段 B のとき必須: 段 A の出力先 (判定が「強い」で, 事前登録どおりかを始める前に照らす)")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.pairs < 1 or not 0 < a.scale <= 1 or a.opening_plies < 0 or a.opening_plies % 2:
        ap.error("pairs >= 1, 0 < scale <= 1, 序盤の手数は 0 以上の偶数")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
