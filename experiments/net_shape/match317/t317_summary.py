#!/usr/bin/env python3
# Task 317: experiments/net_shape/match313/t313c_summary.py の写し (名前 T313C -> T317, 盤ごとの記述, health に読む速さの点検)。
# Task 313 §3.2: experiments/net_shape/match/t312_summary.py の写し (名前 T312 -> T317, 実行役 t317_match を読む, selftest の時間切れの旗を上限 1.0 に合わせた)。
# Task 301: experiments/book_mine/match/t300_summary.py の写し (名前だけ T300 -> T301, 実行役 t317_match を読む)。
"""Task 288 (定跡あり 対 定跡なし) の集計 (結果を見る前に固定)。Task 284 の集計の写しで, 判定の式・幅・語は同じ
 (組ごとの引き直し, 種 284)。違うのは: 「腕の序盤の消費が基準の 85% を超えたら無効」をなくしたこと, 記述を足したこと
(同じ出だしの組をまとめて引き直した幅も記述として並べる)。読むだけ (verdict だけ, 出力先に verdict.json を 1 回書く)。

  $VENV_PY -B experiments/net_shape/match317/t317_summary.py health  <出力先>   勝敗を出さない点検 (途中で見てよい。表示するだけ)
  $VENV_PY -B experiments/net_shape/match317/t317_summary.py margin  <出力先>   時計の余裕の点検 (勝敗を出さない。10 枠の試し用)
  $VENV_PY -B experiments/net_shape/match317/t317_summary.py verdict <出力先>   全部の局が終わってから 1 回だけ。段 (A / B) は
                                                                    出力先の run.json から読む。結果は <出力先>/verdict.json
  $VENV_PY -B experiments/net_shape/match317/t317_summary.py selftest

決まり (reports/task300_book_match.md §5・§6):
- 単位は組 (同じ序盤の 2 局, 腕の先後を入れ替え)。組の得点 = 腕の 2 局の得点の平均 (勝ち 1, 引き分け 0.5, 負け 0)。
- 2 局とも使える組だけを使う (INVALID の局か, エンジンの CPU・nice が変わっていた局がある組は除いて数を書く)。時間切れは負けとして入れる。
- 差 (Elo) = −400·log10(1/p − 1), p = 組の得点の平均。**判定に使う 95% の幅**は, 組を引き直す bootstrap (20,000 回, seed 284,
  Task 284 と同じ式) の 2.5%・97.5% 点 (ci95)。測る量は「出だしの表の頻度で重みを付けた, 定跡なしの自分に対する得」。
  出だしの群 (最初の 4 手のあとの局面が同じ組の集まり) ごとに引き直す幅 (seed 285, ci95_groups) は記述で, 判定には使わない。
- 段 A: 幅の下の端 > 0 → 強い / 上の端 < 0 → 弱い / ほか → 区別できない。
  感度の確かめ: 時間切れの局を含む組を除いた差も出す。「強い」をそのまま強さと読む (reading = STRENGTH) のは, 除いても
  下の端 > 0 のときだけ。そうでなければ「時間切れを避けた分かもしれない」(MAYBE_TIMEOUT_AVOIDANCE)。
- 段 B は Task 288 では作らない (実行役が --stage B を断る。下の段 B のコードは使われない)。
- 記述 (判定には使わない): 腕が定跡の手として指した手の数 (局の記録の book_move, 5 手目から。局ごとの中央値, 腕が先手のとき・後手のとき)
  と, 最初の 4 手 (決めた手) の間に定跡の手として返して捨てた手の数。両側の自分の最初の 20 手の消費, 消費が 50 ms 未満だった手の数,
  序盤 (40 手目まで) の消費の比, 腕が先手の局だけ・後手の局だけの得点率, 出だしの群の数・一番大きい群の組の数・多い 5 群の得点,
  群ごとに引き直した幅, 40 手目まで同じ手順の局の割合, 20・40・60 手目の局面が同じ局の集まり方。
- verdict は予定の局がそろっていないと出さない。反則の局がある出力先には出さない。
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import statistics as st
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t317_match as M          # noqa: E402  (実行の条件のハッシュ run_condition_sha を同じ関数で数える)

REPS, SEED = 20000, 284
SEED_CLUSTER = 285        # 記述に出す, 出だしの群ごとの引き直しの種 (判定に使う組ごとの引き直しの種 284 とは別)
RATIO_MAX_B = 0.85        # (使われない段 B のコードだけが読む)
QUICK_MS = 50             # 記述用: 消費がこれ未満の手を「すぐ指した手」と数える (腕では定跡で指した手の見当)
DROP_PT = 10.0            # 急な落ち: 勝率の目安で 10 ポイント以上 (負けの台帳の道具と同じ形)
BANDS = ((1, 40), (41, 80), (81, 120), (121, 9999))


def load(out):
    out = Path(out)
    meta = json.loads((out / "run.json").read_text())
    meta["acks"] = M.read_acks(out)       # 調べたあとで上げた「止まって調べる」旗の上限 (実行役が書く)
    meta["marker"] = M.invalid_marker(out)       # 「全部無効」の根拠 (反則の証拠 fouls/ か, 実行役の印 INVALID_RUN)
    rows = [json.loads(p.read_text()) for p in sorted((out / "games").glob("p*.json"))]
    meta["out"] = str(out)
    meta["plan"] = None
    if (out / "plan.json").exists():
        plan = json.loads((out / "plan.json").read_text())
        meta["plan"] = plan
        meta["planned_ids"] = sorted(g["game_id"] for games in plan for g in games)
    else:
        meta["planned_ids"] = None        # 割り当ての記録がない出力先 (古い試し) は, 点検だけできる
    return meta, rows


def elo(p):
    if p <= 0:
        return -math.inf
    if p >= 1:
        return math.inf
    return -400 * math.log10(1 / p - 1)


_KEYS = {}


def opening_key(r):
    """局の出だし (最初の決めた手) を指したあとの局面。同じ局面の組を 1 つの群として引き直す。"""
    if r["opening"] not in _KEYS:
        _KEYS[r["opening"]] = M.position_key(r["opening"].split())
    return _KEYS[r["opening"]]


def pair_scores(rows, drop_timeouts=False):
    table, dropped = pair_table(rows, drop_timeouts)
    return [sc for sc, _ in table], dropped


def pair_table(rows, drop_timeouts=False):
    """([(組の得点, 出だしの群)], 除いた組の数)。"""
    by = {}
    for r in rows:
        by.setdefault(r["pair"], []).append(r)
    scores, dropped = [], 0
    for _, games in sorted(by.items()):
        if len(games) != 2:
            continue
        if not all(M.usable(g) for g in games):       # INVALID の局か, エンジンの置き場所が変わった局がある組は除く
            dropped += 1
            continue
        if drop_timeouts and any(g["reason"] == "time_forfeit" for g in games):
            dropped += 1
            continue
        scores.append((sum(g["arm_score"] for g in games) / 2, opening_key(games[0])))
    return scores, dropped


def bootstrap(scores, reps=REPS, seed=SEED):
    rng = random.Random(seed)
    n = len(scores)
    means = sorted(sum(rng.choices(scores, k=n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def bootstrap_groups(table, reps=REPS, seed=SEED_CLUSTER):
    """出だしの群を重複ありで群の数だけ引き, 引いた群の中の組を全部使った得点の平均の, 2.5%・97.5% 点。table = [(組の得点, 群)]。"""
    groups = {}
    for sc, key in table:
        g = groups.setdefault(key, [0.0, 0])
        g[0] += sc
        g[1] += 1
    gl = [groups[k] for k in sorted(groups)]
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        tot = n = 0
        for g in rng.choices(gl, k=len(gl)):
            tot += g[0]
            n += g[1]
        means.append(tot / n)
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def win_rate(cp):
    return 100 / (1 + math.exp(-cp / 600))


def side_stats(r, side):
    """1 局の片側 (0 = 先手, 1 = 後手) の, 手ごとの (手数, 消費 ms, 残り ms, 評価値)。
    消費は「時計から引いた時間」(charged_ms。本番の時計では秒へ切り捨てたあと)。古い記録で無ければ実際にかかった時間。"""
    first = r["opening_plies"] + 1 + ((side - r["opening_plies"]) % 2)
    spent = r.get("charged_ms") or r["used_ms"]
    return [(first + 2 * i, u, rem, sc) for i, (u, rem, sc) in
            enumerate(zip(spent[side], r["remain_ms"][side], r["score_cp"][side]))]


def med(x):
    return round(st.median(x), 1) if x else None


def side_acc(meta, rows):
    """腕と基準それぞれの, 局ごと・手ごとの値を集める (有効な局だけ)。"""
    arm_plies = meta["args"]["arm_plies"]
    acc = {n: {"open_ms": [], "open_moves": [], "min_remain": [], "final": [], "hit": 0, "miss": 0, "quick": [], "book_black": [], "book_white": [], "book_forced": [], "first20": [],
               "per_move_open": [], "per_move_later": [], "drops": {f"{lo}-{hi}": [0, 0] for lo, hi in BANDS}}
           for n in ("arm", "base")}
    for r in M.pair_ok_rows(rows):         # 使えない局を含む組は, 組ごと除く
        for side in (0, 1):
            name = "arm" if (side == 0) == r["arm_black"] else "base"
            a = acc[name]
            ms = side_stats(r, side)
            op = [u for ply, u, _, _ in ms if ply <= arm_plies]
            a["open_ms"].append(sum(op))
            a["open_moves"].append(len(op))
            a["per_move_open"] += op
            a["per_move_later"] += [u for ply, u, _, _ in ms if ply > arm_plies]
            a["quick"].append(sum(u < QUICK_MS for _, u, _, _ in ms))
            bk = (r.get("book_move") or [[], []])[side]
            forced = r.get("forced_plies", 0)          # 決めた手の間に返して捨てた手は, 指した定跡の手とは別に数える
            a["book_black" if side == 0 else "book_white"].append(sum(bool(x) for (ply, *_), x in zip(ms, bk) if ply > forced))
            a["book_forced"].append(sum(bool(x) for (ply, *_), x in zip(ms, bk) if ply <= forced))
            a["first20"].append(sum(u for _, u, _, _ in ms[:20]))
            if ms:
                a["min_remain"].append(min(rem for _, _, rem, _ in ms))
            a["final"].append(r["final_ms"][side])
            a["hit"] += r["ponder_hit"][side]
            a["miss"] += r["ponder_miss"][side]
            for (p0, _, _, s0), (_, _, _, s1) in zip(ms, ms[1:]):
                if s0 is None or s1 is None or not 10 <= win_rate(s0) <= 90:
                    continue
                for lo, hi in BANDS:
                    if lo <= p0 <= hi:
                        d = a["drops"][f"{lo}-{hi}"]
                        d[0] += 1
                        d[1] += win_rate(s0) - win_rate(s1) >= DROP_PT
    return acc


def describe(meta, rows):
    """腕と基準の側ごとの記述 (残り, ポンダー, 急な落ち)。負けた側が分かりうるので, 判定のときにだけ出す。"""
    out = {}
    stt = M.blind_state(rows, meta["args"]["arm_plies"])
    out["opening_ratio_arm_over_base"] = round(stt["ratio"], 3) if stt["ratio"] is not None else None      # 記述だけ (止める条件ではない)
    for n, a in side_acc(meta, rows).items():
        out[n] = {
            "opening_ms_per_move_median": med(a["per_move_open"]), "later_ms_per_move_median": med(a["per_move_later"]),
            "min_remain_ms_median": med(a["min_remain"]), "final_remain_ms_median": med(a["final"]),
            "moves_under_50ms_per_game_median": med(a["quick"]),
            # 定跡の手として指した手の数 (5 手目から。実行役が bestmove の直前の info の形で見分けた印)。局ごとの中央値, その側が先手のとき・後手のとき
            "book_moves_per_game_median": {"as_black": med(a["book_black"]), "as_white": med(a["book_white"])},
            # 最初の決めた手の間に, 定跡の手として返した (捨てた) 手の数。局ごとの中央値
            "book_replies_in_forced_plies_median": med(a["book_forced"]),
            "first20_own_moves_ms_median": med(a["first20"]), "opening_ms_per_game_median": med(a["open_ms"]),
            "ponder_hit_rate": round(a["hit"] / (a["hit"] + a["miss"]), 3) if a["hit"] + a["miss"] else None,
            "drops_by_ply": {k: {"moves": v[0], "drops": v[1]} for k, v in a["drops"].items()},
        }
    return out


def health(meta, rows):
    """途中で見てよい点検。出すのは, 進み具合と, 止める条件 (事前登録 §6) に要る値だけ。勝敗や, 負けた側が分かる値は出さない。
    数え方は実行役が 1 局ごとに使うもの (t317_match.blind_state / blind_flags) と同じ。"""
    total = 2 * meta["args"]["pairs"]
    valid = [r for r in rows if r["result"] != "INVALID"]
    stt = M.blind_state(rows, meta["args"]["arm_plies"])
    out = {"games": len(rows), "planned": total, "usable": stt["usable"], "invalid": stt["invalid"], "pin_moved_games": stt["pin_moved"],
           # Task 313 (統計 k1 高 3): 全部の局が済むまで, 時間切れの数は出さない (負けの一部を表すので)
           # Codex k2 高: 途中は終わり方の数を全部出さない (時間切れだけ外すと, games − 和 で逆算できる)
           "reasons": ({k: sum(r["reason"] == k for r in rows) for k in sorted({r["reason"] for r in rows})}
                       if len(rows) >= total else {}),
           "wall_s_median": med([r["wall_s"] for r in valid]),
           "wall_s_mean": round(st.mean([r["wall_s"] for r in valid]), 1) if valid else None}
    # 定跡の手として返した手の合計 (腕は 1 以上, 基準は 0 のはず。終わったあとの点検の「実験に固有の印」。勝敗は分からない)
    def book_total(arm):
        return sum(bool(x) for r in valid for side in (0, 1) if ((side == 0) == r["arm_black"]) == arm
                   for x in (r.get("book_move") or [[], []])[side])
    out["book_moves_total"] = {"arm": book_total(True), "base": book_total(False)}
    # 腕が後手の局のうち, 腕が定跡の手を 1 つも返さなかった局の数 (この定跡は後手番だけ: 腕が先手の局は数えない)。
    # 出だしによっては後手の定跡に入らない局もありうるので 0 とは限らない。障害の見分けは, 腕が後手の局の数と比べる
    # (全部が定跡の手なしなら, 定跡が引けていない)。勝敗は分からない
    # 側で分けた数なので, 局が少ないうちは出さない (時間切れの局の側が分かりうる: 序盤の消費と同じく 40 局から)
    arm_white = [r for r in valid if not r["arm_black"]]
    many = len(rows) >= total        # Task 313 (統計 k2 高): 側ごとの数は全部の局が済んでから (元は 40 局から)
    out["arm_white_games"] = len(arm_white) if many else None
    out["arm_games_without_book_move"] = sum(not any((r.get("book_move") or [[], []])[1]) for r in arm_white) if many else None
    # 腕が後手の局のうち, 決めた手の間の腕の最初の手 (2 手目。どの出だしでも定跡の局面) で定跡の手を返さなかった局の数 (0 のはず。
    # 途中から定跡が引けなくなった障害の見分け) と, 決めた手のあと (5 手目から) に腕が定跡の手を 1 つでも返した局の数 (記述)
    np_ = meta["args"].get("opening_plies", 4) // 2
    # 腕が 2 手目を返した局だけ (決めた手の間に実際に返した手の記録 forced_reply で見る: 時間切れで返事がない手も
    # book_move には False として入るので, そちらでは見ない)
    asked = [r for r in arm_white if (r.get("forced_reply") or [[], []])[1][:1]]
    out["arm_white_never_asked"] = len(arm_white) - len(asked) if many else None
    out["arm_white_no_book_at_first_move"] = sum(not r["book_move"][1][0] for r in asked) if many else None
    out["arm_white_book_after_opening"] = sum(any((r.get("book_move") or [[], []])[1][np_:]) for r in arm_white) if many else None
    # 側ごとの序盤の消費と比は, 40 局から出す (局が少ないうちは, 時間切れの局の負けた側が消費から分かりうる)
    show = len(rows) >= M.RATIO_AT
    out["opening_charged_ms_median"] = stt["opening_ms"] if show else None
    out["opening_ratio_arm_over_base"] = round(stt["ratio"], 3) if stt["ratio"] is not None and show else None
    out["opening_ratio_at_40"] = round(stt["ratio_at_40"], 3) if stt["ratio_at_40"] is not None else None
    final = len(rows) == total
    # 全部を無効にする旗 (反則) と, 止まって調べる旗 (除いた局の数 / 時間切れの割合)。実行役と同じ関数・同じ上限
    lim = M.pause_limits(meta["args"].get("max_invalid", 20), meta.get("acks"))
    stage = meta["args"].get("stage")
    if meta.get("opponent"):
        # 外の相手との試し: 実行役と同じ扱い (「腕」の席は相手なので比は旗にしない。止まるのは反則のときだけ)
        stage, lim = "B", {"excluded": total, "timeouts": 1.0}
    # (Task 288 では「最初の 40 個の比」の旗はない。比は記述に出るだけ。全部を無効にする旗は反則だけ)
    inv, pause = M.blind_flags(stt, stage, lim, final=final, at40_settled=final)
    if meta.get("marker") and not inv:
        inv = [meta["marker"]]            # 実行役が残した「全部無効」の印 (記録に入らなかった反則の局など)
    out["invalid_run"], out["pause"] = inv, pause
    return out


def nps_check(rows):
    """Task 317 §3.6: 読む速さの点検 (点検をコミットする前に読む)。局ごとの 1 本の, 手ごとの nps の中央値が線 (M.NPS_FLOOR) を
    下回ったか nps が無かった側の数と, その局の盤と始めた時刻だけ。側・エンジン・終わり方・勝敗・エンジンごとの値は出さない
    (コードの観点 c1 高 4, c2 高 1・中 3)。エンジンごと・盤ごとの中央値は判定のあとに mt が記述として出す。"""
    fails = {}
    for r in rows:
        if not M.usable(r):
            continue
        n = sum(1 for side in (0, 1) if (lambda x: x is None or x < M.NPS_FLOOR[M.engine_of(r, side)])(M.side_nps(r, side)))
        if n:
            k_ = (r["slot"][0], str(r.get("started", "")))
            fails[k_] = fails.get(k_, 0) + n
    return {"games": sum(1 for r in rows if M.usable(r)), "fail_sides": sum(fails.values()),
            "fail_games": [{"board": b, "started": t, "sides": n} for (b, t), n in sorted(fails.items(), key=lambda kv: kv[0][1])]}


def nps_medians(rows):
    """Task 317 (記述, 判定のあと): エンジン × 盤ごとの, 局ごとの中央値の中央値と, 盤ごとの比 (幅 1536 ÷ 幅 512)。"""
    vals = {}
    for r in rows:
        if not M.usable(r):
            continue
        for side in (0, 1):
            x = M.side_nps(r, side)
            if x is not None:
                vals.setdefault((M.engine_of(r, side), r["slot"][0]), []).append(x)
    out = {f"{e}@{b}": med(v) for (e, b), v in sorted(vals.items())}
    for b in sorted({b for _, b in vals}):
        hp, sf = med(vals.get(("f_hp512", b), [])), med(vals.get(("f_sf1536", b), []))
        out[f"ratio@{b}"] = round(sf / hp, 4) if hp and sf else None
    return out


def check_complete(meta, rows):
    have = sorted(r["game_id"] for r in rows)
    if meta.get("planned_ids") is None:
        raise SystemExit("序盤の割り当て (plan.json) がない。verdict は出さない")
    if have != meta["planned_ids"] or len(have) != 2 * meta["args"]["pairs"]:
        raise SystemExit(f"予定の局がそろっていない ({len(have)}/{len(meta['planned_ids'])})。verdict は出さない")


def estimate(table):
    """table = [(組の得点, 出だしの群)]。判定に使う幅 (ci95) は組ごとの引き直し (種 284, Task 284 と同じ式): 出だしは決まった頻度の表から
    重複ありで独立に引き, 各組は別の対局として指すので, 組の得点は独立同分布。測る量は「出だしの表の頻度で重みを付けた得」。
    群ごとの引き直しの幅 (ci95_groups) と, 多い 5 群の得点は記述で, 判定には使わない。"""
    scores = [sc for sc, _ in table]
    p = sum(scores) / len(scores)
    lo, hi = bootstrap(scores)
    lo_g, hi_g = bootstrap_groups(table)
    groups = {}
    for sc, key in table:
        groups.setdefault(key, []).append(sc)
    top = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:5]
    return p, {"pairs_used": len(scores), "score": round(p, 4), "elo": round(elo(p), 1),
               "ci95": [round(elo(lo), 1), round(elo(hi), 1)],
               "ci95_groups": [round(elo(lo_g), 1), round(elo(hi_g), 1)],
               "ci95_groups_note": "出だしの型を, もっと大きな母集団からの標本とみなしたときの幅。この実験の量の幅ではない (記述だけ)",
               "opening_groups": len(groups), "largest_group_pairs": max(len(v) for v in groups.values()),
               "top_groups": [{"position": k, "pairs": len(v), "score": round(sum(v) / len(v), 4)} for k, v in top],
               "pair_sd": round(st.pstdev(scores), 4)}, elo(lo), elo(hi)


def same_position(use, plies=(20, 40, 60)):
    """記述: N 手目の局面 (盤・手番・持ち駒) が同じ局の集まり方。手順が違っても同じ局面なら同じに数える。N 手に満たない局は数えない。
    局の記録の手が読めなければ None。"""
    import cshogi
    seen = {n: {} for n in plies}
    try:
        for r in use:
            b = cshogi.Board()
            for i, m in enumerate(r.get("moves", "").split()[:max(plies)], 1):
                if m not in {cshogi.move_to_usi(x) for x in b.legal_moves}:
                    return None
                b.push_usi(m)
                if i in seen:
                    k = " ".join(b.sfen().split()[:3])
                    seen[i][k] = seen[i].get(k, 0) + 1
    except Exception:  # noqa: BLE001 - 記述だけ。判定を止めない
        return None
    out = {}
    for n, c in seen.items():
        g = sum(c.values())
        out[str(n)] = {"games": g, "distinct_positions": len(c), "largest": max(c.values()) if c else 0,
                       "share_of_games_in_repeated_positions": round(sum(v for v in c.values() if v > 1) / g, 4) if g else None}
    return out


def verdict(meta, rows, stage):
    """段 A: 強さの判定。段 B: 本番の時計での仕組みの確かめ (勝敗は読まないし, 出さない)。"""
    check_complete(meta, rows)
    if stage == "B":
        return verdict_mechanism(meta, rows)
    table, dropped = pair_table(rows)
    if not table:
        raise SystemExit("有効な組がない")
    p, est, lo, hi = estimate(table)
    by = {}
    for r in rows:
        by.setdefault(r["pair"], []).append(r)
    use = [r for games in by.values() if all(M.usable(g) for g in games) for r in games]      # 使った組の局
    out = {"stage": stage, "pairs_dropped": dropped, **est,
           "wdl_arm": [sum(r["result"] == k for r in use) for k in ("arm", "draw", "base")]}
    out["verdict"] = "STRONGER" if lo > 0 else ("WEAKER" if hi < 0 else "INDISTINGUISHABLE")
    # 感度の確かめ (事前登録 §5): 時間切れの局を含む組を除いた差。「強い」をそのまま強さと読むのは, 除いても下の端 > 0 のときだけ
    s2, d2 = pair_table(rows, drop_timeouts=True)
    if s2:
        _, est2, lo2, _ = estimate(s2)
        out["without_timeout_pairs"] = dict(est2, pairs_dropped=d2)
    else:
        lo2 = -math.inf
        out["without_timeout_pairs"] = None
    if out["verdict"] == "STRONGER":
        out["reading"] = "STRENGTH" if lo2 > 0 else "MAYBE_TIMEOUT_AVOIDANCE"
    else:
        out["reading"] = None
    # 記述: 腕の先後ごと, 枠の種類ごと (P コア = CPU 16 未満, E コア = 16 以上)
    desc = {}
    for name, key in (("arm_black", lambda r: r["arm_black"]), ("arm_white", lambda r: not r["arm_black"]),
                      *((f"board_{b[0]}", (lambda r, b=b: r["slot"][0] == b[0])) for b in M.SLOTS10)):     # Task 317: 盤ごと
        g = [r for r in use if key(r)]
        if g:
            sc = sum(r["arm_score"] for r in g) / len(g)
            desc[name] = {"games": len(g), "score": round(sc, 4), "elo": round(elo(sc), 1)}
    out["descriptive"] = desc
    # 記述: 40 手目まで同じ手順の局 (同じ筋の繰り返し)。40 手に満たない局は終わりまでの手順で比べる
    lines = {}
    for r in use:
        k = " ".join(r.get("moves", "").split()[:40])
        lines[k] = lines.get(k, 0) + 1
    out["same_line_to_40"] = {"games": len(use), "distinct_lines": len(lines), "largest": max(lines.values()),
                              "share_of_games_in_repeated_lines": round(sum(n for n in lines.values() if n > 1) / len(use), 4)}
    out["same_position"] = same_position(use)
    # 時間切れで負けた数 (腕, 基準)。途中の点検には出さない
    out["time_forfeit_losses"] = {"arm": sum(r["reason"] == "time_forfeit" and r["result"] == "base" for r in use),
                                  "base": sum(r["reason"] == "time_forfeit" and r["result"] == "arm" for r in use)}
    return out


def verdict_mechanism(meta, rows):
    """段 B (300 秒 + 10 秒, 10 組 20 局): 本番の時計でも仕組みが効くかの確かめ。合格 = 3 つとも:
    序盤の消費の比 (腕 ÷ 基準) < 0.85 / 腕の最小の残りの中央値 > 基準の最小の残りの中央値 / 時間切れ 0。
    最小の残り = 1 局の中で, その側が指した直後の残りの最小。勝敗は数えない。"""
    stt = M.blind_state(rows, meta["args"]["arm_plies"])
    acc = side_acc(meta, rows)
    mr = {n: (st.median(acc[n]["min_remain"]) if acc[n]["min_remain"] else None) for n in ("arm", "base")}
    checks = {
        "opening_ratio_below_0.85": stt["ratio"] is not None and stt["ratio"] < RATIO_MAX_B,
        "arm_min_remain_above_base": mr["arm"] is not None and mr["base"] is not None and mr["arm"] > mr["base"],
        "no_time_forfeit": stt["timeouts"] == 0,
    }
    return {"stage": "B", "verdict": "MECHANISM_OK" if all(checks.values()) else "MECHANISM_NG", "checks": checks,
            "opening_ratio_arm_over_base": round(stt["ratio"], 3) if stt["ratio"] is not None else None,
            "opening_charged_ms_median": stt["opening_ms"], "min_remain_ms_median": mr,
            "time_forfeits": stt["timeouts"], "games_used": stt["in_ok_pairs"], "games_not_used": stt["done"] - stt["in_ok_pairs"]}


def yardstick(meta, rows):
    """外の相手 (物差し) との試しの数え上げ (設計のための測定で, 判定ではない)。出すのは, 採用から見た勝率と時間切れの数だけ。
    記録では相手が「腕」の席, 採用が「基準」の席。使えない局 (異常, 置き場所が変わった) は除く (組は見ない)。
    勝率を出すのは, 予定の局が全部そろっていて, 「全部無効」の根拠 (反則の証拠・印) がないときだけ。時間切れなどの数はいつでも出す。"""
    use = [r for r in rows if M.usable(r)]
    w, d, l = (sum(r["result"] == k for r in use) for k in ("base", "draw", "arm"))
    n = len(use)
    out = {"opponent": (meta.get("opponent") or {}).get("name"), "games_planned": 2 * meta["args"]["pairs"], "games_done": len(rows),
           "games_used": n,
           "time_forfeit_losses": {"adopted": sum(r["reason"] == "time_forfeit" and r["result"] == "arm" for r in use),
                                   "opponent": sum(r["reason"] == "time_forfeit" and r["result"] == "base" for r in use)},
           "invalid": sum(r["result"] == "INVALID" for r in rows), "pin_moved_games": sum(M.pin_moved(r) for r in rows)}
    # 勝率を出すのは, 登録の形 (20 組 40 局) で流して全部そろい, 反則の証拠・無効の印・反則のあった局・後片付けなしの印が
    # どれもないときだけ (実行役の check_yardstick)
    if meta.get("out"):          # 登録の割り当てを作り直すために, 実行のときと同じ序盤の局面の一覧を読む
        M.load_pool(meta["args"]["openings"], want_sha=meta.get("openings_sha256"))
    why = M.check_yardstick(meta, meta.get("plan"), rows, meta["out"]) if meta.get("out") else ["出力先が分からない"]
    if why or not n:
        out.update(complete=False, why=why, adopted_wins_draws_losses=None, adopted_score=None, adopted_score_se=None)
    else:
        p = (w + 0.5 * d) / n
        out.update(complete=True, adopted_wins_draws_losses=[w, d, l], adopted_score=round(p, 3),
                   adopted_score_se=round(math.sqrt(p * (1 - p) / n), 3))
    return out


REDUCED = True   # Task 313 (Codex k2 中): verdict.json は点検と記録だけ。数 (語・Elo・幅・側ごとの得点) は書かない (§3.2 の数は clock_C.json だけ)


def save_verdict(out):
    """判定は出力先ごとに 1 回だけ。保存先は <出力先>/verdict.json に固定。錠を取り, もうあれば断り, 計算して一時ファイルに書き,
    「なければ作る」(link) で確定する。途中で止められても, 残るのは一時ファイルだけ (次の判定を妨げない)。書いた文を返す。"""
    import fcntl
    out = Path(out)
    meta, rows = load(out)
    stage = meta["args"].get("stage")
    if stage not in ("A", "B"):
        raise SystemExit(f"この出力先の段は {stage}。判定を出すのは段 A か B だけ")
    final = out / "verdict.json"
    lock_f = open(out / "verdict.lock", "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("判定を出している最中のプロセスがある")
    if final.exists():
        raise SystemExit(f"判定は 1 回だけ。もう出ている: {final}")
    if M.unclean(out):
        raise SystemExit("後片付けなしで終わった印 (RUNNING) が残っているので判定を出さない。ログと出力先を確かめ, 実行役を --ack-unclean で流し直してから")
    check_complete(meta, rows)
    h = health(meta, rows)
    if h["invalid_run"]:
        # 全部を無効にする旗 (反則) があるときは, 判定を出さない (事前登録 §6)。判定の 1 回は使わない。
        raise SystemExit("この出力先は全部無効なので判定を出さない: " + " / ".join(h["invalid_run"]))
    if h["pause"]:
        # 「止まって調べる」旗が, 確かめられないまま残っている (最後の局で初めて立った場合も)。調べてから, 実行役の --ack-pause で
        # 確かめた旗の上限を上げる。判定の 1 回は使わない
        raise SystemExit("止まって調べる旗が残っているので判定を出さない: " + " / ".join(h["pause"]))
    v_ = verdict(meta, rows, stage)                        # 計算はする (数え方の点検を通す) が, REDUCED なら書かない
    if REDUCED:
        res = {"verdict": {"stage": stage, "pairs_used": v_.get("pairs_used"), "note": "Task 313: 数は clock_C.json だけ (§11)"},
               "health": h, "plan_sha256": meta["plan_sha256"], "run_sha256": M.run_condition_sha(meta),
               "made": time.strftime("%F %T"), "summary_sha256": M.sha256(Path(__file__))}
        text = json.dumps(res, ensure_ascii=False, indent=1) + "\n"
        tmp = out / f"verdict.json.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, final)
        finally:
            os.unlink(tmp)
        return text
    res = {"verdict": v_, "health": h, "by_side": describe(meta, rows),
           "plan_sha256": meta["plan_sha256"], "run_sha256": M.run_condition_sha(meta), "made": time.strftime("%F %T"),
           "summary_sha256": M.sha256(Path(__file__))}
    text = json.dumps(res, ensure_ascii=False, indent=1) + "\n"
    tmp = out / f"verdict.json.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, final)            # もうあれば失敗する (上書きしない)
    finally:
        os.unlink(tmp)
    return text


def selftest():
    global REDUCED
    REDUCED = False                                         # 元の判定の数え方を確かめる (Task 313 の縮めた形は最後に確かめる)
    ops = {}                                                # 偽の出だし: 組ごとに違う局面 (平手から無作為の 4 手, 60 個を回して使う)
    for i in range(300):
        mv_ = M.make_opening(100 + i, 4)
        if mv_ is not None and len(ops) < 60:
            ops.setdefault(M.position_key(mv_), " ".join(mv_))
    ops = sorted(ops.values())
    assert len(ops) == 60

    def row(pair, g, score, reason="resign", arm_black=True, cpu=16, used=None, remain=None, opening=None):
        res = "INVALID" if score is None else {1.0: "arm", 0.5: "draw", 0.0: "base"}[score]
        u = used or [[1000] * 30, [2000] * 30]
        return {"game_id": f"p{pair:05d}g{g}", "pair": pair, "g": g, "result": res, "arm_score": score, "reason": reason,
                "opening": opening or ops[pair % 60], "moves": f"m{pair} m{g}",
                "arm_black": arm_black, "slot": [cpu, cpu + 1], "plies": 64, "opening_plies": 4, "wall_s": 10.0,
                "used_ms": u, "remain_ms": remain or [[5000] * 30, [4000] * 30], "score_cp": [[0] * 30, [0] * 30],
                "ponder_hit": [20, 10], "ponder_miss": [10, 20], "final_ms": [5000, 4000],
                "pin": [[str(cpu), 0], [str(cpu + 1), 0]], "pin_want": [str(cpu), str(cpu + 1)]}

    def meta_for(pairs):
        return {"args": {"pairs": pairs, "arm_plies": 40, "max_invalid": 20},
                "planned_ids": sorted(f"p{i:05d}g{g}" for i in range(pairs) for g in (0, 1))}

    def refuses(fn, *a):
        try:
            fn(*a)
        except SystemExit:
            return True
        return False

    meta = meta_for(4)
    # 1. 組の得点と, 除く組 (INVALID の局, エンジンの置き場所が変わった局)
    rows = [row(0, 0, 1.0), row(0, 1, 0.5, arm_black=False), row(1, 0, 0.0), row(1, 1, 1.0, arm_black=False),
            row(2, 0, 1.0), row(2, 1, None, reason="engine_error", arm_black=False), row(3, 0, 1.0), row(3, 1, 1.0, arm_black=False)]
    assert pair_scores(rows) == ([0.75, 0.5, 1.0], 1)
    v = verdict(meta, rows, "A")
    assert v["pairs_used"] == 3 and v["pairs_dropped"] == 1 and abs(v["score"] - 0.75) < 1e-9 and abs(v["elo"] - 190.8) < 0.1, v
    assert v["wdl_arm"] == [4, 1, 1]                        # 使った 3 組の 6 局
    moved = [dict(r) for r in rows]; moved[6]["pin"] = [["16-27", 19], ["17", 0]]      # 組 3 の 1 局が動かされた
    assert pair_scores(moved) == ([0.75, 0.5], 2) and verdict(meta, moved, "A")["wdl_arm"] == [2, 1, 1]
    nopin = [dict(r) for r in rows]; nopin[0]["pin"] = [None, ["17", 0]]
    assert pair_scores(nopin) == ([0.5, 1.0], 2)
    # 2. そろっていない, 予定と違う局が混ざる → 出さない
    flat = [row(i, g, 0.5, arm_black=(g == 0)) for i in range(4) for g in (0, 1)]
    wrong = [dict(r) for r in flat]; wrong[0]["game_id"] = "p00009g0"
    assert refuses(verdict, meta, rows[:-1], "A") and refuses(verdict, meta, wrong, "A")
    assert refuses(verdict, dict(meta, planned_ids=None), flat, "A")
    # 3. 段 A の 3 通りの判定。bootstrap は seed で決まる
    assert bootstrap([0.5, 1.0, 0.0, 0.5] * 10) == bootstrap([0.5, 1.0, 0.0, 0.5] * 10)
    v = verdict(meta, flat, "A")
    assert v["verdict"] == "INDISTINGUISHABLE" and v["reading"] is None
    strong = [row(i, g, 1.0 if (i + g) % 4 else 0.5, arm_black=(g == 0)) for i in range(40) for g in (0, 1)]
    v = verdict(meta_for(40), strong, "A")
    assert v["verdict"] == "STRONGER" and v["reading"] == "STRENGTH" and v["without_timeout_pairs"]["pairs_dropped"] == 0
    weak = [dict(r, arm_score=1 - r["arm_score"], result={"arm": "base", "draw": "draw"}[r["result"]]) for r in strong]
    assert verdict(meta_for(40), weak, "A")["verdict"] == "WEAKER"
    # 4. 感度の確かめ: 腕の勝ちが全部「基準の時間切れ」なら, 「強い」でも読みは「時間切れを避けた分かもしれない」
    tfwin = []
    for i in range(40):
        for g in (0, 1):
            win = i < 12
            tfwin.append(row(i, g, 1.0 if win else 0.5, reason="time_forfeit" if win and g == 0 else "resign", arm_black=(g == 0)))
    v = verdict(meta_for(40), tfwin, "A")
    assert v["verdict"] == "STRONGER" and v["reading"] == "MAYBE_TIMEOUT_AVOIDANCE", v
    assert v["without_timeout_pairs"]["pairs_used"] == 28 and v["without_timeout_pairs"]["pairs_dropped"] == 12
    assert v["time_forfeit_losses"] == {"arm": 0, "base": 12}
    # 5. 手数の対応と消費: 序盤 4 手なら先手の読む手は 5, 7, …, 後手は 6, 8, …。時間切れの手 (評価値なし) も列に残る
    r = row(0, 0, 1.0)
    assert [p for p, *_ in side_stats(r, 0)][:3] == [5, 7, 9] and [p for p, *_ in side_stats(r, 1)][:3] == [6, 8, 10]
    tfr = row(0, 0, 0.0, reason="time_forfeit"); tfr["score_cp"] = [[0] * 29 + [None], [0] * 30]
    assert len(side_stats(tfr, 0)) == 30
    # 6. 点検 (health): 側ごとの消費と比は 40 局から。出る項目は決めたものだけ。勝敗は出ない
    four = [row(i, 0, 1.0) for i in range(4)]
    h = health(meta, four)
    assert h["opening_charged_ms_median"] is None and h["opening_ratio_arm_over_base"] is None
    assert set(h) == {"games", "planned", "usable", "invalid", "pin_moved_games", "reasons", "wall_s_median", "wall_s_mean",
                      "opening_charged_ms_median", "opening_ratio_arm_over_base", "opening_ratio_at_40", "invalid_run", "pause",
                      "book_moves_total", "arm_games_without_book_move", "arm_white_games",
                      "arm_white_no_book_at_first_move", "arm_white_book_after_opening", "arm_white_never_asked",
                      }
    assert h["book_moves_total"] == {"arm": 0, "base": 0} and h["arm_games_without_book_move"] is None and h["arm_white_games"] is None
    pad = [row(100 + i, 0, 1.0) for i in range(40)]                     # 腕が先手の局 (数えない) で 40 局にする
    hb = health(meta, pad + [dict(four[0], book_move=[[True] * 7, [False] * 9]),
                             dict(four[1], arm_black=False, book_move=[[False] * 9, [True] * 3], forced_reply=[["a", "b"], ["c", "d"]])])
    assert hb["book_moves_total"] == {"arm": 10, "base": 0} and hb["arm_games_without_book_move"] == 0 and hb["arm_white_games"] == 1
    assert hb["arm_white_no_book_at_first_move"] == 0 and hb["arm_white_book_after_opening"] == 1
    # 腕が後手の局で, 腕の定跡の手が 0 の局: 基準の側の印や, 腕が先手の局や, 異常の局は数えない
    hz = health(meta, pad + [dict(four[0], book_move=[[False] * 7, [True] * 9]), dict(four[1], arm_black=False, book_move=[[True], []]),
                       dict(row(2, 0, None, reason="engine_error", arm_black=False), book_move=[[], []])])
    assert hz["arm_games_without_book_move"] == 1 and hz["arm_white_games"] == 1 and hz["book_moves_total"] == {"arm": 0, "base": 10}
    assert hz["arm_white_no_book_at_first_move"] == 0 and hz["arm_white_never_asked"] == 1 and hz["arm_white_book_after_opening"] == 0
    hn = health(meta, pad + [dict(four[1], arm_black=False, book_move=[[True], [False, True]], forced_reply=[["a"], ["b"]])])   # 2 手目で定跡を返さなかった
    assert hn["arm_white_no_book_at_first_move"] == 1 and hn["arm_white_never_asked"] == 0
    ht = health(meta, pad + [dict(four[1], arm_black=False, book_move=[[True], [False]], forced_reply=[["a"], []], reason="time_forfeit")])
    assert ht["arm_white_no_book_at_first_move"] == 0 and ht["arm_white_never_asked"] == 1     # 2 手目で返事がないまま時間切れ
    forty = [row(i, 0, 1.0) for i in range(40)]
    h = health(meta_for(20), forty)
    assert h["opening_charged_ms_median"] == {"arm": 18000, "base": 36000} and h["opening_ratio_arm_over_base"] == 0.5
    assert h["invalid_run"] == [] and h["pause"] == [] and describe(meta, four)["arm"]["ponder_hit_rate"] == 0.667
    tf1 = row(0, 0, 0.0, reason="time_forfeit", used=[[62000], [0]], remain=[[-17], []]); tf1["score_cp"] = [[None], []]
    tf2 = dict(tf1, arm_black=False, result="arm", arm_score=1.0)
    assert health(meta, [tf1]) == health(meta, [tf2]) and health(meta, [tf1])["reasons"] == {}   # Task 313: 途中は時間切れを出さない
    assert health(dict(meta, args=dict(meta["args"], pairs=0)), [tf1])["reasons"] == {"time_forfeit": 1}   # 済んだら出す
    # 7. 序盤の消費は「時計から引いた時間」で数える: 実際は 1.88 秒と 2.08 秒でも, 秒へ切り捨てた時計では 1 秒と 2 秒 (比 0.5)
    q = [dict(row(i, 0, 1.0, used=[[1880] * 30, [2080] * 30]), charged_ms=[[1000] * 30, [2000] * 30]) for i in range(40)]
    assert health(meta_for(20), q)["opening_ratio_arm_over_base"] == 0.5 and health(meta_for(20), q)["invalid_run"] == []
    # 8. 旗 (数え方は実行役と同じ関数)。時間切れが多い → 止まって調べる。序盤の消費の比は記述だけで, 旗にはならない
    okrows = [row(i // 2, i % 2, 0.0, reason="time_forfeit" if i < 3 else "resign") for i in range(40)]
    assert health(meta_for(40), okrows)["pause"] == []        # Task 313 §3.2: 上限 1.0 では時間切れ 3/40 でも旗は立たない
    _tr = M.TIMEOUT_RATE                                     # 旗の仕組みは元の上限 2% で確かめる
    M.TIMEOUT_RATE = 0.02
    h = health(meta_for(40), okrows)
    assert len(h["pause"]) == 1 and "時間切れ" in h["pause"][0] and h["invalid_run"] == [] and "time_forfeit_losses" not in json.dumps(h)
    assert health(dict(meta_for(40), acks={"timeouts": 0.1}), okrows)["pause"] == []          # 確かめて上限を上げたあと
    many = [dict(r, used_ms=[[2000] * 30, [2000] * 30]) for r in okrows]                       # 腕が効いていない (比 1.0)
    h = health(meta_for(40), many)
    assert h["opening_ratio_at_40"] == 1.0 and h["invalid_run"] == []
    assert health(dict(meta_for(40), marker="印"), many)["invalid_run"] == ["印"]
    h = health(meta_for(20), many)                                                             # 全部終わっても, 比 1.0 は旗にならない (85% の見張りは外した)
    assert h["opening_ratio_arm_over_base"] == 1.0 and h["invalid_run"] == [] and "時間切れ" in h["pause"][0]
    M.TIMEOUT_RATE = _tr
    assert health(meta_for(20), many)["pause"] == []          # Task 313: 上限 1.0 では旗にならない
    bmeta = meta_for(20); bmeta["args"]["stage"] = "B"
    assert health(meta, [row(0, 0, 1.0, reason="illegal_move")])["invalid_run"] == ["反則 (非合法手か不正な宣言) があった"]
    assert health(bmeta, [dict(row(0, 0, None, reason="engine_error"), foul=True)])["invalid_run"]   # 異常と重なった反則, 段 B でも
    inv = [row(i, 0, None, reason="engine_error") for i in range(21)]
    assert health(meta_for(40), inv[:20])["pause"] == [] and len(health(meta_for(40), inv)["pause"]) == 1
    mv = row(0, 0, 1.0); mv["pin"] = [["16-27", 19], ["17", 0]]
    h = health(meta, [mv, row(1, 0, 1.0)])
    assert h["pin_moved_games"] == 1 and h["usable"] == 1 and h["invalid_run"] == [] and h["pause"] == []
    # 9. 急な落ち: 0 → −300 は 12.2 ポイントで数える
    d = row(0, 0, 0.0); d["score_cp"] = [[0, -300] + [-300] * 28, [0] * 30]
    dd = describe(meta, [d])
    assert dd["arm"]["drops_by_ply"]["1-40"]["drops"] == 1 and dd["base"]["drops_by_ply"]["1-40"]["drops"] == 0
    # 9b. 記述: 消費が 50 ms 未満の手の数 (局ごと, 側ごとの中央値)。腕 (先手) が 5 手と 7 手, 基準は 0 手
    q1 = row(0, 0, 1.0, used=[[10] * 5 + [1000] * 25, [2000] * 30]); q2 = row(1, 0, 1.0, used=[[49.9] * 7 + [50] * 23, [2000] * 30])
    dq = describe(meta, [q1, q2])
    assert dq["arm"]["moves_under_50ms_per_game_median"] == 6 and dq["base"]["moves_under_50ms_per_game_median"] == 0
    # 9c. 群ごとの引き直し (記述用): 種で決まる。出だしの群が 1 組ずつなら, 組ごとの引き直しとほぼ同じ幅
    tb = [(sc, f"k{i}") for i, sc in enumerate([0.5, 1.0, 0.0, 0.5, 1.0, 0.5] * 20)]
    assert bootstrap_groups(tb) == bootstrap_groups(tb) and bootstrap_groups(tb) != bootstrap_groups(tb, seed=SEED)
    lo_g, hi_g = bootstrap_groups(tb); lo_p, hi_p = bootstrap([sc for sc, _ in tb])
    assert abs(lo_g - lo_p) < 0.01 and abs(hi_g - hi_p) < 0.01, (lo_g, hi_g, lo_p, hi_p)
    # 群が 1 つだけなら引き直しても同じ (幅 0)。群の中で結果がそろっている (群の間で違う) と, 群ごとの幅は組ごとの幅より広い
    assert bootstrap_groups([(sc, "one") for sc, _ in tb]) == (sum(sc for sc, _ in tb) / 120,) * 2
    cl = [(1.0 if k < 3 else 0.0, f"k{k}") for k in range(6) for _ in range(20)]        # 6 群 × 20 組, 群の中は全部同じ得点
    lo_g, hi_g = bootstrap_groups(cl); lo_p, hi_p = bootstrap([sc for sc, _ in cl])
    assert hi_g - lo_g > 2.5 * (hi_p - lo_p), (lo_g, hi_g, lo_p, hi_p)
    # 群の大きさが違うとき: 引いた群の中の組を全部使う (群 a = 30 組が 1.0, 群 b = 10 組が 0.0 → 出る平均は 1.0, 0.75, 0.0 だけ)
    uneven = [(1.0, "a")] * 30 + [(0.0, "b")] * 10
    assert set(bootstrap_groups(uneven, reps=200)) <= {0.0, 0.75, 1.0}
    # **判定は組ごとの幅で決まる** (Task 284 と同じ式, 種 284)。出だしの固まり方は判定を変えない: 同じ得点なら, 出だしが全部の組で違っても,
    # 2 つの出だしに固まって片方だけ勝っていても, 同じ幅・同じ判定。群ごとの幅は記述 (固まっていると広い) に出るだけ
    def sc_of(i, g):
        return 1.0 if i < 26 else (0.0 if g else 1.0) if i < 34 else 0.0
    spread = [row(i, g, sc_of(i, g), arm_black=(g == 0)) for i in range(40) for g in (0, 1)]
    lumped = [dict(r, opening=ops[0] if r["pair"] < 20 else ops[1]) for r in spread]
    vs, vl = verdict(meta_for(40), spread, "A"), verdict(meta_for(40), lumped, "A")
    pair_ci = [round(elo(x), 1) for x in bootstrap([sum(sc_of(i, g) for g in (0, 1)) / 2 for i in range(40)])]
    assert vs["score"] == vl["score"] and vs["ci95"] == vl["ci95"] == pair_ci and pair_ci[0] > 0
    assert vs["verdict"] == vl["verdict"] == "STRONGER" and vs["reading"] == vl["reading"] == "STRENGTH"
    assert vs["without_timeout_pairs"]["ci95"] == vl["without_timeout_pairs"]["ci95"] == pair_ci
    assert vs["opening_groups"] == 40 and vs["largest_group_pairs"] == 1 and vl["opening_groups"] == 2 and vl["largest_group_pairs"] == 20
    assert vl["ci95_groups"][0] <= 0 < vs["ci95_groups"][0] and "この実験の量の幅ではない" in vl["ci95_groups_note"], (vs, vl)
    assert "ci95_pairs" not in vs
    # 多い 5 群の組の数と得点 (記述): 固めた方は 2 群 (20 組ずつ, 得点 1.0 と 0.5)
    assert [(t["pairs"], t["score"]) for t in vl["top_groups"]] in ([(20, 1.0), (20, 0.5)], [(20, 0.5), (20, 1.0)]), vl["top_groups"]
    assert len(vs["top_groups"]) == 5 and all(t["pairs"] == 1 for t in vs["top_groups"])
    # 同じ出だしでも手順が違えば同じ群 (局面でまとめる)
    assert opening_key({"opening": "7g7f 3c3d 2g2f 8c8d"}) == opening_key({"opening": "2g2f 8c8d 7g7f 3c3d"})
    # 記述: 腕が先手・後手の得点, 40 手目まで同じ手順の局, 定跡で指した手の数, 最初の 20 手の消費
    assert vs["descriptive"]["arm_black"]["games"] == 40 and vs["descriptive"]["arm_white"]["games"] == 40
    assert vs["same_line_to_40"] == {"games": 80, "distinct_lines": 80, "largest": 1, "share_of_games_in_repeated_lines": 0.0}
    rep_ = [dict(r, moves=" ".join(f"x{j}" for j in range(40)) + f" tail{r['pair']}") if r["pair"] < 5 else r for r in spread]
    assert verdict(meta_for(40), rep_, "A")["same_line_to_40"] == {"games": 80, "distinct_lines": 71, "largest": 10,
                                                                   "share_of_games_in_repeated_lines": 0.125}
    # N 手目の局面の一致 (手順が違っても同じ局面なら同じ): 4 手目で合流する 2 つの手順 + 別の 1 局。偽の手 (読めない手) なら None
    import cshogi as _cs
    import random as _rd

    def cont(first, seed, n):
        b_ = _cs.Board(); out_ = []
        for m_ in first:
            b_.push_usi(m_); out_.append(m_)
        rng_ = _rd.Random(seed)
        while len(out_) < n:
            m_ = rng_.choice(sorted(_cs.move_to_usi(x) for x in b_.legal_moves)); b_.push_usi(m_); out_.append(m_)
        return out_
    t1 = cont(["7g7f", "3c3d", "2g2f", "8c8d"], 5, 44)
    t2 = ["2g2f", "8c8d", "7g7f", "3c3d"] + t1[4:]                  # 手順は違うが 4 手目から同じ局面
    t3 = cont(["2g2f", "8c8d", "2f2e", "8d8e"], 6, 30)              # 別の局 (30 手で終わり: 40・60 手目には数えない)
    sp = same_position([{"moves": " ".join(t)} for t in (t1, t2, t3)])
    assert sp["20"] == {"games": 3, "distinct_positions": 2, "largest": 2, "share_of_games_in_repeated_positions": 0.6667}, sp
    assert sp["40"] == {"games": 2, "distinct_positions": 1, "largest": 2, "share_of_games_in_repeated_positions": 1.0}
    assert sp["60"] == {"games": 0, "distinct_positions": 0, "largest": 0, "share_of_games_in_repeated_positions": None}
    assert vs["same_position"] is None and same_position([{"moves": "9a9i"}]) is None
    # 定跡の手の数は 5 手目から数える。最初の 4 手 (決めた手) の間に返して捨てた手は別の数
    fb_ = dict(row(0, 0, 1.0), opening_plies=0, forced_plies=4, book_move=[[True] * 12 + [False] * 18, [False] * 30])
    dfb = describe(meta, [fb_])
    assert dfb["arm"]["book_moves_per_game_median"] == {"as_black": 10, "as_white": None} and dfb["arm"]["book_replies_in_forced_plies_median"] == 2
    assert dfb["base"]["book_replies_in_forced_plies_median"] == 0
    bk1 = dict(row(0, 0, 1.0), book_move=[[True] * 12 + [False] * 18, [False] * 30])                      # 腕が先手で 12 手
    bk2 = dict(row(1, 0, 1.0, arm_black=False), book_move=[[False] * 30, [True] * 4 + [False] * 26])      # 腕が後手で 4 手
    db = describe(meta, [bk1, bk2])
    assert db["arm"]["book_moves_per_game_median"] == {"as_black": 12, "as_white": 4}
    assert db["base"]["book_moves_per_game_median"] == {"as_black": 0, "as_white": 0}
    assert db["arm"]["first20_own_moves_ms_median"] == 30000 and db["base"]["first20_own_moves_ms_median"] == 30000   # (1000 × 20 と 2000 × 20) の中央値
    assert db["opening_ratio_arm_over_base"] == 1.0
    # 10. 段 B (仕組みの確かめ): 勝敗は出ない。3 つの条件
    def brow(i, g, arm_ms=1000, base_ms=2000, arm_rem=9000, base_rem=2000, reason="resign", score=1.0):
        ab = g == 0
        u = [[arm_ms] * 30, [base_ms] * 30] if ab else [[base_ms] * 30, [arm_ms] * 30]
        rem = [[arm_rem] * 30, [base_rem] * 30] if ab else [[base_rem] * 30, [arm_rem] * 30]
        return row(i, g, score, reason=reason, arm_black=ab, used=u, remain=rem)
    ok = [brow(i, g) for i in range(4) for g in (0, 1)]
    v = verdict(meta, ok, "B")
    assert v["verdict"] == "MECHANISM_OK" and all(v["checks"].values()) and v["opening_ratio_arm_over_base"] == 0.5
    assert v["min_remain_ms_median"] == {"arm": 9000, "base": 2000}
    assert not any(k in json.dumps(v) for k in ('"score"', '"elo"', "wdl", "ci95"))
    assert v == verdict(meta, [dict(r, result="base", arm_score=0.0) for r in ok], "B")          # 勝敗を替えても同じ
    for kw, key in ((dict(arm_ms=1800), "opening_ratio_below_0.85"), (dict(arm_rem=1000), "arm_min_remain_above_base")):
        v = verdict(meta, [brow(i, g, **kw) for i in range(4) for g in (0, 1)], "B")
        assert v["verdict"] == "MECHANISM_NG" and [k for k, x in v["checks"].items() if not x] == [key], v
    v = verdict(meta, [brow(0, 0, reason="time_forfeit")] + ok[1:], "B")
    assert v["verdict"] == "MECHANISM_NG" and v["checks"]["no_time_forfeit"] is False and v["time_forfeits"] == 1
    # 使えない局のある組は, 相方の局も中央値に入れない (例: 相方を入れると比 1.0 で不合格, 組ごと除くと合格)
    mix = [brow(i, g) for i in range(3) for g in (0, 1)] + [brow(3, 0, arm_ms=90000, arm_rem=1), dict(brow(3, 1), result="INVALID", arm_score=None, reason="engine_error")]
    v = verdict(meta, mix, "B")
    assert v["verdict"] == "MECHANISM_OK" and v["games_used"] == 6 and v["games_not_used"] == 2 and v["opening_ratio_arm_over_base"] == 0.5
    # 11. 外の相手との試しの数え上げ: 採用 (基準の席) から見た勝ち・分け・負け。勝率は, 登録の 20 組 40 局がそろって反則などがないときだけ
    import tempfile as _tf, shutil as _sh
    ytmp = Path(_tf.mkdtemp(prefix="t288_y_"))
    try:
        lines = {}                                              # 偽の出だしの一覧 (平手から無作為の手, 違う局面 60 個)
        for i in range(200):
            mv_ = M.make_opening(1000 + i, M.COMMON["opening_plies"])
            if mv_ is not None and len(lines) < 60:
                lines.setdefault(M.position_key(mv_), mv_)
        (ytmp / "pool.json").write_text(json.dumps({"min_rate": M.MIN_RATE, "plies": M.COMMON["opening_plies"],
                                                    "openings": sorted((" ".join(v), 1) for v in lines.values())}))
        osha = M.load_pool(ytmp / "pool.json")
        yplan = M.schedule(20, M.YARDSTICK["seed"], M.COMMON["opening_plies"])
        ids = [g["game_id"] for games in yplan for g in games]
        scores = [0.0] * 22 + [0.5] + [1.0] * 17                # 採用 22 勝 1 分 17 敗
        ys = [dict(row(i // 2, i % 2, sc), game_id=ids[i]) for i, sc in enumerate(scores)]
        ys[0]["reason"] = ys[39]["reason"] = "time_forfeit"
        ymeta = {"args": dict(M.YARDSTICK, opponent="tanuki", arm_plies=40, openings=str(ytmp / "pool.json")),
                 "openings_sha256": osha, "opponent": {"name": "tanuki"}, "slots": M.SLOTS10,
                 "plan": yplan, "out": str(ytmp), "marker": None}
        y = yardstick(ymeta, ys)
        assert y["complete"] and y["adopted_wins_draws_losses"] == [22, 1, 17] and y["adopted_score"] == 0.562 and y["games_used"] == 40
        assert y["time_forfeit_losses"] == {"adopted": 1, "opponent": 1} and y["opponent"] == "tanuki"
        y = yardstick(ymeta, ys[:-1])                           # そろっていない: 勝率は出さない (時間切れの数は出す)
        assert y["complete"] is False and y["adopted_score"] is None and y["time_forfeit_losses"]["opponent"] == 1
        small = dict(ymeta, args=dict(ymeta["args"], pairs=1), plan=yplan[:1])   # 例: 直接流した 2 局の測定
        assert yardstick(small, ys[:2])["complete"] is False
        assert yardstick(ymeta, [dict(ys[0], foul=True)] + ys[1:])["complete"] is False       # 反則のあった局 (印がなくても)
        M.record_foul(ytmp, "p00000g0", "x", "illegal_move", [])
        assert yardstick(ymeta, ys)["adopted_wins_draws_losses"] is None                      # 反則の証拠
        _sh.rmtree(ytmp / "fouls"); (ytmp / "RUNNING").write_text("x")
        assert yardstick(ymeta, ys)["complete"] is False                                      # 後片付けなしの印
        (ytmp / "RUNNING").unlink()
        assert yardstick(ymeta, ys)["complete"] is True
    finally:
        _sh.rmtree(ytmp, ignore_errors=True)
    # 外の相手との試しでは, 比や時間切れで旗を立てない (反則だけ)
    yh = health(dict(meta_for(20), opponent={"name": "tanuki"}),
                [row(i // 2, i % 2, 0.0, reason="time_forfeit" if i < 5 else "resign", used=[[2000] * 30, [2000] * 30]) for i in range(40)])
    assert yh["invalid_run"] == [] and yh["pause"] == []
    # 12. 判定の保存: 出力先ごとに 1 回だけ, 段が A か B のときだけ, 出せないときは何も残さない, 途中の一時ファイルは妨げない
    import tempfile, shutil
    tmp = Path(tempfile.mkdtemp(prefix="t288_sum_"))
    try:
        def make(name, stage, rows_, pairs=4):
            d = tmp / name
            (d / "games").mkdir(parents=True)
            plan = [[{"game_id": f"p{i:05d}g{g}"} for g in (0, 1)] for i in range(pairs)]
            (d / "plan.json").write_text(json.dumps(plan))
            (d / "run.json").write_text(json.dumps({"args": {"pairs": pairs, "arm_plies": 40, "stage": stage, "max_invalid": 20},
                                                     "plan_sha256": "abc", "clock_ms": [60000, 2000]}))
            for r in rows_:
                (d / "games" / f"{r['game_id']}.json").write_text(json.dumps(r))
            return d
        flat2 = [brow(i, g, score=0.5) for i in range(4) for g in (0, 1)]       # 引き分けだけ, 腕の序盤の消費は基準の半分
        d = make("a", "A", flat2)
        (d / "verdict.json.tmp999").write_text("{")            # 前に途中で止められた残り
        text = save_verdict(d)
        saved = json.loads((d / "verdict.json").read_text())
        assert json.loads(text) == saved and saved["verdict"]["stage"] == "A" and saved["plan_sha256"] == "abc"
        assert saved["verdict"]["verdict"] == "INDISTINGUISHABLE" and saved["health"]["invalid_run"] == []
        assert set(saved["by_side"]) == {"arm", "base", "opening_ratio_arm_over_base"} and "min_remain_ms_median" in saved["by_side"]["arm"]
        assert saved["run_sha256"] == M.run_condition_sha(json.loads((d / "run.json").read_text()))
        assert refuses(save_verdict, d)                         # 2 回目
        assert len(saved["summary_sha256"]) == 64
        d = make("unclean", "A", flat2)
        (d / "RUNNING").write_text("pid=1\n")                  # 後片付けなしで終わった印が残る出力先には判定を出さない
        assert refuses(save_verdict, d) and not (d / "verdict.json").exists()
        (d / "RUNNING").unlink()
        assert json.loads(save_verdict(d))["verdict"]["stage"] == "A"
        cases = (("t", "test", flat2), ("short", "A", flat2[:-1]),
                 ("foul", "A", [dict(flat2[0], reason="illegal_move")] + flat2[1:]),          # 反則の局がある
                 ("foulB", "B", [dict(ok[0], reason="illegal_move")] + ok[1:]))
        for name, stage, rows_ in cases:
            d = make(name, stage, rows_)
            assert refuses(save_verdict, d), name
            assert not (d / "verdict.json").exists() and not list(d.glob("verdict.json.tmp*"))
        # 腕の序盤の消費が基準と同じ (比 1.0) でも判定は出る (85% の見張りは外した。比は記述に出る)
        d = make("ratio", "A", [row(i, g, 0.5, arm_black=(g == 0), used=[[2000] * 30, [2000] * 30]) for i in range(4) for g in (0, 1)])
        sr = json.loads(save_verdict(d))
        assert sr["verdict"]["verdict"] == "INDISTINGUISHABLE" and sr["by_side"]["opening_ratio_arm_over_base"] == 1.0
        assert sr["health"]["invalid_run"] == [] and "ci95_groups" in sr["verdict"] and sr["verdict"]["opening_groups"] == 4
        big = [brow(i, g, score=0.5, reason="time_forfeit" if (i, g) == (0, 0) else "resign") for i in range(20) for g in (0, 1)]
        d = make("nopause40", "A", big, pairs=20)              # Task 313 §3.2: 上限 1.0 では時間切れ 1/40 でも判定は出る
        assert json.loads(save_verdict(d))["verdict"]["stage"] == "A"
        _tr = M.TIMEOUT_RATE                                   # 旗の仕組みは元の上限 2% で確かめる
        M.TIMEOUT_RATE = 0.02
        d = make("paused40", "A", big, pairs=20)               # 最後まで指し終えたが, 時間切れ 1/40 = 2.5% の旗が確かめられていない
        assert refuses(save_verdict, d) and not (d / "verdict.json").exists()
        (d / "acks.json").write_text(json.dumps({"timeouts": 0.03}))
        assert json.loads(save_verdict(d))["verdict"]["stage"] == "A"                          # 確かめて上限を上げたあとは出る
        M.TIMEOUT_RATE = _tr
        d = make("marked", "A", flat2)
        (d / "INVALID_RUN").write_text("x\n")                  # 実行役が途中で「全部無効」と決めた出力先
        assert refuses(save_verdict, d) and not (d / "verdict.json").exists()
        d = make("fouldir", "A", flat2)                         # 反則の証拠だけがある出力先 (局の記録には入っていない)
        M.record_foul(d, "p00000g0", "x", "illegal_move 9a9i", ["7g7f"])
        assert refuses(save_verdict, d) and not (d / "verdict.json").exists()
        assert health(*load(d))["invalid_run"] and health(*load(make("clean", "A", flat2)))["invalid_run"] == []
        # 段 B: 腕が効いていなくても判定は出る (不合格として)。勝敗は入らない
        d = make("b_ng", "B", [brow(i, g, arm_ms=1800) for i in range(4) for g in (0, 1)])
        sb = json.loads(save_verdict(d))
        assert sb["verdict"]["verdict"] == "MECHANISM_NG" and "wdl_arm" not in json.dumps(sb)
        assert json.loads(save_verdict(make("b_ok", "B", ok)))["verdict"]["verdict"] == "MECHANISM_OK"
        # Task 313 (統計 k2 高): 途中の health は, 1 局を resign から time_forfeit に替えても全体が同じ (40 局の前と後)
        for n_ in (10, 50):
            base_rows = [row(i // 2, i % 2, 0.5, reason="resign") for i in range(n_)]
            alt = list(base_rows)
            alt[3] = dict(alt[3], reason="time_forfeit")
            alt[4] = dict(alt[4], reason="time_forfeit", arm_black=False, forced_reply=[["a"], []])   # 腕が後手で 2 手目に時間切れ
            base_rows[4] = dict(base_rows[4], arm_black=False, forced_reply=[["a"], []])
            assert health(meta_for(n_), base_rows) == health(meta_for(n_), alt), n_
        REDUCED = True                                     # Task 313 (Codex k2 中): 数を書かない
        rv = json.loads(save_verdict(make("reduced", "A", flat2)))
        assert set(rv) == {"verdict", "health", "plan_sha256", "run_sha256", "made", "summary_sha256"}
        assert set(rv["verdict"]) == {"stage", "pairs_used", "note"} and "by_side" not in rv
        REDUCED = False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # Task 317: 読む速さの点検 (health)。エンジンと盤ごとに, 局ごとの中央値の中央値・最小・線を下回った側の数。勝敗は出ない
    b0, b1 = M.SLOTS10[0][0], M.SLOTS10[1][0]
    nr = [dict(row(i, 0, 1.0, arm_black=(i % 2 == 0)), slot=[b0 if i < 2 else b1] * 2,
               nps=[[3_000_000, 3_000_000, 0], [5_000_000] * 3] if i % 2 == 0 else [[5_000_000] * 3, [3_000_000] * 3]) for i in range(4)]
    nr[3]["nps"] = [[5_000_000] * 3, [1_000_000, None]]           # 盤 1 の幅 1536 (腕は後手) が線より下
    for r_ in nr:
        r_["started"] = f"20261206-20{r_['pair']:02d}{r_['g']}0"
    hn = nps_check(nr)
    assert hn["fail_sides"] == 1 and [ (f["board"], f["sides"]) for f in hn["fail_games"]] == [(b1, 1)], hn
    assert set(hn) == {"games", "fail_sides", "fail_games"} and set(hn["fail_games"][0]) == {"board", "started", "sides"}
    nr[2]["nps"] = [[0, None], [5_000_000] * 3]                    # nps の無い側 (盤 1 の幅 1536, 腕は先手) も不合格に数える
    assert nps_check(nr)["fail_sides"] == 2
    assert nps_check([dict(nr[0], result="base", arm_score=0.0, reason="time_forfeit")]) == nps_check([nr[0]])
    assert nps_check(nr[:2]) == {"games": 2, "fail_sides": 0, "fail_games": []}
    nm = nps_medians(nr[:2])
    assert nm == {f"f_hp512@{b0}": 5000000.0, f"f_sf1536@{b0}": 3000000.0, f"ratio@{b0}": 0.6}, nm
    assert "nps_check" not in health(meta, nr)
    print("t317_summary selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["health", "margin", "nps", "yardstick", "verdict", "selftest"])
    ap.add_argument("out", nargs="?")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if not a.out:
        ap.error("出力先が要る (verdict の保存先は <出力先>/verdict.json に固定。health は表示するだけで, ファイルに書かない)")
    meta, rows = load(a.out)
    if a.cmd == "yardstick":
        if not meta.get("opponent"):
            ap.error("外の相手との試しの出力先ではない")
        print(json.dumps(yardstick(meta, rows), ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "nps":                               # Task 317 §3.6: 点検をコミットする前に読む, 読む速さの点検
        print(json.dumps(nps_check(rows), ensure_ascii=False, indent=1))
        return 0
    if a.cmd in ("health", "margin"):
        # margin (10 枠の試しの時計の余裕) の数え方と合否は, 実行役が段 A の前に照らすものと同じ関数 (t317_match.margin)
        res = health(meta, rows) if a.cmd == "health" else M.margin(rows, meta.get("marker"), meta["clock_ms"][0] / M.BASE_MS)       # Task 312: 線は時計の倍率に比例
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0
    print(save_verdict(a.out), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
