#!/usr/bin/env python3
"""Task 291: 外の相手に対する定跡の得の集計 (事前登録 reports/task291_book_vs_outside.md §5)。

入力は, 実行役 t291_match.py の段 X の出力先 4 つ: <置き場>/X_<相手>_book と <置き場>/X_<相手>_nobook (相手 = tanuki, aoba)。
同じ相手の 2 本は同じ種 = 同じ出だしの割り当てで, 違うのは binbo の席に定跡の設定があるかだけ。

  $VENV_PY -B experiments/task291/t291_summary.py health <置き場>     途中で見てよい点検 (勝敗は出さない)
  $VENV_PY -B experiments/task291/t291_summary.py verdict <置き場>    4 本が全部そろってから 1 回だけ (<置き場>/verdict.json に書く)
  $VENV_PY -B experiments/task291/t291_summary.py selftest

決まり:
- 単位は出だし (組)。1 つの出だしに 4 局: 定跡ありの binbo が先手・後手, 定跡なしの binbo が先手・後手 (相手は同じ)。
  出だしの得点 = (定跡ありの 2 局の binbo の得点の平均, 定跡なしの 2 局の平均)。勝ち 1, 引き分け 0.5, 負け 0。時間切れは負け。
  4 局とも使える出だしだけ使う (エンジンの異常の局か, エンジンの CPU・nice が変わっていた局がある出だしは, 出だしごと除いて数を書く)。
- 相手ごとの差 D_相手 = Elo(定跡ありの得点の平均) − Elo(定跡なしの得点の平均), Elo(p) = −400·log10(1/p − 1)。
- **測る量 D = 2 つの相手の D_相手 の平均** (重みは半分ずつ)。
- 95% の幅 = 出だしを相手ごとに引き直す bootstrap (20,000 回, 種 291) の 2.5%・97.5% 点。
  引き直しの中で得点の平均が 0 か 1 になったら, 半局ぶん内側 (0.5/局数) に寄せて Elo に直す。
- 幅の下の端 > 0 → STRONGER / 上の端 < 0 → WEAKER / ほか → INDISTINGUISHABLE。
  感度の確かめ: 時間切れの局を含む出だしを除いた D と幅も出す。STRONGER をそのまま強さと読む (reading = STRENGTH) のは,
  除いても下の端 > 0 のときだけ。そうでなければ MAYBE_TIMEOUT_AVOIDANCE。
- 相手ごとの D_相手 と幅, 先後ごとの得点率, 定跡の手の数, 序盤の消費, P コア・E コアの枠ごとの得点は記述で, 判定には使わない。
- verdict は, 4 本とも登録の形で, 予定の局がそろい, 反則・無効の印・後片付けなしの印・続きから流した印がないときだけ出す。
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
import t291_match as M          # noqa: E402

REPS, SEED = 20000, 291
MAX_EXCLUDED = max(5, round(0.02 * 2 * M.X_ARGS["pairs"]))      # 1 本で除いた局 (INVALID と, 置き場所が変わった局) がこれを超えたら障害として扱う
OPPS = ("tanuki", "aoba")
CONDS = ("book", "nobook")


def run_dir(base, opp, cond):
    return Path(base) / f"X_{opp}_{cond}"


def load(out):
    out = Path(out)
    meta = json.loads((out / "run.json").read_text())
    rows = {}
    for p in sorted((out / "games").glob("p*.json")):
        r = json.loads(p.read_text())
        rows[r["game_id"]] = r
    plan = json.loads((out / "plan.json").read_text()) if (out / "plan.json").exists() else None
    return meta, plan, rows


def expected_plan(meta, opp):
    """登録の種から作り直した割り当て。出だしの一覧は run.json に書かれた場所から読み, sha256 を登録と照らす
    (違えば SystemExit)。"""
    M.load_pool(meta["args"]["openings"], M.X_ARGS["opening_plies"], M.OPENINGS_SHA)
    return M.schedule(M.X_ARGS["pairs"], M.REGISTERED_X[opp]["seed"], M.X_ARGS["opening_plies"])


def expected_options(meta, opp, book):
    """(binbo の席の設定, 相手の席の設定) の登録の形。run.json の引数 (倍率, 置き場所, 置換表) から同じ関数で作り直す。"""
    a = meta["args"]
    binbo = (M.arm_options(a["scale"], a["eval_dir"], a["hash_mb"], a["book"]) if book
             else M.engine_options(a["scale"], a["eval_dir"], a["hash_mb"]))
    return binbo, M.opponent_options(opp, a["scale"], a["opponent_eval_dir"], a["hash_mb"])


def check_run(out, meta, plan, rows, opp, cond, complete=True):
    """この出力先が, 登録の形の段 X の 1 本 (相手 opp, cond = book / nobook) か。だめな理由の一覧 (空ならよい)。
    complete=False (途中の点検) では, 局がそろっているかは見ない。"""
    args, o = meta.get("args", {}), meta.get("opponent") or {}
    book = cond == "book"
    bad = []
    try:
        want_binbo, want_opp = expected_options(meta, opp, book)
        if o.get("binbo_options") != want_binbo:
            bad.append("binbo の席の設定が登録の形と違う")
        if o.get("options") != want_opp:
            bad.append("相手の席の設定が登録の形と違う")
        if plan is not None and plan != expected_plan(meta, opp):
            bad.append("出だしの割り当てが, 登録の種から作り直したものと違う")
    except (KeyError, TypeError, OSError, ValueError) as exc:
        bad.append(f"条件の記録から登録の形を作り直せない ({type(exc).__name__}: {exc})")
    except SystemExit as exc:
        bad.append(f"出だしの一覧: {exc}")
    slots = [tuple(s_) for s_ in meta.get("slots") or []]
    if plan is not None and slots:
        by_id = {g["game_id"]: g for games in plan for g in games}
        for r in rows.values():
            g = by_id.get(r["game_id"])
            if g is None:
                continue
            if (r.get("opening") != " ".join(g["opening"]) or r.get("arm_black") != g["arm_black"] or r.get("pair") != g["pair"]
                    or r.get("g") != g["g"] or tuple(r.get("slot") or ()) != M.slot_of_pair(g["pair"], slots)
                    or r.get("arm_cpu") != M.slot_of_pair(g["pair"], slots)[g["arm_cpu"]]):
                bad.append(f"局の記録が割り当てと違う (出だし・先後・枠・CPU): {r['game_id']}")
                break
    if args.get("stage") != "X":
        bad.append("段 X でない")
    bad += M.check_registered_x(dict(args, binbo_book=args.get("binbo_book")), meta.get("slots") or [], {
        "engine": meta.get("engine_sha256"), "eval": meta.get("eval_sha256"), "book": meta.get("book_sha256"),
        "openings": meta.get("openings_sha256"), "opponent_engine": o.get("engine_sha256"), "opponent_eval": o.get("eval_sha256")})
    if args.get("opponent") != opp or o.get("name") != opp:
        bad.append(f"相手が {opp} でない")
    if args.get("binbo_book") is not book or o.get("binbo_book") is not book:
        bad.append(f"binbo の席の定跡の設定が {cond} の本の形でない")
    own = (o.get("binbo_options") or {}).get("USI_OwnBook")
    if own != ("true" if book else "false"):
        bad.append(f"binbo の席の USI_OwnBook が {own!r}")
    if meta.get("resumed"):
        bad.append("続きから流した印 (resumed) がある")
    if M.invalid_marker(out):
        bad.append("全部無効: " + M.invalid_marker(out))
    if any(M.had_foul(r) for r in rows.values()):
        bad.append("反則のあった局がある")
    if plan is None:
        bad.append("出だしの割り当て (plan.json) がない")
    else:
        ids = sorted(g["game_id"] for games in plan for g in games)
        if len(plan) != M.X_ARGS["pairs"] or any(len(games) != 2 for games in plan):
            bad.append("割り当ての組の数が登録と違う")
        if set(rows) - set(ids):
            bad.append("割り当てにない局の記録がある")
        if complete and sorted(rows) != ids:
            bad.append(f"予定の局がそろっていない ({len(rows)}/{len(ids)})")
    if complete and M.unclean(out):
        bad.append("後片付けなしで終わった印 (RUNNING) が残っている")
    return bad


def same_plan(plan_b, plan_n):
    """2 本の割り当てが同じ (同じ出だし・同じ先後・同じ CPU の入れ替え) か。"""
    return plan_b is not None and plan_b == plan_n


def binbo_score(r):
    """binbo から見た 1 局の得点 (段 X では「腕」の席が相手)。"""
    return 1.0 - r["arm_score"]


def units(plan, rows_b, rows_n, drop_timeouts=False):
    """([(定跡ありの 2 局の binbo の得点の平均, 定跡なしの 2 局の平均)], 除いた出だしの数)。"""
    out, dropped = [], 0
    for games in plan:
        four = [rows[g["game_id"]] for rows in (rows_b, rows_n) for g in games]
        if not all(M.usable(r) for r in four) or (drop_timeouts and any(r["reason"] == "time_forfeit" for r in four)):
            dropped += 1
            continue
        out.append((sum(binbo_score(r) for r in four[:2]) / 2, sum(binbo_score(r) for r in four[2:]) / 2))
    return out, dropped


def elo(p, n_games):
    """得点の平均 p (n_games 局) の Elo。0 か 1 のときは半局ぶん内側に寄せる。"""
    eps = 0.5 / n_games
    p = min(max(p, eps), 1 - eps)
    return -400 * math.log10(1 / p - 1)


def diff(us):
    """出だしの得点の一覧 → (定跡ありの得点の平均, 定跡なしの得点の平均, 差 Elo)。"""
    n = len(us)
    pb, pn = sum(u[0] for u in us) / n, sum(u[1] for u in us) / n
    return pb, pn, elo(pb, 2 * n) - elo(pn, 2 * n)


def bootstrap(by_opp, reps=REPS, seed=SEED):
    """by_opp = {相手: [(定跡あり, 定跡なし)]}。出だしを相手ごとに重複ありで同じ数だけ引き直し, D (相手の平均) と D_相手 の
    2.5%・97.5% 点を返す: (D の幅, {相手: D_相手 の幅})。"""
    rng = random.Random(seed)
    names = sorted(by_opp)
    pooled, each = [], {k: [] for k in names}
    for _ in range(reps):
        ds = []
        for k in names:
            us = by_opp[k]
            d = diff(rng.choices(us, k=len(us)))[2]
            each[k].append(d)
            ds.append(d)
        pooled.append(sum(ds) / len(ds))

    def ends(x):
        x = sorted(x)
        return [x[int(0.025 * reps)], x[int(0.975 * reps) - 1]]       # 丸めない (判定は丸める前の端で決める)
    return ends(pooled), {k: ends(v) for k, v in each.items()}


def estimate(by_opp, reps=REPS):
    per = {k: diff(us) for k, us in by_opp.items()}
    d = sum(v[2] for v in per.values()) / len(per)
    ci, ci_each = bootstrap(by_opp, reps)
    r1 = lambda x: [round(x[0], 1), round(x[1], 1)]      # noqa: E731  (出すときだけ丸める)
    return {"D": round(d, 1), "ci95": r1(ci), "ci95_raw": ci, "word": word(ci),
            "by_opponent": {k: {"units": len(by_opp[k]), "score_book": round(per[k][0], 4), "score_nobook": round(per[k][1], 4),
                                "D": round(per[k][2], 1), "ci95": r1(ci_each[k])} for k in sorted(per)}}


def word(ci):
    return "STRONGER" if ci[0] > 0 else "WEAKER" if ci[1] < 0 else "INDISTINGUISHABLE"


def med(x):
    return round(st.median(x), 1) if x else None


def binbo_side(r):
    """binbo が先手 (0) か後手 (1) か (段 X では「腕」の席が相手)。"""
    return 1 if r["arm_black"] else 0


def book_moves(r, side):
    """その側が, 決めた手のあとに定跡の手として指した手の数。"""
    forced = r.get("forced_plies", 0)
    first = 1 + side
    return sum(bool(x) for i, x in enumerate((r.get("book_move") or [[], []])[side]) if first + 2 * i > forced)


def describe_run(meta, rows):
    """1 本の記述 (判定のときにだけ出す)。"""
    arm_plies = meta["args"]["arm_plies"]
    use = [r for r in rows.values() if M.usable(r)]
    out = {"binbo_wins_draws_losses": [sum(binbo_score(r) == v for r in use) for v in (1.0, 0.5, 0.0)],
           "reasons": {k: sum(r["reason"] == k for r in rows.values()) for k in sorted({r["reason"] for r in rows.values()})}}
    for name, sel in (("binbo_black", 0), ("binbo_white", 1)):
        g = [r for r in use if binbo_side(r) == sel]
        out[name] = {"games": len(g), "score": round(sum(binbo_score(r) for r in g) / len(g), 4) if g else None,
                     "book_moves_per_game_median": med([book_moves(r, sel) for r in g])}
    for name, pcore in (("slot_P", True), ("slot_E", False)):
        g = [r for r in use if (r["slot"][0] <= 11) == pcore]
        out[name] = {"games": len(g), "score": round(sum(binbo_score(r) for r in g) / len(g), 4) if g else None}
    out["opening_charged_ms_median"] = {
        "binbo": med([M.opening_charged(r, binbo_side(r), arm_plies) for r in use]),
        "opponent": med([M.opening_charged(r, 1 - binbo_side(r), arm_plies) for r in use])}
    lost = [r for r in use if r["reason"] == "time_forfeit"]
    out["time_forfeit_losses"] = {"binbo": sum(binbo_score(r) == 0.0 for r in lost), "opponent": sum(binbo_score(r) == 1.0 for r in lost)}
    return out


def first_reply_groups(valid):
    """(binbo の最初の応手が定跡の手かどうかが食い違う群の数, 最初の応手が定跡の手だった局の数)。
    群 = 最初の応手が出る局面 (binbo が先手の局は全部で 1 群, 後手の局は決めた 1 手目ごと)。"""
    groups, hits = {}, 0
    for r in valid:
        side = binbo_side(r)
        flags = (r.get("book_move") or [[], []])[side]
        if not flags:
            continue                     # binbo が 1 手も返さずに終わった局 (ふつうは無い)
        hit = bool(flags[0])
        hits += hit
        # 最初の応手が出る局面: 先手なら平手の初期局面 (全部の局で同じ), 後手なら決めた 1 手目のあと
        first = "" if side == 0 else (r.get("opening") or "").split()[:1]
        groups.setdefault((side, tuple(first)), set()).add(hit)
    return sum(len(v) > 1 for v in groups.values()), hits


def health_run(out, meta, plan, rows, opp, cond):
    """途中で見てよい点検 (1 本ぶん)。勝敗や, 負けた側が分かる値は出さない。"""
    valid = [r for r in rows.values() if r["result"] != "INVALID"]
    return {
        "games": len(rows), "planned": 2 * meta["args"]["pairs"],
        "usable": sum(M.usable(r) for r in rows.values()), "invalid": len(rows) - len(valid),
        "pin_moved_games": sum(M.pin_moved(r) for r in rows.values()),
        "excluded_over_limit": len(rows) - len(valid) + sum(M.pin_moved(r) for r in rows.values()) > MAX_EXCLUDED,
        "wall_s_median": med([r["wall_s"] for r in valid]),
        # binbo が定跡の手として返した手の合計 (定跡ありの本は 1 以上, 定跡なしの本は 0 のはず) と, 相手の側 (0 のはず)
        "book_moves_total": {"binbo": sum(bool(x) for r in valid for x in (r.get("book_move") or [[], []])[binbo_side(r)]),
                             "opponent": sum(bool(x) for r in valid for x in (r.get("book_move") or [[], []])[1 - binbo_side(r)])},
        # binbo が定跡の手を 1 つも返さなかった局の数 (定跡ありの本でも, 定跡にない出だしでは 0 にならない)
        "binbo_games_without_book_move": sum(not any((r.get("book_move") or [[], []])[binbo_side(r)]) for r in valid),
        # binbo の最初の応手が定跡の手かどうかは, その応手が出る局面で決まる (定跡の最善手だけを返す設定)。同じ局面の局で
        # 食い違う群の数 (0 のはず。途中で定跡が引けなくなる障害の見分け) と, 最初の応手が定跡の手だった局の数
        "first_reply_mixed_groups": first_reply_groups(valid)[0],
        "first_reply_book_games": first_reply_groups(valid)[1],
        "problems": check_run(out, meta, plan, rows, opp, cond, complete=False),
        "unclean_marker": M.unclean(out),
    }


def health(base):
    """途中で見てよい点検。終わり方の内訳 (詰み・千日手・時間切れなど) は出さない: 本ごとはもちろん, 2 本を足した数でも,
    前後の差から条件ごとの終わり方が分かる。内訳は判定のとき (describe_run) にだけ出す。"""
    out = {}
    for opp in OPPS:
        for cond in CONDS:
            d = run_dir(base, opp, cond)
            if not (d / "run.json").exists():
                out[f"{opp}_{cond}"] = None
                continue
            meta, plan, rows = load(d)
            out[f"{opp}_{cond}"] = health_run(d, meta, plan, rows, opp, cond)
    return out


def verdict(base, reps=REPS):
    """4 本がそろい, 登録の形のときだけ判定を返す。だめなら SystemExit。"""
    by_opp, by_opp_nt, dropped, desc, shas = {}, {}, {}, {}, {}
    for opp in OPPS:
        loaded = {}
        for cond in CONDS:
            d = run_dir(base, opp, cond)
            if not (d / "run.json").exists():
                raise SystemExit(f"出力先がない: {d}。verdict は出さない")
            meta, plan, rows = load(d)
            bad = check_run(d, meta, plan, rows, opp, cond)
            if bad:
                raise SystemExit(f"{d.name}: " + " / ".join(bad) + "。verdict は出さない")
            n_ex = sum(not M.usable(r) for r in rows.values())
            if n_ex > MAX_EXCLUDED:
                raise SystemExit(f"{d.name}: 除いた局 (INVALID と, 置き場所が変わった局) が {n_ex} で, 上限 {MAX_EXCLUDED} を超えた。"
                                 "障害として扱う (事前登録 §6)。verdict は出さない")
            loaded[cond] = (meta, plan, rows)
            desc[f"{opp}_{cond}"] = describe_run(meta, rows)
            shas[f"{opp}_{cond}"] = {"plan_sha256": meta.get("plan_sha256"), "head": meta.get("head")}
        if not same_plan(loaded["book"][1], loaded["nobook"][1]):
            raise SystemExit(f"{opp}: 定跡ありの本と定跡なしの本で, 出だしの割り当てが違う。verdict は出さない")
        plan = loaded["book"][1]
        by_opp[opp], dropped[opp] = units(plan, loaded["book"][2], loaded["nobook"][2])
        by_opp_nt[opp], _ = units(plan, loaded["book"][2], loaded["nobook"][2], drop_timeouts=True)
        if not by_opp[opp] or not by_opp_nt[opp]:
            raise SystemExit(f"{opp}: 使える出だしがない。verdict は出さない")
    main = estimate(by_opp, reps)
    nt = estimate(by_opp_nt, reps)
    v = dict(main, units_dropped=dropped, verdict=main["word"], without_timeout_units=nt)      # 語は丸める前の端 (ci95_raw) から
    if v["verdict"] == "STRONGER":
        v["reading"] = "STRENGTH" if nt["ci95_raw"][0] > 0 else "MAYBE_TIMEOUT_AVOIDANCE"
    return {"verdict": v, "descriptive": desc, "runs": shas, "reps": reps, "seed": SEED, "made": time.strftime("%F %T")}


def save_verdict(base, reps=REPS, sync=os.fsync):
    """判定を <置き場>/verdict.json に 1 回だけ書いて返す。ファイルは無いときにだけ作る (同時に 2 つ起きても片方だけ)。
    判定を断ったときも, 書き込みや同期に失敗したときも, ファイルを残さない (条件がそろえば, あとで出せる)。"""
    path = Path(base) / "verdict.json"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise SystemExit(f"判定はもう出ている (か, 出している途中): {path} (1 回だけ)")
    try:
        with os.fdopen(fd, "w") as f:
            v = verdict(base, reps)
            f.write(json.dumps(v, ensure_ascii=False, indent=1) + "\n")
            f.flush()
            sync(f.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return v


def selftest():
    import tempfile
    assert round(elo(0.5, 100), 6) == 0 and round(elo(0.6145, 2000), 1) == 81.0
    assert elo(1.0, 100) == elo(0.995, 100) and round(elo(0.0, 100) + elo(1.0, 100), 6) == 0       # 0 と 1 は半局ぶん内側
    us = [(1.0, 0.5)] * 30 + [(0.5, 0.5)] * 50 + [(0.0, 0.5)] * 20                    # 定跡あり 0.55, 定跡なし 0.5
    pb, pn, d = diff(us)
    assert (round(pb, 4), pn) == (0.55, 0.5) and round(d, 1) == round(elo(0.55, 200), 1) == 34.9
    est = estimate({"tanuki": us, "aoba": [(b, a) for a, b in us]}, reps=400)         # 片方は逆向き → 平均は 0
    assert est["D"] == 0.0 and est["ci95"][0] < 0 < est["ci95"][1] and est["word"] == "INDISTINGUISHABLE"
    assert est["ci95"] == [round(x, 1) for x in est["ci95_raw"]] and est["ci95_raw"] != est["ci95"]
    assert est["by_opponent"]["tanuki"]["D"] == 34.9 == -est["by_opponent"]["aoba"]["D"]
    assert est == estimate({"aoba": [(b, a) for a, b in us], "tanuki": us}, reps=400)  # 相手の並びに依らない (同じ種)
    strong = estimate({"tanuki": [(1.0, 0.0)] * 40 + [(0.5, 0.5)] * 60, "aoba": [(1.0, 0.5)] * 50 + [(0.5, 0.5)] * 50}, reps=400)
    assert strong["word"] == "STRONGER" and word([-3.0, 4.0]) == "INDISTINGUISHABLE" and word([-9.0, -1.0]) == "WEAKER"
    assert word([0.0, 5.0]) == "INDISTINGUISHABLE" and word([-5.0, 0.0]) == "INDISTINGUISHABLE"      # 端がちょうど 0 は区別できない
    assert word([0.037, 5.0]) == "STRONGER" and word([-5.0, -0.04]) == "WEAKER"                      # 0.0 に丸まる端でも, 丸める前で決める

    # 記録の突き合わせ: 偽の一覧で割り当てを作り, 4 本の出力先を書く
    tmp = Path(tempfile.mkdtemp(prefix="t291_summary_selftest_"))
    pool = [(["7g7f", "3c3d", "2g2f", "8c8d"], 3), (["2g2f", "8c8d", "7g7f", "3c3d"], 1)]
    pairs = M.X_ARGS["pairs"]
    real_load = M.load_pool

    def fake_load(path, plies=None, want_sha=None):     # 出だしの一覧のファイルの代わり (置き場所の名前だけ見る)
        if path != "OPENINGS" or want_sha != M.OPENINGS_SHA:
            raise SystemExit("出だしの一覧が, 実行のときのものと違う")
        M.POOL = pool
        return want_sha
    M.load_pool = fake_load
    M.POOL = pool
    base_args = dict(scale=0.2, eval_dir="E", hash_mb=256, book="/b/user_book1.db", opponent_eval_dir="OD", openings="OPENINGS")

    def write_run(opp, cond, score_fn, **kw):
        d = run_dir(tmp, opp, cond)
        (d / "games").mkdir(parents=True, exist_ok=True)
        reg, book = M.REGISTERED_X[opp], cond == "book"
        plan = M.schedule(pairs, reg["seed"], 4)
        args = dict(M.X_ARGS, stage="X", opponent=opp, seed=reg["seed"], binbo_book=book, **base_args)
        meta = {"args": args, "slots": M.slots_x(opp, book), "engine_sha256": M.ENGINE_SHA, "eval_sha256": M.EVAL_SHA,
                "book_sha256": M.BOOK_SHA, "openings_sha256": M.OPENINGS_SHA, "plan_sha256": "p", "head": "h"}
        binbo_o, opp_o = expected_options(meta, opp, book)
        meta["opponent"] = {"name": opp, "engine_sha256": reg["engine_sha256"], "eval_sha256": reg["eval_sha256"],
                            "binbo_book": book, "binbo_options": binbo_o, "options": opp_o}
        meta.update(kw.get("meta", {}))
        slots = [tuple(s_) for s_ in M.slots_x(opp, book)]
        (d / "run.json").write_text(json.dumps(meta))
        (d / "plan.json").write_text(json.dumps(plan))
        for games in plan:
            for g in games:
                bs = score_fn(g)                       # binbo の得点
                side = 1 if g["arm_black"] else 0      # binbo の先後
                bk = [[], []]
                bk[side] = [False, False, book, book, False]          # 決めた 4 手 (各側 2 手) のあとに定跡の手 2 つ
                bk[1 - side] = [False] * 5
                sl = M.slot_of_pair(g["pair"], slots)
                row = {"game_id": g["game_id"], "pair": g["pair"], "g": g["g"], "arm_black": g["arm_black"], "result": "x",
                       "opening": " ".join(g["opening"]), "arm_cpu": sl[g["arm_cpu"]],
                       "arm_score": 1.0 - bs, "reason": "no_legal_move", "foul": False, "pin": [["4", 0], ["5", 0]],
                       "pin_want": ["4", "5"], "slot": list(sl), "opening_plies": 0, "forced_plies": 4, "book_move": bk,
                       "used_ms": [[10.0] * 5, [10.0] * 5], "charged_ms": [[10.0] * 5, [10.0] * 5], "wall_s": 1.0}
                row.update(kw.get("row", lambda g_: {})(g))
                (d / "games" / f"{g['game_id']}.json").write_text(json.dumps(row))
        return d

    # 定跡あり: binbo は 1 局目に勝ち 2 局目は引き分け (0.75)。定跡なし: 全部引き分け (0.5)
    for opp in OPPS:
        write_run(opp, "book", lambda g: 1.0 if g["g"] == 0 else 0.5)
        write_run(opp, "nobook", lambda g: 0.5)
    v = verdict(tmp, reps=200)
    assert v["verdict"]["verdict"] == "STRONGER" and v["verdict"]["reading"] == "STRENGTH"
    assert v["verdict"]["D"] == round(elo(0.75, 2 * pairs), 1) == 190.8 and v["verdict"]["units_dropped"] == {"tanuki": 0, "aoba": 0}
    assert v["verdict"]["by_opponent"]["aoba"] == {"units": pairs, "score_book": 0.75, "score_nobook": 0.5, "D": 190.8, "ci95": [190.8, 190.8]}
    assert v["verdict"]["word"] == "STRONGER" and v["verdict"]["ci95"] == [190.8, 190.8]
    dsc = v["descriptive"]["tanuki_book"]
    assert dsc["binbo_wins_draws_losses"] == [pairs, pairs, 0] and dsc["binbo_black"]["book_moves_per_game_median"] == 2
    assert v["descriptive"]["tanuki_nobook"]["binbo_white"]["book_moves_per_game_median"] == 0
    h = health(tmp)
    assert h["aoba_book"]["book_moves_total"] == {"binbo": 4 * pairs, "opponent": 0} and h["aoba_book"]["binbo_games_without_book_move"] == 0
    assert h["aoba_nobook"]["book_moves_total"]["binbo"] == 0 and h["aoba_nobook"]["binbo_games_without_book_move"] == 2 * pairs
    runs_h = h
    assert len(runs_h) == 4 and all(x["problems"] == [] and x["games"] == 2 * pairs and not x["excluded_over_limit"] for x in runs_h.values())
    assert all(x["first_reply_mixed_groups"] == 0 and x["first_reply_book_games"] == 0 for x in runs_h.values())    # 偽の記録は最初の応手が定跡でない
    # 点検は勝敗も終わり方の内訳も出さない (本ごとにも, 2 本を足した数でも)。内訳は判定のときにだけ
    hj = json.dumps(h)
    assert not any(w_ in hj for w_ in ("score", "wins", "reasons", "no_legal_move", "time_forfeit", "sennichite", "max_plies"))
    assert dsc["reasons"] == {"no_legal_move": 2 * pairs}

    def refused(text):
        try:
            verdict(tmp, reps=50)
        except SystemExit as exc:
            assert text in str(exc), exc
            return True
        return False

    # 使えない局のある出だしは, 出だしごと (4 局) 除く。時間切れの出だしは感度の確かめでだけ除く
    write_run("tanuki", "nobook", lambda g: 0.5, row=lambda g: {"result": "INVALID", "arm_score": None} if g["game_id"] == "p00003g1" else
              ({"reason": "time_forfeit"} if g["pair"] == 7 else {}))
    v2 = verdict(tmp, reps=50)["verdict"]
    assert v2["units_dropped"] == {"tanuki": 1, "aoba": 0} and v2["by_opponent"]["tanuki"]["units"] == pairs - 1
    assert v2["without_timeout_units"]["by_opponent"]["tanuki"]["units"] == pairs - 2
    write_run("tanuki", "nobook", lambda g: 0.5, row=lambda g: {"pin": [["4", 19], ["5", 0]]} if g["pair"] == 0 else {})
    assert verdict(tmp, reps=50)["verdict"]["units_dropped"]["tanuki"] == 1             # 置き場所 (nice) が変わった局
    # 除いた局が上限を超えた本があれば断る (ちょうど上限は通る)。途中の点検にも印が出る
    lim = MAX_EXCLUDED
    assert lim == 5
    write_run("tanuki", "nobook", lambda g: 0.5, row=lambda g: {"result": "INVALID", "arm_score": None} if g["pair"] < lim and g["g"] == 0 else {})
    assert verdict(tmp, reps=50)["verdict"]["units_dropped"]["tanuki"] == lim and not health(tmp)["tanuki_nobook"]["excluded_over_limit"]
    write_run("tanuki", "nobook", lambda g: 0.5, row=lambda g: {"result": "INVALID", "arm_score": None} if g["pair"] <= lim and g["g"] == 0 else {})
    assert health(tmp)["tanuki_nobook"]["excluded_over_limit"] is True
    try:
        verdict(tmp, reps=50)
        raise AssertionError("除いた局が上限を超えたのに判定が出た")
    except SystemExit as exc:
        assert "上限" in str(exc)
    # binbo の最初の応手が定跡の手かどうか: 同じ局面 (先手は初期局面, 後手は決めた 1 手目のあと) でそろっていれば 0, 1 局だけ違えば 1 群。
    # 1 回しか引かれなかった出だしの局でも, 同じ局面のほかの局と比べるので見つかる
    flip = lambda g: {"book_move": [[True] * 5, [True] * 5]}           # noqa: E731
    write_run("aoba", "book", lambda g: 1.0 if g["g"] == 0 else 0.5, row=flip)
    hb = health(tmp)["aoba_book"]
    assert hb["first_reply_mixed_groups"] == 0 and hb["first_reply_book_games"] == 2 * pairs
    for gid in ("p00006g0", "p00006g1"):                                # 先手の局と後手の局で 1 つずつ
        write_run("aoba", "book", lambda g: 1.0 if g["g"] == 0 else 0.5, row=lambda g, gid=gid: flip(g) if g["game_id"] != gid else {})
        assert health(tmp)["aoba_book"]["first_reply_mixed_groups"] == 1, gid
    write_run("aoba", "book", lambda g: 1.0 if g["g"] == 0 else 0.5)
    # 判定の保存: 1 回だけ。2 回目は断る。断ったとき・同期に失敗したときはファイルを残さない
    vpath = tmp / "verdict.json"
    write_run("tanuki", "nobook", lambda g: 0.5)

    def boom(_fd):
        raise OSError(5, "Input/output error")
    try:
        save_verdict(tmp, reps=50, sync=boom)
        raise AssertionError("同期の失敗が伝わらない")
    except OSError:
        assert not vpath.exists()
    d = write_run("tanuki", "nobook", lambda g: 0.5, meta={"resumed": ["x"]})
    try:
        save_verdict(tmp, reps=50)
        raise AssertionError("断るはずの判定が出た")
    except SystemExit:
        assert not vpath.exists()
    write_run("tanuki", "nobook", lambda g: 0.5)
    v1 = save_verdict(tmp, reps=50)
    assert json.loads(vpath.read_text()) == v1 and v1["verdict"]["verdict"] == "STRONGER"
    try:
        save_verdict(tmp, reps=50)
        raise AssertionError("2 回目の判定が出た")
    except SystemExit as exc:
        assert "1 回だけ" in str(exc) and json.loads(vpath.read_text()) == v1
    vpath.unlink()
    # 断る場合: 局が足りない, 反則, 無効の印, 後片付けなしの印, 続きから流した印, 登録と違う形, 割り当てが違う
    d = write_run("tanuki", "nobook", lambda g: 0.5)
    (d / "games" / "p00001g0.json").rename(tmp / "kept.json")
    assert refused("予定の局がそろっていない")
    (tmp / "kept.json").rename(d / "games" / "p00001g0.json")
    (d / "RUNNING").write_text("x"); assert refused("RUNNING"); (d / "RUNNING").unlink()
    (d / "INVALID_RUN").write_text("x"); assert refused("全部無効"); (d / "INVALID_RUN").unlink()
    write_run("tanuki", "nobook", lambda g: 0.5, row=lambda g: {"foul": True} if g["pair"] == 2 else {})
    assert refused("反則")
    write_run("tanuki", "nobook", lambda g: 0.5, meta={"resumed": ["2026-11-23 01:00:00"]})
    assert refused("resumed")
    for key, val, text in (("slots", M.slots_x("tanuki", True), "枠"), ("engine_sha256", "0", "engine"), ("book_sha256", "0", "book"),
                           ("openings_sha256", "0", "openings")):
        write_run("tanuki", "nobook", lambda g: 0.5, meta={key: val})
        assert refused(text), key
    for patch, text in (({"binbo_book": True}, "枠"), ({"seed": M.REGISTERED_X["aoba"]["seed"]}, "seed"), ({"pairs": 400}, "pairs"),
                        ({"stage": "test"}, "段 X"), ({"scale": 1}, "scale"), ({"ack_pause": ["excluded=30"]}, "ack_pause")):
        m_ = json.loads((run_dir(tmp, "tanuki", "nobook") / "run.json").read_text())
        write_run("tanuki", "nobook", lambda g: 0.5, meta={"args": dict(m_["args"], **patch)})
        assert refused(text), patch
    write_run("tanuki", "nobook", lambda g: 0.5, meta={"opponent": {"name": "tanuki", "engine_sha256": M.REGISTERED_X["tanuki"]["engine_sha256"],
              "eval_sha256": M.REGISTERED_X["tanuki"]["eval_sha256"], "binbo_book": False, "binbo_options": {"USI_OwnBook": "true"}}})
    assert refused("USI_OwnBook")                                                       # 定跡なしの本なのに定跡の設定
    d = write_run("tanuki", "nobook", lambda g: 0.5)
    plan = json.loads((d / "plan.json").read_text())
    plan[0][0]["arm_black"] = not plan[0][0]["arm_black"]
    (d / "plan.json").write_text(json.dumps(plan))
    assert refused("登録の種から作り直したものと違う")
    # 2 本の割り当てを同じように書き換えても, 登録の種から作り直したものと違うので断る
    for cond in CONDS:
        d = write_run("tanuki", cond, (lambda g: 0.5) if cond == "nobook" else (lambda g: 1.0 if g["g"] == 0 else 0.5))
        (d / "plan.json").write_text(json.dumps(plan))
    assert refused("登録の種から作り直したものと違う")
    write_run("tanuki", "book", lambda g: 1.0 if g["g"] == 0 else 0.5)
    # 局の記録が割り当てと違う (出だし / 先後 / 枠 / CPU), 席の設定が登録の形と違う (定跡の手の幅 / 相手の設定), 出だしの一覧が違う
    for patch in ({"opening": "2g2f 8c8d 2f2e 8d8e"}, {"slot": [6, 7]}, {"arm_cpu": 99}):
        write_run("tanuki", "nobook", lambda g: 0.5, row=lambda g, patch=patch: patch if g["game_id"] == "p00004g1" else {})
        assert refused("局の記録が割り当てと違う"), patch
    write_run("tanuki", "nobook", lambda g: 0.5, row=lambda g: {"arm_black": not g["arm_black"]} if g["game_id"] == "p00004g1" else {})
    assert refused("局の記録が割り当てと違う")
    write_run("tanuki", "nobook", lambda g: 0.5)
    good = json.loads((run_dir(tmp, "aoba", "book") / "run.json").read_text())
    for key, val, text in (("binbo_options", dict(good["opponent"]["binbo_options"], BookEvalDiff="30"), "binbo の席の設定"),
                           ("options", dict(good["opponent"]["options"], Threads="2"), "相手の席の設定")):
        write_run("aoba", "book", lambda g: 1.0 if g["g"] == 0 else 0.5, meta={"opponent": dict(good["opponent"], **{key: val})})
        assert refused(text), key
    write_run("aoba", "book", lambda g: 1.0 if g["g"] == 0 else 0.5, meta={"args": dict(good["args"], openings="OTHER")})
    assert refused("出だしの一覧")
    write_run("aoba", "book", lambda g: 1.0 if g["g"] == 0 else 0.5)
    write_run("tanuki", "nobook", lambda g: 0.5)
    assert verdict(tmp, reps=50)["verdict"]["verdict"] == "STRONGER"                    # 元に戻せば出る
    M.load_pool = real_load
    print("t291_summary selftest OK")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    for name in ("health", "verdict"):
        sub.add_parser(name).add_argument("base")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "health":
        print(json.dumps(health(a.base), ensure_ascii=False, indent=1))
        return 0
    print(json.dumps(save_verdict(a.base), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
