#!/usr/bin/env python3
"""Task 335 (reports/task335_latest_yane_mt.md §4): 3 つの回 (A1・A2・A3, 120 組ずつ) をまとめて見る所と, 1 回だけの判定。
Task 333 の experiments/latest_yane/match/t333_seq.py の写し。替えたのは: 下側の止め (点推定 < −5 で NOT_STRONGER) を外した, 線の値 (回が
同じ大きさ), 読む速さの点検 nps, 盤ごとの記述と読む速さの記述, 名前 (T333 -> T335)。

  t335_seq.py look K <work>            回 K までが全部済んだあとに呼ぶ (K = 1, 2, 3)。CONTINUE か STOP だけを出し, <work>/look<K>.json に書く。
                                       得点・差・向き・止めた理由は, 表示にもファイルにも出さない
  t335_seq.py games-sha <work>         済んだ回の局の記録の指紋 (勝敗を出さない)。終わったあとの点検に使う
  t335_seq.py nps <work>               済んだ回の, 読む速さの点検 (勝敗・側・エンジンを出さない)。終わったあとの点検に使う
  t335_seq.py verdict <work> <sha256>  最後の look が STOP で, 点検でコミットした指紋と同じときだけ, 1 回だけ。<work>/verdict.json
  t335_seq.py check-ref <ref> <out>    門: Xeon での読みと静的評価が, 母艦での値と同じか (エンジンの sha256 も登録と照らす)
  t335_seq.py selftest

数え方: 組の得点 = 腕の 2 局の得点の平均。使える組だけ (t335_summary.pair_table)。z = (平均 − 0.5) ÷ (標本の標準偏差 ÷ √組の数)。
線 (O'Brien–Fleming 型, 3 回, 両側 5%, 情報の割合 1/3・2/3・1): |z| ≥ 3.471・2.454・2.004。
- z ≥ 線 → 止める (STRONGER)。z ≤ −線 → 止める (WEAKER)。1・2 回目でどちらでもない → 続ける。
- 3 回目でどちらでもない → INDISTINGUISHABLE。
"""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t335_match as M          # noqa: E402
import t335_summary as S        # noqa: E402

STAGES = ("A1", "A2", "A3")
BOUNDS = (3.471, 2.454, 2.004)
SAME = [k for k in M.COND_KEYS if k != "plan_sha256"]          # 回のあいだで同じでなければならない条件


def stage_dir(work, s):
    return Path(work) / ("stage" + s)


def load_stages(work, k):
    """回 1〜k を読み, 登録の形で全部済んでいることを照らす。[(meta, rows)]。だめなら SystemExit (数は出さない)。"""
    got = []
    for s in STAGES[:k]:
        d = stage_dir(work, s)
        if not (d / "run.json").exists():
            raise SystemExit(f"回 {s} がまだない")
        meta, rows = S.load(d)
        a = meta["args"]
        if a.get("stage") != s or M.check_registered(s, a, [tuple(x) for x in meta["slots"]], meta["engine_sha256"], meta["eval_sha256"],
                                                    meta["book_sha256"], meta["openings_sha256"]):
            raise SystemExit(f"回 {s} の条件が登録と違う")
        M.load_pool(a["openings"], a["opening_plies"], M.OPENINGS_SHA)
        if meta["plan"] != M.schedule(a["pairs"], a["seed"], a["opening_plies"]):
            raise SystemExit(f"回 {s} の割り当てが登録と違う")
        S.check_complete(meta, rows)
        if M.unclean(d):
            raise SystemExit(f"回 {s} に後片付けなしの印 (RUNNING) が残っている")
        h = S.health(meta, rows)
        if h["invalid_run"] or h["pause"]:
            raise SystemExit(f"回 {s} に無効か, 止まって調べる旗がある")
        got.append((meta, rows))
    first = got[0][0]
    for meta, _ in got[1:]:
        diff = [x for x in SAME if meta.get(x) != first.get(x)] + ([] if meta["args"]["base_kind"] == first["args"]["base_kind"] else ["base_kind"])
        if diff:
            raise SystemExit(f"回のあいだで条件が違う: {diff}")
    return got


def zstat(scores):
    n = len(scores)
    if n < 2:
        raise SystemExit("使える組が足りない")
    m, sd = sum(scores) / n, st.stdev(scores)
    se = sd / math.sqrt(n)
    return m, se, ((m - 0.5) / se if se else math.copysign(math.inf, m - 0.5) if m != 0.5 else 0.0)


def decide(scores, k):
    """(止めるか, 語)。k = 1, 2, 3。"""
    m, se, z = zstat(scores)
    b = BOUNDS[k - 1]
    if z >= b:
        return True, "STRONGER"
    if z <= -b:
        return True, "WEAKER"
    return (False, None) if k < 3 else (True, "INDISTINGUISHABLE")


def merged(got, drop_timeouts=False):
    """回をまとめた [(組の得点, 出だしの群)] と除いた組の数。組の番号は回ごとに 0 から始まるので, 回ごとに数えてからつなぐ。"""
    table, dropped = [], 0
    for _, rows in got:
        t, d = S.pair_table(rows, drop_timeouts)
        table += t
        dropped += d
    return table, dropped


def crash_as_loss(got):
    """感度の確かめ: 腕が落ちた局 (側の分からない異常の局も) を腕の負けと数え, 相方の局はそのままの得点で, 組を戻した組の得点と, その局の数。
    基準だけが落ちた組と, どちらかのエンジンの置き場所が変わった局のある組は, 除いたまま。"""
    def moved(r):
        return any(p is not None and w is not None and p != [w, 0] for p, w in zip(r.get("pin") or [], r.get("pin_want") or []))
    out, n = [], 0
    for _, rows in got:
        by = {}
        for r in rows:
            by.setdefault(r["pair"], []).append(r)
        for _, games in sorted(by.items()):
            vals = []
            for r in games:
                if M.usable(r):
                    vals.append(r["arm_score"])
                elif r["result"] == "INVALID" and not moved(r) and not r.get("error", "").startswith("engine base"):
                    vals.append(0.0)
                    n += 1
            if len(vals) == 2:
                out.append(sum(vals) / 2)
    return out, n


def games_sha(work, k):
    h = hashlib.sha256()
    for s in STAGES[:k]:
        for p in sorted((stage_dir(work, s) / "games").glob("p*.json")):
            h.update(f"{s}/{p.name} {M.sha256(p)}\n".encode())
    return h.hexdigest()


def nps(work):
    """済んだ回の全部の局の, 読む速さの点検 (t335_summary.nps_check)。"""
    n = len(read_looks(work))
    if not n:
        raise SystemExit("済んだ回がない")
    return S.nps_check([r for s in STAGES[:n] for r in S.load(stage_dir(work, s))[1]])


def write_once(path, text):
    tmp = Path(str(path) + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise SystemExit(f"もうある: {path}")
    finally:
        os.unlink(tmp)


def read_looks(work):
    """書いてある look の決まりを順に読む。[{'k', 'decision', 'games_sha256'}]。"""
    out = []
    for k in (1, 2, 3):
        p = Path(work) / f"look{k}.json"
        if not p.exists():
            break
        out.append(json.loads(p.read_text()))
        if out[-1]["k"] != k:              # レビュー c3 中: ほかの回の look で上書きされていたら断る
            raise SystemExit(f"look{k}.json の回の番号が {out[-1]['k']}")
    return out


def code_sha():
    """判定に効く道具の指紋。look のあとで道具が変わったら, 前の look を引き継がない (レビュー c1 中)。"""
    return hashlib.sha256("".join(M.sha256(m.__file__) for m in (M, S, sys.modules[__name__])).encode()).hexdigest()


def check_looks(work, looks):
    """書いてある look の全部について, 局の記録と判定の道具がそのときのままかを照らす。"""
    for x in looks:
        if x["games_sha256"] != games_sha(work, x["k"]):
            raise SystemExit(f"look{x['k']} のあとで局の記録が変わっている")
        if x["code_sha256"] != code_sha():
            raise SystemExit(f"look{x['k']} のあとで判定の道具が変わっている")
        # 保存した答えが, その回までの記録から数え直した答えと同じか (レビュー c2 中)。違いの中身は出さない
        stop, _ = decide([v for v, _ in merged(load_stages(work, x["k"]))[0]], x["k"])
        if x["decision"] != ("STOP" if stop else "CONTINUE"):
            raise SystemExit(f"look{x['k']} の保存した答えが, 記録から数え直した答えと違う")


def look(work, k):
    looks = read_looks(work)
    check_looks(work, looks)
    sha = games_sha(work, k)
    if len(looks) < k:                     # もう見た回 (続きから流したとき) は, 上の照らしだけをして同じ答えを返す
        if len(looks) != k - 1 or any(x["decision"] != "CONTINUE" for x in looks):
            raise SystemExit("前の回の look が無いか, もう止まっている")
        got = load_stages(work, k)
        stop, _ = decide([x for x, _ in merged(got)[0]], k)
        write_once(Path(work) / f"look{k}.json", json.dumps({"k": k, "decision": "STOP" if stop else "CONTINUE", "games_sha256": sha,
                                                             "code_sha256": code_sha(), "made": time.strftime("%F %T")}) + "\n")
        looks = read_looks(work)
    print(f"T335_LOOK k={k} {looks[k - 1]['decision']} {time.strftime('%F %T')}", flush=True)
    return looks[k - 1]["decision"]


def compute(got):
    """判定の中身。got = 最後に見た回までの記録。"""
    k = len(got)
    table, dropped = merged(got)
    scores = [x for x, _ in table]
    m, se, z = zstat(scores)
    b = BOUNDS[k - 1]
    _, word = decide(scores, k)
    if word is None:
        raise SystemExit("最後の look は STOP のはずなのに, 数え直すと続ける形になる")
    p, est, _, _ = S.estimate(table)
    out = {"verdict": word, "looks": k, "pairs_used": len(scores), "pairs_dropped": dropped, "score": round(p, 4), "elo": round(S.elo(p), 1),
           "z": round(z, 3), "bound": b,
           # 途中で見る分を入れた幅 (点推定 ± 線 × 標準誤差)。報告にはこれを使う
           "ci95_sequential": [round(S.elo(min(1, max(0, m + s * b * se))), 1) for s in (-1, 1)],
           "ci95_fixed_bootstrap": est["ci95"], "descriptive_groups": {x: est[x] for x in ("ci95_groups", "opening_groups", "top_groups", "pair_sd")}}
    t2, d2 = merged(got, drop_timeouts=True)
    m2, se2, z2 = zstat([x for x, _ in t2])
    out["without_timeout_pairs"] = {"pairs_used": len(t2), "pairs_dropped": d2, "elo": round(S.elo(m2), 1), "z": round(z2, 3)}
    t3, n_arm = crash_as_loss(got)
    m3, _, z3 = zstat(t3)
    out["arm_crash_as_loss"] = {"arm_crash_games": n_arm, "pairs_used": len(t3), "elo": round(S.elo(m3), 1), "z": round(z3, 3)}
    out["reading"] = None if word != "STRONGER" else ("MAYBE_TIMEOUT_AVOIDANCE" if z2 < b else "MAYBE_CRASH_AVOIDANCE" if z3 < b else "STRENGTH")
    use = []
    for _, rows in got:
        ok = {}
        for r in rows:
            ok.setdefault(r["pair"], []).append(r)
        use += [r for g in ok.values() if all(M.usable(x) for x in g) for r in g]
    out["wdl_arm"] = [sum(r["result"] == x for r in use) for x in ("arm", "draw", "base")]
    out["time_forfeit_losses"] = {n: sum(r["reason"] == "time_forfeit" and r["result"] == o for r in use) for n, o in (("arm", "base"), ("base", "arm"))}
    out["by_stage"] = []
    for s, (_, rows) in zip(STAGES, got):
        q = [x for x, _ in S.pair_table(rows)[0]]
        out["by_stage"].append({"stage": s, "pairs": len(q), "elo": round(S.elo(sum(q) / len(q)), 1)})
    out["nps_median"] = S.nps_medians([r for _, rows in got for r in rows])         # 記述: 盤ごとの読む速さ (腕, 基準, 比)
    for name, f in (("arm_black", lambda r: r["arm_black"]), ("arm_white", lambda r: not r["arm_black"]),
                    *((f"board_{b[0]}", (lambda r, b=b: r["slot"][0] == b[0])) for b in M.SLOTS10)):
        g = [r["arm_score"] for r in use if f(r)]
        if not g:
            continue
        out[name] = {"games": len(g), "elo": round(S.elo(sum(g) / len(g)), 1)}
    return out


def verdict(work, want):
    looks = read_looks(work)
    if not looks or looks[-1]["decision"] != "STOP":
        raise SystemExit("最後の look が STOP でない。verdict は出さない")
    k = len(looks)
    check_looks(work, looks)
    got = load_stages(work, k)
    sha = games_sha(work, k)
    if not sha == want == looks[-1]["games_sha256"]:
        raise SystemExit("局の記録の指紋が, 点検でコミットした値か look のときと違う。verdict は出さない")
    if (Path(work) / "verdict.json").exists():
        raise SystemExit("判定は 1 回だけ。もう出ている")
    res = {"verdict": compute(got), "by_side": [S.describe(m, r) for m, r in got], "base_kind": got[0][0]["args"]["base_kind"],
           "engine_sha256": got[0][0]["engine_sha256"], "arm_engine_sha256": got[0][0]["book_sha256"], "games_sha256": sha,
           "run_sha256": [M.run_condition_sha(m) for m, _ in got], "made": time.strftime("%F %T")}
    text = json.dumps(res, ensure_ascii=False, indent=1) + "\n"
    write_once(Path(work) / "verdict.json", text)
    return text


def check_ref(ref, out):
    """だめな理由の一覧 (空なら同じ)。ref = 母艦での値, out = Xeon の門の出力。どちらも <名前>.jsonl (usi_probe) と static-<名前>.json。"""
    want = {**M.BASES, "latest-lf": M.BOOK_SHA}
    bad = []

    def probe(p):
        rows = [json.loads(x) for x in Path(p).read_text().splitlines()]
        head = [x for x in rows if x["kind"] == "header"][0]
        foot = [x for x in rows if x["kind"] == "footer"]
        head["clean"] = len(foot) == 1 and foot[0]["engine_rc"] == 0
        return head, [tuple(x[f] for f in ("position", "bestmove", "score", "nodes", "depth", "info_sha")) for x in rows if x["kind"] == "pos"]
    for n, sha in want.items():
        (h1, r1), (h2, r2) = probe(Path(ref) / f"{n}.jsonl"), probe(Path(out) / f"{n}.jsonl")
        if not h1["engine_sha256"] == h2["engine_sha256"] == sha or not h1["nn_sha256"] == h2["nn_sha256"] == M.EVAL_SHA:
            bad.append(f"{n}: エンジンか評価関数の sha256 が登録と違う")
        if h1["nodes"] != h2["nodes"] or h1["options"] != h2["options"] or h1["positions_sha256"] != h2["positions_sha256"] or len(r1) != 24 or r1 != r2:
            bad.append(f"{n}: 読みが母艦と違う")
        s1, s2 = (json.loads((Path(d) / f"static-{n}.json").read_text()) for d in (ref, out))
        if not (h1["clean"] and h2["clean"] and s1["rc"] == s2["rc"] == 0):
            bad.append(f"{n}: エンジンが正常に終わっていない")
        v1, v2 = s1["results"], s2["results"]
        if len(v1) != 5000 or v1 != v2:
            bad.append(f"{n}: 静的評価が母艦と違う")
    return bad


def selftest():
    import contextlib
    import io
    import random
    import shutil
    import tempfile
    # 線の値: 帰無のとき両側の誤り率が 5% (格子の積分の値を, 乱数の歩みでも粗く照らす)
    rng = random.Random(1)
    n, hit = 40000, 0
    for _ in range(n):
        x = 0.0
        for t0, t1, b in ((0, 1 / 3, BOUNDS[0]), (1 / 3, 2 / 3, BOUNDS[1]), (2 / 3, 1.0, BOUNDS[2])):
            x += rng.gauss(0, math.sqrt(t1 - t0))
            if abs(x) / math.sqrt(t1) >= b:
                hit += 1
                break
    assert 0.045 < hit / n < 0.055, hit / n
    # 語: 強い・弱い・見込みが小さい・続ける・区別できない
    def sc(p, n_, sd=0.33):              # 平均 p, 標準偏差 約 sd の決まった列
        return [p + sd * (1 if i % 2 else -1) for i in range(n_)]
    e = lambda d: 1 / (1 + 10 ** (-d / 400))        # noqa: E731
    assert decide(sc(e(80), 120), 1) == (True, "STRONGER") and decide(sc(e(60), 120), 1) == (False, None)
    assert decide(sc(e(-80), 120), 1) == (True, "WEAKER") and decide(sc(e(-60), 120), 1) == (False, None)       # 下側だけの止めは無い
    assert decide(sc(e(40), 240), 2) == (True, "STRONGER") and decide(sc(e(33), 240), 2) == (False, None) and decide(sc(e(-33), 240), 2) == (False, None)
    assert decide(sc(e(-40), 240), 2) == (True, "WEAKER")
    assert decide(sc(e(26), 360), 3) == (True, "STRONGER") and decide(sc(e(22), 360), 3) == (True, "INDISTINGUISHABLE")
    assert decide(sc(e(-26), 360), 3) == (True, "WEAKER") and decide(sc(e(-22), 360), 3) == (True, "INDISTINGUISHABLE")
    # 偽の記録で, 見る所から判定まで (対局はしない)
    tmp = Path(tempfile.mkdtemp())
    reg, pool = dict(M.REGISTERED), M.OPENINGS_SHA
    try:
        ops = sorted({" ".join(m) for m in (M.make_opening(500 + i, 4) for i in range(40)) if m})
        pf = tmp / "pool.json"
        pf.write_text(json.dumps({"min_rate": M.MIN_RATE, "plies": 4, "csa_files": 1, "games_read": 1, "games": len(ops), "openings": [[o, 1] for o in ops]}))
        M.OPENINGS_SHA = M.sha256(pf)
        M.load_pool(pf, 4, M.OPENINGS_SHA)
        for s, n_ in zip(STAGES, (34, 33, 33)):
            M.REGISTERED[s] = dict(reg[s], pairs=n_)

        def make(work, s, score, base="cur-tt", slots=None, over=None, drop=0):
            d = stage_dir(work, s)
            (d / "games").mkdir(parents=True)
            r = M.REGISTERED[s]
            plan = M.schedule(r["pairs"], r["seed"], 4)
            (d / "plan.json").write_text(json.dumps(plan))
            meta = {"args": dict(r, stage=s, base_kind=base, openings=str(pf)), "slots": slots or M.SLOTS10, "engine_sha256": M.BASES[base],
                    "eval_sha256": M.EVAL_SHA, "book_sha256": M.BOOK_SHA, "openings_sha256": M.OPENINGS_SHA, "options": {}, "arm_options": {},
                    "clock_ms": [30000, 1000], "script_sha256": {}, "plan_sha256": "x" + s, **(over or {})}
            (d / "run.json").write_text(json.dumps(meta))
            gs = [g for games in plan for g in games]
            for i, g in enumerate(gs[:len(gs) - drop]):
                v = score(g["pair"], g["g"])
                (d / "games" / f"{g['game_id']}.json").write_text(json.dumps(
                    {"game_id": g["game_id"], "pair": g["pair"], "g": g["g"], "opening": " ".join(g["opening"]), "arm_black": g["arm_black"],
                     "result": {1.0: "arm", .5: "draw", 0.0: "base"}[v], "arm_score": v, "reason": "resign", "slot": M.SLOTS10[g["pair"] % 4], "plies": 60, "moves": "",
                     "opening_plies": 0, "used_ms": [[1000] * 30, [1000] * 30], "charged_ms": [[1000] * 30, [1000] * 30], "seq": i + 1,
                     "remain_ms": [[5000] * 30, [5000] * 30], "score_cp": [[0] * 30, [0] * 30], "ponder_hit": [0, 0], "ponder_miss": [0, 0], "nps": [[3_000_000] * 30, [2_900_000] * 30],
                     "final_ms": [5000, 5000], "wall_s": 9.0, "pin": [[c, 0] for c in M.SLOTS10[g["pair"] % 4]], "pin_want": M.SLOTS10[g["pair"] % 4]}))

        def said(fn, *a):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r = fn(*a)
            return r, buf.getvalue()

        def refuses(fn, *a):
            try:
                said(fn, *a)
            except SystemExit:
                return True
            return False
        even = lambda p, g: 1.0 if (p + g) % 2 == 0 and p % 3 else 0.5 if p % 3 == 0 else 0.0      # noqa: E731  組の得点はどれも 0.5
        mix = lambda p, g: float((p // 2) % 2 == 0)            # noqa: E731  組の得点 0 か 1 がほぼ半分ずつ (1 の方が少し多い)
        lose = lambda p, g: 0.0 if p % 5 else 1.0              # noqa: E731
        win = lambda p, g: 1.0 if p % 9 else 0.0               # noqa: E731
        w = tmp / "w1"
        make(w, "A1", mix)
        assert refuses(look, w, 2) and refuses(verdict, w, "x")
        r, txt = said(look, w, 1)
        body = (w / "look1.json").read_text()
        assert r == "CONTINUE" and txt.startswith("T335_LOOK k=1 CONTINUE") and set(json.loads(body)) == {"k", "decision", "games_sha256", "code_sha256", "made"}
        assert said(look, w, 1)[0] == "CONTINUE" and refuses(verdict, w, games_sha(w, 1))       # もう一度見ても同じ。続ける形では判定しない
        make(w, "A2", win)
        make(w, "A3", win)
        assert said(look, w, 2)[0] == "STOP" and refuses(look, w, 3)                            # 止まったあとの回は見ない
        assert refuses(verdict, w, "x")
        v = json.loads(said(verdict, w, games_sha(w, 2))[0])["verdict"]
        assert v["verdict"] == "STRONGER" and v["looks"] == 2 and v["pairs_used"] == 67 and v["reading"] == "STRENGTH", v
        assert sum(v[f"board_{b[0]}"]["games"] for b in M.SLOTS10) == 134 and set(v["nps_median"]) == {b[0] for b in M.SLOTS10}
        assert v["ci95_sequential"][0] < v["elo"] < v["ci95_sequential"][1] and v["ci95_sequential"][0] > 0 and refuses(verdict, w, games_sha(w, 2))
        assert v["arm_crash_as_loss"] == {"arm_crash_games": 0, "pairs_used": 67, "elo": v["elo"], "z": v["z"]}
        # 腕が落ちた局・側の分からない異常の局は負けと数え, 基準だけが落ちた組と置き場所が変わった組は除いたまま
        def cr(pair, g, score, err=""):
            return {"pair": pair, "result": "INVALID" if score is None else "x", "arm_score": score, "error": err, "pin": [["1", 0]] * 2, "pin_want": ["1"] * 2}
        fake_rows = [cr(0, 0, 1.0), cr(0, 1, None, "engine arm: EngineError: engine exited"), cr(1, 0, 1.0), cr(1, 1, None, "engine base gone at game end"),
                     cr(2, 0, None, ""), cr(2, 1, 0.5), cr(3, 0, 1.0), cr(3, 1, 1.0), dict(cr(4, 0, 1.0), pin=[["2", 0]] * 2), cr(4, 1, 1.0),
                     dict(cr(5, 0, None, "engine arm gone at game end"), pin=[None, ["2", 0]]), cr(5, 1, 1.0),            # 相手の置き場所も変わっていた
                     dict(cr(6, 0, None, "engine arm,base gone at game end"), pin=[None, None]), cr(6, 1, 1.0)]
        assert crash_as_loss([(None, fake_rows)]) == ([0.5, 0.25, 1.0, 0.5], 3)
        # 弱い側で止めても, 表示と look のファイルは強い側と同じ形 (向きが分からない)
        w = tmp / "w2"
        make(w, "A1", lose)
        r2, txt2 = said(look, w, 1)
        assert r2 == "STOP" and txt2.split()[:3] == ["T335_LOOK", "k=1", "STOP"] and "WEAK" not in (w / "look1.json").read_text()
        assert json.loads(said(verdict, w, games_sha(w, 1))[0])["verdict"]["verdict"] == "WEAKER"
        # 記録が変わった, そろっていない, 印が残る, 条件が違う, 回のあいだで基準が違う → 断る
        for i, (kw, spoil) in enumerate((({"drop": 1}, None), ({}, "RUNNING"), ({}, "INVALID_RUN"), ({"slots": [[1, 2]]}, None), ({"over": {"eval_sha256": "x"}}, None))):
            w = tmp / f"bad{i}"
            make(w, "A1", mix, **kw)
            if spoil:
                (stage_dir(w, "A1") / spoil).write_text("x\n")
            assert refuses(look, w, 1) and not (w / "look1.json").exists(), i
        w = tmp / "w3"
        make(w, "A1", mix); make(w, "A2", mix, over={"options": {"Threads": "1"}})          # noqa: E702
        assert said(look, w, 1)[0] == "CONTINUE" and refuses(look, w, 2)          # 回のあいだで設定が違う
        assert nps(w) == {"games": 68, "fail_sides": 0, "fail_games": []} and refuses(nps, tmp / "none")
        g = sorted((stage_dir(w, "A1") / "games").glob("*.json"))[0]
        g.write_text(g.read_text() + "\n")
        assert refuses(look, w, 1)
        # レビュー c1 中: 1 回目の記録が, 2 回目の look や判定の前に変わっていたら断る。判定の道具が変わっていても断る
        w = tmp / "w5"
        make(w, "A1", mix); make(w, "A2", win)          # noqa: E702
        assert said(look, w, 1)[0] == "CONTINUE"
        g = sorted((stage_dir(w, "A1") / "games").glob("*.json"))[0]
        keep = g.read_text()
        g.write_text(keep + "\n")
        assert refuses(look, w, 2) and not (w / "look2.json").exists()
        g.write_text(keep)
        lk = (w / "look1.json").read_text()
        (w / "look1.json").write_text(json.dumps(dict(json.loads(lk), code_sha256="x")))
        assert refuses(look, w, 1) and refuses(look, w, 2)
        (w / "look1.json").write_text(lk)
        assert said(look, w, 2)[0] == "STOP"
        (w / "look2.json").write_text(lk)                      # c3 中: 1 回目の look で 2 回目を上書きしたら断る
        assert refuses(look, w, 2) and refuses(look, w, 3) and refuses(verdict, w, games_sha(w, 2))
        # レビュー c1 中: 門の照らし。手本の入れ替え, 静的評価の同じずれを断る
        names = {**M.BASES, "latest-lf": M.BOOK_SHA}

        def ref(d, swap=False, shift=0, rc=0, foot=True):
            d.mkdir()
            for i, (n, sh) in enumerate(names.items()):
                sh = M.BOOK_SHA if swap and n == "cur-tt" else sh
                pos = [{"kind": "pos", "position": str(j), "bestmove": "x", "score": "cp 1", "nodes": 9, "depth": 3, "info_sha": "s"} for j in range(24)]
                (d / f"{n}.jsonl").write_text("\n".join(json.dumps(x) for x in [
                    {"kind": "header", "engine_sha256": sh, "nn_sha256": M.EVAL_SHA, "nodes": 9, "options": {}, "positions_sha256": "p"}] + pos
                    + [{"kind": "footer", "engine_rc": 0}] * foot))
                (d / f"static-{n}.json").write_text(json.dumps({"rc": rc, "results": [j + shift for j in range(5000)]}))
            return d
        r0 = ref(tmp / "r0")
        assert check_ref(r0, ref(tmp / "r1")) == [] and check_ref(ref(tmp / "r2", swap=True), r0) and len(check_ref(r0, ref(tmp / "r3", shift=1))) == 2
        assert len(check_ref(r0, ref(tmp / "r4", rc=-11))) == 2 and len(check_ref(r0, ref(tmp / "r5", foot=False))) == 2          # c2 中
        # c2 中: 保存した答えだけを CONTINUE に替えても, 続きも判定もしない
        w = tmp / "w6"
        make(w, "A1", lose); make(w, "A2", win)          # noqa: E702
        assert said(look, w, 1)[0] == "STOP"
        lk = (w / "look1.json").read_text()
        (w / "look1.json").write_text(lk.replace("STOP", "CONTINUE"))
        assert refuses(look, w, 1) and refuses(look, w, 2) and refuses(verdict, w, games_sha(w, 1)) and not (w / "look2.json").exists()
        # 回 1 局も「使えない」なら, その組は除いて数える / 得点が全部同じでも落ちない
        w = tmp / "w4"
        make(w, "A1", even)
        assert said(look, w, 1)[0] == "CONTINUE"
    finally:
        M.REGISTERED.clear(); M.REGISTERED.update(reg)          # noqa: E702
        M.OPENINGS_SHA = pool
        shutil.rmtree(tmp, ignore_errors=True)
    print("t335_seq selftest OK")


def main():
    a = sys.argv[1:]
    if a == ["selftest"]:
        return selftest()
    if len(a) == 3 and a[0] == "look" and a[1] in ("1", "2", "3"):
        look(a[2], int(a[1]))
        return 0
    if len(a) == 3 and a[0] == "check-ref":
        bad = check_ref(a[1], a[2])
        print("REF_OK" if not bad else "REF_NG " + " / ".join(bad))
        return 1 if bad else 0
    if len(a) == 2 and a[0] == "games-sha":
        print(games_sha(a[1], max(1, len(read_looks(a[1])))))
        return 0
    if len(a) == 2 and a[0] == "nps":
        print(json.dumps(nps(a[1]), ensure_ascii=False, indent=1))
        return 0
    if len(a) == 3 and a[0] == "verdict":
        print(verdict(a[1], a[2]), end="")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
