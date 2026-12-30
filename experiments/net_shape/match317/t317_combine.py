#!/usr/bin/env python3
"""Task 317 (reports/task317_mt_clock.md): Task 313 の t313c_combine.py の写しに, 多スレッドの比べの語を出す mt を足した
(名前 T313C -> T317)。§3 の決まり (流す前に固定): d と幅は clock と同じ式 (σ = 0: この 2 本の差, 組の引き直し 20,000 回)。語は
下の端 > 0 → MT_GAIN, 上の端 < 0 → MT_LOSS, ほかで下の端 > −20 (NI_MARGIN) → MT_NOT_WORSE, ほか → MT_UNCLEAR (この順に当てる)。
読み (STRENGTH / MAYBE_TIMEOUT) は MT_UNCLEAR 以外のとき, 時間切れを含む組を除いた側の語と同じかで付ける。記述: 盤ごとの d,
組の始めた時刻の 1 時間ごとの束で引き直した幅, 学習のぶれ σ 17.9 を入れた幅。
  $VENV_PY -B experiments/net_shape/match317/t317_combine.py mt <置き場> --games-sha <点検でコミットした局の記録の sha256>
下の説明は元のまま (clock・combine・depth はこの実験では流さない)。

Task 313 §3.2 (reports/task313_sfnn_full.md): Task 312 の t312_combine.py の写しに, 1 本の腕 (C) の時計の語を出す clock を足した
(名前 T312 -> T317)。§3.2 の決まり (学習の前に固定): d = 腕の組の得点の和に連続の補正をした得点率の Elo (この combine と同じ式),
幅 = d ± 1.96 SE_g (σ = 0: この 2 本の差), 下の端 > 0 → CLOCK_GAIN, 上の端 < 0 → CLOCK_LOSS, ほか → CLOCK_UNCLEAR。読み (STRENGTH /
MAYBE_TIMEOUT) は語が CLOCK_GAIN か CLOCK_LOSS のときだけ, 時間切れを含む組を除いた側の語と同じかで付ける (with_timeouts と同じ)。
境界 (得点率 0.05 以下か 0.95 以上) は大きさと幅を出さず, 語はいつもの式。学習のぶれを入れた幅 (σ = 17.9) は記述。
  $VENV_PY -B experiments/net_shape/match317/t317_combine.py clock <置き場> --games-sha <点検でコミットした局の記録の sha256>
下の説明は元のまま (combine と depth はこの実験では流さない)。

Task 312 (reports/task312_equal_time_home.md §3): 種 2 本の腕をまとめた記述の数字と語を, 1 つの形・1 つの時計ごとに 1 回だけ出す。

  $VENV_PY -B experiments/net_shape/match317/t317_combine.py combine <置き場> W L     # W1L と W2L の判定 (verdict.json) が両方そろってから
  $VENV_PY -B experiments/net_shape/match317/t317_combine.py depth <置き場> W         # 同じ形の L と S のまとめ (combined_*.json) がそろってから
  $VENV_PY -B experiments/net_shape/match317/t317_combine.py selftest

決まり (事前登録 §3, 結果を見る前に固定):
- 種ごとの差 d_s = 腕の組の得点の和に連続の補正 ((和 + 0.5) / (組の数 + 1)) をした得点率の Elo (t317_summary.py verdict と同じ組・同じ除き方,
  直接の対局の尺度。全勝・全敗でも有限)。まとめた差 d = (d_1 + d_2) / 2。
- 対局のぶれ (組は互いに独立と仮定した近似。同じ時間帯の組に共通の負荷のぶれは幅に入らない): 種ごとに組を重複ありで引き直し (各 20,000 回, 種は決めた値), 引き直した d の 2.5% と 97.5% の点。SE_g は引き直した d の標準偏差。
- 学習のぶれ (事前に置いた仮定。この直接の対局で測ったものではない): 物差しの尺度で網 1 本あたり 5.4 (Task 290 の見立て) → 種ごとの差
  (網 2 本) は 5.4√2, 種 2 本の平均で 5.4。直接の対局は物差しより大きく出る (docs/evaluation_protocol.md: Task 104/110/112/113 で
  2.4・2.3・1.8・3.6 倍, 中央値 2.35) ので, 主の σ = 5.4 × 2.35 = 12.7。記述として σ 5.4 の幅も出す。
- 主の幅 = d ± 1.96 × √(SE_g² + 12.7²)。下の端 > 0 で両方の種の d_s > 0 → GAIN, 上の端 < 0 で両方の d_s < 0 → LOSS, ほか → UNCLEAR。
- 境界: どれかの種の得点率 (補正なし) が 0.05 以下か 0.95 以上なら, 大きさ・幅・引き直しの列は出さず保存もしない
  (d = null, boundary = true)。語はいつもと同じ式で出す (境界をまたいでも語が飛ばない)。深さは出さない。
- 時間切れの感度: 時間切れを含む組を除いた d と語も同じ式で出す。主の語が GAIN か LOSS で, 除いた側の語が同じなら reading = STRENGTH,
  違えば reading = MAYBE_TIMEOUT (「時間切れの差かもしれない」)。UNCLEAR なら reading は出さない。除いた組が無ければ主の結果をそのまま使う。
- 深さ (depth): d_L − d_S。幅は対局のぶれだけ (同じ網どうしなので学習のぶれの一部は打ち消すが, 網 × 時計の交互作用は残る)。
  S と L は続けて指した 2 つの条件 (時刻・負荷・P/E の組の数が違いうる) なので, 時計だけの効果とは読まない。語は付けない。
- 読む局の集まり: 判定 (verdict.json) と同じもの。予定の局がそろっていること (check_complete) と, verdict.json の run_sha256 が
  今の run.json の条件の指紋と同じことを確かめ, 局の記録の全体の sha256 を出力に書く (終わったあとの点検でコミットした値と照らす)。
- 出力は <置き場>/combined_<形><時計>.json (深さ用の引き直しの列 boot を中に持つ) と <置き場>/depth_<形>.json。どれも 1 回だけ。
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t317_match as M          # noqa: E402
import t317_summary as S        # noqa: E402

SIGMA_GAUNTLET = 5.4            # 物差しの尺度, 種 2 本の平均の差の学習のぶれ
DIRECT_FACTOR = 2.35            # 直接の対局 / 物差し (Task 104/110/112/113 の中央値)
SIGMA_TRAIN = round(SIGMA_GAUNTLET * DIRECT_FACTOR, 1)      # 12.7
BOUNDARY = 0.05                 # 種の得点率がこれ以下か 1 - これ以上なら, 大きさを出さない (向きだけ)
REPS = 20000
SEED = 3120


def elo(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / p - 1)


def elo_cc(total, n):
    """組の得点の和 total (n 組) から, 連続の補正 (0.5 を足し 1 で割る) をした得点率の Elo。全勝・全敗でも有限で,
    0 の側へ寄せる (n = 200, 得点率 0.15〜0.85 で差は 2.4 Elo 以下)。主の d と引き直しの両方にこれを使う。"""
    return elo((total + 0.5) / (n + 1))


def games_sha(stage_dir):
    """局の記録 (games/p*.json) を名前の順に並べた全体の sha256 (終わったあとの点検と同じ数え方)。"""
    h = hashlib.sha256()
    for p in sorted((Path(stage_dir) / "games").glob("p*.json")):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def seed_scores(stage_dir):
    """1 本の腕の (条件の記録, 組の得点の列, 時間切れを含む組を除いた列)。判定が出ていて, 後片付けなしの印が無く,
    予定の局がそろい, 判定のときと条件の指紋が同じことを確かめてから読む。"""
    d = Path(stage_dir)
    if not (d / "verdict.json").exists():
        raise SystemExit(f"判定がまだ出ていない: {d}")
    if M.unclean(d):
        raise SystemExit(f"後片付けなしの印が残っている: {d}")
    meta, rows = S.load(d)
    S.check_complete(meta, rows)
    v = json.loads((d / "verdict.json").read_text())
    if v.get("run_sha256") != M.run_condition_sha(meta):
        raise SystemExit(f"判定のときと条件の記録が違う: {d}")
    table, _ = S.pair_table(rows)
    table_nt, _ = S.pair_table(rows, drop_timeouts=True)
    return meta, [sc for sc, _ in table], [sc for sc, _ in table_nt]


def boot(scores, rng, reps=REPS):
    n = len(scores)
    return [elo_cc(sum(scores[rng.randrange(n)] for _ in range(n)), n) for _ in range(reps)]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def word_of(d, se_g, sigma):
    se = math.sqrt(se_g ** 2 + sigma ** 2)
    lo, hi = d - 1.96 * se, d + 1.96 * se
    return ("GAIN" if lo > 0 else ("LOSS" if hi < 0 else "UNCLEAR")), [round(lo, 2), round(hi, 2)]


def agree(word_ci, ds):
    """(語, 幅, UNCLEAR の理由の一覧, 種の向きがそろったか)。GAIN は幅の下の端 > 0 かつ両方の種の d_s > 0, LOSS は上の端 < 0
    かつ両方 < 0。理由は当たるものを全部書く: "width" (幅が 0 をまたぐ), "seeds_disagree" (種ごとの d_s の向きが分かれた)。
    各種の得点に対して単調。"""
    word, ci = word_ci
    same = all(v > 0 for v in ds.values()) or all(v < 0 for v in ds.values())
    reasons = []
    if word == "UNCLEAR":
        reasons.append("width")
    if not same:
        reasons.append("seeds_disagree")
    if word == "GAIN" and not all(v > 0 for v in ds.values()):
        word = "UNCLEAR"
    if word == "LOSS" and not all(v < 0 for v in ds.values()):
        word = "UNCLEAR"
    return word, ci, (reasons if word == "UNCLEAR" else []), same


def combine_values(by_seed, rng, reps=REPS, sigma=SIGMA_TRAIN, sigma_desc=SIGMA_GAUNTLET):
    """by_seed = {種: 組の得点の列}。まとめた d と語, 引き直しの列。Task 313: 主の σ と記述の σ を引数に (既定は元の値)。"""
    ds = {k: elo_cc(sum(v), len(v)) for k, v in by_seed.items()}
    draws = [boot(v, rng, reps) for v in by_seed.values()]
    comb = [sum(x) / len(x) for x in zip(*draws)]
    d = sum(ds.values()) / len(ds)
    se_g = st.pstdev(comb)
    word, ci, why, same = agree(word_of(d, se_g, sigma), ds)
    word_small, ci_small, _, _ = agree(word_of(d, se_g, sigma_desc), ds)
    raw = [sum(v) / len(v) for v in by_seed.values()]
    if any(p_ <= BOUNDARY or p_ >= 1 - BOUNDARY for p_ in raw):
        # 境界 (どれかの種の得点率が 0.05 以下か 0.95 以上): 引き直しの幅が狭く出て大きさを測れないので, 大きさ・幅・引き直しの列は
        # 出さない (保存もしない)。語はいつもと同じ式のまま (境界をまたいでも語が飛ばない)
        return {"d": None, "boundary": True, "raw_score": [round(p_, 4) for p_ in raw], "by_seed": None,
                "pairs": {k: len(v) for k, v in by_seed.items()}, "games_ci95": None, "se_games": None,
                "sigma_train": sigma, "ci95_total": None, "word": word, "unclear_reason": why, "seeds_agree": same,
                "descriptive_sigma_5.4": None, "note": "境界: 大きさは測れない (語はいつもの式)"}, None
    return {"d": round(d, 2), "boundary": False, "by_seed": {k: round(v, 2) for k, v in ds.items()},
            "pairs": {k: len(v) for k, v in by_seed.items()},
            "games_ci95": [round(pct(comb, 0.025), 2), round(pct(comb, 0.975), 2)], "se_games": round(se_g, 2),
            "sigma_train": sigma, "ci95_total": ci, "word": word, "unclear_reason": why, "seeds_agree": same,
            "descriptive_sigma_5.4": {"ci95_total": ci_small, "word": word_small, "sigma": sigma_desc}}, comb


def with_timeouts(res, by_seed_nt, rng, reps=REPS, by_seed=None, sigma=SIGMA_TRAIN, sigma_desc=SIGMA_GAUNTLET):
    """時間切れを含む組を除いた側。除いた組が 1 つも無ければ (by_seed と同じ列), 引き直しをし直さず主の結果をそのまま使う
    (別の乱数列で幅の端だけが動き, 読みが変わるのを防ぐ)。"""
    if by_seed is not None and by_seed_nt == by_seed:
        nt = res
    else:
        nt, _ = combine_values(by_seed_nt, rng, reps, sigma, sigma_desc)
    res["without_timeout_pairs"] = {k: nt[k] for k in ("d", "by_seed", "pairs", "ci95_total", "word", "boundary")}
    if res["word"] == "UNCLEAR":
        res["reading"] = None
    else:
        res["reading"] = "STRENGTH" if nt["word"] == res["word"] else "MAYBE_TIMEOUT"
    return res


def write_once(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    try:
        os.link(tmp, path)          # もうあれば失敗する (1 回だけ)
    except FileExistsError:
        raise SystemExit(f"もう出ている (1 回だけ): {path}")
    finally:
        os.unlink(tmp)
    return path.read_text()


def stage_dir(root, arm_id):
    return Path(root) / arm_id / "stageA"


def combine(root, shape, tc, want_games=None):
    """want_games = {腕: 点検でコミットした局の記録の sha256}。数え直して違えば, 何も計算せずに断る。"""
    root = Path(root)
    out = root / f"combined_{shape}{tc}.json"
    if out.exists():
        raise SystemExit(f"もう出ている (1 回だけ): {out}")
    by_seed, by_seed_nt, metas, shas = {}, {}, {}, {}
    for sd in ("1", "2"):
        arm_id = f"{shape}{sd}{tc}"
        meta, sc, sc_nt = seed_scores(stage_dir(root, arm_id))
        if meta["args"].get("arm_id") != arm_id or meta["args"].get("stage") != "A":
            raise SystemExit(f"{arm_id} の置き場の記録が別の腕を指している")
        by_seed[sd], by_seed_nt[sd], metas[sd] = sc, sc_nt, meta
        shas[arm_id] = games_sha(stage_dir(root, arm_id))
        if want_games is not None and want_games.get(arm_id) != shas[arm_id]:
            raise SystemExit(f"{arm_id} の局の記録の sha256 が点検の値と違う (まとめを出さない)")
    rng = random.Random(SEED + "WHX".index(shape) * 10 + "SL".index(tc))
    res, comb = combine_values(by_seed, rng)
    res = with_timeouts(res, by_seed_nt, random.Random(SEED + 100 + "WHX".index(shape) * 10 + "SL".index(tc)), by_seed=by_seed)
    res.update(shape=shape, tc=tc, arms=[f"{shape}{s}{tc}" for s in "12"], games_sha256=shas,
               run_sha256={s: M.run_condition_sha(m) for s, m in metas.items()},
               combine_sha256=M.sha256(Path(__file__)))
    res["boot"] = None if comb is None else [round(x, 3) for x in comb]   # 深さの比べに使う引き直しの列 (境界では保存しない)
    text = write_once(out, res)
    shown = json.loads(text)
    shown.pop("boot", None)
    return json.dumps(shown, ensure_ascii=False, indent=1) + "\n"


SIGMA_313 = 17.9                # Task 313 §3.2: 学習のぶれを入れた幅 (物差し 5.4 × 倍率 2.35 × 両側 √2) は記述
CLOCK_WORDS = {"GAIN": "CLOCK_GAIN", "LOSS": "CLOCK_LOSS", "UNCLEAR": "CLOCK_UNCLEAR"}


def clock_values(scores, scores_nt, reps=REPS):
    """Task 313 §3.2: 1 本の腕の組の得点の列 (と時間切れを含む組を除いた列) から, σ = 0 の語と読み。"""
    by, by_nt = {"1": scores}, {"1": scores_nt}
    res, comb = combine_values(by, random.Random(SEED + 313), reps, sigma=0.0, sigma_desc=SIGMA_313)
    res["unclear_reason"] = [r for r in res["unclear_reason"] if r != "seeds_disagree"]   # 1 本の腕 (k1 低)
    res.pop("seeds_agree", None)                                                          # 1 本の腕 (Codex k2 低)
    if not scores_nt:
        # 全部の組に時間切れがある (k1 高): 除いた側は 0 組で出せない。主の語は全部の組から出し, 語が CLOCK_GAIN か
        # CLOCK_LOSS なら, 時間切れを除いて確かめられないので MAYBE_TIMEOUT
        res["without_timeout_pairs"] = {"d": None, "by_seed": None, "pairs": {"1": 0}, "ci95_total": None, "word": None,
                                        "boundary": None, "note": "時間切れの無い組が 0: 出せない"}
        res["reading"] = None if res["word"] == "UNCLEAR" else "MAYBE_TIMEOUT"
    else:
        res = with_timeouts(res, by_nt, random.Random(SEED + 413), reps, by_seed=by, sigma=0.0, sigma_desc=SIGMA_313)
        res["without_timeout_pairs"]["word"] = CLOCK_WORDS[res["without_timeout_pairs"]["word"]]
    res["word"] = CLOCK_WORDS[res["word"]]
    res["descriptive_sigma_5.4"] and res["descriptive_sigma_5.4"].update(word=CLOCK_WORDS[res["descriptive_sigma_5.4"]["word"]])
    res["with_training_noise"] = res.pop("descriptive_sigma_5.4")         # σ 17.9 の幅と語 (記述)
    return res


def clock(root, want_games):
    """腕 C の判定 (verdict.json) が出たあと 1 回だけ: <置き場>/clock_C.json。局の記録の sha256 が点検の値と違えば断る。"""
    root = Path(root)
    out = root / "clock_C.json"
    if out.exists():
        raise SystemExit(f"もう出ている (1 回だけ): {out}")
    meta, sc, sc_nt = seed_scores(stage_dir(root, "C"))
    if meta["args"].get("arm_id") != "C" or meta["args"].get("stage") != "A":
        raise SystemExit("C の置き場の記録が別の腕を指している")
    sha = games_sha(stage_dir(root, "C"))
    if sha != want_games:
        raise SystemExit("C の局の記録の sha256 が点検の値と違う (語を出さない)")
    res = clock_values(sc, sc_nt)
    res.update(arm="C", games_sha256=sha, run_sha256=M.run_condition_sha(meta), combine_sha256=M.sha256(Path(__file__)))
    return write_once(out, res)


NI_MARGIN = 20.0               # Task 317 §3.1: 「これより悪くはない」の余裕 (直接の対局の尺度の Elo)
MT_ARM = "M"
SEED_317 = 3170


def mt_word(lo, hi):
    """Task 317 §3.1: 幅の両端から語。この順に当てる: 下の端 > 0, 上の端 < 0, 下の端 > −NI_MARGIN, ほか。"""
    if lo > 0:
        return "MT_GAIN"
    if hi < 0:
        return "MT_LOSS"
    if lo > -NI_MARGIN:
        return "MT_NOT_WORSE"
    return "MT_UNCLEAR"


def mt_values(scores, scores_nt, reps=REPS):
    """Task 317: 1 本の腕の組の得点の列 (と時間切れを含む組を除いた列) から, σ = 0 の d・幅・語と読み。"""
    res, _ = combine_values({"1": scores}, random.Random(SEED_317), reps, sigma=0.0, sigma_desc=SIGMA_313)
    # 語は丸める前の両端で選ぶ (コードの観点 c1 高 1)。combine_values と同じ種・同じ引き直しの列 (先頭で同じ rng から引く) なので,
    # 丸めの前の ci95_total と同じ値。境界 (得点率 0.05 以下か 0.95 以上) でも同じ式 (combine_values は幅を出さないだけ)
    draws = boot(scores, random.Random(SEED_317), reps)
    d_raw, se_raw = elo_cc(sum(scores), len(scores)), st.pstdev(draws)
    lo, hi = d_raw - 1.96 * se_raw, d_raw + 1.96 * se_raw
    if not res["boundary"]:
        assert [round(lo, 2), round(hi, 2)] == res["ci95_total"], (lo, hi, res["ci95_total"])
    word = mt_word(lo, hi)
    out = {k: res[k] for k in ("d", "boundary", "pairs", "games_ci95", "se_games", "ci95_total")}
    out["ci95_raw"] = None if res["boundary"] else [lo, hi]   # 語を選んだ丸める前の両端 (統計 c2 低 2)。境界では幅を出さない (c3 高)
    out.update(word=word, ni_margin=NI_MARGIN, sigma_train=0.0,
               loss_within_margin=(word == "MT_LOSS" and lo > -NI_MARGIN),
               with_training_noise=res["descriptive_sigma_5.4"])          # σ 17.9 の幅と語 (記述。語は GAIN/LOSS/UNCLEAR の式のまま)
    if res["boundary"]:
        out["note"] = "境界: 大きさは測れない (語はいつもの式)"
    if not scores_nt:
        out["without_timeout_pairs"] = {"d": None, "pairs": 0, "ci95_total": None, "word": None, "note": "時間切れの無い組が 0: 出せない"}
        out["reading"] = None if word == "MT_UNCLEAR" else "MAYBE_TIMEOUT"
        return out
    if scores_nt == scores:
        nt = dict(out, pairs={"1": len(scores_nt)})
    else:
        nt = mt_values(scores_nt, [], reps)
        nt["pairs"] = {"1": len(scores_nt)}
    out["without_timeout_pairs"] = {"d": nt["d"], "pairs": nt["pairs"]["1"], "ci95_total": nt["ci95_total"], "word": nt["word"]}
    out["reading"] = None if word == "MT_UNCLEAR" else ("STRENGTH" if nt["word"] == word else "MAYBE_TIMEOUT")
    return out


def hour_clusters(rows):
    """Task 317 (記述): 組ごとの (得点, 組の 1 局目の始めた時刻の時の束 YYYYMMDD-HH)。使える組だけ (S.pair_table と同じ除き方)。"""
    by = {}
    for r in rows:
        by.setdefault(r["pair"], []).append(r)
    out = []
    for _, games in sorted(by.items()):
        if len(games) != 2 or not all(M.usable(g) for g in games):
            continue
        first = min(games, key=lambda g: g["g"])
        out.append((sum(g["arm_score"] for g in games) / 2, str(first.get("started", ""))[:11]))
    return out


def cluster_ci(pairs, rng, reps=REPS):
    """束 (時) を重複ありで引き直した d の 2.5%・97.5% 点 (記述)。"""
    groups = {}
    for sc, key in pairs:
        g = groups.setdefault(key, [0.0, 0])
        g[0] += sc
        g[1] += 1
    gl = [groups[k] for k in sorted(groups)]
    ds = []
    for _ in range(reps):
        tot = n = 0
        for g in rng.choices(gl, k=len(gl)):
            tot += g[0]
            n += g[1]
        ds.append(elo_cc(tot, n))
    return {"clusters": len(gl), "ci95": [round(pct(ds, 0.025), 2), round(pct(ds, 0.975), 2)], "se": round(st.pstdev(ds), 2)}


def mt_desc(rows, boundary):
    """Task 317 §3.4 の記述 (語に使わない)。境界では大きさの出るものを出さない。"""
    desc = {}
    for b in M.SLOTS10:                                    # 記述: 盤ごとの d (組の 2 局は同じ盤で指す)
        t_, _ = S.pair_table([r for r in rows if r["slot"][0] == b[0]])
        bs = [x for x, _ in t_]
        desc[f"board_{b[0]}"] = {"pairs": len(bs), "d": round(elo_cc(sum(bs), len(bs)), 2) if bs and not boundary else None}
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r["pair"], []).append(r)
    us = [r for g_ in by_pair.values() if len(g_) == 2 and all(M.usable(x) for x in g_) for r in g_]   # 記述: 腕の先後ごとの得点 (§3.4。境界では出さない)。d と同じ 2 局とも使える組だけ (統計 c4 低 2)
    desc["arm_score_by_color"] = None if boundary else {
        c: {"games": len(g_), "score": round(sum(r["arm_score"] for r in g_) / len(g_), 4) if g_ else None}
        for c, g_ in (("black", [r for r in us if r["arm_black"]]), ("white", [r for r in us if not r["arm_black"]]))}
    hc = hour_clusters(rows)
    desc["hour_clusters"] = None if boundary or not hc else cluster_ci(hc, random.Random(SEED_317 + 1))
    desc["time_forfeit_games"] = sum(r["reason"] == "time_forfeit" for r in rows)
    desc["nps_median"] = S.nps_medians(rows)               # 記述: エンジン × 盤ごとの nps の中央値と盤ごとの比 (§3.4)
    return desc


def mt(root, want_games):
    """腕 M の判定 (verdict.json) が出たあと 1 回だけ: <置き場>/mt_M.json。局の記録の sha256 が点検の値と違えば断る。"""
    root = Path(root)
    out = root / f"mt_{MT_ARM}.json"
    if out.exists():
        raise SystemExit(f"もう出ている (1 回だけ): {out}")
    sd = stage_dir(root, MT_ARM)
    meta, sc, sc_nt = seed_scores(sd)
    if meta["args"].get("arm_id") != MT_ARM or meta["args"].get("stage") != "A":
        raise SystemExit("M の置き場の記録が別の腕を指している")
    sha = games_sha(sd)
    if sha != want_games:
        raise SystemExit("M の局の記録の sha256 が点検の値と違う (語を出さない)")
    res = mt_values(sc, sc_nt)
    _, rows = S.load(sd)
    desc = mt_desc(rows, res["boundary"])
    res.update(arm=MT_ARM, descriptive=desc, games_sha256=sha, run_sha256=M.run_condition_sha(meta), combine_sha256=M.sha256(Path(__file__)))
    return write_once(out, res)


def depth(root, shape, want_sha=None):
    """want_sha = {"S": sha256, "L": sha256}: まとめのファイルの sha256 (まとめたあとにコミットした値)。違えば断る。"""
    root = Path(root)
    got = {}
    for tc in ("S", "L"):
        c = root / f"combined_{shape}{tc}.json"
        if not c.exists():
            raise SystemExit(f"まだまとめていない: {c}")
        if want_sha is not None and M.sha256(c) != want_sha.get(tc):
            raise SystemExit(f"まとめのファイルの sha256 がコミットした値と違う: {c}")
        cj = json.loads(c.read_text())
        bl = cj.get("boot") or []
        if len(bl) != REPS or cj.get("shape") != shape or cj.get("tc") != tc:
            raise SystemExit(f"引き直しの列の長さが {REPS} でないか, 形・時計が違う: {c}")
        if cj.get("boundary"):
            raise SystemExit(f"境界のまとめ (大きさを測れない) なので深さは出さない: {c}")
        got[tc] = (cj, bl)
    diff = [l_ - s_ for l_, s_ in zip(got["L"][1], got["S"][1])]
    res = {"shape": shape, "d_L_minus_S": round(got["L"][0]["d"] - got["S"][0]["d"], 2),
           "games_ci95": [round(pct(diff, 0.025), 2), round(pct(diff, 0.975), 2)],
           "note": "幅は対局のぶれだけ。S と L は続けて指した 2 つの条件の記述の差で, 語は付けない"}
    return write_once(root / f"depth_{shape}.json", res)


def selftest():
    assert SIGMA_TRAIN == 12.7
    rng = random.Random(1)
    even = {"1": [0.5] * 200, "2": [0.5, 0.5, 0.0, 1.0] * 50}
    r, _ = combine_values(even, rng, 500)
    assert abs(r["d"]) < 1e-9 and r["word"] == "UNCLEAR" and r["ci95_total"][0] < -25 and r["ci95_total"][1] > 25, r
    strong = {"1": [0.75] * 300, "2": [0.7] * 300}
    r, comb = combine_values(strong, reps=500, rng=random.Random(2))
    assert r["word"] == "GAIN" and r["se_games"] < 1e-6 and abs(r["d"] - (elo_cc(225, 300) + elo_cc(210, 300)) / 2) < 0.01, r
    assert abs(r["ci95_total"][1] - r["d"] - 1.96 * SIGMA_TRAIN) < 0.02
    weak = {"1": [0.3] * 300, "2": [0.35] * 300}
    assert combine_values(weak, reps=500, rng=random.Random(3))[0]["word"] == "LOSS"
    # 学習のぶれだけで UNCLEAR になる差 (+24 未満) は GAIN にしない。σ 5.4 の記述では GAIN になる差
    near = {"1": [0.53] * 300, "2": [0.53] * 300}
    rn = combine_values(near, reps=500, rng=random.Random(4))[0]
    assert rn["word"] == "UNCLEAR" and rn["descriptive_sigma_5.4"]["word"] == "GAIN", rn
    # 時間切れの感度: 除いた側で語が変われば MAYBE_TIMEOUT
    r1 = with_timeouts(combine_values(strong, reps=500, rng=random.Random(5))[0], strong, random.Random(6), 500)
    assert r1["reading"] == "STRENGTH"
    # 除いた組が無いときは主の結果をそのまま使う (幅の端が別の乱数で動かない)
    edge = {"1": [0.0] * 34 + [0.25] * 48 + [0.5] * 37 + [0.75] * 4 + [1.0] * 77,
            "2": [0.0] * 34 + [0.25] * 48 + [0.5] * 37 + [0.75] * 4 + [1.0] * 77}
    re_, _ = combine_values(edge, reps=500, rng=random.Random(7))
    re_ = with_timeouts(re_, edge, random.Random(8), 500, by_seed=edge)
    assert re_["without_timeout_pairs"]["ci95_total"] == re_["ci95_total"] and re_["without_timeout_pairs"]["word"] == re_["word"]
    r2 = with_timeouts(combine_values(strong, reps=500, rng=random.Random(5))[0], even, random.Random(6), 500)
    assert r2["reading"] == "MAYBE_TIMEOUT"
    assert with_timeouts(combine_values(even, reps=500, rng=random.Random(5))[0], strong, random.Random(6), 500)["reading"] is None
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "x.json"
        write_once(p, {"a": 1})
        try:
            write_once(p, {"a": 2})
            raise AssertionError("2 回目は断る")
        except SystemExit:
            pass
        assert json.loads(p.read_text()) == {"a": 1} and not list(Path(t).glob("*.tmp*"))
        try:
            seed_scores(Path(t) / "W1L" / "stageA")
            raise AssertionError("判定の無い置き場は読まない")
        except SystemExit:
            pass
        # 2 回目の combine は断る (引き直しの列は同じファイルの中)
        (Path(t) / "combined_WL.json").write_text('{"keep": 1}')
        try:
            combine(t, "W", "L")
            raise AssertionError("2 回目は断る")
        except SystemExit:
            pass
        assert json.loads((Path(t) / "combined_WL.json").read_text()) == {"keep": 1}
        # 深さ: 引き直しの列の長さ・形・時計が違えば断る
        (Path(t) / "combined_WS.json").write_text(json.dumps({"d": 1, "shape": "W", "tc": "S", "boot": [1, 2]}))
        (Path(t) / "combined_WL.json").write_text(json.dumps({"d": 2, "shape": "W", "tc": "L", "boot": [0.0] * REPS}))
        try:
            depth(t, "W")
            raise AssertionError("短い列は断る")
        except SystemExit:
            pass
        (Path(t) / "combined_WS.json").write_text(json.dumps({"d": 1, "shape": "W", "tc": "L", "boot": [0.0] * REPS}))
        try:
            depth(t, "W")
            raise AssertionError("時計の違うまとめは断る")
        except SystemExit:
            pass
        (Path(t) / "combined_WS.json").write_text(json.dumps({"d": 1, "shape": "W", "tc": "S", "boot": [0.0] * REPS}))
        assert json.loads(depth(t, "W"))["d_L_minus_S"] == 1
        os.unlink(Path(t) / "depth_W.json")
        try:
            depth(t, "W", {"S": "x", "L": M.sha256(Path(t) / "combined_WL.json")})
            raise AssertionError("コミットした値と違うまとめは断る")
        except SystemExit:
            pass
        assert json.loads(depth(t, "W", {"S": M.sha256(Path(t) / "combined_WS.json"),
                                         "L": M.sha256(Path(t) / "combined_WL.json")}))["d_L_minus_S"] == 1
        # 全勝・全敗でも有限 (連続の補正)
        allwin = {"1": [1.0] * 200, "2": [1.0] * 200}
        ra = combine_values(allwin, reps=200, rng=random.Random(9))[0]
        assert ra["boundary"] and ra["d"] is None and ra["ci95_total"] is None and ra["word"] == "GAIN"
        assert combine_values(allwin, reps=200, rng=random.Random(9))[1] is None        # 境界では引き直しの列を返さない
        # 境界をまたいでも語は飛ばない (引き分け 1 つが勝ちに変わって 0.95 に届いても GAIN のまま)
        below = {"1": [1.0] * 179 + [0.5] * 21, "2": [1.0] * 176 + [0.5] * 24}
        above = {"1": [1.0] * 180 + [0.5] * 20, "2": [1.0] * 176 + [0.5] * 24}
        rb, ra2 = (combine_values(x, reps=200, rng=random.Random(9))[0] for x in (below, above))
        assert not rb["boundary"] and ra2["boundary"] and rb["word"] == ra2["word"] == "GAIN", (rb, ra2)
        assert combine_values({"1": [0.0] * 200, "2": [0.0] * 200}, reps=200, rng=random.Random(9))[0]["word"] == "LOSS"
        # 種の向きが分かれたら UNCLEAR (反対側の境界の 2 本の平均だけで GAIN にしない)
        opp = {"1": [1.0] * 200, "2": [1.0] * 2 + [0.0] * 198}
        ro = combine_values(opp, reps=200, rng=random.Random(9))[0]
        assert ro["word"] == "UNCLEAR" and ro["unclear_reason"] == ["seeds_disagree"] and ro["seeds_agree"] is False
        both = {"1": [0.2, 1.0] * 100, "2": [0.0, 0.97] * 100}                 # 幅も 0 をまたぎ, 向きも分かれる: 両方の理由
        rb2 = combine_values(both, reps=200, rng=random.Random(9))[0]
        assert rb2["word"] == "UNCLEAR" and rb2["unclear_reason"] == ["width", "seeds_disagree"], rb2
        rg = combine_values(strong, reps=200, rng=random.Random(9))[0]
        assert rg["word"] == "GAIN" and rg["unclear_reason"] == [] and rg["seeds_agree"] is True
        assert combine_values({"1": [0.8] * 200, "2": [0.45] * 200}, reps=200, rng=random.Random(9))[0]["word"] == "UNCLEAR"
        mixed = {"1": [1.0] * 200, "2": [0.5] * 200}
        rm = combine_values(mixed, reps=200, rng=random.Random(9))[0]
        assert rm["boundary"] and rm["d"] is None
        assert not combine_values({"1": [0.9] * 200, "2": [0.6] * 200}, reps=200, rng=random.Random(9))[0]["boundary"]
        (Path(t) / "combined_HS.json").write_text(json.dumps({"boundary": True, "shape": "H", "tc": "S", "boot": [0.0] * REPS}))
        (Path(t) / "combined_HL.json").write_text(json.dumps({"d": 1, "shape": "H", "tc": "L", "boot": [0.0] * REPS}))
        try:
            depth(t, "H")
            raise AssertionError("境界のまとめから深さは出さない")
        except SystemExit:
            pass
        # 局の記録の sha256 (判定の前に点検の値と照らす): 1 局でも中身が変われば変わる
        gd = Path(t) / "G" / "games"
        gd.mkdir(parents=True)
        (gd / "p00000g0.json").write_text('{"a": 1}')
        h0 = games_sha(gd.parent)
        (gd / "p00000g0.json").write_text('{"a": 2}')
        assert games_sha(gd.parent) != h0
        # 欠けた局の置き場 (予定の局がそろわない) は読まない
        sd = Path(t) / "W1S" / "stageA"
        (sd / "games").mkdir(parents=True)
        (sd / "verdict.json").write_text("{}")
        (sd / "run.json").write_text(json.dumps({"args": {"pairs": 1, "stage": "A", "arm_id": "W1S"}}))
        (sd / "plan.json").write_text(json.dumps([[{"game_id": "p00000g0"}, {"game_id": "p00000g1"}]]))
        (sd / "games" / "p00000g0.json").write_text(json.dumps({"game_id": "p00000g0", "pair": 0}))
        try:
            seed_scores(sd)
            raise AssertionError("欠けた局の置き場は読まない")
        except SystemExit:
            pass
    # Task 313 §3.2: 1 本の腕, σ = 0 の語
    cg = clock_values([0.75] * 200 + [0.25] * 100, [0.75] * 200 + [0.25] * 100, reps=500)
    assert cg["word"] == "CLOCK_GAIN" and cg["reading"] == "STRENGTH" and cg["sigma_train"] == 0.0
    assert cg["with_training_noise"]["sigma"] == 17.9 and cg["ci95_total"][0] > 0
    cl = clock_values([0.25] * 200 + [0.75] * 100, [0.25] * 200 + [0.75] * 100, reps=500)
    assert cl["word"] == "CLOCK_LOSS" and cl["reading"] == "STRENGTH"
    cu = clock_values([0.5] * 400, [0.5] * 400, reps=500)
    assert cu["word"] == "CLOCK_UNCLEAR" and cu["reading"] is None
    cm = clock_values([0.25] * 200 + [0.75] * 100, [0.5] * 300, reps=500)      # 時間切れを除くと負けが消える
    assert cm["word"] == "CLOCK_LOSS" and cm["reading"] == "MAYBE_TIMEOUT" and cm["without_timeout_pairs"]["word"] == "CLOCK_UNCLEAR"
    # σ = 0 の幅は 1.96 SE_g ちょうど (σ 12.7 を入れた元の式より狭い)
    r0 = combine_values({"1": [0.75] * 200 + [0.25] * 100}, random.Random(1), 500, sigma=0.0)[0]
    assert abs((r0["ci95_total"][1] - r0["ci95_total"][0]) - 2 * 1.96 * r0["se_games"]) < 0.05
    c0 = clock_values([0.25] * 400, [], reps=200)                              # 全部の組に時間切れ (k1 高): 語は出る
    assert c0["word"] == "CLOCK_LOSS" and c0["reading"] == "MAYBE_TIMEOUT" and c0["without_timeout_pairs"]["pairs"] == {"1": 0}
    assert clock_values([0.5] * 400, [], reps=200)["reading"] is None
    assert "seeds_disagree" not in clock_values([0.5] * 400, [0.5] * 400, reps=200)["unclear_reason"]   # k1 低
    assert "seeds_agree" not in clock_values([0.5] * 400, [0.5] * 400, reps=200)                         # k2 低
    cb = clock_values([1.0] * 300, [1.0] * 300, reps=200)                     # 境界: 大きさは出さない, 語はいつもの式
    assert cb["boundary"] and cb["d"] is None and cb["word"] == "CLOCK_GAIN"
    # Task 317: 語の順と線 (§3.1)
    assert mt_word(0.1, 50) == "MT_GAIN" and mt_word(-30, -0.1) == "MT_LOSS" and mt_word(-19.9, 25) == "MT_NOT_WORSE"
    assert mt_word(-19.996, 25) == "MT_NOT_WORSE" and round(-19.996, 2) == -20.0 and mt_word(0.004, 30) == "MT_GAIN"   # 丸める前の端で
    tight = [0.375] * 4000                                 # 幅の狭い負け (−約 89, SE 0): MT_LOSS で下の端 > −20 にはならない
    assert mt_values(tight, tight, reps=200)["loss_within_margin"] is False
    near = [0.49] * 3000 + [0.48] * 1000                  # 約 −9.6, 幅 0 に近い: MT_LOSS かつ下の端 > −20 → loss_within_margin
    mlw = mt_values(near, near, reps=200)
    assert mlw["word"] == "MT_LOSS" and mlw["loss_within_margin"] is True and mlw["ci95_raw"][0] > -20, mlw
    assert mt_word(-20.0, 25) == "MT_UNCLEAR" and mt_word(-25, 10) == "MT_UNCLEAR" and mt_word(-15, -1) == "MT_LOSS"
    assert NI_MARGIN == 20.0
    even = [0.5] * 200 + [0.0, 1.0] * 100                    # 差 0, 400 組, 組の得点の SD 約 0.35: 幅の下の端は約 −24 → UNCLEAR
    mu = mt_values(even, even, reps=2000)
    assert mu["word"] == "MT_UNCLEAR" and mu["reading"] is None and abs(mu["d"]) < 1 and mu["ci95_total"][0] < -20, mu
    up = [0.5] * 150 + [0.0, 1.0] * 100 + [1.0] * 50      # 得点率 0.5625 (約 +44): GAIN
    mg_ = mt_values(up, up, reps=2000)
    assert mg_["word"] == "MT_GAIN" and mg_["reading"] == "STRENGTH" and mg_["sigma_train"] == 0.0, mg_
    nw = [0.5] * 186 + [0.0, 1.0] * 100 + [1.0] * 14      # 得点率 0.5175 (約 +12): 幅は 0 をまたぎ, 下の端は −20 より上
    mn = mt_values(nw, nw, reps=2000)
    assert mn["word"] == "MT_NOT_WORSE" and mn["reading"] == "STRENGTH" and -20 < mn["ci95_total"][0] <= 0, mn
    mnt = mt_values(nw, even, reps=2000)                  # 時間切れの組を除くと UNCLEAR → MAYBE_TIMEOUT
    assert mnt["word"] == "MT_NOT_WORSE" and mnt["reading"] == "MAYBE_TIMEOUT" and mnt["without_timeout_pairs"]["word"] == "MT_UNCLEAR"
    dn = [1.0 - x for x in up]
    ml = mt_values(dn, dn, reps=2000)
    assert ml["word"] == "MT_LOSS" and ml["loss_within_margin"] is False
    assert mt_values(dn, [], reps=500)["reading"] == "MAYBE_TIMEOUT" and mt_values(even, [], reps=500)["reading"] is None
    mb = mt_values([1.0] * 400, [1.0] * 400, reps=500)    # 境界: 大きさは出さない, 語は同じ式
    assert mb["boundary"] and mb["d"] is None and mb["word"] == "MT_GAIN" and mb["ci95_raw"] is None and mb["ci95_total"] is None
    assert mt_values([0.0] * 400, [0.0] * 400, reps=500)["word"] == "MT_LOSS"
    # mt の記述 (§3.4): 盤ごとの d, 先後ごとの得点, nps の中央値。境界では大きさを出さない
    drows = []
    for i in range(40):
        for g in (0, 1):
            drows.append({"pair": i, "g": g, "result": "x", "arm_score": [1.0, 0.5][(i + g) % 2], "reason": "resign", "arm_black": g == 0,
                          "slot": [M.SLOTS10[i % 2][0]] * 2, "opening": f"o{i}", "started": f"20261206-18{i:02d}{g}0", "pin": None, "pin_want": [None, None],
                          "nps": [[5_000_000] * 3, [3_000_000] * 3]})
    dd = mt_desc(drows, False)
    assert dd["arm_score_by_color"] == {"black": {"games": 40, "score": 0.75}, "white": {"games": 40, "score": 0.75}}, dd
    assert dd[f"board_{M.SLOTS10[0][0]}"]["pairs"] == 20 and dd[f"board_{M.SLOTS10[0][0]}"]["d"] is not None and dd["hour_clusters"]
    dbad = [dict(r) for r in drows]
    dbad[0]["result"] = "INVALID"                         # 使えない局: その組 (組 0) の 2 局とも先後の得点から外れる
    assert mt_desc(dbad, False)["arm_score_by_color"]["black"]["games"] == 39 and mt_desc(dbad, False)["arm_score_by_color"]["white"]["games"] == 39
    db = mt_desc(drows, True)
    assert db["arm_score_by_color"] is None and db[f"board_{M.SLOTS10[0][0]}"]["d"] is None and db["hour_clusters"] is None
    assert set(dd["nps_median"]) == {f"{e}@{b[0]}" for e in ("f_hp512", "f_sf1536") for b in M.SLOTS10} | {f"ratio@{b[0]}" for b in M.SLOTS10}
    # 1 時間ごとの束 (記述): 束の数と幅
    hrows = []
    for i in range(40):
        for g in (0, 1):
            hrows.append({"pair": i, "g": g, "result": "draw", "arm_score": [0.5, 1.0, 0.0][i % 3], "reason": "resign",
                          "started": f"20261206-{18 + i // 10:02d}{i % 60:02d}00", "pin": None, "pin_want": [None, None]})
    hc = hour_clusters(hrows)
    assert len(hc) == 40 and {k for _, k in hc} == {"20261206-18", "20261206-19", "20261206-20", "20261206-21"}
    cc = cluster_ci(hc, random.Random(1), 500)
    assert cc["clusters"] == 4 and cc["ci95"][0] <= cc["ci95"][1]
    print("t317_combine selftest OK")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["mt", "clock", "combine", "depth", "games-sha", "selftest"])
    ap.add_argument("root", nargs="?")
    ap.add_argument("shape", nargs="?", choices=["W", "H", "X"])
    ap.add_argument("tc", nargs="?", choices=["S", "L"])
    ap.add_argument("--sha-s", help="depth: S のまとめのファイルの sha256 (コミットした値)")
    ap.add_argument("--sha-l", help="depth: L のまとめのファイルの sha256 (コミットした値)")
    ap.add_argument("--dir", help="games-sha: 腕の stageA の置き場")
    ap.add_argument("--games-sha", nargs="+", help="combine: 種 1・種 2 の腕の局の記録の sha256 (2 つ)。clock: 腕 C の 1 つ")
    a = ap.parse_args()
    if a.cmd == "games-sha":
        print(games_sha(a.dir))
        return 0
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "mt":
        if not a.root or not a.games_sha or len(a.games_sha) != 1:
            ap.error("mt には <置き場> と --games-sha <点検でコミットした局の記録の sha256> が要る")
        print(mt(a.root, a.games_sha[0]), end="")
        return 0
    if a.cmd == "clock":
        if not a.root or not a.games_sha or len(a.games_sha) != 1:
            ap.error("clock には <置き場> と --games-sha <点検でコミットした局の記録の sha256> が要る")
        print(clock(a.root, a.games_sha[0]), end="")
        return 0
    if not a.root or not a.shape:
        ap.error("置き場と形が要る")
    if a.cmd == "combine":
        if not a.tc:
            ap.error("時計 (S か L) が要る")
        if not a.games_sha or len(a.games_sha) != 2:
            ap.error("combine には --games-sha <種 1 の sha256> <種 2 の sha256> (点検でコミットした値) が要る")
        print(combine(a.root, a.shape, a.tc, {f"{a.shape}1{a.tc}": a.games_sha[0], f"{a.shape}2{a.tc}": a.games_sha[1]}), end="")
    else:
        if not (a.sha_s and a.sha_l):
            ap.error("depth には --sha-s と --sha-l (まとめたあとにコミットした値) が要る")
        print(depth(a.root, a.shape, {"S": a.sha_s, "L": a.sha_l}), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
