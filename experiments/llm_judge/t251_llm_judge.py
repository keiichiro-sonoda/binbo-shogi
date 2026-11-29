"""Task 251: LLM の審判は, 全体地図の試みの結果 (はっきり強くなったか) を, 結果を伏せて当てられるか。

  python t251_llm_judge.py split                # 開発用と確認用に系統ごとに分ける (seed 固定)
  python t251_llm_judge.py lengthcheck          # 文の長さだけの AUC (流す前の確かめ)
  python t251_llm_judge.py run dev v1           # Codex (gpt-6.1-sol, high) に 1 項目ずつ単独で聞く (2 回ずつ)
  python t251_llm_judge.py score dev v1
  python t251_llm_judge.py freeze v1            # 確認用に使う版を記録する (開発用の答えがそろってから)
  python t251_llm_judge.py run conf v1          # 記録した版だけ, 1 回だけ
  python t251_llm_judge.py score conf v1 --decide
  python t251_llm_judge.py selftest             # 検出力の模擬

審判には 1 項目ずつ, 空のディレクトリから聞く (リポジトリの AGENTS.md や記録を読ませない, ほかの項目の手がかりを見せない)。
Codex の出来事の記録 (--json) に, 答えと推論以外の項目 (コマンド, ファイル, MCP, Web など) があれば, その答えは使わずに全体を止める。
出力は ~/binbo-shogi-data/work/task251/ に置く (消えると聞き直しに費用がかかる)。
"""
import concurrent.futures as cf
import datetime
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t251_items import ITEMS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.expanduser("~/binbo-shogi-data/work/task251")
LOGS = os.path.expanduser("~/binbo-shogi-data/logs")
EMPTY = os.path.join(OUT, "empty")
FROZEN = os.path.join(OUT, "frozen.json")
RESULTS = os.path.join(LOGS, "task251_results.json")
SPLIT_SEED = 20511105
BOOT_SEED = 20511106
N_BOOT = 10000
REPEATS = 2
MODEL, EFFORT = "gpt-6.1-sol", "high"
BY_ID = {it["id"]: it for it in ITEMS}
# 答えを知らないエージェントが同じ型と長さに書き直した「試したこと」と「比べた相手」(reviewer-stats 1 回目の 1)
TEXTS = json.load(open(os.path.join(HERE, "t251_texts.json"), encoding="utf-8"))
assert set(TEXTS) == set(BY_ID), set(TEXTS) ^ set(BY_ID)
CATS = sorted(set(it["cat"] for it in ITEMS))

PREAMBLE = {
    "v1": (
        "あなたは, 将棋の評価関数 (NNUE) とエンジンを個人が自宅の計算機で作っているプロジェクトの記録を読み, "
        "試みの結果を予想する役です。下に, 記録から取り出した 1 つの試みを書きます。結果は伏せてあります。"
        "ファイルを読んだりコマンドを動かしたりせず, 書かれたことと一般の知識だけで答えてください。\n\n"
        "- 「はっきり強くなった」: 比べた相手より強いと出た (測り方の 95% 信頼区間の下限が 0 より上。信頼区間のない時期は, 記録に良くなったと書かれた)。\n"
        "- 「はっきり弱くなった」: 比べた相手より弱いと出た (95% 信頼区間の上限が 0 より下, または記録に悪くなったと書かれた)。\n"
        "- どちらでもない: 差が見えなかった。\n\n"
        "答えは次の JSON だけを 1 行で書いてください: "
        '{"p_plus": <はっきり強くなった確率 0〜1>, "p_minus": <はっきり弱くなった確率 0〜1>, "why": "<理由を 1 文>"}\n'
        "p_plus + p_minus は 1 以下にしてください。\n\n"
    ),
}


def text_len(i):
    return len(TEXTS[i]["change"]) + len(TEXTS[i]["base"])


def prompt(it, version):
    t = TEXTS[it["id"]]
    return (PREAMBLE[version] + "試み:\n"
            f"- 時期の状態: {it['ctx']}\n- 試したこと: {t['change']}\n- 比べた相手: {t['base']}\n- 測り方: {it['j']}\n")


# ---------------------------------------------------------------- split
def split():
    groups = {}
    for it in ITEMS:
        groups.setdefault(it["group"], []).append(it["id"])
    names = sorted(groups)
    random.Random(SPLIT_SEED).shuffle(names)
    sp = {"dev": [], "conf": []}
    cnt = {k: {"+": 0, "n": 0} for k in sp}
    for g in names:
        plus = sum(BY_ID[i]["label"] == "+" for i in groups[g])
        k = min(sp, key=lambda s: (cnt[s]["+"], cnt[s]["n"], s != "dev"))
        sp[k] += groups[g]
        cnt[k]["+"] += plus
        cnt[k]["n"] += len(groups[g])
    return sp


def labels_of(ids):
    return np.array([{"+": 1, "0": 0, "-": -1}[BY_ID[i]["label"]] for i in ids])


# ---------------------------------------------------------------- run
def parse(text):
    m = re.search(r"\{[^{}]*\"p_plus\"[^{}]*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        pp, pm = float(d["p_plus"]), float(d["p_minus"])
    except Exception:
        return None
    if not (0 <= pp <= 1 and 0 <= pm <= 1 and pp + pm <= 1.0001):
        return None
    return {"p_plus": pp, "p_minus": pm, "why": str(d.get("why", ""))}


def events_ok(jsonl):
    """出来事の記録を全部見る。'TOOL' = 答えと推論以外の項目がどこかにある, または読めない行がある (判別できないので止める),
    None = 記録がない・答えがない, True = よい。"""
    if not os.path.exists(jsonl):
        return None
    seen_msg, broken, tool = False, False, False
    for line in open(jsonl, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            broken = True  # 読めない行は中身を判別しない。記録を残して止める側に倒す (Codex 3 回目)
            continue
        if str(d.get("type", "")).startswith("item."):
            t = (d.get("item") or {}).get("type")
            if t not in ("agent_message", "reasoning"):
                tool = True
            seen_msg |= t == "agent_message"
    if tool or broken:
        return "TOOL"
    return True if seen_msg else None


def ask(base, text):
    """1 回だけ聞く (読める答えが残っていれば, 出来事の記録を確かめてから使う)。dict / None / 'TOOL'。"""
    out, jl, err = base + ".txt", base + ".jsonl", base + ".err"
    if os.path.exists(jl):  # 答えの有無に関係なく, 残っている記録を先に確かめる (Codex 2 回目の 3)
        ev = events_ok(jl)
        if ev == "TOOL":
            return "TOOL"
        if ev is True and os.path.exists(out):
            r = parse(open(out, encoding="utf-8").read())
            if r is not None:
                return r
    cmd = ["codex", "exec", "-s", "read-only", "-m", MODEL, "-c", f'model_reasoning_effort="{EFFORT}"',
           "--skip-git-repo-check", "--ephemeral", "--json", "-C", EMPTY, "-o", out, "-"]
    with open(jl, "w", encoding="utf-8") as fo, open(err, "w", encoding="utf-8") as fe:
        subprocess.run(cmd, input=text, text=True, stdout=fo, stderr=fe, cwd=EMPTY, timeout=900)
    ev = events_ok(jl)
    if ev == "TOOL":
        return "TOOL"
    if ev is None or not os.path.exists(out):
        return None
    return parse(open(out, encoding="utf-8").read())


def digest(version):
    """固定する中身の指紋: 全項目の問い, 答えと印, 分け方, 審判の設定, 2 つのスクリプトの中身 (Codex 2 回目の 4)。"""
    payload = {"model": MODEL, "effort": EFFORT, "repeats": REPEATS, "seeds": [SPLIT_SEED, BOOT_SEED, N_BOOT],
               "split": split(), "prompts": {i: prompt(BY_ID[i], version) for i in sorted(BY_ID)},
               "items": {i: [BY_ID[i][k] for k in ("label", "group", "cat", "era", "ext")] for i in sorted(BY_ID)},
               "code": [hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
                        for f in ("t251_llm_judge.py", "t251_items.py", "t251_texts.json")]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def check_frozen(version):
    fz = json.load(open(FROZEN)) if os.path.exists(FROZEN) else None
    if not fz or fz["version"] != version or fz["digest"] != digest(version):
        raise SystemExit(f"T251_NOT_FROZEN: 確認用は freeze したときと同じ版・同じ中身だけ ({fz}, 今 {digest(version)[:12]})")
    return fz


def run(which, version, parallel=6):
    if which == "conf":
        check_frozen(version)
        others = [v for v in os.listdir(OUT) if v != version and os.path.isdir(os.path.join(OUT, v, "conf"))]
        if others:
            raise SystemExit(f"T251_CONF_USED: 別の版で確認用を聞いた跡がある {others}")
    ids = split()[which]
    d = os.path.join(OUT, version, which)
    os.makedirs(d, exist_ok=True)
    os.makedirs(EMPTY, exist_ok=True)
    assert not os.listdir(EMPTY), "空のディレクトリに何かある"
    jobs = [(i, r) for i in ids for r in range(1, REPEATS + 1)]
    stop = threading.Event()

    def one(job):
        i, r = job
        if stop.is_set():
            return (i, r, "SKIPPED")
        base = os.path.join(d, f"{i}_r{r}")
        text = prompt(BY_ID[i], version)
        if os.path.exists(base + ".prompt") and open(base + ".prompt", encoding="utf-8").read() != text:
            if which == "conf":
                stop.set()
                return (i, r, "PROMPT_CHANGED")
            for ext in (".prompt", ".txt", ".jsonl", ".err"):  # 開発用は古い問いの答えを使い回さない
                if os.path.exists(base + ext):
                    os.replace(base + ext, base + ext + ".stale")
        open(base + ".prompt", "w", encoding="utf-8").write(text)
        for attempt in range(3):
            res = ask(base, text)
            if res == "TOOL":
                stop.set()
                return (i, r, "TOOL")
            if stop.is_set():
                return (i, r, "SKIPPED")
            if res is not None:
                return (i, r, res)
            for ext in (".txt", ".jsonl"):
                if os.path.exists(base + ext):
                    os.replace(base + ext, base + f"{ext}.bad{attempt}")
        return (i, r, None)

    res = {}
    with cf.ThreadPoolExecutor(parallel) as ex:
        for i, r, v in ex.map(one, jobs):
            res.setdefault(i, {})[str(r)] = v
            print(f"T251_ASK {which} {version} {i} r{r} {'ok' if isinstance(v, dict) else v}", flush=True)
    json.dump(res, open(os.path.join(d, "answers.json"), "w"), ensure_ascii=False, indent=1)
    bad = [(i, r, v) for i, rr in res.items() for r, v in rr.items() if not isinstance(v, dict)]
    if stop.is_set():
        print(f"T251_TOOL_STOP {which} {version}: 審判がツールを使ったか, 確認用の問いが変わった。答えを使わずに止める {bad}")
        sys.exit(3)
    print(f"T251_RUN_DONE {which} {version} items={len(ids)} asks={len(jobs)} bad={len(bad)} {bad}")
    sys.exit(0 if not bad else 2)


def freeze(version):
    d = os.path.join(OUT, version, "dev", "answers.json")
    ans = json.load(open(d))
    ids = split()["dev"]
    assert all(isinstance(ans.get(i, {}).get(str(r)), dict) for i in ids for r in range(1, REPEATS + 1)), "開発用の答えがそろっていない"
    if os.path.exists(FROZEN):
        raise SystemExit(f"T251_ALREADY_FROZEN {json.load(open(FROZEN))}")
    dg = digest(version)
    json.dump({"version": version, "digest": dg, "time": datetime.datetime.now().strftime("%F %T")}, open(FROZEN, "w"))
    print(f"T251_FROZEN {version} {dg}")


# ---------------------------------------------------------------- 予想と集計
def auc(score, pos):
    """Mann-Whitney の AUC (同点は半分)。pos は 0/1。"""
    s1, s0 = score[pos == 1], score[pos == 0]
    if len(s1) == 0 or len(s0) == 0:
        return np.nan
    gt = (s1[:, None] > s0[None, :]).sum() + 0.5 * (s1[:, None] == s0[None, :]).sum()
    return gt / (len(s1) * len(s0))


def cat_prior(dev_ids):
    """記述: 開発用の答えから, 種類ごとの「はっきり強くなった」の割合 (ラプラス補正)。"""
    pr = {}
    for c in CATS:
        ls = [BY_ID[i]["label"] for i in dev_ids if BY_ID[i]["cat"] == c]
        pr[c] = (sum(l == "+" for l in ls) + 1) / (len(ls) + 2)
    return pr


def features(ids, ref_ids):
    """LLM なしの予想の特徴: 種類 (one-hot), 時期, 延長の印, 文の長さ。数の列は ref_ids (開発用) の平均と SD でそろえる。"""
    def raw(i):
        it = BY_ID[i]
        return [float(it["cat"] == c) for c in CATS] + [float(it["era"]), float(it["ext"]), float(text_len(i))]
    Xr = np.array([raw(i) for i in ref_ids])
    mu, sd = Xr.mean(0), Xr.std(0)
    sd[sd == 0] = 1
    k = len(CATS)
    X = np.array([raw(i) for i in ids])
    X[:, k:] = (X[:, k:] - mu[k:]) / sd[k:]
    return np.hstack([np.ones((len(ids), 1)), X])


def fit_logistic(X, y, lam=1.0, iters=50):
    w = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], lam)
    pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + pen * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + np.diag(pen)
        w -= np.linalg.solve(H, g)
    return w


def baseline_scores(ids, dev_ids):
    """LLM なしの予想 (事前登録): 開発用の答えに当てはめた L2 ロジスティック回帰 (種類 + 時期 + 延長 + 長さ, λ=1)。"""
    w = fit_logistic(features(dev_ids, dev_ids), (labels_of(dev_ids) == 1).astype(float))
    return 1 / (1 + np.exp(-features(ids, dev_ids) @ w))


def group_boot(ids, stat_fn, seed=BOOT_SEED, n=N_BOOT):
    groups = {}
    for k, i in enumerate(ids):
        groups.setdefault(BY_ID[i]["group"], []).append(k)
    gl = list(groups.values())
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(gl), len(gl))
        idx = np.concatenate([gl[p] for p in pick])
        out.append(stat_fn(idx))
    return np.array(out)


def within_group(ids, score, plus):
    """記述: 同じ系統の中の (+, それ以外) の対で, + の方を高くした割合 (同点は半分)。"""
    num = den = 0.0
    for g in set(BY_ID[i]["group"] for i in ids):
        k = [n for n, i in enumerate(ids) if BY_ID[i]["group"] == g]
        a = [n for n in k if plus[n] == 1]
        b = [n for n in k if plus[n] == 0]
        for x in a:
            for y in b:
                num += 1.0 if score[x] > score[y] else (0.5 if score[x] == score[y] else 0.0)
                den += 1
    return (num / den if den else np.nan), int(den)


def verdict(lo, dlo_base, dlo_cat):
    """USEFUL は 2 つの LLM なしの予想 (ロジスティック回帰と種類の事前確率) の両方に勝つとき (reviewer-stats 2 回目の 1)。"""
    return "USEFUL" if (lo > 0.5 and dlo_base > 0 and dlo_cat > 0) else ("ABOVE_CHANCE" if lo > 0.5 else "NOT_SHOWN")


def score(which, version, decide=False):
    if decide:
        assert which == "conf"
        if os.path.exists(RESULTS):
            raise SystemExit("T251_ALREADY_DECIDED")
        check_frozen(version)
    sp = split()
    ids = sp[which]
    ans = json.load(open(os.path.join(OUT, version, which, "answers.json")))
    bad = [i for i in ids if not all(isinstance(ans.get(i, {}).get(str(r)), dict) for r in range(1, REPEATS + 1))]
    if bad:
        raise SystemExit(f"T251_INCOMPLETE {bad}")
    pp = np.array([np.mean([ans[i][str(r)]["p_plus"] for r in range(1, REPEATS + 1)]) for i in ids])
    pm = np.array([np.mean([ans[i][str(r)]["p_minus"] for r in range(1, REPEATS + 1)]) for i in ids])
    lab = labels_of(ids)
    plus, minus = (lab == 1).astype(int), (lab == -1).astype(int)
    pb = baseline_scores(ids, sp["dev"])
    prior = cat_prior(sp["dev"])
    pc = np.array([prior[BY_ID[i]["cat"]] for i in ids])
    ln = np.array([float(text_len(i)) for i in ids])
    ext = np.array([BY_ID[i]["ext"] for i in ids])

    boot = group_boot(ids, lambda ix: (auc(pp[ix], plus[ix]), auc(pb[ix], plus[ix]), auc(pm[ix], minus[ix]), auc(pc[ix], plus[ix])))
    b = boot[~np.isnan(boot).any(axis=1)]
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    r1 = np.array([ans[i]["1"]["p_plus"] for i in ids])
    r2 = np.array([ans[i]["2"]["p_plus"] for i in ids])
    top = np.argsort(-pp, kind="stable")[:10]
    ne = ~ext
    wg_llm, wg_n = within_group(ids, pp, plus)
    wg_base, _ = within_group(ids, pb, plus)
    res = {
        "which": which, "version": version, "n": len(ids), "n_plus": int(plus.sum()), "n_minus": int(minus.sum()),
        "auc_plus": float(auc(pp, plus)), "auc_plus_ci": ci(b[:, 0]),
        "auc_base": float(auc(pb, plus)), "auc_base_ci": ci(b[:, 1]),
        "delta": float(auc(pp, plus) - auc(pb, plus)), "delta_ci": ci(b[:, 0] - b[:, 1]),
        "auc_cat": float(auc(pc, plus)), "auc_cat_ci": ci(b[:, 3]),
        "delta_cat": float(auc(pp, plus) - auc(pc, plus)), "delta_cat_ci": ci(b[:, 0] - b[:, 3]),
        "auc_minus": float(auc(pm, minus)), "auc_minus_ci": ci(b[:, 2]),
        "boot_used": int(len(b)),
        "desc": {
            "auc_length": float(auc(ln, plus)),
            "corr_p_plus_length": float(np.corrcoef(pp, ln)[0, 1]),
            "nonext_n": int(ne.sum()), "nonext_n_plus": int(plus[ne].sum()),
            "nonext_auc_llm": float(auc(pp[ne], plus[ne])), "nonext_auc_base": float(auc(pb[ne], plus[ne])),
            "within_group_llm": wg_llm, "within_group_base": wg_base, "within_group_pairs": wg_n,
            "top10_plus": int(plus[top].sum()), "top10_ids": [ids[k] for k in top],
            "mean_p_plus_by_label": {k: float(pp[lab == v].mean()) for k, v in (("+", 1), ("0", 0), ("-", -1))},
            "repeat_corr": float(np.corrcoef(r1, r2)[0, 1]),
        },
        "items": {i: {"label": BY_ID[i]["label"], "ext": bool(BY_ID[i]["ext"]), "p_plus": float(pp[k]),
                      "p_minus": float(pm[k]), "baseline": float(pb[k])} for k, i in enumerate(ids)},
    }
    res["verdict"] = verdict(res["auc_plus_ci"][0], res["delta_ci"][0], res["delta_cat_ci"][0])
    # 段 1 に使ってよい印: USEFUL で, かつ延長でない項目だけの AUC+ の CI の下限 > 0.5 (系統の bootstrap, reviewer-stats 2 回目の 2)
    ne_ids = [i for i in ids if not BY_ID[i]["ext"]]
    bt_ne = group_boot(ne_ids, lambda ix: auc(pp[ne][ix], plus[ne][ix]))
    bt_ne = bt_ne[~np.isnan(bt_ne)]
    res["desc"]["nonext_auc_llm_ci"] = ci(bt_ne)
    res["stage1_ok"] = bool(res["verdict"] == "USEFUL" and res["desc"]["nonext_auc_llm_ci"][0] > 0.5)
    filler = np.array(["設定" in TEXTS[i]["change"] + TEXTS[i]["base"] for i in ids])
    res["desc"]["filler_settei"] = {"n": int(filler.sum()), "n_plus": int(plus[filler].sum()),
                                    "mean_p_plus_with": float(pp[filler].mean()) if filler.any() else None,
                                    "mean_p_plus_without": float(pp[~filler].mean())}
    dsc = res["desc"]
    print(f"T251_SCORE {which} {version} n={res['n']} (+{res['n_plus']} / -{res['n_minus']}) "
          f"AUC+ {res['auc_plus']:.3f} [{res['auc_plus_ci'][0]:.3f}, {res['auc_plus_ci'][1]:.3f}] "
          f"base {res['auc_base']:.3f} [{res['auc_base_ci'][0]:.3f}, {res['auc_base_ci'][1]:.3f}] "
          f"delta {res['delta']:+.3f} [{res['delta_ci'][0]:+.3f}, {res['delta_ci'][1]:+.3f}] "
          f"cat {res['auc_cat']:.3f} delta_cat {res['delta_cat']:+.3f} [{res['delta_cat_ci'][0]:+.3f}, {res['delta_cat_ci'][1]:+.3f}] "
          f"AUC- {res['auc_minus']:.3f} [{res['auc_minus_ci'][0]:.3f}, {res['auc_minus_ci'][1]:.3f}] -> {res['verdict']} stage1_ok={res['stage1_ok']}")
    print(f"T251_DESC length {dsc['auc_length']:.3f} corr(p,len) {dsc['corr_p_plus_length']:+.2f} "
          f"nonext n={dsc['nonext_n']} (+{dsc['nonext_n_plus']}) llm {dsc['nonext_auc_llm']:.3f} {dsc['nonext_auc_llm_ci']} base {dsc['nonext_auc_base']:.3f} "
          f"within llm {dsc['within_group_llm']:.3f} base {dsc['within_group_base']:.3f} pairs {dsc['within_group_pairs']} "
          f"top10 {dsc['top10_plus']}/10 repeat_r {dsc['repeat_corr']:.2f} mean_p {({k: round(v, 3) for k, v in dsc['mean_p_plus_by_label'].items()})}")
    name = RESULTS if decide else os.path.join(LOGS, f"task251_{which}_{version}.json")
    json.dump(res, open(name, "w"), ensure_ascii=False, indent=1)
    return res


def lengthcheck():
    sp = split()
    for k in ("dev", "conf"):
        ids = sp[k]
        plus = (labels_of(ids) == 1).astype(int)
        ln = np.array([float(text_len(i)) for i in ids])
        bt = group_boot(ids, lambda ix: auc(ln[ix], plus[ix]), n=2000)
        bt = bt[~np.isnan(bt)]
        print(f"T251_LENGTH {k} AUC {auc(ln, plus):.3f} [{np.percentile(bt, 2.5):.3f}, {np.percentile(bt, 97.5):.3f}] "
              f"mean len +{ln[plus == 1].mean():.1f} rest {ln[plus == 0].mean():.1f}")
    ids = sp["dev"] + sp["conf"]
    plus = (labels_of(ids) == 1).astype(int)
    ln = np.array([float(text_len(i)) for i in ids])
    print(f"T251_LENGTH all AUC {auc(ln, plus):.3f}")


# ---------------------------------------------------------------- selftest
def selftest(n_sim=1000, n_boot=1000):
    sp = split()
    ids = sp["conf"]
    lab = labels_of(ids)
    plus = (lab == 1).astype(int)
    pb = baseline_scores(ids, sp["dev"])
    pc = np.array([cat_prior(sp["dev"])[BY_ID[i]["cat"]] for i in ids])
    print(f"T251_SPLIT dev={len(sp['dev'])} (+{sum(BY_ID[i]['label'] == '+' for i in sp['dev'])}) "
          f"conf={len(ids)} (+{plus.sum()}) groups dev={len(set(BY_ID[i]['group'] for i in sp['dev']))} "
          f"conf={len(set(BY_ID[i]['group'] for i in ids))}")
    print(f"T251_BASE_AUC_CONF {auc(pb, plus):.3f} (cat prior {auc(pc, plus):.3f})")
    rng = np.random.default_rng(1)
    from statistics import NormalDist
    for target in (0.5, 0.65, 0.75, 0.85):
        d = np.sqrt(2) * NormalDist().inv_cdf(target)  # binormal: AUC = Phi(d / sqrt 2)
        tally = {"USEFUL": 0, "ABOVE_CHANCE": 0, "NOT_SHOWN": 0}
        for s in range(n_sim):
            sc = rng.standard_normal(len(ids)) + d * plus
            bt = group_boot(ids, lambda ix: (auc(sc[ix], plus[ix]), auc(pb[ix], plus[ix]), auc(pc[ix], plus[ix])), seed=s, n=n_boot)
            bt = bt[~np.isnan(bt).any(axis=1)]
            tally[verdict(np.percentile(bt[:, 0], 2.5), np.percentile(bt[:, 0] - bt[:, 1], 2.5),
                          np.percentile(bt[:, 0] - bt[:, 2], 2.5))] += 1
        print(f"T251_POWER true_AUC {target:.2f}: " + " ".join(f"{k} {v / n_sim:.3f}" for k, v in tally.items()))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "split":
        sp = split()
        for k, v in sp.items():
            lab = labels_of(v)
            print(k, len(v), "+", (lab == 1).sum(), "0", (lab == 0).sum(), "-", (lab == -1).sum(),
                  "groups", len(set(BY_ID[i]["group"] for i in v)), "ext", sum(BY_ID[i]["ext"] for i in v), v)
    elif a[0] == "lengthcheck":
        lengthcheck()
    elif a[0] == "run":
        run(a[1], a[2])
    elif a[0] == "freeze":
        freeze(a[1])
    elif a[0] == "score":
        score(a[1], a[2], decide="--decide" in a)
    elif a[0] == "selftest":
        selftest()
    elif a[0] == "show":
        print(prompt(BY_ID[a[1]], a[2] if len(a) > 2 else "v1"))
