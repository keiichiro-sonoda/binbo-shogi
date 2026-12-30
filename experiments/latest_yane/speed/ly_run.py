#!/usr/bin/env python3
"""上流の最新のやねうら王を母艦向けに作ったもの (L, D) と, いまの本番のバイナリ (P) の速さの測りの起動役。
事前登録は PLAN_2026-12-24_latest_speed.md。測り方 (1 回の読み・ほかの仕事の割合・捨てた回の流し直し・手本との照らし) は
experiments/search_change/sc_run.py の関数をそのまま使い, ここには比べる相手・順・段・語だけを書く。

  python3 -B experiments/latest_yane/speed/ly_run.py setup              # バイナリと手本を置き場へ写し, 指紋を照らす (測らない)
  python3 -B experiments/latest_yane/speed/ly_run.py run                # pick → one_p → mt → mt_deep → judge。済んだ段は飛ばす
  python3 -B experiments/latest_yane/speed/ly_run.py restart STAGE      # too_noisy で止まった測りを初めから (測りごとに 1 回だけ)
  python3 -B experiments/latest_yane/speed/ly_run.py pilot              # 短い通し試し (CPU 18〜23 だけ, 別の置き場, 数字は使わない)
  python3 -B experiments/latest_yane/speed/ly_run.py selftest

印: `LY_STAGE_DONE stage=…`, 全部の終わり `LY_RUN_DONE`, 止まったとき `LY_STOP reason=…` (終了コード 3), 最後の行は必ず `LY_EXIT rc=…`。
途中で止まったら同じ命令で続きから。速さの値は judge まで画面にもログにも出さない。
"""
import fcntl
import json
import math
import os
import shutil
import statistics as st
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
WORK = DATA / "work/latest_yane_pcore_20261224"
PILOT = sys.argv[1:] == ["pilot"]
os.environ["SC_REG"] = str(WORK / ("pilot" if PILOT else "run"))       # sc_run の置き場。読み込む前に決める
sys.path.insert(0, str(REPO / "experiments/search_change"))
import sc_run as sc  # noqa: E402
from sc_run import Stop, sha256, stage_file, write_json  # noqa: E402

SCRUN = DATA / "work/search_change_20261223/run"
SOURCES = {  # 名前: (バイナリ, sha256)。流す前に決めたもの
    "P": (DATA / "engines/yaneuraou_binbo/speed-sfnn1536-vnni-pgo", "ed4129bfc9106bbb4733fcba77388decddbaf2ffc117a9eddc7ff4bde4da9919"),
    "A": (SCRUN / "bin/A1", "5cd11b3647634647bd8e6e98301b18e08425236cfdde2b0b8073ca24f62bd903"),
    "L1": (WORK / "bin/L1", "19bfc51aaec76c8a38300e42ee13c6acb16ce8abcfce2d54cd714b0f20a5558b"),
    "L2": (WORK / "bin/L2", "ff56a87f953491cab180a73bdecb7fc7f8d984cced48a44455d65448890e35ec"),
    "L3": (WORK / "bin/L3", "3e2cf0aaa5986290a3fec1aa09078af59ed13b72295efaeedaf4ecd0e305e273"),
    "D1": (WORK / "bin/D1", "fd63455732bc854ee4471266dac6cbeb5a2f50d8fc1e504f7511303b90c192c7"),
    "D2": (WORK / "bin/D2", "4d69507a80a1afb43103c93c260c5ef3c1a3674642b3fbed6222ea6fea4f56aa"),
    "D3": (WORK / "bin/D3", "452929bb374d7e23822b670dbe26b959658db6c3548c0d63dd6566889a927c41"),
}
# 1 スレッドの読みの手本 (38 局面 × 100 万ノード, 256 MB): PGO なしで作った同じ中身のエンジンの記録
REFS = {"P": SCRUN / "speed/same_ref_B.json", "A": SCRUN / "speed/same_ref_A.json",
        "L": WORK / "same/plain/ref-p38.jsonl", "D": WORK / "same/plain/ref-p38.jsonl"}
PICK = (("L1", "D1", "L2", "D2", "L3", "D3"), ("D3", "L3", "D2", "L2", "D1", "L1")) * 2       # 2 回で順の和が全部同じ
MAIN = (("P", "L", "D", "A"), ("L", "A", "P", "D"), ("A", "D", "L", "P"), ("D", "P", "A", "L"))   # どれもどの順番に 1 回ずつ
STAGES = ("pick", "one_p", "mt", "mt_deep", "judge")
SPEED = {k: dict(sc.SPEED[k]) for k in ("one_p", "mt", "mt_deep")}      # CPU・スレッド・置換表・ノード数・回の数は前例と同じ
SPEED["pick"] = dict(sc.SPEED["one_p"], rounds=2)
if PILOT:       # 使ってよい CPU (18〜23) と短い読みに替える。道具の筋道だけを見る
    SPEED["pick"].update(cpu="20", watch="20", helper="22-23", rounds=1)
    SPEED["one_p"].update(cpu="20", watch="20", helper="22-23", rounds=1)
    SPEED["mt"].update(cpu="18-21", watch="18-21", helper="22-23", threads=4, hash=256, nodes=300_000, warm=100_000, rounds=2)
    SPEED["mt_deep"].update(cpu="18-21", watch="18-21", helper="22-23", threads=4, hash=512, nodes=1_000_000, warm=100_000)
LINE = 0.95
MT = ("mt", "mt_deep")


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def order(stage):
    return PICK if stage == "pick" else MAIN


def engines(stage):
    """この段で測るバイナリの sha256。置き場のファイルが, 決めた指紋 (L と D は pick が選んだ版の指紋) と違えば止まる。"""
    want = {b: SOURCES[b][1] for b in SOURCES if b in order(stage)[0]}
    if stage != "pick":
        picked = json.loads(stage_file("pick").read_text())["result"]["picked"]
        if pick(stage_table("pick", engines("pick"))) != picked:       # 続きから流すときも, 選びの記録を毎回照らし直す
            raise Stop("pick_differs")
        want |= {k: SOURCES[picked[k]][1] for k in ("L", "D")}
    for b, h in want.items():
        if sha256(sc.REG / "bin" / b) != h:
            raise Stop(f"engine_sha {b}")
    return want


def stage_table(stage, eng, partial=False):
    """済んだ回の記録を照らし直し, 回ごとの {ビルド: nps} と除いた局面を返す。partial: 途中まで (届かない局面の数だけを見る)。"""
    c, builds = SPEED[stage], order(stage)
    good = sorted((r for r in sc.rounds_done(stage) if r["valid"]), key=lambda r: r["round"])
    if [r["round"] for r in good] != list(range(1, (len(good) if partial else c["rounds"]) + 1)):
        raise Stop(f"judge_rounds {stage}")
    if not good:
        return None
    recs = []
    for r in good:
        if tuple(x["build"] for x in r["runs"]) != builds[(r["round"] - 1) % 4] or not sc.valid_round(r["runs"]):
            raise Stop(f"judge_round {stage} {r['round']}")
        for x in r["runs"]:
            if sha256(sc.REG / "speed" / stage / x["file"]) != x["sha256"]:
                raise Stop(f"judge_sha {x['file']}")
        recs.append({x["build"]: sc.check_probe(sc.REG / "speed" / stage / x["file"], stage, eng[x["build"]]) for x in r["runs"]})
    rows, short = sc.round_nps(recs, c["nodes"])
    return dict(rounds=rows, short_positions=short, discarded=sum(not x["valid"] for x in sc.rounds_done(stage)))


def ratio(table, a, b):
    """a ÷ b。回ごとの比の幾何平均 (どのビルドもどの順番にも同じ数だけ来るので, だんだん遅くなる流れは打ち消し合う) と, 回ごとの比。"""
    r = [x[a] / x[b] for x in table["rounds"]]
    return math.exp(st.mean(map(math.log, r))), r


def pick(table):
    """L の 3 本と D の 3 本から, 2 回の幾何平均が一番速い 1 本ずつ (同じなら番号の小さい方)。"""
    speed = {b: math.exp(st.mean(math.log(x[b]) for x in table["rounds"])) for b in PICK[0]}
    return {k: max((b for b in sorted(speed) if b[0] == k), key=lambda b: speed[b]) for k in ("L", "D")}


def word(tables):
    """語 (24 スレッドの 2 つの測りだけで決まる) と, 次の対局に出す候補。"""
    ok = {k: all(ratio(tables[s], k, "P")[0] >= LINE for s in MT) for k in ("L", "D")}
    w = "PLAIN_OK" if ok["L"] else "PATCH_OK" if ok["D"] else "BOTH_SLOW"
    d_faster = all(x > 1 for s in MT for x in ratio(tables[s], "D", "L")[1])
    return w, {"PLAIN_OK": "D" if ok["D"] and d_faster else "L", "PATCH_OK": "D", "BOTH_SLOW": None}[w]


def stage_judge():
    tables = {s: stage_table(s, engines(s)) for s in ("one_p",) + MT}
    w, cand = word(tables)
    picked = json.loads(stage_file("pick").read_text())["result"]["picked"]
    lines = []
    for s, t in tables.items():
        for a, b in (("L", "P"), ("D", "P"), ("A", "P"), ("D", "L"), ("L", "A"), ("D", "A")):
            g, r = ratio(t, a, b)
            lines.append(f"LY_RATIO stage={s} {a}/{b}={g:.4f} rounds={','.join(f'{x:.4f}' for x in r)}")
        lines.append(f"LY_NPS stage={s} " + " ".join(f"{b}={st.median(x[b] for x in t['rounds']):.0f}" for b in sorted(MAIN[0]))
                     + f" short={len(t['short_positions'])} discarded={t['discarded']}")
    res = dict(word=w, candidate=picked.get(cand), picked=picked, lines=lines, tables=tables)
    write_json(stage_file("judge"), dict(stage="judge", result=res, finished=time.strftime("%F %T")))       # 正本を先に書く
    if PILOT:           # 試しの数字は使わない約束なので, 画面にもログにも出さない
        return log(f"LY_PILOT_JUDGE lines={len(lines)} (値は出さない)")
    for x in lines:
        log(x)
    log(f"LATEST_SPEED_WORD={w} candidate={picked.get(cand)} picked={picked['L']},{picked['D']}")


def stage_pick():
    sc.stage_speed("pick")
    p = pick(stage_table("pick", engines("pick")))
    for k, b in p.items():
        shutil.copyfile(sc.REG / "bin" / b, sc.REG / "bin" / k)
        (sc.REG / "bin" / k).chmod(0o755)
    log("LY_PICKED" + ("" if PILOT else f" {p['L']} {p['D']}"))
    return dict(picked=p)


def tool_sha():
    import hashlib
    h = hashlib.sha256()
    for p in ("experiments/latest_yane/speed/ly_run.py", "experiments/search_change/sc_run.py", "tools/yaneuraou_win/usi_probe.py"):
        h.update((p + sha256(REPO / p)).encode())
    return h.hexdigest()


def setup():
    sc.check_inputs()
    (sc.REG / "bin").mkdir(parents=True, exist_ok=True)
    (sc.REG / "speed").mkdir(exist_ok=True)
    (sc.REG / "logs").mkdir(exist_ok=True)
    for b, (src, h) in SOURCES.items():
        dst = sc.REG / "bin" / b
        if not dst.exists():
            shutil.copyfile(src, dst)
            dst.chmod(0o755)
        if sha256(dst) != h:
            raise Stop(f"engine_sha {b}")
    want = sc.read_positions(sc.speed38())
    for k, f in REFS.items():
        ref = json.loads(f.read_text()) if f.suffix == ".json" else [list(x) for x in sc.same_key(sc.load_probe(f)[1])]
        if [x[0] for x in ref] != want:
            raise Stop(f"ref_positions {k}")
        write_json(sc.REG / "speed" / f"same_ref_{k}.json", ref)
    log(f"LY_SETUP_OK tools={tool_sha()[:16]}")


def configure(stage):
    """sc_run の測りの関数に, この段の相手・順・段の表を渡す。"""
    sc.SPEED, sc.ORDER, sc.BUILDS = SPEED, order(stage), order(stage)[0]
    sc.engines, sc.stage_table = lambda: engines(stage), stage_table


def run():
    if not (sc.REG / "bin/P").exists():
        raise Stop("run_setup_first")
    sc.check_inputs()
    ts, f = tool_sha(), sc.REG / "run_config.json"
    if f.exists() and json.loads(f.read_text())["tool_sha"] != ts:
        raise Stop("tools_changed_since_first_start")
    if not f.exists():
        write_json(f, dict(tool_sha=ts, first_start=time.strftime("%F %T")))
    log(f"LY_START tools={ts[:16]}")
    for s in STAGES:
        os.sched_setaffinity(0, range(18, 24) if PILOT else range(4, 28))
        if stage_file(s).exists():
            log(f"LY_STAGE_SKIP stage={s} (done)")
            continue
        configure(s)
        log(f"LY_STAGE_START stage={s} load={os.getloadavg()[0]:.2f}")
        if s == "judge":
            stage_judge()
        else:
            res = stage_pick() if s == "pick" else sc.stage_speed(s)
            write_json(stage_file(s), dict(stage=s, result=res, finished=time.strftime("%F %T")))
        log(f"LY_STAGE_DONE stage={s}")
    log("LY_RUN_DONE")


def selftest():
    # 順: MAIN はどのビルドもどの順番に 1 回。PICK は 2 回で順の和が同じ
    for k in range(4):
        assert {row[k] for row in MAIN} == set("PLDA")
    for b in PICK[0]:
        assert PICK[0].index(b) + PICK[1].index(b) == 5
    assert SPEED["pick"]["rounds"] == 2 and SPEED["mt"]["rounds"] == 4 and SPEED["mt_deep"]["rounds"] == 1
    # 比: 直線の流れが打ち消し合う
    base = dict(P=100.0, L=95.0, D=99.0, A=112.0)
    drift = dict(rounds=[{b: base[b] * 0.99 ** row.index(b) for b in row} for row in MAIN])
    assert abs(ratio(drift, "L", "P")[0] - 0.95) < 1e-12
    # 選び
    t = dict(rounds=[dict(L1=1, L2=3, L3=2, D1=5, D2=5, D3=4), dict(L1=1, L2=3, L3=2, D1=5, D2=5, D3=4)])
    assert pick(t) == dict(L="L2", D="D1")
    # 語
    def w(l1, d1, l2=None, d2=None, last=None):
        mt = [dict(P=1.0, L=l1, D=d1) for _ in range(4)]
        if last is not None:
            mt[3]["D"] = last
        return word(dict(mt=dict(rounds=mt), mt_deep=dict(rounds=[dict(P=1.0, L=l2 or l1, D=d2 or d1)])))
    assert w(0.95, 0.99) == ("PLAIN_OK", "D") and w(0.95, 0.95) == ("PLAIN_OK", "L")
    assert w(0.96, 0.99, last=0.959) == ("PLAIN_OK", "L")                       # 1 回でも L 以下なら L
    assert w(0.96, 0.99, 0.96, 0.955) == ("PLAIN_OK", "L")
    assert w(0.9499, 0.96) == ("PATCH_OK", "D") and w(0.99, 0.99, 0.94, 0.96) == ("PATCH_OK", "D")
    assert w(0.94, 0.9499) == ("BOTH_SLOW", None) and w(0.94, 0.99, 0.94, 0.94) == ("BOTH_SLOW", None)
    # 記録 → 表 → 語 (小さな作り物の記録で, 段の切り替えと照らしを通す)
    import tempfile
    keep, keep38 = sc.REG, sc.speed38
    with tempfile.TemporaryDirectory() as d:
        try:
            sc.REG = Path(d)
            (sc.REG / "bin").mkdir()
            (sc.REG / "pos.sfen").write_text("sfen a\nsfen b\n")
            sc.speed38 = lambda: sc.REG / "pos.sfen"
            nn = sc.SHA[sc.EV / "nn.bin"]
            sha = {}
            for b in PICK[0] + ("P", "A"):
                (sc.REG / "bin" / b).write_text(b)
                sha[b] = sha256(sc.REG / "bin" / b)
            global SOURCES
            keepS, SOURCES = SOURCES, {b: (None, h) for b, h in sha.items()}

            def fake(stage, speed):
                configure(stage)
                c, eng = SPEED[stage], engines(stage)
                p = sc.REG / "speed" / stage
                p.mkdir(parents=True)
                with open(p / "rounds.jsonl", "w") as f:
                    for r in range(1, c["rounds"] + 1):
                        runs = []
                        for b in order(stage)[(r - 1) % 4]:
                            head = dict(kind="header", engine_sha256=eng[b], nn_sha256=nn, nodes=c["nodes"], cpu=c["cpu"],
                                        options=dict(Threads=str(c["threads"]), USI_Hash=str(c["hash"])))
                            pos = [dict(kind="pos", position=q, nodes=c["nodes"], time_ms=c["nodes"] / speed[b]) for q in ("sfen a", "sfen b")]
                            g = p / f"r{r}-{b}.jsonl"
                            g.write_text("\n".join(map(json.dumps, [head, *pos, dict(kind="footer", engine_rc=0)])))
                            runs.append(dict(build=b, file=g.name, sha256=sha256(g), foreign=0.0, around=0.0))
                        f.write(json.dumps(dict(round=r, tries=1, valid=True, runs=runs)) + "\n")
            fake("pick", dict(L1=90, L2=91, L3=92, D1=97, D2=99, D3=98))
            p = pick(stage_table("pick", engines("pick")))
            assert p == dict(L="L3", D="D2")
            write_json(stage_file("pick"), dict(result=dict(picked=p)))
            for k, b in p.items():
                (sc.REG / "bin" / k).write_text(b)
            for s in ("one_p",) + MT:
                fake(s, dict(P=100, L=92, D=99, A=110))
            assert sc.engines()["L"] == sha["L3"]
            assert word({s: stage_table(s, engines(s)) for s in MT}) == ("PATCH_OK", "D")
            (sc.REG / "bin/L").write_text("L1")          # 選んだ版と違うバイナリなら止まる
            try:
                engines("mt")
                raise AssertionError("no stop")
            except Stop as e:
                assert "engine_sha" in str(e)
            for broken in ("picked", "record"):          # 選びの保存と記録が食い違うか, 選びの記録が壊れていれば止まる
                if broken == "picked":
                    write_json(stage_file("pick"), dict(result=dict(picked=dict(p, L="L1"))))
                else:
                    write_json(stage_file("pick"), dict(result=dict(picked=p)))
                    (sc.REG / "speed/pick/r2-D2.jsonl").write_text("x")
                try:
                    engines("mt")
                    raise AssertionError("no stop")
                except Stop as e:
                    assert ("pick_differs" if broken == "picked" else "judge_sha") in str(e)
        finally:
            sc.REG, sc.speed38, SOURCES = keep, keep38, keepS
    print("LY_SELFTEST_OK")


def main():
    a = sys.argv[1:]
    if a == ["selftest"]:
        return selftest()
    rc = 1
    try:
        sc.REG.mkdir(parents=True, exist_ok=True)
        lock = open(sc.REG / "lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Stop("already_running")
        if a == ["setup"]:
            setup()
        elif a == ["run"]:
            run()
        elif a == ["pilot"]:
            setup()
            run()
        elif a[:1] == ["restart"] and len(a) == 2 and a[1] in SPEED:
            configure(a[1])
            sc.restart(a[1])
        else:
            raise Stop("usage")
        rc = 0
    except Stop as e:
        log(f"LY_STOP reason={e}")
        rc = 3
    finally:
        log(f"LY_EXIT rc={rc}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
