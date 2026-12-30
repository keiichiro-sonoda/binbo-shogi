#!/usr/bin/env python3
"""Task 343 (reports/task343_two_settings_same_time.md): 2 つの設定 (BinboLmpB 16/8, FV_SCALE 16/20) を, 1 手の時間をそろえた自己対局で一緒に確かめる。
experiments/lmp_time/lt_match.py (Task 342) の写し。変えた所: 対局が 2 種類 (種の偶奇で決まる), 語と線, 種, mt の腕 = st で選んだ設定。

<段> = st (1 スレッド, 1 手 3 秒, 替える候補を 1 つ選ぶ) か mt (12 スレッド, 1 手 1 秒, 候補が既定より大きく弱くないか。st で候補が出たあとだけ)
  ts_match.py selftest                            計算の自己テスト (エンジンなし, 数秒)
  ts_match.py sim                                 各語の出る率の模擬 (事前登録の表)
  ts_match.py gate <段> <base>                    指紋, 設定のファイル, 固定ノードの 24 局面 × 4 つの設定の読みと試しの 4 組が母艦の照らしの元と同じか
  ts_match.py smoke <段> <base>                   全部の枠で試しの組を 1 つずつ (速さと読みの量だけを出す)
  ts_match.py run <段> <base> <free_by の epoch>  本番。free_by の前に配るのをやめ, 配った組を指し終えて TW_PAUSED で抜ける。続きは新しい free_by で同じ命令
  ts_match.py status <段> <base> | games-sha <段> <base>   進み / 記録の指紋 (勝敗を出さない)
  ts_match.py verdict <段> <base> <sha256>        終わったあとの点検をコミットしてから 1 回だけ

<base> = 置き場: bin/binbo-shogi, bin/lmp-avx2, eval/nn.bin, positions_24.txt, ref/, work/<段>/。標準ライブラリだけ。
1 組 = 同じ出だし (種から決まる 6 手) で先後を入れ替えた 2 局 = 1 プロセス = 1 つの記録。続きからの区切りも組。
途中のログに出すのは, 済んだ組の数・時刻・続けるか止めるかだけ。
"""
import contextlib
import fcntl
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import random
import statistics as st
import subprocess
import sys
import threading
import time

ENGINE_SHA = "cc088e5c094ee5849066e003acaa438403ca22c4d211053dc13f68cd4f5fbd56"
EVAL_SHA = "50052ad30c6c44563ddabbf08abd0c95b192a5c3fff7157743101bf5f690cb30"
HARNESS_SHA = "6891a7e82b89f0401e88bf9e5e05350f08429df4d9cd5d4346f7b428602390ba"
POS24_SHA = "afddc64e5adec68b6004bca717714e015943b1384f1e2fa79ca8b5dc5d9bd041"
DEFAULT, BOTH, LMP, FV = (16, 16), (8, 20), (8, 16), (16, 20)      # (BinboLmpB, FV_SCALE)
MATCHES = ((BOTH, DEFAULT), (LMP, FV))             # st と門: 種が偶数なら対局 1, 奇数なら対局 2 (腕, 相手)
CAND = None                                        # mt の腕 = st の候補 (st の verdict.json から読む)
GATE_NODES, GATE_HASH, GATE_SEED = 400000, 64, 34309100   # 門だけ: 固定ノード (別の機械でも同じ対局になる)
MIN_WINDOW_S = 3600                                # 1 回の起動で配る時間の下限
FINAL_S = 96 * 3600                                # 最初の起動からこの時間が過ぎたら, そこまでの組で最後の回として判定する
MAX_BAD = 5
MAX_SMOKE_SD = 0.42                                # st の試しの 40 組の得点の標準偏差がこれを越えたら始めない
MT_MARGIN, MT_Z = -20.0, 1.645                     # mt: 片側 95% の下の端がこの Elo を越えれば「大きく弱くなっていない」
# BLOCK = 1 つの枠が続けて指す組の数 (st は対局 1 と 2 を 1 組ずつ: 速い枠と遅い枠の割合が 2 つの対局でそろう)。TAIL_S = 配った組が終わるまでの余裕
# (st: 手数の上限まで指した組の読みは 2 × (320 − 6) = 628 回 × 3 秒 = 31 分 24 秒。その 2 組分に, 起動の分)
STAGES = dict(
    st=dict(MS=3000, BLOCK=2, TAIL_S=4200, THREADS=1, HASH=64, SEED0=34300000, SEED_TRIAL=34309000,          # 本番 34300000〜34303599, 試し 34309000〜34309039
            LOOKS=(1200, 2400, 3600), BOUNDS=(4.157, 2.940, 2.40), MIN_PAIRS=2400,      # O'Brien–Fleming 型。差が無いとき候補の語が出る率が, 2 つの対局のばらつきの比がいくつでも, 合わせて 2.5% を越えない高さ
            CPUS=[str(c) for c in (*range(1, 28), *range(29, 42))], MIN_PPH=110, NODES_RANGE=(0.65e6, 1.8e6)),
    mt=dict(MS=1000, BLOCK=1, TAIL_S=2400, THREADS=12, HASH=1024, SEED0=34310000, SEED_TRIAL=34319000,       # 本番 34310000〜34310299, 試し 34319000〜34319003
            LOOKS=(300,), BOUNDS=(MT_Z,), MIN_PAIRS=240,
            CPUS=["1-6,29-34", "7-12,35-40", "15-20,43-48", "21-26,49-54"], MIN_PPH=30, NODES_RANGE=(1.0e6, 2.0e7)))   # Task 335 と同じ 4 盤


def use(stage):
    if stage not in STAGES:
        raise SystemExit(f"TW_STAGE {stage}")
    globals().update(STAGES[stage], STAGE=stage, CAND=None)


def load_candidate(base):
    """mt の腕を st の判定から決める。候補が無ければ断る。"""
    global CAND
    try:
        CAND = {name(v): v for v in (BOTH, LMP, FV)}[json.loads((Path(base) / "work/st/verdict.json").read_text())["word"]]
    except (OSError, ValueError, KeyError):
        raise SystemExit("TW_MT_NOT_ALLOWED st の候補が無い")


def name(v):
    return f"CANDIDATE_{v[0]}_{v[1]}"


def sides(seed, gate=False):
    """この組の (腕, 相手) の設定。"""
    return (CAND, DEFAULT) if STAGE == "mt" and not gate else MATCHES[seed % 2]


use("st")
COLS = 21


def log(*a):
    print(*a, time.strftime("%F %T%z"), flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, d):
    t = Path(f"{p}.tmp")
    t.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    t.replace(p)


def elo(s):
    s = min(max(s, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / s - 1)


# ---------------------------------------------------------------- 1 組
def limit_of(gate):
    """(進行役の印, 値, go の行, 設定 (B, FV) → USI の設定の列)。gate = 固定ノード。"""
    if gate:
        return "nodes", GATE_NODES, f"go nodes {GATE_NODES}", lambda v: [f"USI_Hash={GATE_HASH}", f"BinboLmpB={v[0]}", f"FV_SCALE={v[1]}"]
    return "movetime", MS, f"go btime 0 wtime 0 byoyomi {MS}", lambda v: [f"USI_Hash={HASH}", f"BinboLmpB={v[0]}", f"FV_SCALE={v[1]}", f"Threads={THREADS}"]


def command(base, seed, gate=False):
    b = Path(base)
    kind, value, _go, opts = limit_of(gate)
    arm, other = sides(seed, gate)
    side = lambda x, v: [f"--{x}-bin", str(b / "bin/lmp-avx2"), f"--{x}-eval", str(b / "eval"), *[y for o in opts(v) for y in (f"--{x}-opt", o)],
                         f"--{x}-{kind}", str(value)]
    return [str(b / "bin/binbo-shogi"), "yane-vs-yane-ex", *side("a", arm), *side("b", other), "--seed", str(seed), "--games", "2",
            "--opening-plies", "6", "--max-plies", "320", "--isready-each-game", "1"]


def parse(path, seed, gate=False):
    """1 組の記録。形・設定が登録と違えば ValueError。{score, rows}"""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    _k, _v, go, opts = limit_of(gate)
    ex = lambda v: ",".join(opts(v)).replace("=", ":")
    arm, other = sides(seed, gate)
    for want in (f" seed={seed} max_games=2 opening_plies=6 max_plies=320 isready_each_game=1",
                 f"extra_a=[{ex(arm)}] extra_b=[{ex(other)}] go_a='{go}' go_b='{go}'"):
        if text.count(want) != 1:
            raise ValueError("header")
    rows = [x for x in (ln.split("\t") for ln in lines) if len(x) == COLS and x[0].isdigit()]
    if len(rows) != 2 or lines[-1] != "status=ok" or [r[1] for r in rows] != ["black", "white"] or rows[0][2] != rows[1][2] or rows[0][20] != rows[1][20]:
        raise ValueError("rows")
    pts = {"win": 1.0, "draw": 0.5, "loss": 0.0}
    if any(r[3] not in pts for r in rows):
        raise ValueError("result")
    if any(not math.isfinite(float(r[i])) for r in rows for i in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14)):
        raise ValueError("numbers")
    return dict(score=(pts[rows[0][3]] + pts[rows[1][3]]) / 2, rows=rows)


def same_key(p):
    """時間の列を除いた中身 (同じ組を別の機械で指して照らすため)。"""
    return [[v for i, v in enumerate(r) if i not in (6, 10, 14)] for r in p["rows"]]


def pair_path(d, i):
    return Path(d) / f"p{i:05d}.tsv"


def play(base, d, i, seed, cpu, gate=False):
    """済めば True。2 回だめなら p#####.bad を置いて False。"""
    out = pair_path(d, i)
    for k in (1, 2):
        part = Path(f"{out}.w{os.getpid()}-{k}")          # 起動ごとに別の名前 (道具だけが落ちて残った前の子と同じファイルに書かない)
        with open(part, "w", encoding="utf-8") as fh:
            rc = subprocess.run(["taskset", "-c", str(cpu), "nice", "-n", "10", *command(base, seed, gate)], stdin=subprocess.DEVNULL, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        if rc < 0:                                       # 外から止められた (対局の異常ではない): 使えない組に数えず, 全部止めて続きから
            raise RuntimeError(f"pair {i} killed by signal {-rc}")
        try:
            if rc != 0:
                raise ValueError(f"rc={rc}")
            parse(part, seed, gate)
        except ValueError as e:
            log(f"TW_PAIR_FAILED pair={i} try={k} why={e}")
            part.replace(f"{out}.failed{k}-{time.time_ns()}")
            continue
        part.replace(out)
        settle(out)
        return True
    Path(f"{out}.bad").write_text("")
    settle(out)
    return False


def settle(out):
    """途中の印を, 指し終えた枠の記録 (.slot) に変える。"""
    if Path(f"{out}.part").exists():
        Path(f"{out}.part").replace(f"{out}.slot")


def play_many(base, d, todo, seed0, cpus, may_start, gate=False, block=1):
    """todo の順に配る。may_start(i) が偽になったら配るのをやめる。配った組は最後まで指す。
    block = 2 なら, 番号 2j と 2j+1 の組を同じ枠が続けて指す (先に指すのは, j が偶数なら 2j, 奇数なら 2j+1。続きからでも同じ順)。
    前の起動で配って途中だった組は, 印にある同じ枠が先に指し直す。"""
    q, mutex, count = queue.Queue(), threading.Lock(), [0]
    fresh = {}
    again = {str(c): [] for c in cpus}
    for i in sorted(todo, key=lambda i: (i // block, (i ^ i // block) & 1 if block == 2 else 0)):
        p = Path(f"{pair_path(d, i)}.part")
        c = p.read_text() if p.exists() else ""
        mate = pair_path(d, i ^ 1)
        if block == 2 and not p.exists():                # 2 組の印を書く途中で止まった: 相方の印にある枠で, 同じ順で指す
            c = next((q.read_text() for q in (Path(f"{mate}.part"), Path(f"{mate}.slot")) if q.exists()), "")
        if p.exists() and c not in again:                # 印が壊れている, または済んだ記録の方が壊れていた: 前の枠が分からない
            log(f"TW_SLOT_UNKNOWN pair={i}")
        again[c].append(i) if c in again else fresh.setdefault(i // block, []).append(i)
    for b in fresh.values():
        q.put(b)
    errs = []

    def worker(cpu):
        while not errs:
            with mutex:                                 # 配る順 = 番号の順
                try:
                    todo_now = [again[str(cpu)].pop(0)] if again[str(cpu)] else q.get_nowait()
                except queue.Empty:
                    return
                if not may_start(min(todo_now)):
                    return
                for i in reversed(todo_now):
                    Path(f"{pair_path(d, i)}.part").write_text(str(cpu))   # 配った印と枠 (続きから流すとき, ここまでは必ず, 同じ枠で埋める)
            for i in todo_now:
                if errs:
                    return
                try:
                    play(base, d, i, seed0 + i, cpu, *([True] if gate else []))
                except Exception as e:                   # noqa: BLE001  道具の失敗は全部止める
                    errs.append(repr(e))
                    return
                tick()

    def tick():
        with mutex:
            count[0] += 1
            if count[0] % 50 == 0:
                log(f"TW_PROGRESS pairs_now={count[0]}")
            if len(list(Path(d).glob("*.bad"))) > MAX_BAD:
                errs.append("too many bad pairs")

    ts = [threading.Thread(target=worker, args=(c,)) for c in cpus]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errs:
        log(f"TW_ABORT {errs[0][:200]}")
        raise SystemExit(5)


# ---------------------------------------------------------------- 集めて決める
def index_of(p):
    return int(p.name[1:6])


def prefix(d, limit=10 ** 9):
    """番号が limit より小さい組の (記録のある組, 使えない組)。配った組 (0 から最大の番号まで) が全部どちらかであることを照らす。
    limit は, 後の回の途中で止まったあとの続きで, 前の回だけを見直すため。"""
    ok, bad, part = ({i for i in map(index_of, Path(d).glob(g)) if i < limit} for g in ("p*.tsv", "p*.tsv.bad", "p*.tsv.part"))
    part = part - ok - bad
    if part or ok & bad or ok | bad != set(range(len(ok) + len(bad))):
        raise SystemExit("TW_HOLES 配った組がそろっていない")
    return sorted(ok), sorted(bad)


def uneven_slots(d, limit):
    """枠ごとの, 対局 1 と対局 2 の使える組の数の違いの合計 (止めずに流せば 0。勝敗は見ない)。"""
    n = {}
    for p in Path(d).glob("p*.slot"):
        if index_of(p) < limit and p.with_suffix("").exists():     # 使えない組 (.bad) は数えない
            c = p.read_text()
            n[c] = n.get(c, 0) + (1 if index_of(p) % 2 else -1)
    return sum(map(abs, n.values()))


def look_stat(scores):
    m, s = st.mean(scores), st.stdev(scores)
    se = s / math.sqrt(len(scores))
    return dict(n=len(scores), mean=m, sd=s, se=se, z=(m - 0.5) / se if se > 0 else math.copysign(math.inf, m - 0.5) if m != 0.5 else 0.0, elo=elo(m))


def combine(s1, s2):
    """対局 1 = (8,20) 対 (16,16) と, 対局 2 = (8,16) 対 (16,20) の組の得点から, 既定に対する 3 つの設定の得 (得点率の差 d) と標準誤差。
    標準誤差は, 対局ごとに実際の得点のばらつきと組の数から出し, 2 つの得では √(se1² + se2²) ÷ 2。
    (8,20) は対局 1 だけ。(8,16) は 2 つの和の半分, (16,20) は差の半分 (2 つの設定の効きが足し算のとき, 既定に対する得に等しい)。"""
    over = lambda s: Fraction(sum(round(4 * x) for x in s), 4 * len(s)) - Fraction(1, 2)      # 組の得点は 1/4 刻み。符号で選ぶので, 丸めの無い分数で足し引きする
    return estimates(over(s1), over(s2), look_stat(s1)["se"], look_stat(s2)["se"])


def estimates(d1, d2, se1, se2):
    h = math.hypot(se1, se2) / 2
    est = lambda d, se: dict(d=float(d), se=se, z=float(d) / se if se > 0 else math.copysign(math.inf, d) if d else 0.0, elo=elo(.5 + float(d)))
    return {BOTH: est(d1, se1), LMP: est((d1 + d2) / 2, h), FV: est((d1 - d2) / 2, h)}


def pick(e):
    """点推定の符号で 1 つ選ぶ (足し算のとき, 点推定が一番良い設定)。どちらの得も 0 以下なら None (既定)。"""
    b, f = e[LMP]["d"] > 0, e[FV]["d"] > 0
    return BOTH if b and f else LMP if b else FV if f else None


def word_mt(stat):                                       # 1 回だけ見る。2 つの条件が両方当たれば (標準偏差が 0.151 より小さいとき。実際の約 0.3 では起きない) WEAKER
    lo = elo(stat["mean"] - MT_Z * stat["se"])
    return "WEAKER" if stat["z"] <= -MT_Z else "NOT_MUCH_WEAKER" if lo > MT_MARGIN else "UNCLEAR"


def word_st(e, bound, last):
    """この見る所の語。None なら続ける。"""
    p = pick(e)
    if p and e[p]["z"] >= bound:
        return name(p)
    return "NO_CANDIDATE" if last or p is None else None


def scores_upto(d, ok, n_index):
    """番号が n_index より小さい組の (種, 得点)。"""
    return [(SEED0 + i, parse(pair_path(d, i), SEED0 + i)["score"]) for i in ok if i < n_index]


def split(scores):
    return [s for q, s in scores if q % 2 == 0], [s for q, s in scores if q % 2]


def plan_of(k, n_dispatched):
    """k 番目 (1〜) の見る所: (使う組の番号の上限, 線, 最後か)。配った組が LOOKS[k-1] に届かなければ, 締め切りによる最後の見る所。"""
    if n_dispatched >= LOOKS[k - 1]:
        return LOOKS[k - 1], BOUNDS[k - 1], k == len(LOOKS)
    return n_dispatched, BOUNDS[-1], True


def too_few(k, n_dispatched):
    """締め切りで終わった見る所で, 組が足りないか。"""
    return n_dispatched < LOOKS[k - 1] and n_dispatched < MIN_PAIRS


def check_bad(d):
    if len(list(Path(d).glob("*.bad"))) > MAX_BAD:       # 打ち直しても先へは進まない
        raise SystemExit("TW_TOO_MANY_BAD この回は判定に使わない")


def over_time(d, ok):
    """1 局・片側の 1 手の時間の平均が指定の 1.02 倍を越えた数 (長い停滞の印。側も勝敗も出さない)。"""
    return sum(float(r[x]) > MS * 1.02 for i in ok for r in parse(pair_path(d, i), SEED0 + i)["rows"] for x in (10, 14))


def evaluate(d, k, n_dispatched):
    n, bound, last = plan_of(k, n_dispatched)
    ok, _bad = prefix(d, n)
    sc = scores_upto(d, ok, n)
    if STAGE == "mt":
        s = look_stat([x for _q, x in sc])
        return word_mt(s), s, bound, last
    s = combine(*split(sc))
    return word_st(s, bound, last), s, bound, last


def games_sha(d):
    h = hashlib.sha256()
    for p in sorted(Path(d).glob("p*.tsv")) + sorted(Path(d).glob("p*.bad")):
        h.update(f"{p.name} {sha(p)}\n".encode())
    return h.hexdigest()


# ---------------------------------------------------------------- 流す
def check_files(base):
    b = Path(base)
    for p, want in ((b / "bin/lmp-avx2", ENGINE_SHA), (b / "eval/nn.bin", EVAL_SHA), (b / "bin/binbo-shogi", HARNESS_SHA)):
        if sha(p) != want:
            raise SystemExit(f"TW_SHA_DIFFERS {p.name}")
    for q in (b / "bin", b / "eval"):
        for n in ("engine_options.txt", "eval_options.txt"):
            if (q / n).exists():
                raise SystemExit(f"TW_OPTION_FILE {q.name}/{n}")


def mem_available_gb():
    return next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 1048576


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def tool_sha():
    return sha(os.path.realpath(__file__))


@contextlib.contextmanager
def lock(base):
    w = Path(base) / "work"
    w.mkdir(parents=True, exist_ok=True)
    with open(w / "lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("TW_ALREADY_RUNNING")
        yield


def window(now, free_by, final_by):
    """この起動で組を配る終わりの時刻。空ける時刻の TAIL_S 前まで, 全体の締め切りを越えない。短すぎれば None (全体の締め切りのあとは, 判定だけなので断らない)。"""
    until = min(free_by - TAIL_S, final_by)
    return until if now >= final_by or free_by - TAIL_S - now >= MIN_WINDOW_S else None


def workdir(base):
    return Path(base) / "work" / STAGE


def ready(base):
    """門と試しが, 今の道具で通っているか。"""
    w = workdir(base)
    for n in ("GATE_OK", "SMOKE_OK"):
        try:
            r = json.loads((w / n).read_text())
            if r["tool"] != tool_sha() or n == "SMOKE_OK" and r["cand"] != (CAND and name(CAND)):   # mt は, 試したのと同じ候補だけ
                raise ValueError
        except (OSError, ValueError, KeyError):
            raise SystemExit(f"TW_NOT_READY {n}")


def pairs_per_hour(base):
    return json.loads((workdir(base) / "SMOKE_OK").read_text())["pairs_per_hour"]


def run(base, free_by, cpus=None, now=time.time):
    cpus = cpus or CPUS
    w = workdir(base)
    d = w / "games"
    if (w / "END.json").exists() or (w / "verdict.json").exists():
        raise SystemExit("TW_ENDED もう終わっている")
    check_files(base)
    if STAGE == "mt":                                    # st で候補が出たときだけ
        load_candidate(base)
    ready(base)
    d.mkdir(parents=True, exist_ok=True)
    sf = w / "START.json"
    if sf.exists():
        if json.loads(sf.read_text())["tool"] != tool_sha():
            raise SystemExit("TW_TOOL_CHANGED")
        check_bad(d)
        for p in sorted(d.glob("p*.tsv")):               # 急に止まって壊れた記録は指し直す
            try:
                parse(p, SEED0 + index_of(p))
            except (ValueError, IndexError) as e:
                log(f"TW_RECORD_BROKEN pair={index_of(p)} why={type(e).__name__}")
                Path(f"{p}.part").touch()                # 途中の組と同じ扱い (枠は分からない)
                p.replace(f"{p}.failed0-{time.time_ns()}")
    closing = sf.exists() and now() >= json.loads(sf.read_text())["final_by"] and not any(d.glob("*.part"))   # 指す組が無く, 閉じるだけ
    if not closing and mem_available_gb() < 40:
        raise SystemExit(f"TW_MEMORY {mem_available_gb():.0f}GB")
    if cpus == CPUS:                                     # 再起動のあとの続きでも, 枠の置き方を毎回照らす
        check_cpus(cpus)
        check_layout(cpus)
    if not sf.exists():
        if any(d.iterdir()):
            raise SystemExit("TW_GAMES_WITHOUT_START")
        if pairs_per_hour(base) < MIN_PPH:
            raise SystemExit(f"TW_TOO_SLOW {pairs_per_hour(base):.0f} 組/時。始めずに報告する")
        t = now()
        if window(t, free_by, t + FINAL_S) is None:
            raise SystemExit("TW_TOO_LATE 組を配る時間が 1 時間に足りない")
        write_json(sf, dict(tool=tool_sha(), stage=STAGE, start=t, final_by=t + FINAL_S))
    final_by = json.loads(sf.read_text())["final_by"]
    until = window(now(), free_by, final_by)
    if until is None:
        raise SystemExit("TW_TOO_LATE 組を配る時間が 1 時間に足りない")
    with open(w / "starts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(at=time.strftime("%F %T%z"), boot_id=boot_id(), until=until)) + "\n")
    log(f"TW_START dispatch_until={time.strftime('%F %T%z', time.localtime(until))} have={len(list(d.glob('p*.tsv')))} boot_id={boot_id()}")
    for k in range(1, len(LOOKS) + 1):
        seen = [index_of(p) for p in d.glob("p*")]
        top = max(seen, default=-1) // BLOCK * BLOCK + BLOCK - 1   # 前の起動で配った最後の組。そこまでは締め切りのあとでも埋める
        todo = [i for i in range(LOOKS[k - 1]) if not pair_path(d, i).exists() and not Path(f"{pair_path(d, i)}.bad").exists()]
        play_many(base, d, todo, SEED0, cpus, lambda i: i <= top or now() < until, block=BLOCK)
        check_bad(d)
        ok, bad = prefix(d, LOOKS[k - 1])
        n = len(ok) + len(bad)
        if n < LOOKS[k - 1] and now() < final_by:        # この回の空き時間が終わった: 何も見ずに抜ける
            log(f"TW_PAUSED pairs={n}")
            return
        if too_few(k, n):
            write_json(w / "END.json", dict(look=k, dispatched=n, too_few=True, tool=tool_sha(), at=time.strftime("%F %T%z")))
            log(f"TW_TOO_FEW pairs={n} 語は出さない")
            log(f"TW_ALL_DONE looks={k}")
            return
        word, _s, _b, last = evaluate(d, k, n)
        stop = word is not None
        log(f"TW_LOOK k={k} {'STOP' if stop else 'CONTINUE'} pairs={n} bad={len(bad)} over_time={over_time(d, ok)}" + (f" uneven_slots={uneven_slots(d, LOOKS[k - 1])}" if STAGE == "st" else ""))
        if stop:
            write_json(w / "END.json", dict(look=k, dispatched=n, tool=tool_sha(), at=time.strftime("%F %T%z")))
            log(f"TW_ALL_DONE looks={k}")
            return


def verdict(base, want):
    w = workdir(base)
    d = w / "games"
    if (w / "verdict.json").exists():
        raise SystemExit("TW_VERDICT_EXISTS 判定は 1 回だけ")
    if STAGE == "mt":
        load_candidate(base)
    end = json.loads((w / "END.json").read_text())
    if end["tool"] != tool_sha():
        raise SystemExit("TW_TOOL_CHANGED")
    check_bad(d)
    if end.get("too_few") or too_few(end["look"], end["dispatched"]):
        raise SystemExit("TW_TOO_FEW 組が足りないので語を出さない")
    if games_sha(d) != want:
        raise SystemExit("TW_GAMES_SHA_DIFFERS")
    r = summarize(d, end["look"], end["dispatched"])
    write_json(w / "verdict.json", r)
    print("TW_VERDICT", json.dumps(r, ensure_ascii=False, indent=1))


def summarize(d, look, n):
    for k in range(1, look):                             # 前の見る所が「続ける」だったことを数え直して照らす
        if evaluate(d, k, n)[0] is not None:
            raise SystemExit(f"TW_LOOK_MISMATCH {k}")
    word, s, bound, _last = evaluate(d, look, n)
    if word is None:
        raise SystemExit("TW_LOOK_MISMATCH last")
    ok, bad = prefix(d)
    ps = {i: parse(pair_path(d, i), SEED0 + i) for i in ok if i < plan_of(look, n)[0]}
    out = dict(word=word, look=look, line=bound, n=len(ps), bad_pairs=len(bad))
    if STAGE == "mt":
        lo, hi = elo(s["mean"] - bound * s["se"]), elo(s["mean"] + bound * s["se"])
        out |= dict(**s, lower95_one_sided=lo, two_sided_90=[lo, hi], match=describe(list(ps.values()), *sides(0)))
    else:
        ci = lambda e: [elo(.5 + e["d"] + t * bound * e["se"]) for t in (-1, 1)]
        say = lambda e: "LEFT" if e["d"] - bound * e["se"] > 0 else "HARMS" if e["d"] + bound * e["se"] < 0 else "UNKNOWN"
        out |= dict(both_vs_default=dict(**s[BOTH], ci=ci(s[BOTH])),
                    gain_lmp8=dict(**s[LMP], ci=ci(s[LMP]), says=say(s[LMP])), gain_fv20=dict(**s[FV], ci=ci(s[FV]), says=say(s[FV])),
                    matches=[describe([p for i, p in ps.items() if (SEED0 + i) % 2 == m], *MATCHES[m]) for m in (0, 1)])
    return dict(**out, at=time.strftime("%F %T%z"))


def describe(ps, arm, other):
    """1 種類の対局の記述 (語には使わない)。"""
    rows = [r for p in ps for r in p["rows"]]

    def side(m, dep, nod, ms):
        mv = sum(int(r[m]) for r in rows)
        nd, t = sum(int(r[m]) * float(r[nod]) for r in rows), sum(int(r[m]) * float(r[ms]) for r in rows)
        return dict(nps=nd / t * 1000, ms_per_move=t / mv, depth=sum(int(r[m]) * float(r[dep]) for r in rows) / mv, nodes=nd / mv)
    a, b = side(7, 8, 9, 10), side(11, 12, 13, 14)
    x = look_stat([p["score"] for p in ps])
    count = lambda k: {v: sum(r[k] == v for r in rows) for v in sorted({r[k] for r in rows})}
    return dict(arm=arm, other=other, pairs=x["n"], elo=x["elo"], sd=x["sd"], z=x["z"], results=count(3), reasons=count(4), arm_reads=a, other_reads=b,
                nps_ratio=a["nps"] / b["nps"], plies=st.mean(int(r[5]) for r in rows))


# ---------------------------------------------------------------- 門と試し
def probe_key(path):
    ks = ("position", "bestmove", "score", "nodes", "depth", "n_info", "info_sha")
    recs = [json.loads(x) for x in Path(path).read_text().splitlines()]
    if recs[0]["engine_sha256"] != ENGINE_SHA or recs[0]["nn_sha256"] != EVAL_SHA or recs[-1].get("engine_rc") != 0:
        raise SystemExit(f"TW_GATE_NG {Path(path).name}")
    return recs[0]["options"], [[r[k] for k in ks] for r in recs if r["kind"] == "pos"]


def read_name(v):
    return f"b{v[0]}_f{v[1]}.jsonl"


def probes(base, out, cpu):
    tool = Path(__file__).resolve().parents[2] / "tools/yaneuraou_win/usi_probe.py"
    if sha(Path(base) / "positions_24.txt") != POS24_SHA:
        raise SystemExit("TW_SHA_DIFFERS positions_24.txt")
    for v in (DEFAULT, LMP, FV, BOTH):
        subprocess.run([sys.executable, str(tool), "--engine", str(Path(base) / "bin/lmp-avx2"), "--eval-dir", str(Path(base) / "eval"),
                        "--positions", str(Path(base) / "positions_24.txt"), "--nodes", str(GATE_NODES), "--threads", "1", "--hash", str(GATE_HASH),
                        "--cpu", str(cpu), "--preset", "judge", "--opt", "PvInterval=0", "--opt", f"BinboLmpB={v[0]}", "--opt", f"FV_SCALE={v[1]}",
                        "--out", str(Path(out) / read_name(v)), "--tag", read_name(v)[:-6]], check=True, stdout=subprocess.DEVNULL)


def trial(base, d, n, cpus, gate=False):
    d.mkdir(parents=True)
    t = time.time()
    play_many(base, d, list(range(n)), GATE_SEED if gate else SEED_TRIAL, cpus, lambda i: True, gate)
    ok, bad = prefix(d)
    if bad or len(ok) != n:
        raise SystemExit("TW_TRIAL_NG")
    return time.time() - t


def gate(base, cpus=None):
    check_files(base)
    o = workdir(base) / f"gate_{time.strftime('%Y%m%d-%H%M%S')}"
    o.mkdir(parents=True)
    probes(base, o, 1 if cpus is None else cpus[0])
    ref = Path(base) / "ref"
    for v in (DEFAULT, LMP, FV, BOTH):
        a, b = probe_key(ref / read_name(v)), probe_key(o / read_name(v))
        if a != b or len(a[1]) != 24 or (a[0]["BinboLmpB"], a[0]["FV_SCALE"]) != (str(v[0]), str(v[1])):
            raise SystemExit(f"TW_GATE_NG 読みが母艦と違う {v}")
    trial(base, o / "pairs", 4, [1, 2, 3, 4] if cpus is None else cpus[:4], True)
    for i in range(4):
        x, y = (parse(pair_path(q, i), GATE_SEED + i, True) for q in (ref / "pairs", o / "pairs"))
        if same_key(x) != same_key(y):
            raise SystemExit(f"TW_GATE_NG 試しの組が母艦と違う {i}")
    write_json(workdir(base) / "GATE_OK", dict(tool=tool_sha(), at=time.strftime("%F %T%z")))
    log("TW_GATE_OK reads=96/96 pairs=4/4")


def cpu_set(text):
    return {c for x in str(text).split(",") for a, _, b in (x.partition("-"),) for c in range(int(a), int(b or a) + 1)}


def check_cpus(cpus):
    """play と同じ taskset で, 子が本当に指定の CPU だけを持つか。枠どうしが重ならないか。"""
    for c in cpus:
        got = subprocess.run(["taskset", "-c", str(c), sys.executable, "-c", "import os; print(*sorted(os.sched_getaffinity(0)))"], capture_output=True, text=True).stdout
        if {int(x) for x in got.split()} != cpu_set(c):
            raise SystemExit(f"TW_SMOKE_CPUS {c} -> {got.strip()}")
    if len(set().union(*map(cpu_set, cpus))) != sum(len(cpu_set(c)) for c in cpus):
        raise SystemExit("TW_SMOKE_CPUS 枠が重なっている")


def topology(cpu):
    """(同じ物理コアの CPU の集まり, ソケットの番号)"""
    t = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return frozenset(cpu_set((t / "thread_siblings_list").read_text().strip())), int((t / "physical_package_id").read_text())


def check_layout(cpus, topo=topology):
    """枠の置き方が登録どおりか。mt: 1 盤 = 1 つのソケットの物理コア 6 個を丸ごと。st: 26 枠が 2 枠で 1 コア, 14 枠が 1 コアを独り占め。"""
    if STAGE == "mt":
        for c in cpus:
            mine = cpu_set(c)
            ts = [topo(x) for x in mine]
            if len({p for _, p in ts}) != 1 or len({k for k, _ in ts}) != 6 or set().union(*(k for k, _ in ts)) != mine:
                raise SystemExit(f"TW_SMOKE_LAYOUT 盤 {c} が 1 つのソケットの物理コア 6 個でない")
    else:
        use_ = {int(c) for c in cpus}
        shared = sum(len(topo(c)[0] & use_) > 1 for c in use_)
        if shared != 26 or len(use_) != 40:
            raise SystemExit(f"TW_SMOKE_LAYOUT コアを分け合う枠が {shared} (登録は 26)")


def side_reads(rec):
    """1 組の側ごとの (1 手のノード数, 1 手の時間)。"""
    out = []
    for m, n, x in ((7, 9, 10), (11, 13, 14)):
        mv = sum(int(r[m]) for r in rec["rows"])
        out.append(tuple(sum(int(r[m]) * float(r[c]) for r in rec["rows"]) / max(mv, 1) for c in (n, x)))
    return out


def bad_sides(boards):
    return [i for i, b in enumerate(boards) if any(not NODES_RANGE[0] <= nd <= NODES_RANGE[1] or ms > MS * 1.02 for nd, ms in b)]


def smoke(base, cpus=None):
    cpus = cpus or CPUS
    if STAGE == "mt":
        load_candidate(base)
    check_files(base)
    check_cpus(cpus)
    if cpus == CPUS:                                     # 本番の枠のときだけ (母艦の通しの試しは別の枠)
        check_layout(cpus)
    low = [mem_available_gb()]
    done = threading.Event()

    def watch():
        while not done.wait(5):
            low[0] = min(low[0], mem_available_gb())
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    d = workdir(base) / f"smoke_{time.strftime('%Y%m%d-%H%M%S')}"
    wall = trial(base, d, len(cpus), cpus)
    done.set()
    ms = nodes = pair_ms = moves = 0
    recs = [parse(pair_path(d, i), SEED_TRIAL + i) for i in range(len(cpus))]
    sd = st.stdev(r["score"] for r in recs)              # 試しの種だけ。向きは出さない
    for rec in recs:
        for r in rec["rows"]:
            pair_ms += float(r[6])
            for m, n, x in ((7, 9, 10), (11, 13, 14)):
                moves += int(r[m])
                nodes += int(r[m]) * float(r[n])
                ms += int(r[m]) * float(r[x])
    if low[0] < 5:
        raise SystemExit(f"TW_SMOKE_NG memory_low={low[0]:.1f}GB")
    if len(cpus) >= 30 and sd > MAX_SMOKE_SD:
        raise SystemExit(f"TW_SMOKE_SD pair_sd={sd:.3f} 力が足りない見込み。始めずに報告する")
    if not NODES_RANGE[0] <= nodes / moves <= NODES_RANGE[1] or ms / moves > MS * 1.02:
        raise SystemExit(f"TW_SMOKE_DEPTH nodes_per_move={nodes / moves:.0f} ms_per_move={ms / moves:.0f} 読みの量か時間が見込みと違う。始めずに報告する")
    boards = [side_reads(r) for r in recs]
    if STAGE == "mt" and bad_sides(boards):              # 盤が少ないので, 平均に隠れないよう 1 盤ずつ・側ごとに
        raise SystemExit(f"TW_SMOKE_BOARD boards={bad_sides(boards)} 読みの量か時間が見込みと違う盤がある。始めずに報告する")
    low_nodes, high_nodes = (f(sum(nd for nd, _ in b) / 2 for b in boards) for f in (min, max))
    pph = 3600e3 * len(cpus) ** 2 / pair_ms
    write_json(workdir(base) / "SMOKE_OK", dict(tool=tool_sha(), cand=CAND and name(CAND), pairs_per_hour=pph, at=time.strftime("%F %T%z")))
    log(f"TW_SMOKE_OK slots={len(cpus)} wall_s={wall:.0f} nps_per_slot={nodes / ms * 1000:.0f} nodes_per_move={nodes / moves:.0f} (枠ごと {low_nodes:.0f}〜{high_nodes:.0f}) ms_per_move={ms / moves:.0f} cpus=ok "
        f"pairs_per_hour={pph:.0f} memory_low={low[0]:.1f}GB pair_sd={sd:.3f}")


def status(base):
    w = workdir(base)
    d = w / "games"
    print(json.dumps(dict(pairs=len(list(d.glob("p*.tsv"))), bad=len(list(d.glob("p*.bad"))), starts=(w / "starts.jsonl").read_text().splitlines()
                          if (w / "starts.jsonl").exists() else [], ended=(w / "END.json").exists(), boot_id=boot_id()), indent=1))


# ---------------------------------------------------------------- 模擬と自己テスト
def simulate(d1, d2, sd, n_total, trials, rng):
    """st: 対局 1・2 の本当の差 (Elo) から, 語の出る率と平均の組。組の得点を正規で近似した歩み。n_total が最後の回に届かなければ締め切りで終わる場合。"""
    mu = [1 / (1 + 10 ** (-e / 400)) - .5 for e in (d1, d2)]
    marks = [n for n in LOOKS if n <= n_total]
    if n_total < LOOKS[-1]:                              # 締め切り。ちょうど回の境なら, 同じ組を最後の回の線でもう一度見る
        marks.append(n_total)
    cnt, pairs = {}, 0
    for _ in range(trials):
        tot, prev = [0.0, 0.0], 0
        for k, n in enumerate(marks, 1):
            for m in (0, 1):
                tot[m] += rng.gauss((n - prev) / 2 * mu[m], sd * math.sqrt((n - prev) / 2))
            prev = n
            se = sd / math.sqrt(n / 2)
            wd = word_st(estimates(tot[0] / (n / 2), tot[1] / (n / 2), se, se), *plan_of(k, n_total)[1:])
            if wd:
                cnt[wd] = cnt.get(wd, 0) + 1
                pairs += n
                break
    return {k: v / trials for k, v in cnt.items()}, pairs / trials


def simulate_mt(true_elo, sd, trials, rng):
    mu, se, cnt = 1 / (1 + 10 ** (-true_elo / 400)), sd / math.sqrt(LOOKS[0]), {}
    for _ in range(trials):
        m = rng.gauss(mu, se)
        w = word_mt(dict(mean=m, se=se, z=(m - .5) / se))
        cnt[w] = cnt.get(w, 0) + 1 / trials
    return cnt


WORDS = ("CANDIDATE_8_20", "CANDIDATE_16_20", "CANDIDATE_8_16", "NO_CANDIDATE")
# (B だけの得, FV だけの得, 重なり)。両方の得 = 3 つの和
CASES = ((0, 0, 0), (10, 15, 0), (10, 15, -5), (10, 15, -10), (0, 15, 0), (10, 0, 0), (-8, 15, 0), (10, -8, 0), (4, 6, 0), (-5, -5, 0), (10, 15, -20), (0, -20, 20))


def sim():
    rng = random.Random(343)
    use("st")
    for n, sd in ((3600, 0.305), (3600, 0.33), (2400, 0.305)):
        print(f"st n_max={n} sd={sd} se_elo both={elo(.5 + sd / math.sqrt(n / 2)):.2f} each={elo(.5 + sd / math.sqrt(n)):.2f}")
        for a, b, i in CASES:
            r, p = simulate(a + b + i, a - b, sd, n, 40000, rng)
            print(f"  B={a:+d} FV={b:+d} both={a + b + i:+d}", " ".join(f"{k}={r.get(k, 0):.3f}" for k in WORDS), f"pairs={p:.0f}", flush=True)
    use("mt")
    for sd in (0.305, 0.334):
        print(f"mt n={LOOKS[0]} sd={sd} se_elo={elo(.5 + sd / math.sqrt(LOOKS[0])):.2f}")
        for e in (-40, -30, -20, -10, 0, 5, 10, 20):
            r = simulate_mt(e, sd, 40000, rng)
            print(f"  true={e:+d}", " ".join(f"{k}={r.get(k, 0):.3f}" for k in ("NOT_MUCH_WEAKER", "UNCLEAR", "WEAKER")))


def fake(path, seed, a, b, arm=None, ms=("900.0", "1000.0")):
    row = lambda g, c, r: "\t".join([str(g), c, str(seed + 5), r, "no_legal_moves", "120", "9.0", "57", "17.0", "370000.0", ms[0], "57", "17.0", "370000.0",
                                     ms[1], "0", "0", "0", "0.0", "continue", "7g7f"])
    if STAGE == "mt":
        x, y = arm or CAND, (16, 16)
    else:                                                # sides() を使わず, 登録の表をここにもう一度書く
        x, y = ((8, 16), (16, 20)) if seed % 2 else ((8, 20), (16, 16))
        x = arm or x
    o = lambda v: f"USI_Hash:{HASH},BinboLmpB:{v[0]},FV_SCALE:{v[1]},Threads:{THREADS}"
    path.write_text(f"yane-vs-yane-ex x seed={seed} max_games=2 opening_plies=6 max_plies=320 isready_each_game=1\n"
                    f"yane_options=.. extra_a=[{o(x)}] extra_b=[{o(y)}] go_a='go btime 0 wtime 0 byoyomi {MS}' go_b='go btime 0 wtime 0 byoyomi {MS}'\n"
                    + row(1, "black", a) + "\n" + row(2, "white", b) + "\nelapsed_ms=1.0\nstatus=ok\n")


def refused(f, mark, kind=SystemExit):
    try:
        f()
    except kind as e:
        assert mark in str(e), (mark, e)
        return
    raise AssertionError(f"not refused: {mark}")


def selftest():
    import tempfile
    global MIN_PAIRS, LOOKS, BOUNDS, CAND, play, check_files, ready, mem_available_gb, pairs_per_hour
    use("st")
    opt = lambda c, x: [c[i + 1] for i, v in enumerate(c) if v == f"--{x}-opt"]
    for seed, a, b in ((34300000, (8, 20), (16, 16)), (34300001, (8, 16), (16, 20)), (34303599, (8, 16), (16, 20))):
        for g in (False, True):
            c = command("/b", seed, g)
            for x, v in (("a", a), ("b", b)):
                assert opt(c, x) == ["USI_Hash=64", f"BinboLmpB={v[0]}", f"FV_SCALE={v[1]}"] + ([] if g else ["Threads=1"])
                k, val = ("nodes", "400000") if g else ("movetime", "3000")
                assert c[c.index(f"--{x}-{k}") + 1] == val
            assert c[-1] == "1" and ("--a-movetime" in c) != g
    use("mt")
    CAND = (16, 20)
    c = command("/b", 34310001)
    assert opt(c, "a") == ["USI_Hash=1024", "BinboLmpB=16", "FV_SCALE=20", "Threads=12"] and opt(c, "b") == ["USI_Hash=1024", "BinboLmpB=16", "FV_SCALE=16", "Threads=12"]
    assert c[c.index("--b-movetime") + 1] == "1000" and opt(command("/b", 34309101, True), "a")[1:] == ["BinboLmpB=8", "FV_SCALE=16"]
    m = lambda e, se: dict(mean=1 / (1 + 10 ** (-e / 400)), se=se, z=(1 / (1 + 10 ** (-e / 400)) - .5) / se)
    assert [word_mt(m(e, .0176)) for e in (10, 1, -5, -19, -22, -40)] == ["NOT_MUCH_WEAKER", "NOT_MUCH_WEAKER", "UNCLEAR", "UNCLEAR", "WEAKER", "WEAKER"]
    both = look_stat([.25] * 59 + [.5] * 200 + [.75] * 41)   # 下の端 > −20 と z ≤ −1.645 が両方当たる得点の列
    assert elo(both["mean"] - MT_Z * both["se"]) > MT_MARGIN and both["z"] <= -MT_Z and word_mt(both) == "WEAKER"
    # 線の境: 下の端は得点率で引いてから Elo にする。この列は −20.005 で UNCLEAR (Elo どうしで引くと −19.995 になる)
    assert word_mt(look_stat([0.] * 63 + [.25] * 30 + [.5] * 112 + [.75] * 29 + [1.] * 66)) == "UNCLEAR"
    assert cpu_set("1-6,29-34") == {*range(1, 7), *range(29, 35)} and len(set().union(*map(cpu_set, CPUS))) == 48
    xeon = lambda c: (frozenset({c % 28, c % 28 + 28}), c % 28 // 14)      # 14 コアのソケットが 2 つ, k と k+28 が同じコア
    other = lambda c: (frozenset({c // 2 * 2, c // 2 * 2 + 1}), c // 28)   # 番号の付き方が変わった場合
    for stage in ("mt", "st"):
        use(stage)
        check_layout(CPUS, xeon)
        refused(lambda: check_layout(CPUS, other), "TW_SMOKE_LAYOUT")
    use("mt")
    ok_side = (2e6, 1000.0)                              # mt の試しは盤ごと・側ごとに見る: 1 盤だけ読みが少ない・時間が長いのも止める
    assert not bad_sides([(ok_side, ok_side)] * 4) and bad_sides([(ok_side, ok_side)] * 3 + [(ok_side, (0.5e6, 1000.0))]) and bad_sides([((2e6, 1100.0), ok_side)])
    assert simulate_mt(MT_MARGIN, .305, 20000, random.Random(3))["NOT_MUCH_WEAKER"] < 0.06
    keep = (check_files, ready, mem_available_gb)
    check_files = ready = lambda base: None
    mem_available_gb = lambda: 99
    try:
        with tempfile.TemporaryDirectory() as t:         # st の候補が無ければ mt は流せない。候補があればその設定が腕になる
            (Path(t) / "work/st").mkdir(parents=True)
            for w in (None, "NO_CANDIDATE"):
                if w:
                    write_json(Path(t) / "work/st/verdict.json", dict(word=w))
                refused(lambda: run(t, 1e12), "TW_MT_NOT_ALLOWED")
                refused(lambda: smoke(t, ["1"]), "TW_MT_NOT_ALLOWED")
            for v in ((8, 20), (8, 16), (16, 20)):
                write_json(Path(t) / "work/st/verdict.json", dict(word=f"CANDIDATE_{v[0]}_{v[1]}"))
                load_candidate(t)
                assert sides(34310000) == sides(34310001) == (v, (16, 16))
                p = Path(t) / "p.tsv"
                fake(p, 34310001, "win", "loss")
                assert parse(p, 34310001)["score"] == 0.5
                fake(p, 34310001, "win", "loss", arm=(16, 16))
                refused(lambda: parse(p, 34310001), "header", ValueError)
    finally:
        check_files, ready, mem_available_gb = keep
    use("st")
    assert CAND is None and abs(elo(0.5)) < 1e-9 and elo(0.6) > 0
    # 得の式: 本当の値 v10 = 10, v01 = 15, v11 = 25 (足し算) を入れると戻る。向きも確かめる
    k = math.log(10) / 1600                              # 小さい差での 1 Elo あたりの得点率
    e = estimates(25 * k, -5 * k, .01, .01)
    assert [round(e[v]["d"] / k, 6) for v in ((8, 20), (8, 16), (16, 20))] == [25, 10, 15] and abs(e[(8, 16)]["se"] - .01 / math.sqrt(2)) < 1e-12
    e = combine([.75, .5] * 50, [.25, .5] * 50)          # 対局 1 は勝ち越し, 対局 2 は (8,16) が負け越し → FV の得だけ
    assert abs(e[(8, 20)]["d"] - .125) < 1e-9 and abs(e[(16, 20)]["d"] - .125) < 1e-9 and abs(e[(8, 16)]["d"]) < 1e-9 and pick(e) == (16, 20)
    # B の得がちょうど 0: 足し引きの丸めで正にならない (対局 1 と 2 の得点を入れ替えた列)
    x1, x2 = [0.] * 70 + [.5] * 400 + [1.] * 130, [0.] * 130 + [.5] * 400 + [1.] * 70
    e = combine(x1, x2)
    assert e[LMP]["d"] == 0 and pick(e) == FV and word_st(e, 4.157, False) == "CANDIDATE_16_20" and pick(combine(x2, x1)) is None
    e = combine([.25, .75] * 300, [0., 1.] * 300)        # ばらつきの違う 2 つの対局の標準誤差
    assert abs(e[FV]["se"] - math.hypot(look_stat([.25, .75] * 300)["se"], look_stat([0., 1.] * 300)["se"]) / 2) < 1e-12
    # 語の規則
    w = lambda d1, d2, bound, last, se=.01: word_st(estimates(d1, d2, se, se), bound, last)
    assert w(.042, 0, 4.157, False) == "CANDIDATE_8_20" and w(.041, 0, 4.157, False) is None and w(.039, 0, 2.940, False) == "CANDIDATE_8_20"
    assert w(.01, .05, 2.940, False) == "CANDIDATE_8_16" and w(.01, -.05, 2.940, False) == "CANDIDATE_16_20"
    assert w(-.001, .0005, 4.157, False) == "NO_CANDIDATE" and w(-.03, .031, 4.157, False) is None and w(-.03, .031, 2.40, True) == "NO_CANDIDATE" and w(.023, 0, 2.40, True) == "NO_CANDIDATE"
    assert split([(34300000, 1), (34300001, 2), (34300002, 3)]) == ([1, 3], [2])
    assert plan_of(1, 1200) == (1200, 4.157, False) and plan_of(2, 1500) == (1500, 2.40, True) and plan_of(3, 3600) == (3600, 2.40, True) and plan_of(3, 2400) == (2400, 2.40, True)
    assert window(0, 7 * 3600, FINAL_S) == 7 * 3600 - TAIL_S and window(0, 7000, FINAL_S) is None and window(0, 9e9, FINAL_S) == FINAL_S and window(FINAL_S, 0, FINAL_S) is not None
    for n, seed in ((3600, 1), (2400, 2)):               # 差が無いのに候補が出る率
        r0, _ = simulate(0, 0, .32, n, 20000, random.Random(seed))
        assert 1 - r0["NO_CANDIDATE"] < 0.03 and abs(sum(r0.values()) - 1) < 1e-9, r0
    r0, _ = simulate(20, -5, .305, 3600, 10000, random.Random(4))
    assert 0.88 < r0["CANDIDATE_8_20"] < 0.96, r0
    r0, _ = simulate(7, -23, .305, 3600, 10000, random.Random(5))
    assert 0.91 < r0["CANDIDATE_16_20"] < 0.98, r0
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        p = t / "p00000.tsv"
        for seed in (SEED0, SEED0 + 1):
            fake(p, seed, "win", "draw")
            assert parse(p, seed)["score"] == 0.75
            refused(lambda: parse(p, seed + 2), "header", ValueError)
            for arm in ((16, 16), (16, 20), (8, 16) if seed == SEED0 else (8, 20)):   # 設定が登録と違う
                fake(p, seed, "win", "loss", arm)
                refused(lambda: parse(p, seed), "header", ValueError)
            fake(p, seed, "win", "error")
            refused(lambda: parse(p, seed), "result", ValueError)
            fake(p, seed, "win", "loss")
            p.write_text(p.read_text().replace("status=ok", "status=incomplete"))
            refused(lambda: parse(p, seed), "rows", ValueError)
        fake(pair_path(t, 0), SEED0, "win", "loss", ms=("3070.0", "3001.0"))
        assert over_time(t, [0]) == 2
    with tempfile.TemporaryDirectory() as t:             # 二重の起動は断る
        with lock(t):
            refused(lambda: lock(t).__enter__(), "TW_ALREADY_RUNNING")
    with tempfile.TemporaryDirectory() as t:             # 子が信号で落ちたら使えない組に数えない
        real = subprocess.run
        subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, -9)
        try:
            refused(lambda: play("/b", Path(t), 0, 1, 1), "killed by signal", RuntimeError)
            assert not list(Path(t).glob("*.bad"))
        finally:
            subprocess.run = real
    with tempfile.TemporaryDirectory() as t:             # 途中だった組は, 前と同じ枠が指し直す
        real, got = play, {}
        play = lambda base, d, i, seed, cpu: got.__setitem__(i, cpu)
        try:
            for i, c in ((0, "5"), (1, "7"), (2, "9"), (3, "")):   # 3 は印が空: TW_SLOT_UNKNOWN を残して空いた枠で
                Path(f"{pair_path(t, i)}.part").write_text(c)
            with contextlib.redirect_stdout(io.StringIO()) as o:
                play_many("/b", t, range(6), 0, ["9", "7", "5"], lambda i: True)
            assert o.getvalue().count("TW_SLOT_UNKNOWN") == 1 and "TW_SLOT_UNKNOWN pair=3" in o.getvalue()
            assert sorted(got) == list(range(6)) and [got[i] for i in range(3)] == ["5", "7", "9"], got
        finally:
            play = real
    with tempfile.TemporaryDirectory() as t:             # 枠の速さが違っても, どの枠も対局 1 と 2 を同じ数だけ指す。途中で配るのをやめても配った 2 組は指す
        real, lim = play, [40]

        def play(base, d, i, seed, cpu):
            time.sleep(.0005 * int(cpu) * (1 + i % 3))
            pair_path(d, i).write_text("")
            settle(pair_path(d, i))
        try:
            for n in (40, 100):
                lim[0] = n
                play_many("/b", t, [i for i in range(100) if not pair_path(t, i).exists()], 0, ["1", "2", "5"], lambda i: i < lim[0], block=2)
                assert prefix(t)[0] == list(range(n)) and uneven_slots(t, 100) == 0
            by = {c: sum(p.read_text() == c for p in Path(t).glob("*.slot")) for c in ("1", "2", "5")}
            assert sum(by.values()) == 100 and by["1"] > by["5"]
            pair_path(t, 0).rename(f"{pair_path(t, 0)}.bad")          # 片方の組が使えないとき
            assert uneven_slots(t, 100) == 1
        finally:
            play = real
    with tempfile.TemporaryDirectory() as t:             # 先に指す対局は 1 つおきに替わる。途中で止まった組も同じ順で続ける
        real, got = play, []
        play = lambda base, d, i, seed, cpu: got.append(i)
        try:
            for _ in range(2):                           # 2 回目: 偽の対局は印を残すので, 全部が「途中の組」
                got.clear()
                play_many("/b", t, range(8), 0, ["1"], lambda i: True, block=2)
                assert got == [0, 1, 3, 2, 4, 5, 7, 6], got
            Path(f"{pair_path(t, 3)}.part").unlink()     # 2 組の印を書く途中で止まった
            for i in range(8):
                Path(f"{pair_path(t, i)}.part").unlink(missing_ok=True) if i != 2 else None
            Path(f"{pair_path(t, 2)}.part").write_text("7")
            who = {}
            play = lambda base, d, i, seed, cpu: (got.append(i), who.__setitem__(i, cpu))
            got.clear()
            play_many("/b", t, [2, 3], 0, ["1", "7"], lambda i: True, block=2)
            assert got == [3, 2] and who == {2: "7", 3: "7"}, (got, who)
        finally:
            play = real
    with tempfile.TemporaryDirectory() as t:             # mt: 試したあとで候補が変わったら断る
        use("mt")
        workdir(t).mkdir(parents=True)
        for n in ("GATE_OK", "SMOKE_OK"):
            write_json(workdir(t) / n, dict(tool=tool_sha(), cand="CANDIDATE_8_20"))
        CAND = (8, 20)
        ready(t)
        CAND = (16, 20)
        refused(lambda: ready(t), "TW_NOT_READY SMOKE_OK")
        use("st")
    # 流れ全体 (偽の対局): 途中で落ちる → 続きから, 締め切り, 判定は 1 回だけ, ログに勝敗が出ない
    save = (MIN_PAIRS, LOOKS, play, check_files, ready, mem_available_gb, pairs_per_hour, BOUNDS)
    LOOKS = (30, 60, 90)
    check_files = ready = lambda base: None
    mem_available_gb = lambda: 99
    stdout, quiet = sys.stdout, io.StringIO()
    never = (99, 99, 2.40)
    try:
        sys.stdout = quiet
        for case in ("full", "deadline", "crash", "lose", "crash2", "crash3", "broken", "few", "bad", "pause"):
            with tempfile.TemporaryDirectory() as t:
                t = Path(t)
                MIN_PAIRS = 25 if case == "few" else 5
                BOUNDS = never if case in ("crash2", "crash3", "broken", "pause") else save[-1]
                boom = {"crash": 12, "crash2": 40, "crash3": 70, "broken": 40}.get(case)
                pairs_per_hour = lambda base: 100
                clock, n_played = [1000.0], [0]

                def fake_play(base, d, i, seed, cpu):
                    n_played[0] += 1
                    clock[0] += 20000 if case in ("deadline", "crash", "few") else 600 if case == "pause" else 1
                    if n_played[0] == boom:
                        raise RuntimeError("boom")
                    out = pair_path(d, i)
                    settle(out)
                    if case == "bad" and 3 <= i <= 8:
                        Path(f"{out}.bad").write_text("")
                        return False
                    # 対局 1 は勝ち越し, 対局 2 は釣り合い (lose は対局 1 が負け越し)
                    win = "loss" if case == "lose" else "win"
                    fake(out, seed, *((win, win) if i % 8 == 0 else (win, "draw") if i % 8 == 1 else ("loss", "draw") if i % 8 == 3 else ("win", "loss")))
                    return True
                play = fake_play
                far = 1000 + 200 * 3600
                go = lambda free=far, base=t: run(base, free, cpus=[1, 2, 3], now=lambda: clock[0])
                refused(go, "TW_TOO_SLOW")
                assert not (t / "work/st/START.json").exists()   # 遅すぎれば始めない
                pairs_per_hour = lambda base: 400
                if case == "bad":                         # 使えない組が 6 つ: 締め切りのあとに打ち直しても終わりまで行かない
                    for _ in range(3):
                        refused(go, "")
                        clock[0] += 97 * 3600
                    assert not (t / "work/st/END.json").exists()
                    continue
                if case == "pause":                       # 2 時間 30 分ずつの空き時間に分けて最後まで。間に語も線も出ない
                    refused(lambda: go(clock[0] + TAIL_S + MIN_WINDOW_S - 1), "TW_TOO_LATE")
                    assert not (t / "work/st/START.json").exists()
                    with tempfile.TemporaryDirectory() as t2:   # 締め切りのあと, 指す組が無ければメモリが足りなくても閉じる
                        t2, keep_clock = Path(t2), clock[0]
                        go(clock[0] + 11000, t2)
                        clock[0] += 97 * 3600
                        mem_available_gb = lambda: 1
                        g = pair_path(t2 / "work/st/games", 2)
                        whole = g.read_text()
                        g.write_text("")                  # 済んだ記録が壊れていれば指し直しになるので, メモリが足りなければ何度でも断る
                        for _ in range(2):
                            refused(lambda: go(0, t2), "TW_MEMORY")
                        g.write_text(whole)
                        Path(f"{g}.part").unlink()
                        go(0, t2)
                        assert (t2 / "work/st/END.json").exists()
                        mem_available_gb, clock[0] = (lambda: 99), keep_clock
                    n_go = 0
                    while not (t / "work/st/END.json").exists():
                        go(clock[0] + 11000)
                        clock[0] += 5 * 3600
                        n_go += 1
                        assert n_go < 20
                    assert n_go == len((t / "work/st/starts.jsonl").read_text().splitlines()) and n_go > 3 and "TW_PAUSED" in quiet.getvalue()
                elif boom:
                    refused(go, "5")
                    if case == "broken":                  # 済んだ記録が空で残った → 指し直す
                        pair_path(t / "work/st/games", 3).write_text("")
                    assert len(list((t / "work/st/games").glob("*.part"))) >= 1
                    if case == "crash":                   # 締め切りを過ぎてから再開: 配ってあった組だけ埋めて終わる。指し直す組があるのでメモリが要る
                        clock[0] += 97 * 3600
                        mem_available_gb = lambda: 1
                        refused(go, "TW_MEMORY")
                        mem_available_gb = lambda: 99
                    go()
                    assert len((t / "work/st/starts.jsonl").read_text().splitlines()) == 2
                else:
                    go()
                end = json.loads((t / "work/st/END.json").read_text())
                if case in ("crash2", "crash3", "broken", "pause"):   # 2・3 回目の途中で止まっても最後まで行く
                    assert end["look"] == 3 and end["dispatched"] == 90, end
                if case in ("deadline", "crash", "few"):
                    assert end["look"] == 1 and end["dispatched"] < 30, end
                if case == "lose":
                    assert end == {**end, "look": 1, "dispatched": 30}
                refused(go, "TW_ENDED")
                sha_ = games_sha(t / "work/st/games")
                if case == "few":                         # 組が足りない回は, 正しい指紋でも語を出さない
                    assert end["too_few"] and end["dispatched"] < 25
                    refused(lambda: verdict(t, sha_), "TW_TOO_FEW")
                    assert not (t / "work/st/verdict.json").exists()
                    continue
                refused(lambda: verdict(t, "0" * 64), "TW_GAMES_SHA_DIFFERS")
                verdict(t, sha_)
                refused(lambda: verdict(t, sha_), "TW_VERDICT_EXISTS")
                v = json.loads((t / "work/st/verdict.json").read_text())
                assert v["n"] == min(end["dispatched"], LOOKS[end["look"] - 1]) == sum(x["pairs"] for x in v["matches"])
                assert [[x["arm"], x["other"]] for x in v["matches"]] == [[[8, 20], [16, 16]], [[8, 16], [16, 20]]] and abs(v["matches"][0]["nps_ratio"] - 1000 / 900) < 1e-9
                assert (v["word"] == "NO_CANDIDATE") if case == "lose" else v["both_vs_default"]["elo"] > 0
                if end["look"] == 3:
                    assert v["word"] == "CANDIDATE_8_20" and v["gain_lmp8"]["says"] == "LEFT", v
        said = quiet.getvalue()
        assert "over_time=0 uneven_slots=0" in said and "TW_LOOK k=1 STOP" in said and not any(x in said.split("TW_VERDICT")[0] for x in ("elo", "CANDIDATE", "win", "results")), said[:400]
    finally:
        sys.stdout = stdout
        MIN_PAIRS, LOOKS, play, check_files, ready, mem_available_gb, pairs_per_hour, BOUNDS = save
    print("TW_SELFTEST_OK")


def main():
    a = sys.argv[1:]
    if a[:1] == ["selftest"] and len(a) == 1:
        selftest()
    elif a[:1] == ["sim"] and len(a) == 1:
        sim()
    elif len(a) >= 3 and a[1] in STAGES:
        use(a[1])
        cmd, base, rest = a[0], a[2], a[3:]
        if cmd in ("gate", "smoke") and len(rest) <= 1:
            with lock(base):
                (gate if cmd == "gate" else smoke)(base, rest[0].split(":") if rest else None)
        elif cmd == "run" and len(rest) == 1:
            with lock(base):
                run(base, float(rest[0]))
        elif cmd == "status" and not rest:
            status(base)
        elif cmd == "games-sha" and not rest:
            prefix(workdir(base) / "games")
            print(games_sha(workdir(base) / "games"))
        elif cmd == "verdict" and len(rest) == 1:
            with lock(base):
                verdict(base, rest[0])
        else:
            raise SystemExit("TW_USAGE")
    else:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
