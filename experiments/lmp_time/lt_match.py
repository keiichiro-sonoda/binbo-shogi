#!/usr/bin/env python3
"""Task 342 (reports/task342_lmp_same_time.md): 手の数で枝を刈る係数 BinboLmpB = 8 (腕) 対 16 (既定) の, 1 手の時間をそろえた自己対局。
experiments/lmp_point/lp_match.py (Task 340) の写し。変えた所: 1 手 = 秒読み, 何回かの空き時間に分けて流せる, 段 mt, 種と組の数。

<段> = st (1 スレッド, 1 手 3 秒, 得があるか) か mt (12 スレッド, 1 手 1 秒, 大きく弱くなっていないか。st が STRONGER のあとだけ)
  lt_match.py selftest                            計算の自己テスト (エンジンなし, 数秒)
  lt_match.py sim                                 各語の出る率の模擬 (事前登録の表)
  lt_match.py gate <段> <base>                    指紋, 設定のファイル, 固定ノードの 24 局面の読みと試しの 4 組が母艦 (Task 340 の照らしの元) と同じか
  lt_match.py smoke <段> <base>                   全部の枠で試しの組を 1 つずつ (速さと読みの量だけを出す)
  lt_match.py run <段> <base> <free_by の epoch>  本番。free_by の前に配るのをやめ, 配った組を指し終えて LT_PAUSED で抜ける。続きは新しい free_by で同じ命令
  lt_match.py status <段> <base> | games-sha <段> <base>   進み / 記録の指紋 (勝敗を出さない)
  lt_match.py verdict <段> <base> <sha256>        終わったあとの点検をコミットしてから 1 回だけ

<base> = 置き場: bin/binbo-shogi, bin/lmp-avx2, eval/nn.bin, positions_24.txt, ref/, work/<段>/。標準ライブラリだけ。
1 組 = 同じ出だし (種から決まる 6 手) で先後を入れ替えた 2 局 = 1 プロセス = 1 つの記録。続きからの区切りも組。
途中のログに出すのは, 済んだ組の数・時刻・続けるか止めるかだけ。
"""
import contextlib
import fcntl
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
ARM, BASE = 8, 16
GATE_NODES, GATE_HASH, GATE_SEED = 400000, 64, 34009000   # 門だけ: Task 340 の照らしの元と同じ固定ノード
FUTILITY = -5.0                                    # st の 1・2 回目: 点推定 (Elo) がこれより下なら止める
TAIL_S, MIN_WINDOW_S = 2400, 3600                  # 最後の組が終わるまでの余裕 (手数の上限まで指した組の読み 2 × (320 − 6) = 628 回 × 3 秒 = 31 分 24 秒に, 起動の分), 1 回の起動で配る時間の下限
FINAL_S = 96 * 3600                                # 最初の起動からこの時間が過ぎたら, そこまでの組で最後の回として判定する
MAX_BAD = 5
SPLIT_NPS = 330000                                 # st の記述だけ: 1 組の速さで枠の種類を分ける (コアを分け合う枠 約 23 万, 独り占めの枠 約 41 万ノード/秒, Task 340 の記録)
MAX_SMOKE_SD = 0.42                                # st の試しの 40 組の得点の標準偏差がこれを越えたら始めない
MT_MARGIN, MT_Z = -20.0, 1.645                     # mt: 片側 95% の下の端がこの Elo を越えれば「大きく弱くなっていない」
STAGES = dict(
    st=dict(MS=3000, THREADS=1, HASH=64, SEED0=34200000, SEED_TRIAL=34209000,          # 本番 34200000〜34203599, 試し 34209000〜34209039
            LOOKS=(1200, 2400, 3600), BOUNDS=(3.469, 2.455, 2.005), MIN_PAIRS=2400,     # O'Brien–Fleming 型, 両側 5% (Task 340 と同じ線)
            CPUS=[str(c) for c in (*range(1, 28), *range(29, 42))], MIN_PPH=110, NODES_RANGE=(0.65e6, 1.8e6)),
    mt=dict(MS=1000, THREADS=12, HASH=1024, SEED0=34210000, SEED_TRIAL=34219000,       # 本番 34210000〜34210299, 試し 34219000〜34219003
            LOOKS=(300,), BOUNDS=(MT_Z,), MIN_PAIRS=240,
            CPUS=["1-6,29-34", "7-12,35-40", "15-20,43-48", "21-26,49-54"], MIN_PPH=30, NODES_RANGE=(1.0e6, 2.0e7)))   # Task 335 と同じ 4 盤


def use(stage):
    if stage not in STAGES:
        raise SystemExit(f"LT_STAGE {stage}")
    globals().update(STAGES[stage], STAGE=stage)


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
    """(進行役の印, 値, go の行, USI の設定の列)。gate = Task 340 と同じ固定ノード。"""
    if gate:
        return "nodes", GATE_NODES, f"go nodes {GATE_NODES}", lambda v: [f"USI_Hash={GATE_HASH}", f"BinboLmpB={v}"]
    return "movetime", MS, f"go btime 0 wtime 0 byoyomi {MS}", lambda v: [f"USI_Hash={HASH}", f"BinboLmpB={v}", f"Threads={THREADS}"]


def command(base, seed, gate=False):
    b = Path(base)
    kind, value, _go, opts = limit_of(gate)
    side = lambda x, v: [f"--{x}-bin", str(b / "bin/lmp-avx2"), f"--{x}-eval", str(b / "eval"), *[y for o in opts(v) for y in (f"--{x}-opt", o)],
                         f"--{x}-{kind}", str(value)]
    return [str(b / "bin/binbo-shogi"), "yane-vs-yane-ex", *side("a", ARM), *side("b", BASE), "--seed", str(seed), "--games", "2",
            "--opening-plies", "6", "--max-plies", "320", "--isready-each-game", "1"]


def parse(path, seed, gate=False):
    """1 組の記録。形・設定が登録と違えば ValueError。{score, rows}"""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    _k, _v, go, opts = limit_of(gate)
    ex = lambda v: ",".join(opts(v)).replace("=", ":")
    for want in (f" seed={seed} max_games=2 opening_plies=6 max_plies=320 isready_each_game=1",
                 f"extra_a=[{ex(ARM)}] extra_b=[{ex(BASE)}] go_a='{go}' go_b='{go}'"):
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
            log(f"LT_PAIR_FAILED pair={i} try={k} why={e}")
            part.replace(f"{out}.failed{k}-{time.time_ns()}")
            continue
        part.replace(out)
        Path(f"{out}.part").unlink(missing_ok=True)
        return True
    Path(f"{out}.bad").write_text("")
    Path(f"{out}.part").unlink(missing_ok=True)
    return False


def play_many(base, d, todo, seed0, cpus, may_start, gate=False):
    """todo の順に配る。may_start(i) が偽になったら配るのをやめる。配った組は最後まで指す。前の起動で配って途中だった組は, 印にある同じ枠が先に指し直す。"""
    q, mutex, count = queue.Queue(), threading.Lock(), [0]
    again = {str(c): [] for c in cpus}
    for i in todo:
        p = Path(f"{pair_path(d, i)}.part")
        c = p.read_text() if p.exists() else ""
        if p.exists() and c not in again:                # 印が壊れている, または済んだ記録の方が壊れていた: 前の枠が分からない
            log(f"LT_SLOT_UNKNOWN pair={i}")
        again[c].append(i) if c in again else q.put(i)
    errs = []

    def worker(cpu):
        while not errs:
            with mutex:                                 # 配る順 = 番号の順
                try:
                    i = again[str(cpu)].pop(0) if again[str(cpu)] else q.get_nowait()
                except queue.Empty:
                    return
                if not may_start(i):
                    return
                Path(f"{pair_path(d, i)}.part").write_text(str(cpu))   # 配った印と枠 (続きから流すとき, ここまでは必ず, 同じ枠で埋める)
            try:
                play(base, d, i, seed0 + i, cpu, *([True] if gate else []))
            except Exception as e:                       # noqa: BLE001  道具の失敗は全部止める
                errs.append(repr(e))
                return
            with mutex:
                count[0] += 1
                if count[0] % 50 == 0:
                    log(f"LT_PROGRESS pairs_now={count[0]}")
                if len(list(Path(d).glob("*.bad"))) > MAX_BAD:
                    errs.append("too many bad pairs")

    ts = [threading.Thread(target=worker, args=(c,)) for c in cpus]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errs:
        log(f"LT_ABORT {errs[0][:200]}")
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
        raise SystemExit("LT_HOLES 配った組がそろっていない")
    return sorted(ok), sorted(bad)


def look_stat(scores):
    m, s = st.mean(scores), st.stdev(scores)
    se = s / math.sqrt(len(scores))
    return dict(n=len(scores), mean=m, sd=s, se=se, z=(m - 0.5) / se if se > 0 else math.copysign(math.inf, m - 0.5) if m != 0.5 else 0.0, elo=elo(m))


def word_at(stat, bound, last):
    """この見る所の語。None なら続ける。"""
    if STAGE == "mt":                                    # 1 回だけ見る。2 つの条件が両方当たれば (標準偏差が 0.151 より小さいとき。実際の約 0.3 では起きない) WEAKER
        lo = elo(stat["mean"] - MT_Z * stat["se"])
        return "WEAKER" if stat["z"] <= -MT_Z else "NOT_MUCH_WEAKER" if lo > MT_MARGIN else "UNCLEAR"
    if stat["z"] >= bound:
        return "STRONGER"
    if stat["z"] <= -bound:
        return "WEAKER"
    if last:
        return "INDISTINGUISHABLE"
    return "NOT_STRONGER" if stat["elo"] < FUTILITY else None


def scores_upto(d, ok, n_index):
    return [parse(pair_path(d, i), SEED0 + i)["score"] for i in ok if i < n_index]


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
        raise SystemExit("LT_TOO_MANY_BAD この回は判定に使わない")


def over_time(d, ok):
    """1 局・片側の 1 手の時間の平均が指定の 1.02 倍を越えた数 (長い停滞の印。側も勝敗も出さない)。"""
    return sum(float(r[x]) > MS * 1.02 for i in ok for r in parse(pair_path(d, i), SEED0 + i)["rows"] for x in (10, 14))


def evaluate(d, k, n_dispatched):
    n, bound, last = plan_of(k, n_dispatched)
    ok, _bad = prefix(d, n)
    s = look_stat(scores_upto(d, ok, n))
    return word_at(s, bound, last), s, bound, last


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
            raise SystemExit(f"LT_SHA_DIFFERS {p.name}")
    for q in (b / "bin", b / "eval"):
        for n in ("engine_options.txt", "eval_options.txt"):
            if (q / n).exists():
                raise SystemExit(f"LT_OPTION_FILE {q.name}/{n}")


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
            raise SystemExit("LT_ALREADY_RUNNING")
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
            if json.loads((w / n).read_text())["tool"] != tool_sha():
                raise ValueError
        except (OSError, ValueError, KeyError):
            raise SystemExit(f"LT_NOT_READY {n}")


def pairs_per_hour(base):
    return json.loads((workdir(base) / "SMOKE_OK").read_text())["pairs_per_hour"]


def run(base, free_by, cpus=None, now=time.time):
    cpus = cpus or CPUS
    w = workdir(base)
    d = w / "games"
    if (w / "END.json").exists() or (w / "verdict.json").exists():
        raise SystemExit("LT_ENDED もう終わっている")
    check_files(base)
    ready(base)
    if STAGE == "mt":                                    # st の答えが STRONGER のときだけ
        try:
            if json.loads((Path(base) / "work/st/verdict.json").read_text())["word"] != "STRONGER":
                raise ValueError
        except (OSError, ValueError, KeyError):
            raise SystemExit("LT_MT_NOT_ALLOWED st が STRONGER でない")
    d.mkdir(parents=True, exist_ok=True)
    sf = w / "START.json"
    if sf.exists():
        if json.loads(sf.read_text())["tool"] != tool_sha():
            raise SystemExit("LT_TOOL_CHANGED")
        check_bad(d)
        for p in sorted(d.glob("p*.tsv")):               # 急に止まって壊れた記録は指し直す
            try:
                parse(p, SEED0 + index_of(p))
            except (ValueError, IndexError) as e:
                log(f"LT_RECORD_BROKEN pair={index_of(p)} why={type(e).__name__}")
                Path(f"{p}.part").touch()                # 途中の組と同じ扱い (枠は分からない)
                p.replace(f"{p}.failed0-{time.time_ns()}")
    closing = sf.exists() and now() >= json.loads(sf.read_text())["final_by"] and not any(d.glob("*.part"))   # 指す組が無く, 閉じるだけ
    if not closing and mem_available_gb() < 40:
        raise SystemExit(f"LT_MEMORY {mem_available_gb():.0f}GB")
    if cpus == CPUS:                                     # 再起動のあとの続きでも, 枠の置き方を毎回照らす
        check_cpus(cpus)
        check_layout(cpus)
    if not sf.exists():
        if any(d.iterdir()):
            raise SystemExit("LT_GAMES_WITHOUT_START")
        if pairs_per_hour(base) < MIN_PPH:
            raise SystemExit(f"LT_TOO_SLOW {pairs_per_hour(base):.0f} 組/時。始めずに報告する")
        t = now()
        if window(t, free_by, t + FINAL_S) is None:
            raise SystemExit("LT_TOO_LATE 組を配る時間が 1 時間に足りない")
        write_json(sf, dict(tool=tool_sha(), stage=STAGE, start=t, final_by=t + FINAL_S))
    final_by = json.loads(sf.read_text())["final_by"]
    until = window(now(), free_by, final_by)
    if until is None:
        raise SystemExit("LT_TOO_LATE 組を配る時間が 1 時間に足りない")
    with open(w / "starts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(at=time.strftime("%F %T%z"), boot_id=boot_id(), until=until)) + "\n")
    log(f"LT_START dispatch_until={time.strftime('%F %T%z', time.localtime(until))} have={len(list(d.glob('p*.tsv')))} boot_id={boot_id()}")
    for k in range(1, len(LOOKS) + 1):
        seen = [index_of(p) for p in d.glob("p*")]
        top = max(seen, default=-1)                      # 前の起動で配った最後の組。そこまでは締め切りのあとでも埋める
        todo = [i for i in range(LOOKS[k - 1]) if not pair_path(d, i).exists() and not Path(f"{pair_path(d, i)}.bad").exists()]
        play_many(base, d, todo, SEED0, cpus, lambda i: i <= top or now() < until)
        check_bad(d)
        ok, bad = prefix(d, LOOKS[k - 1])
        n = len(ok) + len(bad)
        if n < LOOKS[k - 1] and now() < final_by:        # この回の空き時間が終わった: 何も見ずに抜ける
            log(f"LT_PAUSED pairs={n}")
            return
        if too_few(k, n):
            write_json(w / "END.json", dict(look=k, dispatched=n, too_few=True, tool=tool_sha(), at=time.strftime("%F %T%z")))
            log(f"LT_TOO_FEW pairs={n} 語は出さない")
            log(f"LT_ALL_DONE looks={k}")
            return
        word, _s, _b, last = evaluate(d, k, n)
        stop = word is not None
        log(f"LT_LOOK k={k} {'STOP' if stop else 'CONTINUE'} pairs={n} bad={len(bad)} over_time={over_time(d, ok)}")
        if stop:
            write_json(w / "END.json", dict(look=k, dispatched=n, tool=tool_sha(), at=time.strftime("%F %T%z")))
            log(f"LT_ALL_DONE looks={k}")
            return


def verdict(base, want):
    w = workdir(base)
    d = w / "games"
    if (w / "verdict.json").exists():
        raise SystemExit("LT_VERDICT_EXISTS 判定は 1 回だけ")
    end = json.loads((w / "END.json").read_text())
    if end["tool"] != tool_sha():
        raise SystemExit("LT_TOOL_CHANGED")
    check_bad(d)
    if end.get("too_few") or too_few(end["look"], end["dispatched"]):
        raise SystemExit("LT_TOO_FEW 組が足りないので語を出さない")
    if games_sha(d) != want:
        raise SystemExit("LT_GAMES_SHA_DIFFERS")
    r = summarize(d, end["look"], end["dispatched"])
    write_json(w / "verdict.json", r)
    print("LT_VERDICT", json.dumps(r, ensure_ascii=False, indent=1))


def pair_nps(p):
    nd, t = (sum(int(r[m]) * float(r[c]) for r in p["rows"] for m, c in x) for x in (((7, 9), (11, 13)), ((7, 10), (11, 14))))
    return nd / t * 1000


def summarize(d, look, n):
    for k in range(1, look):                             # 前の見る所が「続ける」だったことを数え直して照らす
        if evaluate(d, k, n)[0] is not None:
            raise SystemExit(f"LT_LOOK_MISMATCH {k}")
    word, s, bound, _last = evaluate(d, look, n)
    if word is None:
        raise SystemExit("LT_LOOK_MISMATCH last")
    ok, bad = prefix(d)
    ps = [parse(pair_path(d, i), SEED0 + i) for i in ok if i < plan_of(look, n)[0]]
    rows = [r for p in ps for r in p["rows"]]

    def side(m, dep, nod, ms):
        mv = sum(int(r[m]) for r in rows)
        nd, t = sum(int(r[m]) * float(r[nod]) for r in rows), sum(int(r[m]) * float(r[ms]) for r in rows)
        return dict(nps=nd / t * 1000, ms_per_move=t / mv, depth=sum(int(r[m]) * float(r[dep]) for r in rows) / mv, nodes=nd / mv)
    a, b = side(7, 8, 9, 10), side(11, 12, 13, 14)
    col = {c: elo(st.mean({"win": 1, "draw": .5, "loss": 0}[r[3]] for r in rows if r[1] == c)) for c in ("black", "white")}
    parts = {}
    for name, keep in (("slow_slots", lambda v: v < SPLIT_NPS), ("fast_slots", lambda v: v >= SPLIT_NPS)) if STAGE == "st" else ():
        g = [p for p in ps if keep(pair_nps(p))]
        mv, nd = (sum(f(r) for p in g for r in p["rows"]) for f in (lambda r: int(r[7]) + int(r[11]), lambda r: int(r[7]) * float(r[9]) + int(r[11]) * float(r[13])))
        q = look_stat([p["score"] for p in g]) if len(g) > 1 else None
        parts[name] = dict(pairs=len(g), nodes_per_move=nd / mv if mv else None, elo=q and q["elo"], se_elo=q and elo(.5 + q["se"]))
    reasons = {}
    for r in rows:
        reasons[r[4]] = reasons.get(r[4], 0) + 1
    lo, hi = elo(s["mean"] - bound * s["se"]), elo(s["mean"] + bound * s["se"])
    width = dict(lower95_one_sided=lo, two_sided_90=[lo, hi]) if STAGE == "mt" else dict(ci95_sequential=[lo, hi])
    return dict(word=word, look=look, line=bound, bad_pairs=len(bad), **s, **width,
                wdl=[sum(r[3] == x for r in rows) for x in ("win", "draw", "loss")], arm=a, base=b, nps_ratio=a["nps"] / b["nps"], move_time_ratio_base_over_arm=b["ms_per_move"] / a["ms_per_move"],
                arm_as_black_elo=col["black"], arm_as_white_elo=col["white"], by_slot_speed=parts, reasons=reasons, plies=st.mean(int(r[5]) for r in rows),
                at=time.strftime("%F %T%z"))


# ---------------------------------------------------------------- 門と試し
def probe_key(path):
    ks = ("position", "bestmove", "score", "nodes", "depth", "n_info", "info_sha")
    recs = [json.loads(x) for x in Path(path).read_text().splitlines()]
    if recs[0]["engine_sha256"] != ENGINE_SHA or recs[0]["nn_sha256"] != EVAL_SHA or recs[-1].get("engine_rc") != 0:
        raise SystemExit(f"LT_GATE_NG {Path(path).name}")
    return recs[0]["options"], [[r[k] for k in ks] for r in recs if r["kind"] == "pos"]


def probes(base, out, cpu):
    tool = Path(__file__).resolve().parents[2] / "tools/yaneuraou_win/usi_probe.py"
    if sha(Path(base) / "positions_24.txt") != POS24_SHA:
        raise SystemExit("LT_SHA_DIFFERS positions_24.txt")
    for v in (BASE, ARM):
        subprocess.run([sys.executable, str(tool), "--engine", str(Path(base) / "bin/lmp-avx2"), "--eval-dir", str(Path(base) / "eval"),
                        "--positions", str(Path(base) / "positions_24.txt"), "--nodes", str(GATE_NODES), "--threads", "1", "--hash", str(GATE_HASH),
                        "--cpu", str(cpu), "--preset", "judge", "--opt", "PvInterval=0", "--opt", f"BinboLmpB={v}", "--out", str(Path(out) / f"b{v}.jsonl"),
                        "--tag", f"b{v}"], check=True, stdout=subprocess.DEVNULL)


def trial(base, d, n, cpus, gate=False):
    d.mkdir(parents=True)
    t = time.time()
    play_many(base, d, list(range(n)), GATE_SEED if gate else SEED_TRIAL, cpus, lambda i: True, gate)
    ok, bad = prefix(d)
    if bad or len(ok) != n:
        raise SystemExit("LT_TRIAL_NG")
    return time.time() - t


def gate(base, cpus=None):
    check_files(base)
    o = workdir(base) / f"gate_{time.strftime('%Y%m%d-%H%M%S')}"
    o.mkdir(parents=True)
    probes(base, o, 1 if cpus is None else cpus[0])
    ref = Path(base) / "ref"
    for v in (BASE, ARM):
        a, b = probe_key(ref / f"b{v}.jsonl"), probe_key(o / f"b{v}.jsonl")
        if a != b or len(a[1]) != 24:
            raise SystemExit(f"LT_GATE_NG 読みが母艦と違う b{v}")
    trial(base, o / "pairs", 4, [1, 2, 3, 4] if cpus is None else cpus[:4], True)
    for i in range(4):
        x, y = (parse(pair_path(q, i), GATE_SEED + i, True) for q in (ref / "pairs", o / "pairs"))
        if same_key(x) != same_key(y):
            raise SystemExit(f"LT_GATE_NG 試しの組が母艦と違う {i}")
    write_json(workdir(base) / "GATE_OK", dict(tool=tool_sha(), at=time.strftime("%F %T%z")))
    log("LT_GATE_OK reads=48/48 pairs=4/4")


def cpu_set(text):
    return {c for x in str(text).split(",") for a, _, b in (x.partition("-"),) for c in range(int(a), int(b or a) + 1)}


def check_cpus(cpus):
    """play と同じ taskset で, 子が本当に指定の CPU だけを持つか。枠どうしが重ならないか。"""
    for c in cpus:
        got = subprocess.run(["taskset", "-c", str(c), sys.executable, "-c", "import os; print(*sorted(os.sched_getaffinity(0)))"], capture_output=True, text=True).stdout
        if {int(x) for x in got.split()} != cpu_set(c):
            raise SystemExit(f"LT_SMOKE_CPUS {c} -> {got.strip()}")
    if len(set().union(*map(cpu_set, cpus))) != sum(len(cpu_set(c)) for c in cpus):
        raise SystemExit("LT_SMOKE_CPUS 枠が重なっている")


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
                raise SystemExit(f"LT_SMOKE_LAYOUT 盤 {c} が 1 つのソケットの物理コア 6 個でない")
    else:
        use_ = {int(c) for c in cpus}
        shared = sum(len(topo(c)[0] & use_) > 1 for c in use_)
        if shared != 26 or len(use_) != 40:
            raise SystemExit(f"LT_SMOKE_LAYOUT コアを分け合う枠が {shared} (登録は 26)")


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
        raise SystemExit(f"LT_SMOKE_NG memory_low={low[0]:.1f}GB")
    if len(cpus) >= 30 and sd > MAX_SMOKE_SD:
        raise SystemExit(f"LT_SMOKE_SD pair_sd={sd:.3f} 力が足りない見込み。始めずに報告する")
    if not NODES_RANGE[0] <= nodes / moves <= NODES_RANGE[1] or ms / moves > MS * 1.02:
        raise SystemExit(f"LT_SMOKE_DEPTH nodes_per_move={nodes / moves:.0f} ms_per_move={ms / moves:.0f} 読みの量か時間が見込みと違う。始めずに報告する")
    boards = [side_reads(r) for r in recs]
    if STAGE == "mt" and bad_sides(boards):              # 盤が少ないので, 平均に隠れないよう 1 盤ずつ・側ごとに
        raise SystemExit(f"LT_SMOKE_BOARD boards={bad_sides(boards)} 読みの量か時間が見込みと違う盤がある。始めずに報告する")
    low_nodes, high_nodes = (f(sum(nd for nd, _ in b) / 2 for b in boards) for f in (min, max))
    pph = 3600e3 * len(cpus) ** 2 / pair_ms
    write_json(workdir(base) / "SMOKE_OK", dict(tool=tool_sha(), pairs_per_hour=pph, at=time.strftime("%F %T%z")))
    log(f"LT_SMOKE_OK slots={len(cpus)} wall_s={wall:.0f} nps_per_slot={nodes / ms * 1000:.0f} nodes_per_move={nodes / moves:.0f} (枠ごと {low_nodes:.0f}〜{high_nodes:.0f}) ms_per_move={ms / moves:.0f} cpus=ok "
        f"pairs_per_hour={pph:.0f} memory_low={low[0]:.1f}GB pair_sd={sd:.3f}")


def status(base):
    w = workdir(base)
    d = w / "games"
    print(json.dumps(dict(pairs=len(list(d.glob("p*.tsv"))), bad=len(list(d.glob("p*.bad"))), starts=(w / "starts.jsonl").read_text().splitlines()
                          if (w / "starts.jsonl").exists() else [], ended=(w / "END.json").exists(), boot_id=boot_id()), indent=1))


# ---------------------------------------------------------------- 模擬と自己テスト
def simulate(true_elo, sd, n_total, trials, rng):
    """組の得点を正規で近似した歩み。n_total が最後の回に届かなければ締め切りで終わる場合。"""
    mu = 1 / (1 + 10 ** (-true_elo / 400))
    marks = [n for n in LOOKS if n <= n_total]
    if n_total < LOOKS[-1]:                              # 締め切り。ちょうど回の境なら, 同じ組を最後の回の線でもう一度見る
        marks.append(n_total)
    cnt, pairs = {}, 0
    for _ in range(trials):
        tot, prev = 0.0, 0
        for k, n in enumerate(marks, 1):
            tot += rng.gauss((n - prev) * mu, sd * math.sqrt(n - prev))
            prev = n
            _n, bound, last = plan_of(k, n_total)
            m = tot / n
            wd = word_at(dict(z=(m - .5) / (sd / math.sqrt(n)), elo=elo(m), mean=m, se=sd / math.sqrt(n)), bound, last)
            if wd:
                cnt[wd] = cnt.get(wd, 0) + 1
                pairs += n
                break
    return {k: v / trials for k, v in cnt.items()}, pairs / trials


def sim():
    rng = random.Random(342)
    use("st")
    for n, sd in ((3600, 0.305), (3600, 0.33), (2600, 0.305)):
        print(f"st n_max={n} sd={sd} se_elo={elo(.5 + sd / math.sqrt(n)):.2f}")
        for e in (-20, -10, 0, 5, 10, 14, 20):
            r, p = simulate(e, sd, n, 40000, rng)
            print(f"  true={e:+d}", " ".join(f"{k}={r.get(k, 0):.3f}" for k in ("STRONGER", "WEAKER", "NOT_STRONGER", "INDISTINGUISHABLE")), f"pairs={p:.0f}")
    use("mt")
    for sd in (0.305, 0.334):
        print(f"mt n={LOOKS[0]} sd={sd} se_elo={elo(.5 + sd / math.sqrt(LOOKS[0])):.2f}")
        for e in (-40, -30, -20, -10, 0, 5, 10, 20):
            r, _p = simulate(e, sd, LOOKS[0], 40000, rng)
            print(f"  true={e:+d}", " ".join(f"{k}={r.get(k, 0):.3f}" for k in ("NOT_MUCH_WEAKER", "UNCLEAR", "WEAKER")))
    use("st")
    print("st n_max=2400 sd=0.305 (回の境ちょうどの締め切り)", *(f"{e:+d}:{simulate(e, .305, 2400, 40000, rng)[0].get('STRONGER', 0):.3f}" for e in (0, 5, 10, 14, 20)))


def fake(path, seed, a, b, lmp=ARM, ms=("900.0", "1000.0")):
    row = lambda g, c, r: "\t".join([str(g), c, str(seed + 5), r, "no_legal_moves", "120", "9.0", "57", "17.0", "370000.0", ms[0], "57", "17.0", "370000.0",
                                     ms[1], "0", "0", "0", "0.0", "continue", "7g7f"])
    path.write_text(f"yane-vs-yane-ex x seed={seed} max_games=2 opening_plies=6 max_plies=320 isready_each_game=1\n"
                    f"yane_options=.. extra_a=[USI_Hash:{HASH},BinboLmpB:{lmp},Threads:{THREADS}] extra_b=[USI_Hash:{HASH},BinboLmpB:16,Threads:{THREADS}] go_a='go btime 0 wtime 0 byoyomi {MS}' go_b='go btime 0 wtime 0 byoyomi {MS}'\n"
                    + row(1, "black", a) + "\n" + row(2, "white", b) + "\nelapsed_ms=1.0\nstatus=ok\n")


def selftest():
    import tempfile
    global MIN_PAIRS, LOOKS, BOUNDS, FUTILITY, play, check_files, ready, mem_available_gb, pairs_per_hour
    c = command("/b", 7)
    assert c[c.index("--a-opt") + 3] == "BinboLmpB=8" and c[c.index("--b-opt") + 3] == "BinboLmpB=16" and c[-1] == "1"
    assert c[c.index("--a-movetime") + 1] == c[c.index("--b-movetime") + 1] == "3000" and c.count("Threads=1") == 2 and "--a-nodes" not in c
    c = command("/b", 7, True)
    assert c[c.index("--a-nodes") + 1] == c[c.index("--b-nodes") + 1] == "400000" and "--a-movetime" not in c and not any("Threads" in x for x in c)
    use("mt")                                            # mt の語
    c = command("/b", 7)
    assert c.count("Threads=12") == 2 and c[c.index("--b-movetime") + 1] == "1000" and all(len(x.split(",")) == 2 for x in CPUS)
    m = lambda e, se: dict(mean=1 / (1 + 10 ** (-e / 400)), se=se, z=(1 / (1 + 10 ** (-e / 400)) - .5) / se)
    assert [word_at(m(e, .0176), MT_Z, True) for e in (10, 1, -5, -19, -22, -40)] == ["NOT_MUCH_WEAKER", "NOT_MUCH_WEAKER", "UNCLEAR", "UNCLEAR", "WEAKER", "WEAKER"]
    both = look_stat([.25] * 59 + [.5] * 200 + [.75] * 41)   # 下の端 > −20 と z ≤ −1.645 が両方当たる得点の列
    assert elo(both["mean"] - MT_Z * both["se"]) > MT_MARGIN and both["z"] <= -MT_Z and word_at(both, MT_Z, True) == "WEAKER"
    assert cpu_set("1-6,29-34") == {*range(1, 7), *range(29, 35)} and len(set().union(*map(cpu_set, CPUS))) == 48
    # 線の境: 下の端は得点率で引いてから Elo にする。この列は −20.005 で UNCLEAR (Elo どうしで引くと −19.995 になる)
    assert word_at(look_stat([0.] * 63 + [.25] * 30 + [.5] * 112 + [.75] * 29 + [1.] * 66), MT_Z, True) == "UNCLEAR"
    xeon = lambda c: (frozenset({c % 28, c % 28 + 28}), c % 28 // 14)      # 14 コアのソケットが 2 つ, k と k+28 が同じコア
    other = lambda c: (frozenset({c // 2 * 2, c // 2 * 2 + 1}), c // 28)   # 番号の付き方が変わった場合
    for stage in ("mt", "st"):
        use(stage)
        check_layout(CPUS, xeon)
        try:
            check_layout(CPUS, other)
            raise AssertionError("wrong layout accepted")
        except SystemExit as e:
            assert "LT_SMOKE_LAYOUT" in str(e)
    use("mt")
    ok_side = (2e6, 1000.0)                              # mt の試しは盤ごと・側ごとに見る: 1 盤だけ読みが少ない・時間が長いのも止める
    assert not bad_sides([(ok_side, ok_side)] * 4) and bad_sides([(ok_side, ok_side)] * 3 + [(ok_side, (0.5e6, 1000.0))]) and bad_sides([((2e6, 1100.0), ok_side)])
    r0, _ = simulate(MT_MARGIN, .305, 300, 20000, random.Random(3))
    assert r0["NOT_MUCH_WEAKER"] < 0.06, r0
    with tempfile.TemporaryDirectory() as t:             # st が STRONGER でなければ mt は流せない
        keep = (check_files, ready, mem_available_gb)
        check_files, ready, mem_available_gb = (lambda base: None), (lambda base: None), (lambda: 99)
        try:
            for w in (None, "INDISTINGUISHABLE"):
                if w:
                    (Path(t) / "work/st/st").mkdir(parents=True)
                    write_json(Path(t) / "work/st/verdict.json", dict(word=w))
                try:
                    run(t, 1e12)
                    raise AssertionError("mt ran without st STRONGER")
                except SystemExit as e:
                    assert "LT_MT_NOT_ALLOWED" in str(e)
        finally:
            check_files, ready, mem_available_gb = keep
    use("st")
    assert abs(elo(0.5)) < 1e-9 and elo(0.6) > 0
    # 語の規則
    s = lambda z, e: dict(z=z, elo=e)
    assert word_at(s(3.5, 20), 3.469, False) == "STRONGER" and word_at(s(3.4, 20), 3.469, False) is None
    assert word_at(s(-3.5, -30), 3.469, False) == "WEAKER" and word_at(s(-1, -5.1), 3.469, False) == "NOT_STRONGER"
    assert word_at(s(-1, -5.1), 2.005, True) == "INDISTINGUISHABLE" and word_at(s(2.1, 9), 2.005, True) == "STRONGER"
    s2 = look_stat([.5 - .0133 - .305] * 1200 + [.5 - .0133 + .305] * 1200)   # 2,400 組目と締め切りが重なったら, 先に 2 回目の線と −5 の止めで見る (最後の回の線なら WEAKER)
    assert -2.455 < s2["z"] < -2.005 and plan_of(2, 2400) == (2400, 2.455, False) and word_at(s2, *plan_of(2, 2400)[1:]) == "NOT_STRONGER" and word_at(s2, 2.005, True) == "WEAKER"
    assert plan_of(3, 2400) == (2400, 2.005, True)
    assert plan_of(1, 1200) == (1200, 3.469, False) and plan_of(2, 1500) == (1500, 2.005, True) and plan_of(3, 3600) == (3600, 2.005, True)
    assert window(0, 7 * 3600, FINAL_S) == 7 * 3600 - TAIL_S and window(0, 5000, FINAL_S) is None and window(0, 9e9, FINAL_S) == FINAL_S and window(FINAL_S, 0, FINAL_S) is not None
    r0, _ = simulate(0, .32, 3600, 20000, random.Random(1))
    assert r0["STRONGER"] < 0.03, r0
    r0, _ = simulate(0, .32, 2400, 20000, random.Random(2))
    assert r0["STRONGER"] < 0.03 and abs(sum(r0.values()) - 1) < 1e-9, r0
    r0, _ = simulate(10, .305, 2400, 20000, random.Random(4))
    assert 0.59 < r0["STRONGER"] < 0.65 and abs(sum(r0.values()) - 1) < 1e-9, r0
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        p = t / "p00000.tsv"
        fake(p, SEED0, "win", "draw")
        assert parse(p, SEED0)["score"] == 0.75
        for bad in (lambda: parse(p, SEED0 + 1), lambda: (fake(p, SEED0, "win", "loss", 16), parse(p, SEED0)),
                    lambda: (fake(p, SEED0, "win", "error"), parse(p, SEED0)),
                    lambda: (p.write_text(p.read_text().replace("status=ok", "status=incomplete")), parse(p, SEED0))):
            try:
                bad()
            except ValueError:
                continue
            raise AssertionError("bad record accepted")
    with tempfile.TemporaryDirectory() as t:
        fake(pair_path(t, 0), SEED0, "win", "loss", ms=("3070.0", "3001.0"))
        assert over_time(t, [0]) == 2
    with tempfile.TemporaryDirectory() as t:             # 二重の起動は断る
        with lock(t):
            try:
                with lock(t):
                    raise AssertionError("two holders")
            except SystemExit:
                pass
    # 子が信号で落ちたら使えない組に数えない
    with tempfile.TemporaryDirectory() as t:
        real = subprocess.run
        subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, -9)
        try:
            play("/b", Path(t), 0, 1, 1)
            raise AssertionError("signal accepted")
        except RuntimeError:
            assert not list(Path(t).glob("*.bad"))
        finally:
            subprocess.run = real
    with tempfile.TemporaryDirectory() as t:             # 途中だった組は, 前と同じ枠が指し直す
        real, got = play, {}
        play = lambda base, d, i, seed, cpu: got.__setitem__(i, cpu)
        try:
            for i, c in ((0, "5"), (1, "7"), (2, "9"), (3, "")):   # 3 は印が空: LT_SLOT_UNKNOWN を残して空いた枠で
                Path(f"{pair_path(t, i)}.part").write_text(c)
            with contextlib.redirect_stdout(io.StringIO()) as o:
                play_many("/b", t, range(6), 0, ["9", "7", "5"], lambda i: True)
            assert o.getvalue().count("LT_SLOT_UNKNOWN") == 1 and "LT_SLOT_UNKNOWN pair=3" in o.getvalue()
            assert sorted(got) == list(range(6)) and [got[i] for i in range(3)] == ["5", "7", "9"], got
        finally:
            play = real
    # 流れ全体 (偽の対局): 途中で落ちる → 続きから, 締め切り, 判定は 1 回だけ, ログに勝敗が出ない
    keep_b, keep_f = BOUNDS, FUTILITY
    save = (MIN_PAIRS, LOOKS, play, check_files, ready, mem_available_gb, pairs_per_hour)
    LOOKS = (30, 60, 90)
    check_files = ready = lambda base: None
    mem_available_gb = lambda: 99
    pairs_per_hour = lambda base: 100
    stdout, quiet = sys.stdout, io.StringIO()
    try:
        sys.stdout = quiet
        for case in ("full", "deadline", "crash", "lose", "crash2", "crash3", "broken", "few", "bad", "pause"):
            with tempfile.TemporaryDirectory() as t:
                t = Path(t)
                MIN_PAIRS = 25 if case == "few" else 5
                BOUNDS, FUTILITY = ((99, 99, 2.005), -1e9) if case in ("crash2", "crash3", "broken", "pause") else (keep_b, keep_f)
                boom = {"crash": 12, "crash2": 40, "crash3": 70, "broken": 40}.get(case)
                pairs_per_hour = lambda base: 100
                clock, n_played = [1000.0], [0]

                def fake_play(base, d, i, seed, cpu):
                    n_played[0] += 1
                    clock[0] += 20000 if case in ("deadline", "crash", "few") else 600 if case == "pause" else 1
                    if n_played[0] == boom:
                        raise RuntimeError("boom")
                    rng = random.Random(i)
                    pr = 0.30 if case == "lose" else 0.55
                    out = pair_path(d, i)
                    Path(f"{out}.part").unlink()
                    if case == "bad" and 3 <= i <= 8:
                        Path(f"{out}.bad").write_text("")
                        return False
                    fake(out, seed, *("win" if rng.random() < pr else "loss" for _ in range(2)), ms=("1800.0", "2000.0") if i % 3 == 0 else ("900.0", "1000.0"))   # 3 組に 1 つは遅い枠
                    return True
                play = fake_play
                with contextlib.suppress(SystemExit):      # 遅すぎれば始めない (START.json もできない)
                    run(t, 1000 + 200 * 3600, cpus=[1], now=lambda: clock[0])
                    raise AssertionError("started too slow")
                assert not (t / "work/st/START.json").exists()
                pairs_per_hour = lambda base: 400
                go = lambda free=1000 + 200 * 3600: run(t, free, cpus=[1, 2, 3], now=lambda: clock[0])
                if case == "bad":                         # 使えない組が 6 つ: 締め切りのあとに打ち直しても終わりまで行かない
                    for _ in range(3):
                        try:
                            go()
                            raise AssertionError("went on with 6 bad pairs")
                        except SystemExit:
                            clock[0] += 97 * 3600
                    assert not (t / "work/st/END.json").exists()
                    continue
                if case == "pause":                       # 2 時間 30 分ずつの空き時間に分けて最後まで。間に語も線も出ない
                    with contextlib.suppress(SystemExit):
                        go(clock[0] + TAIL_S + MIN_WINDOW_S - 1)
                        raise AssertionError("window too short")
                    assert not (t / "work/st/START.json").exists()
                    n_go = 0
                    with tempfile.TemporaryDirectory() as t2:   # 締め切りのあと, 指す組が無ければメモリが足りなくても閉じる
                        keep_clock = clock[0]
                        run(t2, clock[0] + 9000, cpus=[1, 2, 3], now=lambda: clock[0])
                        clock[0] += 97 * 3600
                        mem_available_gb = lambda: 1
                        g = pair_path(Path(t2) / "work/st/games", 2)
                        whole = g.read_text()
                        g.write_text("")                  # 済んだ記録が壊れていれば指し直しになるので, メモリが足りなければ何度でも断る
                        for _ in range(2):
                            try:
                                run(t2, 0, cpus=[1, 2, 3], now=lambda: clock[0])
                                raise AssertionError("replayed a broken record without memory")
                            except SystemExit as e2:
                                assert "LT_MEMORY" in str(e2)
                        g.write_text(whole)
                        Path(f"{g}.part").unlink()
                        run(t2, 0, cpus=[1, 2, 3], now=lambda: clock[0])
                        assert (Path(t2) / "work/st/END.json").exists()
                        mem_available_gb, clock[0] = (lambda: 99), keep_clock
                    while not (t / "work/st/END.json").exists():
                        go(clock[0] + 9000)
                        clock[0] += 5 * 3600
                        n_go += 1
                        assert n_go < 20
                    assert n_go == len((t / "work/st/starts.jsonl").read_text().splitlines()) and n_go > 3 and "LT_PAUSED" in quiet.getvalue()
                try:
                    case == "pause" or go()
                except SystemExit as e:
                    assert boom and e.code == 5
                    if case == "broken":                  # 済んだ記録が空で残った → 指し直す
                        pair_path(t / "work/st/games", 3).write_text("")
                    clock[0] += 97 * 3600 if case == "crash" else 0    # 締め切りを過ぎてから再開: 配ってあった組だけ埋めて終わる
                    assert len(list((t / "work/st/games").glob("*.part"))) >= 1
                    if case == "crash":                    # 指し直す組があるので, 閉じるだけの起動でもメモリが要る
                        mem_available_gb = lambda: 1
                        try:
                            go()
                            raise AssertionError("replayed without memory")
                        except SystemExit as e2:
                            assert "LT_MEMORY" in str(e2)
                        mem_available_gb = lambda: 99
                    go()
                    assert len((t / "work/st/starts.jsonl").read_text().splitlines()) == 2
                end = json.loads((t / "work/st/END.json").read_text())
                if case in ("crash2", "crash3", "broken", "pause"):   # 2・3 回目の途中で止まっても最後まで行く
                    assert end["look"] == 3 and end["dispatched"] == 90, end
                if case in ("deadline", "crash"):
                    assert end["look"] == 1 and end["dispatched"] < 30, end
                if case == "lose":
                    assert end == {**end, "look": 1, "dispatched": 30}
                try:
                    go()
                    raise AssertionError("ran after the end")
                except SystemExit:
                    pass
                if case == "few":                         # 組が足りない回は, 正しい指紋でも語を出さない
                    assert end["too_few"] and end["dispatched"] < 25
                    try:
                        verdict(t, games_sha(t / "work/st/games"))
                        raise AssertionError("word with too few pairs")
                    except SystemExit:
                        assert not (t / "work/st/verdict.json").exists()
                    continue
                for want, ok in (("0" * 64, False), (games_sha(t / "work/st/games"), True), (games_sha(t / "work/st/games"), False)):
                    try:
                        verdict(t, want)
                        assert ok
                    except SystemExit:
                        assert not ok
                v = json.loads((t / "work/st/verdict.json").read_text())
                assert v["n"] == end["dispatched"] or v["n"] == LOOKS[end["look"] - 1]
                q = v["by_slot_speed"]
                assert q["slow_slots"]["pairs"] == len(range(0, v["n"], 3)) and q["slow_slots"]["pairs"] + q["fast_slots"]["pairs"] == v["n"] and q["slow_slots"]["nodes_per_move"] == 370000
                assert abs(v["nps_ratio"] - 1000 / 900) < 1e-9 and (case != "lose" or v["word"] in ("WEAKER", "NOT_STRONGER"))
        said = quiet.getvalue()
        assert "over_time=0" in said and "LT_LOOK k=1 STOP" in said and not any(x in said.split("LT_VERDICT")[0] for x in ("elo", "STRONGER", "win", "wdl")), said[:400]
    finally:
        sys.stdout = stdout
        MIN_PAIRS, LOOKS, play, check_files, ready, mem_available_gb, pairs_per_hour = save
        BOUNDS, FUTILITY = keep_b, keep_f
    print("LT_SELFTEST_OK")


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
            raise SystemExit("LT_USAGE")
    else:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
