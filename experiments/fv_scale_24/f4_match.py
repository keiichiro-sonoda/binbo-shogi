#!/usr/bin/env python3
"""Task 354 (reports/task354_fv_scale_24.md): 手の数で枝を刈る係数 B = 8 のやねうら王で, 評価値を割る数 FV_SCALE = 24 (腕) 対 20 (基準) の固定ノードの自己対局。
experiments/fv_scale_point/fs_match.py (Task 341) の写しを母艦用に直したもの。

  f4_match.py selftest                      計算の自己テスト (エンジンなし, 数秒)
  f4_match.py sim                           各語の出る率の模擬 (事前登録 §4 の表)
  f4_match.py make-ref <base> <前のエンジン> <cpu>  照らしの元を 1 回だけ作る (Task 340・344 で指したエンジンに B = 8 を送った 24 局面の読み)
  f4_match.py gate <base>                   指紋, 設定のファイル, 24 局面の読みが照らしの元と同じか (P コアと E コア), 試しの 1 組が P コアと E コアで同じか
  f4_match.py smoke <base>                  全部の枠で試しの組を合わせて 48 組 (速さ・メモリ・標準偏差だけを出す)
  f4_match.py run <base> <free_by の epoch> 本番。free_by は CPU を空ける時刻。続きからも同じ命令 (free_by は替えてよい。全体の締め切りは最初の起動で 1 回だけ決まる)
  gate・smoke・run の最後に CPU の一覧 (例 4-11,16-19) を足せる。既定は 4-11,16-23。最初の run は smoke と同じ一覧だけ。続きの run は替えてよい (固定ノードなので対局は変わらない)
  f4_match.py status <base>                 進み (勝敗を出さない)
  f4_match.py games-sha <base>              記録の指紋 (勝敗を出さない)
  f4_match.py verdict <base> <sha256>       終わったあとの点検をコミットしてから 1 回だけ

<base> = 置き場: bin/binbo-shogi, bin/yane-b8, eval/nn.bin, positions_24.txt, ref/, work/。標準ライブラリだけ。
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

ENGINE_SHA = "73a5f6b44dc9e096d03ab329750c2cb0f14ca22c1aa085eff333ca278b26025e"   # 母艦の本番用の作り方 + 係数 B = 8 (作る道具は公開していない)
REF_SHA = "cc088e5c094ee5849066e003acaa438403ca22c4d211053dc13f68cd4f5fbd56"      # Task 340・344 で指したエンジン (B は設定 BinboLmpB)
EVAL_SHA = "50052ad30c6c44563ddabbf08abd0c95b192a5c3fff7157743101bf5f690cb30"
HARNESS_SHA = "6891a7e82b89f0401e88bf9e5e05350f08429df4d9cd5d4346f7b428602390ba"
POS24_SHA = "afddc64e5adec68b6004bca717714e015943b1384f1e2fa79ca8b5dc5d9bd041"
ARM, BASE = 24, 20
NODES, HASH = 400000, 64
SEED0, SEED_TRIAL = 35600000, 35609000            # 本番 35600000〜35602399, 試し 35609000〜35609047
LOOKS = (800, 1600, 2400)                         # 組の数
BOUNDS = (3.469, 2.455, 2.005)                     # O'Brien–Fleming 型, 両側 5% (Task 333 と同じ)
FUTILITY = -5.0                                    # 1・2 回目: 点推定 (Elo) がこれより下なら止める
CPUS = [*range(4, 12), *range(16, 24)]             # 16 枠 (P コア側 8, E コア 8)。CPU 0〜3 は作者のデスクトップ, 12〜15 は GPU の仕事
SMOKE_PAIRS = 48
MIN_MEM_GB, LOW_MEM_GB = 10, 3                     # 始めるときの空き, 試しの間の空きの最小
TOTAL_S, MIN_WINDOW_S, TAIL_S = 36 * 3600, 1800, 1500       # 全体の締め切り (最初の起動から 36 時間), 1 回の起動で配る時間の下限, 配った組が終わるまでの余裕
MAX_BAD = 5
MIN_PAIRS = 1500                                   # 締め切りで終わった回の組がこれより少なければ, 語を出さない (勝敗と関わらない決まり)
MIN_PPH = 200                                      # 試しの速さ (組/時) がこれに届かなければ始めない (2,400 組に 12 時間を越える)
MAX_SMOKE_SD = 0.42                                # 試しの 48 組の得点の標準偏差がこれを越えたら始めない (線は Task 341 のまま。力が大きく落ちる)
COLS = 21
MAX_GAP_MS = 100                                   # これを越えた組は捨てて同じ種で指し直す (使えない組には数えない)
MAX_REPLAY = 5                                     # 1 回の起動で指し直しがこれだけ続いたら全部止める (続きから流せる)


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
def command(base, seed):
    b = Path(base)
    side = lambda x, v: [f"--{x}-bin", str(b / "bin/yane-b8"), f"--{x}-eval", str(b / "eval"), f"--{x}-opt", f"USI_Hash={HASH}",
                         f"--{x}-opt", f"FV_SCALE={v}", f"--{x}-nodes", str(NODES)]
    return [str(b / "bin/binbo-shogi"), "yane-vs-yane-ex", *side("a", ARM), *side("b", BASE), "--seed", str(seed), "--games", "2",
            "--opening-plies", "6", "--max-plies", "320", "--isready-each-game", "1"]


def gap_ms(r):
    """1 局の時間 − 両側の読みの時間の合計。普段は 1〜13 ミリ秒。起こし直しの時間と, 捨てられた読みの時間はここに出る。"""
    return float(r[6]) - (int(r[7]) * float(r[10]) + int(r[11]) * float(r[14]))


class Restarted(ValueError):
    pass


def parse(path, seed):
    """1 組の記録。形・設定が登録と違えば ValueError。{score, rows}"""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    for want in (f" seed={seed} max_games=2 opening_plies=6 max_plies=320 isready_each_game=1",
                 f"extra_a=[USI_Hash:{HASH},FV_SCALE:{ARM}] extra_b=[USI_Hash:{HASH},FV_SCALE:{BASE}] go_a='go nodes {NODES}' go_b='go nodes {NODES}'"):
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
    for g in rows:                                       # 進行役が黙ってエンジンを起こし直した局 (待ち切れ・落ちた) は, 置換表が空になって別の対局になる
        if gap_ms(g) > MAX_GAP_MS:
            raise Restarted(f"restarted gap_ms={gap_ms(g):.0f}")
    return dict(score=(pts[rows[0][3]] + pts[rows[1][3]]) / 2, rows=rows)


def same_key(p):
    """時間の列を除いた中身 (同じ組を別の機械で指して照らすため)。"""
    return [[v for i, v in enumerate(r) if i not in (6, 10, 14)] for r in p["rows"]]


def pair_path(d, i):
    return Path(d) / f"p{i:05d}.tsv"


def play(base, d, i, seed, cpu):
    """済めば True。2 回だめなら p#####.bad を置いて False (起こし直しのあった回は数えない)。"""
    out = pair_path(d, i)
    k = fails = 0
    while fails < 2:
        k += 1
        part = Path(f"{out}.w{os.getpid()}-{k}")          # 起動ごとに別の名前 (道具だけが落ちて残った前の子と同じファイルに書かない)
        with open(part, "w", encoding="utf-8") as fh:
            p = subprocess.Popen(["taskset", "-c", str(cpu), "nice", "-n", "19", *command(base, seed)], stdin=subprocess.DEVNULL, stdout=fh,
                                 stderr=subprocess.STDOUT)
            while True:
                try:
                    rc = p.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    if (Path(d).parent / "STOP_NOW").exists():      # 組の途中で止める。この組は続きの起動で初めから指し直す
                        p.terminate()                              # 進行役が消えると入力が閉じ, エンジンも終わる
        if rc < 0:                                       # 外から止められた (対局の異常ではない): 使えない組に数えず, 全部止めて続きから
            raise RuntimeError(f"pair {i} killed by signal {-rc}")
        try:
            if rc != 0:
                raise ValueError(f"rc={rc}")
            parse(part, seed)
        except ValueError as e:
            log(f"F4_PAIR_FAILED pair={i} try={k} why={e}")
            part.replace(f"{out}.failed{k}-{time.time_ns()}")
            fails += not isinstance(e, Restarted)
            if k - fails >= MAX_REPLAY:                   # 固定ノードなので何度指し直しても同じ対局。使えない組にせず, 全部止めて続きから
                raise RuntimeError(f"pair {i} restarted {MAX_REPLAY} times")
            continue
        part.replace(out)
        Path(f"{out}.part").unlink(missing_ok=True)
        return True
    Path(f"{out}.bad").write_text("")
    Path(f"{out}.part").unlink(missing_ok=True)
    return False


def play_many(base, d, todo, seed0, cpus, may_start, stop=None):
    """todo の順に配る。may_start(i) が偽になったら配るのをやめる。配った組は最後まで指す。
    stop() が真になったら, 配った組を指し終えて F4_PAUSED で抜ける (判定には進まない。続きは同じ start)。"""
    q, mutex, count = queue.Queue(), threading.Lock(), [0]
    for i in todo:
        q.put(i)
    errs, paused = [], []

    def worker(cpu):
        while not errs:
            with mutex:                                 # 配る順 = 番号の順
                try:
                    i = q.get_nowait()
                except queue.Empty:
                    return
                if stop and stop():
                    paused.append(i)
                    return
                if not may_start(i):
                    return
                Path(f"{pair_path(d, i)}.part").touch()   # 配った印 (続きから流すとき, ここまでは必ず埋める)
            try:
                play(base, d, i, seed0 + i, cpu)
            except Exception as e:                       # noqa: BLE001  道具の失敗は全部止める
                errs.append(repr(e))
                return
            with mutex:
                count[0] += 1
                if count[0] % 50 == 0:
                    log(f"F4_PROGRESS pairs_now={count[0]}")
                if len(list(Path(d).glob("*.bad"))) > MAX_BAD:
                    errs.append("too many bad pairs")

    ts = [threading.Thread(target=worker, args=(c,)) for c in cpus]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errs:
        log(f"F4_ABORT {errs[0][:200]}")
        raise SystemExit(5)
    if paused:
        log("F4_PAUSED 配った組は指し終えた。続きは同じ start")
        raise SystemExit(4)


# ---------------------------------------------------------------- 集めて決める
def index_of(p):
    return int(p.name[1:6])


def prefix(d, limit=10 ** 9):
    """番号が limit より小さい組の (記録のある組, 使えない組)。配った組 (0 から最大の番号まで) が全部どちらかであることを照らす。
    limit は, 後の回の途中で止まったあとの続きで, 前の回だけを見直すため。"""
    ok, bad, part = ({i for i in map(index_of, Path(d).glob(g)) if i < limit} for g in ("p*.tsv", "p*.tsv.bad", "p*.tsv.part"))
    part = part - ok - bad
    if part or ok & bad or ok | bad != set(range(len(ok) + len(bad))):
        raise SystemExit("F4_HOLES 配った組がそろっていない")
    return sorted(ok), sorted(bad)


def look_stat(scores):
    m, s = st.mean(scores), st.stdev(scores)
    se = s / math.sqrt(len(scores))
    return dict(n=len(scores), mean=m, sd=s, se=se, z=(m - 0.5) / se if se > 0 else math.copysign(math.inf, m - 0.5) if m != 0.5 else 0.0, elo=elo(m))


def word_at(stat, bound, last):
    """この見る所の語。None なら続ける。"""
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
        raise SystemExit("F4_TOO_MANY_BAD この回は判定に使わない")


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
    for p, want in ((b / "bin/yane-b8", ENGINE_SHA), (b / "eval/nn.bin", EVAL_SHA), (b / "bin/binbo-shogi", HARNESS_SHA)):
        if sha(p) != want:
            raise SystemExit(f"F4_SHA_DIFFERS {p.name}")
    for q in (b / "bin", b / "eval"):
        for n in ("engine_options.txt", "eval_options.txt"):
            if (q / n).exists():
                raise SystemExit(f"F4_OPTION_FILE {q.name}/{n}")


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
            raise SystemExit("F4_ALREADY_RUNNING")
        yield


def ready(base, cpus=None):
    """門と試しが, 今の道具で通っているか。最初の起動 (cpus あり) は, 試しと同じ CPU の一覧か。"""
    w = Path(base) / "work"
    for n in ("GATE_OK", "SMOKE_OK"):
        try:
            if json.loads((w / n).read_text())["tool"] != tool_sha():
                raise ValueError
        except (OSError, ValueError, KeyError):
            raise SystemExit(f"F4_NOT_READY {n}")
    if cpus is not None and json.loads((w / "SMOKE_OK").read_text())["cpus"] != list(cpus):
        raise SystemExit("F4_CPUS_DIFFER 試しと違う CPU の一覧")


def pairs_per_hour(base):
    return json.loads((Path(base) / "work/SMOKE_OK").read_text())["pairs_per_hour"]


def run(base, free_by, cpus=CPUS, now=time.time):
    w = Path(base) / "work"
    d = w / "games"
    if (w / "END.json").exists() or (w / "verdict.json").exists():
        raise SystemExit("F4_ENDED もう終わっている")
    check_files(base)
    ready(base)
    if mem_available_gb() < MIN_MEM_GB:
        raise SystemExit(f"F4_MEMORY {mem_available_gb():.0f}GB")
    pause_at = free_by - TAIL_S                          # 今回の空き時間の終わり。ここで配るのをやめて F4_PAUSED で抜ける (判定には進まない)
    if pause_at - now() < MIN_WINDOW_S:
        raise SystemExit("F4_TOO_LATE 空ける時刻まで 55 分に足りない")
    d.mkdir(parents=True, exist_ok=True)
    sf = w / "START.json"
    if not sf.exists():
        if any(d.iterdir()):
            raise SystemExit("F4_GAMES_WITHOUT_START")
        ready(base, cpus)
        if pairs_per_hour(base) < MIN_PPH:
            raise SystemExit(f"F4_TOO_SLOW 1 時間に {pairs_per_hour(base):.0f} 組。始めずに報告する")
        write_json(sf, dict(tool=tool_sha(), start=now(), dispatch_until=now() + TOTAL_S))
    start = json.loads(sf.read_text())
    if start["tool"] != tool_sha():
        raise SystemExit("F4_TOOL_CHANGED")
    with open(w / "starts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(at=time.strftime("%F %T%z"), boot_id=boot_id())) + "\n")
    until = start["dispatch_until"]
    for n in ("STOP", "STOP_NOW"):                       # 前に止めた印。起動したら消す
        (w / n).unlink(missing_ok=True)
    check_bad(d)
    for p in sorted(d.glob("p*.tsv")):                   # 急に止まって壊れた記録は指し直す
        try:
            parse(p, SEED0 + index_of(p))
        except (ValueError, IndexError) as e:
            log(f"F4_RECORD_BROKEN pair={index_of(p)} why={type(e).__name__}")
            p.replace(f"{p}.failed0-{time.time_ns()}")
    log(f"F4_START pause_at={time.strftime('%F %T%z', time.localtime(pause_at))} deadline={time.strftime('%F %T%z', time.localtime(until))} have={len(list(d.glob('p*.tsv')))} boot_id={boot_id()}")
    for k in range(1, len(LOOKS) + 1):
        seen = [index_of(p) for p in d.glob("p*")]
        top = max(seen, default=-1)                      # 前の起動で配った最後の組。そこまでは締め切りのあとでも埋める
        todo = [i for i in range(LOOKS[k - 1]) if not pair_path(d, i).exists() and not Path(f"{pair_path(d, i)}.bad").exists()]
        play_many(base, d, todo, SEED0, cpus, lambda i: i <= top or now() < until, lambda: (w / "STOP").exists() or now() >= pause_at)
        check_bad(d)
        ok, bad = prefix(d, LOOKS[k - 1])
        n = len(ok) + len(bad)
        if too_few(k, n):
            write_json(w / "END.json", dict(look=k, dispatched=n, too_few=True, tool=tool_sha(), at=time.strftime("%F %T%z")))
            log(f"F4_TOO_FEW pairs={n} 語は出さない")
            log(f"F4_ALL_DONE looks={k}")
            return
        word, _s, _b, last = evaluate(d, k, n)
        stop = word is not None
        log(f"F4_LOOK k={k} {'STOP' if stop else 'CONTINUE'} pairs={n} bad={len(bad)}")
        if stop:
            write_json(w / "END.json", dict(look=k, dispatched=n, tool=tool_sha(), at=time.strftime("%F %T%z")))
            log(f"F4_ALL_DONE looks={k}")
            return


def verdict(base, want):
    w = Path(base) / "work"
    d = w / "games"
    if (w / "verdict.json").exists():
        raise SystemExit("F4_VERDICT_EXISTS 判定は 1 回だけ")
    end = json.loads((w / "END.json").read_text())
    if end["tool"] != tool_sha():
        raise SystemExit("F4_TOOL_CHANGED")
    check_bad(d)
    if end.get("too_few") or too_few(end["look"], end["dispatched"]):
        raise SystemExit("F4_TOO_FEW 組が足りないので語を出さない")
    if games_sha(d) != want:
        raise SystemExit("F4_GAMES_SHA_DIFFERS")
    r = summarize(d, end["look"], end["dispatched"])
    write_json(w / "verdict.json", r)
    print("F4_VERDICT", json.dumps(r, ensure_ascii=False, indent=1))


def summarize(d, look, n):
    for k in range(1, look):                             # 前の見る所が「続ける」だったことを数え直して照らす
        if evaluate(d, k, n)[0] is not None:
            raise SystemExit(f"F4_LOOK_MISMATCH {k}")
    word, s, bound, _last = evaluate(d, look, n)
    if word is None:
        raise SystemExit("F4_LOOK_MISMATCH last")
    ok, bad = prefix(d)
    ps = [parse(pair_path(d, i), SEED0 + i) for i in ok if i < plan_of(look, n)[0]]
    rows = [r for p in ps for r in p["rows"]]

    def side(m, dep, nod, ms):
        mv = sum(int(r[m]) for r in rows)
        nd, t = sum(int(r[m]) * float(r[nod]) for r in rows), sum(int(r[m]) * float(r[ms]) for r in rows)
        return dict(nps=nd / t * 1000, ms_per_move=t / mv, depth=sum(int(r[m]) * float(r[dep]) for r in rows) / mv, nodes=nd / mv)
    a, b = side(7, 8, 9, 10), side(11, 12, 13, 14)
    col = {c: elo(st.mean({"win": 1, "draw": .5, "loss": 0}[r[3]] for r in rows if r[1] == c)) for c in ("black", "white")}
    reasons = {}
    for r in rows:
        reasons[r[4]] = reasons.get(r[4], 0) + 1
    return dict(word=word, look=look, line=bound, bad_pairs=len(bad), **s, ci95_sequential=[elo(s["mean"] - bound * s["se"]), elo(s["mean"] + bound * s["se"])],
                wdl=[sum(r[3] == x for r in rows) for x in ("win", "draw", "loss")], arm=a, base=b, nps_ratio=a["nps"] / b["nps"], move_time_ratio_base_over_arm=b["ms_per_move"] / a["ms_per_move"],
                arm_as_black_elo=col["black"], arm_as_white_elo=col["white"], reasons=reasons, max_gap_ms=max(map(gap_ms, rows)), plies=st.mean(int(r[5]) for r in rows),
                at=time.strftime("%F %T%z"))


# ---------------------------------------------------------------- 門と試し
def probe_key(path, engine_sha, extra):
    """読みの中身。エンジン・評価関数・送った設定が決めたとおりでなければ止まる。"""
    ks = ("position", "bestmove", "score", "nodes", "depth", "n_info", "info_sha")
    recs = [json.loads(x) for x in Path(path).read_text().splitlines()]
    want = {**{"USI_OwnBook": "false", "Threads": "1", "MinimumThinkingTime": "0", "NetworkDelay": "0", "NetworkDelay2": "0", "USI_Hash": str(HASH), "PvInterval": "0"}, **extra}
    if recs[0]["engine_sha256"] != engine_sha or recs[0]["nn_sha256"] != EVAL_SHA or recs[0]["options"] != want or recs[-1].get("engine_rc") != 0:
        raise SystemExit(f"F4_GATE_NG {Path(path).name}")
    return [[r[k] for k in ks] for r in recs if r["kind"] == "pos"]


def probe(base, out, cpu, engine, opts):
    tool = Path(__file__).resolve().parents[2] / "tools/yaneuraou_win/usi_probe.py"
    if sha(Path(base) / "positions_24.txt") != POS24_SHA:
        raise SystemExit("F4_SHA_DIFFERS positions_24.txt")
    subprocess.run(["nice", "-n", "19", sys.executable, str(tool), "--engine", str(engine), "--eval-dir", str(Path(base) / "eval"),
                    "--positions", str(Path(base) / "positions_24.txt"), "--nodes", str(NODES), "--threads", "1", "--hash", str(HASH),
                    "--cpu", str(cpu), "--preset", "judge", "--opt", "PvInterval=0", *(x for k, v in opts.items() for x in ("--opt", f"{k}={v}")),
                    "--out", str(out), "--tag", Path(out).stem], check=True, stdout=subprocess.DEVNULL)


def trial(base, d, n, cpus):
    d.mkdir(parents=True)
    t = time.time()
    play_many(base, d, list(range(n)), SEED_TRIAL, cpus, lambda i: True)
    ok, bad = prefix(d)
    if bad or len(ok) != n:
        raise SystemExit("F4_TRIAL_NG")
    return time.time() - t


def ref_key(base, v):
    return probe_key(Path(base) / f"ref/f{v}.jsonl", REF_SHA, {"BinboLmpB": "8", "FV_SCALE": str(v)})


def make_ref(base, engine, cpu):
    """1 回だけ: 照らしの元。Task 340・344 で指したエンジンに BinboLmpB=8 と FV_SCALE を送った 24 局面の読み。"""
    if sha(engine) != REF_SHA or sha(Path(base) / "eval/nn.bin") != EVAL_SHA:
        raise SystemExit("F4_SHA_DIFFERS")
    r = Path(base) / "ref"
    r.mkdir()
    for v in (BASE, ARM):
        probe(base, r / f"f{v}.jsonl", cpu, engine, {"BinboLmpB": 8, "FV_SCALE": v})
    x, y = ref_key(base, BASE), ref_key(base, ARM)
    if len(x) != 24 or any(p == q for p, q in zip(x, y)):
        raise SystemExit("F4_REF_NG 2 つの設定の読みが同じ局面がある")
    print("F4_REF_OK")


def gate(base, cpus=CPUS):
    """母艦の本番用のエンジンが, 前に指したエンジンの B = 8 と同じ読みをするか。P コア (一覧の初め) と E コア (一覧の終わり) の両方で。"""
    if not cpus[0] < 12 <= 16 <= cpus[-1]:
        raise SystemExit("F4_CPUS 一覧の初めが P コア, 終わりが E コアでない")
    check_files(base)
    o = Path(base) / "work" / f"gate_{time.strftime('%Y%m%d-%H%M%S')}"
    o.mkdir()
    ends = (cpus[0], cpus[-1])
    for c in ends:
        for v in (BASE, ARM):
            probe(base, o / f"f{v}_cpu{c}.jsonl", c, Path(base) / "bin/yane-b8", {"FV_SCALE": v})
            a, b = ref_key(base, v), probe_key(o / f"f{v}_cpu{c}.jsonl", ENGINE_SHA, {"FV_SCALE": str(v)})
            if a != b or len(a) != 24:
                raise SystemExit(f"F4_GATE_NG 読みが照らしの元と違う f{v} cpu{c}")
    ts = [threading.Thread(target=trial, args=(base, o / f"pair_cpu{c}", 1, [c])) for c in ends]
    [t.start() for t in ts]
    [t.join() for t in ts]
    x, y = (same_key(parse(pair_path(o / f"pair_cpu{c}", 0), SEED_TRIAL)) for c in ends)
    if x != y:
        raise SystemExit("F4_GATE_NG 試しの組が P コアと E コアで違う")
    write_json(Path(base) / "work/GATE_OK", dict(tool=tool_sha(), at=time.strftime("%F %T%z")))
    log("F4_GATE_OK reads=96/96 pairs=1/1")


def smoke(base, cpus=CPUS):
    check_files(base)
    for n in ("STOP", "STOP_NOW"):
        (Path(base) / "work" / n).unlink(missing_ok=True)
    low = [mem_available_gb()]
    done = threading.Event()

    def watch():
        while not done.wait(5):
            low[0] = min(low[0], mem_available_gb())
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    d = Path(base) / "work" / f"smoke_{time.strftime('%Y%m%d-%H%M%S')}"
    wall = trial(base, d, SMOKE_PAIRS, cpus)
    done.set()
    ms = nodes = pair_ms = 0
    recs = [parse(pair_path(d, i), SEED_TRIAL + i) for i in range(SMOKE_PAIRS)]
    sd = st.stdev(r["score"] for r in recs)              # 試しの種だけ。向きは出さない
    for rec in recs:
        for r in rec["rows"]:
            pair_ms += float(r[6])
            for m, n, x in ((7, 9, 10), (11, 13, 14)):
                nodes += int(r[m]) * float(r[n])
                ms += int(r[m]) * float(r[x])
    if low[0] < LOW_MEM_GB:
        raise SystemExit(f"F4_SMOKE_NG memory_low={low[0]:.1f}GB")
    if sd > MAX_SMOKE_SD:
        raise SystemExit(f"F4_SMOKE_SD pair_sd={sd:.3f} 力が足りない見込み。始めずに報告する")
    pph = 3600e3 * len(cpus) * SMOKE_PAIRS / pair_ms      # 枠の数 ÷ 1 組の平均の時間
    write_json(Path(base) / "work/SMOKE_OK", dict(tool=tool_sha(), cpus=list(cpus), pairs_per_hour=pph, at=time.strftime("%F %T%z")))
    log(f"F4_SMOKE_OK slots={len(cpus)} pairs={SMOKE_PAIRS} wall_s={wall:.0f} nps_per_slot={nodes / ms * 1000:.0f} "
        f"pairs_per_hour={pph:.0f} memory_low={low[0]:.1f}GB pair_sd={sd:.3f} max_gap_ms={max(gap_ms(r) for x in recs for r in x['rows']):.1f}")


def status(base):
    w = Path(base) / "work"
    d = w / "games"
    print(json.dumps(dict(pairs=len(list(d.glob("p*.tsv"))), bad=len(list(d.glob("p*.bad"))), starts=(w / "starts.jsonl").read_text().splitlines()
                          if (w / "starts.jsonl").exists() else [], ended=(w / "END.json").exists(), boot_id=boot_id()), indent=1))


# ---------------------------------------------------------------- 模擬と自己テスト
def simulate(true_elo, sd, n_total, trials, rng):
    """組の得点を正規で近似した歩み。n_total < 2400 なら締め切りで終わる場合。"""
    mu = 1 / (1 + 10 ** (-true_elo / 400))
    marks = [n for n in LOOKS if n < n_total] + [n_total]
    cnt, pairs = {}, 0
    for _ in range(trials):
        tot, prev = 0.0, 0
        for k, n in enumerate(marks, 1):
            tot += rng.gauss((n - prev) * mu, sd * math.sqrt(n - prev))
            prev = n
            _n, bound, last = plan_of(k, n_total)
            m = tot / n
            wd = word_at(dict(z=(m - .5) / (sd / math.sqrt(n)), elo=elo(m)), bound, last)
            if wd:
                cnt[wd] = cnt.get(wd, 0) + 1
                pairs += n
                break
    return {k: v / trials for k, v in cnt.items()}, pairs / trials


def sim():
    rng = random.Random(354)
    for n in (2400, 1500):
        for sd in (0.30, 0.32):
            print(f"n_max={n} sd={sd} se_elo={elo(.5 + sd / math.sqrt(n)):.2f}")
            for e in (-20, -10, 0, 3, 5, 10, 15, 20):
                r, p = simulate(e, sd, n, 40000, rng)
                print(f"  true={e:+d}", " ".join(f"{k}={r.get(k, 0):.3f}" for k in ("STRONGER", "WEAKER", "NOT_STRONGER", "INDISTINGUISHABLE")), f"pairs={p:.0f}")


def fake(path, seed, a, b, fv=ARM, base=BASE, gap=5):
    row = lambda g, c, r: "\t".join([str(g), c, str(seed + 5), r, "no_legal_moves", "120", str(57 * 1900 + gap), "57", "17.0", "370000.0", "900.0", "57", "17.0", "370000.0",
                                     "1000.0", "0", "0", "0", "0.0", "continue", "7g7f"])
    path.write_text(f"yane-vs-yane-ex x seed={seed} max_games=2 opening_plies=6 max_plies=320 isready_each_game=1\n"
                    f"yane_options=.. extra_a=[USI_Hash:64,FV_SCALE:{fv}] extra_b=[USI_Hash:64,FV_SCALE:{base}] go_a='go nodes 400000' go_b='go nodes 400000'\n"
                    + row(1, "black", a) + "\n" + row(2, "white", b) + "\nelapsed_ms=1.0\nstatus=ok\n")


def selftest():
    import tempfile
    global MIN_PAIRS, LOOKS, BOUNDS, FUTILITY, play, check_files, ready, mem_available_gb, pairs_per_hour
    c = command("/b", 7)
    assert c[c.index("--a-opt") + 3] == "FV_SCALE=24" and c[c.index("--b-opt") + 3] == "FV_SCALE=20" and c[-1] == "1"
    assert abs(elo(0.5)) < 1e-9 and elo(0.6) > 0
    # 語の規則
    s = lambda z, e: dict(z=z, elo=e)
    assert word_at(s(3.5, 20), 3.469, False) == "STRONGER" and word_at(s(3.4, 20), 3.469, False) is None
    assert word_at(s(-3.5, -30), 3.469, False) == "WEAKER" and word_at(s(-1, -5.1), 3.469, False) == "NOT_STRONGER"
    assert word_at(s(-1, -5.1), 2.005, True) == "INDISTINGUISHABLE" and word_at(s(2.1, 9), 2.005, True) == "STRONGER"
    assert plan_of(1, 800) == (800, 3.469, False) and plan_of(2, 1500) == (1500, 2.005, True) and plan_of(3, 2400) == (2400, 2.005, True)
    assert cpu_list("4-6,16") == [4, 5, 6, 16]
    r0, _ = simulate(0, .32, 2400, 20000, random.Random(1))
    assert r0["STRONGER"] < 0.03, r0
    r0, _ = simulate(0, .32, 1500, 20000, random.Random(2))
    assert r0["STRONGER"] < 0.03, r0
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        p = t / "p00000.tsv"
        fake(p, 35600000, "win", "draw")
        assert parse(p, 35600000)["score"] == 0.75
        for bad in (lambda: parse(p, 35600001), lambda: (fake(p, 35600000, "win", "loss", 20, 24), parse(p, 35600000)),
                    lambda: (fake(p, 35600000, "win", "loss", gap=120000), parse(p, 35600000)),
                    lambda: (fake(p, 35600000, "win", "loss", gap=1000), parse(p, 35600000)),
                    lambda: (fake(p, 35600000, "win", "loss", 20, 16), parse(p, 35600000)),
                    lambda: (fake(p, 35600000, "win", "error"), parse(p, 35600000)),
                    lambda: (p.write_text(p.read_text().replace("status=ok", "status=incomplete")), parse(p, 35600000))):
            try:
                bad()
            except ValueError:
                continue
            raise AssertionError("bad record accepted")
    with tempfile.TemporaryDirectory() as t:             # 二重の起動は断る
        with lock(t):
            try:
                with lock(t):
                    raise AssertionError("two holders")
            except SystemExit:
                pass
    # 子が信号で落ちたら使えない組に数えない
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "games"
        d.mkdir()
        keep = command
        try:
            for script, now in (("kill -9 $$", False), ("sleep 30", True)):     # 外から止められた / STOP_NOW で途中で止めた
                globals()["command"] = lambda base, seed: ["sh", "-c", script]
                if now:
                    (Path(t) / "STOP_NOW").write_text("")
                t0 = time.time()
                try:
                    play("/b", d, 0, 1, sorted(os.sched_getaffinity(0))[0])
                    raise AssertionError("signal accepted")
                except RuntimeError:
                    assert not list(d.glob("*.bad")) and not list(d.glob("*.tsv")) and time.time() - t0 < 10
        finally:
            globals()["command"] = keep
    # 起こし直しのあった記録ばかりなら, 使えない組にせず止まる。間に合えば済む
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "games"
        d.mkdir()
        keep = command
        try:
            for good_at in (99, 4):
                globals()["command"] = lambda base, seed: ["sh", "-c", f"n=$(cat {t}/n 2>/dev/null || echo 0); n=$((n+1)); echo $n > {t}/n; [ $n -ge {good_at} ] && cat {t}/good || cat {t}/slow"]
                fake(Path(t) / "good", 7, "win", "loss")
                fake(Path(t) / "slow", 7, "win", "loss", gap=500)
                (Path(t) / "n").unlink(missing_ok=True)
                try:
                    assert play("/b", d, 0, 7, sorted(os.sched_getaffinity(0))[0]) and good_at == 4 and pair_path(d, 0).exists()
                except RuntimeError:
                    assert good_at == 99 and not pair_path(d, 0).exists()
                assert not list(d.glob("*.bad"))
        finally:
            globals()["command"] = keep
    # 流れ全体 (偽の対局): 途中で落ちる → 続きから, 締め切り, 判定は 1 回だけ, ログに勝敗が出ない
    keep_b, keep_f = BOUNDS, FUTILITY
    save = (MIN_PAIRS, LOOKS, play, check_files, ready, mem_available_gb, pairs_per_hour)
    LOOKS = (30, 60, 90)
    check_files = lambda base: None
    ready = lambda base, cpus=None: None
    mem_available_gb = lambda: 99
    pairs_per_hour = lambda base: 100
    stdout, quiet = sys.stdout, io.StringIO()
    try:
        sys.stdout = quiet
        for case in ("full", "pause", "window", "deadline", "crash", "lose", "crash2", "crash3", "broken", "few", "bad"):
            with tempfile.TemporaryDirectory() as t:
                t = Path(t)
                MIN_PAIRS = 25 if case == "few" else 5
                BOUNDS, FUTILITY = ((99, 99, 2.005), -1e9) if case in ("crash2", "crash3", "broken", "pause", "window") else (keep_b, keep_f)
                boom = {"crash": 12, "crash2": 40, "crash3": 70, "broken": 40}.get(case)
                pairs_per_hour = lambda base: 100
                clock, n_played = [1000.0], [0]

                def fake_play(base, d, i, seed, cpu):
                    n_played[0] += 1
                    if case == "pause" and n_played[0] == 40:
                        (t / "work/STOP").write_text("")
                    clock[0] += TOTAL_S / 23 if case in ("deadline", "crash", "few") else 100
                    if n_played[0] == boom:
                        raise RuntimeError("boom")
                    rng = random.Random(i)
                    pr = 0.30 if case == "lose" else 0.55
                    out = pair_path(d, i)
                    Path(f"{out}.part").unlink()
                    if case == "bad" and 3 <= i <= 8:
                        Path(f"{out}.bad").write_text("")
                        return False
                    fake(out, seed, *("win" if rng.random() < pr else "loss" for _ in range(2)))
                    return True
                play = fake_play
                with contextlib.suppress(SystemExit):      # 遅すぎれば始めない (START.json もできない)
                    run(t, 1e9, cpus=[1], now=lambda: clock[0])
                    raise AssertionError("started too slow")
                with contextlib.suppress(SystemExit):      # 空ける時刻まで短すぎても始めない
                    run(t, 1000 + TAIL_S + MIN_WINDOW_S - 1, cpus=[1], now=lambda: clock[0])
                    raise AssertionError("started too late")
                assert not (t / "work/START.json").exists()
                pairs_per_hour = lambda base: 400
                go = lambda: run(t, 1000 + TAIL_S + 4000 if case == "window" and clock[0] < 2000 else 1e9, cpus=[1, 2, 3], now=lambda: clock[0])
                if case == "bad":                         # 使えない組が 6 つ: 締め切りのあとに打ち直しても終わりまで行かない
                    for _ in range(3):
                        try:
                            go()
                            raise AssertionError("went on with 6 bad pairs")
                        except SystemExit:
                            clock[0] += TOTAL_S
                    assert not (t / "work/END.json").exists()
                    continue
                try:
                    go()
                except SystemExit as e:
                    assert (boom and e.code == 5) or (case in ("pause", "window") and e.code == 4 and not list((t / "work/games").glob("*.part")))
                    if case == "broken":                  # 済んだ記録が空で残った → 指し直す
                        pair_path(t / "work/games", 3).write_text("")
                    clock[0] += TOTAL_S if case == "crash" else 0    # 締め切りを過ぎてから再開: 配ってあった組だけ埋めて終わる
                    assert case in ("pause", "window") or len(list((t / "work/games").glob("*.part"))) >= 1
                    go()
                    assert len((t / "work/starts.jsonl").read_text().splitlines()) == 2
                end = json.loads((t / "work/END.json").read_text())
                assert case not in ("pause", "window") or len((t / "work/starts.jsonl").read_text().splitlines()) == 2
                if case in ("crash2", "crash3", "broken", "pause", "window"):   # 2・3 回目の途中で止まっても最後まで行く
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
                        verdict(t, games_sha(t / "work/games"))
                        raise AssertionError("word with too few pairs")
                    except SystemExit:
                        assert not (t / "work/verdict.json").exists()
                    continue
                for want, ok in (("0" * 64, False), (games_sha(t / "work/games"), True), (games_sha(t / "work/games"), False)):
                    try:
                        verdict(t, want)
                        assert ok
                    except SystemExit:
                        assert not ok
                v = json.loads((t / "work/verdict.json").read_text())
                assert v["n"] == end["dispatched"] or v["n"] == LOOKS[end["look"] - 1]
                assert abs(v["nps_ratio"] - 1000 / 900) < 1e-9 and (case != "lose" or v["word"] in ("WEAKER", "NOT_STRONGER"))
        said = quiet.getvalue()
        assert "F4_LOOK k=1 STOP" in said and not any(x in said.split("F4_VERDICT")[0] for x in ("elo", "STRONGER", "win", "wdl")), said[:400]
    finally:
        sys.stdout = stdout
        MIN_PAIRS, LOOKS, play, check_files, ready, mem_available_gb, pairs_per_hour = save
        BOUNDS, FUTILITY = keep_b, keep_f
    print("F4_SELFTEST_OK")


def cpu_list(t):
    out = []
    for x in t.split(","):
        a, _, b = x.partition("-")
        out += range(int(a), int(b or a) + 1)
    if not set(out) <= set(range(4, 12)) | set(range(16, 28)) or len(set(out)) != len(out):
        raise SystemExit("F4_CPUS 4〜11 と 16〜27 だけ")
    return out


def main():
    a = sys.argv[1:]
    if a[:1] == ["selftest"] and len(a) == 1:
        selftest()
    elif a[:1] == ["sim"] and len(a) == 1:
        sim()
    elif a[:1] == ["make-ref"] and len(a) == 4:
        make_ref(a[1], a[2], int(a[3]))
    elif a[:1] in (["gate"], ["smoke"]) and len(a) in (2, 3):
        cpus = cpu_list(a[2]) if len(a) == 3 else CPUS
        with lock(a[1]):
            (gate if a[0] == "gate" else smoke)(a[1], cpus)
    elif a[:1] == ["run"] and len(a) in (3, 4):
        with lock(a[1]):
            run(a[1], float(a[2]), cpu_list(a[3]) if len(a) == 4 else CPUS)
    elif a[:1] == ["status"] and len(a) == 2:
        status(a[1])
    elif a[:1] == ["games-sha"] and len(a) == 2:
        prefix(Path(a[1]) / "work/games")
        print(games_sha(Path(a[1]) / "work/games"))
    elif a[:1] == ["verdict"] and len(a) == 3:
        with lock(a[1]):
            verdict(a[1], a[2])
    else:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
