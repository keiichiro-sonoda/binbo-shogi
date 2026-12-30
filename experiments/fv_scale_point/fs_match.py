#!/usr/bin/env python3
"""Task 341 (reports/task341_fv_scale_one_point.md): 最新のやねうら王で, 評価値を割る数 FV_SCALE = 20 (腕) 対 16 (既定) の固定ノードの自己対局。

  fs_match.py selftest                      計算の自己テスト (エンジンなし, 数秒)
  fs_match.py sim                           各語の出る率の模擬 (事前登録 §4 の表)
  fs_match.py gate <base>                   指紋, 設定のファイル, 24 局面の読みが母艦と同じか, 試しの 4 組が母艦と同じか
  fs_match.py smoke <base>                  全部の枠で試しの組を 1 つずつ (速さだけを出す)
  fs_match.py run <base> <free_by の epoch> 本番。続きからも同じ命令 (締め切りは最初の起動で 1 回だけ決まる)
  fs_match.py status <base>                 進み (勝敗を出さない)
  fs_match.py games-sha <base>              記録の指紋 (勝敗を出さない)
  fs_match.py verdict <base> <sha256>       終わったあとの点検をコミットしてから 1 回だけ

<base> = 置き場: bin/binbo-shogi, bin/latest-lf-avx2, eval/nn.bin, positions_24.txt, ref/, work/。標準ライブラリだけ。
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

ENGINE_SHA = "45272c69b5dfdada4407d4e56243cd9810fc17da0eb62368a74736ed693ac12a"
EVAL_SHA = "50052ad30c6c44563ddabbf08abd0c95b192a5c3fff7157743101bf5f690cb30"
HARNESS_SHA = "6891a7e82b89f0401e88bf9e5e05350f08429df4d9cd5d4346f7b428602390ba"
POS24_SHA = "afddc64e5adec68b6004bca717714e015943b1384f1e2fa79ca8b5dc5d9bd041"
ARM, BASE = 20, 16
NODES, HASH = 400000, 64
SEED0, SEED_TRIAL = 34100000, 34109000            # 本番 34100000〜34102999, 試し 34109000〜34109039
LOOKS = (1000, 2000, 3000)                         # 組の数
BOUNDS = (3.469, 2.455, 2.005)                     # O'Brien–Fleming 型, 両側 5% (Task 333 と同じ)
FUTILITY = -5.0                                    # 1・2 回目: 点推定 (Elo) がこれより下なら止める
CPUS = list(range(1, 28)) + list(range(29, 42))    # 40 枠。物理コア 0 は空ける
BUDGET_S, MIN_BUDGET_S, TAIL_S = 6 * 3600 + 1200, 5 * 3600 + 1800, 1500   # 組を配る時間 (最大 6 時間 20 分, 最小 5 時間 30 分), 最後の組が終わるまでの余裕
MAX_BAD = 5
MIN_PAIRS = 1500                                   # 締め切りで終わった回の組がこれより少なければ, 語を出さない (勝敗と関わらない決まり)
MIN_EXPECTED = 1700                                # 試しの速さ × 配る時間がこれに届かなければ始めない
MAX_SMOKE_SD = 0.42                                # 試しの 40 組の得点の標準偏差がこれを越えたら始めない (+12 のときの力が半分を切る)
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
def command(base, seed):
    b = Path(base)
    side = lambda x, v: [f"--{x}-bin", str(b / "bin/latest-lf-avx2"), f"--{x}-eval", str(b / "eval"), f"--{x}-opt", f"USI_Hash={HASH}",
                         f"--{x}-opt", f"FV_SCALE={v}", f"--{x}-nodes", str(NODES)]
    return [str(b / "bin/binbo-shogi"), "yane-vs-yane-ex", *side("a", ARM), *side("b", BASE), "--seed", str(seed), "--games", "2",
            "--opening-plies", "6", "--max-plies", "320", "--isready-each-game", "1"]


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
    return dict(score=(pts[rows[0][3]] + pts[rows[1][3]]) / 2, rows=rows)


def same_key(p):
    """時間の列を除いた中身 (同じ組を別の機械で指して照らすため)。"""
    return [[v for i, v in enumerate(r) if i not in (6, 10, 14)] for r in p["rows"]]


def pair_path(d, i):
    return Path(d) / f"p{i:05d}.tsv"


def play(base, d, i, seed, cpu):
    """済めば True。2 回だめなら p#####.bad を置いて False。"""
    out = pair_path(d, i)
    for k in (1, 2):
        part = Path(f"{out}.w{os.getpid()}-{k}")          # 起動ごとに別の名前 (道具だけが落ちて残った前の子と同じファイルに書かない)
        with open(part, "w", encoding="utf-8") as fh:
            rc = subprocess.run(["taskset", "-c", str(cpu), "nice", "-n", "10", *command(base, seed)], stdin=subprocess.DEVNULL, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        if rc < 0:                                       # 外から止められた (対局の異常ではない): 使えない組に数えず, 全部止めて続きから
            raise RuntimeError(f"pair {i} killed by signal {-rc}")
        try:
            if rc != 0:
                raise ValueError(f"rc={rc}")
            parse(part, seed)
        except ValueError as e:
            log(f"FS_PAIR_FAILED pair={i} try={k} why={e}")
            part.replace(f"{out}.failed{k}-{time.time_ns()}")
            continue
        part.replace(out)
        Path(f"{out}.part").unlink(missing_ok=True)
        return True
    Path(f"{out}.bad").write_text("")
    Path(f"{out}.part").unlink(missing_ok=True)
    return False


def play_many(base, d, todo, seed0, cpus, may_start):
    """todo の順に配る。may_start(i) が偽になったら配るのをやめる。配った組は最後まで指す。"""
    q, mutex, count = queue.Queue(), threading.Lock(), [0]
    for i in todo:
        q.put(i)
    errs = []

    def worker(cpu):
        while not errs:
            with mutex:                                 # 配る順 = 番号の順
                try:
                    i = q.get_nowait()
                except queue.Empty:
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
                    log(f"FS_PROGRESS pairs_now={count[0]}")
                if len(list(Path(d).glob("*.bad"))) > MAX_BAD:
                    errs.append("too many bad pairs")

    ts = [threading.Thread(target=worker, args=(c,)) for c in cpus]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errs:
        log(f"FS_ABORT {errs[0][:200]}")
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
        raise SystemExit("FS_HOLES 配った組がそろっていない")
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
        raise SystemExit("FS_TOO_MANY_BAD この回は判定に使わない")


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
    for p, want in ((b / "bin/latest-lf-avx2", ENGINE_SHA), (b / "eval/nn.bin", EVAL_SHA), (b / "bin/binbo-shogi", HARNESS_SHA)):
        if sha(p) != want:
            raise SystemExit(f"FS_SHA_DIFFERS {p.name}")
    for q in (b / "bin", b / "eval"):
        for n in ("engine_options.txt", "eval_options.txt"):
            if (q / n).exists():
                raise SystemExit(f"FS_OPTION_FILE {q.name}/{n}")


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
            raise SystemExit("FS_ALREADY_RUNNING")
        yield


def budget(now, free_by):
    """最初の起動で決める, 組を配る締め切り。足りなければ None。"""
    s = min(BUDGET_S, free_by - TAIL_S - now)
    return now + s if s >= MIN_BUDGET_S else None


def ready(base):
    """門と試しが, 今の道具で通っているか。"""
    w = Path(base) / "work"
    for n in ("GATE_OK", "SMOKE_OK"):
        try:
            if json.loads((w / n).read_text())["tool"] != tool_sha():
                raise ValueError
        except (OSError, ValueError, KeyError):
            raise SystemExit(f"FS_NOT_READY {n}")


def pairs_per_hour(base):
    return json.loads((Path(base) / "work/SMOKE_OK").read_text())["pairs_per_hour"]


def run(base, free_by, cpus=CPUS, now=time.time):
    w = Path(base) / "work"
    d = w / "games"
    if (w / "END.json").exists() or (w / "verdict.json").exists():
        raise SystemExit("FS_ENDED もう終わっている")
    check_files(base)
    ready(base)
    if mem_available_gb() < 40:
        raise SystemExit(f"FS_MEMORY {mem_available_gb():.0f}GB")
    d.mkdir(parents=True, exist_ok=True)
    sf = w / "START.json"
    if not sf.exists():
        if any(d.iterdir()):
            raise SystemExit("FS_GAMES_WITHOUT_START")
        t = now()
        end = budget(t, free_by)
        if end is None:
            raise SystemExit("FS_TOO_LATE 組を配る時間が 5 時間 30 分に足りない")
        want = pairs_per_hour(base) * (end - t) / 3600
        if want < MIN_EXPECTED:
            raise SystemExit(f"FS_TOO_SLOW 見込みの組 {want:.0f} が {MIN_EXPECTED} に足りない。始めずに報告する")
        write_json(sf, dict(tool=tool_sha(), start=t, dispatch_until=end))
    start = json.loads(sf.read_text())
    if start["tool"] != tool_sha():
        raise SystemExit("FS_TOOL_CHANGED")
    with open(w / "starts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(at=time.strftime("%F %T%z"), boot_id=boot_id())) + "\n")
    until = start["dispatch_until"]
    check_bad(d)
    for p in sorted(d.glob("p*.tsv")):                   # 急に止まって壊れた記録は指し直す
        try:
            parse(p, SEED0 + index_of(p))
        except (ValueError, IndexError) as e:
            log(f"FS_RECORD_BROKEN pair={index_of(p)} why={type(e).__name__}")
            p.replace(f"{p}.failed0-{time.time_ns()}")
    log(f"FS_START dispatch_until={time.strftime('%F %T%z', time.localtime(until))} have={len(list(d.glob('p*.tsv')))} boot_id={boot_id()}")
    for k in range(1, len(LOOKS) + 1):
        seen = [index_of(p) for p in d.glob("p*")]
        top = max(seen, default=-1)                      # 前の起動で配った最後の組。そこまでは締め切りのあとでも埋める
        todo = [i for i in range(LOOKS[k - 1]) if not pair_path(d, i).exists() and not Path(f"{pair_path(d, i)}.bad").exists()]
        play_many(base, d, todo, SEED0, cpus, lambda i: i <= top or now() < until)
        check_bad(d)
        ok, bad = prefix(d, LOOKS[k - 1])
        n = len(ok) + len(bad)
        if too_few(k, n):
            write_json(w / "END.json", dict(look=k, dispatched=n, too_few=True, tool=tool_sha(), at=time.strftime("%F %T%z")))
            log(f"FS_TOO_FEW pairs={n} 語は出さない")
            log(f"FS_ALL_DONE looks={k}")
            return
        word, _s, _b, last = evaluate(d, k, n)
        stop = word is not None
        log(f"FS_LOOK k={k} {'STOP' if stop else 'CONTINUE'} pairs={n} bad={len(bad)}")
        if stop:
            write_json(w / "END.json", dict(look=k, dispatched=n, tool=tool_sha(), at=time.strftime("%F %T%z")))
            log(f"FS_ALL_DONE looks={k}")
            return


def verdict(base, want):
    w = Path(base) / "work"
    d = w / "games"
    if (w / "verdict.json").exists():
        raise SystemExit("FS_VERDICT_EXISTS 判定は 1 回だけ")
    end = json.loads((w / "END.json").read_text())
    if end["tool"] != tool_sha():
        raise SystemExit("FS_TOOL_CHANGED")
    check_bad(d)
    if end.get("too_few") or too_few(end["look"], end["dispatched"]):
        raise SystemExit("FS_TOO_FEW 組が足りないので語を出さない")
    if games_sha(d) != want:
        raise SystemExit("FS_GAMES_SHA_DIFFERS")
    r = summarize(d, end["look"], end["dispatched"])
    write_json(w / "verdict.json", r)
    print("FS_VERDICT", json.dumps(r, ensure_ascii=False, indent=1))


def summarize(d, look, n):
    for k in range(1, look):                             # 前の見る所が「続ける」だったことを数え直して照らす
        if evaluate(d, k, n)[0] is not None:
            raise SystemExit(f"FS_LOOK_MISMATCH {k}")
    word, s, bound, _last = evaluate(d, look, n)
    if word is None:
        raise SystemExit("FS_LOOK_MISMATCH last")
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
                arm_as_black_elo=col["black"], arm_as_white_elo=col["white"], reasons=reasons, plies=st.mean(int(r[5]) for r in rows),
                at=time.strftime("%F %T%z"))


# ---------------------------------------------------------------- 門と試し
def probe_key(path):
    ks = ("position", "bestmove", "score", "nodes", "depth", "n_info", "info_sha")
    recs = [json.loads(x) for x in Path(path).read_text().splitlines()]
    if recs[0]["engine_sha256"] != ENGINE_SHA or recs[0]["nn_sha256"] != EVAL_SHA or recs[-1].get("engine_rc") != 0:
        raise SystemExit(f"FS_GATE_NG {Path(path).name}")
    return recs[0]["options"], [[r[k] for k in ks] for r in recs if r["kind"] == "pos"]


def probes(base, out, cpu):
    tool = Path(__file__).resolve().parents[2] / "tools/yaneuraou_win/usi_probe.py"
    if sha(Path(base) / "positions_24.txt") != POS24_SHA:
        raise SystemExit("FS_SHA_DIFFERS positions_24.txt")
    for v in (BASE, ARM):
        subprocess.run([sys.executable, str(tool), "--engine", str(Path(base) / "bin/latest-lf-avx2"), "--eval-dir", str(Path(base) / "eval"),
                        "--positions", str(Path(base) / "positions_24.txt"), "--nodes", str(NODES), "--threads", "1", "--hash", str(HASH),
                        "--cpu", str(cpu), "--preset", "judge", "--opt", "PvInterval=0", "--opt", f"FV_SCALE={v}", "--out", str(Path(out) / f"f{v}.jsonl"),
                        "--tag", f"f{v}"], check=True, stdout=subprocess.DEVNULL)


def trial(base, d, n, cpus):
    d.mkdir(parents=True)
    t = time.time()
    play_many(base, d, list(range(n)), SEED_TRIAL, cpus, lambda i: True)
    ok, bad = prefix(d)
    if bad or len(ok) != n:
        raise SystemExit("FS_TRIAL_NG")
    return time.time() - t


def make_ref(base, cpus):
    """母艦で 1 回だけ: 照らしの元 (24 局面の読みと, 試しの 4 組)。"""
    check_files(base)
    r = Path(base) / "ref"
    r.mkdir()
    probes(base, r, cpus[0])
    trial(base, r / "pairs", 4, cpus)
    print("FS_REF_OK")


def gate(base, cpus=CPUS):
    check_files(base)
    o = Path(base) / "work" / f"gate_{time.strftime('%Y%m%d-%H%M%S')}"
    o.mkdir()
    probes(base, o, cpus[0])
    ref = Path(base) / "ref"
    for v in (BASE, ARM):
        a, b = probe_key(ref / f"f{v}.jsonl"), probe_key(o / f"f{v}.jsonl")
        if a != b or len(a[1]) != 24:
            raise SystemExit(f"FS_GATE_NG 読みが母艦と違う f{v}")
    trial(base, o / "pairs", 4, cpus[:4])
    for i in range(4):
        x, y = (parse(pair_path(q, i), SEED_TRIAL + i) for q in (ref / "pairs", o / "pairs"))
        if same_key(x) != same_key(y):
            raise SystemExit(f"FS_GATE_NG 試しの組が母艦と違う {i}")
    write_json(Path(base) / "work/GATE_OK", dict(tool=tool_sha(), at=time.strftime("%F %T%z")))
    log("FS_GATE_OK reads=48/48 pairs=4/4")


def smoke(base, cpus=CPUS):
    check_files(base)
    low = [mem_available_gb()]
    done = threading.Event()

    def watch():
        while not done.wait(5):
            low[0] = min(low[0], mem_available_gb())
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    d = Path(base) / "work" / f"smoke_{time.strftime('%Y%m%d-%H%M%S')}"
    wall = trial(base, d, len(cpus), cpus)
    done.set()
    ms = nodes = pair_ms = 0
    recs = [parse(pair_path(d, i), SEED_TRIAL + i) for i in range(len(cpus))]
    sd = st.stdev(r["score"] for r in recs)              # 試しの種だけ。向きは出さない
    for rec in recs:
        for r in rec["rows"]:
            pair_ms += float(r[6])
            for m, n, x in ((7, 9, 10), (11, 13, 14)):
                nodes += int(r[m]) * float(r[n])
                ms += int(r[m]) * float(r[x])
    if low[0] < 5:
        raise SystemExit(f"FS_SMOKE_NG memory_low={low[0]:.1f}GB")
    if len(cpus) >= 30 and sd > MAX_SMOKE_SD:
        raise SystemExit(f"FS_SMOKE_SD pair_sd={sd:.3f} 力が足りない見込み。始めずに報告する")
    pph = 3600e3 * len(cpus) ** 2 / pair_ms
    write_json(Path(base) / "work/SMOKE_OK", dict(tool=tool_sha(), pairs_per_hour=pph, at=time.strftime("%F %T%z")))
    log(f"FS_SMOKE_OK slots={len(cpus)} wall_s={wall:.0f} nps_per_slot={nodes / ms * 1000:.0f} "
        f"pairs_per_hour={pph:.0f} memory_low={low[0]:.1f}GB pair_sd={sd:.3f}")


def status(base):
    w = Path(base) / "work"
    d = w / "games"
    print(json.dumps(dict(pairs=len(list(d.glob("p*.tsv"))), bad=len(list(d.glob("p*.bad"))), starts=(w / "starts.jsonl").read_text().splitlines()
                          if (w / "starts.jsonl").exists() else [], ended=(w / "END.json").exists(), boot_id=boot_id()), indent=1))


# ---------------------------------------------------------------- 模擬と自己テスト
def simulate(true_elo, sd, n_total, trials, rng):
    """組の得点を正規で近似した歩み。n_total < 3000 なら締め切りで終わる場合。"""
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
    rng = random.Random(341)
    for n in (3000, 2200):
        for sd in (0.32,):
            print(f"n_max={n} sd={sd} se_elo={elo(.5 + sd / math.sqrt(n)):.2f}")
            for e in (-30, -10, 0, 3, 5, 12, 20, 25):
                r, p = simulate(e, sd, n, 40000, rng)
                print(f"  true={e:+d}", " ".join(f"{k}={r.get(k, 0):.3f}" for k in ("STRONGER", "WEAKER", "NOT_STRONGER", "INDISTINGUISHABLE")), f"pairs={p:.0f}")


def fake(path, seed, a, b, fv=ARM):
    row = lambda g, c, r: "\t".join([str(g), c, str(seed + 5), r, "no_legal_moves", "120", "9.0", "57", "17.0", "370000.0", "900.0", "57", "17.0", "370000.0",
                                     "1000.0", "0", "0", "0", "0.0", "continue", "7g7f"])
    path.write_text(f"yane-vs-yane-ex x seed={seed} max_games=2 opening_plies=6 max_plies=320 isready_each_game=1\n"
                    f"yane_options=.. extra_a=[USI_Hash:64,FV_SCALE:{fv}] extra_b=[USI_Hash:64,FV_SCALE:16] go_a='go nodes 400000' go_b='go nodes 400000'\n"
                    + row(1, "black", a) + "\n" + row(2, "white", b) + "\nelapsed_ms=1.0\nstatus=ok\n")


def selftest():
    import tempfile
    global MIN_PAIRS, LOOKS, BOUNDS, FUTILITY, play, check_files, ready, mem_available_gb, pairs_per_hour
    c = command("/b", 7)
    assert c[c.index("--a-opt") + 3] == "FV_SCALE=20" and c[c.index("--b-opt") + 3] == "FV_SCALE=16" and c[-1] == "1"
    assert abs(elo(0.5)) < 1e-9 and elo(0.6) > 0
    # 語の規則
    s = lambda z, e: dict(z=z, elo=e)
    assert word_at(s(3.5, 20), 3.469, False) == "STRONGER" and word_at(s(3.4, 20), 3.469, False) is None
    assert word_at(s(-3.5, -30), 3.469, False) == "WEAKER" and word_at(s(-1, -5.1), 3.469, False) == "NOT_STRONGER"
    assert word_at(s(-1, -5.1), 2.005, True) == "INDISTINGUISHABLE" and word_at(s(2.1, 9), 2.005, True) == "STRONGER"
    assert plan_of(1, 1000) == (1000, 3.469, False) and plan_of(2, 1500) == (1500, 2.005, True) and plan_of(3, 3000) == (3000, 2.005, True)
    assert budget(0, 7 * 3600 + 1) == BUDGET_S and budget(0, int(5.8 * 3600)) is None and budget(0, 6 * 3600) == 6 * 3600 - TAIL_S
    r0, _ = simulate(0, .32, 3000, 20000, random.Random(1))
    assert r0["STRONGER"] < 0.03, r0
    r0, _ = simulate(0, .32, 1700, 20000, random.Random(2))
    assert r0["STRONGER"] < 0.03, r0
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        p = t / "p00000.tsv"
        fake(p, 34100000, "win", "draw")
        assert parse(p, 34100000)["score"] == 0.75
        for bad in (lambda: parse(p, 34100001), lambda: (fake(p, 34100000, "win", "loss", 16), parse(p, 34100000)),
                    lambda: (fake(p, 34100000, "win", "error"), parse(p, 34100000)),
                    lambda: (p.write_text(p.read_text().replace("status=ok", "status=incomplete")), parse(p, 34100000))):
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
        real = subprocess.run
        subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, -9)
        try:
            play("/b", Path(t), 0, 1, 1)
            raise AssertionError("signal accepted")
        except RuntimeError:
            assert not list(Path(t).glob("*.bad"))
        finally:
            subprocess.run = real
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
        for case in ("full", "deadline", "crash", "lose", "crash2", "crash3", "broken", "few", "bad"):
            with tempfile.TemporaryDirectory() as t:
                t = Path(t)
                MIN_PAIRS = 25 if case == "few" else 5
                BOUNDS, FUTILITY = ((99, 99, 2.005), -1e9) if case in ("crash2", "crash3", "broken") else (keep_b, keep_f)
                boom = {"crash": 12, "crash2": 40, "crash3": 70, "broken": 40}.get(case)
                pairs_per_hour = lambda base: 100
                clock, n_played = [1000.0], [0]

                def fake_play(base, d, i, seed, cpu):
                    n_played[0] += 1
                    clock[0] += 1000 if case in ("deadline", "crash", "few") else 1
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
                    run(t, 1000 + 8 * 3600, cpus=[1], now=lambda: clock[0])
                    raise AssertionError("started too slow")
                assert not (t / "work/START.json").exists()
                pairs_per_hour = lambda base: 400
                go = lambda: run(t, 1000 + 8 * 3600, cpus=[1, 2, 3], now=lambda: clock[0])
                if case == "bad":                         # 使えない組が 6 つ: 締め切りのあとに打ち直しても終わりまで行かない
                    for _ in range(3):
                        try:
                            go()
                            raise AssertionError("went on with 6 bad pairs")
                        except SystemExit:
                            clock[0] += 9 * 3600
                    assert not (t / "work/END.json").exists()
                    continue
                try:
                    go()
                except SystemExit as e:
                    assert boom and e.code == 5
                    if case == "broken":                  # 済んだ記録が空で残った → 指し直す
                        pair_path(t / "work/games", 3).write_text("")
                    clock[0] += 9 * 3600 if case == "crash" else 0    # 締め切りを過ぎてから再開: 配ってあった組だけ埋めて終わる
                    assert len(list((t / "work/games").glob("*.part"))) >= 1
                    go()
                    assert len((t / "work/starts.jsonl").read_text().splitlines()) == 2
                end = json.loads((t / "work/END.json").read_text())
                if case in ("crash2", "crash3", "broken"):   # 2・3 回目の途中で止まっても最後まで行く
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
        assert "FS_LOOK k=1 STOP" in said and not any(x in said.split("FS_VERDICT")[0] for x in ("elo", "STRONGER", "win", "wdl")), said[:400]
    finally:
        sys.stdout = stdout
        MIN_PAIRS, LOOKS, play, check_files, ready, mem_available_gb, pairs_per_hour = save
        BOUNDS, FUTILITY = keep_b, keep_f
    print("FS_SELFTEST_OK")


def main():
    a = sys.argv[1:]
    if a[:1] == ["selftest"] and len(a) == 1:
        selftest()
    elif a[:1] == ["sim"] and len(a) == 1:
        sim()
    elif a[:1] == ["make-ref"] and len(a) == 3:
        make_ref(a[1], [int(x) for x in a[2].split(",")])
    elif a[:1] in (["gate"], ["smoke"]) and len(a) in (2, 3):
        cpus = [int(x) for x in a[2].split(",")] if len(a) == 3 else CPUS
        with lock(a[1]):
            (gate if a[0] == "gate" else smoke)(a[1], cpus)
    elif a[:1] == ["run"] and len(a) == 3:
        with lock(a[1]):
            run(a[1], float(a[2]))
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
