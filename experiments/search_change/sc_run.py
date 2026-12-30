#!/usr/bin/env python3
"""置換表の静的評価の使い回し (0010) の測りの起動役。事前登録は PLAN_2026-12-23_search_change.md §4〜§7。

  python3 experiments/search_change/sc_run.py prep                      # E コア (CPU 16〜19) だけの門。PGO なしのビルドで
  python3 experiments/search_change/sc_run.py run STAGE [STAGE ...]     # 段を書いた順に流す。済んだ段は飛ばす
      build    PGO のビルド 4 本 (A1 B1 A2 B2)。コンパイルは CPU 20-27, 学習の bench は CPU 8 と 20
      gate     B の 2 本を本番のバイナリと, A の 2 本を prep を通った PGO なしの A と照らす (gate.sh, CPU 8・10・17・19) + 入玉宣言
      one_p    P コア 1 スレッド (CPU 8), 4 回
      one_e    E コア 1 スレッド (CPU 16), 2 回 (記録だけ)
      mtcheck  検査用のビルドを 24 スレッドで (足し込みの照らし, 競合の数)
      mt       24 スレッド (CPU 4-27), 1 局面 2,000 万ノード, 4 回
      mt_deep  24 スレッド, 1 局面 1 億ノード, 本番と同じ 8 GB の置換表, 1 回
      judge    語を 1 回だけ出す
  python3 experiments/search_change/sc_run.py restart STAGE             # too_noisy で止まった測りを初めから (測りごとに 1 回だけ)
  python3 experiments/search_change/sc_run.py selftest

印: 段の終わり `SC_STAGE_DONE stage=…`, 全部の終わり `SC_RUN_DONE`, 止まったとき `SC_STOP reason=…` (終了コード 3)。
最後の行は必ず `SC_EXIT rc=…`。途中で止まったら同じ命令で続きから流れる (済んだ回は残し, 途中の回は初めから)。
速さの値は judge まで画面にもログにも出さない (回の数・ほかの仕事の割合・温度だけを出す)。
"""
import fcntl
import hashlib
import json
import math
import os
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/yaneuraou_win"))
import usi_probe  # noqa: E402

DATA = Path(os.environ.get("DATA_ROOT", os.path.expanduser("~/binbo-shogi-data")))
REG = Path(os.environ.get("SC_REG", DATA / "work/search_change_20261223/run"))
EV = DATA / "eval_dirs/task313_base_dk15b-full-sfnn1536-e8-ftperm"
PROD = DATA / "engines/yaneuraou_binbo/speed-sfnn1536-vnni-pgo"
POS24 = DATA / "work/task312/positions_24.txt"
STATIC = DATA / "work/nps_perm/static5000.sfen"
SEARCH20 = DATA / "work/nps_perm/search20.sfen"
SPEED40 = DATA / "work/nps_perm/speed40.sfen"
SHA = {  # 決めた入力の指紋 (違えば止まる)
    EV / "nn.bin": "e681c372a085d065aa20311e96604946a2cdfd2be455fb9126efcddf9619609a",
    PROD: "ed4129bfc9106bbb4733fcba77388decddbaf2ffc117a9eddc7ff4bde4da9919",
    POS24: "afddc64e5adec68b6004bca717714e015943b1384f1e2fa79ca8b5dc5d9bd041",
    STATIC: "c64adb9d20ee724d7d95ca3deccdfcd6c1debc0731d673eafb5540dcde39ce6d",
    SEARCH20: "4a004c9f6739282907bd1d1634daa5cc39efb1297583419c5459a0f7eadb8f1a",
    SPEED40: "8b692a7a281c229dd0354f40056161b831e6d45d055b4119ba57221426eec82a",
}
BUILDS = ("A1", "B1", "A2", "B2")
# どの行も「A B B A」か「B A A B」。4 行で, どのビルドもどの順番に 1 回ずつ来て, どの隣り合わせも 1 回ずつ。
ORDER = (("A1", "B1", "B2", "A2"), ("B1", "A2", "A1", "B2"), ("A2", "B2", "B1", "A1"), ("B2", "A1", "A2", "B1"))
SPEED = {  # watch: ほかの仕事の割合を見る CPU。helper: 測りの道具 (python) を置く CPU。warm: 捨てる 1 回のノード数
    "one_p": dict(cpu="8", watch="8-9", helper="20-23", threads=1, hash=256, nodes=1_000_000, warm=1_000_000, rounds=4),
    "one_e": dict(cpu="16", watch="16-19", helper="20-23", threads=1, hash=256, nodes=1_000_000, warm=1_000_000, rounds=2),
    "mt": dict(cpu="4-27", watch="4-27", helper="4-27", threads=24, hash=1024, nodes=20_000_000, warm=20_000_000, rounds=4),
    "mt_deep": dict(cpu="4-27", watch="4-27", helper="4-27", threads=24, hash=8192, nodes=100_000_000, warm=20_000_000, rounds=1),
}
SHORT_MAX = 0.25          # 決めたノード数に届かない (詰みなどで先に終わる) 局面を除いてよい割合
FOREIGN_MAX = 0.03        # watch の CPU の時間のうち, ほかの仕事が使ってよい割合 (1 回の読みごと)
AROUND_MAX = 0.25         # CPU 4〜27 全体での同じ割合 (1 スレッドの測りの周りの仕事)
EXTRA_ROUNDS = 4          # 上の線を越えた回を捨てて流し直してよい数 (1 つの測りごと)
FASTER, DROP = 1.05, 1.03
WORD_STAGES = ("one_p", "mt", "mt_deep")
JUDGE_NEEDS = ("gate", "one_p", "one_e", "mtcheck", "mt", "mt_deep")


class Stop(Exception):
    pass


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cpus(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def write_json(path, d):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(path)


def stage_file(s):
    return REG / f"stage_{s}.json"


def check_inputs():
    for p, want in SHA.items():
        if sha256(p) != want:
            raise Stop(f"input_sha {p.name}")


# speed40 から除く 2 つ: 差分の形を選ぶのに使った 24 局面と重なるもの, 1,359 ノードで読みが終わるもの (どのビルドでも)
SHORT = "l5p1+P/3kl4/p+B1NpR3/1p1p1pg2/4N3p/5P1P1/PPSPPSS1P/3K5/LG3G2L b BSPrg2n2p 1"


def speed38():
    p = REG / "speed38.sfen"
    rows = [x.strip() for x in SPEED40.read_text().splitlines() if x.strip()]
    rows = [x for x in rows if x not in ("startpos", SHORT)]
    text = "".join((x if x.startswith("sfen ") else "sfen " + x) + "\n" for x in rows)
    if len(rows) != 38:
        raise Stop("speed38 rows")
    if not p.exists():
        p.write_text(text)
    if p.read_text() != text:
        raise Stop("speed38 differs")
    return p


# ---------------------------------------------------------------- 負荷の読み

def busy_jiffies():
    d = {}
    for line in open("/proc/stat"):
        f = line.split()
        if f[0].startswith("cpu") and f[0] != "cpu":
            v = list(map(int, f[1:9]))
            d[int(f[0][3:])] = v[0] + v[1] + v[2] + v[5] + v[6] + v[7]    # user nice system irq softirq steal
    return d


def proc_jiffies(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return int(f[11]) + int(f[12])


def child_of(pid):
    try:
        c = open(f"/proc/{pid}/task/{pid}/children").read().split()
        return int(c[0]) if c else None
    except OSError:
        return None


HZ = os.sysconf("SC_CLK_TCK")
CORETEMP = next((Path(h) for h in sorted(Path("/sys/class/hwmon").glob("hwmon*"))
                 if (h / "name").read_text().strip() == "coretemp"), None)


def temp_c():
    try:
        return int((CORETEMP / "temp1_input").read_text()) / 1000
    except (OSError, TypeError, ValueError):
        return None


def throttle():
    return int(Path("/sys/devices/system/cpu/cpu8/thermal_throttle/package_throttle_count").read_text())


def foreign_share(b0, b1, own, t, cset):
    """cset の CPU の時間のうち, own (自分のエンジンの jiffies) のほかが使った割合。"""
    return max(0.0, sum(b1[c] - b0[c] for c in cset) - own) / (t * HZ * len(cset))


class Monitor(threading.Thread):
    """測りの間, 0.25 秒ごとに, 自分のエンジンの CPU 時間と CPU ごとの忙しさを同じ時に読む。"""

    def __init__(self, probe_pid, watch):
        super().__init__(daemon=True)
        self.pid, self.watch, self.halt = probe_pid, cpus(watch), threading.Event()
        self.first = self.last = None
        self.freq, self.temp = [], []

    def run(self):
        eng, n = None, 0
        while not self.halt.is_set():
            try:
                eng = eng or child_of(self.pid)
                if eng:
                    s = (time.monotonic(), busy_jiffies(), proc_jiffies(eng))
                    self.first = self.first or s
                    self.last = s
                    n += 1
                    if n % 8 == 1:      # 2 秒ごと
                        self.freq.append(st.mean(int(open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read())
                                                 for c in self.watch) / 1e6)
                        self.temp += [t for t in (temp_c(),) if t is not None]
            except (OSError, IndexError, ValueError):
                pass        # エンジンが終わる瞬間の読み損ね
            self.halt.wait(0.25)

    def result(self):
        self.halt.set()
        self.join()
        if not self.first or self.last[0] - self.first[0] < 1:
            return None
        (t0, b0, e0), (t1, b1, e1) = self.first, self.last
        return dict(foreign=foreign_share(b0, b1, e1 - e0, t1 - t0, self.watch),       # 丸めない (線と照らすのはこの値)
                    around=foreign_share(b0, b1, e1 - e0, t1 - t0, range(4, 28)),
                    ghz=round(st.mean(self.freq), 3), temp_max=max(self.temp, default=None), secs=round(t1 - t0, 1))


def precheck(stage):
    """始める前の 10 秒。空いていなければ待たずに止まる。"""
    c = SPEED[stage]
    b0, t0 = busy_jiffies(), time.monotonic()
    time.sleep(10)
    b1, t = busy_jiffies(), time.monotonic() - t0
    w, a = foreign_share(b0, b1, 0, t, cpus(c["watch"])), foreign_share(b0, b1, 0, t, range(4, 28))
    log(f"SC_PRECHECK stage={stage} watch={w:.4f} around={a:.4f}")
    if w > FOREIGN_MAX or a > AROUND_MAX:
        raise Stop(f"busy stage={stage} watch={w:.4f} around={a:.4f}")
    mem = next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) // 1024
    if mem < c["hash"] + 2048:
        raise Stop(f"memory stage={stage} available={mem}MB")


# ---------------------------------------------------------------- 速さ

def load_probe(path):
    recs = [json.loads(x) for x in Path(path).read_text().splitlines()]
    head = [r for r in recs if r["kind"] == "header"]
    pos = [r for r in recs if r["kind"] == "pos"]
    foot = [r for r in recs if r["kind"] == "footer"]
    if len(head) != 1 or len(foot) != 1:
        raise Stop(f"probe_incomplete {path}")
    return head[0], pos, foot[0]


def check_probe(path, stage, engine_sha, nodes=None):
    c = SPEED[stage]
    h, pos, f = load_probe(path)
    want = read_positions(speed38())
    ok = (h["engine_sha256"] == engine_sha and h["nn_sha256"] == SHA[EV / "nn.bin"] and [p["position"] for p in pos] == want
          and h["nodes"] == (nodes or c["nodes"]) and h["cpu"] == c["cpu"] and h["options"]["Threads"] == str(c["threads"])
          and h["options"]["USI_Hash"] == str(c["hash"]) and f["engine_rc"] == 0 and all(p["nodes"] is not None for p in pos))
    if not ok:
        raise Stop(f"probe_bad {path}")
    return pos


def same_key(pos):
    return [(p["position"], p["bestmove"], p["nodes"], p["score"], p["depth"], p["info_sha"]) for p in pos]


def valid_round(runs):
    """この回を数えるか。ほかの仕事の割合だけで決める (速さは見ない)。"""
    return all(x["foreign"] <= FOREIGN_MAX and x["around"] <= AROUND_MAX for x in runs)


def round_nps(rounds, limit):
    """rounds: [{ビルド: 局面ごとの記録}]。どれか 1 回でも limit に届かなかった (か時間が 0 の) 局面は, 全部の回と全部のビルドから除く。
    (回ごとの {ビルド: nps}, 除いた局面の番号) を返す。除きすぎたら止まる。"""
    n = len(next(iter(rounds[0].values())))
    short = sorted({i for r in rounds for pos in r.values() for i, p in enumerate(pos) if p["nodes"] < limit or not p["time_ms"]})
    if len(short) > SHORT_MAX * n:
        raise Stop(f"short_positions {len(short)}/{n}")
    use = [i for i in range(n) if i not in short]
    return [{b: sum(pos[i]["nodes"] for i in use) * 1000 / sum(pos[i]["time_ms"] for i in use) for b, pos in r.items()} for r in rounds], short


def probe(stage, engine, out, tag, nodes=None):
    c = SPEED[stage]
    cmd = ["taskset", "-c", c["helper"], sys.executable, str(REPO / "tools/yaneuraou_win/usi_probe.py"), "--engine", str(engine),
           "--eval-dir", str(EV), "--positions", str(speed38()), "--nodes", str(nodes or c["nodes"]), "--threads", str(c["threads"]),
           "--hash", str(c["hash"]), "--cpu", c["cpu"], "--preset", "probe", "--out", str(out), "--tag", tag]
    th0 = throttle()
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    m = Monitor(p.pid, c["watch"])
    m.start()
    err = p.communicate()[1]
    r = m.result()
    if p.returncode != 0 or r is None:
        f = REG / "logs" / f"probe_failed-{tag}-{time.time_ns()}.txt"      # 原文には途中の nps が入りうるので, 画面とログには出さない
        f.write_text(err)
        raise Stop(f"probe_failed {tag} rc={p.returncode} see={f.name} (judge まで開かない)")
    r["throttle"] = throttle() - th0
    return r


def engines():
    g = json.loads(stage_file("gate").read_text())
    for b in BUILDS:
        if sha256(REG / "bin" / b) != g["engines"][b]:
            raise Stop(f"engine_sha {b}")
    return g["engines"]


def rounds_done(stage):
    p = REG / "speed" / stage / "rounds.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def next_round(done, total):
    """(次の回, 何回目の試みか) か None (全部済み)。捨てた回が EXTRA_ROUNDS を越えたら止まる。"""
    bad = [r for r in done if not r["valid"]]
    if len(bad) > EXTRA_ROUNDS:
        raise Stop(f"too_noisy discarded={len(bad)}")
    good = {r["round"] for r in done if r["valid"]}
    for r in range(1, total + 1):
        if r not in good:
            return r, 1 + sum(x["round"] == r for x in bad)
    return None


def stage_speed(stage):
    eng = engines()
    d = REG / "speed" / stage
    d.mkdir(parents=True, exist_ok=True)
    total = SPEED[stage]["rounds"]
    nx = next_round(rounds_done(stage), total)
    stage_table(stage, eng, partial=True)
    if nx is None:
        return dict(rounds=total)
    os.sched_setaffinity(0, cpus(SPEED[stage]["helper"]))       # 起動役と見張りを, 測る CPU の外へ
    precheck(stage)
    for b in ORDER[(nx[0] - 1) % 4]:                            # 捨てる 1 回 (温度をそろえる)。次の回と同じ順で 4 本
        out = d / f"warmup-{b}.jsonl"
        probe(stage, REG / "bin" / b, out, f"{stage}-warmup-{b}", SPEED[stage]["warm"])
        check_probe(out, stage, eng[b], SPEED[stage]["warm"])
    while (nx := next_round(rounds_done(stage), total)) is not None:
        r, tr = nx
        runs = []
        for k, b in enumerate(ORDER[(r - 1) % 4]):
            out = d / f"r{r}t{tr}-{k}-{b}.jsonl"
            m = probe(stage, REG / "bin" / b, out, f"{stage}-r{r}t{tr}-{b}")
            pos = check_probe(out, stage, eng[b])
            if SPEED[stage]["threads"] == 1:
                ref = REG / "speed" / f"same_ref_{b[0]}.json"
                if [list(x) for x in same_key(pos)] != json.loads(ref.read_text()):
                    raise Stop(f"not_same {out.name}")
            runs.append(dict(build=b, file=out.name, sha256=sha256(out), **m))
            if not valid_round(runs):       # この回は捨てると決まったので, 残りの読みを流さない
                break
        valid = valid_round(runs)
        with open(d / "rounds.jsonl", "a") as f:
            f.write(json.dumps(dict(round=r, tries=tr, valid=valid, runs=runs, finished=time.strftime("%F %T"))) + "\n")
        log(f"SC_ROUND stage={stage} round={r}/{total} try={tr} valid={int(valid)} foreign_max={max(x['foreign'] for x in runs):.4f} "
            f"around_max={max(x['around'] for x in runs):.4f} temp_max={max(x['temp_max'] or 0 for x in runs):.0f} "
            f"throttle={sum(x['throttle'] for x in runs)}")
        if not valid and next_round(rounds_done(stage), total):
            precheck(stage)             # 横の仕事が続いているなら, 済んだ回を残して busy で止まる (too_noisy まで数えない)
        stage_table(stage, eng, partial=True)            # 届かない局面が多すぎたら, 残りを流さずにここで止まる
    return dict(rounds=total, discarded=sum(not x["valid"] for x in rounds_done(stage)))


def restart(stage):
    """too_noisy で止まった測りを初めから。測りごとに 1 回だけ。置き場ごと old/ へ移す (速さは見ない)。"""
    if stage not in SPEED or stage_file(stage).exists():
        raise Stop(f"restart_not_allowed {stage}")
    try:
        next_round(rounds_done(stage), SPEED[stage]["rounds"])
    except Stop:
        pass
    else:
        raise Stop(f"restart_not_noisy {stage}")
    old = REG / "old" / f"noisy-{stage}"
    if old.exists():
        raise Stop(f"restart_used {stage}")
    old.parent.mkdir(exist_ok=True)
    (REG / "speed" / stage).rename(old)
    log(f"SC_RESTART stage={stage}")


# ---------------------------------------------------------------- 検査用のビルド, 門

def drive(engine, positions, nodes, threads, hash_mb, cpu):
    """1 つのプロセスで局面を順に読ませ, (局面ごとの bestmove・score・nodes・depth・途中の読み筋の指紋, stderr の BINBO_REUSE_CHECK の数) を返す。"""
    err = REG / "logs" / f"drive-{os.getpid()}.err"
    with open(err, "w") as ef:
        p = subprocess.Popen(["taskset", "-c", cpu, "nice", "-n", "19", str(engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=ef, text=True, bufsize=1, cwd=REG / "logs")

        def send(s):
            p.stdin.write(s + "\n")
            p.stdin.flush()

        def until(tok):
            infos = []
            for line in p.stdout:
                if line.startswith(tok):
                    return line.split(), infos
                if line.startswith("info ") and " pv " in line:
                    infos.append(usi_probe.parse_info(line.rstrip("\n")))
            raise Stop(f"engine_closed {engine}")
        send("usi")
        until("usiok")
        for k, v in (("Threads", threads), ("USI_Hash", hash_mb), ("EvalDir", EV), ("USI_OwnBook", "false"), ("BookFile", "no_book"),
                     ("FV_SCALE", 16), ("PvInterval", 0)):
            send(f"setoption name {k} value {v}")
        res = []
        for q in positions:
            send("isready")
            until("readyok")
            send("usinewgame")
            send(f"position {q}")
            send(f"go nodes {nodes}")
            bm, infos = until("bestmove")
            seq = [[i.get(k) for k in ("depth", "seldepth", "score", "nodes", "pv")] for i in infos]     # usi_probe.py と同じ指紋
            last = infos[-1]
            res.append([bm[1], last["score"], last["nodes"], last["depth"], hashlib.sha256(json.dumps(seq).encode()).hexdigest()[:16]])
        send("quit")
        rc = p.wait(60)
    if rc != 0:
        raise Stop(f"engine_rc {rc}")
    line = [x for x in err.read_text().splitlines() if x.startswith("BINBO_REUSE_CHECK")]
    return res, ({k: int(v) for k, v in (kv.split("=") for kv in line[0].split()[1:])} if line else None)


def read_positions(p):
    return [x.strip() for x in Path(p).read_text().splitlines() if x.strip() and not x.startswith("#")]


def sh(cmd, out=None):
    r = subprocess.run([str(x) for x in cmd], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if out:
        Path(out).write_text(r.stdout)
    return r.returncode, r.stdout


def built(b):
    """作り終わったか: 記録 BUILD_INFO.tsv の最後の行の指紋が, 今のバイナリと同じ。"""
    f, info = REG / "bin" / b, REG / "BUILD_INFO.tsv"
    rows = [x.split("\t") for x in info.read_text().splitlines()] if info.exists() else []
    rows = [x for x in rows if x[0] == b and len(x) == 7]
    return f.exists() and bool(rows) and rows[-1][3] == sha256(f)


def stage_build():
    for b in BUILDS:                       # A と B を交互に作る
        if built(b):
            log(f"SC_BUILD already {b}")
        else:
            for x in (REG / "trees" / b, REG / "bin" / b):       # 前の回が途中で止まった木とバイナリ。消さずに移す
                if x.exists():
                    (REG / "old").mkdir(exist_ok=True)
                    x.rename(REG / "old" / f"{x.parent.name}-{b}-{time.time_ns()}")
            rc, o = sh([REPO / "experiments/search_change/build_engine.sh", b, b[0], "pgo", "20-27", "8"])
            if rc != 0:
                raise Stop(f"build {b} {o[-300:]}")
        log(f"SC_BUILT {b} {sha256(REG / 'bin' / b)}")
    return {b: sha256(REG / "bin" / b) for b in BUILDS}


def stage_gate():
    if json.loads((REG / "prep.json").read_text())["word"] != "PREP_OK":
        raise Stop("prep")
    eng = {b: sha256(REG / "bin" / b) for b in BUILDS}
    if eng != json.loads(stage_file("build").read_text())["result"]:
        raise Stop("engine_sha_after_build")
    if {eng["A1"], eng["A2"]} & {eng["B1"], eng["B2"]}:
        raise Stop("same_binary")
    plain = json.loads((REG / "prep.json").read_text())["engines"]["p16-A"]
    if sha256(REG / "bin/p16-A") != plain:
        raise Stop("engine_sha p16-A")
    for b in BUILDS:                    # B は本番のバイナリと, A は prep を通った PGO なしの A と照らす
        ref = PROD if b[0] == "B" else REG / "bin/p16-A"
        rc, o = sh(["bash", "experiments/engine_speed/gate.sh", REG / "gate" / b, ref, REG / "bin" / b, EV], REG / "logs" / f"gate-{b}.txt")
        if rc != 0 or o.strip().splitlines()[-1] != "GATE_OK":
            raise Stop(f"gate {b}")
        log(f"SC_GATE {b} OK")
    for b in ("A1", "A2"):
        kachi(REG / "bin" / b, "8")
        log(f"SC_KACHI {b} 7/7")
    return eng


def kachi(engine, cpu):
    rc, o = sh(["taskset", "-c", cpu, sys.executable, "tools/denryusen/check_kachi.py", "--engine", engine, "--evaldir", EV],
               REG / "logs" / f"kachi-{Path(engine).name}.txt")
    if rc != 0 or "# 7/7" not in o:
        raise Stop(f"kachi {engine}")


def stage_mtcheck():
    precheck("mt")
    eng = json.loads((REG / "prep.json").read_text())["engines"]
    out = {}
    for name in ("p64-C", "p16-C"):
        if sha256(REG / "bin" / name) != eng[name]:
            raise Stop(f"engine_sha {name}")
        _, c = drive(REG / "bin" / name, read_positions(speed38()), 2_000_000, 24, 1024, "4-27")
        log(f"SC_MTCHECK {name} " + " ".join(f"{k}={v}" for k, v in c.items()))
        if c["bad"] != 0 or c["compared"] == 0:
            raise Stop(f"mtcheck bad_accumulator {name}")
        out[name] = c
    return out


def prep():
    """PGO なしのビルドの門。CPU 16〜19 だけ, nice 19。速さは出さない。"""
    os.sched_setaffinity(0, range(16, 20))
    check_inputs()
    R, B = {}, REG / "bin"
    d = REG / "prep"
    d.mkdir(parents=True, exist_ok=True)

    def fail(name, ok, **kw):
        R[name] = dict(ok=bool(ok), **kw)
        log(f"SC_PREP {name} {'OK' if ok else 'NG'} " + " ".join(f"{k}={v}" for k, v in kw.items()))
        if not ok:
            write_json(REG / "prep.json", dict(word="PREP_NG", results=R))
            raise Stop(f"prep {name}")

    eng = {"prod": PROD, **{n: B / n for n in ("p16-A", "p16-B", "p64-A", "p64-B", "p64-C", "p16-C", "p64-Cbreak", "p64-Ckeep", "p16-Crepair")}}
    # 1. 静的評価 5,000
    ref = None
    for n in ("prod", "p16-B", "p16-A", "p64-A"):
        o = d / f"static-{n}.json"
        r = subprocess.run(["taskset", "-c", "16", "nice", "-n", "19", sys.executable, "experiments/nps_perm/engine_run.py", "static",
                            "--engine", str(eng[n]), "--eval-dir", str(EV), "--sfens", str(STATIC), "--log", str(d / f"static-{n}.log")],
                           cwd=REPO, stdout=open(o, "w"))
        v = json.loads(o.read_text())["results"]
        ref = ref or v
        fail(f"static5000 {n}", r.returncode == 0 and len(v) == 5000 and None not in v and v == ref)

    # 4. 足し込みと置換表の値の照らし (検査用のビルド)
    pos = read_positions(POS24) + read_positions(speed38())
    def check(n, tag, ps, *a):
        res, c = drive(eng[n], ps, *a)
        write_json(d / f"check-{tag}-{n}.json", dict(engine=n, nodes=a[0], threads=a[1], hash=a[2], positions=ps, results=res, counts=c))
        return res, c
    plain, _ = check("p64-A", "t1", pos, 300_000, 1, 16, "16")
    got, c = check("p64-C", "t1", pos, 300_000, 1, 16, "16")
    fail("check 1thread key64", got == plain and c["bad"] == 0 and c["tt_main_diff"] == c["tt_qs_diff"] == c["tt_qsnp_diff"] == 0
         and min(c[k] for k in ("already", "parent", "ancestor", "cache", "null_copy", "hook_move", "hook_null", "tt_main", "tt_qs", "tt_qsnp")) > 0, **c)
    keep, c = check("p64-Ckeep", "t1", pos, 300_000, 1, 16, "16")
    fail("check 1thread key64 without_0011 (record)", c["bad"] == 0, same_as_with_0011=sum(x == y for x, y in zip(keep, got)), **c)
    _, c = check("p64-Cbreak", "t1", pos[:6], 300_000, 1, 16, "16")
    fail("check negative_control", c["bad"] > 0, **c)
    _, c = check("p16-C", "t1", pos, 300_000, 1, 16, "16")
    fail("check 1thread key16 (tt_diff is a record)", c["bad"] == 0, **c)
    # 違いの原因: 計算し直した値と違う所だけを戻した A (16 ビットの鍵) は, B と同じ読みになるか
    ps = read_positions(speed38())
    b16, _ = check("p16-B", "s1m", ps, 1_000_000, 1, 256, "16")
    a16, _ = check("p16-A", "s1m", ps, 1_000_000, 1, 256, "16")
    r16, c = check("p16-Crepair", "s1m", ps, 1_000_000, 1, 256, "16")
    fail("cause key16 repair (record)", c["bad"] == 0, A_same_as_B=sum(x == y for x, y in zip(a16, b16)),
         repaired_same_as_B=sum(x == y for x, y in zip(r16, b16)), **c)
    for n in ("p64-C", "p64-Ckeep", "p16-C"):
        _, c = check(n, "t4", pos, 1_000_000, 4, 16, "16-19")
        fail(f"check 4threads {n} (tt_diff is a record)", c["bad"] == 0, **c)

    # 2. ノード固定 (読み筋の列の指紋まで)
    def nodes(n, tag, pos, nd, h):
        o = d / f"{tag}-{n}.jsonl"
        rc, _ = sh(["nice", "-n", "19", "taskset", "-c", "19", sys.executable, "tools/yaneuraou_win/usi_probe.py", "--engine", eng[n],
                    "--eval-dir", EV, "--positions", pos, "--nodes", nd, "--threads", 1, "--hash", h, "--cpu", "16", "--preset", "probe",
                    "--out", o, "--tag", tag])
        if rc != 0:
            raise Stop(f"prep probe {n}")
        return [list(x) for x in same_key(load_probe(o)[1])]
    for tag, pair, pos, nd, h, npos in (
            ("n2m-h16", ("p64-B", "p64-A"), POS24, 2_000_000, 16, 24),
            ("s1m-h16", ("p64-B", "p64-A"), speed38(), 1_000_000, 16, 38),
            ("n300k-h256", ("prod", "p16-B", "p16-A"), POS24, 300_000, 256, 24),
            ("s1m-h256", ("prod", "p16-B"), speed38(), 1_000_000, 256, 38)):
        rs = [nodes(n, tag, pos, nd, h) for n in pair]
        fail(f"{tag} {'='.join(pair)}", all(x == rs[0] for x in rs) and len(rs[0]) == npos, positions=npos)
        if tag == "s1m-h256":           # 1 スレッドの速さの測りの手本 (A は 16 ビットの鍵の取り違えで B と違いうる。数を記録)
            (REG / "speed").mkdir(exist_ok=True)
            a = nodes("p16-A", tag, pos, nd, h)
            write_json(REG / "speed" / "same_ref_B.json", rs[0])
            write_json(REG / "speed" / "same_ref_A.json", a)
            fail("s1m-h256 p16-A (record)", len(a) == npos, same_as_B=sum(x == y for x, y in zip(a, rs[0])),
                 bestmove_differs=sum(x[1] != y[1] for x, y in zip(a, rs[0])))

    # 3. 深さ固定
    def depth(n):
        o = d / f"depth16-{n}.json"
        rc, _ = sh(["nice", "-n", "19", sys.executable, "experiments/engine_speed/depth_probe.py", "--engine", eng[n], "--eval-dir", EV,
                    "--sfens", SEARCH20, "--depth", 16, "--cpu", "17", "--out", o])
        j = json.loads(o.read_text())
        return j["results"] if rc == 0 and j["rc"] == 0 and len(j["results"]) == 20 and all(x["seq"] for x in j["results"]) else None
    for pair in (("p64-B", "p64-A"), ("prod", "p16-B")):
        rs = [depth(n) for n in pair]
        fail(f"depth16 {'='.join(pair)}", rs[0] is not None and all(x == rs[0] for x in rs))
    a = depth("p16-A")
    fail("depth16 p16-A (record)", a is not None, same_as_B=sum(x == y for x, y in zip(a or [], rs[0])),
         bestmove_differs=sum(x["bestmove"] != y["bestmove"] for x, y in zip(a or [], rs[0])))

    # 5. 入玉宣言
    kachi(eng["p16-A"], "17")
    fail("kachi p16-A", True)
    write_json(REG / "prep.json", dict(word="PREP_OK", results=R, engines={k: sha256(v) for k, v in eng.items()}, finished=time.strftime("%F %T")))
    log("SC_PREP_DONE PREP_OK")


# ---------------------------------------------------------------- 語

def word(ratios):
    """ratios: {測り: 回ごとの比}。WORD_STAGES の中央値と, 全部の回で 1 を越えたかだけで決める。"""
    med = {s: st.median(ratios[s]) for s in WORD_STAGES}
    if all(m >= FASTER for m in med.values()) and all(x > 1 for s in WORD_STAGES for x in ratios[s]):
        return "FASTER"
    if any(m < DROP for m in med.values()):
        return "DROP"
    return "SMALL"


def round_ratio(nps):
    return math.sqrt(nps["A1"] * nps["A2"] / (nps["B1"] * nps["B2"]))


def stage_table(s, eng, partial=False):
    """1 つの測りの記録を照らし直して, 回ごとの比と並べて書く値を作る。partial: 途中まで (届かない局面の数だけを見る)。"""
    c = SPEED[s]
    good = sorted((r for r in rounds_done(s) if r["valid"]), key=lambda r: r["round"])
    if [r["round"] for r in good] != list(range(1, (len(good) if partial else c["rounds"]) + 1)):
        raise Stop(f"judge_rounds {s}")
    if not good:
        return None
    recs = []
    for r in good:
        if tuple(x["build"] for x in r["runs"]) != ORDER[(r["round"] - 1) % 4] or not valid_round(r["runs"]):
            raise Stop(f"judge_round {s} {r['round']}")
        for x in r["runs"]:
            if sha256(REG / "speed" / s / x["file"]) != x["sha256"]:
                raise Stop(f"judge_sha {x['file']}")
        recs.append({x["build"]: check_probe(REG / "speed" / s / x["file"], s, eng[x["build"]]) for x in r["runs"]})
    rows, short = round_nps(recs, c["nodes"])
    ratios = [round_ratio(n) for n in rows]
    m = {b: st.median(n[b] for n in rows) for b in BUILDS}
    return dict(median=st.median(ratios), rounds=ratios, median_nps=m, A1_over_A2=m["A1"] / m["A2"], B1_over_B2=m["B1"] / m["B2"],
                discarded=sum(not x["valid"] for x in rounds_done(s)), short_positions=short)


def finish(w, table, early=None):
    """語の正本を先に書き, それから出す。"""
    res = dict(word=w, table=table, early=early)
    write_json(stage_file("judge"), dict(stage="judge", result=res, finished=time.strftime("%F %T")))
    for s, t in table.items():
        log(f"SC_RATIO stage={s} median={t['median']:.4f} min={min(t['rounds']):.4f} max={max(t['rounds']):.4f} "
            f"A1/A2={t['A1_over_A2']:.4f} B1/B2={t['B1_over_B2']:.4f} discarded={t['discarded']} short={len(t['short_positions'])} "
            + " ".join(f"{b}={v:.0f}" for b, v in t["median_nps"].items()))
    log(f"SEARCH_CHANGE_WORD={w}" + (f" early={early}" if early else ""))
    return res


def early_drop(s):
    """語に使う測りが済むたびに見る。1.03 未満なら, 残りの測りが何であっても語は DROP なので, そこで語を出して終わる。
    そうでなければ「続ける」とだけ出す (値は出さない)。"""
    eng = engines()
    if stage_table(s, eng)["median"] < DROP:
        finish("DROP", {x: stage_table(x, eng) for x in SPEED if stage_file(x).exists()}, early=s)     # 済んだ測りは全部並べる
    else:
        log(f"SC_CONTINUE after={s}")


def stage_judge():
    for s in JUDGE_NEEDS:
        if not stage_file(s).exists():
            raise Stop(f"judge_needs {s}")
    eng = engines()
    table = {s: stage_table(s, eng) for s in SPEED}
    return finish(word({s: t["rounds"] for s, t in table.items()}), table)


STAGES = {"build": stage_build, "gate": stage_gate, "one_p": lambda: stage_speed("one_p"), "one_e": lambda: stage_speed("one_e"),
          "mtcheck": stage_mtcheck, "mt": lambda: stage_speed("mt"),
          "mt_deep": lambda: stage_speed("mt_deep"), "judge": stage_judge}


def tool_sha():
    h = hashlib.sha256()
    for p in ("experiments/search_change/sc_run.py", "experiments/search_change/build_engine.sh", "tools/yaneuraou_win/usi_probe.py",
              "tools/yaneuraou_win/compare_probe.py", "experiments/engine_speed/gate.sh", "experiments/engine_speed/depth_probe.py",
              "experiments/nps_perm/engine_run.py", "tools/denryusen/check_kachi.py", "engines_patches/yaneuraou/0010-reuse-tt-static-eval.diff",
              "engines_patches/yaneuraou/0011-no-corrected-eval-in-tt.diff",
              "engines_patches/yaneuraou/0010-check-reused-accumulator.diff", "engines_patches/yaneuraou/combined-ABCDE-hm2-dx-speed.diff"):
        h.update((p + sha256(REPO / p)).encode())
    return h.hexdigest()


def run(stages):
    bad = [s for s in stages if s not in STAGES]
    if bad or not stages:
        raise Stop(f"unknown_stage {bad}")
    check_inputs()
    ts, f = tool_sha(), REG / "run_config.json"
    if f.exists() and json.loads(f.read_text())["tool_sha"] != ts:
        raise Stop("tools_changed_since_first_start")
    if not f.exists():
        write_json(f, dict(tool_sha=ts, first_start=time.strftime("%F %T")))
    log(f"SC_START stages={','.join(stages)} tools={ts[:16]}")
    for s in stages:
        os.sched_setaffinity(0, range(4, 28))
        if stage_file("judge").exists():
            log(f"SC_STAGE_SKIP stage={s} (word already given: {stage_file('judge').name})")
            continue
        if stage_file(s).exists():
            log(f"SC_STAGE_SKIP stage={s} (done)")
            if s in WORD_STAGES:
                early_drop(s)           # 前の起動が, 段の印を書いてから見る前に止まったとき
            continue
        log(f"SC_STAGE_START stage={s} load={os.getloadavg()[0]:.2f}")
        res = STAGES[s]()
        d = dict(stage=s, result=res, finished=time.strftime("%F %T"))
        if s == "gate":
            d["engines"] = res
        if s != "judge":
            write_json(stage_file(s), d)
        log(f"SC_STAGE_DONE stage={s}")
        if s in WORD_STAGES:
            early_drop(s)
    log("SC_RUN_DONE")


def selftest():
    # 順: どのビルドもどの順番に 1 回, 直線の流れ (温度など) が打ち消し合う
    for k in range(4):
        assert {row[k] for row in ORDER} == set(BUILDS)
    for row in ORDER:
        assert sum(k for k, b in enumerate(row) if b[0] == "A") == sum(k for k, b in enumerate(row) if b[0] == "B") == 3
    assert len({(a, b) for row in ORDER for a, b in zip(row, row[1:])}) == 12
    # 語
    w = lambda p, m, d=(1.2, 1.2): word(dict(one_p=p, mt=m, mt_deep=list(d)))
    assert w([1.1] * 4, [1.1] * 4, [1.04, 1.04]) == "SMALL" and w([1.1] * 4, [1.1] * 4, [1.02, 1.02]) == "DROP"
    assert w([1.05] * 8, [1.05] * 8) == "FASTER"
    assert w([1.10] * 8, [1.0499] * 8) == "SMALL"
    assert w([1.10] * 8, [1.0299] * 8) == "DROP"
    assert w([1.02] * 8, [1.10] * 8) == "DROP"
    assert w([1.03] * 8, [1.03] * 8) == "SMALL"
    assert w([1.10] * 7 + [0.99], [1.10] * 8) == "SMALL"
    assert abs(round_ratio(dict(A1=121, A2=100, B1=100, B2=100)) - 1.1) < 1e-12
    # 回の数え方: 捨てた回は同じ順で流し直し, 多すぎたら止まる
    g = lambda r, v: dict(round=r, valid=v)
    assert next_round([], 8) == (1, 1)
    assert next_round([g(1, True), g(2, False)], 8) == (2, 2)
    assert next_round([g(1, True), g(2, False), g(2, True)], 8) == (3, 1)
    assert next_round([g(r, True) for r in range(1, 9)], 8) is None
    try:
        next_round([g(1, False)] * (EXTRA_ROUNDS + 1), 8)
        raise AssertionError("no stop")
    except Stop:
        pass
    assert next_round([g(1, False)] * EXTRA_ROUNDS, 8) == (1, EXTRA_ROUNDS + 1)
    # 丸める前の値で線と照らす
    ok = dict(foreign=FOREIGN_MAX, around=AROUND_MAX)
    assert valid_round([ok] * 4)
    assert not valid_round([ok] * 3 + [dict(ok, foreign=0.03004)]) and not valid_round([ok] * 3 + [dict(ok, around=0.25004)])
    # 決めたノード数に届かない局面は, 全部の回・全部のビルドから除く
    P = lambda n, t: dict(nodes=n, time_ms=t)
    full = {b: [P(100, 10)] * 3 + [P(100, 50)] for b in BUILDS}
    cut = dict(full, B2=[P(100, 10)] * 3 + [P(7, 1)])
    rows, short = round_nps([full, cut], 100)
    assert short == [3] and all(v == 10000 for r in rows for v in r.values())
    try:
        round_nps([dict(full, A1=[P(1, 1)] * 2 + [P(100, 10)] * 2)], 100)
        raise AssertionError("no stop")
    except Stop:
        pass
    # 止まった測りのやり直しは 1 回だけ, ビルドは記録の指紋と合うときだけ済み
    global REG
    keep = REG
    with tempfile.TemporaryDirectory() as t:
        REG = Path(t)
        try:
            for k in range(2):
                (REG / "speed/mt").mkdir(parents=True)
                (REG / "speed/mt/rounds.jsonl").write_text("".join(json.dumps(g(1, False)) + "\n" for _ in range(EXTRA_ROUNDS + 1)))
                try:
                    restart("mt")
                    assert k == 0 and next_round(rounds_done("mt"), 4) == (1, 1)
                except Stop as e:
                    assert k == 1 and "restart_used" in str(e)
            # 記録から語まで: 比 1.02 の one_p で早い DROP, 1.10 なら続ける。届かない局面が多ければ途中で止まる
            global speed38
            keep38, sfens = speed38, [f"sfen p{i}" for i in range(8)]
            (REG / "pos.sfen").write_text("\n".join(sfens) + "\n")
            speed38 = lambda: REG / "pos.sfen"
            try:
                eng = {b: "sha-" + b for b in BUILDS}
                c = SPEED["one_p"]

                def make(ratio, rounds, short=0):
                    d = REG / "speed/one_p"
                    d.mkdir(parents=True, exist_ok=True)
                    lines = []
                    for k in range(1, rounds + 1):
                        runs = []
                        for b in ORDER[(k - 1) % 4]:
                            f = d / f"r{k}-{b}.jsonl"
                            ms = 1000 / (ratio if b[0] == "A" else 1)
                            pos = [dict(kind="pos", position=q, nodes=c["nodes"] - (i < short), time_ms=ms) for i, q in enumerate(sfens)]
                            head = dict(kind="header", engine_sha256=eng[b], nn_sha256=SHA[EV / "nn.bin"], nodes=c["nodes"], cpu=c["cpu"],
                                        options=dict(Threads="1", USI_Hash="256"))
                            f.write_text("\n".join(json.dumps(x) for x in [head, *pos, dict(kind="footer", engine_rc=0)]))
                            runs.append(dict(build=b, file=f.name, sha256=sha256(f), foreign=0.0, around=0.0))
                        lines.append(json.dumps(dict(round=k, tries=1, valid=True, runs=runs)))
                    (d / "rounds.jsonl").write_text("\n".join(lines) + "\n")
                make(1.02, 4)
                t1 = stage_table("one_p", eng)
                assert abs(t1["median"] - 1.02) < 1e-9 and t1["short_positions"] == [] and len(t1["rounds"]) == 4
                finish("DROP", dict(one_p=t1), early="one_p")
                assert json.loads(stage_file("judge").read_text())["result"]["word"] == "DROP"
                make(1.10, 2, short=2)
                assert stage_table("one_p", eng, partial=True)["short_positions"] == [0, 1]
                for kw in (dict(rounds=2, short=3, partial=True), dict(rounds=2, short=0, partial=False)):
                    make(1.10, kw["rounds"], kw["short"])
                    try:
                        stage_table("one_p", eng, partial=kw["partial"])
                        raise AssertionError("no stop")
                    except Stop:
                        pass
            finally:
                speed38 = keep38
            (REG / "bin").mkdir()
            (REG / "bin/A1").write_text("x")
            assert not built("A1")
            (REG / "BUILD_INFO.tsv").write_text("\t".join(["A1", "A", "pgo", sha256(REG / "bin/A1"), "s", "[]", "t"]) + "\n")
            assert built("A1")
            (REG / "bin/A1").write_text("y")
            assert not built("A1")
        finally:
            REG = keep
    # ほかの仕事の割合
    b0, b1 = {8: 0, 9: 0}, {8: 10 * HZ, 9: HZ}
    assert abs(foreign_share(b0, b1, 10 * HZ, 10, [8, 9]) - 0.05) < 1e-12
    assert foreign_share(b0, b1, 12 * HZ, 10, [8, 9]) == 0
    assert cpus("4-6,9") == [4, 5, 6, 9]
    assert sorted(busy_jiffies()) and proc_jiffies(os.getpid()) >= 0
    print("SC_SELFTEST_OK")


def main():
    if sys.argv[1:] == ["selftest"]:
        return selftest()
    rc = 1
    try:
        REG.mkdir(parents=True, exist_ok=True)
        lock = open(REG / "lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Stop("already_running")
        if sys.argv[1:] == ["prep"]:
            prep()
        elif sys.argv[1:2] == ["run"]:
            run(sys.argv[2:])
        elif sys.argv[1:2] == ["restart"] and len(sys.argv) == 3:
            restart(sys.argv[2])
        else:
            raise Stop("usage")
        rc = 0
    except Stop as e:
        log(f"SC_STOP reason={e}")
        rc = 3
    finally:
        log(f"SC_EXIT rc={rc}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
