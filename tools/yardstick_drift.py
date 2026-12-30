#!/usr/bin/env python3
"""Has the adopted eval pulled too far ahead of the yardsticks? (docs/evaluation_protocol.md 7; reports/task302_recalibrate.md)

The rule: recalibrate when the adopted eval scores > 0.80 against a yardstick. Until 11/26 nobody checked it by
machine (the adopted eval stood at ~0.90 for two adoptions before it was noticed). This tool reads only tracked,
opened numbers: docs/yardstick_scores.tsv (one row per opened verdict or confirmation, written when it is
opened, in the same commit as docs/PROJECT_MAP.md), the adopted eval named in docs/PROJECT_MAP.md §1, and the
yardsticks in experiments/alphazero/std_frame.py (ANCHORS, CONFIRM_ANCHORS). It never opens a game record or a
results file, so it cannot break a seal. Standard library only.

    python3 tools/yardstick_drift.py               print the check (exit 0 always)
    python3 tools/yardstick_drift.py --rev SHA     the same, on the files of a commit (the pre-push check uses it); the
                                                   frame pins (below) always compare this machine's present files
    python3 tools/yardstick_drift.py --selftest

Output lines (the pre-push check turns every YARDSTICK_ line other than OK into a WARN; it never stops a push):
    YARDSTICK_OK      <yardstick> adopted=<eval> score=<s> elo=<e> (<= 0.80)
    YARDSTICK_DRIFT   <yardstick> adopted=<eval> score=<s> elo=<e> > 0.80: recalibrate (docs/evaluation_protocol.md 7)
    YARDSTICK_UNKNOWN <yardstick> adopted=<eval>: no row in docs/yardstick_scores.tsv for this eval and yardstick
    YARDSTICK_OK      frame_pins <record> ...    (only while std_frame.NEXT_REF has a frame_pins key, Task 318)
    YARDSTICK_FRAME_CHANGED / YARDSTICK_FRAME_UNKNOWN <file> ...: a pinned file of the adopted eval's reference games
                      differs from (or is missing against) the record, so the first verdict could not use them
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

LIMIT = 0.80
LEDGER = "docs/yardstick_scores.tsv"
MAP = "docs/PROJECT_MAP.md"
PRIVATE_MAP = "private/PROJECT_MAP_private.md"   # the non-public appendix (2026-12-01): its §1 names the adopted eval
                                               # when the public map shows only a short mark; read it first
FRAME = "experiments/alphazero/std_frame.py"
COLUMNS = ["date", "eval", "yardstick", "elo", "pairs", "source"]


def score(elo):
    return 1.0 / (1.0 + 10.0 ** (-float(elo) / 400.0))


def yardsticks(frame_text):
    """['tanuki56000', 'aoba20000', 'micro22000'] from std_frame's ANCHORS and CONFIRM_ANCHORS lines: one key per
    yardstick, so one yardstick past the line is seen even when the pooled score is not (Codex, Task 302 round 1)."""
    out = []
    for name in ("ANCHORS", "CONFIRM_ANCHORS"):
        m = re.search(rf"^{name} = \{{([^}}]*)\}}", frame_text, re.M)
        if not m:
            raise ValueError(f"{FRAME}: no {name} line")
        pairs = re.findall(r'"(\w+)":\s*([\d_]+)', m.group(1))
        if not pairs:
            raise ValueError(f"{FRAME}: {name} names no yardstick")
        out += [f"{k}{int(v.replace('_', ''))}" for k, v in pairs]
    return out


def adopted(map_text):
    sec = map_text.split("\n## 1.", 1)[-1].split("\n## 2.", 1)[0]
    m = re.search(r"採用 eval は\s*`?([A-Za-z0-9_.+-]+)`?", sec)
    if not m:
        raise ValueError(f"{MAP} §1: no '採用 eval は <name>'")
    return m.group(1)


def ledger(text):
    rows = []
    for i, line in enumerate(text.splitlines()):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        if f == COLUMNS:
            continue
        if len(f) != len(COLUMNS):
            raise ValueError(f"{LEDGER} line {i + 1}: {len(f)} columns, expected {len(COLUMNS)}")
        r = dict(zip(COLUMNS, f))
        float(r["elo"])
        rows.append(r)
    return rows


def check(map_text, frame_text, ledger_text):
    name = adopted(map_text)
    rows = ledger(ledger_text)
    out = []
    for y in yardsticks(frame_text):
        mine = [r for r in rows if r["eval"] == name and r["yardstick"] == y]
        if not mine:
            out.append(f"YARDSTICK_UNKNOWN {y} adopted={name}: no row in {LEDGER} for this eval and yardstick")
            continue
        r = max(mine, key=lambda r: (r["date"], int(r["pairs"] or 0)))   # the latest; on one day the larger frame
        s = score(r["elo"])
        tail = f"adopted={name} score={s:.3f} elo={float(r['elo']):.1f} pairs={r['pairs']} ({r['source']})"
        out.append(f"YARDSTICK_DRIFT {y} {tail} > {LIMIT:.2f}: recalibrate (docs/evaluation_protocol.md 7)"
                   if s > LIMIT else f"YARDSTICK_OK {y} {tail}")
    return out


def frame_pin_record(frame_text, key="frame_pins"):
    """The `frame_pins` value (or another key) of std_frame's top-level `NEXT_REF = dict(...)`, None when absent. Read
    with ast, so blank lines, quotes or the order of the definitions do not matter (stats review r2 low 2)."""
    import ast
    for node in ast.parse(frame_text).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "NEXT_REF" for t in node.targets):
            if isinstance(node.value, ast.Call):
                for kw in node.value.keywords:
                    if kw.arg == key:
                        return ast.literal_eval(kw.value)
            return None
    return None


def check_frame_pins(record, repo, data, extra=None):
    """Task 318 (stats review of the switch commit, mid 1): until the first verdict against the adopted eval is
    pre-registered, its reference games stay usable only while the frame's engines, nets and binbo-shogi are the files
    pinned in `record` (the runner's sha256 record of the frame stage). Reads file hashes only, never a game record."""
    import hashlib
    import json
    rec = data / record
    if not rec.exists():
        return [f"YARDSTICK_FRAME_UNKNOWN {record}: no pin record under the data root"]
    files = json.loads(rec.read_text(encoding="utf-8")).get("files") or {}
    files = {n: h for n, h in files.items() if n != "stamp" and not n.startswith(("experiments/", "trainer/"))}
    if not files:                                    # an empty or broken record checks nothing (Codex r2 mid 4)
        return [f"YARDSTICK_FRAME_UNKNOWN {record}: the record pins no engine, net or binbo-shogi"]
    files.update(extra or {})
    out = []
    for name, want in sorted(files.items()):
        if name == "stamp" or name.startswith(("experiments/", "trainer/")):
            continue                                 # code is pinned by the verdict's own checks; the stamp is a value
        path = (repo if name.startswith("target/") else data) / name
        if not path.exists():
            out.append(f"YARDSTICK_FRAME_UNKNOWN {name}: missing (pinned in {record})")
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != want:
            out.append(f"YARDSTICK_FRAME_CHANGED {name}: differs from {record}; the first verdict could not use "
                       "std_frame.NEXT_REF's games (docs/evaluation_protocol.md, 2026-12-08)")
    return out or [f"YARDSTICK_OK frame_pins {record}: the pinned engines, nets and binbo-shogi are unchanged"]


def read(rev, path):
    if rev is None:
        return Path(path).read_text(encoding="utf-8")
    return subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout


def selftest():
    frame = 'ANCHORS = {"tanuki": 56_000, "aoba": 20_000}   # x\nCONFIRM_ANCHORS = {"micro": 22_000}\n'
    mp = "# t\n## 1. 今の地点\n\n- **採用 eval は task299_fin_x (11/26〜)** ...\n- 前の採用 eval は task294_y\n## 2. z\n"
    head = "\t".join(COLUMNS) + "\n"
    assert yardsticks(frame) == ["tanuki56000", "aoba20000", "micro22000"]
    assert adopted(mp) == "task299_fin_x" and adopted(mp.replace("task299_fin_x", "`task299_fin_x`")) == "task299_fin_x"
    assert abs(score(0) - 0.5) < 1e-12 and abs(score(240.8) - 0.80) < 1e-3
    lg = head + "2026-11-26\ttask299_fin_x\ttanuki56000\t379.10\t4800\tr\n" \
                "2026-11-26\ttask299_fin_x\taoba20000\t200.0\t4800\tr\n" \
                "2026-11-26\ttask299_fin_x\tmicro22000\t200.0\t400\tr\n"
    out = check(mp, frame, lg)
    assert out[0].startswith("YARDSTICK_DRIFT tanuki56000") and "score=0.899" in out[0], out
    assert out[1].startswith("YARDSTICK_OK aoba20000") and out[2].startswith("YARDSTICK_OK micro22000"), out
    # one yardstick at 0.85 and the other at 0.70 (pooled 0.775): the 0.85 one is DRIFT (Codex, Task 302 round 1)
    lg85 = head + "2026-11-26\ttask299_fin_x\ttanuki56000\t301.4\t4800\tr\n" \
                  "2026-11-26\ttask299_fin_x\taoba20000\t147.2\t4800\tr\n" \
                  "2026-11-26\ttask299_fin_x\tmicro22000\t147.2\t400\tr\n"
    out = check(mp, frame, lg85)
    assert out[0].startswith("YARDSTICK_DRIFT tanuki56000") and out[1].startswith("YARDSTICK_OK aoba20000"), out
    # the adopted eval changed and nobody wrote its row: UNKNOWN, not silence
    out = check(mp.replace("task299_fin_x", "task303_fin_z", 1), frame, lg)
    assert all(x.startswith("YARDSTICK_UNKNOWN") for x in out), out
    # after a recalibration the old rows are another yardstick: UNKNOWN until the new reference row is written
    out = check(mp, frame.replace("56_000", "160_000"), lg)
    assert out[0].startswith("YARDSTICK_UNKNOWN tanuki160000") and out[1].startswith("YARDSTICK_OK aoba"), out
    # the latest row wins; on the same day the larger frame
    lg2 = lg + "2026-11-27\ttask299_fin_x\ttanuki56000\t100.0\t400\tr\n"
    assert check(mp, frame, lg2)[0].startswith("YARDSTICK_OK"), check(mp, frame, lg2)
    lg3 = lg + "2026-11-26\ttask299_fin_x\ttanuki56000\t100.0\t400\tr\n"
    assert check(mp, frame, lg3)[0].startswith("YARDSTICK_DRIFT")
    for bad in (head + "2026-11-26\tx\ty\n", head + "2026-11-26\tx\ty\tnot\t1\tr\n"):
        try:
            ledger(bad)
        except ValueError:
            continue
        raise AssertionError("a malformed ledger row passed")
    # the public map shows only a mark; the non-public appendix names the adopted eval (2026-12-01)
    import os
    import tempfile
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            os.makedirs("docs")
            os.makedirs("private")
            Path(MAP).write_text("# t\n## 1. 今の地点\n\n- 2026-11-26 から採用を替えた (判断待ち)\n## 2. z\n", encoding="utf-8")
            try:
                adopted(adoption_text(None))
                raise AssertionError("no appendix: the mark alone gave an adopted eval")
            except ValueError:
                pass                                 # main() turns this into YARDSTICK_ERROR
            Path(PRIVATE_MAP).write_text(mp, encoding="utf-8")
            assert adopted(adoption_text(None)) == "task299_fin_x", "the appendix's adopted eval was not read"
        finally:
            os.chdir(here)
    # Task 318: the frame pins (only while NEXT_REF has the key)
    import hashlib
    import json
    fr = 'NEXT_REF = dict(task="t", ref="r",\n                frame_pins="work/t/code_frame.json",\n' \
         '                sets={})\nNEXT_REF_OLD = dict(frame_pins="x")\n'
    assert frame_pin_record(fr) == "work/t/code_frame.json"
    assert frame_pin_record(fr.replace('frame_pins="work/t/code_frame.json",', "")) is None
    assert frame_pin_record(fr.replace("sets={})\n", "sets={})\n\n\n")) == "work/t/code_frame.json"   # blank lines
    assert frame_pin_record('NEXT_REF_TASK318 = dict(frame_pins="old")\n\n' + fr) == "work/t/code_frame.json"
    assert frame_pin_record(fr.replace('"work/t/code_frame.json"', "'work/t/code_frame.json'")) == "work/t/code_frame.json"
    assert frame_pin_record(fr.replace('frame_pins="work/t/code_frame.json",', '# frame_pins="x",')) is None
    assert frame_pin_record(fr.replace("sets={}", 'sets={}, frame_pins_extra={"e": "h"}'), "frame_pins_extra") == {"e": "h"}
    # the real std_frame is read by t318_recalibrate.py selftest (it needs the venv; this tool is standard library only)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "engines").mkdir()
        (d / "engines/e").write_bytes(b"engine")
        (d / "work/t").mkdir(parents=True)
        files = {"engines/e": hashlib.sha256(b"engine").hexdigest(), "stamp": "x", "experiments/a.py": "y"}
        (d / "work/t/code_frame.json").write_text(json.dumps(dict(files=files)), encoding="utf-8")
        assert check_frame_pins("work/t/code_frame.json", d, d)[0].startswith("YARDSTICK_OK frame_pins")
        (d / "engines/e").write_bytes(b"rebuilt")
        assert check_frame_pins("work/t/code_frame.json", d, d)[0].startswith("YARDSTICK_FRAME_CHANGED engines/e")
        (d / "engines/e").unlink()
        assert check_frame_pins("work/t/code_frame.json", d, d)[0].startswith("YARDSTICK_FRAME_UNKNOWN engines/e")
        assert check_frame_pins("work/none.json", d, d)[0].startswith("YARDSTICK_FRAME_UNKNOWN")
        (d / "engines/e").write_bytes(b"engine")
        assert check_frame_pins("work/t/code_frame.json", d, d, {"engines/w": "0" * 64})[0].startswith(
            "YARDSTICK_FRAME_UNKNOWN engines/w")                # an extra pin is checked too
        (d / "engines/w").write_bytes(b"w")
        assert check_frame_pins("work/t/code_frame.json", d, d, {"engines/w": "0" * 64})[0].startswith(
            "YARDSTICK_FRAME_CHANGED engines/w")
        for empty in ("{}", '{"files": {}}', '{"files": {"stamp": "x", "experiments/a.py": "y"}}'):
            (d / "work/t/code_frame.json").write_text(empty, encoding="utf-8")
            assert check_frame_pins("work/t/code_frame.json", d, d)[0].startswith("YARDSTICK_FRAME_UNKNOWN work/t"), empty
    print("YARDSTICK_SELFTEST ok")


def adoption_text(rev):
    """The appendix when it names the adopted eval in its §1, else the public map."""
    try:
        priv = read(rev, PRIVATE_MAP)
    except (OSError, subprocess.CalledProcessError):
        priv = ""
    if priv:
        try:
            adopted(priv)
            return priv
        except ValueError:
            pass
    return read(rev, MAP)


def main():
    args = sys.argv[1:]
    if args[:1] == ["--selftest"]:
        selftest()
        return
    rev = args[args.index("--rev") + 1] if "--rev" in args else None
    try:
        frame = read(rev, FRAME)
        lines = check(adoption_text(rev), frame, read(rev, LEDGER))
        record = frame_pin_record(frame)
        if record:                                   # the files are this machine's present ones, also with --rev
            import os
            data = Path(os.environ.get("DATA_ROOT", Path.home() / "binbo-shogi-data"))
            lines += check_frame_pins(record, Path(__file__).resolve().parents[1], data,
                                      frame_pin_record(frame, "frame_pins_extra"))
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        lines = [f"YARDSTICK_ERROR the check could not run: {type(e).__name__}: {str(e)[:160]}"]
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
