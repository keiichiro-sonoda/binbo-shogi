#!/usr/bin/env python3
"""Task 298: a random part of Task 295's DK rows (the DL Suisho 15b files 1-2 with the scores divided by 1.75), ROWS rows
in the files' order, one file, for eight epochs (reports/task298_epochs.md).

    source scripts/env.sh
    nice -n 19 taskset -c 12-15 $VENV_PY -I experiments/teacher_dl/make_sub.py build   # once: the file, sub.json
    $VENV_PY -I experiments/teacher_dl/make_sub.py selftest                            # no data needed

build reads the two DK files as one stream and keeps ROWS rows chosen uniformly at random (make_mix.chosen: a seeded
generator, the count per block of 4,000,000 rows drawn from the hypergeometric distribution, so the total is exact),
in order, writes them to one file (make_mix.Split: read back as .part before the rename), checks the files read against
Task 295's dl.json, and writes work/task298/sub.json last. A second build stops on the lock; a stop before the record
removes what this build made.
"""
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import make_dk  # noqa: E402
import make_mix  # noqa: E402

REC = 40
SEED = 20261126                # default_rng([SEED, 0])
ROWS = 23 * 15_987_500         # 367,712,500 = 23 of the trainer's ranges (8 epochs = DK's updates within 0.3%)
DK_RECORD = "work/task295/dl.json"
OUT = "work/task298"
NAME = f"{OUT}/sub/dlsuisho_unique_001-002_k175_sub23r.bin"
RECORD = f"{OUT}/sub.json"
DK_ROWS = (488_964_981, 488_964_981)


def build(data, rows=ROWS, dk_rows=DK_ROWS, block=None):
    (data / OUT).mkdir(parents=True, exist_ok=True)
    lock = open(data / OUT / "make_sub.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("MAKE_SUB: another build holds the lock; not started")
    try:
        _build(data, rows, dk_rows, block)
    finally:
        lock.close()


def _build(data, rows, dk_rows, block):
    rec_path = data / RECORD
    if rec_path.exists():
        raise SystemExit(f"MAKE_SUB: {rec_path} exists; the file is made once")
    dk = json.loads((data / DK_RECORD).read_text(encoding="utf-8"))["dk"]
    files = dk["files"]
    if [f["rows"] for f in files] != list(dk_rows) or dk["k"] != make_dk.K or dk["mate_cp"] != make_dk.MATE_CP:
        raise SystemExit(f"MAKE_SUB: {DK_RECORD} is not Task 295's DK record")
    out = data / NAME
    if out.exists():
        raise SystemExit(f"MAKE_SUB: {out} exists without the record; remove by hand and build again")
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hk = [hashlib.sha256() for _ in files]
    sp = make_mix.Split([out], rows)
    made = []
    try:
        n = 0
        for x in make_mix.chosen([data / f["file"] for f in files], [f["rows"] for f in files], rows,
                                 np.random.default_rng([SEED, 0]), hk, block):
            sp.write(x)
            n += len(x)
        got = [h.hexdigest() for h in hk]
        if n != rows or got != [f["sha256"] for f in files]:
            raise SystemExit(f"MAKE_SUB: {n} rows, read {[g[:12] for g in got]}; expected {rows} and the record's sha256")
        sha = sp.finish()[0]
        made.append(out)
        print(f"MAKE_SUB rows={n} file={out.name} sha256={sha} {time.time() - t0:.0f}s", flush=True)
        record = dict(sub=dict(file=NAME, rows=rows, sha256=sha), seed=SEED, from_dk=[dict(f) for f in files],
                      k=make_dk.K, mate_cp=make_dk.MATE_CP,
                      rule=f"{rows} rows of DK's two files as one stream, uniformly at random in order "
                           f"(make_mix.chosen, default_rng([seed, 0]), hypergeometric per block)", at=time.strftime("%F %T"))
        tmp = rec_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        os.link(tmp, rec_path)
    except BaseException:
        sp.drop()
        for p in made:
            p.unlink(missing_ok=True)
        rec_path.with_suffix(".tmp").unlink(missing_ok=True)
        raise
    try:
        os.unlink(tmp)
    except OSError as e:
        print(f"MAKE_SUB_TMP_LEFT {tmp}: {e}", flush=True)
    print(f"MAKE_SUB_DONE {rec_path}", flush=True)


def selftest():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        def root(name, bad_sha=False):
            r = d / name
            (r / "work/task295/dk").mkdir(parents=True)
            fs = []
            for i in (1, 2):
                x = rng.integers(0, 256, size=(700, REC), dtype=np.uint8)
                x[:, 0] = i
                x[:, 1:5] = np.arange(700 * (i - 1), 700 * i, dtype="<u4").view(np.uint8).reshape(-1, 4)
                (r / f"work/task295/dk/k{i}.bin").write_bytes(x.tobytes())
                fs.append(dict(file=f"work/task295/dk/k{i}.bin", rows=700, sha256=hashlib.sha256(x.tobytes()).hexdigest()))
            if bad_sha:
                fs[1]["sha256"] = "0" * 64
            (r / DK_RECORD).write_text(json.dumps(dict(dk=dict(files=fs, k=make_dk.K, mate_cp=make_dk.MATE_CP))), encoding="utf-8")
            return r
        r = root("ok")
        build(r, 500, (700, 700), block=97)
        got = json.loads((r / RECORD).read_text(encoding="utf-8"))
        o = np.frombuffer((r / NAME).read_bytes(), np.uint8).reshape(-1, REC)
        idx = o[:, 1:5].copy().view("<u4").ravel().astype(int)
        assert len(o) == 500 == got["sub"]["rows"] and (np.diff(idx) > 0).all()        # in order, no row twice
        assert 0.3 < (idx < 700).mean() < 0.7                                         # from both files
        assert make_dk.file_sha(r / NAME) == got["sub"]["sha256"] and got["seed"] == SEED
        try:
            build(r, 500, (700, 700), block=97)
            raise AssertionError("a second build passed")
        except SystemExit as e:
            assert "made once" in str(e)
        r = root("bad", bad_sha=True)
        try:
            build(r, 500, (700, 700), block=97)
            raise AssertionError("a wrong sha256 passed")
        except SystemExit as e:
            assert "expected" in str(e)
        assert not (r / NAME).exists() and not (r / NAME).with_suffix(".part").exists() and not (r / RECORD).exists()
        r = root("locked")
        (r / OUT).mkdir(parents=True, exist_ok=True)
        held = open(r / OUT / "make_sub.lock", "w")
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            build(r, 500, (700, 700), block=97)
            raise AssertionError("a locked build passed")
        except SystemExit as e:
            assert "holds the lock" in str(e)
        finally:
            held.close()
    print("MAKE_SUB_SELFTEST ok")


def main():
    data = Path(os.environ.get("DATA_ROOT", Path.home() / "binbo-shogi-data"))
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        selftest()
        build(data)
    elif cmd == "selftest":
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
