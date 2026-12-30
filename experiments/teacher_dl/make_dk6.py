#!/usr/bin/env python3
"""Task 298: the copies of files 3-8 of the public DL Suisho 15b data with the scores divided by 1.75 (the same rule as
Task 295's DK, make_dk.scaled), read from the NAS, written to the local SSD (reports/task298_epochs.md).

    source scripts/env.sh
    nice -n 19 taskset -c 12-15 $VENV_PY -I experiments/teacher_dl/make_dk6.py build   # once: six DK files, dl.json
    $VENV_PY -I experiments/teacher_dl/make_dk6.py selftest                            # no data needed

build converts each file with make_dk.convert (the source's sha256 as read must be the dataset's LFS value below, as
checked at download in the NAS's dl.log), reads every output back for its sha256, makes it read-only, and writes
work/task298/dl.json last. A stop before the record removes what this build made; a second build stops on the lock.
"""
import fcntl
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import make_dk  # noqa: E402

REC = 40
SRC_DIR = os.environ.get("BINBO_NAS_ARCHIVE", "") + "/dlsuisho15b_unique"   # absolute (the NAS); not under the data root
OUT_DIR = "work/task298/dk"
RECORD = "work/task298/dl.json"
ROWS = 488_964_981
SOURCES = {  # name: sha256 = the LFS oid in the dataset's file list, checked at download (NAS dl.log, VERIFIED)
    "dlsuisho_unique_003.bin": "d851b562e2d889859d56652792cd9541c72b7b2980c2476d6d3f8e8a971b1b83",
    "dlsuisho_unique_004.bin": "a8a52670489c04d55f697f1292c924546e7b1d4d354e4232dc093aeb3787037c",
    "dlsuisho_unique_005.bin": "21d75b8b932b7055d595e00db933dfb38b9ecd4e55e69e178311e98c53a1abc8",
    "dlsuisho_unique_006.bin": "fb984a90f08b4416c4e4ac102bbbf9c519f0bfa05b1de24d793b585cf006be9b",
    "dlsuisho_unique_007.bin": "05d5e38522f9a4383832c4e0705dbac1cf8fc979879c7ab31a87340c424f2614",
    "dlsuisho_unique_008.bin": "cceae26541f33c819b01e76e821965e6a0512b32703d1f36f8c1d3dcb1998241",
}


def build(data, src_dir=SRC_DIR, sources=SOURCES, rows=ROWS):
    (data / OUT_DIR).mkdir(parents=True, exist_ok=True)
    lock = open(data / OUT_DIR / "make_dk6.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("MAKE_DK6: another build holds the lock; not started")
    try:
        _build(data, Path(src_dir), sources, rows)
    finally:
        lock.close()


def _build(data, src_dir, sources, rows):
    rec_path = data / RECORD
    if rec_path.exists():
        raise SystemExit(f"MAKE_DK6: {rec_path} exists; the files are made once")
    outs = {n: data / OUT_DIR / make_dk.out_name(n) for n in sources}
    if any(p.exists() for p in outs.values()):
        raise SystemExit("MAKE_DK6: an output exists without the record; remove by hand and build again")
    made, dl, dk = [], [], []
    try:
        for name, sha in sources.items():
            t0 = time.time()
            dst = outs[name]
            n, got_src, got_dst = make_dk.convert(src_dir / name, dst)
            made.append(dst)
            if (n, got_src) != (rows, sha):
                raise SystemExit(f"MAKE_DK6: {name} is {n} rows, sha256 {got_src[:12]}; expected {rows}, {sha[:12]}")
            if make_dk.file_sha(dst) != got_dst or os.path.getsize(dst) != rows * REC:
                raise SystemExit(f"MAKE_DK6: {dst} read back differs from what was written")
            os.chmod(dst, 0o444)
            print(f"MAKE_DK6 {name} -> {dst.name} rows={n} sha256={got_dst} {time.time() - t0:.0f}s", flush=True)
            dl.append(dict(file=str(src_dir / name), rows=rows, sha256=sha))
            dk.append(dict(file=str(Path(OUT_DIR) / dst.name), rows=rows, sha256=got_dst))
        record = dict(dl=dict(files=dl), dk=dict(files=dk, k=make_dk.K, mate_cp=make_dk.MATE_CP,
                                                  rule="rint(s / k) if |s| < mate_cp else s",
                                                  from_sha256=[d["sha256"] for d in dl]), at=time.strftime("%F %T"))
        tmp = rec_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        os.link(tmp, rec_path)
    except BaseException:
        for p in made:
            p.unlink(missing_ok=True)
        for p in outs.values():
            p.with_suffix(".part").unlink(missing_ok=True)
        rec_path.with_suffix(".tmp").unlink(missing_ok=True)
        raise
    try:
        os.unlink(tmp)
    except OSError as e:
        print(f"MAKE_DK6_TMP_LEFT {tmp}: {e}", flush=True)
    print(f"MAKE_DK6_DONE {rec_path}", flush=True)


def selftest():
    import hashlib
    import tempfile
    import numpy as np
    make_dk.selftest()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src = d / "nas"
        src.mkdir()
        rng = np.random.default_rng(0)
        srcs = {}
        for name in ("dlsuisho_unique_003.bin", "dlsuisho_unique_004.bin"):
            rec = rng.integers(0, 256, size=(500, REC), dtype=np.uint8)
            rec[:, 32:34] = rng.integers(-32000, 32001, size=500).astype("<i2").view(np.uint8).reshape(-1, 2)
            (src / name).write_bytes(rec.tobytes())
            srcs[name] = hashlib.sha256(rec.tobytes()).hexdigest()
        root = d / "ok"
        build(root, src, srcs, 500)
        got = json.loads((root / RECORD).read_text(encoding="utf-8"))
        assert [f["file"] for f in got["dk"]["files"]] == ["work/task298/dk/dlsuisho_unique_003_k175.bin",
                                                           "work/task298/dk/dlsuisho_unique_004_k175.bin"]
        for f, s in zip(got["dk"]["files"], srcs):
            out = np.frombuffer((root / f["file"]).read_bytes(), np.uint8).reshape(-1, REC)
            inp = np.frombuffer((src / s).read_bytes(), np.uint8).reshape(-1, REC)
            assert (out[:, 32:34].copy().view("<i2").ravel() == make_dk.scaled(inp[:, 32:34].copy().view("<i2").ravel())).all()
            assert make_dk.file_sha(root / f["file"]) == f["sha256"]
        try:
            build(root, src, srcs, 500)
            raise AssertionError("a second build passed")
        except SystemExit as e:
            assert "made once" in str(e)
        bad = dict(srcs)
        bad["dlsuisho_unique_004.bin"] = "0" * 64
        root = d / "bad"
        try:
            build(root, src, bad, 500)
            raise AssertionError("a wrong sha256 passed")
        except SystemExit as e:
            assert "expected" in str(e)
        assert not any((root / OUT_DIR).glob("*.bin")) and not any((root / OUT_DIR).glob("*.part")) and not (root / RECORD).exists()
        root = d / "locked"
        (root / OUT_DIR).mkdir(parents=True)
        held = open(root / OUT_DIR / "make_dk6.lock", "w")
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            build(root, src, srcs, 500)
            raise AssertionError("a locked build passed")
        except SystemExit as e:
            assert "holds the lock" in str(e)
        finally:
            held.close()
    print("MAKE_DK6_SELFTEST ok")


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
