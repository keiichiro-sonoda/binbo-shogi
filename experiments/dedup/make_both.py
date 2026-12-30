#!/usr/bin/env python3
"""Both thinnings of Task 290's slice at once (Task 293): one row per position AND |score| <= CUT.

  build <slice dir> <out dir>   <out>/slice_both.bin: the rows of <slice>/slice_dedup.bin (make_slice.py's file: one
                                row per position, its score the copies' mean target) whose score is within CUT, in
                                the file's order, unchanged. The line is on the mean score, the one the trainer
                                would see. <out>/both.json: the new file's rows and sha256, the input's rows and
                                sha256 (checked against <slice>/finish.json while it is read) and the line.
  selftest                      a small made-up input against a plain-Python count.

Reading is throttled and the page cache is dropped behind it; CPU pinning is the caller's job. Nothing but <out dir>
is written, and nothing there is overwritten.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.dedup.count_dups import REC  # noqa: E402
from experiments.dedup.make_slice import Appender, read_blocks  # noqa: E402

NAME, RECORD = "slice_both.bin", "both.json"


def build(slice_dir, out, mbps, block=4_000_000):
    slice_dir, out = Path(slice_dir), Path(out)
    fin = json.loads((slice_dir / "finish.json").read_text(encoding="utf-8"))
    src, cut = fin["dedup"], int(fin["cut_line"])
    path = slice_dir / src["file"]
    if os.path.getsize(path) != src["rows"] * REC:
        raise SystemExit(f"{path} is not {src['rows']} rows")
    out.mkdir(parents=True, exist_ok=True)
    if (out / RECORD).exists():
        raise SystemExit(f"{out} already has {RECORD}")
    if (out / NAME).exists():
        # a build that stopped after the data file and before its record: nothing can use the file (the runner needs
        # the record), and it is not overwritten here. Move it away by hand and build again.
        raise SystemExit(f"{out} already has {NAME} without {RECORD} (a build that stopped in between): "
                         f"move {NAME} away and build again")
    part = out / (NAME + ".part")
    w, sha, seen, t0 = Appender(part), hashlib.sha256(), 0, time.time()
    for rec in read_blocks(path, mbps, block):
        sha.update(rec.tobytes())
        s = np.ascontiguousarray(rec[:, 32:34]).view("<i2").ravel().astype(np.int32)
        w.write(rec[np.abs(s) <= cut])
        seen += len(rec)
    info = w.close()
    if seen != src["rows"] or sha.hexdigest() != src["sha256"]:
        os.unlink(part)
        raise SystemExit(f"{path} is not the file finish.json describes ({seen} rows, sha256 {sha.hexdigest()[:12]})")
    os.link(part, out / NAME)          # never replaces a file that is there
    os.unlink(part)
    rec = {"both": {"file": NAME, "rows": info["rows"], "sha256": info["sha256"]},
           "from": {"file": src["file"], "rows": src["rows"], "sha256": src["sha256"]},
           "cut_line": cut, "seconds": round(time.time() - t0, 1)}
    tmp = out / (RECORD + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    os.link(tmp, out / RECORD)
    os.unlink(tmp)
    print(f"BOTH_DONE in={seen} out={info['rows']} ({100 * info['rows'] / seen:.2f}%) sha256={info['sha256'][:12]}",
          flush=True)
    return rec


def selftest():
    rng = np.random.default_rng(293)
    with tempfile.TemporaryDirectory() as d:
        sl, out = Path(d) / "slice", Path(d) / "out"
        sl.mkdir()
        n = 5000
        rec = rng.integers(0, 256, size=(n, REC), dtype=np.uint8)
        score = rng.integers(-6000, 6001, size=n).astype("<i2")
        score[:6] = (3000, -3000, 3001, -3001, 0, 32000)                 # the line itself stays, one past it goes
        rec[:, 32:34] = score.view(np.uint8).reshape(-1, 2)
        (sl / "slice_dedup.bin").write_bytes(rec.tobytes())
        fin = {"dedup": {"file": "slice_dedup.bin", "rows": n, "sha256": hashlib.sha256(rec.tobytes()).hexdigest()},
               "cut_line": 3000}
        (sl / "finish.json").write_text(json.dumps(fin), encoding="utf-8")
        r = build(sl, out, 0, block=777)
        keep = [i for i in range(n) if abs(int(score[i])) <= 3000]
        want = b"".join(rec[i].tobytes() for i in keep)
        got = (out / NAME).read_bytes()
        assert got == want and r["both"] == {"file": NAME, "rows": len(keep), "sha256": hashlib.sha256(want).hexdigest()}
        assert {0, 1, 4} <= set(keep) and not ({2, 3, 5} & set(keep)) and 0 < len(keep) < n
        assert json.loads((out / RECORD).read_text()) == r and r["from"] == fin["dedup"] and r["cut_line"] == 3000
        assert not (out / (NAME + ".part")).exists() and not (out / (RECORD + ".tmp")).exists()
        try:                                                              # a second build does not overwrite
            build(sl, out, 0)
            raise AssertionError("a second build ran")
        except SystemExit as e:
            assert "already has" in str(e)
        assert (out / NAME).read_bytes() == want
        # a build that stopped between the data file and its record says what to do, and overwrites nothing
        out4 = Path(d) / "out4"
        out4.mkdir()
        (out4 / NAME).write_bytes(b"left over")
        try:
            build(sl, out4, 0)
            raise AssertionError("a build ran over a data file left without its record")
        except SystemExit as e:
            assert "without" in str(e) and "move" in str(e)
        assert (out4 / NAME).read_bytes() == b"left over" and not (out4 / RECORD).exists()
        # an input that is not the file finish.json describes leaves nothing behind
        out2 = Path(d) / "out2"
        bad = rec.copy()
        bad[7, 0] ^= 1
        (sl / "slice_dedup.bin").write_bytes(bad.tobytes())
        try:
            build(sl, out2, 0)
            raise AssertionError("a changed input was accepted")
        except SystemExit as e:
            assert "is not the file finish.json describes" in str(e)
        assert not any(out2.iterdir())
        (sl / "slice_dedup.bin").write_bytes(rec.tobytes()[:-REC])          # a short input
        try:
            build(sl, Path(d) / "out3", 0)
            raise AssertionError("a short input was accepted")
        except SystemExit as e:
            assert "rows" in str(e)
    print("BOTH_SELFTEST ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "selftest"))
    ap.add_argument("slice", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--mbps", type=float, default=150.0, help="read rate, MB/s (0 = no limit)")
    a = ap.parse_args()
    if a.mode == "selftest":
        return selftest()
    if not a.slice or not a.out:
        ap.error("build needs the slice directory and an output directory")
    build(a.slice, a.out, a.mbps)


if __name__ == "__main__":
    sys.exit(main())
