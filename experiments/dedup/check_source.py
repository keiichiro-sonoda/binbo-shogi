#!/usr/bin/env python3
"""Check that the public data chunks on disk are the ones listed in docs/suisho5_chunks.tsv (rows and sha256).

Reads only the chunk files, throttled (--mbps per worker) with the page cache dropped behind the read.

    python3 -B -m experiments.dedup.check_source --out <json> <dir with suisho5_c*.bin>

Prints one SRC_CHECK line per chunk and a last line `SRC_DONE chunks=<n> same=<n> differ=<n>`.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REC = 40
BLOCK = 64 << 20


def digest(job):
    path, mbps = job
    h = hashlib.sha256()
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        pos = 0
        while pos < size:
            t0 = time.monotonic()
            buf = os.pread(fd, min(BLOCK, size - pos), pos)
            if not buf:
                raise IOError(f"{path}: short read at {pos}")
            h.update(buf)
            os.posix_fadvise(fd, pos, len(buf), os.POSIX_FADV_DONTNEED)
            pos += len(buf)
            if mbps > 0:
                spare = len(buf) / (mbps * 1e6) - (time.monotonic() - t0)
                if spare > 0:
                    time.sleep(spare)
    finally:
        os.close(fd)
    return path, size, h.hexdigest()


def index_of(path):
    return int(Path(path).name.split("_c")[1][:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ledger", default="docs/suisho5_chunks.tsv")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mbps", type=float, default=100.0, help="read rate per worker, MB/s (0 = no limit)")
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.ledger, newline="") as f:
        ledger = {int(r["index"]): (int(r["rows"]), r["sha256"]) for r in csv.DictReader(f, delimiter="\t")}
    chunks = sorted(glob.glob(os.path.join(a.dir, "suisho5_c*.bin")))
    found = sorted(index_of(c) for c in chunks)
    if found != sorted(ledger):
        print(f"SRC_FATAL chunk numbers on disk differ from the ledger: disk={len(found)} ledger={len(ledger)}",
              flush=True)
        return 2
    rows_out, same = [], 0
    t0 = time.time()
    with Pool(a.workers) as pool:
        for n, (path, size, sha) in enumerate(pool.imap_unordered(digest, [(c, a.mbps) for c in chunks]), 1):
            i = index_of(path)
            rows, want = ledger[i]
            ok = size == rows * REC and sha == want
            same += ok
            rows_out.append({"index": i, "file": Path(path).name, "rows": size // REC, "sha256": sha, "same": ok})
            print(f"SRC_CHECK {n}/{len(chunks)} c{i:03d} {'same' if ok else 'DIFFER'} elapsed={time.time() - t0:.0f}s",
                  flush=True)
    rows_out.sort(key=lambda r: r["index"])
    out = {"chunks": len(chunks), "same": same, "differ": len(chunks) - same, "seconds": round(time.time() - t0, 1),
           "ledger": a.ledger, "files": rows_out}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"SRC_DONE chunks={len(chunks)} same={same} differ={len(chunks) - same}", flush=True)
    return 0 if same == len(chunks) else 1


if __name__ == "__main__":
    sys.exit(main())
