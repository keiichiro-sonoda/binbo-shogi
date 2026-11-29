#!/usr/bin/env python3
"""Task 192: stream the Suisho5 public training archive into fixed-size PSV chunks (standard library only; runs on the Xeon).

The archive (nodchip/shogi_suisho5_depth9, shuffled.7z.001-.008, MIT) is one shuffled PackedSfenValue file (40 B/record).
With only the real .001 and sparse placeholders for .002-.008 (Task 145's `vol/` trick), `7z x -so` yields the records
up to the end of .001 and then fails; every complete chunk before that point is kept. Chunk k holds records
[k*N, (k+1)*N) as `suisho5_cKKK.bin`; chunks 0 and 1 must equal the local train_first64m.bin / train_second64m.bin
(sha256 below), so the chunk numbering continues Tasks 145 / 188 exactly. A tail shorter than N is kept as
`suisho5_cKKK.partial.bin`. `chunks.tsv` records index, rows, sha256 and the first record's offset.

    python3 t192_psv_chunks.py --archive VOL/shuffled.7z.001 --sevenzip BIN/7z --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys

N = 63_950_000
REC = 40
KNOWN = {0: "d22bb1264ec18e42e469493aa68228d5c458b2dd211b6ca796086d15da66d924",
         1: "cb22301b3c562bd01f4719cd7bfc7ee02e9886bbf8ca26e819d2721f0629bce1"}
BLOCK = 64 << 20
MIN_FREE = 20 << 30   # keep this much free on the output disk after each chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--sevenzip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chunks", type=int, default=0, help="stop after this many complete chunks (0 = all)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    errlog = open(os.path.join(args.out, "7z_stderr.log"), "wb")   # a file, so 7z can never block on a full pipe
    proc = subprocess.Popen([args.sevenzip, "x", "-so", "-bsp0", args.archive], stdout=subprocess.PIPE, stderr=errlog)
    index, rows_total, table = 0, 0, []
    want = N * REC
    while True:
        path = os.path.join(args.out, f"suisho5_c{index:03d}.bin")
        if shutil.disk_usage(args.out).free < MIN_FREE + N * REC:
            print(f"T192_DISK_STOP free={shutil.disk_usage(args.out).free >> 30}GB before chunk {index}", flush=True)
            break
        tmp, h, got = path + ".tmp", hashlib.sha256(), 0
        with open(tmp, "wb") as f:
            while got < want:
                block = proc.stdout.read(min(BLOCK, want - got))
                if not block:
                    break
                h.update(block)
                f.write(block)
                got += len(block)
        rows = got // REC
        if got % REC:
            if got >= want:
                raise RuntimeError(f"chunk {index}: {got} bytes is not a whole number of records")
            # the stream ends inside a record where the real volume ends (10/26: 17 bytes): keep whole records only
            with open(tmp, "r+b") as f:
                f.truncate(rows * REC)
            h = hashlib.sha256()
            with open(tmp, "rb") as f:
                for block in iter(lambda: f.read(BLOCK), b""):
                    h.update(block)
            print(f"T192_TAIL dropped {got - rows * REC} bytes of a cut record", flush=True)
        if rows == N:
            sha = h.hexdigest()
            if index in KNOWN and sha != KNOWN[index]:
                raise RuntimeError(f"chunk {index}: sha256 {sha} != the local file's {KNOWN[index]}")
            os.replace(tmp, path)
            table.append((index, rows, sha, index * N))
            print(f"T192_CHUNK {index} rows={rows} sha256={sha[:16]}{' (matches the local file)' if index in KNOWN else ''}",
                  flush=True)
            index += 1
            rows_total += rows
            if args.max_chunks and index >= args.max_chunks:
                break
            continue
        if rows:
            part = os.path.join(args.out, f"suisho5_c{index:03d}.partial.bin")
            os.replace(tmp, part)
            table.append((index, rows, h.hexdigest(), index * N))
            rows_total += rows
            print(f"T192_PARTIAL {index} rows={rows}", flush=True)
        else:
            os.remove(tmp)
        break
    proc.kill()
    proc.wait()
    errlog.close()
    with open(os.path.join(args.out, "7z_stderr.log"), encoding="utf-8", errors="replace") as f:
        err = f.read().strip().splitlines()[-3:]
    with open(os.path.join(args.out, "chunks.tsv"), "w", encoding="utf-8") as f:
        f.write("index\trows\tsha256\tfirst_record\n")
        for row in table:
            f.write("\t".join(map(str, row)) + "\n")
    print(f"T192_DONE chunks={sum(1 for r in table if r[1] == N)} rows={rows_total} 7z_tail={err}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
