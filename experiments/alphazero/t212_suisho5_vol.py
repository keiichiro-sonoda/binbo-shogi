#!/usr/bin/env python3
"""Task 212: read the Suisho5 public training archive one volume at a time (standard library only; runs on the Xeon).

The archive (nodchip/shogi_suisho5_depth9, shuffled.7z.001-.008, MIT) is one 7z file holding one shuffled PackedSfenValue
file (40 B/record) as a single LZMA2 stream (dictionary 64 MiB) that starts at byte 32 of .001; the volumes are plain byte
slices of it. 7-Zip compressed it with several threads, so the stream resets its dictionary every 256 MiB of output
(156 resets inside .001, checked 10/27). From a reset, `lzma` in raw LZMA2 mode decodes without anything before it.

    scan     walk the LZMA2 chunk headers (no decoding) through the volumes present and append every dictionary reset to
             the index (compressed offset, output offset, control byte, props); also keep the header that starts in the
             first missing volume (the frontier), so the next scan continues from there with only the new volume.
    extract  decode from the last reset at or before chunk K's first byte and write chunks K, K+1, ... (chunk k = records
             [k*N, (k+1)*N), the numbering of Tasks 145/188/192) until the compressed bytes run out; the tail is kept as
             suisho5_cKKK.partial.bin. Rows are appended to chunks.tsv.
    carry    copy the compressed bytes from the last reset of a volume to its end (at most ~160 MB) into carry/, so a later
             volume can be decoded without its predecessor: the carry file stands in for the end of the previous volume.

Offsets are global offsets into the concatenated volumes. Volume i (1-based) covers [(i-1)*VOL, i*VOL).

    python3 t212_suisho5_vol.py scan    --vol DIR --index DIR/lzma2_index.tsv
    python3 t212_suisho5_vol.py extract --vol DIR --index DIR/lzma2_index.tsv --out CHUNKS --from-chunk 16
    python3 t212_suisho5_vol.py carry   --vol DIR --index DIR/lzma2_index.tsv --volume 2
"""

from __future__ import annotations

import argparse
import hashlib
import lzma
import os
import shutil
import sys

N = 63_950_000
REC = 40
VOL = 24_159_191_040
SIZES = [VOL] * 7 + [15_521_841_976]
START = 32                 # the packed stream starts after the 32-byte signature header of .001
DICT = 1 << 26             # LZMA2:26
BLOCK = 64 << 20
MIN_FREE = 20 << 30


class Stream:
    """Random access to the concatenated volumes from whatever is on disk: real volumes and carry slices."""

    def __init__(self, vol_dir):
        self.pieces = []   # (global start, global end, path, offset in file)
        base = 0
        for i, size in enumerate(SIZES, 1):
            path = os.path.join(vol_dir, f"shuffled.7z.{i:03d}")
            if os.path.isfile(path) and os.path.getsize(path) == size and not _sparse(path):
                self.pieces.append((base, base + size, path, 0))
            base += size
        carry = os.path.join(vol_dir, "carry")
        if os.path.isdir(carry):
            for name in sorted(os.listdir(carry)):
                if name.startswith("carry_") and name.endswith(".bin"):
                    start = int(name[6:-4])
                    path = os.path.join(carry, name)
                    self.pieces.append((start, start + os.path.getsize(path), path, 0))
        self.pieces.sort()
        self.files = {}

    def available(self, pos, n=1):
        return any(a <= pos and pos + n <= b for a, b, _p, _o in self.pieces)

    def read(self, pos, n):
        out = bytearray()
        while n > 0:
            for a, b, path, off in self.pieces:
                if a <= pos < b:
                    f = self.files.get(path) or self.files.setdefault(path, open(path, "rb"))
                    f.seek(off + pos - a)
                    data = f.read(min(n, b - pos))
                    break
            else:
                break
            out += data
            pos += len(data)
            n -= len(data)
        return bytes(out)


def _sparse(path):
    st = os.stat(path)
    return st.st_blocks * 512 < st.st_size // 2   # Task 145's placeholders are mostly holes


def read_index(path):
    resets, frontier = [], None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or line.startswith("kind"):
                    continue
                kind, cpos, upos, ctrl, props = line.rstrip("\n").split("\t")
                row = (int(cpos), int(upos), int(ctrl), int(props))
                if kind == "reset":
                    resets.append(row)
                elif kind in ("frontier", "end"):
                    frontier = (kind, row)
    return resets, frontier


def write_index(path, resets, frontier):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("kind\tcpos\tupos\tctrl\tprops\n")
        for row in resets:
            f.write("reset\t" + "\t".join(map(str, row)) + "\n")
        if frontier:
            f.write(f"{frontier[0]}\t" + "\t".join(map(str, frontier[1])) + "\n")
    os.replace(tmp, path)


def scan(args):
    s = Stream(args.vol)
    resets, frontier = read_index(args.index)
    if frontier and frontier[0] == "end":
        print("T212_SCAN already at the end of the stream", flush=True)
        return
    pos, upos = (frontier[1][0], frontier[1][1]) if frontier else (START, 0)
    added = 0
    while True:
        if not s.available(pos, 6):
            frontier = ("frontier", (pos, upos, -1, -1))
            break
        h = s.read(pos, 6)
        c = h[0]
        if c == 0:
            frontier = ("end", (pos, upos, 0, -1))
            break
        if c in (1, 2):                       # uncompressed chunk (1 = with a dictionary reset)
            n = (h[1] << 8 | h[2]) + 1
            if c == 1:
                resets.append((pos, upos, c, -1))
                added += 1
            pos, upos = pos + 3 + n, upos + n
            continue
        if c < 0x80:
            raise RuntimeError(f"bad LZMA2 control byte {c:#x} at {pos}")
        mode = (c >> 5) & 3
        u = ((c & 0x1F) << 16 | h[1] << 8 | h[2]) + 1
        p = (h[3] << 8 | h[4]) + 1
        if mode == 3:
            resets.append((pos, upos, c, h[5]))
            added += 1
        pos, upos = pos + 5 + (1 if mode >= 2 else 0) + p, upos + u
    write_index(args.index, resets, frontier)
    print(f"T212_SCAN resets={len(resets)} (+{added}) {frontier[0]}: cpos={frontier[1][0]} upos={frontier[1][1]} "
          f"(volume {frontier[1][0] // VOL + 1})", flush=True)


def extract(args):
    s = Stream(args.vol)
    resets, _frontier = read_index(args.index)
    want = args.from_chunk * N * REC
    start = max((r for r in resets if r[1] <= want and s.available(r[0])), default=None, key=lambda r: r[1])
    if start is None:
        raise RuntimeError(f"no dictionary reset on disk at or before output byte {want}; run scan / carry first")
    cpos, upos = start[0], start[1]
    print(f"T212_EXTRACT from reset cpos={cpos} upos={upos} (skip {want - upos} bytes) -> chunk {args.from_chunk}",
          flush=True)
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": DICT}])
    os.makedirs(args.out, exist_ok=True)
    pending, skip, eof = bytearray(), want - upos, False

    def more():
        nonlocal cpos, eof
        if dec.eof:                           # the end marker of the whole stream (volume .008)
            eof = True
            return b""
        if dec.needs_input:
            data = s.read(cpos, BLOCK)
            if not data:
                eof = True
                return b""
            cpos += len(data)
            return dec.decompress(data, max_length=BLOCK)
        return dec.decompress(b"", max_length=BLOCK)

    while skip > 0 and not eof:
        out = more()
        take = min(skip, len(out))
        skip -= take
        pending += out[take:]
    index, table = args.from_chunk, []
    while not eof or pending:
        path = os.path.join(args.out, f"suisho5_c{index:03d}.bin")
        if shutil.disk_usage(args.out).free < MIN_FREE + N * REC:
            print(f"T212_DISK_STOP free={shutil.disk_usage(args.out).free >> 30}GB before chunk {index}", flush=True)
            break
        tmp, h, got, target = path + ".tmp", hashlib.sha256(), 0, N * REC
        with open(tmp, "wb") as f:
            while got < target:
                if not pending:
                    if eof:
                        break
                    pending += more()
                    continue
                piece = bytes(pending[:target - got])
                del pending[:len(piece)]
                h.update(piece)
                f.write(piece)
                got += len(piece)
        rows = got // REC
        if got % REC:
            with open(tmp, "r+b") as f:
                f.truncate(rows * REC)
            h = hashlib.sha256()
            with open(tmp, "rb") as f:
                for block in iter(lambda: f.read(BLOCK), b""):
                    h.update(block)
        if rows == N:
            os.replace(tmp, path)
            table.append((index, rows, h.hexdigest(), index * N))
            print(f"T212_CHUNK {index} rows={rows} sha256={h.hexdigest()[:16]}", flush=True)
            index += 1
            continue
        if rows:
            os.replace(tmp, os.path.join(args.out, f"suisho5_c{index:03d}.partial.bin"))
            table.append((index, rows, h.hexdigest(), index * N))
            print(f"T212_PARTIAL {index} rows={rows}", flush=True)
        else:
            os.remove(tmp)
        break
    tsv = os.path.join(args.out, "chunks.tsv")
    old = []
    if os.path.exists(tsv):
        with open(tsv, encoding="utf-8") as f:
            old = [line.rstrip("\n").split("\t") for line in f][1:]
    keep = [r for r in old if int(r[0]) < args.from_chunk]
    with open(tsv, "w", encoding="utf-8") as f:
        f.write("index\trows\tsha256\tfirst_record\n")
        for row in keep + [list(map(str, r)) for r in table]:
            f.write("\t".join(row) + "\n")
    print(f"T212_EXTRACT_DONE chunks={sum(1 for r in table if r[1] == N)} last_cpos={cpos}", flush=True)


def carry(args):
    s = Stream(args.vol)
    resets, _frontier = read_index(args.index)
    lo, hi = (args.volume - 1) * VOL, (args.volume - 1) * VOL + SIZES[args.volume - 1]
    last = max((r for r in resets if lo <= r[0] < hi), default=None, key=lambda r: r[0])
    if last is None:
        raise RuntimeError(f"no reset of volume {args.volume} in the index; scan it first")
    data = s.read(last[0], hi - last[0])
    if len(data) != hi - last[0]:
        raise RuntimeError(f"volume {args.volume} is not on disk")
    d = os.path.join(args.vol, "carry")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"carry_{last[0]}.bin")
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)
    print(f"T212_CARRY volume {args.volume}: {len(data)} bytes from reset cpos={last[0]} upos={last[1]} -> {path}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "extract", "carry"])
    ap.add_argument("--vol", required=True, help="directory with shuffled.7z.00k (and carry/)")
    ap.add_argument("--index", required=True)
    ap.add_argument("--out")
    ap.add_argument("--from-chunk", type=int)
    ap.add_argument("--volume", type=int)
    args = ap.parse_args()
    {"scan": scan, "extract": extract, "carry": carry}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
