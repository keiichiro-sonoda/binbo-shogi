#!/usr/bin/env python3
"""11/19: complete chunk 65 of the Suisho5 public data (records [65N, 66N)).

Its first 26,637,328 records were decoded on 11/7 from volume 4 (suisho5_c065.partial.bin); volume 4 itself is gone.
Volume 4's carry slice starts at the last dictionary reset of volume 4 (cpos 96578334823, upos 167235289088), which
lies 100,204,032 bytes before the end of the partial. So: decode from that reset (carry + volume 5), check that the
first 100,204,032 decoded bytes equal the tail of the partial (an independent check of both), then append the rest
of chunk 65. Optionally (--check-next) compare the bytes right after chunk 65 with the head of suisho5_c066.bin,
which t212_suisho5_vol.py extract decodes from a different (later) reset.

    python3 -I t280_fill_c065.py --vol VOLDIR --chunks CHUNKDIR [--check-next]
Prints T280_C065 ... and ends with T280_C065_OK or raises.
"""
import argparse
import hashlib
import importlib.util
import lzma
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("t212", os.path.join(HERE, "t212_suisho5_vol.py"))
t212 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t212)

N, REC = t212.N, t212.REC
RESET_CPOS, RESET_UPOS = 96578334823, 167235289088
PARTIAL_ROWS = 26_637_328


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--check-next", action="store_true")
    args = ap.parse_args()
    part_path = os.path.join(args.chunks, "suisho5_c065.partial.bin")
    part = open(part_path, "rb").read()
    assert len(part) == PARTIAL_ROWS * REC, len(part)
    u0 = 65 * N * REC
    part_end = u0 + len(part)
    overlap = part_end - RESET_UPOS
    assert 0 < overlap < len(part)
    need = N * REC - len(part)
    extra = (64 << 20) if args.check_next else 0
    want = overlap + need + extra
    s = t212.Stream(args.vol)
    assert s.available(RESET_CPOS), "carry of volume 4 not found"
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "dict_size": t212.DICT}])
    out, cpos = bytearray(), RESET_CPOS
    while len(out) < want:
        if dec.needs_input:
            data = s.read(cpos, t212.BLOCK)
            if not data:
                raise RuntimeError(f"ran out of compressed bytes at {cpos}")
            cpos += len(data)
            out += dec.decompress(data, max_length=t212.BLOCK)
        else:
            out += dec.decompress(b"", max_length=t212.BLOCK)
    same = bytes(out[:overlap]) == part[len(part) - overlap:]
    print(f"T280_C065 overlap={overlap} bytes equal_to_partial_tail={same}", flush=True)
    if not same:
        raise SystemExit("T280_C065_MISMATCH: decoded bytes differ from the partial's tail")
    tail = bytes(out[overlap:overlap + need])
    full = part + tail
    assert len(full) == N * REC
    sha = hashlib.sha256(full).hexdigest()
    tmp = os.path.join(args.chunks, "suisho5_c065.bin.tmp")
    with open(tmp, "wb") as f:
        f.write(full)
    os.replace(tmp, os.path.join(args.chunks, "suisho5_c065.bin"))
    print(f"T280_C065 rows={N} sha256={sha}", flush=True)
    if args.check_next:
        nxt = os.path.join(args.chunks, "suisho5_c066.bin")
        nxt_tmp = nxt + ".tmp"
        path = nxt if os.path.exists(nxt) else nxt_tmp
        with open(path, "rb") as f:
            head = f.read(extra)
        ok = len(head) == extra and head == bytes(out[overlap + need:overlap + need + extra])
        print(f"T280_C065 next_chunk_head_equal={ok} (compared {len(head)} bytes of {os.path.basename(path)})", flush=True)
        if not ok:
            raise SystemExit("T280_C065_NEXT_MISMATCH")
    print("T280_C065_OK", flush=True)


if __name__ == "__main__":
    main()
