#!/usr/bin/env python3
"""1 組の nn.bin (HalfKP, やねうら王の形) から, 後ろの層を N 組並べた nn.bin を作る (Task 269)。

    stack_nn.py <nn.bin> <out nn.bin> --stacks 8 [--bias-shift K:DELTA ...]
    stack_nn.py --info <nn.bin>

pb8 のビルド (tools/yaneuraou_pb8/README.md) が読む形:
    今と同じ頭 (version, hash, 構造の文字列) + 入力層のブロック + 後ろの層のブロック × N
後ろの層のブロック 1 つは, 今の 1 組の nn.bin の後ろの層のブロックと同じ並び:
    u32 hash, [i32 bias[out], i8 weight[out × pad32(in)]] × 3 層 (入力に近い層から)

このスクリプトは元のブロックをそのまま N 回並べるだけで, 重みは変えない。
--bias-shift K:DELTA は確かめ用: 組 K の出力層の bias (int32, 1 個) に DELTA を足す。
評価値は「出力 ÷ FV_SCALE」なので, FV_SCALE 16 なら DELTA 16 が評価値 1 にあたる。

ファイルの扱いはここで閉じている (trainer/ は読まない)。入力は変えない。
"""
from __future__ import annotations

import argparse
import hashlib
import re
import struct
import sys

VERSION = 0x7AF32F16
KIN = 81 * 1548          # HalfKP の入力の数


def _pad32(n: int) -> int:
    return (n + 31) // 32 * 32


def _sha(buf: bytes) -> str:
    return hashlib.sha256(buf).hexdigest()


def layout(buf: bytes) -> dict:
    """頭と入力層を読み, 後ろの層のブロック 1 つの大きさと出力層の bias の位置を出す。"""
    version, khash, archsize = struct.unpack_from("<III", buf, 0)
    if version != VERSION:
        raise ValueError(f"nn.bin version 0x{version:08X}, expected 0x{VERSION:08X}")
    arch = buf[12:12 + archsize].decode("ascii")
    m = re.match(r"Features=HalfKP\(Friend\)\[(\d+)->(\d+)x2\],Network=(.*)$", arch)
    if not m or int(m[1]) != KIN:
        raise ValueError(f"not a plain HalfKP(Friend) nn.bin: {arch!r}")
    fd = int(m[2])
    # 構造の文字列は出力に近い層から並ぶ: AffineTransform[1<-96](ClippedReLU[96](AffineTransform[96<-8](...
    affine = [(int(o), int(i)) for o, i in re.findall(r"\[(\d+)<-(\d+)\]", m[3])][::-1]
    if len(affine) != 3 or affine[0][1] != 2 * fd or affine[2][0] != 1:
        raise ValueError(f"unexpected network structure: {m[3]!r}")
    for (o_prev, _), (_, i_next) in zip(affine, affine[1:]):
        if o_prev != i_next:
            raise ValueError(f"layer sizes do not chain: {affine}")
    ft_start = 12 + archsize
    ft_size = 4 + 2 * fd + 2 * fd * KIN
    block_size = 4 + sum(4 * o + o * _pad32(i) for o, i in affine)
    out_bias_offset = block_size - _pad32(affine[2][1]) - 4      # ブロックの先頭から
    net_start = ft_start + ft_size
    rest = len(buf) - net_start
    if rest <= 0 or rest % block_size:
        raise ValueError(f"byte accounting off: {rest} bytes after the feature transformer, "
                         f"block is {block_size} bytes")
    return dict(arch=arch, khash=khash, fd=fd, affine=affine, net_start=net_start,
                block_size=block_size, out_bias_offset=out_bias_offset, stacks=rest // block_size)


def out_biases(buf: bytes, lay: dict) -> list[int]:
    return [struct.unpack_from("<i", buf, lay["net_start"] + k * lay["block_size"] + lay["out_bias_offset"])[0]
            for k in range(lay["stacks"])]


def info(path: str) -> int:
    buf = open(path, "rb").read()
    lay = layout(buf)
    blocks = [buf[lay["net_start"] + k * lay["block_size"]: lay["net_start"] + (k + 1) * lay["block_size"]]
              for k in range(lay["stacks"])]
    print(f"{path}: {len(buf)} bytes sha256={_sha(buf)}")
    print(f"  arch={lay['arch']}")
    print(f"  khash=0x{lay['khash']:08X} fd={lay['fd']} affine(out,in)={lay['affine']} "
          f"block={lay['block_size']} bytes stacks={lay['stacks']}")
    print(f"  out_bias={out_biases(buf, lay)}")
    print(f"  distinct_blocks={len(set(blocks))}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--stacks", type=int, default=8)
    ap.add_argument("--bias-shift", action="append", default=[], metavar="K:DELTA",
                    help="組 K の出力層の bias に DELTA を足す (確かめ用, 何回でも書ける)")
    ap.add_argument("--info", metavar="NN_BIN", help="nn.bin の形 (組の数, 出力層の bias) を表示するだけ")
    args = ap.parse_args()
    if args.info:
        return info(args.info)
    if not args.src or not args.dst:
        ap.error("src and dst are required")
    if args.stacks < 1:
        ap.error("--stacks must be positive")

    buf = open(args.src, "rb").read()
    lay = layout(buf)
    if lay["stacks"] != 1:
        raise SystemExit(f"{args.src}: already has {lay['stacks']} stacks (need a single-stack nn.bin)")
    head = buf[:lay["net_start"]]
    block = buf[lay["net_start"]:]
    assert len(block) == lay["block_size"]

    shifts: dict[int, int] = {}
    for spec in args.bias_shift:
        k_s, d_s = spec.split(":", 1)
        k, d = int(k_s), int(d_s)
        if not 0 <= k < args.stacks:
            ap.error(f"--bias-shift {spec}: stack must be in 0..{args.stacks - 1}")
        shifts[k] = shifts.get(k, 0) + d

    (bias0,) = struct.unpack_from("<i", block, lay["out_bias_offset"])
    out = bytearray(head)
    for k in range(args.stacks):
        b = bytearray(block)
        new_bias = bias0 + shifts.get(k, 0)
        if not -(1 << 31) <= new_bias < (1 << 31):
            raise SystemExit(f"stack {k}: output bias {new_bias} does not fit in int32")
        struct.pack_into("<i", b, lay["out_bias_offset"], new_bias)
        out += b
    with open(args.dst, "wb") as f:
        f.write(out)

    # 書いたものを読み直して確かめる: 頭と入力層は元と同じ, 組の数, 出力層の bias 以外は元のブロックと同じ。
    back = open(args.dst, "rb").read()
    lay2 = layout(back)
    assert lay2["stacks"] == args.stacks and back[:lay["net_start"]] == head
    assert len(back) == len(buf) + (args.stacks - 1) * lay["block_size"]
    for k in range(args.stacks):
        b = bytearray(back[lay["net_start"] + k * lay["block_size"]: lay["net_start"] + (k + 1) * lay["block_size"]])
        struct.pack_into("<i", b, lay["out_bias_offset"], bias0)
        assert bytes(b) == block, f"stack {k} differs from the source block outside the output bias"
    print(f"STACK_NN src={args.src} ({len(buf)} bytes, sha256={_sha(buf)[:16]}) "
          f"dst={args.dst} ({len(back)} bytes, sha256={_sha(back)[:16]}) stacks={args.stacks} "
          f"block={lay['block_size']} out_bias={out_biases(back, lay2)} shifts={shifts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
