"""Task 305 (評価関数の形): YaneuraOu SFNN (without PSQT) nn.bin layout and its integer
forward, for ``SFNN_halfkahm2_<fd>_15_32_k3k3`` (fd = 1536 is upstream's sfnn-1536.h; smaller fd comes from the
upstream generator nnue_arch_gen.py). Read from 820940e (no source copied; the layout is re-stated here):

  header   u32 kVersion 0x7AF32F16, u32 kHashValue 0x3c203b32 (fixed for SFNNwoPSQT), u32 n, arch[n]
  FT       u32 hash 0x5f134ab8 (fixed), then two signed-LEB128 blocks ("COMPRESSED_LEB128", u32 byte count,
           bytes): bias i16[fd], weight i16[73305 * fd] (feature-major). The engine doubles both on read.
  stack x9 u32 hash 0x6333718A, fc_0: bias i32[16], weight i8[16 * fd] (row-major, out x in),
           fc_1: bias i32[32], weight i8[32 * 32] (inputs 30 + 2 padding), fc_2: bias i32[1], weight i8[32].

Forward (evaluate_nnue.cpp, nnue_feature_transformer.h with USE_ELEMENT_WISE_MULTIPLY, layers/*_explicit.h,
layers/sqr_clipped_relu.h), per perspective p in (side to move, other):
  acc = 2 * (bias + sum of active rows); a = clamp(acc[:fd/2], 0, 254), b = clamp(acc[fd/2:], 0, 254);
  ft[p] = (a * b) // 512 (uint8)                                          -> x = ft[stm] ++ ft[opp] (fd values)
  y0 = fc_0(x) (i32[16]); s = min(127, y0[:15]^2 >> 19); c = clamp(y0[:15] >> 6, 0, 127)
  y1 = fc_1(s ++ c ++ [0, 0]); h = clamp(y1 >> 6, 0, 127); out = fc_2(h) + y0[15]; eval = trunc(out / FV_SCALE)
The stack is kFToIndex[f_rank] + kEToIndex[e_rank] (k3k3), f_rank / e_rank = the ranks of the side-to-move king
and of the other king, each seen from its own side (stack_index_for_nnue; the rank index 0 is the far back rank).
"""
from __future__ import annotations

import struct

import numpy as np

VERSION = 0x7AF32F16
KHASH = 0x3C203B32
FT_HASH = 0x5F134AB8
NET_HASH = 0x6333718A
DIMS = 73305
H1, H2, STACKS = 15, 32, 9
MAGIC = b"COMPRESSED_LEB128"
F_TO_INDEX = (0, 0, 0, 3, 3, 3, 6, 6, 6)
E_TO_INDEX = (0, 0, 0, 1, 1, 1, 2, 2, 2)
# Task 337: k3k3z = own back rank / second rank / the rest, as upstream's king3_zone_by_king3_zone_bucket (re-stated).
STACK_TABLES = {"k3k3": (F_TO_INDEX, E_TO_INDEX),
                "k3k3z": ((6, 6, 6, 6, 6, 6, 6, 3, 0), (2, 2, 2, 2, 2, 2, 2, 1, 0))}


def arch_string(fd: int, buckets: str = "k3k3") -> bytes:
    net = "SFNN-1536" if fd == 1536 else f"SFNN_halfkahm2_{fd}_15_32_k3k3"
    if buckets != "k3k3":       # upstream's generated name; 820940e does not compare it, so the readers here must
        net = f"SFNN_HALFKAHM2_{fd}_15_32_{buckets.upper()}"
    return (f"ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[{DIMS}->{fd}x2],Network={net}"
            f"{{LayerStack={STACKS}}}").encode("ascii")


def leb128_encode(v: np.ndarray) -> bytes:
    """Signed LEB128 of an int array (values fit in int16 here; up to 3 bytes each), vectorized."""
    v = np.asarray(v, dtype=np.int64).ravel()
    n = np.ones(v.shape, dtype=np.int64)
    for k in (2, 3):
        lim = 1 << (7 * (k - 1) - 1)
        n[(v < -lim) | (v >= lim)] = k
    if np.any((v < -(1 << 20)) | (v >= (1 << 20))):
        raise ValueError("value out of the 3-byte range")
    b = np.stack([(v >> (7 * k)) & 0x7F for k in range(3)], axis=1)
    cont = np.arange(3)[None, :] < (n[:, None] - 1)
    b = b | (cont * 0x80)
    keep = np.arange(3)[None, :] < n[:, None]
    return b[keep].astype(np.uint8).tobytes()


def leb128_decode(buf: bytes, count: int) -> tuple[np.ndarray, int]:
    """Decode `count` signed LEB128 values from buf (starting right after the u32 byte count). Returns (values,
    bytes used)."""
    a = np.frombuffer(buf, dtype=np.uint8)
    ends = np.flatnonzero((a & 0x80) == 0)
    if len(ends) < count:
        raise ValueError("truncated LEB128 block")
    ends = ends[:count]
    starts = np.concatenate([[0], ends[:-1] + 1])
    ln = ends - starts + 1
    if ln.max() > 3:
        raise ValueError("LEB128 value longer than 3 bytes")
    val = np.zeros(count, dtype=np.int64)
    for k in range(3):
        m = ln > k
        val[m] |= (a[starts[m] + k].astype(np.int64) & 0x7F) << (7 * k)
    shift = 7 * ln
    last = a[ends].astype(np.int64)
    neg = (last & 0x40) != 0
    val[neg] -= (1 << shift[neg])
    return val, int(ends[-1] + 1)


def _decode_chunked(buf: bytes, count: int, chunk: int = 1 << 24) -> tuple[np.ndarray, int]:
    out = np.empty(count, dtype=np.int16)
    done = pos = 0
    while done < count:
        part = np.frombuffer(buf, dtype=np.uint8, count=min(chunk, len(buf) - pos), offset=pos)
        ends = np.flatnonzero((part & 0x80) == 0)
        if len(ends) == 0:
            raise ValueError("truncated LEB128 block")
        k = min(len(ends), count - done)
        v, used = leb128_decode(part[:ends[k - 1] + 1].tobytes(), k)
        out[done:done + k] = v
        done += k
        pos += used
    return out, pos


def _leb_block(v: np.ndarray, chunk: int = 1 << 22) -> bytes:
    v = np.asarray(v).ravel()
    body = b"".join(leb128_encode(v[i:i + chunk]) for i in range(0, len(v), chunk))
    return MAGIC + struct.pack("<I", len(body)) + body


def write(path: str, net: dict) -> int:
    """net: fd, ft_bias i16[fd], ft_w i16[DIMS, fd], stacks: 9 x {b0 i32[16], w0 i8[16, fd], b1 i32[32],
    w1 i8[32, 30], b2 i32[1], w2 i8[1, 32]}."""
    fd = net["fd"]
    check(net)
    arch = arch_string(fd, net.get("buckets", "k3k3"))
    out = [struct.pack("<III", VERSION, KHASH, len(arch)), arch, struct.pack("<I", FT_HASH),
           _leb_block(net["ft_bias"]), _leb_block(net["ft_w"])]
    for s in net["stacks"]:
        w1 = np.zeros((H2, 32), dtype=np.int8)
        w1[:, :2 * H1] = s["w1"]
        out += [struct.pack("<I", NET_HASH), s["b0"].astype("<i4").tobytes(), s["w0"].astype(np.int8).tobytes(),
                s["b1"].astype("<i4").tobytes(), w1.tobytes(), s["b2"].astype("<i4").tobytes(),
                s["w2"].astype(np.int8).tobytes()]
    data = b"".join(out)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def check(net: dict) -> None:
    fd = net["fd"]
    if fd % 64 or fd < 64:
        raise ValueError(f"fd {fd} must be a multiple of 64")
    if net["ft_bias"].shape != (fd,) or net["ft_w"].shape != (DIMS, fd):
        raise ValueError("FT shape")
    if len(net["stacks"]) != STACKS:
        raise ValueError("need 9 stacks")
    for s in net["stacks"]:
        shapes = dict(b0=(H1 + 1,), w0=(H1 + 1, fd), b1=(H2,), w1=(H2, 2 * H1), b2=(1,), w2=(1, H2))
        for k, sh in shapes.items():
            if s[k].shape != sh:
                raise ValueError(f"stack {k} shape {s[k].shape} != {sh}")


def parse(path: str) -> dict:
    with open(path, "rb") as f:
        buf = f.read()
    version, khash, n = struct.unpack_from("<III", buf, 0)
    o = 12
    arch = buf[o:o + n].decode("ascii")
    o += n
    if version != VERSION or khash != KHASH:
        raise ValueError("not an SFNN file")
    fd = int(arch.split("->")[1].split("x2]")[0])
    (h,) = struct.unpack_from("<I", buf, o)
    o += 4
    if h != FT_HASH:
        raise ValueError("FT hash")
    vals = []
    for count in (fd, DIMS * fd):
        if buf[o:o + len(MAGIC)] != MAGIC:
            raise ValueError("LEB128 magic")
        o += len(MAGIC)
        (nb,) = struct.unpack_from("<I", buf, o)
        o += 4
        v, used = _decode_chunked(buf[o:o + nb], count)
        if used != nb:
            raise ValueError("LEB128 byte count")
        vals.append(v.astype(np.int16))
        o += nb
    stacks = []
    for _ in range(STACKS):
        (h,) = struct.unpack_from("<I", buf, o)
        o += 4
        if h != NET_HASH:
            raise ValueError("network hash")
        s = {}
        for name, cnt, dt, shape in (("b0", H1 + 1, "<i4", (H1 + 1,)), ("w0", (H1 + 1) * fd, "<i1", (H1 + 1, fd)),
                                     ("b1", H2, "<i4", (H2,)), ("w1", H2 * 32, "<i1", (H2, 32)),
                                     ("b2", 1, "<i4", (1,)), ("w2", H2, "<i1", (1, H2))):
            s[name] = np.frombuffer(buf, dt, cnt, o).copy().reshape(shape)
            o += cnt * np.dtype(dt).itemsize
        s["w1"] = s["w1"][:, :2 * H1].copy()
        stacks.append(s)
    if o != len(buf):
        raise ValueError(f"byte accounting off: {o} != {len(buf)}")
    out = dict(fd=fd, ft_bias=vals[0], ft_w=vals[1].reshape(DIMS, fd), stacks=stacks)
    if "_K3K3Z{" in arch:       # absent = k3k3
        out["buckets"] = "k3k3z"
    return out


def stack_index(stm_king: int, opp_king: int, stm_is_black: bool, buckets: str = "k3k3") -> int:
    """Squares in YaneuraOu / cshogi numbering (file * 9 + rank)."""
    f_rank = (stm_king if stm_is_black else 80 - stm_king) % 9
    e_rank = (80 - opp_king if stm_is_black else opp_king) % 9
    f_to_index, e_to_index = STACK_TABLES[buckets]
    return min(f_to_index[f_rank] + e_to_index[e_rank], STACKS - 1)


def ft_output(net: dict, rows) -> np.ndarray:
    fd = net["fd"]
    acc = 2 * (net["ft_bias"].astype(np.int64) + net["ft_w"][list(rows)].astype(np.int64).sum(0))
    a = np.clip(acc[:fd // 2], 0, 254)
    b = np.clip(acc[fd // 2:], 0, 254)
    return (a * b) // 512


def int_forward(net: dict, own_rows, opp_rows, stack: int, fv_scale: int = 16) -> int:
    x = np.concatenate([ft_output(net, own_rows), ft_output(net, opp_rows)])
    s = net["stacks"][stack]
    y0 = s["b0"].astype(np.int64) + s["w0"].astype(np.int64) @ x
    sq = np.minimum(127, (y0[:H1] * y0[:H1]) >> 19)
    cr = np.clip(y0[:H1] >> 6, 0, 127)
    y1 = s["b1"].astype(np.int64) + s["w1"].astype(np.int64) @ np.concatenate([sq, cr])
    h = np.clip(y1 >> 6, 0, 127)
    o = int(s["b2"][0]) + int(s["w2"].astype(np.int64)[0] @ h) + int(y0[H1])
    q = abs(o) // fv_scale
    return q if o >= 0 else -q


def random_stacks(rng: np.random.Generator, fd: int, scale0: int = 8) -> list[dict]:
    out = []
    for _ in range(STACKS):
        out.append(dict(b0=rng.integers(-2000, 2001, H1 + 1).astype(np.int32),
                        w0=rng.integers(-scale0, scale0 + 1, (H1 + 1, fd)).astype(np.int8),
                        b1=rng.integers(-2000, 2001, H2).astype(np.int32),
                        w1=rng.integers(-30, 31, (H2, 2 * H1)).astype(np.int8),
                        b2=rng.integers(-500, 501, 1).astype(np.int32),
                        w2=rng.integers(-60, 61, (1, H2)).astype(np.int8)))
    return out


def _self_check() -> None:
    import tempfile
    import os
    rng = np.random.default_rng(1)
    v = np.concatenate([np.arange(-70000, 70000, 37), [-32768, 32767, -64, 63, -65, 64, -8192, 8191, -8193, 8192]])
    d, used = leb128_decode(leb128_encode(v), len(v))
    assert used == len(leb128_encode(v)) and np.array_equal(d, v)
    v16 = v[(v >= -32768) & (v < 32768)]
    d2, used2 = _decode_chunked(leb128_encode(v16), len(v16), chunk=1000)
    assert used2 == len(leb128_encode(v16)) and np.array_equal(d2, v16)
    fd = 128
    net = dict(fd=fd, ft_bias=rng.integers(-50, 50, fd).astype(np.int16),
               ft_w=rng.integers(-40, 40, (DIMS, fd)).astype(np.int16), stacks=random_stacks(rng, fd))
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "nn.bin")
        write(p, net)
        back = parse(p)
    assert back["fd"] == fd and np.array_equal(back["ft_w"], net["ft_w"]) and np.array_equal(back["ft_bias"],
                                                                                          net["ft_bias"])
    for a, b in zip(back["stacks"], net["stacks"]):
        for k in a:
            assert np.array_equal(a[k], b[k]), k
    # Initial position: black king 5九 = 4*9+8 = 44 (rank 8 -> 6), white king 5一 = 36, seen from black 80-36 = 44
    # (rank 8 -> 2): 8 for either side to move. A black king on 5一 with the white king on 5九: 0 + 0.
    assert stack_index(44, 36, True) == 8 and stack_index(36, 44, False) == 8
    assert stack_index(36, 44, True) == 0 and stack_index(44, 36, False) == 0
    # k3k3z: both on their back ranks 0; the mover on the second rank 3; the other on it 1; both elsewhere 8
    assert stack_index(44, 36, True, "k3k3z") == 0 and stack_index(43, 36, True, "k3k3z") == 3
    assert stack_index(44, 37, True, "k3k3z") == 1 and stack_index(36, 44, True, "k3k3z") == 8
    print("YANE_SFNN_OK")


if __name__ == "__main__":
    _self_check()
