"""Task 149: versioned HalfKP integer header; legacy BNNQ bytes stay unchanged.

Task 269: BNQ3 = BNQ2's fields + the number of stacks of the later layers + the byte length of
the progress file appended after the tensors. Body of a BNQ3 file:
    emb i16[total*fd], ft_bias i16[fd],
    stacks x (w0 i8[h1*2fd], b0 i32[h1], w1 i8[h2*h1], b1 i32[h2], w2 i8[h2], b2 i32[1]),
    progress.bin (trainer/progress.py, verbatim)
One stack is never written as BNQ3: it keeps the BNNQ / BNQ2 bytes."""
import struct

MAGIC = b"BNNQ"
MAGIC_V2 = b"BNQ2"
MAGIC_STACKS = b"BNQ3"
HALFKP = 1


def header(total, fd, h1, h2, fv_scale=16, weight_scale_bits=6, stacks=1, progress_bytes=0):
    """Task 149: BNQ2 adds H2 and a feature id; tensor order is unchanged."""
    if min(total, fd, h1, h2, stacks) < 1:
        raise ValueError("quantized dimensions must be positive")
    if stacks > 1:
        if progress_bytes < 1:
            raise ValueError("a stacked net carries its progress file")
        return MAGIC_STACKS + struct.pack("<IIIIiIIII", total, fd, h1, h2, fv_scale, weight_scale_bits,
                                          HALFKP, stacks, progress_bytes)
    if progress_bytes:
        raise ValueError("only a stacked net carries a progress file")
    if h1 == h2:
        return MAGIC + struct.pack("<IIIiI", total, fd, h1, fv_scale, weight_scale_bits)
    return MAGIC_V2 + struct.pack("<IIIIiII", total, fd, h1, h2,
                                 fv_scale, weight_scale_bits, HALFKP)


def read_header(buf):
    """Task 149: reject unknown features/versions before reading tensors."""
    stacks, progress_bytes = 1, 0
    if buf[:4] == MAGIC:
        total, fd, h1, fv, bits = struct.unpack_from("<IIIiI", buf, 4)
        h2, offset = h1, 24
    elif buf[:4] in (MAGIC_V2, MAGIC_STACKS):
        total, fd, h1, h2, fv, bits, feature = struct.unpack_from("<IIIIiII", buf, 4)
        if feature != HALFKP:
            raise ValueError(f"unsupported {buf[:4].decode()} feature id: {feature}")
        offset = 32
        if buf[:4] == MAGIC_STACKS:
            stacks, progress_bytes = struct.unpack_from("<II", buf, 32)
            offset = 40
            if stacks < 2 or progress_bytes < 1:
                raise ValueError("BNQ3 needs at least 2 stacks and a progress file")
    else:
        raise ValueError(f"unsupported quantized magic: {buf[:4]!r}")
    if min(total, fd, h1, h2) < 1 or (fv, bits) != (16, 6):
        raise ValueError("unsupported quantized dimensions/scales")
    return dict(total=total, fd=fd, hidden=h1, hidden2=h2, fv_scale=fv,
                weight_scale_bits=bits, stacks=stacks, progress_bytes=progress_bytes), offset
