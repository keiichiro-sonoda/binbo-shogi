"""Task 305: plain (Simple, one stack) YaneuraOu nn.bin layouts beyond trainer/yane_nnue.py's HalfKP set:
HalfKP 1024x2-8-96 and HalfKA_hm2 512x2-8-96 (and the existing HalfKP shapes, for the check below).

The byte layout is the one of ``trainer/yane_nnue.py`` (header, FeatureTransformer: u32 hash, i16 bias[fd],
i16 weight[fd * kInputDimensions] in feature-major plain order, then one Network block). Only the feature set's
name, input size and hash differ. The hashes follow 820940e:
  HalfKP<Friend>::kHashValue     = 0x5D69D5B9 ^ 1, kInputDimensions 125388   (features/half_kp.h)
  HalfKA_hm2<Friend>::kHashValue = 0x7f234cb9 ^ 1, kInputDimensions 73305    (features/half_ka_hm2.h)
  FeatureTransformer hash = RawFeatures::kHashValue ^ (2 * fd)              (nnue_feature_transformer.h)
The network part (InputSlice, AffineTransform[SparseInput], ClippedReLU) is yane_nnue.halfkp_architecture's.
The engine only warns on a header hash mismatch, so the gate (experiments/net_shape/export_shapes.py gate) fails on that warning.
"""
from __future__ import annotations

import struct

import numpy as np

try:
    from . import yane_nnue as yn
except ImportError:
    import yane_nnue as yn

FEATURES = {
    "halfkp": dict(name="HalfKP(Friend)", dims=yn.KIN, hash=0x5D69D5B9 ^ 1),
    "halfkahm2": dict(name="HalfKA_hm2(Friend)", dims=73305, hash=0x7F234CB9 ^ 1),
}
SHAPES = {("halfkp", 512, 8, 96), ("halfkp", 1024, 8, 96), ("halfkahm2", 512, 8, 96),
          ("halfkp", 256, 32, 32), ("halfkp", 256, 8, 96)}


def architecture(feature: str, fd: int, h1: int, h2: int, sparse: bool = True) -> dict:
    if (feature, fd, h1, h2) not in SHAPES:
        raise ValueError(f"unsupported shape {(feature, fd, h1, h2)}")
    mask = 0xFFFFFFFF
    f = FEATURES[feature]
    ft_hash = f["hash"] ^ (2 * fd)
    h = 0xEC42E90D ^ (2 * fd)
    net = f"InputSlice[{2 * fd}(0:{2 * fd})]"
    layers = []
    for i, (out, inp) in enumerate(((h1, 2 * fd), (h2, h1), (1, h2))):
        h = ((0xCC03DAE4 + out) ^ (h >> 1) ^ (h << 31)) & mask
        name = "AffineTransformSparseInput" if i == 0 and sparse else "AffineTransform"
        net = f"{name}[{out}<-{inp}]({net})"
        layers.append(dict(out=out, in_real=inp, pin=yn._pad(inp)))
        if i < 2:
            h = (h + 0x538D24C7) & mask
            net = f"ClippedReLU[{out}]({net})"
    arch = f"Features={f['name']}[{f['dims']}->{fd}x2],Network={net}".encode("ascii")
    return dict(version=yn.VERSION, khash=ft_hash ^ h, ft_hash=ft_hash, net_hash=h, arch=arch, fd=fd,
                dims=f["dims"], layers=layers, feature=feature)


def assemble(spec: dict, ft_bias: np.ndarray, ft_w: np.ndarray, layers: list[dict]) -> dict:
    """ft_w: int16 [dims, fd] (row = feature index). layers: [{'bias': i32[out], 'weight': i8[out, in_real]}]."""
    fd, dims = spec["fd"], spec["dims"]
    if ft_w.shape != (dims, fd) or ft_bias.shape != (fd,):
        raise ValueError(f"FT shape {ft_w.shape} / {ft_bias.shape} for {dims}x{fd}")
    out_layers = []
    for L, s in zip(layers, spec["layers"]):
        w = np.asarray(L["weight"], dtype=np.int8)
        if w.shape != (s["out"], s["in_real"]):
            raise ValueError(f"layer shape {w.shape} != {(s['out'], s['in_real'])}")
        padded = np.zeros((s["out"], s["pin"]), dtype=np.int8)
        padded[:, :s["in_real"]] = w
        out_layers.append(dict(bias=np.asarray(L["bias"], dtype=np.int32), weight=padded.reshape(-1), **s))
    return dict(version=spec["version"], khash=spec["khash"], arch=spec["arch"], ft_hash=spec["ft_hash"],
                net_hash=spec["net_hash"], ft_bias=ft_bias.astype(np.int16), ft_w=ft_w.astype(np.int16).reshape(-1),
                layers=out_layers)


def write(path: str, p: dict) -> int:
    return yn.write(path, p)


def parse(path: str, spec: dict) -> dict:
    """Read a file of the given shape (checks the header against spec and the byte count)."""
    with open(path, "rb") as f:
        buf = f.read()
    version, khash, n = struct.unpack_from("<III", buf, 0)
    o = 12
    arch = buf[o:o + n]
    o += n
    if (version, khash, arch) != (spec["version"], spec["khash"], spec["arch"]):
        raise ValueError("header does not match the shape")
    (ft_hash,) = struct.unpack_from("<I", buf, o)
    o += 4
    fd, dims = spec["fd"], spec["dims"]
    ft_bias = np.frombuffer(buf, "<i2", fd, o).copy()
    o += 2 * fd
    ft_w = np.frombuffer(buf, "<i2", fd * dims, o).copy().reshape(dims, fd)
    o += 2 * fd * dims
    (net_hash,) = struct.unpack_from("<I", buf, o)
    o += 4
    if (ft_hash, net_hash) != (spec["ft_hash"], spec["net_hash"]):
        raise ValueError("component hash mismatch")
    layers = []
    for s in spec["layers"]:
        b = np.frombuffer(buf, "<i4", s["out"], o).copy()
        o += 4 * s["out"]
        w = np.frombuffer(buf, "<i1", s["out"] * s["pin"], o).copy().reshape(s["out"], s["pin"])[:, :s["in_real"]]
        o += s["out"] * s["pin"]
        layers.append(dict(bias=b, weight=w))
    if o != len(buf):
        raise ValueError(f"byte accounting off: {o} != {len(buf)}")
    return dict(ft_bias=ft_bias, ft_w=ft_w, layers=layers)


def int_forward(net: dict, own_rows, opp_rows, shift: int = 6, fv_scale: int = 16) -> int:
    """YaneuraOu's integer forward of a Simple net (FT clamp 0..127, two hidden ClippedReLU, FV_SCALE division
    truncating toward zero), from the active rows of both perspectives (side to move first)."""
    w = net["ft_w"]
    b = net["ft_bias"].astype(np.int64)
    acc = [b + w[list(own_rows)].astype(np.int64).sum(0), b + w[list(opp_rows)].astype(np.int64).sum(0)]
    x = np.concatenate([np.clip(a, 0, 127) for a in acc])
    (L0, L1, L2) = net["layers"]
    h0 = np.clip((L0["bias"].astype(np.int64) + L0["weight"].astype(np.int64) @ x) >> shift, 0, 127)
    h1 = np.clip((L1["bias"].astype(np.int64) + L1["weight"].astype(np.int64) @ h0) >> shift, 0, 127)
    o = int(L2["bias"][0]) + int(L2["weight"].astype(np.int64)[0] @ h1)
    q = abs(o) // fv_scale
    return q if o >= 0 else -q


def _self_check() -> None:
    """The HalfKP shapes must reproduce trainer/yane_nnue.py's headers exactly."""
    for fd, h1, h2 in yn.SUPPORTED:
        for sparse in (False, True):
            a = yn.halfkp_architecture(fd, h1, h2, sparse)
            b = architecture("halfkp", fd, h1, h2, sparse)
            if any(a[k] != b[k] for k in ("khash", "ft_hash", "net_hash", "arch")):
                raise AssertionError(f"halfkp {fd} {h1} {h2} {sparse} differs from yane_nnue")
    print("YANE_SHAPES_OK")


if __name__ == "__main__":
    _self_check()
