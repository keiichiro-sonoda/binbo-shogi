"""Task 305 stage 2 (the net-shape work): YaneuraOu's SFNN without PSQT (sfnn-1536.h and the generator's
SFNN_halfkahm2_<fd>_15_32_k3k3) as a quantization-aware trainer model, on QATSharedNNUE's HalfKA_hm2 feature
transformer (the shared HalfKP inputs, the tie onto HalfKA_hm2 rows, the factorizer, the sparse / fused paths).

The integer forward it models is trainer/yane_sfnn.py's (820940e, re-stated there). In the trainer's float units
(FT ints / 127, hidden weights / 64, activations / 127):

  half h in (own = side to move, opp): acc_h = clamp(bias + sum of rows, 0, 1)          [fd]     (FT ints / 127)
  product: x_h[j] = floor(A_h[j] * A_h[j + fd/2] / 128) / 127, A = 127 acc (exact ints)   [fd/2]
  x = x_own ++ x_opp                                                                        [fd]
  p = fc_0[stack](x)                                   (16; hidden scales, p = y0_int / (64 * 127))
  c = floor(127 clamp(p[:15], 0, 1)) / 127, s = min(127, floor(y0_int^2 / 2^19)) / 127 for p[:15]
  h = clamp_act(fc_1[stack](s ++ c))                   (32)
  logit = fc_2[stack](h) (output scales, qat_out_scales) + y0_int[15] / (FV_SCALE * scale_cp)
so that logit * scale_cp = (fc_2 int + y0_int[15]) / FV_SCALE, the engine's eval before its truncation.

The stack is kFToIndex[rank of the side to move's king] + kEToIndex[rank of the other king], each seen from its
own side, i.e. the ranks of the two halves' king anchors (each half's smallest index // 2182, as expand_hm). With
fake_quant every rounding above is exact on the forward (the ints are formed from rounded values) and straight
through on the backward. Without fake_quant it is the continuous reference (x = a b 127/128, s = p^2 8128^2 / 2^19 / 127).

All nine stacks start equal (the same init copied), as the later layers of nnue-pytorch's layer stacks.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

try:
    from . import halfka_hm as hm_mod
    from . import kp
    from .nnue import (QAT_ACT_SCALE, QAT_FV_SCALE, QAT_HID_B_SCALE, QAT_HID_W_SCALE, QAT_I8_LIM, QAT_I32_LIM,
                       QATSharedNNUE, qat_out_scales)
except ImportError:
    import halfka_hm as hm_mod
    import kp
    from nnue import (QAT_ACT_SCALE, QAT_FV_SCALE, QAT_HID_B_SCALE, QAT_HID_W_SCALE, QAT_I8_LIM, QAT_I32_LIM,
                      QATSharedNNUE, qat_out_scales)

H1, H2, STACKS = 15, 32, 9
F_TO_INDEX = (0, 0, 0, 3, 3, 3, 6, 6, 6)
E_TO_INDEX = (0, 0, 0, 1, 1, 1, 2, 2, 2)
# Task 337: how the two kings' ranks pick one of the nine stacks. k3k3 = the tables above (the default, unchanged);
# k3k3z = the own back rank / the second rank / every other rank, numbered 0, 1, 2 from the back rank, as YaneuraOu
# reads it (the rank index 8 is the own back rank): stack = 3 * own + other.
STACK_TABLES = {"k3k3": (F_TO_INDEX, E_TO_INDEX),
                "k3k3z": ((6, 6, 6, 6, 6, 6, 6, 3, 0), (2, 2, 2, 2, 2, 2, 2, 1, 0))}
Y0_SCALE = QAT_HID_W_SCALE * QAT_ACT_SCALE          # 8128: y0_int = p * 8128
SQR_SHIFT = 2 * 6 + 7                               # yane: >> (2 * kWeightScaleBits + 7)


def _ste(cont: torch.Tensor, exact: torch.Tensor) -> torch.Tensor:
    return cont + (exact - cont).detach()


class QATSFNN(QATSharedNNUE):
    """SFNN (HalfKA_hm2, product FT, 9 king-rank stacks, 16 -> 30 -> 32 -> 1 with the skip). feature_dim = fd, the
    accumulator width of one perspective (1536 for sfnn-1536.h); it must be a multiple of 64 (the engine's chunks)."""

    STACK_PARAMS = ("l0w", "l0b", "l1w", "l1b", "l2w", "l2b")

    def __init__(self, feature_dim: int = 512, fake_quant: bool = True, scale_cp: float = 600.0,
                 factorize: bool = True, sparse_ft: bool = False, lazy_ft_adam: bool = False, dropout: float = 0.0,
                 buckets: str = "k3k3"):
        if buckets not in STACK_TABLES:
            raise ValueError(f"SFNN buckets must be one of {sorted(STACK_TABLES)}")
        if feature_dim % 64 or feature_dim < 64:
            raise ValueError("SFNN feature_dim must be a multiple of 64")
        super().__init__(total_features=hm_mod.HM_TOTAL, feature_dim=feature_dim, hidden_dim=H1 + 1, hidden_dim2=H2,
                         dropout=dropout, fake_quant=fake_quant, scale_cp=scale_cp,
                         tie_collapse_map=hm_mod.build_collapse_map(), factorize=factorize, sparse_ft=sparse_ft,
                         lazy_ft_adam=lazy_ft_adam, halfka_hm=True)
        del self.l0, self.l1, self.l2
        self.sfnn = True
        self.buckets = buckets
        f_to_index, e_to_index = STACK_TABLES[buckets]
        fd = feature_dim
        self.l0w = nn.Parameter(torch.zeros(STACKS, H1 + 1, fd))
        self.l0b = nn.Parameter(torch.zeros(STACKS, H1 + 1))
        self.l1w = nn.Parameter(torch.zeros(STACKS, H2, 2 * H1))
        self.l1b = nn.Parameter(torch.zeros(STACKS, H2))
        self.l2w = nn.Parameter(torch.zeros(STACKS, 1, H2))
        self.l2b = nn.Parameter(torch.zeros(STACKS, 1))
        self.register_buffer("f_to_index", torch.tensor(f_to_index, dtype=torch.long))
        self.register_buffer("e_to_index", torch.tensor(e_to_index, dtype=torch.long))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.feature_transform.weight, mean=0.0, std=0.01)
        if self.pad_idx is not None:
            self.feature_transform.weight.data[self.pad_idx].zero_()
        nn.init.zeros_(self.ft_bias)
        if not hasattr(self, "l0w"):        # called by the base class before the stacks exist
            return
        with torch.no_grad():
            for w, b in ((self.l0w, self.l0b), (self.l1w, self.l1b), (self.l2w, self.l2b)):
                one = torch.empty(w.shape[1:])
                nn.init.kaiming_uniform_(one, nonlinearity="relu")
                w.copy_(one.unsqueeze(0).expand_as(w))
                b.zero_()

    def check_buckets(self, state: dict, what: str) -> None:
        """The two tables are buffers, so a checkpoint carries its own and load_state_dict would silently replace this
        model's: refuse one trained with other tables."""
        want = dict(zip(("f_to_index", "e_to_index"), STACK_TABLES[self.buckets]))
        if any(k not in state or tuple(state[k].tolist()) != v for k, v in want.items()):
            raise ValueError(f"{what} was not trained with the {self.buckets} king-rank stacks")

    # ------------------------------------------------------------------ pieces
    def stack_index(self, own_flat, own_off, opp_flat, opp_off) -> torch.Tensor:
        """From the raw shared HalfKP inputs (before expand_hm): the anchors' ranks."""
        b = own_off.numel()
        a_own = own_flat.view(b, -1).min(1).values.div(kp.FEATURES_PER_KING, rounding_mode="floor")
        a_opp = opp_flat.view(b, -1).min(1).values.div(kp.FEATURES_PER_KING, rounding_mode="floor")
        return self.f_to_index[a_own % 9] + self.e_to_index[a_opp % 9]

    def product(self, feats: torch.Tensor) -> torch.Tensor:
        """[B, 2 fd] (own ++ opp, each clamped to [0, 1]) -> [B, fd] (each half's x)."""
        fd = self.feature_dim
        out = []
        for h in (feats[:, :fd], feats[:, fd:]):
            a, b = h[:, :fd // 2], h[:, fd // 2:]
            cont = a * b * (QAT_ACT_SCALE / 128.0)
            if self.fake_quant:
                ai, bi = torch.round(a * QAT_ACT_SCALE), torch.round(b * QAT_ACT_SCALE)
                exact = torch.floor(ai * bi / 128.0) / QAT_ACT_SCALE
                cont = _ste(cont, exact)
            out.append(cont)
        return torch.cat(out, dim=1)

    def _layer(self, x, w, b, w_scale, b_scale, stack):
        """Every stack's affine (fake-quantized), then each position's own stack. x [B, in] -> [B, out]."""
        S, o, i = w.shape
        wq = self._qw(w, w_scale, QAT_I8_LIM)
        bq = self._qw(b, b_scale, QAT_I32_LIM)
        y = F.linear(x, wq.reshape(S * o, i), bq.reshape(S * o)).view(-1, S, o)
        return y[torch.arange(x.shape[0], device=x.device), stack]

    def _sqr(self, p: torch.Tensor) -> torch.Tensor:
        cont = torch.clamp(p * p * (Y0_SCALE * Y0_SCALE / 2 ** SQR_SHIFT / QAT_ACT_SCALE), max=1.0)
        if not self.fake_quant:
            return cont
        y0 = torch.round(p * Y0_SCALE)
        exact = torch.clamp(torch.floor(y0 * y0 / 2 ** SQR_SHIFT), max=QAT_ACT_SCALE) / QAT_ACT_SCALE
        return _ste(cont, exact)

    def _act(self, p: torch.Tensor) -> torch.Tensor:
        """ClippedReLU from the integer pre-activation (y = round(p * 8128), clamp(y >> 6, 0, 127) / 127), so a y
        on a multiple of 64 is not decided by float rounding."""
        cont = torch.clamp(p, 0.0, 1.0)
        if not self.fake_quant:
            return cont
        y = torch.round(p * Y0_SCALE)
        exact = torch.clamp(torch.floor(y / 2 ** 6), 0, QAT_ACT_SCALE) / QAT_ACT_SCALE
        return _ste(cont, exact)

    def head(self, x: torch.Tensor, stack: torch.Tensor) -> torch.Tensor:
        p = self._layer(x, self.l0w, self.l0b, QAT_HID_W_SCALE, QAT_HID_B_SCALE, stack)       # [B, 16]
        z = torch.cat([self._sqr(p[:, :H1]), self._act(p[:, :H1])], dim=1)                    # [B, 30]
        h = self._act(self._layer(z, self.l1w, self.l1b, QAT_HID_W_SCALE, QAT_HID_B_SCALE, stack))
        ow, ob = qat_out_scales(self.scale_cp)
        out = self._layer(h, self.l2w, self.l2b, ow, ob, stack).squeeze(-1)
        skip = p[:, H1]
        if self.fake_quant:
            skip = _ste(skip, torch.round(skip * Y0_SCALE) / Y0_SCALE)
        return out + skip * (Y0_SCALE / (QAT_FV_SCALE * self.scale_cp))

    # ------------------------------------------------------------------ the module's interface
    def forward(self, own_flat, own_off, opp_flat, opp_off) -> torch.Tensor:
        stack = self.stack_index(own_flat, own_off, opp_flat, opp_off)
        feats = self.forward_features(own_flat, own_off, opp_flat, opp_off)
        return self.head(self.product(feats), stack)

    def forward_hidden(self, *a, **k):
        raise NotImplementedError("SFNN has no single hidden layer to return")

    def forward_hidden_from_features(self, *a, **k):
        raise NotImplementedError("SFNN: use product() and head()")

    def forward_output(self, *a, **k):
        raise NotImplementedError("SFNN: use head()")


def quantize_sfnn_layers(state: dict, scale_cp: float) -> list[dict]:
    """The nine stacks' integer layers in trainer/yane_sfnn.py's layout (b0 i32[16], w0 i8[16, fd], b1 i32[32],
    w1 i8[32, 30], b2 i32[1], w2 i8[1, 32]), with the fake quantization's grids."""
    import numpy as np

    def q(t, scale, lim, dtype):       # float32, as _fake_quant (the trainer's forward), not float64
        return torch.clamp(torch.round(t.float() * scale), -lim, lim).to(torch.int64).numpy().astype(dtype)

    ow, ob = qat_out_scales(scale_cp)
    out = []
    for k in range(STACKS):
        out.append(dict(b0=q(state["l0b"][k], QAT_HID_B_SCALE, QAT_I32_LIM, np.int32),
                        w0=q(state["l0w"][k], QAT_HID_W_SCALE, QAT_I8_LIM, np.int8),
                        b1=q(state["l1b"][k], QAT_HID_B_SCALE, QAT_I32_LIM, np.int32),
                        w1=q(state["l1w"][k], QAT_HID_W_SCALE, QAT_I8_LIM, np.int8),
                        b2=q(state["l2b"][k], ob, QAT_I32_LIM, np.int32),
                        w2=q(state["l2w"][k], ow, QAT_I8_LIM, np.int8)))
    return out
