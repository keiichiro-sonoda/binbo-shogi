#!/usr/bin/env python3
"""Task 249: 学習器 (trainer.train_nnue) を, 最初の隠れ層 (l0) のバイアスの初期値だけ T249_L0_BIAS に替えて回す包み。

学習器のコードは Task 247 が使っているので変えない。QATSharedNNUE.reset_parameters のあとで l0.bias を定数にする
(乱数は使わないので, ほかの初期値は同じ seed のときと同じ)。引数は trainer.train_nnue と同じ。
"""
import os
import runpy

import torch

from trainer import nnue

_orig = nnue.QATSharedNNUE.reset_parameters
_bias = float(os.environ["T249_L0_BIAS"])


def _reset(self):
    _orig(self)
    torch.nn.init.constant_(self.l0.bias, _bias)


nnue.QATSharedNNUE.reset_parameters = _reset
print(f"t249_train_bias: l0.bias init = {_bias}", flush=True)
runpy.run_module("trainer.train_nnue", run_name="__main__")
