"""Big-net speed (bignet, reports/npu_bignet.md): write untrained model.pt files of other shapes for the NPU speed test.

The same Net as K2 (train_cnn.Net(ch, blocks, "base"), the class k2_train.py trains) with PyTorch's default init and the
BatchNorm running statistics set from a few random 0/1 inputs, so pack_build.py can fold and pack them exactly as it
packs K2. The weights are random: only the speed and the NPU placement are measured from these, never playing strength.

  python make_rand_models.py <out_dir> 192x10 192x15 256x10 ...   ->  <out_dir>/r<ch>x<blocks>/model.pt
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_cnn import Net  # noqa: E402

out = sys.argv[1]
for shape in sys.argv[2:]:
    ch, blocks = (int(t) for t in shape.split("x"))
    torch.manual_seed(1203)
    net = Net(ch, blocks, "base")
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = None  # cumulative average over the batches below
    net.train()
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for _ in range(8):
            net((torch.rand(64, 119, 9, 9, generator=g) < 0.08).float())
    d = os.path.join(out, f"r{ch}x{blocks}")
    os.makedirs(d, exist_ok=True)
    torch.save({"state_dict": net.eval().state_dict(), "config": {"ch": ch, "blocks": blocks, "arch": "base"},
                "note": "random weights, speed test only"}, os.path.join(d, "model.pt"))
    print("RAND_MODEL", d, sum(p.numel() for p in net.parameters()))
