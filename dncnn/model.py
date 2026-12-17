"""DnCNN network definition (Zhang et al., TIP 2017).

Structure (17 layers for DnCNN-S):
    conv -> relu
    (conv -> [bn] -> relu) x (nb-2)
    conv
and the network predicts the *noise residual*, so the clean estimate is
    x_hat = y - R(y)

The attribute is named ``model`` (not ``body``) on purpose: the official
KAIR weights are stored with keys ``model.0.weight`` ... ``model.32.bias``
for nb=17 (BN already merged), so keeping the name lets us load them
with ``strict=True`` and no key remapping.
"""

import torch
import torch.nn as nn


class DnCNN(nn.Module):
    def __init__(self, nb=17, nc=64, in_nc=1, out_nc=1, use_bn=True, use_residual=True):
        super().__init__()
        self.use_residual = use_residual

        layers = [nn.Conv2d(in_nc, nc, 3, 1, 1, bias=True), nn.ReLU(True)]
        for _ in range(nb - 2):
            layers.append(nn.Conv2d(nc, nc, 3, 1, 1, bias=True))
            if use_bn:
                layers.append(nn.BatchNorm2d(nc))
            layers.append(nn.ReLU(True))
        layers.append(nn.Conv2d(nc, out_nc, 3, 1, 1, bias=True))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        out = self.model(x)
        return x - out if self.use_residual else out


def init_weights(model, init_type="orthogonal", gain=0.2):
    """Match KAIR: orthogonal init with gain 0.2 for conv, uniform for BN."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            if init_type == "orthogonal":
                nn.init.orthogonal_(m.weight, gain=gain)
            elif init_type == "kaiming_normal":
                nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
            elif init_type == "xavier_normal":
                nn.init.xavier_normal_(m.weight)
            else:
                raise ValueError(f"unknown init_type: {init_type}")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.uniform_(m.weight, 0.9, 1.1)
            nn.init.constant_(m.bias, 0.0)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
