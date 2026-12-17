"""Additive white Gaussian noise (AWGN) utilities.

Global convention for this project (matches the official MATLAB code):

    image is loaded as float32 in [0, 1]     (im2double + /255)
    sigma is given on the 0-255 scale        (sigma=25 means std 25/255)
    noisy  = clean + N(0, (sigma/255)^2)     ** NOT clipped **
    output = clamp(denoised, 0, 1)           (implicit in the official im2uint8)

Do not clip the noisy image before feeding the network. The official demo does
`y = im2double(im) + sigma/255*randn(...)` and passes y straight to the net;
clipping only happens when the result is written back as uint8. Clipping the
input costs a lot at high sigma -- measured on Set12 with the official
sigma=50 weights: 27.12 dB unclipped vs 26.52 dB clipped, while at sigma=15 the
difference is under 0.03 dB. That sigma-dependent error is exactly what you see
if you get this wrong.
"""

import torch


def add_awgn(x, sigma, generator=None, clip=False):
    """x: tensor in [0,1]. sigma: noise std on the 0-255 scale."""
    std = sigma / 255.0
    noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype) * std
    out = x + noise
    return out.clamp_(0.0, 1.0) if clip else out


def add_awgn_np(img, sigma, rng=None, clip=False):
    """numpy variant for test-time use. img: float32 HxW in [0,1]."""
    import numpy as np

    rng = rng or np.random.default_rng(0)
    std = sigma / 255.0
    out = img + rng.standard_normal(img.shape, dtype=np.float32) * std
    return np.clip(out, 0.0, 1.0) if clip else out
