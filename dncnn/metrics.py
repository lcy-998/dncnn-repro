"""PSNR / SSIM, computed the way the DnCNN paper does.

PSNR: 10*log10(MAX^2 / MSE) with MAX = 1.0 (images in [0,1]), averaged over
images (mean of per-image PSNR, not PSNR of the mean) -- this is what the
paper's tables report.

No border cropping: the official code uses zero padding of 1 per layer, same
as PyTorch's ``padding=1``, so the output has the same size as the input and
the full image is evaluated (KAIR uses border=0 for DnCNN).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F


def psnr(x, y, max_val=1.0):
    """x, y: tensors/arrays in [0, max_val]. Returns dB (float)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().float()
        y = y.detach().float()
        mse = torch.mean((x - y) ** 2).item()
    else:
        mse = float(np.mean((np.asarray(x, np.float64) - np.asarray(y, np.float64)) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((max_val**2) / mse)


def _gaussian_window(size=11, sigma=1.5, device="cpu", dtype=torch.float32):
    coords = torch.arange(size, dtype=dtype, device=device) - (size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return g[:, None] @ g[None, :]


def ssim(x, y, max_val=1.0, size=11, sigma=1.5):
    """Structural similarity for grayscale, x/y: (1,1,H,W) or (H,W) tensors.

    Standard Wang et al. formulation with an 11x11 Gaussian window (sigma=1.5),
    K1=0.01, K2=0.03 -- the same settings `skimage.metrics.structural_similarity`
    uses, so numbers are comparable with most papers.
    """
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    if not isinstance(y, torch.Tensor):
        y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    x = x.detach().float()
    y = y.detach().float()
    if x.dim() == 2:
        x = x[None, None]
        y = y[None, None]
    if x.dim() == 3:
        x = x[None]
        y = y[None]

    device, dtype = x.device, x.dtype
    win = _gaussian_window(size, sigma, device, dtype)[None, None]
    pad = size // 2

    mu_x = F.conv2d(x, win, padding=pad)
    mu_y = F.conv2d(y, win, padding=pad)
    mu_x2, mu_y2, mu_xy = mu_x**2, mu_y**2, mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, win, padding=pad) - mu_x2
    sigma_y2 = F.conv2d(y * y, win, padding=pad) - mu_y2
    sigma_xy = F.conv2d(x * y, win, padding=pad) - mu_xy

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return ssim_map.mean().item()
