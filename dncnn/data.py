"""Dataset helpers: Train400 loading, patch sampling, test-set loading.

Design note: Train400 is only ~400 images of 180x180 (~52 MB as float32),
so we keep every image in RAM and sample patches by direct numpy slicing.
That avoids a DataLoader with worker processes entirely -- for a batch of
128 40x40 patches the copy is under 1 MB, so it is never the bottleneck.
"""

from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def load_gray(path):
    """Read an image as grayscale float32 in [0,1].

    PIL's 'L' conversion uses the ITU-R 601-2 luma weights
    (0.299/0.587/0.114), the same as MATLAB's rgb2gray, so BSD400 -> Train400
    matches the paper's preprocessing.
    """
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


def list_images(directory):
    d = Path(directory)
    if not d.is_dir():
        raise FileNotFoundError(f"image directory not found: {d}")
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)


def load_images(directory):
    paths = list_images(directory)
    return [load_gray(p) for p in paths], paths


class PatchSampler:
    """Random patch sampler with flip / 90-degree-rotation augmentation."""

    def __init__(self, images, patch_size=40, seed=0):
        self.images = images
        self.patch = patch_size
        self.rng = np.random.default_rng(seed)
        if not images:
            raise ValueError("empty image list")
        h, w = images[0].shape[:2]
        if min(h, w) < patch_size:
            raise ValueError(f"image {h}x{w} smaller than patch {patch_size}")

    def sample_batch(self, batch_size):
        """Return float32 array (B, patch, patch) of clean patches."""
        B, P = batch_size, self.patch
        out = np.empty((B, P, P), dtype=np.float32)
        n = len(self.images)
        for i in range(B):
            img = self.images[self.rng.integers(n)]
            h, w = img.shape
            y0 = self.rng.integers(0, h - P + 1)
            x0 = self.rng.integers(0, w - P + 1)
            p = img[y0 : y0 + P, x0 : x0 + P]
            if self.rng.random() < 0.5:
                p = p[:, ::-1]
            if self.rng.random() < 0.5:
                p = p[::-1, :]
            k = self.rng.integers(4)
            if k:
                p = np.rot90(p, k)
            out[i] = p
        return out
