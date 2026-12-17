"""Build Train400 from BSD500 and copy the official test sets into data/.

Train400 (used by the paper) = the 400 BSD500 images from
train (200) + val (100) + test (100), converted to grayscale and resized
to 180x180. BSD68 is a subset of the remaining 100 test images, so there is
no leakage as long as we do not resize/subsample differently.

Usage:
    uv run python -m dncnn.prepare_data --root .
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .data import IMG_EXTS, list_images


def build_train400(bsd_images_dir, out_dir, size=180, splits=("train", "val")):
    """Collect BSD500 images into a training folder.

    Default uses train+val only (300 images), NOT the paper's 400. Reason:
    BSD68 is a subset of the BSD500 *test* split, and the released BSD68
    images are 256x256 crops, so they cannot be matched against whole test
    images by content. Training on the test split would therefore leak part
    of the evaluation set, which matters far more for a course report than
    the 400 -> 300 difference (patches are sampled randomly, so the number
    of distinct images has little effect on PSNR).
    Pass --splits train val test to reproduce the 500-image variant.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = []
    for split in splits:
        d = Path(bsd_images_dir) / split
        src.extend(list_images(d))
    print(f"training images from splits {list(splits)}: {len(src)}")

    for p in src:
        with Image.open(p) as im:
            g = im.convert("L").resize((size, size), Image.BICUBIC)
            g.save(out_dir / f"{p.stem}.png")
    print(f"wrote {len(src)} images to {out_dir} ({size}x{size}, grayscale)")


def copy_testsets(src_testsets, out_root):
    out_root = Path(out_root)
    for name in ("Set12", "BSD68"):
        s, d = Path(src_testsets) / name, out_root / name
        if not s.is_dir():
            print(f"[warn] missing test set {s}")
            continue
        d.mkdir(parents=True, exist_ok=True)
        files = [p for p in s.iterdir() if p.suffix.lower() in IMG_EXTS]
        for p in files:
            shutil.copy2(p, d / p.name)
        print(f"{name}: {len(files)} images -> {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project root (data/ lives here)")
    ap.add_argument("--cache", default=".cache", help="download/extract cache dir")
    ap.add_argument("--size", type=int, default=180)
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    help="BSD500 splits to use for training (default: train val)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cache = root / args.cache
    bsd = cache / "BSR" / "BSDS500" / "data" / "images"
    if not bsd.is_dir():
        raise SystemExit(
            f"BSD500 not found at {bsd}.\n"
            "Download and extract it first:\n"
            '  curl -L -A "Mozilla/5.0" -o .cache/BSR_bsds500.tgz \\\n'
            '    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"\n'
            '  tar xzf .cache/BSR_bsds500.tgz -C .cache'
        )

    build_train400(bsd, root / "data" / "train400", size=args.size, splits=tuple(args.splits))
    copy_testsets(cache / "DnCNN-ref" / "testsets", root / "data")


if __name__ == "__main__":
    main()
