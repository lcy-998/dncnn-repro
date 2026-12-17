"""Evaluate a DnCNN model on Set12 / BSD68 and print the paper-style table.

Usage:
    uv run python -m dncnn.evaluate --ckpt weights/dncnn_25.pth --sigmas 25
    uv run python -m dncnn.evaluate --ckpt weights/dncnn_25.pth --sigmas 15 25 50 \
        --datasets Set12 BSD68 --csv results/tables/trackA.csv

Reference numbers (DnCNN-S, paper Table 3.2/3.3):
    Set12 : 15 -> 32.86 | 25 -> 30.43 | 50 -> 27.18
    BSD68 : 15 -> 31.73 | 25 -> 29.23 | 50 -> 26.23
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch

from .data import load_images
from .metrics import psnr, ssim
from .model import DnCNN
from .noise import add_awgn_np

PAPER = {
    ("Set12", 15): 32.86, ("Set12", 25): 30.43, ("Set12", 50): 27.18,
    ("BSD68", 15): 31.73, ("BSD68", 25): 29.23, ("BSD68", 50): 26.23,
}


def load_weights(model, path):
    """Load either a KAIR .pth (BN merged, keys model.*) or our own checkpoint."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        obj = obj["model"]
    elif isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]

    missing, unexpected = model.load_state_dict(obj, strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"state_dict mismatch for {path}\n  missing={missing}\n  unexpected={unexpected}"
        )
    model.eval()
    return model


def denoise(model, noisy, device):
    x = torch.from_numpy(noisy)[None, None].to(device)
    with torch.no_grad():
        out = model(x)
    return out.clamp(0, 1)[0, 0].float().cpu().numpy()


def eval_dataset(model, data_dir, sigma, device, noise_reps=1):
    """Average PSNR/SSIM over images, using ``noise_reps`` noise realizations.

    A single noise realization carries roughly +-0.05 dB of fluctuation, so
    reporting the mean over a few realizations is more stable than one draw
    (the paper's numbers are single-realization with a fixed MATLAB seed).
    """
    images, paths = load_images(data_dir)
    per_rep = []
    for rep in range(noise_reps):
        psnrs, ssims = [], []
        for clean, p in zip(images, paths):
            rng = np.random.default_rng(abs(hash((p.stem, sigma, rep))) % (2**32))
            noisy = add_awgn_np(clean, sigma, rng)
            out = denoise(model, noisy, device)
            psnrs.append(psnr(out, clean))
            ssims.append(ssim(out, clean))
        per_rep.append((float(np.mean(psnrs)), float(np.mean(ssims))))
    ps = float(np.mean([r[0] for r in per_rep]))
    ss = float(np.mean([r[1] for r in per_rep]))
    sd = float(np.std([r[0] for r in per_rep]))
    return ps, ss, len(images), sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="single checkpoint for all sigmas")
    ap.add_argument("--ckpt-dir", default=None,
                    help="use <dir>/dncnn_<sigma>.pth per sigma (sigma-specific models)")
    ap.add_argument("--sigmas", type=int, nargs="+", default=[25])
    ap.add_argument("--datasets", nargs="+", default=["Set12", "BSD68"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--nb", type=int, default=17)
    ap.add_argument("--nc", type=int, default=64)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--noise-reps", type=int, default=3,
                    help="noise realizations to average (reduces +-0.05 dB jitter)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if not args.ckpt and not args.ckpt_dir:
        raise SystemExit("pass --ckpt or --ckpt-dir")

    def model_for(sigma):
        ck = args.ckpt or str(Path(args.ckpt_dir) / f"dncnn_{int(sigma)}.pth")
        m = DnCNN(nb=args.nb, nc=args.nc, use_bn=False).to(device)
        load_weights(m, ck)
        return m, ck

    rows = []
    print(f"device={device}  noise_reps={args.noise_reps}")
    print(f"{'dataset':<8}{'sigma':>6}{'PSNR':>9}{'SSIM':>9}{'paper':>9}{'delta':>8}{'std':>7}")
    for ds, sigma in itertools.product(args.datasets, args.sigmas):
        d = Path(args.data_root) / ds
        if not d.is_dir():
            print(f"[skip] {d} not found")
            continue
        model, ck = model_for(sigma)
        p, s, n, sd = eval_dataset(model, d, sigma, device, args.noise_reps)
        ref = PAPER.get((ds, sigma))
        delta = f"{p - ref:+.3f}" if ref else "   -  "
        print(f"{ds:<8}{sigma:>6}{p:>9.3f}{s:>9.4f}{(f'{ref:.2f}' if ref else '-'):>9}{delta:>8}{sd:>7.3f}")
        rows.append(
            {
                "dataset": ds, "sigma": sigma, "psnr": round(p, 4),
                "ssim": round(s, 4), "paper_psnr": ref, "n_images": n,
                "ckpt": Path(ck).name,
            }
        )

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
