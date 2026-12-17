"""Figures and the final results table.

    uv run python -m dncnn.make_figures --sigma 25

Produces:
    results/curves/training.png      loss + Set12 PSNR vs iteration
    results/visuals/compare_XX.png   clean / noisy / denoised / residual crop
    results/tables/main.md           merged comparison table
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import load_images  # noqa: E402
from .metrics import psnr  # noqa: E402
from .model import DnCNN  # noqa: E402
from .noise import add_awgn_np


def load_model(ckpt, nb=17):
    m = DnCNN(nb=nb, use_bn=False)
    obj = torch.load(ckpt, map_location="cpu", weights_only=True)
    m.load_state_dict(obj["model"] if isinstance(obj, dict) and "model" in obj else obj)
    m.eval()
    return m


def plot_training(log_csv, out_png):
    rows = list(csv.DictReader(open(log_csv)))
    if not rows:
        print(f"[skip] {log_csv} empty")
        return
    it = [int(r["iter"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    ps = [float(r["set12_psnr"]) for r in rows if r["set12_psnr"]]

    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("training loss (MSE on residual)", color="tab:blue")
    ax1.semilogy(it, loss, color="tab:blue", lw=1.4)
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ps_it = [i for i, r in zip(it, rows) if r["set12_psnr"]]
    if ps:
        ax2.plot(ps_it, ps, color="tab:red", lw=1.8, marker="o", ms=3)
        ax2.axhline(30.43, color="gray", ls="--", lw=1)
        ax2.text(ps_it[0], 30.45, "paper 30.43 dB", color="gray", fontsize=8)
        ax2.set_ylabel("Set12 PSNR (dB), σ=25", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")
    ax1.set_title("DnCNN-S training")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def compare_figure(model, img_path, sigma, out_png, crop=None, seed=0):
    imgs, paths = load_images(img_path.parent)
    idx = [i for i, p in enumerate(paths) if p.stem == img_path.stem][0]
    clean = imgs[idx]

    rng = np.random.default_rng(seed)
    noisy = add_awgn_np(clean, sigma, rng)
    with torch.no_grad():
        out = model(torch.from_numpy(noisy)[None, None]).clamp(0, 1)[0, 0].numpy()
    residual = noisy - clean

    if crop is None:
        h, w = clean.shape
        y0, x0 = int(h * 0.25), int(w * 0.25)
        crop = (y0, min(y0 + 160, h), x0, min(x0 + 160, w))
    y0, y1, x0, x1 = crop
    sl = (slice(y0, y1), slice(x0, x1))

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    panels = [
        (clean, f"clean", "gray", None),
        (noisy, f"noisy  {psnr(noisy, clean):.2f} dB", "gray", (0, 1)),
        (out, f"denoised  {psnr(out, clean):.2f} dB", "gray", (0, 1)),
        (residual, "residual (predicted noise)", "magma", None),
    ]
    for ax, (img, title, cmap, vlim) in zip(axes, panels):
        im = ax.imshow(img[sl], cmap=cmap, vmin=None if vlim is None else vlim[0],
                       vmax=None if vlim is None else vlim[1])
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        if cmap == "magma":
            fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{img_path.stem}  σ={sigma}", fontsize=10)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


PAPER = {
    ("BM3D", 15): {"Set12": 32.37, "BSD68": 31.07},
    ("BM3D", 25): {"Set12": 29.97, "BSD68": 28.57},
    ("BM3D", 50): {"Set12": 26.72, "BSD68": 25.62},
    ("DnCNN-S", 15): {"Set12": 32.86, "BSD68": 31.73},
    ("DnCNN-S", 25): {"Set12": 30.43, "BSD68": 29.23},
    ("DnCNN-S", 50): {"Set12": 27.18, "BSD68": 26.23},
}


def read_results(tables_dir, filename):
    """Return {(sigma, dataset): psnr} from an evaluate/bm3d CSV."""
    p = Path(tables_dir) / filename
    if not p.exists():
        return {}
    out = {}
    for r in csv.DictReader(open(p)):
        out[(int(float(r["sigma"])), r["dataset"])] = float(r["psnr"])
    return out


def merge_table(tables_dir, out_md):
    tables_dir = Path(tables_dir)
    ours_a = read_results(tables_dir, "trackA.csv")
    ours_b = read_results(tables_dir, "ours.csv")
    ours_c = read_results(tables_dir, "bm3d.csv")
    if not (ours_a or ours_b or ours_c):
        print("no result csvs yet")
        return

    lines = [
        "# Denoising results (PSNR dB)",
        "",
        "Measured on the test images bundled in `data/`, with the same noise",
        "generator and PSNR code for every method. `paper` = value reported by",
        "Zhang et al. 2017.",
        "",
        "| σ | method | Set12 | BSD68 | source |",
        "|---|---|---|---|---|",
    ]

    def fmt(d, sigma, ds):
        v = d.get((sigma, ds))
        return f"{v:.2f}" if v is not None else "—"

    for sigma in (15, 25, 50):
        for name in ("BM3D", "DnCNN-S"):
            pv = PAPER[(name, sigma)]
            lines.append(
                f"| {sigma} | {name} (paper) | {pv['Set12']:.2f} | {pv['BSD68']:.2f} | paper |"
            )
        if ours_c:
            lines.append(
                f"| {sigma} | BM3D (ours) | {fmt(ours_c, sigma, 'Set12')} | "
                f"{fmt(ours_c, sigma, 'BSD68')} | `bm3d.csv` |"
            )
        lines.append(
            f"| {sigma} | DnCNN-S (official weights) | {fmt(ours_a, sigma, 'Set12')} | "
            f"{fmt(ours_a, sigma, 'BSD68')} | `trackA.csv` |"
        )
        if ours_b.get((sigma, "Set12")):
            lines.append(
                f"| {sigma} | DnCNN-S (ours, trained) | {fmt(ours_b, sigma, 'Set12')} | "
                f"{fmt(ours_b, sigma, 'BSD68')} | `ours.csv` |"
            )

    Path(out_md).write_text("\n".join(lines) + "\n")
    print(f"wrote {out_md}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="weights/dncnn_25.pth")
    ap.add_argument("--sigma", type=float, default=25)
    ap.add_argument("--img", default="data/Set12/05.png")
    ap.add_argument("--log", default="results/logs/dncnn_s25.csv")
    ap.add_argument("--out-vis", default="results/visuals/compare.png")
    ap.add_argument("--out-curve", default="results/curves/training.png")
    ap.add_argument("--tables", default="results/tables")
    args = ap.parse_args()

    if Path(args.log).exists():
        plot_training(args.log, args.out_curve)

    model = load_model(args.ckpt)
    p = Path(args.img)
    if p.exists():
        compare_figure(model, p, args.sigma, args.out_vis)

    merge_table(args.tables, Path(args.tables) / "main.md")


if __name__ == "__main__":
    main()
