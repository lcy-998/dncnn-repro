"""BM3D baseline on Set12 / BSD68 (CPU, multiprocessing).

BM3D is the classical reference the paper beats by ~0.3-0.6 dB. Running it
ourselves (instead of copying the paper's numbers) keeps the comparison
honest: same images, same noise, same PSNR code.

Paper (Table 3.2/3.3):
    BSD68 : 15 -> 31.07 | 25 -> 28.57 | 50 -> 25.62
    Set12 : 15 -> 32.37 | 25 -> 29.97 | 50 -> 26.72

Usage:
    uv run python -m dncnn.bm3d_eval --sigmas 15 25 50 --jobs 4
"""

import argparse
import csv
import itertools
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .data import load_images
from .metrics import psnr
from .noise import add_awgn_np

PAPER = {
    ("Set12", 15): 32.37, ("Set12", 25): 29.97, ("Set12", 50): 26.72,
    ("BSD68", 15): 31.07, ("BSD68", 25): 28.57, ("BSD68", 50): 25.62,
}


def _worker(job):
    clean, sigma, seed = job
    import bm3d  # imported in the child so forking stays cheap

    rng = np.random.default_rng(seed)
    noisy = add_awgn_np(clean, sigma, rng)
    # bm3d expects sigma on the [0,1] scale
    out = bm3d.bm3d(noisy.astype(np.float64), sigma_psd=sigma / 255.0,
                    stage_arg=bm3d.BM3DStages.ALL_STAGES)
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    return psnr(out, clean)


def run(dataset, data_dir, sigma, jobs=4):
    images, _ = load_images(data_dir)
    payload = [(im, sigma, 700 + i) for i, im in enumerate(images)]
    with mp.Pool(jobs) as pool:
        vals = pool.map(_worker, payload, chunksize=1)
    return float(np.mean(vals)), len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", type=int, nargs="+", default=[15, 25, 50])
    ap.add_argument("--datasets", nargs="+", default=["Set12", "BSD68"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    rows = []
    print(f"{'dataset':<8}{'sigma':>6}{'PSNR':>9}{'paper':>9}{'delta':>8}")
    for ds, sigma in itertools.product(args.datasets, args.sigmas):
        d = Path(args.data_root) / ds
        if not d.is_dir():
            print(f"[skip] {d}")
            continue
        p, n = run(ds, d, sigma, args.jobs)
        ref = PAPER.get((ds, sigma))
        delta = f"{p - ref:+.3f}" if ref else "   -  "
        print(f"{ds:<8}{sigma:>6}{p:>9.3f}{(f'{ref:.2f}' if ref else '-'):>9}{delta:>8}", flush=True)
        rows.append({"dataset": ds, "sigma": sigma, "psnr": round(p, 4),
                     "paper_psnr": ref, "n_images": n, "method": "BM3D"})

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
