"""Train DnCNN-S on BSD500 with a wall-clock budget (default 5 hours).

Modes
-----
calibrate : measure s/iter and project how many iterations fit in the budget.
train     : self-calibrates, then trains, logging CSV + checkpoints + periodic
            Set12 PSNR (so the convergence curve comes for free).

Options can come from a YAML file (``--config configs/s25.yaml``) or the
command line; the command line wins.

Design notes
------------
* Loss is MSE between the *predicted residual* and (noisy - clean) -- the
  quantity the paper optimises. ``(x_hat - x)`` is mathematically identical
  but this form matches the reference implementation.
* AMP is deliberately off: GP108 (MX250) runs FP16 at 1/64 of FP32, so mixed
  precision is slower there, not faster.
* Batch starts at 128 (the paper's value). 2 GB of VRAM may not hold it; on
  CUDA OOM we halve the batch and continue instead of crashing.
* No DataLoader: patches are sampled from in-RAM images by numpy slicing,
  which is cheaper than shipping 1 MB batches through worker processes.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from .data import PatchSampler, load_images
from .metrics import psnr
from .model import DnCNN, count_params, init_weights
from .noise import add_awgn_np


def build_parser():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Train DnCNN-S for Gaussian denoising.",
    )
    ap.add_argument("--config", default=None, help="YAML file with option values")
    ap.add_argument("--train-dir", default="data/train400")
    ap.add_argument("--test-dir", default="data/Set12")
    ap.add_argument("--out-dir", default="weights")
    ap.add_argument("--log-dir", default="results/logs")
    ap.add_argument("--nb", type=int, default=17)
    ap.add_argument("--nc", type=int, default=64)
    ap.add_argument("--patch", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--sigma", type=float, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--iters", type=int, default=0, help="total iters; 0 = derive from budget")
    ap.add_argument("--budget-hours", type=float, default=5.0)
    ap.add_argument("--calibrate", action="store_true", help="measure throughput and exit")
    ap.add_argument("--calib-iters", type=int, default=60)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-bn", action="store_true", help="ablation: no batch norm")
    ap.add_argument("--no-residual", action="store_true", help="ablation: predict x, not noise")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def parse_args():
    """YAML provides defaults; explicit CLI flags still win."""
    p = build_parser()
    first = p.parse_args()
    if first.config:
        cfg = yaml.safe_load(Path(first.config).read_text()) or {}
        p.set_defaults(**{k.replace("-", "_"): v for k, v in cfg.items()})
        args = p.parse_args()
    else:
        args = first
    return args


def pick_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cosine_lr(step, total, base_lr, min_lr):
    if step >= total:
        return min_lr
    t = step / total
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t))


def merge_bn(model):
    """Fold every Conv+BN pair into a single conv and return a BN-free model.

    Why: the released DnCNN weights have BN already folded, and ``evaluate.py``
    builds ``DnCNN(use_bn=False)``. Saving a BN-free state_dict keeps one single
    weight format across official and self-trained models.

    A conv followed by BN computes, in eval mode,

        y = gamma * (W*x + b - mean) / sqrt(var + eps) + beta

    which is just ``W'*x + b'`` with

        scale = gamma / sqrt(var + eps)
        W'    = W * scale            (per output channel)
        b'    = (b - mean) * scale + beta

    The fold reads running_mean / running_var, i.e. the inference-time statistics,
    so the result is exact only in eval mode -- which is what we save for.
    Index numbering differs between the two variants (with BN the convs sit at
    2, 5, 8, ...; without BN at 2, 4, 6, ...), so weights are copied by position
    instead of by key name.
    """
    convs = [m for m in model.model if isinstance(m, nn.Conv2d)]
    nb, nc = len(convs), convs[0].out_channels

    folded = DnCNN(nb=nb, nc=nc, use_bn=False, use_residual=model.use_residual)
    bn_after = {}
    last_conv = None
    for m in model.model:
        if isinstance(m, nn.Conv2d):
            last_conv = m
        elif isinstance(m, nn.BatchNorm2d):
            bn_after[id(last_conv)] = m

    with torch.no_grad():
        for src, dst in zip(convs, [m for m in folded.model if isinstance(m, nn.Conv2d)]):
            w, b = src.weight.data, src.bias.data
            bn = bn_after.get(id(src))
            if bn is None:
                dst.weight.copy_(w)
                dst.bias.copy_(b)
                continue
            scale = bn.weight.data / torch.sqrt(bn.running_var.data + bn.eps)
            dst.weight.copy_(w * scale.view(-1, 1, 1, 1))
            dst.bias.copy_((b - bn.running_mean.data) * scale + bn.bias.data)

    folded.eval()
    return folded


@torch.no_grad()
def eval_set12(model, images, sigma, device):
    model.eval()
    vals = []
    for i, clean in enumerate(images):
        rng = np.random.default_rng(1000 + i)
        noisy = add_awgn_np(clean, sigma, rng)
        x = torch.from_numpy(noisy)[None, None].to(device)
        out = model(x).clamp(0, 1)[0, 0].cpu().numpy()
        vals.append(psnr(out, clean))
    model.train()
    return float(np.mean(vals))


def make_batch(sampler, batch_size, sigma, device):
    clean = torch.from_numpy(sampler.sample_batch(batch_size))[:, None].to(device)
    # no clipping of the noisy input: the official code feeds y = x + n
    # unclipped, and clipping it costs up to 0.6 dB at sigma=50
    noisy = clean + torch.randn_like(clean) * (sigma / 255.0)
    return noisy, clean, noisy - clean  # input, target clean, target residual


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    name = args.name or f"dncnn_s{int(args.sigma)}"
    out_dir, log_dir = Path(args.out_dir), Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_images, _ = load_images(args.train_dir)
    test_images, _ = load_images(args.test_dir)
    sampler = PatchSampler(train_images, patch_size=args.patch, seed=args.seed)

    model = DnCNN(
        nb=args.nb, nc=args.nc,
        use_bn=not args.no_bn, use_residual=not args.no_residual,
    ).to(device)
    init_weights(model)
    print(f"device={device}  params={count_params(model):,}  "
          f"train_imgs={len(train_images)}  sigma={args.sigma}")
    if device.type == "cuda":
        gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"gpu={torch.cuda.get_device_name(0)}  vram={gb:.2f} GiB")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    def one_step(batch_size):
        noisy, _, residual = make_batch(sampler, batch_size, args.sigma, device)
        pred = model.model(noisy)  # residual branch only
        loss = criterion(pred, residual)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.item()

    # ------------------------------------------------------------- calibrate
    if args.calibrate:
        for _ in range(10):
            one_step(args.batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(args.calib_iters):
            one_step(args.batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        spi = (time.time() - t0) / args.calib_iters
        iters = int(args.budget_hours * 3600 / spi)
        print(
            f"\nbatch={args.batch} patch={args.patch}\n"
            f"  {spi*1000:.1f} ms/iter  ({spi/args.batch*1000:.2f} ms/sample)\n"
            f"  budget {args.budget_hours}h -> {iters:,} iters "
            f"= {iters*args.batch/1e6:.2f}M patches"
        )
        return

    total_iters = args.iters
    if total_iters <= 0:
        # Self-calibrate. MX250 thermally throttles, so a theoretical estimate
        # would be off by 20-40%; measure instead.
        for _ in range(8):
            one_step(args.batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            one_step(args.batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        spi = (time.time() - t0) / 20
        total_iters = max(200, int(args.budget_hours * 3600 / spi))
        print(f"calibrated {spi*1000:.0f} ms/iter -> {total_iters:,} iters "
              f"= {total_iters*args.batch/1e6:.2f}M patches for {args.budget_hours}h")

    start_iter = 0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_iter = ck.get("iter", 0)
        print(f"resumed from {args.resume} @ iter {start_iter}")

    log_path = log_dir / f"{name}.csv"
    fresh = start_iter == 0
    log_f = log_path.open("w" if fresh else "a", newline="")
    writer = csv.writer(log_f)
    if fresh:
        writer.writerow(["iter", "loss", "lr", "set12_psnr", "elapsed_s"])

    t_start = time.time()
    model.train()
    batch = args.batch
    it = start_iter
    best_psnr = float("-inf")
    try:
        while it < total_iters:
            it += 1
            lr = cosine_lr(it, total_iters, args.lr, args.min_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            try:
                loss = one_step(batch)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or batch <= 8:
                    raise
                batch //= 2
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"[oom] batch -> {batch}")
                continue

            if it % 50 == 0:
                print(f"iter {it:>6}/{total_iters}  loss {loss:.6f}  lr {lr:.2e}  "
                      f"{(time.time()-t_start)/60:.1f}min", flush=True)

            if it % args.eval_every == 0:
                p = eval_set12(model, test_images, args.sigma, device)
                writer.writerow([it, f"{loss:.6f}", f"{lr:.3e}", f"{p:.4f}",
                                 f"{time.time()-t_start:.1f}"])
                log_f.flush()
                print(f"  -> Set12 PSNR {p:.3f} dB  (paper 30.43 @ sigma=25)", flush=True)
                if p > best_psnr:
                    best_psnr = p
                    torch.save({"model": merge_bn(model).state_dict(), "iter": it,
                                "args": vars(args), "set12_psnr": p},
                               out_dir / f"{name}_best.pth")

            if it % args.ckpt_every == 0:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "iter": it, "args": vars(args)},
                           out_dir / f"{name}_last.pth")
    except KeyboardInterrupt:
        print("\ninterrupted, saving...")

    # final weights are BN-merged: same 34-key layout as the official .pth, so
    # evaluate.py (which builds use_bn=False) can load them without any flag.
    final = merge_bn(model)
    torch.save({"model": final.state_dict(), "iter": it, "args": vars(args)},
               out_dir / f"{name}.pth")
    log_f.close()
    print(f"saved {out_dir / f'{name}.pth'}  (iter {it}, BN merged, "
          f"{len(final.state_dict())} keys)")
    if best_psnr > float("-inf"):
        print(f"best Set12 PSNR {best_psnr:.3f} dB -> {out_dir / f'{name}_best.pth'}")


if __name__ == "__main__":
    main()
