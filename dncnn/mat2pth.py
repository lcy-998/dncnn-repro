"""Convert the official MatConvNet ``.mat`` DnCNN weights to PyTorch.

Format facts (verified against the released files)
-------------------------------------------------
* The files are **MATLAB 7.3 / HDF5**, so ``scipy.io.loadmat`` refuses them;
  we read them with ``h5py``.
* ``net.layers`` is a (N, 1) object array of references; for DnCNN-S the
  released ``model/specifics/sigma=*.mat`` has **33 layers = 17 conv + 16 relu
  and no bnorm**. Batch norm was already folded into the convolutions when the
  files were exported, so no folding is needed here.
* Conv weights are stored as ``(Cout, Cin, 3, 3)`` -- already the PyTorch
  layout, no axis permutation required. Bias is ``(1, Cout)``.
* Older/other releases may still ship explicit ``bnorm`` layers; that path is
  supported too. For those, MatConvNet stores ``weights{1}=gamma``,
  ``weights{2}=beta``, ``weights{3}=(C,2)=[mean, sigma]`` where
  ``sigma = sqrt(var + eps)`` -- a **standard deviation, not a variance** --
  and evaluates ``y = gamma*(x-mean)/sigma + beta``. Folding therefore uses
  ``1/sigma`` directly and must not add eps again.

Usage:
    uv run python -m dncnn.mat2pth --in .cache/mat/sigma=25.mat --out weights/dncnn_25.pth
    uv run python -m dncnn.mat2pth --in .cache/mat/sigma=25.mat --dump
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from .model import DnCNN


def _str(ds):
    arr = np.asarray(ds[()] if isinstance(ds, h5py.Dataset) else ds)
    if arr.dtype.kind in "ui":
        return "".join(chr(c) for c in arr.ravel() if c > 0)
    if arr.dtype.kind == "S":
        return b"".join(arr.ravel()).decode()
    return str(arr)


def _item(f, ref):
    """Resolve an HDF5 object reference (or pass a plain value through)."""
    if isinstance(ref, h5py.Reference):
        return np.asarray(f[ref])
    return np.asarray(ref)


def _iter_layers(f):
    layers = np.asarray(f["net"]["layers"]).ravel()
    for ref in layers:
        g = f[ref]
        yield _str(g["type"]), g


def dump(path):
    with h5py.File(path, "r") as f:
        print("root keys:", list(f.keys()))
        layers = np.asarray(f["net"]["layers"]).ravel()
        print(f"layers: {len(layers)}")
        for i, (t, g) in enumerate(_iter_layers(f)):
            if t == "conv":
                w = _item(f, np.asarray(g["weights"]).ravel()[0])
                b = _item(f, np.asarray(g["weights"]).ravel()[1])
                print(f"  [{i:2d}] conv  w={w.shape} b={b.shape} bias=[{b.min():+.3f},{b.max():+.3f}]")
            elif t in ("bnorm", "bn"):
                ws = [_item(f, r) for r in np.asarray(g["weights"]).ravel()]
                mom = ws[2].reshape(-1, 2)
                print(f"  [{i:2d}] bnorm gamma={ws[0].shape} "
                      f"mean|max|={np.abs(mom[:,0]).max():.3f} "
                      f"sigma=[{mom[:,1].min():.3f},{mom[:,1].max():.3f}]")
            else:
                print(f"  [{i:2d}] {t}")


def convert(path, nb=None):
    convs, bns = [], []
    with h5py.File(path, "r") as f:
        for t, g in _iter_layers(f):
            if t == "conv":
                r = np.asarray(g["weights"]).ravel()
                w = _item(f, r[0]).astype(np.float32)   # (Cout, Cin, 3, 3)
                if w.ndim == 3:
                    # MATLAB drops trailing singleton dims, so the final
                    # 1-channel output layer arrives as (Cin, 3, 3).
                    w = w.reshape(1, *w.shape)
                b = _item(f, r[1]).astype(np.float32).ravel()
                convs.append((w, b))
            elif t in ("bnorm", "bn"):
                r = np.asarray(g["weights"]).ravel()
                gamma = _item(f, r[0]).astype(np.float64).ravel()
                beta = _item(f, r[1]).astype(np.float64).ravel()
                mom = _item(f, r[2]).astype(np.float64).reshape(gamma.size, 2)
                bns.append((gamma, beta, mom[:, 0], mom[:, 1]))

    if nb is None:
        nb = len(convs)
    print(f"parsed {len(convs)} conv, {len(bns)} bnorm (nb={nb})")
    if len(convs) != nb:
        raise SystemExit(f"expected {nb} conv layers, got {len(convs)}")
    if bns and len(bns) != nb - 2:
        raise SystemExit(f"unexpected bnorm count {len(bns)} for nb={nb}")

    model = DnCNN(nb=nb, nc=convs[0][0].shape[0], use_bn=False)
    sd = model.state_dict()

    def put(i, w, b):
        sd[f"model.{i}.weight"] = torch.from_numpy(np.ascontiguousarray(w, np.float32))
        sd[f"model.{i}.bias"] = torch.from_numpy(np.ascontiguousarray(b, np.float32))

    idx = 0
    for ci, (w, b) in enumerate(convs):
        if bns and 0 < ci < nb - 1:
            gamma, beta, mean, sigma = bns[ci - 1]
            w64, b64 = w.astype(np.float64), b.astype(np.float64)
            inv = 1.0 / sigma                      # sigma already contains eps
            w = (w64 * inv.reshape(-1, 1, 1, 1)).astype(np.float32)
            b = ((b64 - mean) * inv * gamma + beta).astype(np.float32)
        put(idx, w, b)
        idx += 2

    model.load_state_dict(sd)
    return model, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--nb", type=int, default=None,
                    help="17 for DnCNN-S, 20 for DnCNN-B (auto-detected by default)")
    args = ap.parse_args()

    if args.dump:
        dump(args.inp)
        return

    _, sd = convert(args.inp, nb=args.nb)
    out = Path(args.out or (Path(args.inp).stem.replace("=", "") + ".pth"))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, out)
    print(f"wrote {out}  ({sum(v.numel() for v in sd.values()):,} params)")


if __name__ == "__main__":
    main()
