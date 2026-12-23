#!/usr/bin/env bash
# One-shot reproduction pipeline. Run from the project root:
#   bash scripts/run_all.sh
#
# Steps that download data are skipped when the data is already present.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
CACHE=.cache

echo "==> [0/7] environment"
if [ ! -x "$PY" ]; then
  echo "creating venv with uv..."
  uv python pin 3.12
  uv sync
fi
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "==> [1/7] data"
if [ ! -d data/train400 ] || [ ! -d data/Set12 ]; then
  mkdir -p "$CACHE"
  if [ ! -d "$CACHE/DnCNN-ref/testsets" ]; then
    git clone --depth 1 --filter=blob:none --sparse \
      https://github.com/cszn/DnCNN.git "$CACHE/DnCNN-ref"
    git -C "$CACHE/DnCNN-ref" sparse-checkout set testsets
  fi
  if [ ! -d "$CACHE/BSR" ]; then
    curl -L -A "Mozilla/5.0" -o "$CACHE/BSR_bsds500.tgz" \
      "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"
    tar xzf "$CACHE/BSR_bsds500.tgz" -C "$CACHE"
  fi
  $PY -m dncnn.prepare_data --root .
fi

echo "==> [2/7] convert official MatConvNet weights"
if [ ! -f weights/dncnn_25.pth ]; then
  $PY -m dncnn.download_weights          # fetches .mat via the GitHub API
  for s in 15 25 50; do
    $PY -m dncnn.mat2pth --in "$CACHE/mat/sigma=$s.mat" --out "weights/dncnn_$s.pth"
  done
fi

echo "==> [3/7] track A: official weights vs the paper's numbers"
$PY -m dncnn.evaluate --ckpt-dir weights --sigmas 15 25 50 \
  --datasets Set12 BSD68 --noise-reps 3 --csv results/tables/trackA.csv

echo "==> [4/7] track C: BM3D baseline"
$PY -m dncnn.bm3d_eval --sigmas 15 25 50 --jobs 4 --csv results/tables/bm3d.csv

echo "==> [5/7] track B: train sigma=25 for 5 hours"
$PY -m dncnn.train --config configs/s25.yaml

echo "==> [6/7] evaluate our own model"
$PY -m dncnn.evaluate --ckpt weights/dncnn_s25.pth --sigmas 25 \
  --datasets Set12 BSD68 --noise-reps 3 --csv results/tables/ours.csv

echo "==> [7/7] figures and merged results table"
$PY -m dncnn.make_figures

echo "done. See results/tables/, results/curves/, results/visuals/ and results/logs/"
