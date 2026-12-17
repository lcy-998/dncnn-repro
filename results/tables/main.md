# Denoising results (PSNR dB)

Measured on the test images bundled in `data/`, with the same noise
generator and PSNR code for every method. `paper` = value reported by
Zhang et al. 2017.

| σ | method | Set12 | BSD68 | source |
|---|---|---|---|---|
| 15 | BM3D (paper) | 32.37 | 31.07 | paper |
| 15 | DnCNN-S (paper) | 32.86 | 31.73 | paper |
| 15 | BM3D (ours) | 32.39 | 31.15 | `bm3d.csv` |
| 15 | DnCNN-S (official weights) | 32.86 | 31.74 | `trackA.csv` |
| 25 | BM3D (paper) | 29.97 | 28.57 | paper |
| 25 | DnCNN-S (paper) | 30.43 | 29.23 | paper |
| 25 | BM3D (ours) | 29.98 | 28.63 | `bm3d.csv` |
| 25 | DnCNN-S (official weights) | 30.44 | 29.23 | `trackA.csv` |
| 25 | DnCNN-S (ours, trained) | 30.06 | 28.97 | `ours.csv` |
| 50 | BM3D (paper) | 26.72 | 25.62 | paper |
| 50 | DnCNN-S (paper) | 27.18 | 26.23 | paper |
| 50 | BM3D (ours) | 26.75 | 25.70 | `bm3d.csv` |
| 50 | DnCNN-S (official weights) | 27.16 | 26.23 | `trackA.csv` |
