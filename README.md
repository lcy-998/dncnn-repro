# DnCNN 复现（课程设计）

复现 Zhang et al., *Beyond a Gaussian Denoiser: Residual Learning of Deep CNN
for Image Denoising* (IEEE TIP 2017) 的灰度高斯去噪结果。

- 网络：17 层 64 通道 3×3 卷积 + BN + ReLU，**预测噪声残差**，`x̂ = y − R(y)`
- 训练：BSD500 灰度图随机 40×40 patch
- 评测：Set12 / BSD68，PSNR（`[0,1]` 尺度，`MAX=1`，全图不裁边）
- 硬件：NVIDIA MX250（2 GB 显存）+ PyTorch 2.9.1+cu126

---

## 0. 环境前置（换机器前必读）

以下环境在原作者机器上验证通过；在新机器或不同平台上复现前请先核对，否则
`uv sync` 可能直接失败。

- **包管理器**：需先安装 [uv](https://docs.astral.sh/uv/)。本仓库用 `uv.lock`
  锁定全部依赖版本，建议用 `uv sync` 而不是 `pip install`。
- **Python 版本**：**必须是 3.12**（`pyproject.toml` 为 `>=3.12,<3.13`，
  `uv.lock` 为 `==3.12.*`）。`uv python pin 3.12` 会让 uv 自动下载并安装
  3.12，无需系统预装。
- **平台与 CUDA**：`uv.lock` 锁定的 `torch==2.9.1+cu126` 与
  `torchvision==0.24.1+cu126` 来自 `download.pytorch.org/whl/cu126`，
  **仅提供 Linux（x86_64 / aarch64）与 Windows（x86_64）的 wheel，没有 macOS 包**，
  并附带 15 个 `nvidia-*` CUDA 运行库。之所以固定 cu126，是因为 MX250 是
  sm_61 的 Pascal 卡，必须用含 `sm_60` cubin 的 cu126 构建（见下方 GPU 注意）。
  - 若你有 NVIDIA GPU 且驱动支持 CUDA 12.6+，可直接按第 1 节 `uv sync`。
  - 若你在 **macOS、无 NVIDIA GPU，或想用 CPU / 新版 GPU**：不要直接沿用本仓库的
    `uv.lock`。改 `pyproject.toml` 中的 `[[tool.uv.index]]` 和 `[tool.uv.sources]`
    指向合适的 PyTorch 源（如 PyPI 的 CPU 版或 cu128），删除 `uv.lock` 后执行
    `uv lock && uv sync`。CPU 同样可跑评测与训练，但自校准迭代数会远低于 GPU，
    自训练部分（轨道 B）的数值不可与 README 中的表格直接比较；轨道 A（官方权重）
    不受影响。
- **首次安装体积与网络**：首次 `uv sync` 需联网从 PyPI 与 PyTorch 源下载
  torch + CUDA 运行库，合计约数 GB，请预留下载时间和磁盘空间。原作者机器上的
  本地 wheel 缓存不会随仓库提交，新 clone 无法命中。
- **数据下载需联网**：`scripts/run_all.sh` 会从 GitHub（`cszn/DnCNN`）、
  UC Berkeley（BSD500）拉取数据集与官方权重，全程需能访问这些站点。

## 1. 快速开始

```bash
# 0) 环境（首次需联网下载数 GB 依赖，详见第 0 节）
uv python pin 3.12
uv sync

# 1) 一键复现（数据 → 权重 → 评测 → 训练 → 出图）
bash scripts/run_all.sh
```

分步执行（下面第一步只是准备 `.cache/` 里的原始数据，与 `run_all.sh` 的
`[1/7]` 相同；`prepare_data` 本身不下载任何东西，必须先跑这一步）：

```bash
# 前置：下载 BSD500 与 cszn/DnCNN 的 testsets 到 .cache/
mkdir -p .cache
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/cszn/DnCNN.git .cache/DnCNN-ref
git -C .cache/DnCNN-ref sparse-checkout set testsets
curl -L -A "Mozilla/5.0" -o .cache/BSR_bsds500.tgz \
  "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"
tar xzf .cache/BSR_bsds500.tgz -C .cache

uv run python -m dncnn.prepare_data --root .                  # 建 Train400/Set12/BSD68
uv run python -m dncnn.download_weights                       # 下载官方 .mat 权重到 .cache/mat/
for s in 15 25 50; do                                         # 三个 σ 各自转成 PyTorch
  uv run python -m dncnn.mat2pth --in ".cache/mat/sigma=$s.mat" \
      --out "weights/dncnn_$s.pth"
done
uv run python -m dncnn.evaluate --ckpt-dir weights --sigmas 15 25 50 \
    --datasets Set12 BSD68 --noise-reps 3 --csv results/tables/trackA.csv
uv run python -m dncnn.bm3d_eval --sigmas 15 25 50 --jobs 4 --csv results/tables/bm3d.csv
uv run python -m dncnn.train --config configs/s25.yaml        # 5 小时预算
uv run python -m dncnn.evaluate --ckpt weights/dncnn_s25.pth --sigmas 25 \
    --datasets Set12 BSD68 --noise-reps 3 --csv results/tables/ours.csv
uv run python -m dncnn.make_figures                           # 表格 + 曲线 + 对比图
```

> `run_all.sh` 会在数据/权重已存在时跳过下载，因此优先推荐用一键脚本。
> 轨道 A 用的是 `--ckpt-dir weights`（按 σ 自动选 `dncnn_<σ>.pth`，需三个权重齐全）；
> 若只想用单一权重测所有 σ，改用 `--ckpt <path>`，但那样复现不出论文表。

> **GPU 注意**：`torch==2.9.1` 必须从 `cu126` 索引安装。PyPI 默认的是 cu128
> 构建，其 arch 从 `sm_70` 起，MX250（sm_61 的 Pascal 卡）会直接报
> `sm_61 is not compatible with the current PyTorch installation`。
> cu126 仍包含 `sm_60` 的 cubin，按 CUDA 次版本兼容规则可在 sm_61 上运行
> （本仓库已核对 `libtorch_cuda.so` 的 arch 列表含 `compute_60`）。
> pyproject 里已用 `[[tool.uv.index]]` + `[tool.uv.sources]` 固定这条路径。

---

## 2. 结果

### 轨道 A：官方权重，复现论文表（PSNR dB，全图、`[0,1]`、`MAX=1`）

| σ | 数据集 | 本实现 | 论文 | Δ |
|---:|---|---:|---:|---:|
| 15 | Set12 | **32.860** | 32.86 | +0.000 |
| 25 | Set12 | **30.438** | 30.43 | +0.008 |
| 50 | Set12 | **27.158** | 27.18 | −0.022 |
| 15 | BSD68 | **31.742** | 31.73 | +0.012 |
| 25 | BSD68 | **29.234** | 29.23 | +0.004 |
| 50 | BSD68 | **26.229** | 26.23 | −0.001 |

六个格子全部落在 **0.03 dB** 以内，可视为精确复现——这说明评测链路
（读图尺度、噪声合成、PSNR 口径、权重转换）都是对的。

### 轨道 B / C

自训练模型与 BM3D 的结果由 `results/tables/main.md` 汇总（仓库中已附带一份
参考结果；跑完 `scripts/run_all.sh` 的 `[7/7]` 会用本地实测数据覆盖它）。
训练曲线 `results/curves/training.png` 与视觉对比图 `results/visuals/compare.png`
由 `make_figures.py` 生成，**不随仓库提交**，需自行训练并运行出图步骤后才有。
注意 `results/tables/*.csv` 与 `main.md` 已入库，重跑脚本会覆盖它们，使工作区
出现改动；如需保留原结果请先另存。

> **踩坑记录（值得写进报告）**：最初我在送网络前对含噪图做了 `clip(0,1)`，
> 结果 Set12 σ=15 只差 0.03 dB、σ=25 差 0.08 dB，但 **σ=50 差了 0.61 dB**。
> 原因是噪声幅度随 σ 增大，被裁掉的比例迅速上升。官方代码是
> `y = im2double(im) + σ/255·randn(...)` 后**直接送网络**，只在最后写回
> uint8 时才截断。修正后三个 σ 全部命中。这个 σ 相关的误差模式本身
> 就是判断"是不是裁错了"的指纹。

---

## 3. 与论文的差异

| 项 | 论文 / 官方 | 本实现 | 说明 |
|---|---|---|---|
| 训练图 | 400 张（BSD500 全部） | **300 张**（train+val） | BSD68 是 BSD500 **test** 子集，且发布版是 256×256 裁片、无法按内容对齐，为**避免测试集泄漏**不纳入训练 |
| 训练量 | 10.24 M patch（50 epoch × 128×1600） | 见训练日志 | 受 5 小时预算限制，脚本按实测吞吐自校准步数 |
| 优化器 | SGD 1e-1 → 1e-4 | Adam 1e-3 + cosine | 少 epoch 下 Adam 收敛更快 |
| 损失 | MSE（残差空间） | 同 | 计算 `MSE(R(y), y−x)`，不是重建空间 |
| 覆盖噪声 | σ=15/25/50 各一个模型 | **只训 σ=25** | σ=15/50 用官方权重给出 |
| BN | 训练时有 | 训练时有，**保存时折叠进卷积** | 折叠后与官方权重同为 34 key，`evaluate.py` 无需区分 |

---

## 4. 代码结构

```
dncnn/
├── model.py            DnCNN（use_bn / use_residual 开关，供消融）
├── data.py             Train400 载入 + patch 采样（翻转/旋转增强）
├── noise.py            AWGN：y = clamp(x + N(0,(σ/255)²))
├── metrics.py          PSNR / SSIM（全图口径）
├── train.py            自校准 + CSV + ckpt/resume + OOM 自动降 batch
├── evaluate.py         批量评测并对照论文数值
├── bm3d_eval.py        BM3D 基线（多进程）
├── mat2pth.py          官方 MatConvNet .mat(HDF5) → PyTorch
├── download_weights.py 经 GitHub API 拉 .mat
├── prepare_data.py     BSD500 → Train400，复制测试集
└── make_figures.py     结果表 / 收敛曲线 / 视觉对比
```

### 训练产物（`weights/`）

| 文件 | 何时写 | 内容 | 用途 |
|---|---|---|---|
| `{name}_last.pth` | 每 `ckpt-every`（默认 500）步，覆盖同一文件 | 带 BN 的权重 + **优化器状态** + 步数 | `--resume` 续训 |
| `{name}_best.pth` | 验证 PSNR 创新高时 | BN 折叠后的权重 + 步数 + PSNR | 取最优，防后期退化 |
| `{name}.pth` | 训练结束 / Ctrl-C 时写一次 | BN 折叠后的权重（34 key） | 评测 |

BN 折叠由 `train.py::merge_bn` 完成：`W' = W·γ/√(var+eps)`、`b' = (b−μ)·γ/√(var+eps)+β`，
读的是 `running_mean/var`（推理期统计量）。实测折叠前后 PSNR 差 **0.000000 dB**、
单图输出最大绝对差 1.2e-7。`_last` 刻意保留 BN，因为续训必须恢复原结构，
优化器状态也绑在原参数上。

## 5. 复现要点

- **`.mat` 是 MATLAB 7.3 / HDF5**，`scipy.io.loadmat` 会报错，必须用 `h5py`。
- 仓库里 `model/specifics/sigma=*.mat` 是 **17 conv + 16 relu、无 bnorm**，
  即导出时 BN 已折进卷积，因此不需要再做 BN 折叠。
- 权重布局 `(Cout, Cin, 3, 3)` 与 PyTorch 一致；**最后一层**因 MATLAB 丢弃尾部
  单例维会变成 `(Cin, 3, 3)`，需补一维。
- 若遇到带 `bnorm` 的版本：`weights{3}` 的**第二列是 σ=sqrt(var+eps)，不是方差**，
  折叠用 `1/σ`，不能重复加 eps（否则图像发灰/发黑，PSNR 掉到 10 dB 级）。
- 推理务必 `model.eval()`；噪声实现间的 PSNR 抖动约 ±0.05 dB，评测默认取 3 次平均。
