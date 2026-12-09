# 路线 B：GPU 环境

日期：2026-12-09

## 为什么要换

| 事实 | 数值 |
|---|---|
| 本机 GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| compute capability | **12.0（Blackwell，sm_120）** |
| 驱动 | 617.42，CUDA UMD 13.4 |
| 官方固定 torch | 1.12.1+cu116，只编译到 **sm_86** |

sm_86 的内核无法在 sm_120 上执行。所以官方固定的 `pytorch==1.12.1` + `cudatoolkit=11.6` 这套 CUDA 环境在本机**根本无法用于训练**。

同时 CPU 路线在训练上非常慢。实测数据（`audit/wsl-train-timing.txt`，1 epoch 完整跑通）：

| 项目 | 实测 |
|---|---|
| 训练 42 次迭代 | **104 秒**（预热后稳态 1.75 s/迭代） |
| 验证 53 次迭代 | 33 秒 |
| 一次 rollout（56 回合） | 795 秒 |
| 单 epoch 摊薄合计 | 约 153 秒 |

5000 epoch 推算约 **7–9 天**（训练 6 天 + 验证 2 天 + rollout 约 22 小时）。

> 更正记录：此前曾把"单 epoch 超过 25 分钟未结束"写成结论，据此推算上百天。那是错的——日志经 `tail` 缓冲不可见，观察到的墙钟包含 rollout（13 分钟）与验证，不是单 epoch。真实单 epoch 为 104 秒。CPU 的问题量级是"慢一个到两个数量级"，不是"不可行"。

## 为什么可以保住 Python 3.9

`https://download.pytorch.org/whl/cu128/torch/` 索引实测含 cp39 轮子：

```
torch-2.7.1%2Bcu128-cp39-cp39-manylinux_2_28_x86_64.whl
torch-2.8.0%2Bcu128-cp39-cp39-manylinux_2_28_x86_64.whl
2.9.0 / 2.9.1 : 无 cp39
```

选 **2.7.1+cu128**（有 cp39 且是收录 sm_120 的较早版本）。这样除 torch 之外，官方固定的其余版本全部原样保留，版本漂移被压到最小。

## 环境是怎么建起来的（两次失败留痕）

目标：在保留现有 `robodiff`（CPU 参考环境）的同时，再建一个 `robodiff-gpu`，两者并存以便做同 checkpoint 的 CPU/GPU 对照评测。

**第一次：`conda create -n robodiff-gpu --clone robodiff`**

失败：
```
SpecNotFoundInPackageCache: Missing package cache records for:
  .../conda-forge/noarch::tzdata==2026e=...
  .../conda-forge/linux-64::zstd==1.5.7=...
  （共 19 个包）
```
`--clone` 需要包缓存里存在对应的提取记录，而这些记录缺失（环境由 libmamba 建立，缓存记账不完整）。

这次失败还暴露了一个脚本层问题：`_gpuinstall.sh` 没加 `set -e`，克隆失败后脚本继续执行，`PATH` 里没有 `robodiff-gpu` 就回落到 base 环境（**Python 3.14.10**），于是拿着 3.14 去装 `torch==2.7.1+cu128`，报「无匹配版本」退出。已确认 base 环境干净：`/opt/miniforge3/bin/python -c "import torch"` → `ModuleNotFoundError`，没有任何包被装进去。

**第二次：`conda create -n robodiff-gpu --file robodiff-explicit.txt`**

先 `conda list --explicit -n robodiff` 导出 398 条带 URL 的精确规格，仍然报同一个 `SpecNotFoundInPackageCache`（同样那 19 个包）。说明问题不在 `--clone`，而在 conda 对该缓存的记账。

**第三次：直接复制环境目录并修正前缀（成功）**

```
cp -a /opt/miniforge3/envs/robodiff /opt/miniforge3/envs/robodiff-gpu
# 把 bin/ 下 115 个带 #! 的文本脚本中旧前缀替换为新前缀
sed -i "s#/opt/miniforge3/envs/robodiff/#/opt/miniforge3/envs/robodiff-gpu/#g"
```

验证：

```
Python 3.9.15
prefix      = /opt/miniforge3/envs/robodiff-gpu
numpy 1.23.3 | zarr 2.12.0 | gym 0.21.0
diffusion_policy 可导入
旧环境 prefix 仍为 /opt/miniforge3/envs/robodiff（互不影响）
```

然后用新环境的 pip 装 `torch==2.7.1+cu128`。这个方法的代价是绕过 conda 的记账，之后不要用 `conda install/remove` 管理这个环境；只把它当作「用固定前缀的 python 解释器」使用，所有新增依赖走 pip。

## 唯一需要的代码层适配

torch 2.6 起，`torch.load` 的 `weights_only` 默认值由 `False` 改为 `True`。而官方 `eval.py` 第 31 行与 workspace 的断点续训都用 `torch.load(..., pickle_module=dill)` 加载**完整 checkpoint**（含 `cfg` 等非张量对象），默认值一变就直接失败。

处理方式：`tools/run_official.py`——把 `weights_only` 默认值改回 `False`，然后用 `runpy` 调用官方脚本。**upstream 源码一行未改**。

用法：

```
python tools/run_official.py eval.py --checkpoint X.ckpt --output_dir out --device cuda:0
python tools/run_official.py train.py --config-name=train_diffusion_unet_lowdim_workspace ...
```

对 torch 1.x 会自动跳过这个补丁，因此在 CPU 环境里同样可用。

## 保留下来的东西

官方固定的全部其余版本：`python=3.9`、`pip=22.2.2`、`numpy=1.23.3`、`numba==0.56.4`、`scipy==1.9.1`、`py-opencv=4.6.0`、`zarr=2.12.0`、`numcodecs=0.10.2`、`h5py=3.7.0`、`hydra-core=1.2.0`、`einops=0.4.1`、`gym=0.21.0`、`pymunk=6.2.1`、`shapely=1.8.4`、`diffusers=0.11.1`、`wandb=0.13.3`、`imagecodecs` 等，以及此前补的两项（`huggingface_hub==0.11.1`、apt 的系统库）。

## 已知风险

1. `numpy 1.23.3` 与 torch 2.7.1 的 ABI 差异。torch 2.x 轮子按 numpy 2 的 ABI 编译，但保留了对 numpy 1.x 的运行时兼容；需实测张量互转是否报警或失败。若不兼容，就得升 numpy，而 `numba 0.56.4` 要求 `numpy<1.24`，会连带被迫升级 numba —— 这会扩大漂移，需要单独记录。
2. `diffusers 0.11.1`（2022 年）在 torch 2.x 下的兼容性。
3. 训练结果的**数值不会与官方 checkpoint 逐位一致**，这是换后端的必然结果，不是缺陷。因此评测比较必须同后端：我们训练的模型在自己的后端上评，对照对象是 `EVAL-BASELINE.md` 记录的本机基线。
