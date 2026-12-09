# 环境适配记录（route A：官方环境，CPU 运行）

日期：2026-12-09
目标：在不动 `upstream/` 任何一行源码的前提下，让官方 Push-T 低维链路在本机跑起来。
本文件逐条记录**所有偏离官方环境的改动**，每条给出原因与可验证依据。

## 0. 当前选择

用户决定：先按 route A 走，即尽量使用官方固定版本环境，在 CPU 上运行以验证链路正确性；确认无误后再切换到 route B（换成支持 sm_120 的新版 PyTorch）。

## 1. WSL 与 Linux 发行版的获取方式

| 项 | 官方 | 本机实际 | 原因 |
|---|---|---|---|
| WSL 来源 | `wsl --install`（微软 CDN） | GitHub Releases 的 `wsl.3.0.5.0.x64.msi` | 微软 CDN 返回 HTTP 403 |
| WSL 校验 | 无 | Authenticode 签名 `Valid`，签署方 `CN=Microsoft Corporation`；SHA256 `2313efc5…1a525eaa` | 独立于哈希的来源验证 |
| 发行版 | `wsl --install -d Ubuntu-20.04` | `ubuntu-base-20.04.5-base-amd64.tar.gz` + `wsl --import` | 发行版下载同样走微软 CDN |
| 发行版校验 | 无 | 对照 Ubuntu 官方 `SHA256SUMS` 校验通过（`60e216b6…bfe5a426`） | 完整性验证 |

结果：`WSL 3.0.5.0`，内核 `6.18.58.1-1`，默认版本 2；发行版 `Ubuntu 20.04.5 LTS (Focal Fossa)`，与官方 README 提到的 Ubuntu 20.04 一致。

注意：`ubuntu-base` 是精简根文件系统，没有 `sudo`、无 systemd、初始无非 root 用户；当前以 root 操作。

## 2. 计算后端：CUDA → CPU

| 项 | 官方 | 本机 | 原因 |
|---|---|---|---|
| `cudatoolkit` | `11.6` | 不安装，改用 `cpuonly` | route A 明确在 CPU 上验证 |
| `pytorch` | `1.12.1`（CUDA 11.6 构建） | `1.12.1`（CPU 构建） | 版本号保持一致，仅换构建变体 |

为什么不装官方 CUDA 构建：本机 GPU 算力为 `sm_120`（Blackwell），而 CUDA 11.6 的 PyTorch 只带 sm_86 及以下内核，装上也无法执行 GPU 运算。CPU 路线上装 CUDA 运行时纯属浪费下载量。

## 3. 依赖子集：删除的包

官方 `conda_environment.yaml` 覆盖仓库所有任务（含 robomimic / robosuite / 真机）。本机只跑 Push-T 低维，因此删除下列包，**版本号一个未改**：

- `cudatoolkit=11.6`（见上）
- `pytorch3d=0.7.0`：全仓库仅 `model/common/rotation_transformer.py` 引用，而该模块只被 `env_runner/robomimic_*.py`、`dataset/robomimic_*.py` 导入；Push-T 低维路径不经过。
- `ray[default,tune]==2.2.0`：仅用于多进程/超参搜索与 `multi_run`，单次训练与评测不需要。
- `free-mujoco-py==2.1.6`、`robosuite`、`robomimic==0.2.0`、`pybullet-svl==3.1.6.4`、`dm-control==1.0.9`：robomimic/robosuite 生态专用，Push-T 用仓库自带的 `diffusion_policy/env/pusht/`。
- `pytorchvideo==0.1.5`、`r3m`：视觉表征与视频模型，低维关键点路线不用。
- `torchvision=0.13.1`：暂未安装。低维路径不 import；若后续出现导入错误再补，并在本文件追加记录。

保留的包（含 `av`、`imagecodecs`、`tensorboard`、`wandb`、`hydra-core`、`diffusers`、`gym`、`pymunk`、`shapely`、`py-opencv`、`scikit-image`、`scikit-video`）版本全部照抄官方，因为 Push-T 低维的 env、数据集、策略、日志会直接用到。

`pygame==2.1.2` 与 `imagecodecs==2022.9.26` 按官方写法放在 `pip:` 段安装，顺序也保持一致。

## 4. 包分发渠道：anaconda.org → 清华镜像

| 项 | 官方 | 本机 |
|---|---|---|
| conda 频道 | `pytorch`, `pytorch3d`, `nvidia`, `conda-forge`（anaconda.org） | 同名频道，映射到 `mirrors.tuna.tsinghua.edu.cn/anaconda/cloud` |
| pip 索引 | PyPI | `pypi.tuna.tsinghua.edu.cn` |

原因：实测本机带宽对境外源约 170–230 kB/s，对清华镜像 conda-forge 约 1.1–1.2 MB/s。频道名与包内容不变，只更换分发主机。

## 5. 工具链版本

| 项 | 官方 | 本机 |
|---|---|---|
| conda | 2022 年 Mambaforge | Miniforge3 + conda `26.9.4` |

新版 conda 会影响求解器与下载行为，但**不改变任何被安装包的版本号**。求解使用 `--solver=classic` 以贴近旧版行为。

## 5.1 求解器：classic → libmamba

首次用 `--solver=classic` 求解 conda-forge 全量 repodata 时进程被 SIGKILL（`real_exit=137`，即 128+9，内存不足）。改用 conda 26 的默认 libmamba 求解器后一次成功（`real_exit=0`）。求解器只影响「如何挑选版本」，不改动任何被安装包的版本号。

## 5.2 两处依赖修复（官方 yaml 未固定，属 2022 年可解析版本的回补）

| 问题 | 现象 | 处理 |
|---|---|---|
| `huggingface_hub` 未固定 | 装到新版后 `diffusers` 导入失败：`cannot import name 'cached_download'` | 固定到 `huggingface_hub==0.11.1`（`cached_download` 仍然存在的年代版本） |
| `libGL.so.1` 缺失 | `cv2` 导入失败：`libGL.so.1: cannot open shared object file` | 按官方 README 安装 `libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf` |

这两项都不是算法或项目代码的改动，只是把 2022 年隐式解析到的依赖版本显式钉住。

## 5.3 项目安装方式：PEP 660 editable → `.pth` 路径注入

`pip install -e .` 报成功，但 `import diffusion_policy` 失败。原因链条：

1. 仓库的 `diffusion_policy/` 目录**没有 `__init__.py`**（全仓库仅 7 个 `__init__.py`，都不在包根）。
2. `setup.py` 用 `find_packages()`，找不到任何包 ⇒ 生成的可编辑安装映射 `MAPPING = {}` 为空。
3. 2022 年的 `setup.py develop` 会写 `easy-install.pth` 把仓库根加进 `sys.path`，于是命名空间包可以正常导入；而现在的 setuptools 80.9.0 已移除 easy_install，`python setup.py develop` 也走新版路径，同样得到空映射。

处理：在环境 `site-packages` 下放 `diffusion_policy_project.pth`，内容为 `/root/pusht/upstream`。这与官方 2022 年 `easy-install.pth` 的行为等价，且完全不改动 upstream 源码。

## 5.4 执行副本与数据布局

- 工作区里的 `upstream/` 保持纯净（与 commit `5ba07ac` 逐字节一致），只作查阅与溯源用。
- 实际执行用 `/root/pusht/upstream`（WSL ext4 内的副本），避免 `/mnt/c` 的 9p 开销。
- 官方数据按官方布局放在 `<执行副本>/data/pusht/pusht_cchi_v7_replay.zarr`（软链到 `artifacts/`），因为配置里写的就是这个相对路径。

## 6. 尚未处理、后续需要单独确认的项

- `logging.mode`：官方配置为 `online`（wandb）。本机无 wandb 账号，需改为 `offline` 或 `disabled`，属运行期设置，不改算法。
- `training.device: cuda:0` → 需改为 `cpu`。这是 route A 的必然调整。
- `analysis` 与 `multi_run` 相关字段在 CPU 单跑下不使用。
- 官方数据 `pusht_cchi_v7_replay.zarr` 与官方 checkpoint 尚未下载。

## 记录原则

- 以上每条都可回溯：环境定义存于 `env/robodiff-pusht-cpu.yaml`，WSL 与发行版校验记录存于 `audit/`。
- 任何后续新增改动，一律追加到本文件，不修改 `upstream/` 内文件。