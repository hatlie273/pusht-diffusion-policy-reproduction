# 前置准备核对（训练前）

对照 `upstream/README.md`（第 67–137 行安装与复现说明）与 `upstream/conda_environment.yaml`（65 行），逐项列出原项目要求、实际状态、以及我们做了什么样的替代。

## 一、平台与系统层

| 原项目要求 | 我们的状态 | 是否替代 |
|---|---|---|
| Linux 机器 + Nvidia GPU | WSL2 Ubuntu 20.04.5 + RTX 5060 Laptop | **是**。不是原生 Linux，是 WSL2；WSL2 里 GPU 直通可用（`/dev/dxg`、`libcuda.so.1`、`nvidia-smi` 正常） |
| Ubuntu 20.04 | Ubuntu 20.04.5 LTS | 否，一致 |
| `sudo apt install -y libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf` | 已安装，`apt_gl_exit=0` | 否。这组包本是给 mujoco 用的；我们装它是照原文执行，其中 `libgl1-mesa-glx` 实际解决了 `cv2` 缺 `libGL.so.1` 的问题 |

## 二、环境管理

| 原项目要求 | 我们的状态 | 是否替代 |
|---|---|---|
| 推荐 Mambaforge，或用 conda | Miniforge3（Mambaforge 的官方继任者），conda 26.9.4，用默认 libmamba 求解器 | **是**。官方写 Mambaforge，现已被 Miniforge 取代 |
| `conda env create -f conda_environment.yaml` | 用**改写过的** yaml 创建，环境名同为 `robodiff`（另有 `robodiff-gpu`） | **是**，见下方第四节 |

求解器上踩过坑：首次用 `--solver=classic` 在 conda-forge 全量 repodata 上被 SIGKILL（`real_exit=137`，内存不足），换 libmamba 一次成功。求解器只影响"如何挑版本"，不改所装版本号。

## 三、官方 conda 依赖逐项核对

实测执行 `conda list` / `pip list` 与官方清单对比（脚本输出见 `audit/wsl-env-audit.txt`）。

**版本完全一致的（31 项）**：pip 22.2.2、numpy 1.23.3、numba 0.56.4、scipy 1.9.1、py-opencv 4.6.0、cffi 1.15.1、matplotlib 3.6.1、zarr 2.12.0、numcodecs 0.10.2、h5py 3.7.0、hydra-core 1.2.0、einops 0.4.1、tqdm 4.64.1、dill 0.3.5.1、scikit-video 1.1.11、scikit-image 0.19.3、gym 0.21.0、pymunk 6.2.1、wandb 0.13.3、threadpoolctl 3.1.0、shapely 1.8.4、cython 0.29.32、imageio 2.22.0、imageio-ffmpeg 0.4.7、termcolor 2.0.1、tensorboard 2.10.1、tensorboardx 2.5.1、psutil 5.9.2、click 8.0.4、boto3 1.24.96、accelerate 0.13.2、datasets 2.6.1、diffusers 0.11.1、av 10.0.0、cmake 3.24.3、pygame 2.1.2、imagecodecs 2022.9.26

**条件约束解析值，视为一致（3 项）**：`python=3.9`→3.9.15、`ipykernel=6.16`→6.16.2、`llvm-openmp=14`→14.0.6。官方写的是范围，conda 解析出的具体小版本就是这些。

**官方故意用 pip 覆盖，结果即目标值**：`imagecodecs` 官方 yaml 先装 conda 的 2022.8.8、再用 pip 装 2022.9.26（注释写明 "trick to force reinstall"）。最终 2022.9.26，与官方意图一致。

## 四、被替换或删除的项，及理由

### 4.1 因硬件不兼容而替换（无法避免）

| 官方 | 我们的 | 理由 |
|---|---|---|
| `pytorch=1.12.1` + `cudatoolkit=11.6` | **路线 A（CPU 验证）**：`pytorch=1.12.1` + `cpuonly`<br>**路线 B（训练）**：`torch==2.7.1+cu128`（pip） | 官方 1.12.1+cu116 只编译到 sm_86；本机 RTX 5060 是 **sm_120**，无法执行。cu128 才收录 sm_120，而 cu128 只对 2.7.1/2.8.0 提供 cp39 轮子，因此 Python 得以保持 3.9 |

这是全套改动里**唯一影响数值结果**的一项。后果已量化：同一 checkpoint 在 CPU 上 `mean_score=0.9413`、在 GPU 上 `0.9155`，50 个回合中 7 个差异超 0.05，形态是满分与零分互跳。详见 `EVAL-BASELINE.md`。

### 4.2 因不在 Push-T 低维路径上而删除

删除前逐包查了 import 位置（`grep` 全仓库 178 个 py 文件）：

| 删除项 | 仓库内引用位置 | 是否在 Push-T lowdim 路径上 |
|---|---|---|
| `torchvision=0.13.1` | `model/vision/crop_randomizer.py`、`model_getter.py`、`multi_image_obs_encoder.py` | 否（图像编码器） |
| `pytorch3d=0.7.0` | `model/common/rotation_transformer.py` | 否（仅被 robomimic 的 runner/dataset 引用） |
| `ray[default,tune]==2.2.0` | `ray_exec.py`、`ray_train_multirun.py` | 否（多 seed 并行启动器） |
| `free-mujoco-py==2.1.6` | 仓库内无 import | 否 |
| `pybullet-svl==3.1.6.4` | `env/block_pushing/*` 共 9 处 | 否（BlockPush 任务） |
| `robosuite`（git tarball） | 仓库内无直接 import（被 robomimic 内部使用） | 否 |
| `robomimic==0.2.0` | `common/robomimic_*`、`env/robomimic/*`、`env_runner/robomimic_*`、`policy/*_hybrid_image_*`、`policy/robomimic_*` | 否 |
| `pytorchvideo==0.1.5` | **仓库内无任何 import**（官方 yaml 里的冗余项） | 否 |
| `r3m`（git tarball） | `model/vision/model_getter.py` | 否（图像的预训练基线） |
| `dm-control==1.0.9` | `env/kitchen/*` | 否（Kitchen 任务） |

结论：Push-T 低维路径的 import 闭包完整。这不止是静态推断——官方 `eval.py` 跑通了 50 回合、官方 `train.py` 跑到了 epoch 81，都是实证。

### 4.3 我们额外加的项（官方没有）

| 项 | 理由 |
|---|---|
| `huggingface_hub==0.11.1` | 官方 yaml 未固定它，新版本删除了 `cached_download`，导致 `diffusers==0.11.1` 导入失败。钉到 2022 年可解析版本 |

### 4.4 项目安装方式的替代

官方 `pip install -e .`。实测报成功但 `import diffusion_policy` 失败，原因是：

1. 仓库的 `diffusion_policy/` **没有 `__init__.py`**（全仓库仅 7 个 `__init__.py`，都不在包根）
2. `setup.py` 用 `find_packages()` → 找到 0 个包 → 新版 pip 生成的可编辑映射 `MAPPING = {}` 为空
3. 2022 年 `setup.py develop` 靠 `easy-install.pth` 把仓库根加进 `sys.path` 才能导入命名空间包；而 setuptools 80.9.0 已移除 easy_install，`python setup.py develop` 也走新路径，同样得到空映射

处理：在 site-packages 放 `diffusion_policy_project.pth`，内容为仓库根路径。与官方 2022 年的行为等价，且**未改动 upstream 源码**。

### 4.5 与新版 torch 的唯一代码层适配

torch 2.6 起 `torch.load` 的 `weights_only` 默认值由 `False` 改为 `True`。官方 `eval.py` 与 workspace 续训都用 `torch.load(..., pickle_module=dill)` 加载含 `cfg` 的完整 checkpoint，默认值一变就失败。

处理：`tools/run_official.py` 把默认值改回 `False` 后用 `runpy` 调官方脚本。**upstream 源码一行未改**。

## 五、数据与配置

| 原项目要求 | 我们的状态 | 是否替代 |
|---|---|---|
| 从 `https://diffusion-policy.cs.columbia.edu/data/training/` 下 `pusht.zip`，解压到 `data/` | 已下载（30,988,725 字节，SHA256 `63D52A11…147BDF9`），解压得到 `pusht_cchi_v7_replay.zarr`，按官方布局放到 `<repo>/data/pusht/` | 否 |
| 数据规模校验 | 206 回合 / 25650 步；`action(25650,2)`、`state(25650,5)`、`keypoint(25650,9,2)`、`img(25650,96,96,3)` | 否，与官方一致 |
| `wget config.yaml` 取对应实验配置 | 已下载 `artifacts/official-lowdim-pusht-config.yaml`（148 行） | 否 |
| 官方 checkpoint `epoch=0550-test_mean_score=0.969.ckpt` | 已下载 1,044,185,793 字节（与服务器 `Content-Length` 完全一致），SHA256 `F804E165…2BF876` | 否，用于链路验证与基线 |

一处**方法上的替代**值得说明：README 复现单个实验的做法是 `--config-dir=. --config-name=<下载的 config.yaml>`，我们改用仓库的 hydra 配置 + 命令行覆盖 `obs_as_global_cond=False`。两者殊途同归，但我们做了更强的验证——把运行实际生效的 `.hydra/config.yaml` 与 checkpoint 内部 `payload['cfg']` 逐字段比对，**实质差异字段数 = 0**。

## 六、wandb

官方要求 `wandb login` 并把指标上传 wandb。我们设 `logging.mode=disabled` + `WANDB_MODE=disabled`。

原因：本环境没有 wandb 账号，且 WSL 处于 NAT 模式、无法使用宿主机的 localhost 代理。

影响：不影响训练数学，`logs.json.txt` 仍完整记录全部指标；只少了网页看板。

## 七、明确尚未满足的项（必须记住）

1. **只跑 1 个 seed。** 官方发表结果用 3 个 seed（`train_0/1/2`），再用 `multirun_metrics.py` 以 `max` 与 `k_min_train_loss` 两种聚合方式汇总。我们目前只有 1 个 run。
2. **没有自己采集示教。** 官方用 `demo_pusht.py` 人工遥操作采集（206 回合）；我们直接用官方发布的 zarr。用户此前用旧项目自采的 10 条 `.npz` 属于旧的自定义格式，与本项目不兼容，已归档不动。
3. **`conda_environment.yaml` 未按原文使用。** 本文件第四节的删改即是差异清单。
4. **训练与评测的数值不可能与官方逐位一致。** 换后端的必然结果，已量化。

## 八、实测证据（不是推断）

| 验证项 | 结果 |
|---|---|
| 官方 `eval.py` 完整评测 | 跑通 50 回合，CPU 与 GPU 各一次 |
| 官方 `train.py` | 跑通至 epoch 81 后安全暂停 |
| 数据集经官方 `PushTLowdimDataset` 读取 | 10726 条训练序列，`obs(16,20)` + `action(16,2)` |
| 训练配置与 checkpoint 配置比对 | 实质差异字段数 **0** |
| GPU | `capability (12,0)`，`arch_list` 含 `sm_120` |
| 续训能力 | `latest.ckpt` 两次全量加载成功，含 `ema_model`/`model`/`optimizer` |
