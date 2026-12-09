# Push-T Lowdim · Diffusion Policy 复现

在一台**普通 Windows 笔记本（RTX 5060 Laptop，sm_120）**上从零复现 *Diffusion Policy* 的 Push-T 低维实验。

**上游源码零改动** · **训练配置与发布实验逐字段零差异** · **best checkpoint 独立评测 0.9721（发布值 0.969）**

详细报告见 **[REPORT.md](REPORT.md)**。

---

## 结果速览

| | mean_score | 标准误 | 完全失败回合 |
|---|---|---|---|
| **本复现 best（epoch 300）** | **0.9721** | ±0.0134 | **0/50** |
| 官方发布 checkpoint（同后端重测） | 0.9155 | ±0.0347 | 3/50 |
| 发布值（不同后端，仅供参考） | 0.969 | — | — |

> ⚠️ 三者**统计上无法区分**（配对 t 检验 |t| < 2）。本任务单回合结果对采样噪声极度敏感，详见 [REPORT.md §8](REPORT.md)。

**训练进度**：epoch 550 / 5000（11%）后被内存 OOM 终止，未完成完整训练。

---

## 结果一览

三个模型在同一批 50 个测试种子上的逐回合对比。左边散点几乎不沿对角线分布——`corr = +0.119`，说明**同一批种子下，"哪个回合会成功"在两个模型之间几乎无法互相预测**：

![三模型逐回合对比](figures/three-model-compare.png)

失败的本质是"近失"而不是"不会做"——失败回合在覆盖率峰值时刻的位置误差中位只有 3.1 px、角度误差 1.5°。50 个回合里有 20 个卡在 0.90–0.95 这条窄带上：

![50 种子扫描分析](figures/scan50-analysis.png)

过拟合的四条证据：训练种子得分趋近 1.0、测试得分进平台期、`train_loss` 仍在降、train−test 差距扩大到 +0.093：

![过拟合分析](figures/overfit-analysis.png)

同一个种子重复 8 次（同权重、同种子，只有采样噪声不同），结果从 0.387 到 0.969，且 8 次都是"后段才上轨道"：

![单种子八次重复](figures/seed4300007-curves.png)

**更多图解**（状态与关键点、滑窗与 padding、归一化、UNet 结构、掩码与扩散、官方示教动态）见 **[docs/11-how-it-works.md](docs/11-how-it-works.md)**。

---

## ▶ 实时交互演示（自己按 R 重置随机初始状态）

不想只看图？这个脚本把训练好的策略放进 Push-T 环境**现场跑**，你随时换一个随机初始状态，看它能不能把方块推到目标。

```bash
bash env/live-demo.sh
# 默认自动选 run 目录里 test_mean_score 最高的 checkpoint（本例 epoch 300）
# 想指定:  bash env/live-demo.sh path/to/epoch=0300-test_mean_score=0.962.ckpt
```

![实时演示窗口](figures/live-demo-window.png)

窗口按键（焦点需在窗口上）：

| 键 | 作用 |
|---|---|
| **`R`** | **换一个随机初始状态，立刻重新开跑** |
| `N` | 按官方测试种子序列（4300000, 4300001, …）取下一个 |
| `S` | 重放当前种子（同种子不同采样噪声，结果会不同——这就是本文反复强调的随机性） |
| `Space` | 暂停 / 继续 |
| `.` | 暂停时单步推进 |
| `K` | 切换到同目录的下一个 checkpoint |
| `P` | 把当前窗口存成 PNG |
| `Q` / `Esc` | 退出 |

底部 HUD 实时显示：`epoch` / `seed` / `step` / 当前 `coverage` / 本回合 `best` / 是否达成 0.95，以及累计成功次数。回合结束后自动换下一个随机种子继续，形成循环。

**实现要点**（源码在 `tools/live_demo.py`，约 300 行）：

- GPU 上单次扩散采样约 30–50 ms，而 8 步动作要播放 0.8 秒，所以推理被完全掩盖 → **可以边推理边渲染，不需要"先算后播"**
- 每 8 步重新规划一次（`n_action_steps=8`），与官方评测完全同一条推理路径
- 环境用 `legacy=True`，与官方数据一致
- 画面用 `rgb_array` + 自绘窗口：上方 512×512 场景，下方 74 px HUD，避免遮挡推杆
- 无 CUDA 时自动退回 CPU（慢但能跑）

---

## 目录结构

```
.
├── README.md                  本文件：复现指南
├── REPORT.md                  详尽报告（结论、分析、限制、事故记录）
├── docs/
│   ├── 01-pipeline.md         原项目完整流程（逐源码解读，含被跳过的部分）
│   ├── 02-preflight.md        前置准备核对：官方要求 vs 实际做的，含每处替代
│   ├── 03-config-findings.md  与发布实验的配置差异（权威 diff）
│   ├── 04-env-adaptations.md  环境搭建的全部偏离与理由
│   ├── 05-route-b-gpu.md      GPU 路线：为什么必须换 torch、cp39 的由来
│   ├── 06-eval-baseline.md    官方 checkpoint 基线 + CPU/GPU 后端对照实验
│   ├── 07-training.md         训练记录与配置一致性验证
│   ├── 08-analysis.md         结果分析：过拟合、可复现性、失败模式
│   ├── 09-pause-state.md      暂停/续训的状态与代价
│   ├── 11-how-it-works.md     原理图解（状态/关键点/滑窗/UNet/扩散，图全部内嵌）
│   ├── 10-incident-oom.md     OOM 事故复盘
│   ├── 11-how-it-works.md       原理图解（全部教学图内嵌）
│   ├── 00-environment-notes.md
│   ├── 00-original-differences.md
│   └── 00-legacy-manifest.json
├── env/                       环境定义与可执行脚本（全部参数化，见下）
│   ├── _common.sh                 共用的路径解析（被其他脚本 source）
│   ├── robodiff-pusht-cpu.yaml    CPU 版（用于链路验证）
│   ├── robodiff-pusht-gpu.yaml    GPU 版（用于训练）
│   ├── train-published.sh         按发布配置启动训练
│   ├── resume-train.sh            断点续训
│   ├── eval-gpu.sh                官方评测（参数：checkpoint [输出目录] [设备]）
│   ├── collect-demo.sh            人工示教采集
│   ├── live-demo.sh               启动交互式实时演示
│   ├── pause-train.sh             安全暂停（避开异步写盘）
│   └── migrate-wsl-to-d.ps1       把 WSL 迁到数据盘（带参数）
├── tools/                     不修改 upstream 的辅助脚本
│   ├── run_official.py        包裹官方脚本，修复 torch 2.6+ 的 weights_only
│   ├── dashboard.py           终端看板
│   ├── dashboard_window.py    pygame 看板窗口
│   ├── watch_policy.py        训练期间观察策略（先算后播）
│   ├── demo_policy.py         指定 checkpoint 的实时演示
│   ├── play_official_demo.py  播放官方示教数据
│   └── smoke_eval.py          单回合链路自检
├── results/                   原始评测/训练数据
│   ├── eval_log_ours_epoch300.json
│   ├── eval_log_ours_epoch500.json
│   ├── eval_log_official_gpu_backend.json   官方 ckpt 在 GPU 后端（0.9155）
│   ├── eval_log_official_cpu_backend.json   同一 ckpt 在 CPU 后端（0.9413）
│   ├── scan50_epoch300.json       50 种子的逐帧扫描
│   ├── three_model_compare.npz
│   ├── train_logs.json.txt        训练指标全量
│   ├── config_used.yaml           本次运行实际生效的配置
│   ├── published_checkpoint_embedded_config.yaml
│   └── published_config_from_website.yaml
├── figures/                   全部图表（见 REPORT.md §12 索引）
└── audit-logs/                精选原始命令输出（作为证据）
```

**本仓库不含**：上游源码、数据集（31 MB）、模型权重（1 GB）。请按下文自行下载。

---

## 验证报告数字

本仓库的报告不是"手抄"的——所有数字都可以用一条命令从 `results/` 重算：

```bash
python tools/verify_report_numbers.py --strict
```

它只用标准库，不需要 GPU、torch 或数据集，会逐项打印「报告值 vs 实算值」，全部一致才返回 0。当前状态：

```
50/50 项一致   exit=0
```

覆盖：三个模型的均值/标准误、配对 t 检验、逐回合相关性、成功/失败四格表、
50 种子扫描的峰值步数分布、近失分析、稳定性统计、训练日志的 rollout 记录。

> 这个脚本本身也抓到过一个真实错误：仓库最初打包的"官方 checkpoint 基线"
> 文件其实是 CPU 后端结果（0.9413），而报告用的是 GPU 后端（0.9155）。
> 现在两份都按后端分别命名保留了。

---

## 硬件与前提

| 项 | 本复现实际 | 说明 |
|---|---|---|
| 系统 | Windows 11 家庭版 10.0.26200 | WSL2 + Ubuntu 20.04.5 |
| GPU | RTX 5060 Laptop，8 GB，**sm_120** | 官方 `torch 1.12.1+cu116` 只到 sm_86，**无法运行** |
| 内存 | 31.5 GB（WSL 默认分到 15.7 GB） | 训练峰值约 14.3 GB，**接近上限，已发生 OOM** |
| 磁盘 | WSL 虚拟磁盘放在 D 盘 | 需约 40 GB |

**如果你用的是 sm_86 或更老的卡**，可以完全按官方 `conda_environment.yaml` 来，就不需要本文档里关于 torch 的替换。

---

## 脚本的环境变量

所有 `env/*.sh` 都通过 `env/_common.sh` 解析路径，**没有任何硬编码的绝对路径**。默认值：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `UPSTREAM` | `<repo>/upstream` | 官方仓库位置 |
| `ENV_PREFIX` | `/opt/miniforge3/envs/robodiff-gpu` | conda 环境前缀 |
| `WORK_DIR` | `<repo>/work` | 日志与临时文件 |
| `RESULTS_DIR` | `<repo>/results` | 评测输出 |

如果你的环境不在这些位置，先导出再运行：

```bash
export UPSTREAM=$HOME/projects/diffusion_policy
export ENV_PREFIX=$HOME/miniforge3/envs/robodiff-gpu
```

`tools/*.py` 同理：`dashboard.py` / `dashboard_window.py` / `watch_policy.py` 用
`WATCH_RUN_DIR` 指定训练输出目录（不给则自动取 `$UPSTREAM/data/outputs/` 下最新的），
`demo_policy.py` 另可用 `DEMO_CKPT` 指定 checkpoint，
`play_official_demo.py` 用 `PUSHT_ZARR` 指定数据集。

---

## 复现步骤

### 阶段 0：拉上游（不要内联）

```bash
git clone https://github.com/real-stanford/diffusion_policy.git upstream
cd upstream
git checkout 5ba07ac6661db573af695b419a7947ecb704690f   # 本复现固定的 commit
git status --porcelain    # 应为空，确保零改动
```

本项目所有脚本都通过**路径参数**指向这个 `upstream`，不复制其中任何文件。

### 阶段 1：系统依赖

```bash
# Ubuntu 20.04 内（WSL 或原生均可）
sudo apt update
sudo apt install -y libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf \
                    ca-certificates curl git bzip2 xz-utils build-essential
```

> `libgl1-mesa-glx` 这一项本来是为 mujoco 准备的，实际解决的是 `cv2` 缺 `libGL.so.1`。

### 阶段 2：conda 环境

**CPU 版（推荐先跑这个验证链路）**

```bash
conda env create -f env/robodiff-pusht-cpu.yaml
```

**GPU 版（训练用）**

```bash
# 先按 CPU 版建好 robodiff，再复制一份改名
cp -a /opt/miniforge3/envs/robodiff /opt/miniforge3/envs/robodiff-gpu
sed -i 's#/opt/miniforge3/envs/robodiff/#/opt/miniforge3/envs/robodiff-gpu/#g' \
    /opt/miniforge3/envs/robodiff-gpu/bin/*

conda activate robodiff-gpu
pip install "torch==2.7.1+cu128" --index-url https://download.pytorch.org/whl/cu128
```

> 为什么用 `cp -a` 而不是 `conda create --clone`：后者会报 `SpecNotFoundInPackageCache`（缺包缓存记录），本项目实测两种标准做法均失败。详见 `docs/05-route-b-gpu.md`。

### 阶段 3：安装上游包

```bash
cd upstream
pip install -e .
```

⚠️ 这一步会**报成功但导入失败**——因为仓库的 `diffusion_policy/` 里没有 `__init__.py`，`find_packages()` 找到 0 个包。修复：

```bash
SP=$(python -c "import site; print(site.getsitepackages()[0])")
echo "$(cd .. && pwd)/upstream" > "$SP/diffusion_policy_project.pth"
```

这等价于官方 2022 年 `setup.py develop` 写 `easy-install.pth` 的行为。

### 阶段 4：数据与官方 checkpoint

```bash
mkdir -p upstream/data && cd upstream/data
wget https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
unzip pusht.zip && cd ..
# 结果目录：upstream/data/pusht/pusht_cchi_v7_replay.zarr

# 官方 checkpoint（用于基线对照，可选）
wget -O ckpt.ckpt \
 "https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/pusht/diffusion_policy_cnn/train_0/checkpoints/epoch%3D0550-test_mean_score%3D0.969.ckpt"
```

### 阶段 5：跑通链路（先验证再训练）

```bash
# 1) 单回合自检：用官方 checkpoint，确认推理链路
python tools/smoke_eval.py -c /path/to/ckpt -o out/smoke -d cuda:0 -n 1

# 2) 完整官方评测：50 回合（第一个参数是 checkpoint，第二个是输出目录）
bash env/eval-gpu.sh /path/to/epoch=0550-test_mean_score=0.969.ckpt
bash env/eval-gpu.sh /path/to/ckpt.ckpt results/my-eval cuda:0

# 3) 记录这个结果作为"本机基线"——后续一切比较都对着它
```

**关键**：本机基线和你的训练结果必须**同后端**。官方的 0.969 是在官方 CUDA 环境测的，与本机不可直接比。

### 阶段 6：训练

```bash
bash env/train-published.sh
```

展开就是这个命令（`obs_as_global_cond=False` 是唯一的实质覆盖）：

```bash
cd upstream && WANDB_MODE=disabled \
python ../tools/run_official.py "$(pwd)/train.py" \
  --config-name=train_diffusion_unet_lowdim_workspace task=pusht_lowdim \
  obs_as_global_cond=False \
  task.env_runner.test_start_seed=4300000 \
  training.device=cuda:0 \
  logging.mode=disabled
```

### 阶段 7：续训 / 暂停

```bash
bash env/resume-train.sh      # 从 latest.ckpt 恢复
bash env/pause-train.sh       # 安全暂停（等 checkpoint 写完再停）
```

⚠️ 续训必须带 `hydra.run.dir=<原输出目录>`，否则会新建目录从头开始。

---

## 与官方环境的全部偏离（共 8 项）

| # | 项 | 官方 | 本复现 | 理由 |
|---|---|---|---|---|
| 1 | 平台 | 原生 Linux | WSL2 Ubuntu 20.04 | Windows 主机 |
| 2 | torch | 1.12.1+cu116 | **2.7.1+cu128** | sm_120 需要；cu128 有 cp39 轮子 |
| 3 | cudatoolkit | 11.6 | （由 torch 自带 nvidia 库） | 同上 |
| 4 | 依赖集合 | 46 conda + 10 pip | 少 10 个 | 均不在 Push-T 低维路径 |
| 5 | `huggingface_hub` | 未固定 | 钉 `0.11.1` | 新版删除 `cached_download` |
| 6 | 项目安装 | `pip install -e .` | 加 `.pth` | 仓库无 `__init__.py` |
| 7 | `weights_only` | 默认 False | 用 shim 改回 False | torch 2.6+ 默认变了 |
| 8 | wandb | online | disabled | 无账号 + WSL NAT 用不了代理 |

**算法与超参：0 处改动。**

---

## 关键提醒

1. **不要用单回合成败判断模型好坏。** 同一权重同一种子重复跑，结果会不同（实测 0.9526 vs 0.9209）。原因是扩散采样用全局 RNG。
2. **不要跨后端比分数。** 同一 checkpoint 在 CPU 上 0.9413、GPU 上 0.9155。
3. **`mean_score` 不是成功率。** 它是 `mean(max_t clip(coverage/0.95, 0, 1))`，即覆盖率得分。
4. **`n_envs = 56` 会吃掉十几 GB 内存。** 训练超过 ~500 轮请先确认 WSL 内存上限足够，或调高 `.wslconfig` 的 `memory`。
5. **续训会重置 RNG**，轨迹不同于连续训练。

---

## 环境版本（实测）

```
Python 3.9.15          numpy 1.23.3        scipy 1.9.1
torch 2.7.1+cu128      gym 0.21.0          pymunk 6.2.1
zarr 2.12.0            numcodecs 0.10.2    diffusers 0.11.1
hydra-core 1.2.0       einops 0.4.1        shapely 1.8.4
py-opencv 4.6.0        scikit-image 0.19.3 imageio 2.22.0
numba 0.56.4           wandb 0.13.3        pygame 2.1.2
imagecodecs 2022.9.26  huggingface_hub 0.11.1
```

---

## 引用

```bibtex
@inproceedings{chi2023diffusionpolicy,
  title     = {Diffusion Policy: Visuomotor Policy Learning via Action Diffusion},
  author    = {Chi, Cheng and Feng, Siyuan and Du, Yilun and Xu, Zhenjia and
               Cousineau, Eric and Burchfiel, Benjamin and Song, Shuran},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2023}
}
```

上游代码 MIT 许可；Push-T 环境改编自 [IBC](https://github.com/google-research/ibc)。
