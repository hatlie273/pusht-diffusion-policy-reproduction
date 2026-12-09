# Push-T Lowdim · Diffusion Policy 复现报告

> 目标：在**一台普通 Windows 笔记本（RTX 5060 Laptop，无云算力）**上，从零复现 *Diffusion Policy*（Chi et al., RSS 2023）的 Push-T 低维（keypoint）实验，并如实记录所有与官方不同的地方。

---

## 摘要

| 项目 | 结果 |
|---|---|
| 上游仓库 | `real-stanford/diffusion_policy` @ `5ba07ac6661db573af695b419a7947ecb704690f`（源码零改动） |
| 数据集 | 官方 `pusht_cchi_v7_replay.zarr`，206 回合 / 25650 步 |
| 训练配置 | 与发布 checkpoint 内部配置**逐字段比对，实质差异 0** |
| 训练进度 | **epoch 550 / 5000** 后被内核 OOM 终止 |
| 我们模型 best（epoch 300） | **test_mean_score = 0.9721**（50 回合，GPU 后端） |
| 官方发布 checkpoint（同后端） | 0.9155 |
| 发布值（不同后端，仅参考） | 0.969 |
| 结论 | **已复现到发布水平**；三者统计上无法区分（详见第 8 章） |

**一句话结论**：算法链路完全复现、配置零差异、性能达到发布水平。但必须强调——**Push-T 的单回合结果对采样噪声极度敏感**，因此"谁比谁高 3 个点"这类结论在本任务上不成立。

---

## 1. 目标与范围

**做**：
- 固定官方 commit，建立纯净上游副本
- 在可用硬件上搭出能跑通官方代码的环境，记录每一处偏离
- 跑通官方评测链路（用官方 checkpoint 验证保真度）
- 用发布配置训练自己的模型
- 对结果做统计分析，而不是只报一个数

**不做**：
- 不改任何算法/超参
- 不做真机实验（官方 real-robot 部分需要 UR5e + RealSense + SpaceMouse）
- 不做多 seed 聚合（官方发表用 3 个 seed，本复现只跑 1 个）

---

## 2. 硬件与平台约束（为什么不能"照抄官方环境"）

这是整个项目最根本的约束，也是所有环境偏离的源头。

| 项 | 官方要求 | 本机 | 后果 |
|---|---|---|---|
| GPU | Nvidia GPU | RTX 5060 Laptop | — |
| compute capability | （默认 sm_86 及以下） | **sm_120（Blackwell）** | 官方 `pytorch=1.12.1+cu116` **无法执行** |
| 驱动 | — | 617.42 / CUDA UMD 13.4 | — |
| 系统 | Linux（Ubuntu 20.04 测试） | Windows 11 家庭版 | 需要 WSL2 |
| 物理内存 | （论文用 A100 级机器） | 31.5 GB，WSL 默认只分到 15.7 GB | 训练后期 OOM（见第 10 章） |

**关键事实**：`torch==1.12.1+cu116` 的 wheel 只编译到 `sm_86` 及以下，在 sm_120 上无法运行。cu128 构建从 2.7.1 起才收录 sm_120，而 cu128 只对 **cp39 / cp310** 提供轮子（2.9.x 起不再有 cp39）。

选择：**torch 2.7.1+cu128 + cp39**，从而保住官方 `python=3.9`，把版本漂移限制在 torch 这一项。

验证输出：

```
torch 2.7.1+cu128
cuda_available True
capability (12, 0)
arch_list ['sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120', 'compute_120']
numpy 1.23.3     ← 未被上游依赖改动
```

---

## 3. 环境搭建（含全部失败与修正）

完整过程见 `docs/04-env-adaptations.md`，这里只列关键环节与踩过的坑。

### 3.1 WSL2 安装

- Windows Store / `wsl --install` 全部失败（Microsoft CDN 返回 `403 已禁止`）
- 改用：手动下载 `wsl.3.0.5.0.x64.msi`（367,788,032 字节，Authenticode 有效，签名者 `CN=Microsoft Corporation`）+ 官方 `ubuntu-base-20.04.5` rootfs（27,763,108 字节，SHA256 与官方 `SHA256SUMS` 一致）
- `wsl --import` 导入到 `C:\wsl\ubuntu-20.04`，后来整体迁移到 **D 盘**（`D:\wsl\ubuntu-20.04`），因为 C 盘只剩 30 GB

### 3.2 conda 环境（两次失败）

```bash
# 第一次：classic 求解器在 conda-forge 全量 repodata 上被 SIGKILL
conda env create -f robodiff-pusht-cpu.yaml --solver=classic
# real_exit=137  ← 128+9，内存不足

# 第二次：默认 libmamba 求解器，成功
conda env create -f robodiff-pusht-cpu.yaml
# real_exit=0，耗时约 34 分钟
```

> 教训：`conda env create ... | tail -120` 会让 `$?` 变成 `tail` 的退出码。必须重定向到文件再 `echo $?`。

### 3.3 依赖裁剪

官方 `conda_environment.yaml` 有 46 个 conda 包 + 10 个 pip 包。我们**保留全部版本号**，只删除 Push-T 低维路径 import 不到的包（删前逐个查了引用位置）：

| 删除 | 仓库内唯一引用位置 |
|---|---|
| `torchvision` | `model/vision/*`（图像编码器） |
| `pytorch3d` | `model/common/rotation_transformer.py`（仅 robomimic 用） |
| `ray` | `ray_exec.py` / `ray_train_multirun.py`（多 seed 启动器） |
| `pybullet-svl` | `env/block_pushing/*`（BlockPush 任务） |
| `robomimic` / `robosuite` | `env/robomimic/*`、`policy/*hybrid_image*` |
| `dm-control` | `env/kitchen/*` |
| `r3m` | `model/vision/model_getter.py` |
| `free-mujoco-py` | 仓库内无 import |
| `pytorchvideo` | **仓库内无任何 import**（官方 yaml 的冗余项） |

另外补装：
- 按官方 README `apt install libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf`（这套本来是给 mujoco 的，实际解决了 `cv2` 缺 `libGL.so.1` 的问题）
- `huggingface_hub==0.11.1`（官方未固定，新版删了 `cached_download` 导致 `diffusers==0.11.1` 导入失败）

### 3.4 GPU 环境

`conda create --clone` 与 `--file explicit规格` **都失败**（`SpecNotFoundInPackageCache`，缺 19 个包的缓存记录）。最终用目录复制：

```bash
cp -a /opt/miniforge3/envs/robodiff /opt/miniforge3/envs/robodiff-gpu
# 把 bin/ 下 115 个脚本的 shebang 前缀改成新路径
pip install "torch==2.7.1+cu128" --index-url https://download.pytorch.org/whl/cu128
```

### 3.5 两处代码层适配（upstream 一行未改）

**① 项目安装**

`pip install -e .` 报成功但 `import diffusion_policy` 失败。根因链条：

1. 仓库的 `diffusion_policy/` **没有 `__init__.py`**（全仓库仅 7 个，都不在包根）
2. `setup.py` 用 `find_packages()` → 找到 **0 个包** → 新版 pip 生成的可编辑映射 `MAPPING = {}` 为空
3. 2022 年的 `setup.py develop` 靠 `easy-install.pth` 把仓库根塞进 `sys.path` 才能导入命名空间包；setuptools 80 已移除 easy_install

处理：在 site-packages 放一个 `diffusion_policy_project.pth`，内容为仓库根路径。等价于官方 2022 年的行为。

**② torch 2.6+ 的 `weights_only` 默认值**

`torch.load` 的 `weights_only` 默认值从 `False` 改为 `True`，而官方 `eval.py` 用 `torch.load(..., pickle_module=dill)` 加载含 `cfg` 的完整 checkpoint。处理：`tools/run_official.py` 把默认值改回 `False` 后用 `runpy` 调用官方脚本。

---

## 4. 配置核对：与发布实验零差异

**方法**：不依赖网页上的 config.yaml，而是直接从发布 checkpoint 内部读 `payload['cfg']`（训练当时真正生效的配置），与训练运行时 `.hydra/config.yaml` 逐字段 diff。

**结果：实质差异字段数 = 0**（已排除 `hydra.*` / `multi_run.*` / `logging.*` / 路径类字段）

与仓库默认相比，发布配置的实质差异只有 5 项：

| 字段 | 仓库默认 | 发布实验 |
|---|---|---|
| `obs_as_global_cond` | True | **False** |
| `policy.obs_as_global_cond` | True | **False** |
| `policy.model.input_dim` | 2 | **22** |
| `policy.model.global_cond_dim` | 40 | **None** |
| `task.env_runner.test_start_seed` | 100000 | **4300000** |

因为 yaml 里后三项是插值推导的，**训练时只需覆盖 `obs_as_global_cond=False` 一个变量**，`input_dim` 自动变 22、`global_cond_dim` 自动变 None。

### 为什么这个开关如此关键

`diffusion_policy/policy/diffusion_unet_lowdim_policy.py` 里两条路是**结构不同的模型**：

- `obs_as_global_cond=True`：观测压成 40 维向量，通过 FiLM 调制每个残差块；UNet 输入只有 2 维动作
- `obs_as_global_cond=False`（发布实验）：**inpainting 补全**。`trajectory = cat([action, obs])` 每步 22 维，前 `n_obs_steps=2` 步的观测设为已知、其余待补全，损失只算非条件位置

不是超参变化，是换了个模型。

---

## 5. 数据

官方 `pusht.zip`（30,988,725 字节，SHA256 `63D52A11…147BDF9`）解压得 `pusht_cchi_v7_replay.zarr`：

```
data/img         (25650, 96, 96, 3)
data/state       (25650, 5)      [agent_x, agent_y, block_x, block_y, block_angle]
data/keypoint    (25650, 9, 2)
data/action      (25650, 2)
data/n_contacts  (25650, 1)
meta/episode_ends (206,)
```

三个容易误解的点：

1. **训练输入不是 state 的 5 维**，而是 `keypoint` 展平 18 维 + `state[:, :2]` 的推杆位置 = **20 维**
2. **`action` 是绝对目标点，不是位移**。实测 `‖a_t − x_t‖` 中位 19.46 px，而 `‖a_t − x_{t+1}‖` 中位 11.58 px——PD 控制器在追这个目标
3. **关键点会略超 `[0,512]`**（y 最大 521.07），因为最远点采样选的是形状顶点再叠加抖动

数据划分（运行时生成，不落盘）：206 回合 → 4 个验证 → 202 候选 → 按 `seed=42` 随机抽 **90 个训练回合**（112 个从未使用）→ 滑窗得 **10726 条样本**。

![数据集统计总览](figures/step2-data-overview.png)

`state` 的 5 个数与 9 个关键点的几何含义（含重心偏移这个易踩的坑）：

![state 五维与关键点](figures/state-5-values-explained.png)

详见 `docs/01-pipeline.md`。

---

## 6. 训练

### 6.1 启动命令

```bash
cd <upstream> && WANDB_MODE=disabled \
python tools/run_official.py <upstream>/train.py \
  --config-name=train_diffusion_unet_lowdim_workspace task=pusht_lowdim \
  obs_as_global_cond=False task.env_runner.test_start_seed=4300000 \
  training.device=cuda:0 logging.mode=disabled
```

唯一的本地覆盖：`logging.mode=disabled`（无 wandb 账号 + WSL NAT 用不了宿主机代理）。

### 6.2 实测速度

| 配置 | 每 epoch | 说明 |
|---|---|---|
| CPU（route A，验证用） | 104 秒 | 42 次迭代 |
| GPU（route B） | 7–12.5 秒 | 前期凉机 7 秒，持续满载后 12.5 秒（含内存换页） |

### 6.3 rollout 曲线（训练日志原始记录）

| epoch | train_score（6 个背下来的种子） | test_score（50 个未见种子） | 差距 |
|---|---|---|---|
| 0 | 0.1119 | 0.1119 | 0.000 |
| 50 | 0.4444 | 0.3536 | +0.091 |
| 100 | 0.7224 | 0.7756 | −0.053 |
| 150 | 0.8838 | 0.8996 | −0.016 |
| 200 | 0.9703 | 0.9535 | +0.017 |
| 250 | 0.9730 | 0.9404 | +0.033 |
| 300 | 0.9246 | **0.9619** | −0.037 |
| 350 | 0.9969 | 0.9575 | +0.039 |
| 400 | 0.9805 | 0.9552 | +0.025 |
| 450 | 0.9846 | 0.9548 | +0.030 |
| 500 | 0.9975 | 0.9050 | +0.093 |

> 注：epoch 50 出现两次，是两次续训各自产生的记录（见 `docs/09-pause-state.md`）。

`train_loss`：1.056 → 0.0024（550 轮时仍在下降）

![训练与测试曲线](figures/overfit-analysis.png)


### 6.4 中断

训练在 epoch 550 后被内核 OOM killer 终止（详见第 10 章）。已保存的 checkpoint：epoch 0 / 50 / 200 / 300 / 350 / 400 / 450 / latest(500)。

---

## 7. 评测

### 7.1 官方 checkpoint 在本机后端上的基线

`eval.py` 不改一行，配置从 checkpoint 内部还原，50 个测试种子（4300000–4300049）：

| 后端 | mean_score | reward==1.0 | <0.5 | 耗时 |
|---|---|---|---|---|
| CPU（torch 1.12.1） | 0.9413 | 33/50 | 3/50 | 5 分 54 秒 |
| GPU（torch 2.7.1+cu128） | **0.9155** | 22/50 | 4/50 | 59 秒 |
| 发布值标注 | 0.969 | — | — | — |

**同一份权重换后端，50 回合里有 7 个差异超过 0.05**，且形态是"满分与零分互跳"：

| 种子 | CPU | GPU |
|---|---|---|
| 4300019 | 0.188 | 0.916 |
| 4300029 | 0.023 | 0.482 |
| 4300041 | 1.000 | **0.000** |
| 4300049 | 1.000 | **0.000** |

**这是本项目最重要的方法学结论**：Push-T 的单回合结果跨后端不可复现，任何"复现了论文数字"的说法必须同后端、同种子、同脚本才成立。

### 7.2 我们模型的独立评测

用官方 `eval.py`（不是训练时的 rollout），GPU 后端，同一批 50 种子：

| checkpoint | mean_score | 标准误 | 95% CI | reward==1.0 | 完全失败 |
|---|---|---|---|---|---|
| **epoch 300** | **0.9721** | ±0.0134 | [0.943, 0.991] | 27/50 | **0** |
| epoch 500 | 0.9382 | ±0.0326 | [0.865, 0.996] | 32/50 | 2 |
| 官方发布 ckpt | 0.9155 | ±0.0347 | [0.844, 0.975] | 22/50 | 3 |

---

## 8. 结果分析

完整分析见 `docs/08-analysis.md`，此处给结论。

### 8.1 三者统计上无法区分

配对检验：

| 对比 | 均值差 | 标准误 | t |
|---|---|---|---|
| epoch300 − 官方 | +0.0566 | 0.0356 | +1.59 |
| epoch500 − 官方 | +0.0227 | 0.0404 | +0.56 |
| epoch300 − epoch500 | +0.0338 | 0.0262 | -1.29（方向相反） |

**全部未达显著水平（|t| < 2）**，95% 区间均跨过 0。所以"我们的模型比官方好/差"这个结论不成立，只能说不相上下。

唯一站得住的差异是**稳定性**：epoch 300 的标准误 0.0134 明显小于另外两者（0.033/0.035），且 50 次里 0 次完全失败。

### 8.2 单回合结果几乎不可互预测

```
corr(我们的 epoch300, 官方) = +0.119
corr(我们的 epoch500, 官方) = +0.279
corr(我们的 epoch300, epoch500) = +0.641
```

同样是那 50 个种子、同样是接近 SOTA 的两个模型，**"哪个回合会成功"几乎无法互相预测**。成功一致率只有 **43/50 = 86%**，7 个回合结论相反。而且**没有任何种子让三个模型全部失败**——说明没有"种子本身不可能完成"的情况。

同一份权重重复跑也会不同：seed 4300048 两次分别 0.9526 / 0.9209；seed 4300049 官方那次 0.865，我们重跑 0.9589。
![三模型逐回合对比](figures/three-model-compare.png)

**根因**：`predict_action` 的 100 步扩散采样用 torch 全局 RNG，无固定 generator。于是单回合结果是「模型 + 种子 + 采样噪声」的三元属性，不是「模型 + 种子」的二元属性。

### 8.3 是否过拟合？—— 是温和的平台期

四条过拟合特征全中：

| 现象 | 数据 |
|---|---|
| train_loss 持续下降 | 1.056 → 0.0024，550 轮仍在降 |
| 训练种子得分趋近 1.0 | 0.1119 → **0.9975** |
| 测试得分不再提升 | epoch 200 之后就在 0.94–0.97 平台期 |
| train-test 差距扩大 | 200 轮 +0.017 → 500 轮 **+0.093** |

但性质是"训练集记忆 + 泛化停滞"，不是崩溃式过拟合——测试分数没有持续下滑。

### 8.4 300 步上限：有效约束，但不是主要瓶颈

对 50 个种子逐帧扫描（`results/scan50_epoch300.json`）：

| coverage 峰值出现位置 | 回合数 |
|---|---|
| 150 步之后 | 42/50（84%） |
| 200 步之后 | 31/50（62%） |
| 250 步之后 | 16/50（32%） |
| **正好 300（被截断）** | **1/50** |

中位 219 步。**确实有 62% 的回合在后段才达到最好状态，但只有 1 个回合真的被截断。**

![50 种子扫描：峰值步数、近失、稳定性](figures/scan50-analysis.png)

> 这里要更正一次过程中的误判：起初根据单个种子（4300007，8 次重复里 6 次峰值在 280 步之后）推断"300 步是主要瓶颈"，全样本数据不支持这个结论。

### 8.5 失败的本质：近失（near miss）

失败与成功回合在**峰值时刻**的几何误差：

| | 位置误差（中位） | 角度误差（中位） |
|---|---|---|
| 成功（25/50） | 1.7 px | 0.6° |
| **失败（25/50）** | **3.1 px** | **1.5°** |

最差的失败也才 11.0 px / 4.2°。按覆盖率分档：

| 覆盖率 | 回合数 |
|---|---|
| < 0.80 | **1** |
| 0.80–0.90 | 4 |
| **0.90–0.95** | **20** |
| ≥ 0.95 | 25 |

**40% 的回合卡在 0.90–0.95 这条窄带上。** 也就是说策略几乎每次都能把方块推到位，成败取决于最后几个像素和零点几度的对齐——而 0.95 这个阈值要求近乎像素级重合。

### 8.6 模型不会"停手"

| | 数值 |
|---|---|
| 峰值→末帧的 coverage 下降（中位） | 0.120 |
| 下降 > 0.2 的回合 | 12/50 |
| 最大下降 | 0.707 |
| **末帧仍 ≥0.95 的回合** | **2/50** |

50 个回合里只有 2 个在结束时还保持成功状态。典型例子：峰值 0.981 → 末帧 0.275。

**模型把方块推到目标后继续推，把它撞开了。** 这同时解释了 8.5：因为不停手，"成功"只能是某一瞬间越过 0.95，而不是稳定保持。

单种子深挖（4300007 重复 8 次，同权重同种子，只有采样噪声不同）：

![4300007 八次轨迹](figures/seed4300007-curves.png)

---

## 9. 结论与已知限制

### 已完成

1. 官方算法链路完整复现，**源码零改动**、**配置零差异**
2. 在 sm_120 硬件上找到可行环境（torch 2.7.1+cu128 + cp39）
3. 官方 checkpoint 评测链路验证通过，并量化了后端敏感性
4. 训练到 epoch 550（11%），best checkpoint 独立评测 **0.9721**，与发布值 0.969 同水平
5. 对结果做了统计与失效分析，而不只报单个数

### 已知限制（必须在任何引用本结果的地方注明）

| 限制 | 影响 |
|---|---|
| **训练只到 550/5000 轮**（OOM 中断） | 未完成完整训练；但 200 轮后已进入平台期，继续训练最可能只加深过拟合 |
| **只跑 1 个 seed** | 官方发表用 3 个 seed 再按 `max` / `k_min_train_loss` 聚合，本复现无此口径 |
| **torch 版本偏离**（2.7.1+cu128 vs 1.12.1+cu116） | 数值不可能逐位一致；已量化为同权重换后端差 0.026 |
| **训练被中断过 2 次并续训** | 续训重置 RNG（`run()` 里重新 `seed=42`），轨迹不同于连续训练 |
| **wandb 关闭** | 无网页看板；`logs.json.txt` 完整 |
| **10 个依赖包未安装** | 均不在 Push-T 低维路径上（已验证 import 闭包 + 实际跑通） |
| **单次 50 回合评测的随机性** | 同权重重复跑相差 0.011–0.033；因此 0.9721 不能被解读为"优于 0.969" |

---

## 10. 事故记录：训练被 OOM 终止

- **时间点**：epoch 550 之后
- **内核日志**：`Out of memory: Killed process 315 (python) anon-rss:14295996kB`
- **根因**：训练进程匿名内存涨到 14.3 GB，WSL 上限 15.7 GB，swap 4 GB 也被吃满
- **内存增长来源**：官方 `AsyncVectorEnv(n_envs = n_train + n_test = 56)` 会 fork 56 个环境进程；父进程每步更新权重都会脏化内存页，子进程被迫复制（COW 膨胀）。这是该配置的固有代价，官方在 A100 级机器上不会遇到。
- **是否与观察窗口有关**：无关。内存日志显示观察窗口在 14:14 关闭，14:15–14:21 内存稳定在 13.1 GB，14:23 才突增到 14.4 GB 并触发 OOM。
- **修复方向**：调高 `C:\Users\<user>\.wslconfig` 的 `memory`（物理内存 31.5 GB，可设 24 GB）后重启 WSL 续训。本次未执行（成本 15 小时换一个"确认没有更好"的结论，性价比低）。

---

## 11. 复现指南

见 `README.md`。要点：

1. 克隆上游到指定 commit（**不要**把 upstream 内联进本仓库）
2. 按 `env/` 里的 yaml 建环境（CPU 验证用 `robodiff-pusht-cpu.yaml`，训练用 GPU 版）
3. 下载数据与官方 checkpoint 到指定路径
4. 用 `tools/run_official.py` 包裹运行官方脚本
5. 评测时必须同后端比较

---

## 12. 图表索引

> 全部图解的详细解读见 **[docs/11-how-it-works.md](docs/11-how-it-works.md)**（状态与关键点、滑窗与 padding、归一化、UNet 结构、掩码与扩散、官方示教动态）。

> 全部图解的详细解读见 **[docs/11-how-it-works.md](docs/11-how-it-works.md)**（状态与关键点、滑窗与 padding、归一化、UNet 结构、掩码与扩散、官方示教动态）。


| 文件 | 内容 |
|---|---|
| `figures/step2-data-overview.png` | 数据集统计总览（回合长度、动作分布、目标点语义、覆盖率曲线） |
| `figures/state-5-values-explained.png` | `state` 五维的几何含义（含 CoG 偏移） |
| `figures/field-keypoint.png` | 9 个关键点的局部/世界坐标与位姿反解误差 |
| `figures/field-action.png` | 动作是目标点：PD 追赶关系 |
| `figures/field-contacts-index.png` | `n_contacts` 语义验证与 `episode_ends` 索引方式 |
| `figures/step4-windows.png` | 滑窗、padding、90/206 回合抽样 |
| `figures/step4-toy.png` | 用 L=20 的玩具例子解释 padding 为什么是 1 和 7 |
| `figures/step5-normalization.png` | `limits` 归一化的实际参数与效果 |
| `figures/step6-unet.png` | UNet 数据流与 65.2M 参数的分布 |
| `figures/step7-diffusion.png` | 掩码、训练一步、采样 100 步、action chunking |
| `figures/overfit-analysis.png` | 过拟合四条证据 + 分布变化 |
| `figures/three-model-compare.png` | 三模型逐回合相关性与均值置信区间 |
| `figures/scan50-analysis.png` | 50 种子的峰值步数、近失分析、稳定性 |
| `figures/seed4300007-curves.png` | 单种子 8 次重复的覆盖率轨迹 |
| `figures/official-episodes-grid.png` | 官方示教 4 条抽样 |
| `figures/anim-official-short-median.gif` | 官方示教动态（ep205 最短 + ep142 中位） |
| `figures/anim-official-ep0.gif` | 官方示教动态（ep0） |
| `figures/user-demo-grid.png` | 亲自采集的 1 条示教 |
| `figures/dashboard-shot.png` | 训练看板截图 |
| `figures/window-canvas-snapshot.png` | 实时演示窗口截图 |

---

## 13. 致谢与来源

- 算法与代码：Cheng Chi, Zhenjia Xu, Shuran Song 等，*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023
- 上游仓库：`https://github.com/real-stanford/diffusion_policy`（MIT）
- 数据与 checkpoint：`https://diffusion-policy.cs.columbia.edu/`
- Push-T 环境改编自 IBC（`google-research/ibc`）

本仓库只包含**复现过程、脚本与结果**，不含上游源码、数据集与模型权重（请按第 11 章自行下载）。


