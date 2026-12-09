# Push-T 原版复现：差异核对与处置

日期：2026-12-09。基准仓库：https://github.com/real-stanford/diffusion_policy
固定 commit：5ba07ac6661db573af695b419a7947ecb704690f（2024-12-24）。upstream 处于 detached HEAD；核对时 git status --porcelain 为空。

## 处置原则

此前 pusht-lab 是教学改写，不是官方 Diffusion Policy 的完整复现。已整体迁移至 ../../archives/pusht-lab-20261209-before-upstream/，从主工作区移除。没有把自写实现复制进 upstream，没有永久删除用户示教。

归档包括整个旧目录（代码、Python 环境、工具缓存、数据、结果）。对顶层文件及 data/runs/outputs 共 40 个文件记录 SHA256 并在移动后验证，10 个用户示教文件保留。详见 legacy-manifest.json。运行时目录整体保留但未逐文件哈希；目录迁移后原虚拟环境存在绝对路径依赖，不承诺直接运行归档环境。

## 差异表

| 项目 | 旧教学版 | 固定官方版本 | 处置 |
|---|---|---|---|
| 环境 | 外部 gym-pusht 0.1.8 + Gymnasium 1.4 | 仓库内 PushTEnv/PushTKeypointsEnv + Gym 0.21 | 使用官方环境，不以第三方移植替代 |
| 初始状态 | default_rng；部分状态语义随移植版本改变 | RandomState、legacy 标志、原始角度采样与状态设置顺序 | 保留原实现和 legacy_test=True；相同数字种子不等于相同场景 |
| 观察 | 5 维状态变成 6 维位置/sin/cos | 9 个二维关键点 + 推杆坐标，共 20 维；环境另有 mask | 删除自定义编码主线，跟随官方数据加载 |
| 采集 | 按住左键；R 换随机种子；定制按钮/状态栏 | 鼠标靠近推杆触发；空格暂停；R 重试同种子；Q 退出 | 原样使用 demo_pusht.py |
| 采集时限 | 通过 gym-pusht 时间限制包装器截断 | 官方采集脚本未设置同样的 300 步截断；评测设置 max_steps=300 | 采集和评测逻辑分别跟随原版 |
| 数据格式 | 自定义 NPZ，T+1 状态/T 动作；缺图像/关键点/接触字段 | Zarr ReplayBuffer，state/keypoint/action/img/n_contacts 等 | 用户 NPZ 归档保留，不冒充官方数据；首次基线优先官方数据 |
| 模型 | 6-128-128-2 MLP + Sigmoid | ConditionalUnet1D + DiffusionUnetLowdimPolicy | 自写 BC 移出主线 |
| 时间结构 | 单帧观察，单步动作 | 2 帧观察、16 长度预测、执行 8 步，oa_step_convention=True | 跟随官方序列采样/多步包装器 |
| 归一化 | 手写 /256、/512、sin/cos | LinearNormalizer，limits 模式 | 使用官方 normalizer |
| 损失 | 直接动作 MSE | epsilon 噪声预测，DDPM 100 个训练时间步 | 不替换为动作回归 |
| 训练 | CPU Adam 1e-3、batch64、400轮，无 EMA | CUDA AdamW 1e-4、batch256、5000轮、cosine/warmup/EMA | 算法参数保持官方，硬件适配需单独说明 |
| 数据划分 | 自采10条，8训练2验证 | 当前任务默认 val_ratio=0.02，max_train_episodes=90 | 跟随选定官方配置；不能把上限当实际条数 |
| 选模 | 最低验证动作 RMSE | top-k test_mean_score | 保留原选择逻辑，解释该评测集参与选模 |
| 评测 | 20 场景成功率，另加 hold/random | 官方 runner：6训练初始条件+50测试、mean(max reward)、视频 | 使用原 runner 和原指标；不擅自替换评价定义 |
| UI | 自定义中文菜单、录制、演示按钮 | 官方 CLI 和原生 Pygame 遥操作 | 旧菜单整体归档，不作为新主入口 |
| 环境依赖 | Windows Python3.10、CPU torch2.14、现代移植依赖 | Linux、Python3.9、PyTorch1.12.1、CUDA11.6、旧版依赖 | 先解决系统和 GPU 兼容性，不将旧环境直接用于原版 |

## 必须明确的复现边界

1. 上表是固定仓库默认配置。论文某次实验的发布 config.yaml 以及 checkpoint 内的配置可能与仓库默认值不同。下载后必须再比对，不能混用后声称精确复现。
2. checkpoint 名称里的分数是官方历史结果，不是本机实测；未运行前不填造本机分数。
3. 旧版的 0/20 只属于教学 MLP，与官方 Diffusion Policy 的性能无关。
4. 不把旧 NPZ 自动补字段转换成“官方数据”；若后续迁移必须单独验证几何、时序、坐标与 legacy 语义。

## 当前环境障碍（实测）

- 主机：Windows 11 家庭版，RTX 5060 Laptop，8GB 显存，驱动617.42。
- wsl --status 退出码50：未安装 WSL（原文见 wsl-status.txt）。没有现成 Linux 运行环境。
- 官方 README 明确建议 Linux+NVIDIA，参考 Ubuntu20.04。
- 官方 conda_environment.yaml 固定 PyTorch1.12.1/CUDA11.6，属于 RTX50/Blackwell 之前的构建；不能把新驱动等同于旧 torch 已支持此 GPU。GPU 路线需要针对支持 Blackwell 的构建做明确依赖适配，或使用兼容旧环境的另一台 GPU 主机。
- 本次尚未安装 WSL、修改系统功能、重启、升级 torch 或修改官方源码；尚未运行官方训练/推理。

## 下一阶段待确认

优先 WSL2+Ubuntu 建立 Linux 用户空间，先验证原版环境和数据，然后明确区分：旧依赖的 CPU 检查、RTX5060 的必要 GPU 依赖适配、完整训练复现。安装 WSL 是系统级变更，可能需要管理员权限和重启，应先得到用户选择。不以原生 Windows 大幅改写原代码来绕过这一选择。
