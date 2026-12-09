# 训练复现记录

日期：2026-12-09 起

## 启动命令

```
cd /root/pusht/upstream
WANDB_MODE=disabled python /root/pusht/tools/run_official.py /root/pusht/upstream/train.py \
  --config-name=train_diffusion_unet_lowdim_workspace \
  task=pusht_lowdim \
  obs_as_global_cond=False \
  task.env_runner.test_start_seed=4300000 \
  training.device=cuda:0 \
  logging.mode=disabled
```

包装脚本：`env/train-published.sh`（WSL 内 `/root/pusht/tools/train-published.sh`）。
`run_official.py` 只把 `torch.load` 的 `weights_only` 默认值改回 `False`，官方源码未改。

## 配置一致性验证：差异字段数 0

把本次运行实际生效的 `.hydra/config.yaml` 与发布 checkpoint 内部 `payload['cfg']` 逐字段比对（排除 `hydra.*`、`multi_run.*`、`logging.*`、`src_path`、`output_dir` 这些路径与日志项）：

**实质差异字段数 = 0。**

逐项确认一致的关键字段：

| 字段 | 值 |
|---|---|
| `obs_as_global_cond`（根与 policy 两处） | False |
| `policy.model.input_dim` | 22 |
| `policy.model.global_cond_dim` / `local_cond_dim` | None / None |
| `policy.model.down_dims` | [256, 512, 1024] |
| `policy.model.diffusion_step_embed_dim` | 256 |
| `policy.oa_step_convention` | True |
| `policy.num_inference_steps` | 100 |
| `horizon` / `n_obs_steps` / `n_action_steps` / `n_latency_steps` | 16 / 2 / 8 / 0 |
| `past_action_visible` / `keypoint_visible_rate` | False / 1.0 |
| `task.env_runner.*` | test_start_seed 4300000、n_test 50、n_train 6、max_steps 300、legacy_test True |
| `task.dataset.*` | zarr_path 官方路径、val_ratio 0.02、max_train_episodes 90、pad_before 1、pad_after 7 |
| `training.*` | num_epochs 5000、use_ema True、cosine、warmup 500、seed 42、rollout 50、ckpt 50、val 1、sample 5 |
| `dataloader.*` | batch_size 256、num_workers 1 |

## 一次被中止的首轮尝试

首轮启动时漏了 `task.env_runner.test_start_seed`，运行走的是仓库默认值 100000，日志里的测试种子是 100000+。发现问题后在第 24 个 epoch 处中止并重启。

原因不是"多此一举"：`test_start_seed` 决定训练内部 rollout 用哪批种子，而 `EVAL-BASELINE.md` 记的 GPU 基线 0.9155 用的是 4300000–4300049。种子不一致，训练日志里的分数就无法与基线或发布值直接比较。

中止的那次产物留在 `data/outputs/2026.12.09/09.53.13_...`，仅作过程记录，不用于任何结论。

## 实测速度

| 项目 | 数值 |
|---|---|
| GPU 训练 42 次迭代/epoch | 约 6–15 秒（稳态 7.4 it/s，首个 epoch 有预热） |
| CPU 训练同口径 | 104 秒 |
| GPU 提速 | 约 7–15 倍 |
| GPU 评测（56 回合） | 59 秒 |
| CPU 评测同口径 | 5 分 54 秒 |

5000 epoch 预计 12–26 小时量级（含每 50 epoch 的 rollout、每 epoch 的验证、每 5 epoch 的采样）。

## 产物位置

- Hydra 输出目录：`/root/pusht/upstream/data/outputs/<日期>/<时间>_train_diffusion_unet_lowdim_pusht_lowdim`
- checkpoint：该目录下 `checkpoints/`，命名 `epoch=NNNN-test_mean_score=0.xxx.ckpt`，topk 保留 5 个 + `latest.ckpt`，每个约 1 GB
- 指标：`logs.json.txt`，每行一个 JSON
- 运行日志：`/root/pusht/work/train-run2.log`
- 磁盘：全部落在 D 盘的 WSL 虚拟磁盘内（`D:\wsl\ubuntu-20.04\ext4.vhdx`）

## 进程结构说明

主进程 1 个，另有 57 个同 cmdline 的子进程（固定数量，不随时间增长），主进程 30 个线程。`nvidia-smi` 确认只有主进程占用 GPU，没有重复训练实例。

## 与本机基线的比较方式

训练完成后，评测必须在**同一后端（GPU）**上进行，对照对象是 `EVAL-BASELINE.md` 记录的 GPU 基线 **0.9155**，而不是发布值 0.969。原因见该文件的"后端对照实验"一节：该指标对数值后端极度敏感，单回合结果跨后端不可复现。
