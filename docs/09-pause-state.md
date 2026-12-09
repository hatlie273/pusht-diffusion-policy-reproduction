# 暂停点状态（2026-12-09，关机前）

## 暂停时刻的真实状态

| 项目 | 值 |
|---|---|
| 停止时所在 epoch | **81** |
| 停止时 global_step | 3442 |
| 停止时 train_loss | 0.01085 |
| 最后完整 checkpoint | **epoch 50** |
| `latest.ckpt` 的 global_step | 2141 |
| `latest.ckpt` 大小 | 1,044,186,495 字节（与官方 checkpoint 同尺寸） |
| `latest.ckpt` SHA256 | `6ab749d58fd9917faf380f38bc4f8888948a91c0aa7688510bd97bbfeae6a993` |
| 内含 state_dicts | `ema_model`、`model`、`optimizer`（3 份） |

因此续训会从 epoch 50 / global_step 2141 开始，丢弃 epoch 51–81 这 31 个 epoch（约 4 分钟工作量）。这是 checkpoint 间隔决定的，不是异常。

## 为什么此刻停是安全的

1. 停止时 epoch 81，不在 50 的倍数上，说明**没有处于保存窗口中**。
2. `latest.ckpt` 的 mtime 距停止时刻已 174 秒，文件完整。
3. 停前后各做了一次 `torch.load` 全量加载，都成功，`epoch=50`、`global_step=2141`、`state_dicts=3`。
4. 发的是 SIGTERM，2 秒内进程归零，CPU 与 GPU 都释放。

之所以要这么小心：`save_checkpoint` 用异步线程 `torch.save` **直接覆盖** `latest.ckpt`，没有写临时文件再原子改名。若在写盘那几秒被打断，会留下截断的坏文件。

## rollout 历史（唯一两次）

| epoch | test_mean_score |
|---|---|
| 0 | 0.1119 |
| 50 | 0.2599 |

发布 checkpoint 是 epoch 550 达到 0.969。按 7 秒/epoch，550 epoch 约 64 分钟，轨迹正常。

## 产物位置

WSL 内（位于 D 盘虚拟磁盘）：

```
/root/pusht/upstream/data/outputs/2026.12.09/09.57.46_train_diffusion_unet_lowdim_pusht_lowdim/
    checkpoints/latest.ckpt                                  ← 续训依据
    checkpoints/epoch=0000-test_mean_score=0.112.ckpt
    checkpoints/epoch=0050-test_mean_score=0.260.ckpt
    logs.json.txt                                            ← 3472 行指标
    .hydra/config.yaml                                       ← 本次生效配置
/root/pusht/work/train-run2.log                              ← 运行日志
```

已复制到工作区备份（防止 WSL 出问题时记录丢失）：

- `artifacts/train-run2-logs.json.txt`（3472 行）
- `artifacts/train-run2-config.yaml`
- `artifacts/train-run2-latest-ckpt.sha256`

## 明天怎么续训

WSL 内已放好脚本：`/root/pusht/tools/resume-train.sh`

一条命令：

```
wsl -d Ubuntu-20.04 -u root -- bash /root/pusht/tools/resume-train.sh
```

脚本会自动：校验 `latest.ckpt` 存在并打印起始 epoch → `setsid nohup` 后台启动 → 打印日志路径。

等价的直接命令（关键在于必须带 `hydra.run.dir`）：

```
cd /root/pusht/upstream && WANDB_MODE=disabled \
python /root/pusht/tools/run_official.py /root/pusht/upstream/train.py \
  --config-name=train_diffusion_unet_lowdim_workspace task=pusht_lowdim \
  obs_as_global_cond=False task.env_runner.test_start_seed=4300000 \
  training.device=cuda:0 logging.mode=disabled \
  hydra.run.dir=/root/pusht/upstream/data/outputs/2026.12.09/09.57.46_train_diffusion_unet_lowdim_pusht_lowdim
```

**不带 `hydra.run.dir` 会新建目录并从 epoch 0 重新开始。** 因为续训只认 `<output_dir>/checkpoints/latest.ckpt`，而 `output_dir` 取自 hydra 运行目录，查找发生在加载之前。

## 必须记住的代价：续训不等于连续训练

`run()` 里是 `torch.manual_seed(42)` / `np.random.seed(42)` / `random.seed(42)` 重新设种子，**RNG 状态没有存进 checkpoint**。所以续训后的数据打乱顺序与扩散噪声序列会从头开始。

结论：结果在统计上等价，但不是同一条随机轨迹。暂停次数越多，最终模型与一口气跑完的差异越大。这是官方实现的性质，不是操作失误；但不该被忽略，也不该在报告里说成"无缝续训"。

## 关机是否安全

训练已停止、WSL 已 `wsl --shutdown`，虚拟磁盘没有未落盘的写入，此时关机不会损坏 `ext4.vhdx`。

如果以后要在训练**运行中**关机，必须先停训练再 `wsl --shutdown`，不能直接关 Windows——直接关可能让 vhdx 处于不一致状态。
