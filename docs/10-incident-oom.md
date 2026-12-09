# 事故复盘：训练被内核 OOM 终止

**严重程度**：中（损失约 100 个 epoch 的训练进度，权重全部保留）
**发生时间**：训练恢复后约 1 小时 20 分，epoch 550 之后
**责任人**：本复现的执行者（判断失误）

---

## 1. 现象

训练进程突然消失，`logs.json.txt` 停在 epoch 550。系统内存从 13.1 GB 骤降到 431 MB——不是断开，是整个进程树被清空。

## 2. 证据

内核日志（`dmesg`）：

```
python invoked oom-killer: gfp_mask=0x140cca(GFP_HIGHUSER_MOVABLE|__GFP_COMP), order=0, oom_score_adj=0
 oom_kill_process+0x106/0x230
 oom-kill:constraint=CONSTRAINT_NONE,nodemask=(null),cpuset=distro-234,
          mems_allowed=0,global_oom,task_memcg=/wsl-user/distro-234,task=python,pid=315,uid=0
Out of memory: Killed process 315 (python)
  total-vm:66666164kB  anon-rss:14295996kB  file-rss:752kB  shmem-rss:68364kB
```

关键数字：
- `anon-rss` = **14,295,996 kB ≈ 14.3 GB** 实际驻留匿名内存
- `total-vm` = 66.7 GB（虚拟地址空间，Linux 允许超额分配，不是问题所在）

随后环境 worker 因管道断开退出：

```
File ".../async_vector_env.py", line 669, in _worker_shared_memory
    pipe.send((None, False))
BrokenPipeError: [Errno 32] Broken pipe
```

内存监控日志（每 2 分钟一行）显示了临界过程：

```
14:13:02 epoch=400 mem_used=12779 avail=2634 swap_used=2681
14:15:02 epoch=411 mem_used=13142 avail=2285 swap_used=3230   ← 观察窗口已关闭
14:17:02 epoch=425 mem_used=13102 avail=2323 swap_used=3230
14:19:02 epoch=442 mem_used=13146 avail=2281 swap_used=3230
14:21:02 epoch=450 mem_used=13128 avail=2300 swap_used=3212
14:23:02 epoch=459 mem_used=14403 avail=1025 swap_used=4004   ← 突增 1.3GB，swap 满
（之后 OOM）
```

## 3. 根因

### 3.1 直接原因：内存耗尽

WSL 分到 15.7 GB（物理内存 31.5 GB 的默认一半），swap 4 GB。训练峰值 14.3 GB + swap 被吃满 4.0 GB → 内核启动 OOM killer。

### 3.2 为什么内存会涨到 14.3 GB

官方代码：

```python
if n_envs is None:
    n_envs = n_train + n_test        # 6 + 50 = 56
env = AsyncVectorEnv([env_fn] * 56)
```

56 个环境进程由 fork 产生，与父进程**共享**内存页（copy-on-write）。但父进程每训练一步都在写权重、optimizer 状态、Python 对象引用计数——被写到的页在子进程中必须复制一份。

56 个子进程 × 持续脏化的页 → 总内存单调增长直到撞顶。

这是官方代码在 `n_envs = 56` 这个配置下的固有代价。论文作者在 A100 40 GB 级机器上运行，不会遇到。

### 3.3 为什么说与观察窗口无关

一度怀疑是那个 CPU 推理的观察窗口（峰值 1.6 GB）。但时间线排除了这个可能：

- 观察窗口在 **14:14 关闭**
- 14:15–14:21 内存稳定在 13.1 GB（窗口已不在进程列表里）
- **14:23 才突增 1.3 GB**，此时距离关窗已 9 分钟

所以是训练进程自身在 epoch 459 附近又涨了一截，与观察窗口无关。

## 4. 判断失误的环节

在 OOM 发生前 5 分钟，我看到了 `available 2277 MB / swap 3230 MB` 这组数字，并说"现在的余量可以撑住"，还给出了"掉到 500 MB 以下再处理"的预案。

**这是错的**，理由有三：

1. **swap 已被吃掉 3.2 GB** 已经是很强的告警信号。Linux 在有可用 swap 时仍能工作，但一旦 swap 满就立即进入 OOM 路径，没有缓冲。
2. **内存增长是单调的**。看到 13.1 GB 且还在涨，就应该按"必然撞顶"处理，而不是按"也许能撑住"处理。
3. **`available` 的计算包含可回收的 page cache**（当时 buff/cache 只有 1.1 GB），所以真实可动员内存只有 1–2 GB，比数字看起来更紧。

正确做法应在看到 swap 用量超过 1 GB 时立刻停下训练、调高 `.wslconfig` 的 `memory`、重启 WSL 后续训。代价是中断一次，但能避免在不确定的时间点被动崩溃。

## 5. 损失评估

| | 状态 |
|---|---|
| 已保存 checkpoint | epoch 0 / 50 / 200 / 300 / 350 / 400 / 450 / latest(500) |
| 丢失进度 | epoch 501–550（约 100 秒的训练量，因为每个 epoch 12.5 秒） |
| **有价值权重是否有损失** | **无**。`TopKCheckpointManager` 按 `test_mean_score` 保留的 5 个全部在盘 |

实际损失很小，因为 checkpoint 每 50 轮就存一次。

## 6. 修复方案（未执行）

### 方案 A：调高 WSL 内存上限

```ini
# C:\Users\<user>\.wslconfig
[wsl2]
memory=24GB          # 物理 31.5 GB，留 7.5 GB 给 Windows
swap=8GB
processors=16
```

然后：

```powershell
wsl --shutdown
# 重启 WSL 后
bash env/resume-train.sh
```

代价：WSL 重启会终止所有进程；训练从 `latest.ckpt` 恢复，**RNG 会被重置**（`run()` 里重新 `seed=42`），轨迹不同于连续训练。

### 方案 B：减少环境进程数

把 `task.env_runner.n_envs` 从 `null`（=56）改成更小的值。这会显著降低内存，**但偏离官方配置**，且改变了评测的并行结构（不影响指标定义，因为每回合仍是独立跑的）。

### 未执行的原因

epoch 200 之后测试得分已进入 0.94–0.97 平台期（见 `docs/08-analysis.md` §3），继续训练到 5000 轮最可能只加深过拟合。用 15 小时换一个"确认它没有更好"的结论，性价比不足。

如果想验证，方案 A 是正确路径。

## 7. 可复用的教训

1. **WSL 的默认内存上限（物理内存的一半）对 `n_envs=56` 的训练是不够的。** 任何在这个配置下训练超过 500 轮的人都会撞到同一堵墙。
2. **swap 开始被使用就是硬告警**，不要等 `available` 逼近 0。
3. **异步 checkpoint 保存意味着崩溃只会丢掉最后不到 50 轮**，所以这类事故的代价可控——前提是 `save_last_ckpt: true` 没被关掉。
4. **进程树的内存要用 `anon-rss` 看，不要看 `total-vm`。** 后者 66 GB 只是虚拟地址空间。
5. **56 个 fork 出来的 worker 的 RSS 不能相加**（COW 共享），`ps` 里看到的 10.9 GB 单进程 RSS 是被重复计算的。
