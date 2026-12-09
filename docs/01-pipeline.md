# 原项目完整流程（含我们跳过的部分）

基于逐文件阅读 `upstream`（commit `5ba07ac`）源码，不依赖二手描述。目标是 Push-T 低维（`pusht_lowdim`）这一条路径。

---

## 0. 仓库的结构约定

`diffusion_policy/` 按职责分层，每一层都可替换：

| 目录 | 职责 |
|---|---|
| `env/` | 仿真环境。Push-T 在 `env/pusht/`，自带 PyMunk 实现，**不依赖外部 gym-pusht** |
| `dataset/` | 把 zarr 变成训练样本 |
| `policy/` | 策略本体（含归一化器） |
| `env_runner/` | 在环境里跑策略、算分、录视频 |
| `workspace/` | 把上面全部组装起来，跑训练循环 |
| `config/` | hydra 配置，task 与 workspace 分离 |
| `common/` | 回放缓冲、采样器、checkpoint 工具 |

关键设计：`workspace` 通过 hydra 配置实例化所有部件。所以"换任务"只是换 `task=` 那一段。

---

## 1. 示教采集（`demo_pusht.py`）—— 我们跳过，用官方发布数据

### 做什么

```python
replay_buffer = ReplayBuffer.create_from_path(output, mode='a')
env = PushTKeypointsEnv(render_size=96, render_action=False, **kp_kwargs)
agent = env.teleop_agent()
```

- **种子即回合号**：`seed = replay_buffer.n_episodes`，所以第 0 回合用种子 0，第 1 回合用种子 1。中断再续采也不会重复种子。
- **遥操作靠鼠标**：`teleop_agent().act(obs)` 把鼠标的 pygame 坐标换算成 pymunk 世界坐标。**鼠标离推杆中心 30 px 以内才开始接管**，一旦接管就永久 `self.teleop = True`（本回合内不会脱手）。
- **动作就是鼠标的绝对位置**，不是位移量。这决定了动作空间是 `[0,512]²` 的绝对目标点。

### 记录哪些内容、什么时刻记

```python
act = agent.act(obs)
if not act is None:                      # 只在接管后记录
    state = np.concatenate([info['pos_agent'], info['block_pose']])   # 5 维
    keypoint = obs.reshape(2,-1)[0].reshape(-1,2)[:9]                 # 9×2
    data = {'img': img, 'state': state, 'keypoint': keypoint,
            'action': act, 'n_contacts': [info['n_contacts']]}
    episode.append(data)
obs, reward, done, info = env.step(act)   # 记录发生在 step 之前
```

**关键顺序：先记录 `(obs, action)`，再 `env.step(action)`。** 所以 T 个动作配 T+1 个观测，配对关系是 `(o_t, a_t) → o_{t+1}`。

`keypoint` 那一行值得单独说：`obs` 是 `PushTKeypointsEnv` 的输出，由 `[9×2 关键点 → 20 维, 2 维推杆位置, 22 维掩码]` 共 44 维拼成。`obs.reshape(2,-1)[0]` 取前半部分（44/2=22 → 取前 22 维中的 20 维观测和 2 维…实际是靠 reshape 切成两半取前一半），再 `reshape(-1,2)[:9]` 取前 9 个点。**掩码和推杆位置被丢弃**，因为 state 里已经有推杆位置。

### 交互控制

- 按住空格暂停（同时 `plan_idx += 1`，只用于标题栏显示）
- `R` 重试当前回合（不保存）
- `Q` 退出
- `clock.tick(control_hz)`，`control_hz` 默认 10

### 落盘

```python
replay_buffer.add_episode(data_dict, compressors='disk')
```

`compressors='disk'` 让 zarr 用 disk 压缩器，否则 96×96 RGB 图像会把体积撑爆。这就是官方 `pusht.zip` 只有 31 MB 的原因。

### 跳过的代价

官方发布的就是这样采出来的 **206 回合 / 25650 步**。我们直接用它的 zarr，不重新采。这没有保真度损失——**训练用的就是原始数据本身**。唯一的区别是我们没有亲历采集过程，因此对"数据里有没有系统性偏差"缺少第一手判断。

---

## 2. 数据格式（`pusht_cchi_v7_replay.zarr`）

实测结构：

```
data/
  img         (25650, 96, 96, 3) float32
  state       (25650, 5)          float32   ← agent_x, agent_y, block_x, block_y, block_angle
  keypoint    (25650, 9, 2)       float32
  action      (25650, 2)          float32
  n_contacts  (25650, 1)          float32
meta/episode_ends   (206,)                   ← 累积结束下标
```

`episode_ends` 是累积值，第 i 回合的范围是 `[episode_ends[i-1], episode_ends[i])`。

注意 `state` 的 5 维**不是**训练输入。训练输入是 `keypoint` 展平的 18 维 + `state[:, :2]` 的推杆位置 2 维 = **20 维**。

---

## 3. 关键点是怎么来的（`pymunk_keypoint_manager.py`）

这一步容易以为是"人工标注"或"从图像学出来的"，其实都不是：

```python
@classmethod
def create_from_pusht_env(cls, env, n_block_kps=9, n_agent_kps=3, seed=0):
    for name in ['block','agent']:
        ...把物体单独渲染成一张 512×512 图...
        obj_mask = (img != 白).any(axis=-1)          # 像素掩码
        local_coord_img = tf_img_obj.inverse(xy_img)  # 反变换到物体局部坐标
        obj_local_coords = local_coord_img[obj_mask]
        init_idx = rng.choice(len(obj_local_coords))
        obj_local_kps = farthest_point_sampling(obj_local_coords, n_kps, init_idx)
        obj_local_kps += rng.uniform(0, 1, size=obj_local_kps.shape)  # 微小抖动
```

1. 把 T 形块单独渲染，取非白像素得到形状掩码
2. 用逆仿射变换把这些像素坐标映射回**物体局部坐标系**
3. 在局部坐标点集上做**最远点采样**，选 9 个点
4. 加一个 `[0,1]` 的随机抖动，避免对称点退化

因为 `seed=0` 固定，**训练与评测用的 9 个关键点完全相同**。这是它能当稳定观测的基础。

运行时 `get_keypoints_global` 用当前位姿做正变换，把这 9 个局部点投到世界坐标。所以关键点观测 = T 形块的位姿的一种冗余但连续的表示。

---

## 4. 数据集与采样（`pusht_dataset.py` + `sampler.py`）

### 划分

```python
val_mask  = get_val_mask(n_episodes=206, val_ratio=0.02, seed=42)   # → 4 个回合做验证
train_mask = ~val_mask
train_mask = downsample_mask(train_mask, max_n=90, seed=42)          # → 只留 90 个回合
```

**这是一个容易忽略的点：数据集有 206 回合，但只用了 90 个训练回合**（`max_train_episodes: 90`）。论文的配置就是这样，不是我们改的。

### 滑窗

```python
SequenceSampler(sequence_length=16, pad_before=1, pad_after=7, episode_mask=train_mask)
```

一个样本 = 16 步的窗口。`pad_before=1`、`pad_after=7` 的含义是：允许窗口起点比回合起点早 1 步（多出来的用第一帧填充）、终点比回合终点晚 7 步。

为什么是这两个数：`n_obs_steps=2`、`n_action_steps=8`，配合 `oa_step_convention`，需要 1 步历史观测和 7 步未来余量。

填充方式在 `sample_sequence` 里：短了就用边界帧复制（`data[:sample_start_idx] = sample[0]`）。

实测 `len(dataset) = 10726`。

### 组装

```python
def _sample_to_data(self, sample):
    keypoint = sample['keypoint']
    state = sample['state']
    agent_pos = state[:, :2]
    obs = np.concatenate([keypoint.reshape(T, -1), agent_pos], axis=-1)   # (T, 20)
    return {'obs': obs, 'action': sample['action']}
```

输出 `obs (16,20)` + `action (16,2)`。

---

## 5. 归一化（`normalizer.py`）

`get_normalizer(mode='limits')`，`last_n_dims=1`，输出范围 `[-1, 1]`：

```python
input_range = max - min
scale  = 2.0 / input_range
offset = -1.0 - scale * min
```

逐维做 min-max 映射到 `[-1,1]`。常数维度（`range < 1e-4`）会映射到 0，避免除零。

**重要：normalizer 是 policy 的一部分**（`self.normalizer`），随 checkpoint 保存。推理时 `predict_action` 里先 `normalize(obs)`，采样后再 `unnormalize(action)`。所以不存在"归一化参数丢失"的问题。

---

## 6. 模型（`conditional_unet1d.py` + `diffusion_unet_lowdim_policy.py`）

### 网络

`ConditionalUnet1D`，**65,245,850 参数**：

- `down_dims: [256, 512, 1024]`，`kernel_size: 5`，`n_groups: 8`，`cond_predict_scale: True`
- `diffusion_step_embed_dim: 256`
- 1D 卷积 UNet，处理形状 `(B, T=16, D=22)` 的序列

`cond_predict_scale=True` 是关键设计：时间步嵌入预测的是 FiLM 的**缩放与偏移**，而不只是加性偏移。这让扩散步信息能真正调制特征。

### 条件注入方式（整个复现最容易搞错的地方）

发布配置 `obs_as_global_cond=False`、`obs_as_local_cond=False`，走**第三条路：inpainting 补全**。

```python
shape = (B, T, Da+Do)                       # (B,16,22)
cond_data = torch.zeros(size=shape)
cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
cond_data[:,:To,Da:] = nobs[:,:To]           # 前 2 步的 obs 部分填真实值
cond_mask[:,:To,Da:] = True                  # 标记为"已知，不要动"
```

即：把动作和观测拼成 22 维轨迹，**前 `To=2` 步的观测维度设为已知，其余全部未知**，让扩散模型把整条轨迹补全出来。最后只取动作那 2 维。

对比另外两条路：
- `obs_as_global_cond=True`：观测压成 `(B,40)` 向量，一路送进每个残差块做调制；UNet 输入只有 2 维动作
- `obs_as_local_cond=True`：观测放在前 2 步的 local 条件通道，动作仍是 2 维

**这是三种结构不同的模型，不是同一模型的超参变化。**

### 训练损失

```python
noise = torch.randn_like(trajectory)
timesteps = torch.randint(0, 100, (B,))
noisy = scheduler.add_noise(trajectory, noise, timesteps)
pred = model(noisy, timesteps, local_cond, global_cond)
loss = mse(pred, noise) * loss_mask     # 只在"未知位置"算损失
```

`condition_mask` 为 True 的位置不参与损失——这些位置本来就是已知的真实观测，没必要学。

### 噪声调度

`DDPMScheduler`：100 训练步、`beta_start 1e-4`、`beta_end 0.02`、`squaredcos_cap_v2`、`variance_type fixed_small`、`clip_sample True`、`prediction_type epsilon`。推理也是 100 步（`num_inference_steps=100`）。

### 时间对齐（`oa_step_convention=True`）

```python
start = To            # = 2
if self.oa_step_convention:
    start = To - 1    # = 1
end = start + n_action_steps    # = 9
action = action_pred[:, 1:9]    # 执行 a[1]..a[8]，共 8 个
```

为什么减 1：轨迹第 0 位配的是 `o_{t-1}`，第 1 位才配 `o_t`（当前观测）。所以"下一条该执行的动作"在第 1 位，不是第 0 位。

一次推理预测 16 步，只执行 8 步，然后重新观测、重新规划。这是 action chunking：用 8 步的执行换 1 次推理成本。

---

## 7. 训练循环（`train_diffusion_unet_lowdim_workspace.py`）

```python
torch.manual_seed(42); np.random.seed(42); random.seed(42)

optimizer = AdamW(lr=1e-4, betas=[0.95,0.999], eps=1e-8, weight_decay=1e-6)
lr_scheduler = cosine(warmup=500, total=len(train_dataloader)*num_epochs, last_epoch=global_step-1)
ema_model = deepcopy(model)

for epoch in range(5000):
    for batch in train_dataloader:        # 42 次迭代，batch 256
        loss = policy.compute_loss(batch)
        loss.backward(); optimizer.step(); optimizer.zero_grad()
        lr_scheduler.step()
        ema_model.step(model)
    if epoch % rollout_every(50) == 0:    rollout()      # 56 回合评测
    if epoch % val_every(1) == 0:         validate()     # 验证集损失
    if epoch % sample_every(5) == 0:      save_sample()  # 采样可视化
    if epoch % checkpoint_every(50) == 0: save_checkpoint() + topk保存
```

几个要点：

- **EMA 是独立的模型副本**，按 `power=0.75`、`inv_gamma=1.0` 的调度做滑动平均。评测用 `ema_model`，不是原始 `model`。这是扩散策略能稳定出结果的常用手段。
- **lr_scheduler 每 batch 走一步**（`last_epoch=global_step-1`，注意 diffusers 的调度器是按 batch 步进的，与 PyTorch 原生按 epoch 不同）。
- epoch 0 一定会触发 rollout（`0 % 50 == 0`）。

---

## 8. 评测（`pusht_keypoints_runner.py`）

### 环境池

```python
if n_envs is None:
    n_envs = n_train + n_test        # 6 + 50 = 56
env = AsyncVectorEnv([env_fn] * 56)
```

**56 个环境子进程并行**。这解释了两件事：

1. 为什么 56 回合评测只要 1 分钟——不是串行跑的
2. 我们训练时看到的 58 个子进程是什么——56 个环境 worker + 2 个 dataloader worker。**不是进程泄漏**，是常驻环境池

每个环境外包三层：`MultiStepWrapper`（管 n_obs_steps / n_action_steps / 最大步数）→ `VideoRecordingWrapper`（录 mp4）→ `PushTKeypointsEnv`。

### 回合执行

```python
while not done:
    obs_dict = {'obs': obs[...,:2,:20], 'obs_mask': obs[...,:2,20:] > 0.5}
    action = policy.predict_action(obs_dict)['action']    # (56, 8, 2)
    obs, reward, done, info = env.step(action)            # 56 个环境同时走 8 步
    done = np.all(done)                                   # 全部结束才停
```

`done = np.all(done)` 意味着**所有回合都跑满 300 步**（`max_episode_steps`），没有一个会提前终止。所以每个回合都有完整的 300 步轨迹。

`max_steps=300`，每轮走 8 步 → 约 38 次策略调用。进度条显示 304 是因为 `pbar.update(8)` 累加，38×8=304 越过了 300。

### 指标

```python
max_reward = np.max(all_rewards[i])                       # 该回合 300 步里的最高奖励
log_data[prefix + f'sim_max_reward_{seed}'] = max_reward
...
log_data[prefix + 'mean_score'] = np.mean(max_rewards[prefix])
```

而环境里的奖励是：

```python
coverage = intersection(goal_geom, block_geom).area / goal_geom.area
reward = np.clip(coverage / 0.95, 0, 1)
```

**所以 `mean_score` 是"覆盖率得分"的平均，不是成功率。** reward=1.0 才等价于 coverage ≥ 0.95。这个区别在解读数字时至关重要。

### 官方自己标注的遗留问题

代码里有一段注释（第 244–254 行）：

> results reported in the paper are generated using the commented out line below ... **to completely reproduce reported numbers, uncomment this line: `for i in range(len(self.env_fns))`**

即论文数字用的是"只取前 `n_envs` 个种子"的循环，而当前代码用 `n_inits`。**在我们的配置下 `n_envs == n_inits == 56`，两者完全相同**，所以这个问题对我们不生效。但它说明：官方发表的数字与当前代码的输出在某些配置下会有系统性差异。

---

## 9. checkpoint 选择（`checkpoint_util.py`）

```python
checkpoint:
  topk:
    monitor_key: test_mean_score
    mode: max
    k: 5
    format_str: 'epoch={epoch:04d}-test_mean_score={test_mean_score:.3f}.ckpt'
  save_last_ckpt: True
```

每 50 epoch 按 `test_mean_score` 保留最好的 5 个，外加一个 `latest.ckpt`（续训用）。文件名里带分数，所以发布目录里 `epoch=0550-test_mean_score=0.969.ckpt` 直接告诉你这是第 550 轮、得分 0.969 的那个。

**注意：这是"每 50 轮才评估一次"的选择方式**，不是连续最优。所以 0.969 是 550 轮那次的分数，可能不是整个训练过程的最高点附近。

---

## 10. 多 seed 聚合（`multirun_metrics.py`）—— 我们跳过

官方发表结果用 3 个 seed（`train_0/1/2`），用 `ray[default,tune]` 并行启动，再用 `multirun_metrics.py` 聚合。README 说明：

> The numbers reported in the paper correspond to `max` and `k_min_train_loss` aggregation keys.

即两种聚合方式：取 3 个 run 的**最大分数**，以及取**训练损失最小**的那个 run。这本身就是"从 3 次里挑代表性的一次"，进一步说明论文数字带有选择性。

---

## 11. 最终评测（`eval.py`）

```python
payload = torch.load(open(checkpoint,'rb'), pickle_module=dill)
cfg = payload['cfg']                    # 配置从 checkpoint 内部还原
workspace = cls(cfg, output_dir=...)
workspace.load_payload(payload)
policy = workspace.ema_model            # 用 EMA 权重
policy.to(device); policy.eval()
env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=...)
runner_log = env_runner.run(policy)
json.dump(...)                          # → eval_log.json
```

**配置不是外部传入的，是从 checkpoint 里读的。** 所以"用哪个 checkpoint 就是用哪套配置"，不可能配错。这也是我们用它做保真验证的依据。

---

## 12. 我们跳过的部分与代价

| 步骤 | 我们的选择 | 代价 |
|---|---|---|
| `demo_pusht.py` 采集 | 用官方发布的 zarr（同一份数据） | 无数据保真损失；但缺第一手采集经验 |
| `wandb login` | `logging.mode=disabled` | 无网页看板；`logs.json.txt` 照常完整 |
| 3 seed 多 run | 只跑 1 个 seed | 无法用 `max` / `k_min_train_loss` 聚合，与论文的聚合口径不同 |
| `conda_environment.yaml` 原样 | 删了 10 个不在本路径的包，替换 torch | 见 `PREFLIGHT.md` |
| 官方 torch 1.12.1+cu116 | torch 2.7.1+cu128 | **唯一影响数值的改动**，已量化 |

---

## 13. 完整数据流一览

```
demo_pusht.py（跳过）
   ↓ 鼠标遥操作，10Hz
pusht_cchi_v7_replay.zarr   206 回合 / 25650 步
   ↓ PushTLowdimDataset：val 4 回合、train 90 回合、滑窗 16、pad 1/7
10726 条样本  obs(16,20) + action(16,2)
   ↓ LinearNormalizer(limits) → [-1,1]
   ↓ 拼成 (16,22) 轨迹，前 2 步 obs 设为已知
ConditionalUnet1D (65.2M) + DDPM(100 步)
   ↓ 5000 epoch × 42 iter，AdamW + cosine + EMA
每 50 epoch：PushTKeypointsRunner（56 环境并行，300 步）
   ↓ coverage → clip(coverage/0.95) → max over t → mean over 50
TopKCheckpointManager 保留最好的 5 个
   ↓ eval.py（配置从 ckpt 读）
eval_log.json
```
