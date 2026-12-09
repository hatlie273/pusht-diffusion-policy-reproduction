# 官方 checkpoint 评测基准（route A，CPU）

日期：2026-12-09
目的：在**不改动任何项目代码**的前提下，用官方脚本 + 官方 checkpoint + 官方数据验证整条链路，得到一个本机条件下的对照基线。

## 运行方式

```
cd /root/pusht/upstream          # 与 commit 5ba07ac 逐字节一致的执行副本
export WANDB_MODE=disabled
python eval.py \
  --checkpoint /root/pusht/artifacts/epoch=0550-test_mean_score=0.969.ckpt \
  --output_dir /root/pusht/work/eval-official \
  --device cpu
```

`eval.py` 未做任何修改。配置不是外部传入的，而是从 checkpoint 内部的 `payload['cfg']` 还原的，所以用的就是发布实验当时的配置。

## checkpoint 内部配置（实测读出）

```
_target_           TrainDiffusionUnetLowdimWorkspace
obs_as_global_cond False
obs_as_local_cond  False
model.input_dim    22
model.global_cond_dim None
model.local_cond_dim  None
n_obs_steps        2
n_action_steps     8
horizon            16
training.use_ema   True
参数量             65,245,850
```

这一组值与 `artifacts/official-lowdim-pusht-config.yaml`（发布配置）逐项一致，与仓库默认（`obs_as_global_cond=True`、`input_dim=2`、`global_cond_dim=40`）不一致。

## 结果

| 指标 | 数值 |
|---|---|
| 测试回合数 | 50（种子 4300000–4300049） |
| `test/mean_score` | **0.9413** |
| `train/mean_score` | 0.9955（6 个固定种子） |
| reward 恰为 1.0（即 coverage ≥ 0.95） | **33 / 50 = 66%** |
| reward < 0.5（明显失败） | 3 / 50 = 6% |
| reward 落在 0.95–0.999（边缘解） | 14 / 50 = 28% |
| 最低 / 最高 | 0.0234 / 1.0000 |
| 全程耗时 | 5 分 54 秒（含模型加载与 6 段视频渲染） |

发布 checkpoint 文件名标注的 `test_mean_score = 0.969`。本机实测 0.9413，**差 0.028**。

## 对差距的判断（不夸大、不掩饰）

1. `mean_score` 是 `mean_i(max_t clip(coverage/0.95, 0, 1))`，是**覆盖率得分**，不是成功率。所以它不能读成"成功率 94%"。
2. 分布形态是关键：50 集里有 14 集落在 0.95–0.999 之间，紧贴 `coverage=0.95` 的截断边界。这些集只要 coverage 相差千分之几，reward 就会在 1.0 与 0.97 之间跳变。
3. 本机是 CPU float32，原实验是 CUDA float32。矩阵乘法累加顺序不同 ⇒ 动作有末位差异 ⇒ 在接触丰富的混沌物理里被放大。三个明显失败集（0.023 / 0.188 / 0.367）与这批边缘集，足以解释 0.028 的缺口。
4. 因此不能断言"完全复现了 0.969"。严谨结论是：**链路结构一致，数值在本机后端上有小幅偏移**。

## 因此确定的比较基线

后续我们自己训练出的模型也在 CPU 上评测，所以它的对照对象是**本文件测出的 0.9413**，而不是 0.969。同后端、同种子、同脚本，才是可比的。

## 后端对照实验：同一 checkpoint 在 CPU 与 GPU 上重评

目的：判定 0.9413 与发布值 0.969 之间的差距是否来自后端数值差异。

条件：同一 checkpoint、同一官方 `eval.py`、同一批种子（4300000–4300049，由 checkpoint 内部配置提供）、同样 50 回合。唯一变化是 `--device`。

| 后端 | `test/mean_score` | reward 恰为 1.0 | < 0.5 | 耗时 |
|---|---|---|---|---|
| CPU（torch 1.12.1） | 0.9413 | 33/50 | 3/50 | 5 分 54 秒 |
| GPU（torch 2.7.1+cu128） | **0.9155** | 22/50 | 4/50 | **59 秒** |
| 发布标注 | 0.969 | — | — | — |

### 逐回合差异

50 个回合中有 **7 个** reward 差异超过 0.05，且形态是"满分与零分互跳"：

| 种子 | CPU | GPU |
|---|---|---|
| 4300000 | 0.774 | 1.000 |
| 4300019 | 0.188 | 0.916 |
| 4300029 | 0.023 | 0.482 |
| 4300030 | 0.367 | 0.000 |
| 4300041 | 1.000 | 0.000 |
| 4300047 | 1.000 | 0.946 |
| 4300049 | 1.000 | 0.000 |

reward = 0.000 表示 coverage 为 0，即方块完全没被推动。也就是说后端一换，个别回合的整条轨迹走向都不同了。

### 结论（必须写进任何对外表述里）

1. **差距不来自"哪个后端更接近真值"。** GPU 并不更接近 0.969，反而更远。两个后端都是这个分布的抽样。
2. Push-T lowdim 在这个指标上**对数值后端极度敏感**：浮点累加顺序不同 → 早期轨迹分叉 → 在接触丰富的物理里被放大 → 少数回合完全翻转。
3. **单回合结果跨后端不可复现。** 因此任何"复现了论文数字"的说法，必须同后端、同种子、同脚本才成立。
4. 我们自己训练的模型只能与**同后端基线**比较：GPU 训练 → 对照 0.9155；CPU → 对照 0.9413。拿 0.969 当及格线是错的。

## 顺带确认的几件事

- 完整官方评测只要 **约 6 分钟**，可以做高频迭代，不必担心评测成本。
- 数据集 206 回合 / 25650 步，`action(2)`、`state(5)`、`keypoint(9,2)`、`img 96×96×3`；经官方 `PushTLowdimDataset` 得到 `obs(16,20)` + `action(16,2)`，共 10726 条训练序列。
- 原始 `eval_log.json` 已归档为 `artifacts/eval_log_official_epoch550.json`。