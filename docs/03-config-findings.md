# 配置核对：仓库默认 vs 发布实验（权威版）

本文件取代早前基于网页 `config.yaml` 的初步判断。现在的结论来自**发布 checkpoint 内部保存的 `payload['cfg']`**，这是训练当时真正生效的配置，比任何线上文件都权威。

- 仓库默认：`diffusion_policy/config/train_diffusion_unet_lowdim_workspace.yaml` + `task=pusht_lowdim`
- 发布实验：`artifacts/epoch=0550-test_mean_score=0.969.ckpt` 内的 `cfg`
- 完整导出：`artifacts/ckpt-config.yaml`（148 行）

## 全部实质差异：只有 5 项

（已排除 `multi_run.run_dir`、`multi_run.wandb_name_base` 等纯时间戳路径字段）

| 字段 | 仓库默认 | 发布实验 | 含义 |
|---|---|---|---|
| `obs_as_global_cond` | `True` | **`False`** | 条件的注入方式 |
| `policy.obs_as_global_cond` | `True` | **`False`** | 同上（插值后的副本） |
| `policy.model.input_dim` | `2` | **`22`** | UNet 输入通道数 |
| `policy.model.global_cond_dim` | `40` | **`None`** | 全局条件向量维度 |
| `task.env_runner.test_start_seed` | `100000` | **`4300000`** | 评测种子起点 |

## 为什么只改一个变量就够

`train_diffusion_unet_lowdim_workspace.yaml` 里这三个字段都是插值推导出来的：

```yaml
input_dim:       "${eval: ${task.action_dim} if ${obs_as_local_cond} or ${obs_as_global_cond} else ${task.obs_dim} + ${task.action_dim}}"
local_cond_dim:  "${eval: ${task.obs_dim} if ${obs_as_local_cond} else None}"
global_cond_dim: "${eval: ${task.obs_dim}*${n_obs_steps} if ${obs_as_global_cond} else None}"
```

所以 `obs_as_global_cond=False` 会自动得到 `input_dim = 20 + 2 = 22`、`global_cond_dim = None`、`local_cond_dim = None`。**不需要单独覆盖这三个字段**，否则反而容易写错。

## 两条路径在代码里到底差什么

`diffusion_policy/policy/diffusion_unet_lowdim_policy.py`：

- `obs_as_global_cond=True`：观测被压成 `(B, obs_dim*n_obs_steps) = (B, 40)` 的全局条件向量，一路送进 UNet 每个残差块做 FiLM 式调制；UNet 输入只有动作，2 通道。`pred_action_steps_only` 只允许在这条路径下使用。
- `obs_as_global_cond=False` 且 `obs_as_local_cond=False`：走 **inpainting（补全）** 路线。`trajectory = cat([action, obs], dim=-1)`，每步 22 维；`LowdimMaskGenerator` 把前 `n_obs_steps=2` 步的 obs 部分设为"已知"，其余为"待补全"；损失只在非条件位置计算。

这是两种结构不同的模型，不是同一模型的两种超参。所以复现论文数字必须选发布实验那条。

## 已经核对为"两边一致"、不必再怀疑的字段

`diffusion_step_embed_dim = 256`、`down_dims = [256, 512, 1024]`、`kernel_size = 5`、`n_groups = 8`、`cond_predict_scale = True`、`oa_step_convention = True`、`pred_action_steps_only = False`、`num_inference_steps = 100`、`horizon = 16`、`n_obs_steps = 2`、`n_action_steps = 8`、`n_latency_steps = 0`、`val_dataloader`、`dataloader.batch_size = 256`、`dataloader.num_workers = 1`、`training.num_epochs = 5000`、`lr_scheduler = cosine`、`lr_warmup_steps = 500`、`use_ema = True`、`noise_scheduler` 全部 6 个参数。

## 复现命令

训练（只覆盖 1 个实质变量 + 本机必需的 device/logging）：

```
python train.py --config-name=train_diffusion_unet_lowdim_workspace \
  task=pusht_lowdim \
  obs_as_global_cond=False \
  training.device=cpu logging.mode=disabled
```

评测：直接 `python eval.py --checkpoint ... --output_dir ...` 即可，`test_start_seed` 会从 checkpoint 内部读到 4300000，不需要外部指定。

## 一条需要注意的副作用

发布配置的 `test_start_seed` 是 `4300000`，所以官方评测用的是 4300000–4300049 这 50 个种子。`EVAL-BASELINE.md` 里的分数就是在这批种子上得到的，与仓库默认的 100000–100049 不同。比较分数时必须同种子，否则没有意义。