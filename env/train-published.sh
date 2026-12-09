#!/usr/bin/env bash
# 按发布实验配置训练 Push-T lowdim（官方 train.py，未改一行）。
#
# 与仓库默认相比，实质只覆盖 1 个变量：obs_as_global_cond=False
#   → input_dim 自动变 22（obs 20 + action 2）
#   → global_cond_dim 自动变 None
#   → local_cond_dim 自动变 None
# 依据见 docs/03-config-findings.md。
#
# 其余训练超参全部保持仓库默认，与发布配置逐项一致：
#   horizon 16 / n_obs_steps 2 / n_action_steps 8 / batch 256 / AdamW lr 1e-4
#   cosine + warmup 500 / num_epochs 5000 / use_ema / rollout 50 / ckpt 50
#
# 本地必需的覆盖只有 device 与 logging.mode。
#
# 用法:
#   bash env/train-published.sh                       # 从头训练
#   bash env/train-published.sh training.num_epochs=100   # 追加任意 hydra 覆盖
#
# 环境变量（见 env/_common.sh）: UPSTREAM / ENV_PREFIX / WORK_DIR
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_env; need_upstream

cd "$UPSTREAM" || die "无法进入 $UPSTREAM"

date -Is
echo "upstream   = $UPSTREAM"
echo "python     = $($PY -V 2>&1)"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"

$PY "$REPO_DIR/tools/run_official.py" "$UPSTREAM/train.py" \
  --config-name=train_diffusion_unet_lowdim_workspace \
  task=pusht_lowdim \
  obs_as_global_cond=False \
  task.env_runner.test_start_seed=4300000 \
  training.device=cuda:0 \
  logging.mode=disabled \
  "$@"

echo "train_exit=$?"
date -Is
