#!/usr/bin/env bash
# 按发布实验配置训练 Push-T lowdim。
#
# 与仓库默认相比，实质只覆盖 1 个变量：obs_as_global_cond=False
#   → input_dim 自动变 22（obs 20 + action 2）
#   → global_cond_dim 自动变 None
#   → local_cond_dim 自动变 None
# 依据见 audit/CONFIG-FINDINGS.md。
#
# 其余训练超参全部保持仓库默认，与发布配置逐项一致：
#   horizon 16 / n_obs_steps 2 / n_action_steps 8 / batch 256 / AdamW lr 1e-4
#   cosine + warmup 500 / num_epochs 5000 / use_ema / rollout 50 / ckpt 50
#
# 本机必需的本地覆盖只有 device 与 logging.mode。
set -uo pipefail

ENV=/opt/miniforge3/envs/robodiff-gpu
export PATH=$ENV/bin:$PATH
export WANDB_MODE=disabled
cd /root/pusht/upstream

date -Is
echo "python=$(python -V 2>&1)"
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"

python /root/pusht/tools/run_official.py /root/pusht/upstream/train.py \
  --config-name=train_diffusion_unet_lowdim_workspace \
  task=pusht_lowdim \
  obs_as_global_cond=False \
  training.device=cuda:0 \
  logging.mode=disabled \
  "$@"

echo "train_exit=$?"
date -Is
