#!/usr/bin/env bash
# 用同一 checkpoint 在 GPU 上重跑官方评测，用于判定 CPU 基线 0.9413 与发布值 0.969
# 之间的差距是否来自后端数值差异。
#
# 除 --device 之外，一切都与 CPU 那次完全相同：
#   同一 checkpoint 文件、同一个官方 eval.py、同一批种子（test_start_seed 4300000
#   由 checkpoint 内部配置提供）、同样 50 回合。
set -uo pipefail

ENV=/opt/miniforge3/envs/robodiff-gpu
export PATH=$ENV/bin:$PATH
export WANDB_MODE=disabled
cd /root/pusht/upstream

OUT=${1:-/root/pusht/work/eval-gpu}
if [ -e "$OUT" ]; then
  echo "输出目录已存在，改为带时间戳的新目录"
  OUT="${OUT}.$(date +%s)"
fi

date -Is
python -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available(),'|',torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"

python /root/pusht/tools/run_official.py /root/pusht/upstream/eval.py \
  --checkpoint "/root/pusht/artifacts/epoch=0550-test_mean_score=0.969.ckpt" \
  --output_dir "$OUT" \
  --device cuda:0

echo "eval_exit=$?"
echo "output_dir=$OUT"
date -Is
