#!/usr/bin/env bash
# 从暂停点继续训练。
#
# 必须带 hydra.run.dir：续训逻辑只认 <output_dir>/checkpoints/latest.ckpt，
# 而 output_dir 取自 hydra 的运行目录，不指定就会新建目录从头开始。
#
# 已知代价（记录在 audit/PAUSE-STATE.md）：RNG 状态未存进 checkpoint，
# 续训会重新 seed=42，因此随机流与连续训练不同。
set -uo pipefail

ENV=/opt/miniforge3/envs/robodiff-gpu
export PATH=$ENV/bin:$PATH
export WANDB_MODE=disabled
cd /root/pusht/upstream

RUN_DIR=${RUN_DIR:-/root/pusht/upstream/data/outputs/2026.12.09/09.57.46_train_diffusion_unet_lowdim_pusht_lowdim}
LOG=${LOG:-/root/pusht/work/train-resume.log}

if [ ! -f "$RUN_DIR/checkpoints/latest.ckpt" ]; then
  echo "找不到 $RUN_DIR/checkpoints/latest.ckpt，无法续训"
  exit 1
fi

echo "续训目录: $RUN_DIR"
python - "$RUN_DIR/checkpoints/latest.ckpt" <<'PY'
import sys, torch, dill
p = torch.load(open(sys.argv[1],'rb'), pickle_module=dill, weights_only=False)
print('将从 epoch', dill.loads(p['pickles']['epoch']),
      '/ global_step', dill.loads(p['pickles']['global_step']), '继续')
PY

setsid nohup python /root/pusht/tools/run_official.py /root/pusht/upstream/train.py \
  --config-name=train_diffusion_unet_lowdim_workspace \
  task=pusht_lowdim \
  obs_as_global_cond=False \
  task.env_runner.test_start_seed=4300000 \
  training.device=cuda:0 \
  logging.mode=disabled \
  hydra.run.dir="$RUN_DIR" \
  > "$LOG" 2>&1 < /dev/null &

echo "已后台启动，pid=$!"
echo "日志: $LOG"
sleep 30
grep -E "Resuming from checkpoint|number of parameters|Training epoch" "$LOG" | tail -5
