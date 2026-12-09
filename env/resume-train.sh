#!/usr/bin/env bash
# 从暂停点继续训练。
#
# 必须带 hydra.run.dir：续训逻辑只认 <output_dir>/checkpoints/latest.ckpt，
# 而 output_dir 取自 hydra 的运行目录，不指定就会新建目录从头开始。
#
# 已知代价：RNG 状态未存进 checkpoint。workspace 的 run() 里会重新
# seed=42，因此随机流与连续训练不同 —— 续训得到的不是同一条轨迹。
# 详见 docs/09-pause-state.md。
#
# 用法:
#   RUN_DIR=/path/to/outputs/2026.12.09/09.57.46_... bash env/resume-train.sh
#
# 若不给 RUN_DIR，自动取 UPSTREAM 下最新的输出目录。
#
# 环境变量: UPSTREAM / ENV_PREFIX / WORK_DIR
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_env; need_upstream

if [ -z "${RUN_DIR:-}" ]; then
  RUN_DIR="$(ls -dt "$UPSTREAM"/data/outputs/*/* 2>/dev/null | head -1)"
fi
[ -n "${RUN_DIR:-}" ] || die "找不到任何输出目录，请用 RUN_DIR=... 指定"
[ -f "$RUN_DIR/checkpoints/latest.ckpt" ] || die "找不到 $RUN_DIR/checkpoints/latest.ckpt，无法续训"

LOG="${LOG:-$WORK_DIR/train-resume.log}"

echo "续训目录: $RUN_DIR"
echo "日志:     $LOG"
$PY - "$RUN_DIR/checkpoints/latest.ckpt" <<'PY'
import sys, torch, dill
p = torch.load(open(sys.argv[1], 'rb'), pickle_module=dill, weights_only=False)
print('  将从 epoch', dill.loads(p['pickles']['epoch']),
      '/ global_step', dill.loads(p['pickles']['global_step']), '继续')
PY

cd "$UPSTREAM" || die "无法进入 $UPSTREAM"
setsid nohup "$PY" "$REPO_DIR/tools/run_official.py" "$UPSTREAM/train.py" \
  --config-name=train_diffusion_unet_lowdim_workspace \
  task=pusht_lowdim \
  obs_as_global_cond=False \
  task.env_runner.test_start_seed=4300000 \
  training.device=cuda:0 \
  logging.mode=disabled \
  hydra.run.dir="$RUN_DIR" \
  "$@" > "$LOG" 2>&1 < /dev/null &

echo "已在后台启动，pid=$!"
echo "日志: $LOG"
sleep 30
grep -aE "Resuming from checkpoint|number of parameters|Training epoch" "$LOG" | tail -5 || true
