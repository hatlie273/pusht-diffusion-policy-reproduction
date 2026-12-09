#!/usr/bin/env bash
# 用官方 eval.py 评测指定 checkpoint（官方脚本，未改一行）。
#
# 配置不是外部传入的，而是从 checkpoint 内部的 payload['cfg'] 还原，
# 所以「用哪个 checkpoint 就是哪套配置」，不会配错。
#
# 用法:
#   bash env/eval-gpu.sh <checkpoint.ckpt> [output_dir] [device]
#
#   例:
#     bash env/eval-gpu.sh /path/to/epoch=0550-test_mean_score=0.969.ckpt
#     bash env/eval-gpu.sh /path/to/ckpt.ckpt results/eval-mine cuda:0
#
# 注意: 50 个测试种子（4300000–4300049）来自 checkpoint 内部配置的
#       test_start_seed，不需要也不能在此指定。
#
# 环境变量: UPSTREAM / ENV_PREFIX / WORK_DIR / RESULTS_DIR
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_env; need_upstream

CKPT="${1:-}"
OUT="${2:-$RESULTS_DIR/eval-$(date +%Y%m%d-%H%M%S)}"
DEVICE="${3:-cuda:0}"

if [ -z "$CKPT" ]; then
  echo "用法: bash env/eval-gpu.sh <checkpoint.ckpt> [output_dir] [device]" >&2
  exit 2
fi
[ -f "$CKPT" ] || die "checkpoint 不存在: $CKPT"
case "$OUT" in /*) ;; *) OUT="$REPO_DIR/$OUT" ;; esac
if [ -e "$OUT" ]; then
  echo "输出目录已存在，改用带时间戳的新目录"
  OUT="${OUT}.$(date +%s)"
fi

cd "$UPSTREAM" || die "无法进入 $UPSTREAM"

date -Is
echo "checkpoint = $CKPT"
echo "output_dir = $OUT"
echo "device     = $DEVICE"
$PY -c "import torch;print('torch',torch.__version__,'| cuda',torch.cuda.is_available())"

$PY "$REPO_DIR/tools/run_official.py" "$UPSTREAM/eval.py" \
  --checkpoint "$CKPT" \
  --output_dir "$OUT" \
  --device "$DEVICE"

echo "eval_exit=$?"
echo "output_dir=$OUT"
echo "结果文件 = $OUT/eval_log.json"
date -Is
