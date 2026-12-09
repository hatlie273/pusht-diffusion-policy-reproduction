#!/usr/bin/env bash
# 一键启动交互式实时演示：训练好的策略在 Push-T 环境里现场操作，可随时重置随机初始状态。
#
# 用法:
#   bash env/live-demo.sh                        # 自动选 run 目录里分数最高的 checkpoint
#   bash env/live-demo.sh <checkpoint.ckpt>      # 指定 checkpoint
#   bash env/live-demo.sh <ckpt> --fps 5         # 其余参数透传给 tools/live_demo.py
#
# 需要图形显示：
#   - WSL2 + WSLg：无需设置，脚本自动补齐 DISPLAY / XDG_RUNTIME_DIR
#   - 原生 Linux：用当前 DISPLAY
#   - 纯 SSH：加 -d cpu 也不会出窗口，本脚本需要真实显示设备
#
# 环境变量: UPSTREAM / ENV_PREFIX / WATCH_RUN_DIR（见 env/_common.sh）
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_env; need_upstream

if [ -d /mnt/wslg ]; then
  export DISPLAY="${DISPLAY:-:0}"
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/mnt/wslg/runtime-dir}"
fi

CKPT="${1:-}"
if [ -n "$CKPT" ] && [ "${CKPT:0:2}" != "--" ]; then
  shift
else
  CKPT=""
fi

echo "解释器 : $PY"
echo "上游   : $UPSTREAM"
echo "run目录 : ${WATCH_RUN_DIR:-(自动取最新)}"
echo "窗口按键: [R] 随机重置  [N] 官方测试种子  [S] 重放  [Space] 暂停  [.] 单步  [K] 换ckpt  [P] 截图  [Q] 退出"
echo

exec "$PY" "$REPO_DIR/tools/live_demo.py" ${CKPT:+-c "$CKPT"} "$@"
