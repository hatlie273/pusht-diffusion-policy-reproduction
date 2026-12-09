#!/usr/bin/env bash
# 启动一次人工遥操作采集（官方 demo_pusht.py，未改一行）。
#
# 采集产物写到独立文件，绝不覆盖官方 pusht_cchi_v7_replay.zarr。
# 参数用官方默认：render_size=96、control_hz=10、render_action=False。
#
# 需要图形显示：
#   - WSL2 + WSLg：DISPLAY 通常自动为 :0，无需设置
#   - 原生 Linux：直接用当前 DISPLAY
#   - 无显示器：本脚本无法采集（teleop 需要鼠标）
#
# 用法:
#   bash env/collect-demo.sh [输出 zarr 路径] [日志路径]
#
# 操作：鼠标移到蓝色圆点 30px 内接管；空格暂停；R 重试；Q 退出。
#
# 环境变量: UPSTREAM / ENV_PREFIX / WORK_DIR
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_env; need_upstream

OUT="${1:-$REPO_DIR/data/demo_pusht_user.zarr}"
LOG="${2:-$WORK_DIR/demo-collect.log}"
mkdir -p "$(dirname "$OUT")" "$WORK_DIR"

# WSLg 环境下补齐全套变量；原生 Linux 不覆盖已有值
if [ -d /mnt/wslg ]; then
  export DISPLAY="${DISPLAY:-:0}"
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/mnt/wslg/runtime-dir}"
fi

echo "输出:    $OUT"
echo "日志:    $LOG"
echo "DISPLAY=$DISPLAY"
$PY -c "import pygame;print('pygame', pygame.version.ver)"

cd "$UPSTREAM" || die "无法进入 $UPSTREAM"
setsid nohup "$PY" demo_pusht.py -o "$OUT" > "$LOG" 2>&1 < /dev/null &
echo "pid=$!"
sleep 6
echo "=== 启动 6 秒后的日志 ==="
grep -av -E "pkg_resources|Hello from the pygame|UserWarning" "$LOG" | tail -15 || true
echo "=== zarr 是否已创建 ==="
ls -la "$OUT" 2>/dev/null || echo "尚未创建"
