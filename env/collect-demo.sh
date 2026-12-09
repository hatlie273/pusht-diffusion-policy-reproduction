#!/usr/bin/env bash
# 启动一次人工遥操作采集（原项目 demo_pusht.py，未改一行）。
#
# 采集产物写到独立文件，绝不覆盖官方 pusht_cchi_v7_replay.zarr。
# 参数用官方默认：render_size=96、control_hz=10、render_action=False。
set -uo pipefail

ENV=/opt/miniforge3/envs/robodiff-gpu
export PATH=$ENV/bin:$PATH
export DISPLAY=:0
export XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir
cd /root/pusht/upstream

OUT=${1:-/root/pusht/data/demo_pusht_user.zarr}
LOG=${2:-/root/pusht/work/demo-collect.log}

mkdir -p /root/pusht/data /root/pusht/work

echo "输出: $OUT"
echo "日志: $LOG"
echo "DISPLAY=$DISPLAY"
python -c "import pygame;print('pygame', pygame.version.ver)"

setsid nohup python demo_pusht.py -o "$OUT" > "$LOG" 2>&1 < /dev/null &
echo "pid=$!"
sleep 6
echo "=== 启动 6 秒后的日志 ==="
grep -v -E "pkg_resources|Hello from the pygame|UserWarning" "$LOG" | tail -15
echo "=== zarr 是否已创建 ==="
ls -la "$OUT" 2>/dev/null || echo "尚未创建"
