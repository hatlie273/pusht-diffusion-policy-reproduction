#!/usr/bin/env bash
# 在 checkpoint 边界优雅暂停训练。
#
# 为什么不能直接 kill：save_checkpoint 用异步线程 torch.save 直接覆盖
# latest.ckpt（无原子改名），在写盘瞬间被打断会得到截断的坏文件。
#
# 逻辑：等 epoch 落到 checkpoint_every 的倍数 -> 等 latest.ckpt 大小稳定
#       -> 试加载确认可读且 epoch 正确 -> 才发 SIGTERM。
#
# 用法:
#   RUN_DIR=/path/to/outputs/... bash env/pause-train.sh [checkpoint_every]
#
# 环境变量: UPSTREAM / ENV_PREFIX / WORK_DIR
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_env

if [ -z "${RUN_DIR:-}" ]; then
  RUN_DIR="$(ls -dt "$UPSTREAM"/data/outputs/*/* 2>/dev/null | head -1)"
fi
[ -n "${RUN_DIR:-}" ] || die "找不到输出目录，请用 RUN_DIR=... 指定"

EVERY="${1:-50}"
CKPT="$RUN_DIR/checkpoints/latest.ckpt"
[ -f "$CKPT" ] || die "找不到 $CKPT，无法定位 checkpoint 边界"

echo "输出目录: $RUN_DIR"
echo "checkpoint 间隔: 每 $EVERY 个 epoch"

check() {
  "$PY" - "$CKPT" "$EVERY" <<'PY'
import sys, torch, dill
path, every = sys.argv[1], int(sys.argv[2])
try:
    p = torch.load(open(path, 'rb'), pickle_module=dill, weights_only=False)
except Exception as e:
    print(f'BAD 加载失败: {type(e).__name__}'); sys.exit(1)
if 'epoch' not in p.get('pickles', {}):
    print('BAD 缺少 epoch 字段'); sys.exit(1)
ep = dill.loads(p['pickles']['epoch'])
gs = dill.loads(p['pickles'].get('global_step', dill.dumps(-1)))
ok = (ep % every == 0)
print(f'{"OK" if ok else "WAIT"} epoch={ep} global_step={gs}')
sys.exit(0 if ok else 2)
PY
}

while true; do
  S1=$(stat -c %s "$CKPT" 2>/dev/null || echo 0)
  sleep 4
  S2=$(stat -c %s "$CKPT" 2>/dev/null || echo 0)
  if [ "$S1" != "$S2" ] || [ "$S2" -eq 0 ]; then
    echo "latest.ckpt 仍在写入（$S1 -> $S2），等待"
    continue
  fi
  check && break
  echo "尚未到达倍数为 $EVERY 的 epoch，等待"
  sleep 15
done

echo "=== 停止训练 ==="
PATTERN="$REPO_DIR/tools/run_official.py"
pkill -TERM -f "$PATTERN" 2>/dev/null
sleep 8
if pgrep -f "$PATTERN" > /dev/null; then
  echo "SIGTERM 未退出，改用 SIGKILL"
  pkill -KILL -f "$PATTERN" 2>/dev/null
  sleep 2
fi
echo "剩余进程: $(pgrep -f "$PATTERN" | wc -l)"

echo "=== 确认可恢复 ==="
check || true
echo
echo "恢复命令："
echo "  RUN_DIR=$RUN_DIR bash env/resume-train.sh"
