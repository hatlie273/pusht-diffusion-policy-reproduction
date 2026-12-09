#!/usr/bin/env bash
# 在 checkpoint 边界优雅暂停训练。
#
# 为什么不能直接 kill：save_checkpoint 用异步线程 torch.save 直接覆盖
# latest.ckpt（无原子改名），在写盘瞬间被打断会得到截断的坏文件。
#
# 逻辑：等 epoch 落到 checkpoint_every 的倍数 -> 等 latest.ckpt 大小稳定
#       -> 试加载确认可读且 epoch 正确 -> 才发 SIGTERM。
#
# 用法：
#   bash pause-train.sh [输出目录] [checkpoint_every]
set -uo pipefail

ENV=/opt/miniforge3/envs/robodiff-gpu
export PATH=$ENV/bin:$PATH

D=${1:-$(ls -dt /root/pusht/upstream/data/outputs/*/* 2>/dev/null | head -1)}
EVERY=${2:-50}
CKPT="$D/checkpoints/latest.ckpt"

if [ ! -f "$CKPT" ]; then
  echo "找不到 $CKPT，无法定位 checkpoint 边界"
  exit 1
fi

echo "输出目录: $D"
echo "checkpoint 间隔: 每 $EVERY 个 epoch"

check() {
  python - "$CKPT" "$EVERY" <<'PY'
import sys, torch, dill
path, every = sys.argv[1], int(sys.argv[2])
try:
    p = torch.load(open(path, 'rb'), pickle_module=dill, weights_only=False)
except Exception as e:
    print(f'BAD 加载失败: {type(e).__name__}')
    sys.exit(1)
if 'epoch' not in p.get('pickles', {}):
    print('BAD 缺少 epoch 字段')
    sys.exit(1)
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
  check
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "已到达安全暂停点"
    break
  fi
  echo "尚未到达倍数为 $EVERY 的 epoch，等待"
  sleep 15
done

echo "=== 停止训练 ==="
pkill -TERM -f "/root/pusht/tools/run_official.py" 2>/dev/null
sleep 8
if pgrep -f "/root/pusht/tools/run_official.py" > /dev/null; then
  echo "SIGTERM 未退出，改用 SIGKILL"
  pkill -KILL -f "/root/pusht/tools/run_official.py" 2>/dev/null
  sleep 2
fi

echo "剩余进程: $(pgrep -f '/root/pusht/tools/run_official.py' | wc -l)"
echo "=== 确认可恢复 ==="
check
echo
echo "恢复命令（注意必须带 hydra.run.dir）："
echo "  cd /root/pusht/upstream && WANDB_MODE=disabled \\"
echo "  python /root/pusht/tools/run_official.py /root/pusht/upstream/train.py \\"
echo "    --config-name=train_diffusion_unet_lowdim_workspace task=pusht_lowdim \\"
echo "    obs_as_global_cond=False task.env_runner.test_start_seed=4300000 \\"
echo "    training.device=cuda:0 logging.mode=disabled \\"
echo "    hydra.run.dir=$D"
