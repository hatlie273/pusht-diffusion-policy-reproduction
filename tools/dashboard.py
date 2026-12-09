"""训练进度看板（方案 A）。

从 logs.json.txt 读指标，打印当前状态、rollout 历史和与基线的比较。
--watch 模式下每 30 秒刷新一次（适合放在一个终端里长看）。

基线说明：同一后端（GPU）上用官方 checkpoint 50 回合测得 test_mean_score = 0.9155。
所以任何分数都应与 0.9155 比较，而不是发布值 0.969。
"""
import argparse
import json
import os
import sys
import time
import datetime

RUN_DIR = os.environ.get('WATCH_RUN_DIR',
    '/root/pusht/upstream/data/outputs/2026.12.09/09.57.46_train_diffusion_unet_lowdim_pusht_lowdim')
LOG = os.path.join(RUN_DIR, 'logs.json.txt')
GPU_BASELINE = 0.9155      # 官方 checkpoint 在同后端（GPU）的 50 回合成绩
PUBLISHED = 0.969          # 发布 checkpoint 文件名上的数值（不同后端，仅作参考）
TOTAL_EPOCHS = 5000


def read_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('{'):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def bar(v, width=28):
    n = int(max(0.0, min(1.0, v)) * width)
    return '█' * n + '·' * (width - n)


def render():
    rows = read_rows(LOG)
    if not rows:
        return '还没有指标（logs.json.txt 不存在或为空）'

    last = rows[-1]
    epoch = last.get('epoch', 0)
    step = last.get('global_step', 0)
    loss = last.get('train_loss', float('nan'))
    lr = last.get('lr', float('nan'))

    rollouts = [(r['epoch'], r['test/mean_score']) for r in rows if 'test/mean_score' in r]
    train_roll = [(r['epoch'], r['train/mean_score']) for r in rows if 'train/mean_score' in r]
    mse = [(r['epoch'], r['train_action_mse_error']) for r in rows if 'train_action_mse_error' in r]

    out = []
    out.append('=' * 74)
    out.append(f' 进度  epoch {epoch}/{TOTAL_EPOCHS}   global_step {step}   '
               f'{datetime.datetime.now().strftime("%H:%M:%S")}')
    out.append(f' train_loss {loss:.5f}                      lr {lr:.3e}')
    pct = 100.0 * epoch / TOTAL_EPOCHS
    out.append(f' [{bar(epoch/TOTAL_EPOCHS)}] {pct:5.1f}%')
    out.append('=' * 74)

    if rollouts:
        best = max(s for _, s in rollouts)
        out.append(' rollout 历史（每 50 轮，50 个测试种子 4300000+）')
        out.append(f'   {"epoch":>6} {"test_mean_score":>16} {"vs GPU 基线":>12} {"vs 发布值":>10}')
        for ep, s in rollouts:
            mark = ' ← best' if s == best else ''
            out.append(f'   {ep:>6} {s:>16.4f} {s-GPU_BASELINE:>+12.4f} {s-PUBLISHED:>+10.4f}{mark}')
        out.append(f'   最高 {best:.4f}  (GPU 基线 {GPU_BASELINE} / 发布值 {PUBLISHED})')
    else:
        out.append(' rollout 历史：尚无（第一次在 epoch 0）')

    if train_roll:
        out.append(' 训练种子回放（同批 6 个固定种子）')
        for ep, s in train_roll[-6:]:
            out.append(f'   epoch {ep:>5}  train_mean_score {s:.4f}')
    if mse:
        v = mse[-1][1]
        out.append(f' 训练集动作预测误差：MSE {v:.1f} px²  ≈ RMSE {v**0.5:.1f} px '
                   f'（未归一化像素空间；每 5 轮采样一次）')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--watch', action='store_true', help='每 30 秒刷新')
    ap.add_argument('--interval', type=float, default=30.0)
    a = ap.parse_args()
    if not a.watch:
        print(render())
        return
    try:
        while True:
            os.system('cls' if os.name == 'nt' else 'clear')
            print(render())
            time.sleep(a.interval)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
