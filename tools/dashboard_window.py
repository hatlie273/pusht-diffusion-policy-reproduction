"""训练进度看板（pygame 窗口版）。

每 2 秒重读 logs.json.txt 并重绘，直接显示在桌面上。
标签用英文：ubuntu-base 镜像没有中文字体，pygame 只带一个 ASCII 默认字体。

按键：Q 退出。
"""
import json
import os
import sys
import time
import datetime

import pygame

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import resolve_run_dir
RUN_DIR = resolve_run_dir()
LOG = os.path.join(RUN_DIR, 'logs.json.txt')
SHOT = os.environ.get('DASHBOARD_SHOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'dashboard-shot.png'))
GPU_BASELINE = 0.9155
PUBLISHED = 0.969
TOTAL_EPOCHS = 5000
SEC_PER_EPOCH = 12.5      # 实测值（含 rollout 摊薄）
REFRESH = 2.0

W, H = 1000, 660
BG = (18, 20, 26)
FG = (226, 232, 240)
DIM = (140, 152, 170)
ACC = (90, 170, 255)
GOOD = (110, 200, 140)
WARN = (240, 180, 90)

pygame.init()
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption('training dashboard')
f_big = pygame.font.Font(None, 34)
f_mid = pygame.font.Font(None, 24)
f_small = pygame.font.Font(None, 20)


def read():
    rows = []
    if not os.path.exists(LOG):
        return rows
    with open(LOG, 'rb') as f:
        for line in f:
            line = line.strip()
            if line.startswith(b'{'):
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def draw():
    rows = read()
    screen.fill(BG)
    y = 14
    screen.blit(f_big.render('Diffusion Policy  /  Push-T lowdim  /  training dashboard', True, FG), (18, y))
    y += 42

    if not rows:
        screen.blit(f_mid.render('waiting for logs.json.txt ...', True, WARN), (18, y))
        pygame.display.update()
        return

    last = rows[-1]
    epoch = last.get('epoch', 0)
    step = last.get('global_step', 0)
    loss = last.get('train_loss', float('nan'))
    lr = last.get('lr', float('nan'))
    rollouts = [(r['epoch'], r['test/mean_score']) for r in rows if 'test/mean_score' in r]
    mse = [r['train_action_mse_error'] for r in rows if 'train_action_mse_error' in r]

    screen.blit(f_mid.render(f'epoch {epoch} / {TOTAL_EPOCHS}      global_step {step}', True, ACC), (18, y))
    screen.blit(f_mid.render(datetime.datetime.now().strftime('%H:%M:%S'), True, DIM), (W - 110, y))
    y += 28
    screen.blit(f_small.render(f'train_loss {loss:.5f}      lr {lr:.3e}', True, FG), (18, y))
    y += 26

    # 进度条
    frac = min(1.0, epoch / TOTAL_EPOCHS)
    bx, by, bw, bh = 18, y, W - 200, 18
    pygame.draw.rect(screen, (48, 52, 62), (bx, by, bw, bh), border_radius=4)
    pygame.draw.rect(screen, ACC, (bx, by, int(bw * frac), bh), border_radius=4)
    screen.blit(f_small.render(f'{frac*100:.1f}%', True, FG), (bx + bw + 12, by + 1))
    y += 34

    eta = (TOTAL_EPOCHS - epoch) * SEC_PER_EPOCH / 3600.0
    screen.blit(f_small.render(f'measured 12.5 s/epoch  ->  approx {eta:.1f} h remaining', True, DIM), (18, y))
    y += 30

    # rollout 表
    screen.blit(f_mid.render('rollout every 50 epochs   (50 test seeds 4300000+)', True, FG), (18, y))
    y += 26
    cols = [(24, 'epoch'), (150, 'test_mean_score'), (330, 'vs GPU baseline 0.9155'), (600, 'vs published 0.969')]
    for cx, name in cols:
        screen.blit(f_small.render(name, True, DIM), (cx, y))
    y += 22
    pygame.draw.line(screen, (60, 66, 78), (18, y), (W - 18, y))
    y += 6

    best = max((s for _, s in rollouts), default=None)
    shown = rollouts[-8:]
    for ep, s in shown:
        mark = '  <-- best' if best is not None and s == best else ''
        d1 = s - GPU_BASELINE
        c1 = GOOD if d1 >= 0 else WARN
        screen.blit(f_small.render(f'{ep:>6}', True, FG), (30, y))
        screen.blit(f_small.render(f'{s:.4f}', True, FG), (150, y))
        screen.blit(f_small.render(f'{d1:+.4f}', True, c1), (330, y))
        screen.blit(f_small.render(f'{s-PUBLISHED:+.4f}', True, DIM), (600, y))
        if mark:
            screen.blit(f_small.render(mark, True, GOOD), (760, y))
        y += 22

    if len(rollouts) > len(shown):
        screen.blit(f_small.render(f'(showing last 8 of {len(rollouts)})', True, DIM), (30, y))
        y += 22

    y += 6
    if mse:
        v = mse[-1]
        screen.blit(f_small.render(
            f'train action-pred error: MSE {v:.0f} px^2  ~ RMSE {v**0.5:.1f} px  (unnormalised)', True, FG), (18, y))
        y += 24

    screen.blit(f_small.render('trained on 90/206 episodes  |  compare against GPU baseline, not 0.969', True, DIM), (18, H - 26))
    pygame.display.update()


shot_t = 0.0
running = True
while running:
    for e in pygame.event.get():
        if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_q):
            running = False
    draw()
    now = time.time()
    if now - shot_t > 5:
        pygame.image.save(screen, SHOT)
        shot_t = now
    time.sleep(REFRESH)
pygame.quit()
