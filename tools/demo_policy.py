"""用指定 checkpoint 实时演示策略效果。

GPU 空闲时单次扩散采样约几十毫秒，远小于 8 步的播放时间（0.8 秒），
所以可以直接边推理边渲染，画面连续。

种子从官方评测结果里挑：最高分、最低分和中间几个，便于对比"成功"与"失败"。
"""
import json
import os
import sys
import collections

os.environ.setdefault('OMP_NUM_THREADS', '2')

import numpy as np
import pygame
import torch
import dill
import hydra

from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import resolve_run_dir, resolve_ckpt

RUN_DIR = resolve_run_dir()
CKPT = resolve_ckpt(RUN_DIR, os.environ.get('DEMO_CKPT'),
                    name='epoch=0300-test_mean_score=0.962.ckpt')
EVAL_LOG = os.environ.get('DEMO_EVAL_LOG', '')
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
N_OBS, N_ACT, MAX_STEPS, FPS = 2, 8, 300, 10

# ---------- 选种子：按官方评测的实际得分排序 ----------
rewards = {}
if os.path.exists(EVAL_LOG):
    d = json.load(open(EVAL_LOG))
    rewards = {int(k.split('_')[-1]): v for k, v in d.items() if k.startswith('test/sim_max_reward_')}
ordered = sorted(rewards.items(), key=lambda kv: kv[1])
if ordered:
    picks = [ordered[-1], ordered[-2], ordered[len(ordered)//2], ordered[1], ordered[0]]
    picks = [(s, r) for s, r in picks]
else:
    picks = [(4300000 + i, float('nan')) for i in range(3)]

print(f'设备 {DEVICE}，checkpoint {os.path.basename(CKPT)}', flush=True)
print('播放种子:', [(s, round(r, 3)) for s, r in picks], flush=True)

pygame.init()
screen = pygame.display.set_mode((512, 512))
font = pygame.font.Font(None, 22)
pygame.display.set_caption('loading checkpoint ...')
screen.fill((20, 22, 28))
screen.blit(font.render('loading epoch 300 checkpoint ...', True, (210, 220, 235)), (20, 244))
pygame.display.update()

# ---------- 载入策略 ----------
payload = torch.load(open(CKPT, 'rb'), pickle_module=dill, weights_only=False)
cfg = payload['cfg']
cls = hydra.utils.get_class(cfg._target_)
ws = cls(cfg, output_dir=RUN_DIR)
ws.load_payload(payload)
policy = ws.ema_model if cfg.training.use_ema else ws.model
policy.to(DEVICE)
policy.eval()
EPOCH = int(dill.loads(payload['pickles']['epoch']))
del payload, ws
print(f'载入完成 epoch={EPOCH}', flush=True)

kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()
env = PushTKeypointsEnv(legacy=True, render_size=96, render_action=False, **kp_kwargs)
env.seed(4300000)
env.reset()
goal_geom = pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
goal_area = goal_geom.area
DT = 1.0 / env.sim_hz


def coverage():
    env.block.velocity = (0, 0)
    return pymunk_to_shapely(env.block, env.block.shapes).intersection(goal_geom).area / goal_area


def run_episode(seed, expect):
    env.seed(seed)
    obs = env.reset()
    Do = obs.shape[-1] // 2
    hist = collections.deque(maxlen=N_OBS)
    for _ in range(N_OBS):
        hist.append(obs[:Do])
    chunk, k = None, N_ACT
    best, cov, t = 0.0, 0.0, 0
    clock = pygame.time.Clock()
    while t < MAX_STEPS:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_q):
                return None
        if k >= N_ACT:
            obs_arr = np.stack(list(hist))[None].astype(np.float32)
            with torch.no_grad():
                out = policy.predict_action({
                    'obs': torch.from_numpy(obs_arr).to(DEVICE),
                    'obs_mask': torch.ones((1, N_OBS, Do), dtype=torch.bool, device=DEVICE)})
            chunk = out['action'][0].cpu().numpy()
            k = 0
        obs, reward, done, info = env.step(chunk[k]); k += 1
        hist.append(obs[:Do])
        cov = coverage()
        best = max(best, cov)
        t += 1
        pygame.display.set_caption(
            f'epoch {EPOCH} | seed {seed} (eval {expect:.2f}) | step {t}/{MAX_STEPS} | '
            f'cov {cov:.3f} | best {best:.3f}')
        env.render(mode='human')
        clock.tick(FPS)
        if done:
            break
    # 终态停留 1.2 秒
    for _ in range(int(FPS * 1.2)):
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_q):
                return None
        pygame.display.set_caption(
            f'epoch {EPOCH} | seed {seed} DONE | best coverage {best:.3f} '
            f'({"SUCCESS" if best >= 0.95 else "partial/fail"})')
        env.render(mode='human')
        clock.tick(FPS)
    return best


rnd = 0
while True:
    rnd += 1
    print(f'===== 第 {rnd} 轮 =====', flush=True)
    for seed, expect in picks:
        print(f'--- seed {seed} (官方评测 {expect:.3f}) ---', flush=True)
        got = run_episode(seed, expect)
        if got is None:
            print('退出', flush=True)
            pygame.quit()
            raise SystemExit
        print(f'    实测最高 coverage = {got:.4f}', flush=True)
