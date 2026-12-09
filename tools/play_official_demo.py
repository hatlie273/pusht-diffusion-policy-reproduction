"""在 WSLg 窗口里实时循环播放官方 Push-T 示教回合。

关键修复：直接改 body.position / body.angle 之后，几何计算会立刻正确，但
space.debug_draw() 读的是形状缓存里的世界坐标顶点，而这个缓存只在 space.step()
里刷新。所以必须补一次 step，否则窗口画面冻结（标题会跳、画面不动）。

做法：不重放物理（官方数据是旧版代码采的，重放会发散），而是把每一帧记录的
state 设进环境、补一次 step 刷新缓存，再渲染。

按键：Q 退出，空格暂停/继续。循环播放，直到按 Q。
"""
import hashlib
import os
import sys

import numpy as np
import pygame
import zarr

from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import UPSTREAM
ZP = os.environ.get('PUSHT_ZARR', os.path.join(UPSTREAM, 'data', 'pusht', 'pusht_cchi_v7_replay.zarr'))
SNAP_DIR = os.environ.get('SNAP_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'play-snapshots'))
FPS = 10

pygame.init()
pygame.display.set_mode((512, 512))
pygame.display.set_caption('Push-T official demos')
os.makedirs(SNAP_DIR, exist_ok=True)

z = zarr.open(ZP, mode='r')
ends = z['meta/episode_ends'][:]
starts = np.concatenate([[0], ends])
lens = np.diff(np.concatenate([[0], ends]))
states = z['data/state'][:]
ncon = z['data/n_contacts'][:, 0]
n_ep = len(ends)
ncont = np.array([ncon[starts[i]:ends[i]].sum() for i in range(n_ep)])

kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()
env = PushTKeypointsEnv(legacy=True, render_size=96, render_action=False, **kp_kwargs)
env.seed(0)
env.reset()
goal_geom = pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
goal_area = goal_geom.area
DT = 1.0 / env.sim_hz


def set_frame(st):
    """把记录位姿写入环境，并补一次 step 刷新形状缓存（否则渲染冻结）。"""
    ax, ay, bx, by, th = (float(st[0]), float(st[1]), float(st[2]),
                          float(st[3]), float(st[4]))
    env.agent.position = (ax, ay)
    env.block.angle = th
    env.block.position = (bx, by)
    # 清零速度，避免这一次 step 把方块推走
    env.block.velocity = (0.0, 0.0)
    env.block.angular_velocity = 0.0
    env.space.step(DT)


def coverage_now():
    return pymunk_to_shapely(env.block, env.block.shapes).intersection(goal_geom).area / goal_area


picks = [0, int(np.argmin(lens)), int(np.argsort(lens)[n_ep // 2]),
         int(np.argmax(lens)), int(np.argmax(ncont))]
labels = ['first', 'shortest', 'median', 'longest', 'most contacts']

print(f'循环播放：{list(zip(picks, labels))}', flush=True)
print('每 20 帧打印一次画面指纹，用来证明画布内容确实在变（而不是只有标题在变）', flush=True)

clock = pygame.time.Clock()
paused = False
quit_flag = False
round_idx = 0
frame_counter = 0
prev_fp = None


def pump_events():
    global quit_flag, paused
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            quit_flag = True
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_q:
                quit_flag = True
            elif event.key == pygame.K_SPACE:
                paused = not paused
    return quit_flag


while not quit_flag:
    round_idx += 1
    print(f'===== 第 {round_idx} 轮 =====', flush=True)
    for ep, lab in zip(picks, labels):
        if quit_flag:
            break
        T = ends[ep] - starts[ep]
        print(f'--- ep{ep} ({lab}) {T} 步 ---', flush=True)
        for t in range(T):
            if pump_events():
                break
            while paused and not quit_flag:
                pump_events()
                clock.tick(30)

            set_frame(states[starts[ep] + t])
            cov = coverage_now()
            pygame.display.set_caption(
                f'round {round_idx} | ep{ep} {lab} | t={t}/{T-1} | coverage={cov:.3f}')
            env.render(mode='human')

            # 可验证性：直接取画布像素算指纹，每 20 帧打印一次
            frame_counter += 1
            if frame_counter % 20 == 0:
                arr = pygame.surfarray.array3d(env.screen)
                fp = hashlib.md5(arr.tobytes()).hexdigest()[:10]
                changed = 'CHANGED' if fp != prev_fp else 'SAME'
                print(f'  frame {frame_counter:5d}  canvas_fingerprint={fp}  {changed}', flush=True)
                prev_fp = fp
                pygame.image.save(env.screen, os.path.join(SNAP_DIR, 'latest.png'))

            clock.tick(FPS)
        if quit_flag:
            break
        for _ in range(int(FPS * 0.8)):
            if pump_events():
                break
            env.render(mode='human')
            clock.tick(FPS)

print('播放结束', flush=True)
pygame.quit()
