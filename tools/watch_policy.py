"""训练期间的策略观察窗口（方案 C）。

每当 checkpoints/latest.ckpt 更新：
  第 1 遍：在 CPU 上跑推理，把动作序列录下来（不渲染，约 1-3 分钟）
  第 2 遍：用同样的种子和动作重放物理，10 fps 平滑播放（约 30 秒）

为什么要两遍：一次 predict_action 要跑 100 步扩散，CPU 上约 4-8 秒，
单遍循环会让画面「冻结几秒、闪 8 帧」。物理是确定性的，重放能保证
和第一遍完全同一条轨迹，画面则完全流畅。

全部在 CPU 上，限 3 线程，不占 GPU。

按键：Q 退出。
"""
import os
import sys
import time
import collections

os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('MKL_NUM_THREADS', '3')

import numpy as np
import pygame
import torch
import dill
import hydra

torch.set_num_threads(3)

from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import resolve_run_dir, resolve_ckpt
RUN_DIR = resolve_run_dir()
CKPT = resolve_ckpt(RUN_DIR, os.environ.get('WATCH_CKPT'))
# 每个 checkpoint 跑 3 个不同测试种子：既填满两次存档之间的空等，
# 也能看出策略是否只对某一个初始位姿有效
SEEDS = [int(x) for x in os.environ.get('WATCH_SEEDS', '4300000,4300001,4300002').split(',')]
N_OBS = 2
N_ACT = 8
MAX_STEPS = 300
FPS = 10

pygame.init()
_screen = pygame.display.set_mode((512, 512))
pygame.display.set_caption('watching policy ...')
# 立刻画一次：不绘制的话 WSLg 不会把窗口映射出来，看起来像"没启动"
_f = pygame.font.Font(None, 26)
_screen.fill((20, 22, 28))
_screen.blit(_f.render('starting watcher ...', True, (200, 210, 225)), (24, 240))
pygame.display.update()

kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()
env = PushTKeypointsEnv(legacy=True, render_size=96, render_action=False, **kp_kwargs)
env.seed(SEEDS[0])
env.reset()
goal_geom = pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
goal_area = goal_geom.area


def coverage():
    return pymunk_to_shapely(env.block, env.block.shapes).intersection(goal_geom).area / goal_area


_POLICY = None


def load_policy(path):
    """第一次建模型并载入权重；之后只 load_state_dict。

    原实现每次都重建 workspace（含 optimizer），并重复 torch.load 一个 1GB
    的 checkpoint，CPU 分配器不归还内存，RSS 会随 checkpoint 数增长。
    这里缓存模型对象，把常驻内存压到单个策略的大小。
    """
    global _POLICY
    import gc

    payload = torch.load(open(path, 'rb'), pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    epoch = int(dill.loads(payload['pickles']['epoch']))

    if _POLICY is None:
        cls = hydra.utils.get_class(cfg._target_)
        ws = cls(cfg, output_dir=RUN_DIR)
        _POLICY = ws.ema_model if cfg.training.use_ema else ws.model
        _POLICY.to(torch.device('cpu'))
        del ws
    # state_dict 里已包含 normalizer 的参数
    _POLICY.load_state_dict(payload['state_dicts']['ema_model' if cfg.training.use_ema else 'model'])
    _POLICY.eval()
    del payload
    gc.collect()
    return _POLICY, epoch


def rollout_actions(policy, epoch, seed):
    """第 1 遍：只算动作，不渲染。返回动作列表。"""
    env.seed(seed)
    obs = env.reset()
    Do = obs.shape[-1] // 2
    hist = collections.deque(maxlen=N_OBS)
    for _ in range(N_OBS):
        hist.append(obs[:Do])

    acts, chunk, k = [], None, N_ACT
    pygame.display.set_caption(f'epoch {epoch} seed {seed} | computing on CPU ...')
    for t in range(MAX_STEPS):
        if k >= N_ACT:
            obs_arr = np.stack(list(hist))[None].astype(np.float32)
            mask_arr = np.ones_like(obs_arr, dtype=bool)
            with torch.no_grad():
                out = policy.predict_action({'obs': torch.from_numpy(obs_arr),
                                             'obs_mask': torch.from_numpy(mask_arr)})
            chunk = out['action'][0].numpy()
            k = 0
        a = chunk[k]; k += 1
        obs, reward, done, info = env.step(a)
        hist.append(obs[:Do])
        acts.append(a.copy())
        if done:
            break
    return acts


def replay(acts, epoch, seed):
    """第 2 遍：同种子重放，10 fps 平滑渲染。返回最高覆盖率。"""
    env.seed(seed)
    obs = env.reset()
    best, last_cov = 0.0, 0.0
    clock = pygame.time.Clock()
    n = len(acts)
    for t, a in enumerate(acts):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                return None
        obs, reward, done, info = env.step(a)
        last_cov = coverage()
        best = max(best, last_cov)
        pygame.display.set_caption(
            f'epoch {epoch} seed {seed} | replay {t+1}/{n} | cov {last_cov:.3f} | best {best:.3f}')
        env.render(mode='human')
        clock.tick(FPS)
        if done:
            break
    return best


def main():
    print(f'观察窗口启动，监视 {CKPT}', flush=True)
    last_mtime = None
    last_epoch = None
    last_best = None
    while True:
        if not os.path.exists(CKPT):
            time.sleep(5)
            continue
        mtime = os.path.getmtime(CKPT)
        age = time.time() - mtime
        if mtime == last_mtime or age < 8:
            if last_best is not None:
                pygame.display.set_caption(
                    f'epoch {last_epoch}: best coverage {last_best:.3f} | waiting for next checkpoint ...')
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                    pygame.quit(); return
            time.sleep(5)
            continue
        try:
            policy, epoch = load_policy(CKPT)
        except Exception as e:
            print(f'  读取 checkpoint 失败（可能正在写盘），5 秒后重试: {type(e).__name__}', flush=True)
            time.sleep(5)
            continue

        pygame.display.set_caption(f'epoch {epoch} | weights loaded, computing ...')
        results = []
        quit_now = False
        for seed in SEEDS:
            t0 = time.time()
            acts = rollout_actions(policy, epoch, seed)
            t1 = time.time()
            print(f'=== epoch {epoch} seed {seed}: 推理完成 {len(acts)} 步 用时 {t1-t0:.1f}s ===', flush=True)
            best = replay(acts, epoch, seed)
            if best is None:
                quit_now = True
                break
            print(f'=== epoch {epoch} seed {seed}: 最高 coverage {best:.4f} '
                  f'({"SUCCESS" if best >= 0.95 else "fail"}) ===', flush=True)
            results.append((seed, best))
        if quit_now:
            print('用户退出', flush=True)
            break
        summary = '  '.join(f'{s}:{b:.2f}' for s, b in results)
        mean_best = sum(b for _, b in results) / max(1, len(results))
        print(f'>>> epoch {epoch} 汇总   mean coverage {mean_best:.4f}   [{summary}]', flush=True)
        last_mtime, last_epoch, last_best = mtime, epoch, mean_best
        del policy
    pygame.quit()


if __name__ == '__main__':
    main()
