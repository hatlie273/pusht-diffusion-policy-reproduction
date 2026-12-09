"""实时交互演示：把训练好的策略放进 Push-T 环境现场跑，可随时重置随机初始状态。

窗口内按键（焦点需在窗口上）：
    R      换一个随机初始状态，立刻重新开跑
    N      按官方测试种子序列（4300000, 4300001, ...）取下一个
    S      重放当前种子（同种子不同采样噪声，结果会不同）
    Space  暂停 / 继续
    .      暂停时单步推进（按住可慢放）
    K      切换到同目录的下一个 checkpoint
    Q/Esc  退出

窗口底部 HUD 实时显示：种子、步数、当前覆盖率、本回合最高覆盖率、是否达成。

用法:
    python tools/live_demo.py                       # 自动取最新 run 的 best checkpoint
    python tools/live_demo.py -c /path/to/x.ckpt    # 指定 checkpoint
    python tools/live_demo.py --run-dir /path/to/outputs/xxx -d cpu

不需要 GPU：自动检测，无 CUDA 时退回 CPU（推理慢但仍可跑）。
"""
import argparse
import collections
import glob
import os
import random
import re
import sys

os.environ.setdefault('OMP_NUM_THREADS', '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pygame
import torch
import dill
import hydra

from _paths import resolve_run_dir, resolve_ckpt, UPSTREAM
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely

N_OBS, N_ACT = 2, 8
HUD_H = 74               # 底部信息条高度（px）
SUCCESS = 0.95          # coverage 达到即视为成功（与官方判定一致）


# ---------------------------------------------------------------- 策略加载
def list_checkpoints(run_dir):
    """列出 run 目录里按 epoch 排序的 topk checkpoint（不含 latest）。"""
    pat = os.path.join(run_dir, 'checkpoints', 'epoch=*test_mean_score=*.ckpt')
    out = []
    for p in glob.glob(pat):
        m = re.search(r'epoch=(\d+)', os.path.basename(p))
        if m:
            out.append((int(m.group(1)), p))
    out.sort()
    return [p for _, p in out]


def load_policy(ckpt, device, run_dir):
    payload = torch.load(open(ckpt, 'rb'), pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    ws = cls(cfg, output_dir=run_dir)
    ws.load_payload(payload)
    policy = ws.ema_model if cfg.training.use_ema else ws.model
    policy.to(device)
    policy.eval()
    epoch = int(dill.loads(payload['pickles']['epoch']))
    del payload, ws
    return policy, epoch


# ---------------------------------------------------------------- 单回合
class Episode:
    def __init__(self, env, goal_geom, goal_area):
        self.env = env
        self.goal_geom = goal_geom
        self.goal_area = goal_area

    def reset(self, policy, seed, device):
        self.seed = seed
        self.env.seed(seed)
        self.obs = self.env.reset()
        Do = self.obs.shape[-1] // 2
        self.Do = Do
        self.hist = collections.deque(maxlen=N_OBS)
        for _ in range(N_OBS):
            self.hist.append(self.obs[:Do])
        self.k = N_ACT
        self.chunk = None
        self.t = 0
        self.best = 0.0
        self.cov = 0.0
        self.done = False
        self.success_at = None

    def coverage(self):
        self.env.block.velocity = (0, 0)
        return pymunk_to_shapely(self.env.block, self.env.block.shapes) \
            .intersection(self.goal_geom).area / self.goal_area

    def step(self, policy, device, max_steps):
        if self.done:
            return
        if self.k >= N_ACT:
            obs_arr = np.stack(list(self.hist))[None].astype(np.float32)
            with torch.no_grad():
                out = policy.predict_action({
                    'obs': torch.from_numpy(obs_arr).to(device),
                    'obs_mask': torch.ones((1, N_OBS, self.Do),
                                           dtype=torch.bool, device=device)})
            self.chunk = out['action'][0].cpu().numpy()
            self.k = 0
        self.obs, _reward, done, _info = self.env.step(self.chunk[self.k])
        self.k += 1
        self.hist.append(self.obs[:self.Do])
        self.t += 1
        self.cov = self.coverage()
        if self.cov > self.best:
            self.best = self.cov
        if self.cov >= SUCCESS and self.success_at is None:
            self.success_at = self.t
        if done or self.t >= max_steps:
            self.done = True


# ---------------------------------------------------------------- 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--ckpt', default=None, help='checkpoint 路径')
    ap.add_argument('--run-dir', default=None, help='训练输出目录（用于还原 cfg）')
    ap.add_argument('-d', '--device', default=None, help='cuda:0 / cpu，默认自动')
    ap.add_argument('--fps', type=int, default=10, help='播放帧率，默认 10（与训练 control_hz 一致）')
    ap.add_argument('--max-steps', type=int, default=300, help='每回合步数上限')
    ap.add_argument('--seed', type=int, default=None, help='首个回合种子')
    ap.add_argument('--hold', type=float, default=1.5, help='回合结束后停留秒数')
    ap.add_argument('--snapshot-out', default=None, help='在第 N 帧自动存一张 PNG（用于文档/CI 验证）')
    ap.add_argument('--snapshot-at', type=int, default=30, help='自动快照的帧号')
    args = ap.parse_args()

    device = torch.device(args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    run_dir = resolve_run_dir(args.run_dir)

    # 默认取 run 目录里 test_mean_score 最高的 checkpoint（文件名自带该分数）
    ckpt = args.ckpt
    if not ckpt:
        cands = list_checkpoints(run_dir)
        if cands:
            def _score(p):
                m = re.search(r'test_mean_score=([0-9]+(?:\.[0-9]+)?)', os.path.basename(p))
                return float(m.group(1)) if m else -1.0
            ckpt = max(cands, key=_score)
        else:
            ckpt = resolve_ckpt(run_dir, None, name='latest.ckpt')

    pygame.init()
    WIN_W, WIN_H = 512, 512 + HUD_H
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    font = pygame.font.Font(None, 20)
    small = pygame.font.Font(None, 17)
    pygame.display.set_caption('loading checkpoint ...')
    screen.fill((18, 20, 26))
    screen.blit(font.render('loading checkpoint ...', True, (210, 220, 235)), (16, 246))
    pygame.display.flip()

    print(f'设备 {device}', flush=True)
    print(f'run 目录 {run_dir}', flush=True)
    print(f'checkpoint {ckpt}', flush=True)
    policy, epoch = load_policy(ckpt, device, run_dir)
    print(f'载入完成 epoch={epoch}', flush=True)

    ckpts = list_checkpoints(run_dir)
    ci = ckpts.index(ckpt) if ckpt in ckpts else -1

    kp = PushTKeypointsEnv.genenerate_keypoint_manager_params()
    env = PushTKeypointsEnv(legacy=True, render_size=96, render_action=False, **kp)
    env.render_size = 512      # 仅为画面清晰；keypoint/state 观测与此无关
    env.seed(0)
    env.reset()
    goal_geom = pymunk_to_shapely(env._get_goal_pose_body(env.goal_pose), env.block.shapes)
    goal_area = goal_geom.area
    ep = Episode(env, goal_geom, goal_area)

    # 官方测试种子序列，用于 N 键
    test_seed_base = 4300000
    n_idx = 0
    seed = args.seed if args.seed is not None else random.randrange(0, 2_000_000)
    ep.reset(policy, seed, device)

    pause = False
    hold = 0
    clock = pygame.time.Clock()
    step_once = False
    running = True
    n_done = 0
    n_success = 0
    n_frame = 0
    snapshot_done = False

    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                # WSLg / 无窗口管理器的环境下，窗口重建或失焦会误报 QUIT。
                # 显示仍有效时忽略它，只认 Q / Esc 退出。
                if pygame.display.get_init() and pygame.display.get_surface() is not None:
                    print('    忽略一次误报的 QUIT（显示仍有效）', flush=True)
                else:
                    print('    显示已失效，退出', flush=True)
                    running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif e.key == pygame.K_r:
                    seed = random.randrange(0, 2_000_000)
                    ep.reset(policy, seed, device)
                    hold = 0
                    print(f'--- [R] 随机种子 {seed} ---', flush=True)
                elif e.key == pygame.K_n:
                    seed = test_seed_base + n_idx
                    n_idx += 1
                    ep.reset(policy, seed, device)
                    hold = 0
                    print(f'--- [N] 官方测试种子 {seed} ---', flush=True)
                elif e.key == pygame.K_s:
                    ep.reset(policy, ep.seed, device)
                    hold = 0
                    print(f'--- [S] 重放种子 {ep.seed} ---', flush=True)
                elif e.key == pygame.K_SPACE:
                    pause = not pause
                elif e.key in (pygame.K_PERIOD, pygame.K_RIGHT):
                    if pause:
                        step_once = True
                elif e.key == pygame.K_p:
                    snap = os.path.join(os.path.dirname(run_dir), 'live-snapshot.png')
                    snap = os.environ.get('LIVE_SNAPSHOT', snap)
                    try:
                        pygame.image.save(env.window, snap)
                        print(f'    快照已保存: {snap}', flush=True)
                    except Exception as ex:
                        print(f'    快照失败: {ex}', flush=True)
                elif e.key == pygame.K_k:
                    if len(ckpts) > 1:
                        ci = (ci + 1) % len(ckpts) if ci >= 0 else 0
                        policy, epoch = load_policy(ckpts[ci], device, run_dir)
                        ep.reset(policy, ep.seed, device)
                        hold = 0
                        print(f'--- [K] 切换 checkpoint epoch={epoch} ---', flush=True)

        # 推进
        if ep.done:
            if hold == 0:
                n_done += 1
                ok = ep.success_at is not None
                if ok:
                    n_success += 1
                print(f'    结果: 最高覆盖 {ep.best:.4f} '
                      f'{"成功@step%d" % ep.success_at if ok else "未达成"} '
                      f'| 累计 {n_success}/{n_done}', flush=True)
            hold += 1
            if hold >= int(args.hold * args.fps):
                seed = random.randrange(0, 2_000_000)
                ep.reset(policy, seed, device)
                hold = 0
                print(f'--- 自动下一个随机种子 {seed} ---', flush=True)
        elif not pause:
            ep.step(policy, device, args.max_steps)
        elif step_once:
            ep.step(policy, device, args.max_steps)
            step_once = False

        # 渲染：环境给 rgb_array（此时为 512x512），画在窗口上半部分，HUD 占据下方
        frame = env.render(mode='rgb_array')
        surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        if surf.get_size() != (512, 512):
            surf = pygame.transform.scale(surf, (512, 512))
        screen.blit(surf, (0, 0))
        win = screen
        if True:
            band = pygame.Surface((512, HUD_H), pygame.SRCALPHA)
            band.fill((16, 18, 24, 255))
            win.blit(band, (0, 512))
            status = 'PAUSED' if pause else ('DONE' if ep.done else 'RUNNING')
            ok = ep.success_at is not None
            c1 = (120, 240, 140) if ok else (238, 238, 248)
            lines = [
                (f'epoch {epoch}   seed {ep.seed}   step {ep.t}/{args.max_steps}   {status}', c1),
                (f'coverage {ep.cov:.3f}   best {ep.best:.3f}   '
                 + (f'SUCCESS @ step {ep.success_at}' if ok else 'not reached 0.95'), c1),
                (f'episodes {n_success}/{n_done}    [R] random  [N] test seed  [S] replay  '
                 f'[Space] pause  [.] step  [K] ckpt  [Q] quit', (192, 202, 216)),
            ]
            for i, (txt, col) in enumerate(lines):
                win.blit(small.render(txt, True, col), (8, 512 + 4 + i * 22))
            pygame.display.flip()   # 必须整屏刷新：只刷新 HUD 条会让场景区永远黑屏
            pygame.display.set_caption(
                f'epoch {epoch} | seed {ep.seed} | step {ep.t}/{args.max_steps} | '
                f'best {ep.best:.3f}' + ('  SUCCESS' if ok else ''))
        n_frame += 1
        if args.snapshot_out and not snapshot_done and n_frame >= args.snapshot_at:
            try:
                pygame.image.save(win, args.snapshot_out)
                print(f'    自动快照已保存: {args.snapshot_out}', flush=True)
            except Exception as ex:
                print(f'    自动快照失败: {ex}', flush=True)
            snapshot_done = True
        clock.tick(args.fps)

    pygame.quit()
    print(f'\n退出。本会话共 {n_done} 回合，成功 {n_success} 次'
          f'（成功率 {n_success / n_done:.1%}）' if n_done else '\n退出（未完成任何回合）', flush=True)


if __name__ == '__main__':
    main()
