"""链路自检：用官方 checkpoint 跑少量回合，验证推理链路可用。

定位：这是**自检工具**，不是官方评测。它不改动 upstream 任何文件，
只是复用 eval.py 的加载逻辑，把回合数临时改小以便在 CPU 上快速确认链路。
真正的官方数字必须由 upstream/eval.py 在同一 checkpoint 上跑完整 50 回合得到。
"""
import sys
import os
import json
import pathlib
import argparse

sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import torch
import dill
import hydra
import wandb
from diffusion_policy.workspace.base_workspace import BaseWorkspace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--checkpoint', required=True)
    ap.add_argument('-o', '--output_dir', required=True)
    ap.add_argument('-d', '--device', default='cpu')
    ap.add_argument('-n', '--n_test', type=int, default=1)
    ap.add_argument('--n_test_vis', type=int, default=1)
    ap.add_argument('--max_steps', type=int, default=None)
    args = ap.parse_args()

    pathlib.Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print(f'[1/6] loading checkpoint: {args.checkpoint}', flush=True)
    payload = torch.load(open(args.checkpoint, 'rb'), pickle_module=dill)
    cfg = payload['cfg']
    print(f'      cfg._target_ = {cfg._target_}', flush=True)
    print(f'      obs_as_global_cond = {cfg.policy.obs_as_global_cond}', flush=True)
    print(f'      obs_as_local_cond  = {cfg.policy.obs_as_local_cond}', flush=True)
    print(f'      policy.input_dim   = {cfg.policy.model.input_dim}', flush=True)
    print(f'      global_cond_dim    = {cfg.policy.model.global_cond_dim}', flush=True)
    print(f'      n_obs_steps        = {cfg.n_obs_steps}', flush=True)
    print(f'      n_action_steps     = {cfg.n_action_steps}', flush=True)
    print(f'      horizon            = {cfg.horizon}', flush=True)
    print(f'      use_ema            = {cfg.training.use_ema}', flush=True)
    print(f'      dataset.zarr_path  = {cfg.task.dataset.zarr_path}', flush=True)

    print('[2/6] instantiating workspace', flush=True)
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=args.output_dir)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    print('[3/6] selecting policy (ema)', flush=True)
    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model
    device = torch.device(args.device)
    policy.to(device)
    policy.eval()
    n_params = sum(p.numel() for p in policy.parameters())
    print(f'      device={device}  params={n_params:,}', flush=True)

    print('[4/6] shrinking runner for smoke test', flush=True)
    cfg.task.env_runner.n_test = args.n_test
    cfg.task.env_runner.n_test_vis = args.n_test_vis
    if args.max_steps is not None:
        cfg.task.env_runner.max_steps = args.max_steps
    print(f'      n_test={cfg.task.env_runner.n_test} '
          f'n_test_vis={cfg.task.env_runner.n_test_vis} '
          f'max_steps={cfg.task.env_runner.max_steps} '
          f'fps={cfg.task.env_runner.fps}', flush=True)

    print('[5/6] instantiating env_runner', flush=True)
    env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=args.output_dir)

    print('[6/6] running', flush=True)
    runner_log = env_runner.run(policy)

    json_log = dict()
    for key, value in runner_log.items():
        if isinstance(value, wandb.sdk.data_types.video.Video):
            json_log[key] = value._path
        else:
            json_log[key] = value
    out_path = os.path.join(args.output_dir, 'smoke_log.json')
    json.dump(json_log, open(out_path, 'w'), indent=2, sort_keys=True)
    print('=== RESULT ===')
    print(json.dumps(json_log, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()