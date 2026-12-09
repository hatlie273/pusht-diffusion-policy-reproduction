"""共用的路径解析，供 tools/ 下各脚本使用。

优先级：命令行参数 > 环境变量 > 自动探测
"""
import os
import glob

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.environ.get('UPSTREAM', os.path.join(REPO_DIR, 'upstream'))


def newest_run_dir(upstream=None):
    """返回 <upstream>/data/outputs/<日期>/<时间>_* 里最新的那个目录。"""
    up = upstream or UPSTREAM
    cands = glob.glob(os.path.join(up, 'data', 'outputs', '*', '*'))
    cands = [c for c in cands if os.path.isdir(os.path.join(c, 'checkpoints'))]
    if not cands:
        return None
    return max(cands, key=os.path.getmtime)


def resolve_run_dir(explicit=None):
    """显式路径 > WATCH_RUN_DIR 环境变量 > 最新输出目录。"""
    if explicit:
        return explicit
    env = os.environ.get('WATCH_RUN_DIR')
    if env:
        return env
    d = newest_run_dir()
    if d is None:
        raise SystemExit(
            f'找不到训练输出目录。请用 --run-dir 指定，或设置 WATCH_RUN_DIR。\n'
            f'（已在 {os.path.join(UPSTREAM, "data", "outputs")} 下查找）')
    return d


def resolve_ckpt(run_dir, explicit=None, name='latest.ckpt'):
    """checkpoint 路径：显式 > <run_dir>/checkpoints/<name>。"""
    if explicit:
        return explicit
    return os.path.join(run_dir, 'checkpoints', name)
