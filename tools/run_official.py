"""在不修改 upstream 源码的前提下，用新版 torch 运行官方脚本。

唯一的适配：torch 2.6 起 `torch.load` 的 `weights_only` 默认值从 False 改成 True，
而官方 `eval.py` 与 workspace 的断点续训都直接用 `torch.load(..., pickle_module=dill)`
加载完整 checkpoint（里面含 cfg 等非张量对象），默认值变化会让加载直接失败。
这里只把默认值改回 False，不改动任何官方代码。

用法：
    python tools/run_official.py <官方脚本> [官方脚本的参数...]

例：
    python tools/run_official.py eval.py --checkpoint xxx.ckpt --output_dir out --device cuda:0
    python tools/run_official.py train.py --config-name=train_diffusion_unet_lowdim_workspace ...
"""
import runpy
import sys

import torch

_major = int(torch.__version__.split('.')[0])
if _major >= 2:
    _orig_load = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return _orig_load(*args, **kwargs)

    torch.load = _load
    # 某些代码路径走 torch.serialization.load
    if hasattr(torch, 'serialization') and hasattr(torch.serialization, 'load'):
        torch.serialization.load = _load
    print(f'[run_official] torch {torch.__version__}: weights_only 已恢复为 False', flush=True)
else:
    print(f'[run_official] torch {torch.__version__}: 无需适配', flush=True)

if len(sys.argv) < 2:
    raise SystemExit(__doc__)

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name='__main__')