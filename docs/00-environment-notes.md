# 运行环境现状与阻碍

日期：2026-12-09。以下全部为本机实测，未运行官方训练或推理。

## 主机事实

| 项 | 值 | 来源 |
|---|---|---|
| 系统 | Windows 11 家庭版 中文版，10.0.26200 | Win32_OperatingSystem |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB | nvidia-smi |
| GPU 算力 | **12.0（sm_120，Blackwell）** | `nvidia-smi --query-gpu=compute_cap` |
| 驱动 | 617.42 | nvidia-smi |
| HypervisorPresent | True | Win32_ComputerSystem |
| 当前进程管理员 | 否（IsUserAnAdmin=0） | shell32 |

## WSL 进展

1. `wsl --status` 退出码 50：未安装 WSL。原文见 `wsl-status.txt`。
2. `wsl --install --distribution Ubuntu-20.04 --no-launch --web-download` 退出码 1，日志 `wsl-install.txt`。
3. `wsl --install --no-distribution` 退出码 1，日志 `wsl-platform-install.txt`。
4. 提升权限后执行同一命令，输出 **“已禁止(403)”**，日志 `wsl-admin-install.txt`。这是微软下载源被网络策略拒绝，不是权限问题。
5. 改走系统功能路线：以管理员权限执行 `enable-wsl-features.cmd`，通过 DISM 启用
   - `Microsoft-Windows-Subsystem-Linux`
   - `VirtualMachinePlatform`
   
   两个功能均报告“操作成功完成”，DISM 返回 **3010 = 需要重启**。日志 `wsl-features.log` / `wsl-features.utf8.txt`。

**结论：两个必需功能已启用，但必须重启系统才生效。当前尚未安装任何 Linux 发行版。**

补充说明：中途曾尝试下载 microsoft/WSL 3.0.5 MSI，但当时命令里使用的 SHA256 是我凭空填写的、并非来自官方发布元数据；该下载也未完成。此路线已放弃，文件已删除（未使用、未安装）。重启后仍应优先用系统自带 WSL 或官方渠道获取发行版。

## 关键兼容性问题：官方固定依赖无法驱动此 GPU

- 官方 `upstream/conda_environment.yaml` 固定 `pytorch=1.12.1` + `cudatoolkit=11.6`。
- 该构建的 CUDA 内核只覆盖到 Ampere（sm_86）一代，**不含 sm_120 内核**。
- 本机 GPU 算力实测为 12.0，属于 Blackwell。用 1.12.1+cu116 尝试 `cuda:0` 时会遇到 “no kernel image is available for execution on the device” 一类错误。
- 已验证：`https://download.pytorch.org/whl/cu128/torch/` 提供 Windows 轮子，版本从 **2.7.1+cu128 到 2.9.1+cu128**。即 Blackwell 支持需要 CUDA 12.8 及相应 PyTorch。

因此：**在这台笔记本上“原封不动照装官方 conda 环境并跑 GPU”是不可行的**，这不是配置失误，而是硬件代际问题。

## 三条可选路线

### A. WSL2 + 官方固定环境，CPU 运行
- 代码、配置、算法零改动，环境版本完全对齐官方。
- 训练极慢：发布配置为 5000 epochs、batch 256、网络含 1024 通道。CPU 上不具备实用性，只适合做链路与时序正确性验证（smoke test）。
- 优点：除设备外几乎无适配，适合先验证“代码在这个 commit 上确实能跑”。

### B. WSL2 + 官方代码 + 新版 PyTorch（CUDA 12.8）
- 算法代码、配置、数据、评测不变；仅替换深度学习框架版本。
- 必须记录为**依赖适配**，不能声称是完全一致的环境复现。
- 风险点需实测：`diffusers` 旧版调度器 API、`torch.load` 默认 `weights_only` 变化、`numpy`/`scipy` 版本、`pytorch3d`（低维 Push-T 路线不需要）。

### C. 官方 Colab notebook
- 作者提供 state-based notebook。Colab 常见 T4 为 sm_75，官方 1.12 环境可正常使用 CUDA。
- 最接近官方环境的 GPU 路径，但受配额与运行时长限制，且数据与产物不在本机。

## 尚未执行

- 未重启系统。
- 未安装 Ubuntu 发行版。
- 未创建 conda/mamba 环境。
- 未下载官方 Push-T zarr 数据集与 checkpoint。
- 未运行任何官方脚本。