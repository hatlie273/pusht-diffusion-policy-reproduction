# 来源与许可说明

## 本仓库内容

本仓库只包含**复现过程、脚本、分析文档与评测结果**，不包含：

- 上游源码（`real-stanford/diffusion_policy`）
- 数据集（`pusht.zip`，约 31 MB）
- 模型权重（`epoch=0550-…ckpt` 约 1 GB、本次训练产出的 checkpoint 约 1 GB/个）

上游源码请按 [README.md](README.md) 阶段 0 克隆到固定 commit `5ba07ac6661db573af695b419a7947ecb704690f`；数据与官方权重请从 `https://diffusion-policy.cs.columbia.edu/` 下载。

## 上游

- 论文：Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, Shuran Song.
  *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*. RSS 2023.
- 代码：https://github.com/real-stanford/diffusion_policy — **MIT License**

本仓库中的 `tools/` 与 `env/` 是为在不修改上游的前提下运行官方代码而写的适配层；上游源码在本复现中**一行未改**（`git status --porcelain` 为空）。

## Push-T 环境

Push-T 任务改编自 IBC（Implicit Behavioral Cloning）：

- 论文：Pete Florence et al. *Implicit Behavioral Cloning*. CoRL 2021.
- 代码：https://github.com/google-research/ibc

## 数据与权重

`pusht_cchi_v7_replay.zarr` 与官方 checkpoint 由原论文作者发布，版权归原作者，遵循其发布页说明。

## 本仓库原创部分

`docs/`、`README.md`、`REPORT.md`、`env/`、`tools/` 与本复现产出的 `results/`、`figures/` 由本次复现工作生成。

若需引用本复现，请同时引用原论文。
