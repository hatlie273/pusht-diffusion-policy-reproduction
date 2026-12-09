#!/usr/bin/env bash
# 共用路径与解释器解析。所有脚本 source 本文件，避免写死绝对路径。
#
# 可由环境变量覆盖：
#   UPSTREAM   上游 diffusion_policy 仓库位置（默认 <repo>/upstream）
#   ENV_PREFIX conda 环境前缀（默认 /opt/miniforge3/envs/robodiff-gpu）
#   WORK_DIR   本仓库的临时/日志目录（默认 <repo>/work）
#   RESULTS_DIR 结果输出目录（默认 <repo>/results）

# 若被 source，$0 不是本文件，用 BASH_SOURCE
_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$_COMMON_DIR/.." && pwd)"

UPSTREAM="${UPSTREAM:-$REPO_DIR/upstream}"
ENV_PREFIX="${ENV_PREFIX:-/opt/miniforge3/envs/robodiff-gpu}"
WORK_DIR="${WORK_DIR:-$REPO_DIR/work}"
RESULTS_DIR="${RESULTS_DIR:-$REPO_DIR/results}"

PY="$ENV_PREFIX/bin/python"
export PATH="$ENV_PREFIX/bin:$PATH"
export WANDB_MODE=disabled

mkdir -p "$WORK_DIR" "$RESULTS_DIR" 2>/dev/null || true

die() { echo "错误: $*" >&2; exit 1; }

need_env() {
  [ -x "$PY" ] || die "找不到解释器 $PY。请设置 ENV_PREFIX 指向你的 conda 环境（当前 ENV_PREFIX=$ENV_PREFIX）"
}

need_upstream() {
  [ -f "$UPSTREAM/train.py" ] || die "在 $UPSTREAM 里找不到 train.py。请把官方仓库克隆到该位置，或用环境变量 UPSTREAM=... 指定"
}
