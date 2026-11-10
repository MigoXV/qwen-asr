#!/usr/bin/env bash
# 当前 910B 运行栈；安装与启动材料均在本仓库内。
set -eo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/scripts/env_ascend_291.sh"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONUNBUFFERED=1
export QWEN_ASR_PORT="${QWEN_ASR_PORT:-50011}"
exec "${POETRY_BIN:-/root/.local/bin/poetry}" run python -m qwen_asr.commands.app serve --backend ascend-910b "$@"
