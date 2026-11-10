#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export POETRY_CACHE_DIR="${QWEN_RUNTIME_ROOT:-/home/qwen-upgrade-20261015}/poetry-cache"
export POETRY_VIRTUALENVS_PATH="${QWEN_RUNTIME_ROOT:-/home/qwen-upgrade-20261015}/virtualenvs"
unset VIRTUAL_ENV
exec "${POETRY_BIN:-/root/.local/bin/poetry}" run python scripts/check_asr.py --server "127.0.0.1:${QWEN_ASR_PORT:-50011}" "$@"
