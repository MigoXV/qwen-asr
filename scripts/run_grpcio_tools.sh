#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# 保留 protobuf 文件描述符名称和现有 Python 包路径。
poetry run python -m grpc_tools.protoc \
    -I qwen_asr/protos=protos \
    --python_out=src \
    --grpc_python_out=src \
    --mypy_out=src \
    --mypy_grpc_out=src \
    protos/asr/ux_speech.proto

# 上游文件名进入 descriptor pool；仅重定位 Python 包，使上下游 stub 可在同一进程导入。
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
poetry run python -m grpc_tools.protoc \
    -I audio_harness/protos=protos \
    --python_out="$work" --mypy_out="$work" \
    protos/aha_grpc/v1/*.proto
poetry run python -m grpc_tools.protoc \
    -I audio_harness/protos=protos \
    --grpc_python_out="$work" --mypy_grpc_out="$work" \
    protos/aha_grpc/v1/aha_realtime.proto
for source in "$work"/audio_harness/protos/aha_grpc/v1/*; do
    sed -e 's/from audio_harness\.protos/from qwen_asr.protos/g' \
        -e "s/'audio_harness\.protos\./'qwen_asr.protos./g" \
        "$source" > "src/qwen_asr/protos/aha_grpc/v1/$(basename "$source")"
done
