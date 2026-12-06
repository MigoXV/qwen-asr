#!/usr/bin/env bash
# 在 ARM64 宿主机启动一个 310P 实例；多卡实例分别指定物理 NPU 和端口。
set -euo pipefail
: "${MODEL_DIR:?请指定 Qwen3-ASR-0.6B 的宿主机目录}"
IMAGE="${IMAGE:-qwen-asr:ascend310p-source}"
NPU="${NPU:-0}"
PORT="${PORT:-50011}"
NAME="${NAME:-qwen-asr-310p-${NPU}}"
docker_options=()
if [[ "${DETACH:-0}" == 1 ]]; then
    docker_options+=(--detach)
fi
[[ "$NPU" =~ ^[0-9]+$ ]] || { echo 'NPU 必须为非负整数物理编号' >&2; exit 2; }
[[ "$PORT" =~ ^[0-9]{1,5}$ ]] && (( 10#$PORT >= 1 && 10#$PORT <= 65535 )) || {
    echo 'PORT 必须为 1 到 65535 之间的整数' >&2
    exit 2
}
HTTP_PORT="${HTTP_PORT:-$((10#$PORT + 1))}"
[[ "$HTTP_PORT" =~ ^[0-9]{1,5}$ ]] && (( 10#$HTTP_PORT >= 1 && 10#$HTTP_PORT <= 65535 && 10#$HTTP_PORT != 10#$PORT )) || {
    echo 'HTTP_PORT 必须为 1 到 65535 之间且不同于 PORT 的整数' >&2
    exit 2
}
[[ -c "/dev/davinci${NPU}" ]] || { echo "设备不存在: /dev/davinci${NPU}" >&2; exit 2; }
[[ -f "$MODEL_DIR/config.json" ]] || { echo '模型目录缺少 config.json' >&2; exit 2; }
exec docker run "${docker_options[@]}" --name "$NAME" --init --shm-size=10g \
    --ulimit nofile=65536:65536 -p "$PORT:50011" -p "$HTTP_PORT:50012" \
    --device "/dev/davinci${NPU}" --device /dev/davinci_manager \
    --device /dev/devmm_svm --device /dev/hisi_hdc \
    -e ASCEND_RT_VISIBLE_DEVICES="$NPU" \
    -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "$MODEL_DIR:/model-bin:ro" \
    "$IMAGE" poetry run python -m qwen_asr.commands.app serve \
    --backend ascend-310p --port 50011 --http-port 50012 --model /model-bin --max-new-tokens 512 \
    --max-num-seqs 128 --max-inflight 256 --max-model-len 896 --max-num-batched-tokens 65536 \
    --memory-utilization 0.98 --no-enforce-eager --async-scheduling "$@"
