#!/usr/bin/env bash
# 只在 migo-dl Python 容器内安装；不修改宿主机驱动、固件或 Toolkit。
set -eo pipefail
[[ -f /.dockerenv ]] || { echo '请在专用 Docker 容器内运行' >&2; exit 2; }
PHASE="${1:-all}"
case "$PHASE" in all|cann|python) ;; *) echo '阶段必须为 all、cann 或 python' >&2; exit 2 ;; esac
PACKAGE_DIR="${CANN_PACKAGE_DIR:-/tmp/ascend310p-packages}"
SOURCE_ROOT="${QWEN_ASR_VENDOR_ROOT:-/opt/qwen-asr-vendor}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_CACHE_DIR="${QWEN_ASR_SOURCE_CACHE_DIR:-$PROJECT_ROOT/deploy/ascend310p-source-cache}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.huaweicloud.com/repository/pypi/simple}"
export PIP_EXTRA_INDEX_URL=https://mirrors.huaweicloud.com/ascend/repos/pypi
export POETRY_VIRTUALENVS_CREATE=false
export SOC_VERSION=ascend310p1
export MAX_JOBS="${MAX_JOBS:-8}"
export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"
mkdir -p "$PACKAGE_DIR" "$SOURCE_ROOT"

download() {
    local url="$1" output="$2"
    local expected
    expected="$(awk -v name="$(basename "$output")" '$2 == name {print $1}' "$PROJECT_ROOT/deploy/ascend_310p/sources.sha256")"
    [[ -n "$expected" ]] || { echo "缺少源码校验值: $output" >&2; return 1; }
    if [[ -s "$output" ]] && echo "$expected  $output" | sha256sum --check --status; then
        return
    fi
    local cached="$SOURCE_CACHE_DIR/$(basename "$output")"
    if [[ -s "$cached" ]]; then
        echo "$expected  $cached" | sha256sum --check
        cp "$cached" "$output"
        return
    fi
    curl -fL --retry 3 --connect-timeout 15 --max-time 1800 --speed-time 60 --speed-limit 1024 \
        -H 'Referer: https://www.hiascend.com/' "$url" -o "$output.part"
    echo "$expected  $output.part" | sha256sum --check
    mv "$output.part" "$output"
}

if [[ "$PHASE" == all || "$PHASE" == cann ]]; then
    # 该底座的父目录归属为 UID 1000，CANN 安装器要求 root。
    chown root:root /usr /usr/local
    chmod 755 /usr /usr/local
    for component in toolkit 310p-ops nnal; do
        file="Ascend-cann-${component}_9.1.0_linux-aarch64.run"
        download "https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.1.0/$file" "$PACKAGE_DIR/$file"
        if [[ "$component" == nnal ]]; then
            source /usr/local/Ascend/ascend-toolkit/set_env.sh
        fi
        bash "$PACKAGE_DIR/$file" --quiet --install --install-for-all
    done
fi

if [[ "$PHASE" == all || "$PHASE" == python ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
    # 构建元数据时不自动初始化 NPU 后端；运行服务时由入口正常加载。
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    cd "$PROJECT_ROOT"
    [[ -x .venv/bin/python ]] || python3.10 -m venv .venv
    poetry run python -m pip install -c deploy/ascend_310p/constraints.txt \
        'setuptools>=77,<81' setuptools-scm setuptools-rust wheel ninja 'cmake==3.31.6' pybind11 \
        'torch==2.10.0' 'torch-npu==2.10.0.post4' 'torchvision==0.25.0' 'torchaudio==2.10.0'
    for specification in vllm:v0.23.0 vllm-ascend:v0.23.0.post1; do
        repository="${specification%%:*}"
        tag="${specification#*:}"
        archive="$PACKAGE_DIR/${repository}-${tag}.tar.gz"
        download "https://codeload.github.com/vllm-project/${repository}/tar.gz/refs/tags/${tag}" "$archive"
        mkdir -p "$SOURCE_ROOT/$repository"
        tar -xzf "$archive" -C "$SOURCE_ROOT/$repository" --strip-components=1
    done
    VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.23.0 \
        poetry run python -m pip install --no-build-isolation -c deploy/ascend_310p/constraints.txt \
        -e "$SOURCE_ROOT/vllm[audio]"
    catlass="$SOURCE_ROOT/vllm-ascend/csrc/third_party/catlass"
    if [[ ! -d "$catlass/.git" ]]; then
        git clone https://gitcode.com/cann/catlass.git "$catlass"
    fi
    git -C "$catlass" checkout 41bf90da655bba3c66d0acd7e00abe33960ecfd6
    # Arctic 的隔离构建默认额外下载 Torch 2.7；统一用当前 Torch 2.10 构建。
    poetry run python -m pip install 'nanobind==2.9.2' 'grpcio-tools==1.78.0' \
        'protobuf==6.33.5' 'grpcio==1.78.0'
    # 310P 不支持 Triton；不为随后卸载而下载对应 wheel。
    sed '/^triton-ascend[=<>]/d' "$SOURCE_ROOT/vllm-ascend/requirements.txt" > "$PACKAGE_DIR/ascend310p-requirements.txt"
    poetry run python -m pip install --no-build-isolation -c deploy/ascend_310p/constraints.txt -r "$PACKAGE_DIR/ascend310p-requirements.txt"
    SETUPTOOLS_SCM_PRETEND_VERSION=0.23.0.post1 COMPILE_CUSTOM_KERNELS=1 \
        poetry run python -m pip install --no-build-isolation --no-deps -e "$SOURCE_ROOT/vllm-ascend"
    poetry run python -m pip uninstall -y triton triton-ascend
    poetry run python -m pip install -c deploy/ascend_310p/constraints.txt \
        'grpcio==1.78.0' 'protobuf==6.33.5' 'typer==0.24.0' 'msgpack==1.1.2' \
        'sox==1.5.0' 'librosa==0.11.0' absl-py -r deploy/ascend_310p/app-requirements.txt
fi
