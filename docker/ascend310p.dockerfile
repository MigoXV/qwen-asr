# 复用 migo-dl Python 底座，自行安装 CANN 并从源码构建 vLLM / Ascend。
ARG BASE_IMAGE=registry.cn-hangzhou.aliyuncs.com/migo-dl/python:3.10.18-poetry-0-4-1-aarch64
FROM ${BASE_IMAGE}
ARG VCS_REF=unknown
LABEL org.opencontainers.image.revision="${VCS_REF}"
WORKDIR /app
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV PATH="/root/.local/bin:${PATH}" \
    POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    VLLM_PLUGINS=ascend,ascend_model,ascend_model_loader,ascend_kv_connector,qwen_asr \
    PYTHONUNBUFFERED=1

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    cmake ninja-build libnuma-dev numactl libjemalloc2 libgomp1 libsndfile1 \
    libopenblas-dev gfortran unzip patchelf pciutils && rm -rf /var/lib/apt/lists/*
COPY deploy/ascend_310p/constraints.txt deploy/ascend_310p/app-requirements.txt ./deploy/ascend_310p/
COPY deploy/ascend_310p/sources.sha256 ./deploy/ascend_310p/
COPY scripts/install_ascend310p_runtime.sh ./scripts/
RUN bash scripts/install_ascend310p_runtime.sh cann && rm -rf /tmp/ascend310p-packages
COPY pyproject.toml poetry.lock ./
COPY deploy/ascend310p-source-cache/ ./deploy/ascend310p-source-cache/
RUN python3.10 -m venv /app/.venv
RUN bash scripts/install_ascend310p_runtime.sh python && rm -rf /tmp/ascend310p-packages deploy/ascend310p-source-cache
COPY README.md ./
COPY src/ ./src/
RUN poetry install --only-root
COPY scripts/ ./scripts/
EXPOSE 50011 50012
ENTRYPOINT ["bash", "scripts/entrypoint_ascend310p.sh"]
CMD ["poetry", "run", "python", "-m", "qwen_asr.commands.app", "serve", "--backend", "ascend-310p", "--port", "50011"]
