# 在已完成源码编译的 310P 运行时上更新应用，保留原来的 SDK 与依赖。
ARG RUNTIME_IMAGE=qwen-asr:ascend310p-runtime
FROM ${RUNTIME_IMAGE}
ARG VCS_REF=unknown
LABEL org.opencontainers.image.revision="${VCS_REF}"
WORKDIR /app
COPY pyproject.toml poetry.lock README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY deploy/ascend_310p/app-requirements.txt ./deploy/ascend_310p/
RUN poetry run python -m pip install -r deploy/ascend_310p/app-requirements.txt && poetry install --only-root
EXPOSE 50011 50012
