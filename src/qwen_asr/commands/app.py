"""Qwen3-ASR 异步推理服务入口。"""

import asyncio
import logging

import typer

from qwen_asr.application import serve
from qwen_asr.configs import BackendName, EngineOptions, GraphMode, ServingConfig

app = typer.Typer(name="qwen-asr", add_completion=False, no_args_is_help=True)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-8s %(name)s - %(message)s")


@app.callback()
def main() -> None:
    """Qwen3-ASR gRPC、HTTP 和 WebSocket 推理服务。"""


@app.command("serve")
def serve_command(
    backend: BackendName = typer.Option(..., "--backend", envvar="QWEN_ASR_BACKEND"),
    model: str = typer.Option(..., "--model", envvar="QWEN_ASR_MODEL"),
    vad_model_path: str | None = typer.Option(None, envvar="QWEN_ASR_VAD_MODEL_PATH", help="本地 FireRed 流式模型目录。省略时使用能量阈值 VAD。"),
    vad_device: str = typer.Option("cpu", envvar="QWEN_ASR_VAD_DEVICE", help="VAD 设备：cpu 或 cuda:N。"),
    max_new_tokens: int = typer.Option(256, min=1, envvar="QWEN_ASR_MAX_NEW_TOKENS"),
    max_chinese_tokens_per_second: int = typer.Option(
        10, min=0, envvar="QWEN_ASR_MAX_CHINESE_TOKENS_PER_SECOND",
        help="每秒输入音频允许的中文正文 token 数，0 关闭；超限停止生成并返回错误。"),
    max_num_seqs: int | None = typer.Option(None, min=1, envvar="QWEN_ASR_MAX_NUM_SEQS"),
    max_model_len: int | None = typer.Option(None, min=1, envvar="QWEN_ASR_MAX_MODEL_LEN"),
    max_num_batched_tokens: int | None = typer.Option(None, min=1, envvar="QWEN_ASR_MAX_NUM_BATCHED_TOKENS"),
    memory_utilization: float | None = typer.Option(None, envvar="QWEN_ASR_MEMORY_UTILIZATION"),
    kv_cache_memory_mib: int | None = typer.Option(None, min=1, envvar="QWEN_ASR_KV_CACHE_MEMORY_MIB"),
    enforce_eager: bool = typer.Option(False, "--enforce-eager/--no-enforce-eager", envvar="QWEN_ASR_ENFORCE_EAGER"),
    graph_mode: GraphMode | None = typer.Option(None, envvar="QWEN_ASR_GRAPH_MODE"),
    async_scheduling: bool | None = typer.Option(None, "--async-scheduling/--no-async-scheduling", envvar="QWEN_ASR_ASYNC_SCHEDULING"),
    triton_decode: bool = typer.Option(False, "--triton-decode/--no-triton-decode", envvar="QWEN_ASR_TRITON_DECODE"),
    native_fia_update: bool = typer.Option(False, "--native-fia-update/--no-native-fia-update", envvar="QWEN_ASR_NATIVE_FIA_UPDATE"),
    encoder_graph: bool = typer.Option(False, "--encoder-graph/--no-encoder-graph", envvar="QWEN_ASR_ENCODER_GRAPH"),
    fused_rope: bool | None = typer.Option(None, "--fused-rope/--no-fused-rope", envvar="QWEN_ASR_FUSED_ROPE"),
    port: int = typer.Option(50051, min=1, max=65535, envvar="QWEN_ASR_PORT"),
    http_port: int | None = typer.Option(None, min=1, max=65535, envvar="QWEN_ASR_HTTP_PORT",
                                         help="OpenAI HTTP 和 WebSocket 端口，默认取 gRPC 端口加一。"),
    http_certfile: str | None = typer.Option(None, envvar="QWEN_ASR_HTTP_CERTFILE", help="HTTPS 证书路径。"),
    http_keyfile: str | None = typer.Option(None, envvar="QWEN_ASR_HTTP_KEYFILE", help="HTTPS 私钥路径。"),
    soft_prompt_file: str | None = typer.Option(None, envvar="QWEN_ASR_SOFT_PROMPT_FILE", help="命名软提示的 safetensors 文件，首版支持 CUDA。"),
    context: str = typer.Option("", envvar="QWEN_ASR_CONTEXT"),
    max_inflight: int | None = typer.Option(None, min=1, envvar="QWEN_ASR_MAX_INFLIGHT"),
    request_timeout: float = typer.Option(180, min=.001, envvar="QWEN_ASR_REQUEST_TIMEOUT"),
    http_request_timeout: float = typer.Option(10800, min=.001, envvar="QWEN_ASR_HTTP_REQUEST_TIMEOUT",
                                              help="HTTP 转写整次请求的期限（秒），包括上传和所有分段。"),
    preprocess_threads: int = typer.Option(4, min=1, envvar="QWEN_ASR_PREPROCESS_THREADS"),
    shutdown_grace: float = typer.Option(5, min=0, envvar="QWEN_ASR_SHUTDOWN_GRACE"),
) -> None:
    """启动指定后端的 gRPC、HTTP 和 WebSocket 服务。各后端默认值由对应 Backend 管理。"""
    try:
        decode = None
        if triton_decode or native_fia_update or encoder_graph or fused_rope is not None:
            if backend != BackendName.ASCEND_910B:
                raise ValueError("Decode optimizations require the ascend-910b backend")
            from qwen_asr.backends.ascend_910b.config import DecodeOptions
            decode = DecodeOptions(triton_decode, native_fia_update, encoder_graph,
                                   fused_rope if fused_rope is not None else True)
        options = EngineOptions(model, max_new_tokens, max_num_seqs, max_model_len,
                                max_num_batched_tokens, memory_utilization, kv_cache_memory_mib,
                                enforce_eager, graph_mode, async_scheduling)
        serving = ServingConfig(port, context, max_inflight, request_timeout,
                                preprocess_threads, shutdown_grace,
                                max_chinese_tokens_per_second=max_chinese_tokens_per_second,
                                vad_model_path=vad_model_path, vad_device=vad_device, http_port=http_port,
                                http_request_timeout=http_request_timeout,
                                http_certfile=http_certfile, http_keyfile=http_keyfile, soft_prompt_file=soft_prompt_file)
        configure_logging()
        asyncio.run(serve(backend, options, serving, decode))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


if __name__ == "__main__":
    app()
