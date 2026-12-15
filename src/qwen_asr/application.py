"""应用唯一的组装、故障监督与资源生命周期所有者。"""

import asyncio
from contextlib import aclosing
from dataclasses import replace
from importlib import import_module
import logging
import os
import signal

from qwen_asr.backends.registry import get_backend, validate_device
from qwen_asr.configs import BackendName, EngineOptions, ServingConfig
from qwen_asr.inferencers.preprocessing import Preprocessor

logger = logging.getLogger(__name__)


async def _warm_frontend(pipeline) -> None:
    # vLLM 的设备预热不覆盖 API 进程中的音频处理与延迟导入/JIT。
    stream = pipeline.infer(audio_bytes=b"\0\0" * 16000, sample_rate=16000,
                            language_code="", context="", interim_results=False)
    async with aclosing(stream):
        async for _ in stream:
            pass


async def warm_frontend_or_stop(pipeline, stop: asyncio.Event, timeout: float = 180) -> bool:
    """就绪前完成真实前端链路；停止、失败或超时均关闭预热请求。"""
    return await _startup_or_stop(lambda: _warm_frontend(pipeline), stop, timeout, "ASR frontend warmup")


async def _startup_or_stop(start, stop, timeout, name):
    if stop.is_set():
        return False
    warm = asyncio.create_task(start())
    stopping = asyncio.create_task(stop.wait())
    try:
        done, _ = await asyncio.wait((warm, stopping), timeout=timeout,
                                     return_when=asyncio.FIRST_COMPLETED)
        if stopping in done:
            return False
        if warm not in done:
            raise TimeoutError(f"{name} timed out")
        warm.result()
        return True
    finally:
        for task in (warm, stopping):
            task.cancel()
        await asyncio.gather(warm, stopping, return_exceptions=True)


def resolve_configuration(name: BackendName, options: EngineOptions, serving: ServingConfig, decode=None):
    name = BackendName(name)
    backend = get_backend(name)
    if serving.soft_prompt_file is not None and name != BackendName.CUDA:
        raise ValueError("soft-prompt-file is supported on the CUDA backend")
    if decode is not None:
        if name != BackendName.ASCEND_910B:
            raise ValueError("Decode optimizations require the ascend-910b backend")
        from qwen_asr.backends.ascend_910b.config import configure
        engine_config = configure(options, decode)
    else:
        engine_config = backend.configure(options)
    default_inflight = (engine_config.arguments["max_num_seqs"]
                        if name == BackendName.CUDA else backend.default_max_inflight)
    serving = replace(serving, max_inflight=serving.max_inflight or default_inflight)
    if engine_config.arguments["max_num_seqs"] > serving.max_inflight:
        raise ValueError("max-num-seqs must not exceed max-inflight")
    return backend, engine_config, serving


async def supervise(engine, server, stop: asyncio.Event, vad=None, http=None) -> None:
    tasks = [asyncio.create_task(server.wait_closed()),
             asyncio.create_task(engine.wait_failure()), asyncio.create_task(stop.wait())]
    if vad is not None:
        tasks.append(asyncio.create_task(vad.wait_failure()))
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        # 先 stop 再取消 waiter，避免破坏 gRPC 内部关闭 future。
        try:
            try:
                if http is not None:
                    await http.aclose()
            finally:
                await server.aclose()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def serve(name: BackendName, options: EngineOptions, serving: ServingConfig, decode=None) -> None:
    name = BackendName(name)
    backend, config, serving = resolve_configuration(name, options, serving, decode)
    # 在导入 vLLM 前确定平台；其内部 spawn 子进程继承同一注册选择。
    previous = os.environ.get("QWEN_ASR_BACKEND")
    os.environ["QWEN_ASR_BACKEND"] = name.value
    vad = None
    preprocessing = None
    engine = None
    server = None
    http = None
    signals = []
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signals.append((sig, signal.getsignal(sig)))
            loop.add_signal_handler(sig, stop.set)
        from qwen_asr.backends.vllm_plugin import register_qwen_asr
        from qwen_asr.engines.vllm.engine import VLLMEngine
        from qwen_asr.inferencers.pipeline import ASRPipeline
        from qwen_asr.inferencers.vllm import VLLMInferencer
        from qwen_asr.servicer.http.server import HTTPServer
        from qwen_asr.servicer.resources import ServiceResources
        from qwen_asr.servicer.server import GRPCServer

        from qwen_asr.vad.engine import VadEngine

        validate_device(backend)
        prompts = {}
        if serving.soft_prompt_file is not None:
            from qwen_asr.inferencers.soft_prompt import load_prompts

            prompts = load_prompts(serving.soft_prompt_file, config.model, config.arguments["max_model_len"])
            config = replace(config, arguments={
                **config.arguments,
                "enable_mm_embeds": True,
                "limit_mm_per_prompt": {**config.arguments.get("limit_mm_per_prompt", {}), "soft_prompt": 1},
                "hf_overrides": {
                    **config.arguments.get("hf_overrides", {}),
                    "soft_prompt_max_tokens": max(tensor.shape[0] for tensor in prompts.values()),
                },
            })
            logger.info("Loaded %d soft prompts keys=%r", len(prompts), sorted(prompts))
        vad = VadEngine(serving.vad_model_path, serving.vad_device)
        if not await _startup_or_stop(vad.start, stop, vad.client.config.startup_timeout_s, "VAD startup"):
            return
        register_qwen_asr()
        module, attribute = backend.processor_entrypoint.split(":")
        processor = getattr(import_module(module), attribute).from_pretrained(
            config.model, fix_mistral_regex=True)
        engine = VLLMEngine.load(config)
        preprocessing = Preprocessor(threads=serving.preprocess_threads, capacity=serving.max_inflight)
        inferencer = VLLMInferencer(engine, processor,
            max_chinese_tokens_per_second=serving.max_chinese_tokens_per_second, soft_prompts=prompts)
        pipeline = ASRPipeline(inferencer, preprocessing,
                               inline_audio_bytes=backend.inline_audio_bytes)
        logger.info("Warming ASR frontend before accepting RPCs")
        if not await warm_frontend_or_stop(pipeline, stop):
            return
        resources = ServiceResources(pipeline, serving, vad, soft_prompt_names=frozenset(prompts))
        server = GRPCServer(resources)
        await server.start()
        http = HTTPServer(resources)
        await http.start(serving.models_port)
        logger.info("ASR ready: backend=%s model=%s vad=%s max_inflight=%d inline_audio_bytes=%d engine=%s",
                    name.value, config.model, resources.vad_detector.value, serving.max_inflight,
                    backend.inline_audio_bytes, config.arguments)
        await supervise(engine, server, stop, vad, http)
    finally:
        async def cleanup():
            try:
                if http is not None:
                    await http.aclose()
            finally:
                try:
                    if server is not None:
                        await server.aclose()
                finally:
                    try:
                        if engine is not None:
                            await engine.aclose()
                    finally:
                        try:
                            if vad is not None:
                                await vad.aclose()
                        finally:
                            if preprocessing is not None:
                                await preprocessing.aclose(serving.shutdown_grace)
        cleanup_task = asyncio.create_task(cleanup())
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            await cleanup_task
            raise
        finally:
            for sig, handler in signals:
                loop.remove_signal_handler(sig)
                signal.signal(sig, handler)
            if previous is None:
                os.environ.pop("QWEN_ASR_BACKEND", None)
            else:
                os.environ["QWEN_ASR_BACKEND"] = previous
