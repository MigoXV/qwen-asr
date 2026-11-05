"""vLLM 子进程可重复加载的 Qwen3-ASR 注册入口。"""

from __future__ import annotations


def uses_upstream_asr() -> bool:
    """310P 使用上游模型及平台算子，不能被本项目的 910B 模型覆盖。"""
    from vllm.platforms import current_platform

    if current_platform.device_type != "npu":
        return False
    from vllm_ascend.utils import is_310p

    return is_310p()


def register_qwen_asr() -> None:
    """在当前进程注册 Transformers 配置与 vLLM 模型架构。"""
    if uses_upstream_asr():
        return
    from transformers import AutoConfig, AutoProcessor
    from vllm import ModelRegistry
    from vllm.platforms import current_platform

    from qwen_asr.models.transformers.configuration_qwen3_asr import (
        Qwen3ASRConfig,
    )
    from qwen_asr.models.transformers.processing_qwen3_asr import (
        Qwen3ASRProcessor,
    )

    AutoConfig.register("qwen3_asr", Qwen3ASRConfig, exist_ok=True)
    AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor, exist_ok=True)
    backend = (
        "vllm_ascend"
        if current_platform.device_type == "npu"
        else "vllm"
    )
    ModelRegistry.register_model(
        "Qwen3ASRForConditionalGeneration",
        f"qwen_asr.models.{backend}.qwen3_asr:Qwen3ASRForConditionalGeneration",
    )
