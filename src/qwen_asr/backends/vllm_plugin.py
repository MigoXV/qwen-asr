"""主应用及 vLLM 自有子进程共用的模型注册入口。"""

import os

from qwen_asr.backends.registry import get_backend, validate_device
from qwen_asr.configs import BackendName


def register_qwen_asr() -> None:
    name = os.environ.get("QWEN_ASR_BACKEND")
    # 安装了本包的其他 vLLM 应用不受此插件影响。
    if not name:
        return
    backend = get_backend(BackendName(name))
    validate_device(backend)
    if backend.model_entrypoint is None:
        return  # 310P 保留上游模型、配置与 Processor 注册。
    from transformers import AutoConfig, AutoProcessor
    from vllm import ModelRegistry
    from qwen_asr.models.qwen3_asr.config_model import Qwen3ASRConfig
    from qwen_asr.models.qwen3_asr.processor import Qwen3ASRProcessor
    AutoConfig.register("qwen3_asr", Qwen3ASRConfig, exist_ok=True)
    AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor, exist_ok=True)
    ModelRegistry.register_model("Qwen3ASRForConditionalGeneration", backend.model_entrypoint)
