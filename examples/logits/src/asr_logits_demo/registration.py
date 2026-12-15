"""Register only the upstream model in the demo driver and vLLM worker."""

def register() -> None:
    from qwen_asr.core.transformers_backend import Qwen3ASRConfig, Qwen3ASRProcessor
    from transformers import AutoConfig, AutoProcessor
    from vllm import ModelRegistry

    AutoConfig.register("qwen3_asr", Qwen3ASRConfig, exist_ok=True)
    AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor, exist_ok=True)
    ModelRegistry.register_model(
        "Qwen3ASRForConditionalGeneration",
        "qwen_asr.core.vllm_backend.qwen3_asr:Qwen3ASRForConditionalGeneration",
    )
