"""本地 vLLM 模型在 CPU/CUDA 与 910B 运行栈间的 API 差异。"""

from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
try:
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
except ModuleNotFoundError:
    from vllm.attention.backends.registry import AttentionBackendEnum
try:
    from vllm.multimodal.profiling import BaseDummyInputsBuilder
except ImportError:
    from vllm.multimodal.processing import BaseDummyInputsBuilder
