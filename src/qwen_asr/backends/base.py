"""平台组装契约、公共配置及主机侧 KV 预算计算。"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

from qwen_asr.configs import BackendName, EngineConfig, EngineOptions


@dataclass(frozen=True)
class Backend:
    name: BackendName
    device_type: str
    model_entrypoint: str | None
    processor_entrypoint: str
    default_max_inflight: int
    configure: Callable[[EngineOptions], EngineConfig]
    inline_audio_bytes: int = 0  # 默认全量在线程池准备；已验证平台可限定轻量内联预算。


def kv_cache_bytes(model: str, slots: int, max_model_len: int, block_size: int = 128) -> int:
    path = Path(model) / "config.json"
    if path.is_file():
        config = json.loads(path.read_text())["thinker_config"]["text_config"]
    else:
        from qwen_asr.models.qwen3_asr.config_model import Qwen3ASRConfig
        config = Qwen3ASRConfig.from_pretrained(model).thinker_config.text_config.to_dict()
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    # 按实际块边界对齐，当前使用 16 bit K/V。
    tokens = ((max_model_len + block_size - 1) // block_size) * block_size
    return slots * tokens * 2 * config["num_hidden_layers"] * config["num_key_value_heads"] * head_dim * 2


def standard_config(options: EngineOptions) -> EngineConfig:
    """CPU/CUDA 共用的现有 vLLM 参数，不定义任何 NPU 策略。"""
    if options.graph_mode is not None or options.kv_cache_memory_mib is not None:
        raise ValueError("graph-mode and kv-cache-memory-mib require an Ascend backend")
    kwargs = dict(max_model_len=options.max_model_len or 1536,
                  max_num_seqs=options.max_num_seqs or 4,
                  max_num_batched_tokens=options.max_num_batched_tokens or 1536,
                  gpu_memory_utilization=options.memory_utilization if options.memory_utilization is not None else .27)
    if options.enforce_eager:
        kwargs["enforce_eager"] = True
    if options.async_scheduling is not None:
        kwargs["async_scheduling"] = options.async_scheduling
    return EngineConfig(options.model, options.max_new_tokens, kwargs)
