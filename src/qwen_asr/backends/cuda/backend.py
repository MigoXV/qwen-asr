"""CUDA 按并发上下文计算 KV 池，避免按整卡比例填满缓存。"""
from dataclasses import replace

from qwen_asr.backends.base import Backend, kv_cache_bytes, standard_config
from qwen_asr.configs import BackendName, EngineOptions


def configure(options: EngineOptions):
    config = standard_config(replace(options, kv_cache_memory_mib=None))
    args = config.arguments
    slots, length = args["max_num_seqs"], args["max_model_len"]
    required = kv_cache_bytes(options.model, slots, length, block_size=16)
    cache = required if options.kv_cache_memory_mib is None else options.kv_cache_memory_mib * 1024**2
    if cache < required:
        raise ValueError("kv-cache-memory-mib must cover all concurrent contexts")
    args.update(kv_cache_memory_bytes=cache, block_size=16)
    if not options.enforce_eager:
        sizes = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if n < slots]
        args["compilation_config"] = {"cudagraph_capture_sizes": [*sizes, slots]}
    return config


BACKEND = Backend(BackendName.CUDA, "cuda",
                  "qwen_asr.backends.cuda.model:Qwen3ASRForConditionalGeneration",
                  "qwen_asr.models.qwen3_asr.processor:Qwen3ASRProcessor", 4, configure, inline_audio_bytes=256 * 1024)
