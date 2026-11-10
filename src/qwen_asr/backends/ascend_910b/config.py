"""910B 的默认值、静态能力约束和引擎参数。"""

from dataclasses import dataclass

from qwen_asr.backends.base import kv_cache_bytes
from qwen_asr.configs import EngineConfig, EngineOptions, GraphMode


@dataclass(frozen=True)
class DecodeOptions:
    triton_decode: bool = False
    native_fia_update: bool = False
    encoder_graph: bool = False
    fused_rope: bool = True


def configure(options: EngineOptions, decode: DecodeOptions = DecodeOptions()) -> EngineConfig:
    slots = options.max_num_seqs or 4
    length = options.max_model_len or 1024
    batched = options.max_num_batched_tokens or 4096
    memory = options.memory_utilization if options.memory_utilization is not None else .10
    graph = options.graph_mode or GraphMode.FULL_DECODE_ONLY
    if slots > 32 or memory > .9:
        raise ValueError("910B requires max-num-seqs <= 32 and memory-utilization <= 0.9")
    if decode.triton_decode and decode.native_fia_update:
        raise ValueError("Choose either triton-decode or native-fia-update")
    if (decode.triton_decode or decode.native_fia_update) and (
            slots > 8 or length != 1024 or options.enforce_eager or graph != GraphMode.FULL_DECODE_ONLY):
        raise ValueError("Triton/FIA requires <=8 slots, context 1024 and FULL_DECODE_ONLY")
    if decode.encoder_graph and (not decode.triton_decode or batched != 1024):
        raise ValueError("encoder-graph requires triton-decode and 1024 batched tokens")
    cache = (options.kv_cache_memory_mib * 1024**2 if options.kv_cache_memory_mib is not None
             else kv_cache_bytes(options.model, slots, length))
    args = dict(gpu_memory_utilization=memory, kv_cache_memory_bytes=cache,
                worker_cls="qwen_asr.backends.ascend_910b.worker.SharedNPUWorker",
                block_size=128, max_model_len=length, max_num_seqs=slots,
                max_num_batched_tokens=batched, enforce_eager=options.enforce_eager,
                dtype="bfloat16", enable_prefix_caching=False, mm_processor_cache_gb=0,
                limit_mm_per_prompt={"audio": 1},
                async_scheduling=options.async_scheduling if options.async_scheduling is not None else True,
                additional_config={"qwen_asr_triton_decode": decode.triton_decode,
                                   "qwen_asr_native_fia_update": decode.native_fia_update,
                                   "qwen_asr_encoder_graph": decode.encoder_graph,
                                   "qwen_asr_fused_rope": decode.fused_rope})
    if not options.enforce_eager:
        args["compilation_config"] = {"mode": 3, "cudagraph_mode": graph.value,
                                      "cudagraph_capture_sizes": list(range(1, slots + 1))}
    return EngineConfig(options.model, options.max_new_tokens, args)
