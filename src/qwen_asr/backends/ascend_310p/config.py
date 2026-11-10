"""310P 仅使用上游 FP16 执行路径。"""

from qwen_asr.backends.base import kv_cache_bytes
from qwen_asr.configs import EngineConfig, EngineOptions, GraphMode


def configure(options: EngineOptions) -> EngineConfig:
    slots = options.max_num_seqs or 128
    length = options.max_model_len or 896
    memory = options.memory_utilization if options.memory_utilization is not None else .98
    graph = options.graph_mode or GraphMode.FULL_DECODE_ONLY
    if slots > 128 or memory > .98:
        raise ValueError("310P requires max-num-seqs <= 128 and memory-utilization <= 0.98")
    if not options.enforce_eager and graph != GraphMode.FULL_DECODE_ONLY:
        raise ValueError("310P graph mode must be FULL_DECODE_ONLY")
    cache = (options.kv_cache_memory_mib * 1024**2 if options.kv_cache_memory_mib is not None
             else kv_cache_bytes(options.model, slots, length))
    args = dict(gpu_memory_utilization=memory, kv_cache_memory_bytes=cache,
                worker_cls="qwen_asr.backends.ascend_310p.worker.BoundedNPUWorker310",
                max_model_len=length, max_num_seqs=slots,
                max_num_batched_tokens=options.max_num_batched_tokens or 65536,
                enforce_eager=options.enforce_eager, dtype="float16",
                enable_prefix_caching=False, mm_processor_cache_gb=0,
                limit_mm_per_prompt={"audio": 1},
                async_scheduling=options.async_scheduling if options.async_scheduling is not None else True,
                additional_config={"ascend_compilation_config": {
                    "fuse_norm_quant": False, "enable_npu_graph_ex": False}})
    if not options.enforce_eager:
        args["compilation_config"] = {"cudagraph_mode": graph.value,
            "cudagraph_capture_sizes": sorted({slots, *(1 << i for i in range(slots.bit_length()))})}
    return EngineConfig(options.model, options.max_new_tokens, args)
