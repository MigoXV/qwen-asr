"""保留上游 310P 执行路径，仅补齐固定 KV 预算和就绪证据。"""

import logging

import torch
from vllm_ascend._310p.worker_310p import NPUWorker310

logger = logging.getLogger("vllm.qwen_asr.worker310p")
logger.setLevel(logging.INFO)


class BoundedNPUWorker310(NPUWorker310):
    def load_model(self):
        result = super().load_model()
        if self.vllm_config.additional_config.get("qwen_asr_310p_encoder_lengths", True):
            from .encoder310p import install

            install(self.model_runner.model.audio_tower)
            logger.info("310P encoder window lengths shared across %d layers",
                        len(self.model_runner.model.audio_tower.layers))
        return result

    def determine_available_memory(self) -> int:
        # 上游先完成完整 encoder profiling 及 RC/EP 内存检查。
        available = super().determine_available_memory()
        requested = self.cache_config.kv_cache_memory_bytes
        if requested is None:
            return available
        if requested > available:
            raise ValueError(f"310P KV budget {requested} exceeds profiled available memory {available}")
        logger.info("310P KV cache: requested_bytes=%d available_bytes=%d", requested, available)
        self.available_kv_cache_memory_bytes = requested
        return requested

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        from vllm.compilation.counter import compilation_counter

        captures = compilation_counter.num_cudagraph_captured
        if not self.model_config.enforce_eager and captures == 0:
            raise RuntimeError("310P graph execution requested but no graph was captured")
        logger.info("310P execution ready: dtype=%s eager=%s graph_mode=%s captures=%d "
                    "allocated_mib=%.1f reserved_mib=%.1f peak_allocated_mib=%.1f",
                    self.model_config.dtype, self.model_config.enforce_eager,
                    self.vllm_config.compilation_config.cudagraph_mode, captures,
                    torch.npu.memory_allocated() / 2**20, torch.npu.memory_reserved() / 2**20,
                    torch.npu.max_memory_allocated() / 2**20)
        return result
