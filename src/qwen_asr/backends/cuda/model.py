"""复用公共模型，为 A100 选择小批量投影和有界音频编码执行图。"""

import logging

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.multimodal import MULTIMODAL_REGISTRY

from qwen_asr.models.vllm.audio import Qwen3ASRAudioEncoder
from qwen_asr.models.vllm.model import Qwen3ASRForConditionalGeneration as BaseQwen3ASR
from qwen_asr.models.vllm.processing import (
    Qwen3ASRDummyInputsBuilder,
    Qwen3ASRMultiModalProcessor,
    Qwen3ASRProcessingInfo,
)
from .linear import CUDASmallLinearMethod, SUPPORTED_SHAPES
from .encoder_graph import EncoderGraphCache

logger = logging.getLogger(__name__)


class CUDAAudioEncoder(Qwen3ASRAudioEncoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.encoder_graph = None

    def prepare_attention_inputs(self, lengths):
        lengths, maximum = super().prepare_attention_inputs(lengths)
        if self.encoder_graph is not None and maximum is not None:
            # vLLM FA wrapper 每层调用 .item()；只做一次 D2H，保留其 Tensor 接口。
            maximum = maximum.cpu()
        return lengths, maximum

    def _forward_transformer(self, hidden, lengths, maximum):
        if self.encoder_graph is not None:
            return self.encoder_graph(hidden, lengths, maximum)
        return super()._forward_transformer(hidden, lengths, maximum)

    def enable_graph(self):
        self.encoder_graph = EncoderGraphCache(super()._forward_transformer)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3ASRMultiModalProcessor,
    info=Qwen3ASRProcessingInfo,
    dummy_inputs=Qwen3ASRDummyInputsBuilder,
)
class Qwen3ASRForConditionalGeneration(BaseQwen3ASR):
    audio_encoder_cls = CUDAAudioEncoder

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        parallel = vllm_config.parallel_config
        enabled = (torch.cuda.get_device_capability() == (8, 0)
                   and "A100" in torch.cuda.get_device_name()
                   and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1)
        count = 0
        if enabled:
            for layer in self.language_model.modules():
                if (type(getattr(layer, "quant_method", None)) is UnquantizedLinearMethod
                        and tuple(layer.weight.shape) in SUPPORTED_SHAPES
                        and layer.weight.dtype == torch.bfloat16):
                    layer.quant_method = CUDASmallLinearMethod()
                    count += 1
        tower = getattr(self, 'audio_tower', None)
        if (count and isinstance(tower, CUDAAudioEncoder) and len(tower.layers) == 24
                and not vllm_config.model_config.enforce_eager):
            tower.enable_graph()
        logger.info("CUDA small-batch linear: eligible_a100=%s layers=%d rows=1..8", enabled, count)
