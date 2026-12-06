"""公开的转写模型名及对应的 VAD 检测器。"""

from types import MappingProxyType

from qwen_asr.vad.config import VadKind

DEFAULT_MODEL = "qwen3-asr-energy"


def model_catalog(detectors):
    models = {DEFAULT_MODEL: VadKind.ENERGY}
    if VadKind.FIRERED in detectors:
        models["qwen3-asr-firered"] = VadKind.FIRERED
    return MappingProxyType(models)
