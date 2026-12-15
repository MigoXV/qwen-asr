"""同一应用的所有传输共享请求与会话配额。"""

from qwen_asr.configs import ServingConfig
from qwen_asr.inferencers.pipeline import ASRPipeline
from qwen_asr.vad.config import VadKind
from qwen_asr.vad.engine import VadEngine

from .capacity import RequestCapacity


class ServiceResources:
    def __init__(self, pipeline: ASRPipeline, config: ServingConfig, vad: VadEngine,
                 *, soft_prompt_names: frozenset[str] = frozenset()):
        if config.max_inflight is None:
            raise ValueError("Resolve max_inflight before starting services")
        self.config = config
        self.pipeline = pipeline
        self.vad = vad
        self.soft_prompt_names = soft_prompt_names
        self.vad_detector = VadKind.FIRERED if config.vad_model_path else VadKind.ENERGY
        if self.vad_detector not in vad.detectors:
            raise RuntimeError(f"Configured VAD is unavailable: {self.vad_detector.value}")
        self.capacity = RequestCapacity(config.max_inflight)
        self.sessions = RequestCapacity(vad.client.config.max_sessions)
