from dataclasses import dataclass
from enum import Enum


class VadKind(str, Enum):
    ENERGY = "energy"
    FIRERED = "firered"


@dataclass(frozen=True)
class EngineConfig:
    """VAD IPC 容量独立于 ASR 段识别并发。"""
    max_batch_size: int = 32
    max_sessions: int = 128
    ingress_capacity: int = 2048
    max_inflight_bytes: int = 256 * 1024 * 1024
    queue_timeout_s: float = 5
    startup_timeout_s: float = 180
    shutdown_grace_s: float = 10
