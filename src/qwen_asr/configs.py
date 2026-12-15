"""公共配置；不导入推理框架或硬件模块。"""

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
import re
from typing import Any


class BackendName(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"
    ASCEND_910B = "ascend-910b"
    ASCEND_310P = "ascend-310p"


class GraphMode(str, Enum):
    FULL_DECODE_ONLY = "FULL_DECODE_ONLY"
    PIECEWISE = "PIECEWISE"


@dataclass(frozen=True)
class EngineOptions:
    model: str
    max_new_tokens: int = 256
    max_num_seqs: int | None = None
    max_model_len: int | None = None
    max_num_batched_tokens: int | None = None
    memory_utilization: float | None = None
    kv_cache_memory_mib: int | None = None
    enforce_eager: bool = False
    graph_mode: GraphMode | None = None
    async_scheduling: bool | None = None

    def __post_init__(self):
        if self.graph_mode is not None:
            object.__setattr__(self, "graph_mode", GraphMode(self.graph_mode))
        if not isinstance(self.enforce_eager, bool) or (self.async_scheduling is not None and not isinstance(self.async_scheduling, bool)):
            raise ValueError("enforce_eager and async_scheduling must be boolean")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        for name in ("max_new_tokens", "max_num_seqs", "max_model_len",
                     "max_num_batched_tokens", "kv_cache_memory_mib"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer")
        if self.memory_utilization is not None and not 0 < self.memory_utilization < 1:
            raise ValueError("memory_utilization must be between 0 and 1")


@dataclass(frozen=True)
class EngineConfig:
    model: str
    max_new_tokens: int
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ServingConfig:
    port: int = 50051
    context: str = ""
    max_inflight: int | None = None
    request_timeout: float = 180
    preprocess_threads: int = 4
    shutdown_grace: float = 5
    max_chinese_tokens_per_second: int = 10

    vad_model_path: str | None = None
    vad_device: str = "cpu"
    http_port: int | None = None
    http_request_timeout: float = 10800
    http_certfile: str | None = None
    http_keyfile: str | None = None
    soft_prompt_file: str | None = None

    @property
    def models_port(self) -> int:
        return self.http_port if self.http_port is not None else self.port + 1

    def __post_init__(self):
        if not re.fullmatch(r"cpu|cuda:[0-9]+", self.vad_device):
            raise ValueError("vad-device must be cpu or cuda:N")
        if self.vad_model_path is None and self.vad_device != "cpu":
            raise ValueError("energy VAD requires cpu; specify a FireRed VAD model for CUDA")
        if self.vad_model_path is not None:
            for filename in ("config.json", "model.safetensors", "cmvn.ark"):
                if not (Path(self.vad_model_path) / filename).is_file():
                    raise ValueError(f"Missing VAD model file: {self.vad_model_path}/{filename}")
        rate = self.max_chinese_tokens_per_second
        if isinstance(rate, bool) or not isinstance(rate, int) or rate < 0:
            raise ValueError("max_chinese_tokens_per_second must be a nonnegative integer")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if type(self.models_port) is not int or not 1 <= self.models_port <= 65535:
            raise ValueError("http-port must be between 1 and 65535; specify it when port is 65535")
        if self.models_port == self.port:
            raise ValueError("http-port must be different from the gRPC port")
        if bool(self.http_certfile) != bool(self.http_keyfile):
            raise ValueError("http-certfile and http-keyfile must be configured together")
        if self.max_inflight is not None and (isinstance(self.max_inflight, bool) or
                not isinstance(self.max_inflight, int) or self.max_inflight < 1):
            raise ValueError("max_inflight must be positive")
        if isinstance(self.preprocess_threads, bool) or not isinstance(self.preprocess_threads, int) or self.preprocess_threads < 1:
            raise ValueError("preprocess_threads must be positive")
        if not math.isfinite(self.request_timeout) or self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive and finite")
        if not math.isfinite(self.http_request_timeout) or self.http_request_timeout <= 0:
            raise ValueError("http_request_timeout must be positive and finite")
        if not math.isfinite(self.shutdown_grace) or self.shutdown_grace < 0:
            raise ValueError("shutdown_grace must be nonnegative and finite")
