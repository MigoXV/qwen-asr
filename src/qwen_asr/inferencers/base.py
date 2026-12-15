from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class PreparedASRInput:
    """请求私有元数据与纯引擎输入分开，Pipeline 仅透传。"""

    engine_inputs: dict[str, Any]
    num_samples: int
    sample_rate: int
    force_language: str | None


class ASRInferencer(Protocol):
    """CPU 输入准备与异步生成的明确边界；Pipeline 不解释准备结果。"""

    def prepare(self, audio: np.ndarray, sample_rate: int, context: str = "",
                language: str | None = None, *, soft_prompt: str | None = None) -> PreparedASRInput: ...

    def transcribe_stream(self, inputs: PreparedASRInput) -> AsyncIterator[str]: ...
