from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class GenerationChunk:
    """一次增量输出；token_ids 包含尚未解码成可见文本的 token。"""

    text: str
    token_ids: tuple[int, ...]


class GenerationEngine(Protocol):
    def generate_stream(self, inputs: dict[str, Any]) -> AsyncIterator[GenerationChunk]: ...
    async def wait_failure(self) -> None: ...
    async def aclose(self) -> None: ...
