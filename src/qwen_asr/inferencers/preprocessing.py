"""有界 CPU 预处理；取消等待不等于底层线程已经结束。"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import logging

from qwen_asr.engines.errors import EngineCapacityExceeded, EngineUnavailable

logger = logging.getLogger(__name__)


class Preprocessor:
    def __init__(self, *, threads: int, capacity: int):
        if threads < 1 or capacity < 1:
            raise ValueError("Preprocessing threads and capacity must be positive")
        self._executor = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="asr-preprocess")
        self.capacity = capacity
        self._pending = set()
        self._closed = False

    @property
    def pending(self) -> int:
        return len(self._pending)

    async def run(self, function, *args, **kwargs):
        if self._closed:
            raise EngineUnavailable("Preprocessing is closed")
        if self.pending >= self.capacity:
            logger.warning("Preprocessing capacity reached: pending=%d", self.pending)
            raise EngineCapacityExceeded("Preprocessing capacity reached")
        future = asyncio.wrap_future(self._executor.submit(partial(function, *args, **kwargs)))
        self._pending.add(future)

        def finished(done):
            self._pending.discard(done)
            if not done.cancelled():
                done.exception()  # 被取消的调用方也不会留下未读取的异常。

        future.add_done_callback(finished)
        return await asyncio.shield(future)

    async def aclose(self, timeout: float = 5) -> None:
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._pending:
            _, pending = await asyncio.wait(tuple(self._pending), timeout=timeout)
            if pending:
                raise TimeoutError(f"{len(pending)} preprocessing jobs did not stop within grace")
