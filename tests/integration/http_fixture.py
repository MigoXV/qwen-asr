"""真实 HTTP / VAD，使用可阻塞的 ASR 观察请求边界和清理。"""

import asyncio
import unittest

from aiohttp import ClientSession, ClientTimeout

from qwen_asr.configs import ServingConfig
from qwen_asr.inferencers.preprocessing import Preprocessor
from qwen_asr.servicer.http.server import HTTPServer
from qwen_asr.servicer.resources import ServiceResources
from qwen_asr.vad.engine import VadEngine


class HTTPFixture(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.vad = VadEngine()
        self.addAsyncCleanup(self.vad.aclose)
        await self.vad.start()
        self.preprocessing = Preprocessor(threads=1, capacity=1)
        self.addAsyncCleanup(self.preprocessing.aclose, 3)
        self.config = ServingConfig(max_inflight=1, context="默认", shutdown_grace=.3)
        self.resources = ServiceResources(self, self.config, self.vad)
        self.server = HTTPServer(self.resources)
        port = await self.server.start(0)
        self.addAsyncCleanup(self.server.aclose)
        self.base = f"http://127.0.0.1:{port}/v1"
        self.client = ClientSession(timeout=ClientTimeout(total=10))
        self.addAsyncCleanup(self.client.close)
        self.calls = []
        self.block = False
        self.started = asyncio.Event()
        self.closed = asyncio.Event()

    async def infer(self, **kwargs):
        self.calls.append(kwargs)
        try:
            self.started.set()
            if kwargs["interim_results"]:
                yield "你", "你", False
            if self.block:
                await asyncio.Event().wait()
            if kwargs["interim_results"]:
                yield "你好", "好", False
            yield "你好", "", True
        finally:
            self.closed.set()

    async def assert_released(self):
        for _ in range(100):
            if not self.resources.capacity.active and not self.resources.sessions.active:
                return
            await asyncio.sleep(.01)
        self.fail("HTTP request or session capacity leaked")
