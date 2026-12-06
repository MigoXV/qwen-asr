"""由 Application 持有的 VAD 子进程和异步客户端。"""
import asyncio
from contextlib import asynccontextmanager
import logging
import multiprocessing
from tempfile import TemporaryDirectory
import os
import uuid

from .client import EngineClient
from .config import EngineConfig, VadKind
from .protocol import UnavailableError
from .worker import run_worker


class VadEngine:
    def __init__(self, model=None, device="cpu"):
        self.directory = TemporaryDirectory(prefix="qwen-asr-vad-")
        endpoint = f"ipc://{self.directory.name}/worker.sock"
        limits = EngineConfig()
        self.client = EngineClient(endpoint, limits)
        ctx = multiprocessing.get_context("spawn")
        self.error, self.sender = ctx.Pipe(duplex=False)
        self.process = ctx.Process(target=run_worker, name="qwen-asr-vad",
                                   args=(endpoint, os.getpid(), model, device, limits, self.sender))
        self.grace = limits.shutdown_grace_s
        self.failed = asyncio.Event()
        self.detectors = frozenset()

    async def start(self):
        self.process.start()
        self.sender.close()
        await self.client.start()
        try:
            health = await self.client.wait_ready(self.client.config.startup_timeout_s, self.process.is_alive)
            self.detectors = frozenset(VadKind(kind) for kind in health["detectors"])
        except UnavailableError as exc:
            if not self.process.is_alive():
                raise UnavailableError(self.failure_reason()) from exc
            raise

    def failure_reason(self):
        if self.error.poll():
            try:
                return self.error.recv()
            except EOFError:
                pass
        code = self.process.exitcode
        return "VAD worker exited" if code is None else f"VAD worker exited (exitcode={code})"

    async def wait_failure(self):
        loop = asyncio.get_running_loop()
        exited = asyncio.Event()
        loop.add_reader(self.process.sentinel, exited.set)
        try:
            await exited.wait()
        finally:
            loop.remove_reader(self.process.sentinel)
        self.failed.set()
        await self.client.close()
        # sentinel 可读时，内核有时还未公布被信号终止的退出码。
        await asyncio.to_thread(self.process.join)
        raise UnavailableError(self.failure_reason())

    @asynccontextmanager
    async def stream(self, detector: VadKind = VadKind.ENERGY):
        sid = uuid.uuid4().hex
        sequence = 0

        async def feed(audio, rate, final=False):
            nonlocal sequence
            sequence += 1
            return await self.client.stream_chunk(sid, sequence, audio, rate, final)

        try:
            await self.client.open_stream(sid, detector)
            yield feed
        finally:
            if self.process.is_alive():
                await self.client.close_stream(sid, sequence + 1)

    async def aclose(self):
        try:
            if self.process.is_alive() and self.client.generation:
                try:
                    health = await self.client.health()
                    logging.getLogger(__name__).info(
                        "VAD shutdown: sessions=%s batches=%s peak_pending=%d peak_pcm_bytes=%d",
                        health["sessions"], health["batches"], self.client.peak_pending, self.client.peak_bytes)
                except (RuntimeError, asyncio.TimeoutError):
                    pass
                await self.client.shutdown_worker()
            await self.client.close()
        finally:
            if self.process.pid is not None:
                await asyncio.to_thread(self.process.join, self.grace)
                if self.process.is_alive():
                    self.process.terminate()
                    await asyncio.to_thread(self.process.join, 2)
                if self.process.is_alive():
                    self.process.kill()
                    await asyncio.to_thread(self.process.join)
            self.process.close()
            self.error.close()
            self.sender.close()
            self.directory.cleanup()
