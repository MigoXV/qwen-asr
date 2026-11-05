from __future__ import annotations

import asyncio
import struct
import socket
import errno
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from qwen_asr.engines.errors import EngineCapacityExceeded, EngineUnavailable
from qwen_asr.engines.vllm.process import VLLMEngineClient, _receive, _send, _start_worker_listener


class VLLMEngineClientTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pool = VLLMEngineClient(max_inflight=2, engine_config={})
        self.path = str(Path(self.pool._directory.name) / "test.sock")
        self.process = Mock()
        self.process.is_alive.return_value = True
        self.pool._processes = [self.process]
        self.pool._paths = [self.path]
        self.server = None

    async def asyncTearDown(self):
        self.process.is_alive.return_value = False
        if self.server:
            self.server.close()
            await self.server.wait_closed()
        await self.pool.aclose()

    async def test_stream_order_and_audio_roundtrip(self):
        async def handle(reader, writer):
            request = await _receive(reader)
            self.assertEqual(request["op"], "transcribe")
            self.assertEqual(request["sample_rate"], 16000)
            np.testing.assert_equal(np.frombuffer(request["audio"], dtype="<f4"), [0.25, -0.25])
            await _send(writer, op="delta", sequence=0, text="你")
            await _send(writer, op="delta", sequence=1, text="好")
            await _send(writer, op="done", sequence=2)
            writer.close()
            await writer.wait_closed()

        self.server = await asyncio.start_unix_server(handle, self.path)
        output = [part async for part in self.pool.transcribe_stream(np.array([0.25, -0.25]), 16000)]
        self.assertEqual(output, ["你", "好"])
        self.assertEqual(self.pool._loads, [0])

    async def test_early_stream_close_disconnects_worker(self):
        disconnected = asyncio.Event()

        async def handle(reader, writer):
            await _receive(reader)
            await _send(writer, op="delta", sequence=0, text="first")
            await reader.read()
            disconnected.set()
            writer.close()
            await writer.wait_closed()

        self.server = await asyncio.start_unix_server(handle, self.path)
        stream = self.pool.transcribe_stream(np.ones(16), 16000)
        self.assertEqual(await anext(stream), "first")
        await stream.aclose()
        await asyncio.wait_for(disconnected.wait(), 1)
        self.assertEqual(self.pool._loads, [0])

    async def test_capacity_and_dead_worker_fail_without_queueing(self):
        self.pool._loads[0] = 2
        with self.assertRaises(EngineCapacityExceeded):
            await anext(self.pool.transcribe_stream(np.ones(16), 16000))
        self.pool._loads[0] = 0
        self.process.is_alive.return_value = False
        with self.assertRaises(EngineUnavailable):
            await anext(self.pool.transcribe_stream(np.ones(16), 16000))

    async def test_worker_disconnect_fails_pending_and_releases_slot(self):
        async def handle(reader, writer):
            await _receive(reader)
            writer.close()
            await writer.wait_closed()

        self.server = await asyncio.start_unix_server(handle, self.path)
        with self.assertRaises(EngineUnavailable):
            await anext(self.pool.transcribe_stream(np.ones(16), 16000))
        self.assertEqual(self.pool._loads, [0])

    async def test_reject_oversized_frame_before_reading_payload(self):
        reader = asyncio.StreamReader()
        reader.feed_data(struct.pack("!I", 16 * 1024 * 1024))
        with self.assertRaises(ValueError):
            await _receive(reader)

    async def test_256_connections_can_queue_before_worker_accepts(self):
        limit = Path("/proc/sys/net/core/somaxconn")
        if limit.exists() and int(limit.read_text()) < 256:
            self.skipTest("requires net.core.somaxconn >= 256")

        async def handle(reader, writer):
            writer.close()
            await writer.wait_closed()

        self.server = await _start_worker_listener(handle, self.path, 256)
        connections = []
        try:
            # No await in this burst: the listener must queue the full RPC
            # budget while the worker event loop is busy preprocessing audio.
            for _ in range(256):
                connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                connection.setblocking(False)
                connections.append(connection)
                self.assertIn(connection.connect_ex(self.path), (0, errno.EINPROGRESS))
        finally:
            for connection in connections:
                connection.close()

    async def test_connection_oserror_does_not_mask_unavailable_or_leak_capacity(self):
        from unittest.mock import AsyncMock, patch
        writer = Mock()
        writer.drain = AsyncMock(side_effect=OSError(107, "Transport endpoint is not connected"))
        writer.wait_closed = AsyncMock(side_effect=OSError(107, "Transport endpoint is not connected"))
        with patch("asyncio.open_unix_connection", new=AsyncMock(return_value=(Mock(), writer))):
            with self.assertRaises(EngineUnavailable):
                await anext(self.pool.transcribe_stream(np.ones(16), 16000))
        self.assertEqual(self.pool._loads, [0])


if __name__ == "__main__":
    unittest.main()
