import asyncio
import unittest

import grpc
import numpy as np

from qwen_asr.configs import ServingConfig
from qwen_asr.protos.aha_grpc.v1 import aha_realtime_pb2 as pb
from qwen_asr.protos.aha_grpc.v1.aha_realtime_pb2_grpc import AhaRealtimeStub, add_AhaRealtimeServicer_to_server
from qwen_asr.servicer.capacity import RequestCapacity
from qwen_asr.servicer.model_catalog import DEFAULT_MODEL, model_catalog
from qwen_asr.servicer.realtime.codec import _encode_message, _decode_message
from qwen_asr.servicer.realtime.service import RealtimeServicer
from qwen_asr.vad.engine import VadEngine
from qwen_asr.vad.protocol import UnavailableError


class RealtimeTransportTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.vad = VadEngine()
        await self.vad.start()
        self.addAsyncCleanup(self.vad.aclose)
        self.sizes = []
        self.config = ServingConfig()
        server = grpc.aio.server()
        self.capacity = RequestCapacity(1)
        service = RealtimeServicer(self.vad, self, self.capacity, self.config, model_catalog(self.vad.detectors))
        add_AhaRealtimeServicer_to_server(service, server)
        port = server.add_insecure_port('127.0.0.1:0')
        await server.start()
        self.addAsyncCleanup(server.stop, 0)
        channel = grpc.aio.insecure_channel(f'127.0.0.1:{port}')
        self.addAsyncCleanup(channel.close)
        self.call = AhaRealtimeStub(channel).Connect(metadata=(('intent', 'transcription'),), timeout=10)
        self.assertEqual((await self.read())['type'], 'session.created')

    async def infer(self, *, audio_bytes, **options):
        self.sizes.append(len(audio_bytes))
        yield "字", "字", False
        yield "字", "", True

    async def send(self, kind, **fields):
        msg = pb.ClientEvent()
        _encode_message(msg, dict(type=kind, **fields))
        await self.call.write(msg)

    async def read(self):
        return _decode_message(await self.call.read())

    async def configure(self, manual=False):
        inputs = dict(format=dict(type="audio/pcm", rate=16000), transcription=dict(model=DEFAULT_MODEL))
        if manual:
            inputs["turn_detection"] = None
        await self.send("session.update", session=dict(type="transcription", audio=dict(input=inputs)))
        event = await self.read()
        self.assertEqual(event["type"], "session.updated")
        return event

    async def drain(self):
        await self.call.done_writing()
        events = []
        while (msg := await self.call.read()) != grpc.aio.EOF:
            events.append(_decode_message(msg))
        return events

    async def test_automatic_splits_continuous_speech_and_closes_last_item(self):
        await self.configure()
        await self.send("input_audio_buffer.append", audio=np.full(16000 * 21, 8000, dtype="<i2").tobytes())
        events = await self.drain()
        items = [e["item_id"] for e in events if e["type"] == "input_audio_buffer.committed"]
        self.assertEqual(len(items), 2)
        self.assertEqual([e["item_id"] for e in events if e["type"].endswith("transcription.completed")], items)
        self.assertEqual(self.sizes, [16000 * 20 * 2, 16000 * 2])
        ends = [e["audio_end_ms"] for e in events if e["type"] == "x_aha.vad.turn_completed"]
        self.assertEqual(ends, [20000, 21000])

    async def test_manual_half_close_splits_under_one_item(self):
        event = await self.configure(manual=True)
        self.assertIsNone(event["session"]["audio"]["input"]["turn_detection"])
        await self.send("input_audio_buffer.append", audio=b"\x01\0" * 336000)
        events = await self.drain()
        self.assertEqual(self.sizes, [640000, 32000])
        self.assertEqual(events[-1]["transcript"], "字字")
        self.assertEqual(events[-1]["item_id"], events[0]["item_id"])

    async def test_silence_clear_errors_and_recovery(self):
        await self.configure()
        await self.send("input_audio_buffer.append", audio=bytes(32000))
        await self.send("input_audio_buffer.commit", event_id="c1")
        err = (await self.read())["error"]
        self.assertEqual((err["code"], err["event_id"]), ("input_audio_buffer_commit_no_speech", "c1"))
        await self.send("input_audio_buffer.commit")
        self.assertEqual((await self.read())["error"]["code"], "input_audio_buffer_commit_empty")
        await self.send("session.update", session={"type":"transcription","audio":{"input":{
            "turn_detection":{"type":"semantic_vad"}}}})
        self.assertEqual((await self.read())["error"]["param"], "session.audio.input.turn_detection.type")
        await self.configure(manual=True)
        await self.send("input_audio_buffer.append", audio=bytes(32000))
        await self.send("input_audio_buffer.clear")
        self.assertEqual((await self.read())["type"], "input_audio_buffer.cleared")
        await self.send("input_audio_buffer.append", audio=bytes(32000))
        events = await self.drain()
        self.assertEqual(events[-1]["transcript"], "")

    async def test_capacity_is_shared_and_released(self):
        await self.configure(manual=True)
        self.assertTrue(self.capacity.acquire())
        await self.send("input_audio_buffer.append", audio=bytes(16000))
        events = await self.drain()
        self.assertEqual(events[-1]["error"]["code"], "resource_exhausted")
        self.capacity.release()

    async def test_next_segment_arrives_during_asr_and_disconnect_aborts(self):
        entered = asyncio.Event()
        closed = asyncio.Event()

        async def blocked(**kwargs):
            try:
                entered.set()
                await asyncio.Event().wait()
                yield "字", "字", True
            finally:
                closed.set()

        self.infer = blocked
        await self.configure()
        audio = np.full(3200, 8000, dtype="<i2").tobytes()
        await self.send("input_audio_buffer.append", audio=audio + bytes(16000))
        await asyncio.wait_for(entered.wait(), 2)
        await self.send("input_audio_buffer.append", audio=audio)
        started = []
        while len(started) < 2:
            event = await asyncio.wait_for(self.read(), 2)
            if event["type"] == "input_audio_buffer.speech_started":
                started.append(event["item_id"])
        self.assertNotEqual(*started)
        self.call.cancel()
        await asyncio.wait_for(closed.wait(), 2)
        for _ in range(50):
            if (await self.vad.client.health())["sessions"] == 0:
                break
            await asyncio.sleep(.02)
        self.assertEqual((await self.vad.client.health())["sessions"], 0)
        self.assertEqual(self.capacity.active, 0)

    async def test_vad_failure_finishes_open_item(self):
        await self.configure()
        audio = np.full(3200, 8000, dtype="<i2").tobytes()
        await self.send("input_audio_buffer.append", audio=audio)
        started = await self.read()
        self.assertEqual(started["type"], "input_audio_buffer.speech_started")
        self.vad.process.terminate()
        with self.assertRaises(UnavailableError):
            await self.vad.wait_failure()
        events = []
        with self.assertRaises(grpc.aio.AioRpcError) as aborted:
            while True:
                events.append(await self.read())
        self.assertEqual(aborted.exception.code(), grpc.StatusCode.UNAVAILABLE)
        failed = [e for e in events if e["type"].endswith("transcription.failed")]
        self.assertEqual([e["item_id"] for e in failed], [started["item_id"]])

    async def test_default_and_partial_updates_preserve_energy(self):
        await self.send("session.update", session={"type": "transcription"})
        event = await self.read()
        self.assertEqual(event["type"], "session.updated")
        self.assertEqual(event["session"]["audio"]["input"]["transcription"]["model"], DEFAULT_MODEL)
        await self.send("session.update", session={"type": "transcription", "audio": {"input": {
            "turn_detection": {"type": "server_vad", "create_response": False}}}})
        event = await self.read()
        self.assertEqual(event["session"]["audio"]["input"]["transcription"]["model"], DEFAULT_MODEL)
        await self.drain()

    async def test_unknown_names_report_error_and_accept_correction(self):
        for model in ("", "default-audio", "qwen3-asr-firered", "qwen3-asr-EnERgY"):
            await self.send("session.update", event_id="model-test", session={"type": "transcription", "audio": {
                "input": {"transcription": {"model": model}}}})
            error = (await self.read())["error"]
            self.assertEqual(error["param"], "session.audio.input.transcription.model")
            self.assertEqual(error["code"], "model_not_found")
            self.assertEqual(error["event_id"], "model-test")
        await self.configure()
        await self.drain()
