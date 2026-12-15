import asyncio
import base64
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
import json
import unittest
from unittest.mock import patch

from aiohttp import WSServerHandshakeError
import grpc

from qwen_asr.protos.aha_grpc.v1.aha_realtime_pb2_grpc import AhaRealtimeStub
from qwen_asr.protos.asr.ux_speech_pb2_grpc import UxSpeechStub
from qwen_asr.servicer.server import GRPCServer
from tests.integration.http_fixture import HTTPFixture
from tests.integration.test_grpc_application import requests, use_ephemeral_grpc_port
from tests.unit.test_recording import wav

MODEL = "qwen3-asr"
PCM = b"\x00\x20" * 16000
AUDIO = wav(PCM)


def encoded(data):
    return base64.b64encode(data).decode()


def chat(audio=AUDIO):
    parts = [{"type": "text", "text": "热词"},
             {"type": "input_audio", "input_audio": {"data": encoded(audio), "format": "wav"}}]
    return dict(model=MODEL, messages=[{"role": "system", "content": "词表"},
                                       {"role": "user", "content": parts}])


def responses(audio=AUDIO):
    parts = [{"type": "input_text", "text": "热词"},
             {"type": "input_audio", "audio_url": "data:audio/wav;base64," + encoded(audio)}]
    return dict(model=MODEL, instructions="词表", input=[{"role": "user", "content": parts}])


class HTTPTranscriptionTest(HTTPFixture):
    async def test_long_recording_and_silence(self):
        for pcm, text in ((PCM * 31, "你好你好"), (bytes(len(PCM) * 31), "")):
            self.calls.clear()
            async with self.client.post(self.base + "/audio/transcriptions", data={
                "model": MODEL, "file": BytesIO(wav(pcm)), "prompt": "人名", "language": "zh",
                "response_format": "text", "chunking_strategy": "auto",
            }) as result:
                self.assertEqual(await result.text(), text)
                self.assertEqual(result.content_type, "text/plain")
            self.assertEqual([len(call["audio_bytes"]) // len(PCM) for call in self.calls],
                             [20, 11] if text else [])
            if text:
                self.assertEqual(b"".join(c["audio_bytes"] for c in self.calls), pcm)
                self.assertTrue(all(c["language_code"] == "zh" and c["context"] == "人名" for c in self.calls))
        self.assertEqual((await self.vad.client.health())["sessions"], 0)

    async def test_inline_pcm_and_default_context(self):
        body = responses()
        body.pop("instructions")
        body["input"][0]["content"] = [{"type": "input_audio",
            "audio_url": "data:audio/pcm;base64," + encoded(bytes(48000)),
            "format": {"type": "audio/pcm", "sample_rate": 24000}}]
        async with self.client.post(self.base + "/responses", json=body) as result:
            self.assertEqual((await result.json())["output"][0]["content"][0]["text"], "你好")
        self.assertEqual(self.calls[0]["audio_bytes"], bytes(32000))
        self.assertEqual(self.calls[0]["context"], "默认")

    async def test_invalid_requests_and_limits_never_reach_inference(self):
        async def reject(route, status=400, **kwargs):
            async with self.client.post(self.base + route, **kwargs) as result:
                self.assertEqual(result.status, status)
                self.assertIn("message", (await result.json())["error"])

        for param in ({"file": BytesIO(b"broken")}, {"language": "bogus"}, {"response_format": "srt"},
                      {"chunking_strategy": "none"}, {"stream": "true", "response_format": "text"}):
            await reject("/audio/transcriptions", data={"file": BytesIO(AUDIO), "model": MODEL, **param})
        for param in ({"store": True}, {"previous_response_id": "resp_x"}, {"tools": [{}]},
                      {"input": "no audio"}, {"stream": 1}):
            await reject("/responses", json={**responses(), **param})
        for part in ({"audio_url": "https://example.org/a.wav"}, {"file_id": "file_1"},
                     {"audio_url": "data:audio/wav;base64,!"}, {"audio_url": "data:audio/pcm;base64,AQ=="}):
            body = responses()
            body["input"][0]["content"] = [dict(type="input_audio", **part)]
            await reject("/responses", json=body)
        body = chat()
        body["messages"][1]["content"] *= 2
        await reject("/chat/completions", json=body)
        for model in ("qwen3-asr-energy", "qwen3-asr-firered"):
            await reject("/chat/completions", json={**chat(), "model": model}, status=404)
            await reject("/responses", json={**responses(), "model": model}, status=404)
            await reject("/audio/transcriptions", data={"file": BytesIO(AUDIO), "model": model}, status=404)
        with patch("qwen_asr.servicer.http.inputs.FILE_LIMIT", 100):
            await reject("/audio/transcriptions", data={"file": BytesIO(AUDIO), "model": MODEL}, status=413)
        with patch("qwen_asr.servicer.http.inputs.INLINE_LIMIT", 100):
            await reject("/chat/completions", json=chat(), status=413)
        with patch("qwen_asr.servicer.http.transcription.INLINE_SECONDS", 1):
            await reject("/responses", json=responses(wav(PCM + b"\0\0")), status=413)
        self.assertFalse(self.calls)
        await self.assert_released()

    async def test_segment_timeout_and_stream_failure(self):
        self.resources.config = replace(self.config, request_timeout=.1)
        self.block = True
        async with self.client.post(self.base + "/responses", json=responses()) as result:
            self.assertEqual(result.status, 504)
        self.assertTrue(self.closed.is_set())
        for path, body in (("/responses", responses()), ("/chat/completions", chat())):
            async with self.client.post(self.base + path, json=dict(body, stream=True)) as result:
                events = [json.loads(line[6:]) for line in (await result.text()).splitlines()
                          if line.startswith("data: ")]
            if path == "/responses":
                self.assertEqual(events[-1]["type"], "response.failed")
                self.assertEqual(events[-1]["response"]["error"]["code"], "deadline_exceeded")
            else:
                self.assertEqual(events[-1]["error"]["code"], "deadline_exceeded")
        self.block = False
        async with self.client.post(self.base + "/responses", json=responses()) as result:
            self.assertEqual(result.status, 200)
        await self.assert_released()

    async def test_total_timeout_includes_upload(self):
        self.resources.config = replace(self.config, http_request_timeout=.1)

        async def stalled():
            yield b"{"
            await asyncio.Event().wait()
        async with self.client.post(self.base + "/responses", data=stalled(),
                                    headers={"Content-Type": "application/json"}) as result:
            self.assertEqual(result.status, 504)
        self.assertFalse(self.calls)
        await self.assert_released()

    async def test_disconnect_cancels_generation_and_vad(self):
        self.block = True
        async with self.client.post(self.base + "/audio/transcriptions", data={
            "file": BytesIO(wav(PCM * 31)), "model": MODEL, "stream": "true"
        }) as result:
            await asyncio.wait_for(self.started.wait(), 4)
            async with self.client.post(self.base + "/responses", json=responses()) as other:
                self.assertEqual(other.status, 429)
            result.close()
        await asyncio.wait_for(self.closed.wait(), 2)
        await self.assert_released()
        self.assertEqual((await self.vad.client.health())["sessions"], 0)

    async def test_grpc_and_websocket_share_session_and_request_capacity(self):
        self.resources.sessions.limit = 1
        server = GRPCServer(self.resources)
        ports = []
        with use_ephemeral_grpc_port(ports.append):
            await server.start()
        self.addAsyncCleanup(server.aclose)
        channel = grpc.aio.insecure_channel(f"127.0.0.1:{ports[0]}")
        self.addAsyncCleanup(channel.close)
        call = AhaRealtimeStub(channel).Connect(metadata=(("intent", "transcription"),), timeout=5)
        await call.read()
        with self.assertRaises(WSServerHandshakeError) as rejected:
            await self.client.ws_connect(self.base + "/realtime?intent=transcription")
        self.assertEqual(rejected.exception.status, 429)
        call.cancel()
        await self.assert_released()

        self.block = True
        stub = UxSpeechStub(channel)
        async with self.client.post(self.base + "/responses", json=dict(responses(), stream=True)):
            await asyncio.wait_for(self.started.wait(), 2)
            with self.assertRaises(grpc.aio.AioRpcError) as rejected:
                await stub.StreamingRecognize(requests(), timeout=2).read()
            self.assertEqual(rejected.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)
        await self.assert_released()
        self.block = False
        results = [r async for r in stub.StreamingRecognize(requests(), timeout=2)]
        self.assertTrue(results[-1].results[0].is_final)


@unittest.skipUnless(find_spec("openai"), "requires the OpenAI SDK")
class OpenAISDKTest(HTTPFixture):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        from openai import AsyncOpenAI
        self.sdk = AsyncOpenAI(api_key="local", base_url=self.base, max_retries=0, timeout=8)
        self.addAsyncCleanup(self.sdk.close)

    async def test_models_and_file(self):
        models = await self.sdk.models.list()
        self.assertEqual([entry.id for entry in models.data], [MODEL])
        options = dict(model=MODEL, file=("recording.wav", AUDIO), language="zh", prompt="热词")
        result = await self.sdk.audio.transcriptions.create(**options)
        self.assertEqual(result.text, "你好")
        stream = await self.sdk.audio.transcriptions.create(**options, stream=True)
        events = [event async for event in stream]
        self.assertEqual([e.delta for e in events[:-1]], ["你", "好"])
        self.assertEqual(events[-1].type, "transcript.text.done")
        self.assertEqual(events[-1].text, result.text)

    async def test_chat_and_responses(self):
        result = await self.sdk.chat.completions.create(**chat())
        self.assertEqual(result.choices[0].message.content, "你好")
        chunks = [c async for c in await self.sdk.chat.completions.create(**chat(), stream=True)]
        self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")
        self.assertEqual("".join(c.choices[0].delta.content or "" for c in chunks), "你好")
        result = await self.sdk.responses.create(**responses(), store=False)
        self.assertEqual(result.output_text, "你好")
        async with self.sdk.responses.stream(**responses(wav(PCM * 31))) as stream:
            events = [event async for event in stream]
            final = await stream.get_final_response()
        self.assertEqual([e.sequence_number for e in events], list(range(len(events))))
        self.assertEqual(events[-1].type, "response.completed")
        self.assertEqual(final.output_text, "你好你好")
        self.assertEqual("".join(e.delta for e in events if e.type == "response.output_text.delta"),
                         final.output_text)
        self.assertTrue(all(call["context"] == "词表\n热词" for call in self.calls))

    async def test_realtime(self):
        async with self.sdk.realtime.connect(extra_query={"intent": "transcription"}) as connection:
            self.assertEqual((await asyncio.wait_for(connection.recv(), 4)).type, "session.created")
            await connection.session.update(session={"type": "transcription", "audio": {"input": {
                "transcription": {"model": MODEL}, "turn_detection": None,
                "format": {"type": "audio/pcm", "rate": 16000}}}})
            self.assertEqual((await asyncio.wait_for(connection.recv(), 4)).type, "session.updated")
            await connection.input_audio_buffer.append(audio=encoded(PCM))
            await connection.input_audio_buffer.commit()
            while True:
                event = await asyncio.wait_for(connection.recv(), 4)
                self.assertNotEqual(event.type, "error")
                self.assertFalse(event.type.startswith("x_aha."))
                if event.type.endswith("transcription.completed"):
                    self.assertEqual(event.transcript, "你好")
                    break
