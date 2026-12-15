import asyncio
import base64
from importlib.util import find_spec
from itertools import product
import unittest

from aiohttp import WSServerHandshakeError

from tests.integration.http_fixture import HTTPFixture


def audio(pcm):
    return {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}


class RealtimeWebSocketTest(HTTPFixture):
    async def connect(self, query="", manual=False):
        ws = await self.client.ws_connect(self.base + "/realtime?intent=transcription" + query)
        self.addAsyncCleanup(ws.close)
        created = await ws.receive_json(timeout=2)
        self.assertEqual(created["type"], "session.created")
        self.assertEqual(created["session"]["audio"]["input"]["transcription"]["model"], "qwen3-asr")
        inputs = {"transcription": {"model": "qwen3-asr"}}
        if manual:
            inputs["turn_detection"] = None
        await ws.send_json({"type": "session.update", "session": {
            "type": "transcription", "audio": {"input": inputs}}})
        self.assertEqual((await ws.receive_json(timeout=2))["type"], "session.updated")
        return ws

    async def test_vad_extensions_opt_in(self):
        for query in ("", "&x_aha=v1"):
            ws = await self.connect(query)
            utterance = b"\x00\x20" * 12000 + bytes(24000)
            await ws.send_json(audio(utterance * 2))
            events = []
            finals = []
            while len(finals) < 2:
                event = await ws.receive_json(timeout=2)
                events.append(event)
                if event["type"].endswith("transcription.completed"):
                    finals.append(event)
            items = [e["item_id"] for e in finals]
            self.assertNotEqual(*items)
            commits = [e for e in events if e["type"] == "input_audio_buffer.committed"]
            self.assertEqual([e["item_id"] for e in commits], items)
            self.assertEqual([e["previous_item_id"] for e in commits], [None, items[0]])
            for final in finals:
                segment = [e for e in events if e.get("item_id") == final["item_id"]]
                types = [e["type"] for e in segment]
                self.assertEqual("x_aha.vad.turn_completed" in types, bool(query))
                self.assertIn("input_audio_buffer.speech_started", types)
                self.assertEqual(final["transcript"], "你好")
                self.assertEqual("".join(e.get("delta", "") for e in segment), final["transcript"])
            await ws.close()
            await self.assert_released()

    async def test_legacy_model_names_are_rejected(self):
        async with self.client.ws_connect(self.base + "/realtime?intent=transcription") as ws:
            await ws.receive_json(timeout=2)
            for model in ("qwen3-asr-energy", "qwen3-asr-firered"):
                await ws.send_json({"type": "session.update", "session": {
                    "type": "transcription", "audio": {"input": {"transcription": {"model": model}}}}})
                event = await ws.receive_json(timeout=2)
                self.assertEqual(event["type"], "error")
                self.assertEqual(event["error"]["code"], "model_not_found")

    async def test_soft_prompt_update_preserves_text_and_previous_selection(self):
        self.resources.soft_prompt_names = frozenset({"names"})
        for query, manual in product(("", "&x_aha=v1"), (True, False)):
            ws = await self.connect(query, manual=manual)

            async def update(prompt):
                await ws.send_json({"type": "session.update", "session": {"audio": {"input": {
                    "transcription": {"prompt": prompt},
                }}}})
                return await ws.receive_json(timeout=2)

            self.assertEqual((await update("<soft-prompt names>\nfoo\nbar"))["type"], "session.updated")
            rejected = await update("<soft-prompt unknown>")
            self.assertEqual(rejected["error"]["code"], "invalid_request")
            self.assertEqual(rejected["error"]["param"], "session.audio.input.transcription.prompt")
            await ws.send_json(audio(b"\x00\x20" * 12000 + bytes(24000)))
            if manual:
                await ws.send_json({"type": "input_audio_buffer.commit"})
            aha_turns = set()
            while True:
                event = await ws.receive_json(timeout=2)
                if event["type"] == "x_aha.vad.turn_completed":
                    aha_turns.add(event["item_id"])
                if event["type"] == "conversation.item.input_audio_transcription.completed":
                    break
            self.assertEqual(aha_turns, {event["item_id"]} if query and not manual else set())
            self.assertEqual(self.calls[-1]["soft_prompt"], "names")
            self.assertEqual(self.calls[-1]["context"], "foo\nbar")
            await ws.close()
            await self.assert_released()

    async def test_soft_prompt_logs_initial_selection_and_changes(self):
        self.resources.soft_prompt_names = frozenset({"names", "other"})
        with self.assertLogs("qwen_asr.servicer.realtime.session", level="INFO") as logs:
            ws = await self.connect(manual=True)
            for prompt in ("<soft-prompt names>\nfoo", "<soft-prompt names>\nbar", "<soft-prompt other>", ""):
                await ws.send_json({"type": "session.update", "session": {"audio": {"input": {
                    "transcription": {"prompt": prompt},
                }}}})
                event = await ws.receive_json(timeout=2)
                self.assertEqual(event["type"], "session.updated")
        session_id = event["session"]["id"]
        self.assertEqual([record.getMessage() for record in logs.records], [
            f"Realtime session_id={session_id} soft_prompt={key!r}"
            for key in (None, "names", "other", None)
        ])

    async def test_bad_frames_recover_and_disconnect_aborts(self):
        self.block = True
        ws = await self.connect(manual=True)
        for invalid in ("{", '[]', '{"type":"input_audio_buffer.append","audio":"!"}'):
            await ws.send_str(invalid)
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "error")
        await ws.send_json(audio(b"\x00\x20" * 1000))
        await ws.send_json({"type": "input_audio_buffer.clear"})
        self.assertEqual((await ws.receive_json(timeout=2))["type"], "input_audio_buffer.cleared")
        await ws.send_json(audio(b"\x00\x20" * 1600))
        await ws.send_json({"type": "input_audio_buffer.commit"})
        await asyncio.wait_for(self.started.wait(), 2)
        self.assertEqual(len(self.calls[0]["audio_bytes"]), 3200)
        await ws.close()
        await asyncio.wait_for(self.closed.wait(), 2)
        await self.assert_released()

    async def test_handshake_and_shutdown(self):
        self.resources.sessions.limit = 1
        for query in ("", "?intent=transcription&model=extra", "?intent=transcription&x_aha=bad"):
            with self.assertRaises(WSServerHandshakeError) as error:
                await self.client.ws_connect(self.base + "/realtime" + query)
            self.assertEqual(error.exception.status, 400)
        ws = await self.connect()
        with self.assertRaises(WSServerHandshakeError) as error:
            await self.connect()
        self.assertEqual(error.exception.status, 429)
        await ws.send_json(audio(b"\x00\x20" * 1600))
        await self.server.aclose()
        await self.assert_released()
        self.assertFalse(self.calls)

    @unittest.skipUnless(find_spec("aha"), "requires aha-python")
    async def test_aha_sdk(self):
        from aha import AsyncAudioHarness, AudioFormat

        async with AsyncAudioHarness(base_url=self.base, proxy=None) as client:
            async with client.transcriptions.connect(
                model="qwen3-asr", audio=AudioFormat.pcm16(16000)
            ) as session:
                await session.send_audio(b"\x00\x20" * 8000 + bytes(16000))
                events = session.events()
                kinds = []
                while True:
                    event = await asyncio.wait_for(anext(events), 4)
                    kinds.append(event.type)
                    if event.type.endswith("transcription.completed"):
                        self.assertEqual(event.transcript, "你好")
                        break
                self.assertIn("x_aha.vad.physical_speech_started", kinds)
        await self.assert_released()
