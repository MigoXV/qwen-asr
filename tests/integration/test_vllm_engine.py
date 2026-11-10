from __future__ import annotations

import unittest

from qwen_asr.engines.vllm.engine import VLLMEngine

from tests.fakes import FakeLLM, FakeSamplingParams


class VLLMEngineLifecycleTest(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def make_inferencer(llm: FakeLLM) -> VLLMEngine:
        return VLLMEngine(
            model=llm,
            sampling_params=FakeSamplingParams(),
        )

    async def test_complete_request_is_not_aborted(self):
        llm = FakeLLM()
        inferencer = self.make_inferencer(llm)

        chunks = [
            chunk
            async for chunk in inferencer.generate_stream(
                {"script": [("你", False), ("你好", True)]}
            )
        ]

        self.assertEqual([chunk.text for chunk in chunks], ["你", "好"])
        self.assertEqual([chunk.token_ids for chunk in chunks], [(ord('你'),), (ord('好'),)])
        self.assertEqual(llm.llm_engine.aborted_ids, [])
        self.assertEqual(llm.active_request_ids, set())

    async def test_closing_stream_aborts_request_immediately(self):
        llm = FakeLLM(step_delay=0.01)
        inferencer = self.make_inferencer(llm)
        stream = inferencer.generate_stream(
            {"script": [("你", False), ("你好", False), ("你好啊", True)]}
        )

        self.assertEqual((await anext(stream)).text, "你")
        await stream.aclose()

        self.assertEqual(len(llm.llm_engine.aborted_ids), 1)
        self.assertEqual(llm.active_request_ids, set())

    async def test_token_ids_are_preserved_even_when_text_is_empty(self):
        from types import SimpleNamespace
        class Model:
            async def generate(self, *args, **kwargs):
                yield SimpleNamespace(outputs=[SimpleNamespace(text='', token_ids=[5, 6])])
        engine = VLLMEngine(Model(), FakeSamplingParams())
        chunks = [chunk async for chunk in engine.generate_stream({})]
        self.assertEqual(len(chunks), 1)
        self.assertEqual((chunks[0].text, chunks[0].token_ids), ('', (5, 6)))

    async def test_shutdown_is_idempotent_and_survives_caller_cancel(self):
        import asyncio
        from unittest.mock import AsyncMock
        llm = FakeLLM()
        entered = asyncio.Event()
        release = asyncio.Event()
        async def shutdown():
            entered.set()
            await release.wait()
        llm.shutdown = AsyncMock(side_effect=shutdown)
        engine = self.make_inferencer(llm)
        task = asyncio.create_task(engine.aclose())
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        release.set()
        await engine.aclose()
        llm.shutdown.assert_awaited_once()

    async def test_failed_engine_is_reported_without_waiting_for_a_request(self):
        from types import SimpleNamespace
        from qwen_asr.engines.errors import EngineUnavailable
        engine = VLLMEngine(SimpleNamespace(errored=True), FakeSamplingParams())
        with self.assertRaises(EngineUnavailable):
            await engine.wait_failure()

    async def test_unsupported_options_fail_before_model_creation(self):
        from unittest.mock import patch
        from qwen_asr.configs import EngineConfig
        with patch('qwen_asr.engines.vllm.engine.AsyncLLMEngine.from_engine_args') as create:
            with self.assertRaises(ValueError):
                VLLMEngine.load(EngineConfig('/model', 256, {'not_a_vllm_option': True}))
            create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
