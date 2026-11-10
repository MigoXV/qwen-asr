import asyncio
from io import BytesIO
import threading
import unittest
import wave

import grpc

from qwen_asr.application import supervise
from qwen_asr.engines.errors import EngineCapacityExceeded, EngineUnavailable
from qwen_asr.inferencers.audio import decode_audio
from qwen_asr.inferencers.preprocessing import Preprocessor
from qwen_asr.servicer.servicer import ASRServicer
from tests.fakes import FakeContext, FakeAbortError


class AudioContractTest(unittest.TestCase):
    def test_pcm_boundaries_and_validation(self):
        self.assertEqual(len(decode_audio(b'\0\0' * 300, 10)), 300)
        for audio, rate in ((b'', 16000), (b'\0', 16000), (b'\0\0', 0),
                            (b'\0\0' * 301, 10), (b'RIFFbad', 16000)):
            with self.subTest(rate=rate, size=len(audio)), self.assertRaises(ValueError):
                decode_audio(audio, rate)

    def test_wav_chunks_and_sample_rate(self):
        target = BytesIO()
        with wave.open(target, 'wb') as wav:
            wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
            wav.writeframes(b'\0\0' * 8)
        self.assertEqual(len(decode_audio(target.getvalue(), 8000)), 8)
        with self.assertRaises(ValueError):
            decode_audio(target.getvalue(), 16000)


class AsyncLifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_thread_keeps_capacity_until_actual_completion(self):
        executor = Preprocessor(threads=1, capacity=1)
        entered = threading.Event()
        release = threading.Event()
        def work():
            entered.set()
            release.wait(3)
            return 1
        task = asyncio.create_task(executor.run(work))
        try:
            await asyncio.to_thread(entered.wait, 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(executor.pending, 1)
            with self.assertRaises(EngineCapacityExceeded):
                await executor.run(lambda: 2)
        finally:
            release.set()
            await executor.aclose()
        self.assertEqual(executor.pending, 0)
        with self.assertRaises(EngineUnavailable):
            await executor.run(lambda: 3)

    async def test_engine_failure_stops_server_before_cancelling_waiter(self):
        closed = asyncio.Event()
        class Server:
            async def wait_closed(self):
                try:
                    await asyncio.Event().wait()
                finally:
                    assert closed.is_set()
            async def aclose(self):
                closed.set()
        class Engine:
            async def wait_failure(self):
                await asyncio.sleep(0)
                raise EngineUnavailable('failed')
        with self.assertRaises(EngineUnavailable):
            await supervise(Engine(), Server(), asyncio.Event())
        self.assertTrue(closed.is_set())

    async def test_deadline_covers_waiting_for_request_audio(self):
        class Waiting(ASRServicer):
            async def _recognize(self, iterator, context):
                await asyncio.Event().wait()
                yield None
        servicer = Waiting(object(), request_timeout=.01)
        with self.assertRaises(FakeAbortError) as error:
            await anext(servicer.StreamingRecognize(None, FakeContext()))
        self.assertEqual(error.exception.code, grpc.StatusCode.DEADLINE_EXCEEDED)
        self.assertEqual(servicer.active_requests, 0)


class PreparationBoundaryTest(unittest.IsolatedAsyncioTestCase):
    async def test_cold_and_large_jobs_stay_off_loop_with_bounded_inline_profile(self):
        from qwen_asr.inferencers.pipeline import ASRPipeline
        owner = threading.get_ident()
        seen = []
        class Adapter:
            def prepare(self, audio, sample_rate, context='', language=None):
                seen.append(threading.get_ident())
                return {}
            async def transcribe_stream(self, inputs):
                yield '你好'
        pool = Preprocessor(threads=1, capacity=1)
        pipeline = ASRPipeline(Adapter(), pool, inline_audio_bytes=32)
        try:
            for data, context in ((b'\0\0', ''), (b'\0\0', ''),
                                  (b'\0\0' * 32, ''), (b'\0\0', '词' * 4097)):
                _ = [x async for x in pipeline.infer(audio_bytes=data, sample_rate=16000,
                    language_code='zh', interim_results=False, context=context)]
        finally:
            await pool.aclose()
        self.assertNotEqual(seen[0], owner)
        self.assertEqual(seen[1], owner)
        self.assertNotEqual(seen[2], owner)
        self.assertNotEqual(seen[3], owner)


class FrontendReadinessTest(unittest.IsolatedAsyncioTestCase):
    async def test_stop_during_warmup_closes_stream(self):
        from qwen_asr.application import warm_frontend_or_stop
        entered = asyncio.Event()
        closed = asyncio.Event()
        stop = asyncio.Event()
        class Pipeline:
            async def infer(self, **kwargs):
                try:
                    entered.set()
                    await asyncio.Event().wait()
                    yield None
                finally:
                    closed.set()
        task = asyncio.create_task(warm_frontend_or_stop(Pipeline(), stop))
        await entered.wait()
        stop.set()
        self.assertFalse(await task)
        self.assertTrue(closed.is_set())

    async def test_warmup_failure_and_timeout_do_not_mark_ready(self):
        from qwen_asr.application import warm_frontend_or_stop
        class Failing:
            async def infer(self, **kwargs):
                raise ValueError('processor failed')
                yield None
        with self.assertRaisesRegex(ValueError, 'processor failed'):
            await warm_frontend_or_stop(Failing(), asyncio.Event())
        closed = asyncio.Event()
        class Hanging:
            async def infer(self, **kwargs):
                try:
                    await asyncio.Event().wait()
                    yield None
                finally:
                    closed.set()
        with self.assertRaises(TimeoutError):
            await warm_frontend_or_stop(Hanging(), asyncio.Event(), timeout=.01)
        self.assertTrue(closed.is_set())
