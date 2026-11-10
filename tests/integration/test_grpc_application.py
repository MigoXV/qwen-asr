"""真实 gRPC 传输和应用资源回收；不加载模型或设备。"""

import asyncio
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import grpc

from qwen_asr.application import serve
from qwen_asr.configs import BackendName, EngineOptions, ServingConfig
from qwen_asr.engines.base import GenerationChunk
from tests.fakes import TextTokenizer
from qwen_asr.protos.asr.ux_speech_pb2 import (
    RecognitionConfig, StreamingRecognitionConfig, StreamingRecognizeRequest,
)
from qwen_asr.protos.asr.ux_speech_pb2_grpc import UxSpeechStub


class FakeEngine:
    def __init__(self):
        self.closed = False
        self.cancelled = asyncio.Event()
        self.started = asyncio.Event()
        self.block = False

    async def generate_stream(self, inputs):
        self.started.set()
        try:
            text = 'language Chinese<asr_text>你'
            yield GenerationChunk(text, tuple(map(ord, text)))
            if self.block:
                await asyncio.Event().wait()
            yield GenerationChunk('好', (ord('好'),))
        finally:
            self.cancelled.set()

    async def wait_failure(self):
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


async def requests(audio=b'\0\0' * 16000, rate=16000, language='zh', interim=True):
    yield StreamingRecognizeRequest(streaming_config=StreamingRecognitionConfig(
        config=RecognitionConfig(encoding=RecognitionConfig.LINEAR16,
                                 sample_rate_hertz=rate, language_code=language), interim_results=interim))
    yield StreamingRecognizeRequest(audio_content=audio)


class GRPCApplicationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = FakeEngine()
        self.processor = Mock()
        self.processor.tokenizer = TextTokenizer()
        self.processor.apply_chat_template.return_value = 'prompt:'
        factory = SimpleNamespace(from_pretrained=Mock(return_value=self.processor))
        self.patches = [patch('qwen_asr.application.validate_device'),
                        patch('qwen_asr.backends.cuda.backend.kv_cache_bytes', return_value=16 * 1024**2),
                        patch('qwen_asr.backends.vllm_plugin.register_qwen_asr'),
                        patch('qwen_asr.application.import_module', return_value=SimpleNamespace(Processor=factory)),
                        patch('qwen_asr.engines.vllm.engine.VLLMEngine.load', return_value=self.engine)]
        # 注册表保持真实的 CUDA 选择，仅替换 Processor 加载所需的属性名。
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        from qwen_asr.backends.registry import get_backend
        from dataclasses import replace
        backend = replace(get_backend(BackendName.CUDA), processor_entrypoint='fake:Processor')
        item = patch('qwen_asr.application.get_backend', return_value=backend)
        item.start()
        self.addCleanup(item.stop)
        self.patches.append(item)
        self.port = free_port()
        self.task = asyncio.create_task(serve(BackendName.CUDA, EngineOptions('/model'),
                                              ServingConfig(port=self.port, shutdown_grace=.05, request_timeout=.2)))
        self.channel = grpc.aio.insecure_channel(f'127.0.0.1:{self.port}')
        await asyncio.wait_for(self.channel.channel_ready(), 5)
        self.engine.cancelled.clear()  # 前端预热已完成；后续断言只观察本次 RPC。
        self.engine.started.clear()
        self.stub = UxSpeechStub(self.channel)

    async def asyncTearDown(self):
        await self.channel.close()
        self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass
        finally:
            for item in reversed(self.patches):
                item.stop()
        self.assertTrue(self.engine.closed)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', self.port))

    async def test_real_transport_preserves_incremental_and_final_results(self):
        results = [r async for r in self.stub.StreamingRecognize(requests(), timeout=2)]
        self.assertEqual(results[-1].results[0].alternative.transcript, '你好')
        self.assertTrue(results[-1].results[0].is_final)
        self.assertFalse(results[0].results[0].is_final)

    async def test_invalid_audio_maps_to_invalid_argument(self):
        with self.assertRaises(grpc.aio.AioRpcError) as error:
            _ = [r async for r in self.stub.StreamingRecognize(requests(rate=0), timeout=2)]
        self.assertEqual(error.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)

    async def test_client_cancel_closes_generation(self):
        self.engine.block = True
        call = self.stub.StreamingRecognize(requests(), timeout=2)
        await call.read()
        call.cancel()
        await asyncio.wait_for(self.engine.cancelled.wait(), 1)

    async def test_server_deadline_aborts_generation_without_client_deadline(self):
        self.engine.block = True
        call = self.stub.StreamingRecognize(requests())
        await call.read()
        with self.assertRaises(grpc.aio.AioRpcError) as error:
            await asyncio.wait_for(call.read(), 2)
        self.assertEqual(error.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
        await asyncio.wait_for(self.engine.cancelled.wait(), 1)

    async def test_output_limit_is_an_error_without_successful_final_and_recovers(self):
        for interim in (True, False):
            results = []
            self.engine.cancelled.clear()
            with self.assertRaises(grpc.aio.AioRpcError) as error:
                # 0.1 秒音频的预算为 1 token；第二个正文 token 超限。
                async for result in self.stub.StreamingRecognize(
                        requests(audio=b'\0\0' * 1600, interim=interim), timeout=2):
                    results.append(result)
            self.assertEqual(error.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)
            self.assertTrue(error.exception.details().startswith('CHINESE_OUTPUT_TOKEN_LIMIT_EXCEEDED'))
            self.assertFalse(any(r.results[0].is_final for r in results))
            self.assertEqual([r.results[0].alternative.transcript for r in results],
                             ['你'] if interim else [])
            await asyncio.wait_for(self.engine.cancelled.wait(), 1)
            recovered = [r async for r in self.stub.StreamingRecognize(requests(), timeout=2)]
            self.assertTrue(recovered[-1].results[0].is_final)

    async def test_chinese_and_english_limits_are_isolated_under_concurrency(self):
        async def recognize(language):
            try:
                results = [r async for r in self.stub.StreamingRecognize(
                    requests(audio=b'\0\0' * 160, language=language), timeout=2)]
                return results[-1].results[0].is_final
            except grpc.aio.AioRpcError as exc:
                return exc.code()
        chinese, english = await asyncio.gather(recognize('zh'), recognize('en'))
        self.assertEqual(chinese, grpc.StatusCode.RESOURCE_EXHAUSTED)
        self.assertIs(english, True)


class StartupFailureTest(unittest.IsolatedAsyncioTestCase):
    async def test_server_start_failure_closes_engine_and_restores_process_state(self):
        import os
        import signal
        from unittest.mock import AsyncMock
        engine = FakeEngine()
        processor = SimpleNamespace(from_pretrained=Mock(return_value=Mock()))
        previous_signal = signal.getsignal(signal.SIGTERM)
        with patch.dict(os.environ, QWEN_ASR_BACKEND='cpu'), \
             patch('qwen_asr.backends.cuda.backend.kv_cache_bytes', return_value=16 * 1024**2), \
             patch('qwen_asr.application.validate_device'), \
             patch('qwen_asr.backends.vllm_plugin.register_qwen_asr'), \
             patch('qwen_asr.application.import_module', return_value=SimpleNamespace(Qwen3ASRProcessor=processor)), \
             patch('qwen_asr.engines.vllm.engine.VLLMEngine.load', return_value=engine), \
             patch('qwen_asr.servicer.server.GRPCServer.start', new_callable=AsyncMock,
                   side_effect=RuntimeError('port conflict')):
            with self.assertRaisesRegex(RuntimeError, 'port conflict'):
                await serve(BackendName.CUDA, EngineOptions('/model'),
                            ServingConfig(port=free_port(), max_chinese_tokens_per_second=0))
            self.assertEqual(os.environ['QWEN_ASR_BACKEND'], 'cpu')
        self.assertTrue(engine.closed)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous_signal)
