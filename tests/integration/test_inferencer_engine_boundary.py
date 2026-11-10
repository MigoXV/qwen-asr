import unittest
from unittest.mock import Mock
import numpy as np

from qwen_asr.inferencers.preprocessing import Preprocessor
from qwen_asr.inferencers.vllm import VLLMInferencer
from qwen_asr.engines.base import GenerationChunk
from qwen_asr.engines.vllm.engine import VLLMEngine
from qwen_asr.inferencers.errors import ASROutputLimitExceeded
from tests.fakes import FakeLLM, FakeSamplingParams, TextTokenizer


class RecordingEngine:
    def __init__(self):
        self.inputs = None
        self.closed = False

    async def generate_stream(self, inputs):
        self.inputs = inputs
        try:
            yield GenerationChunk('你', (ord('你'),))
            yield GenerationChunk('好', (ord('好'),))
        finally:
            self.closed = True


class InferencerEngineBoundaryTest(unittest.IsolatedAsyncioTestCase):
    async def test_preserves_audio_context_language_and_closes_stream(self):
        engine = RecordingEngine()
        processor = Mock()
        processor.apply_chat_template.return_value = 'prompt:'
        executor = Preprocessor(threads=1, capacity=2)
        try:
            inferencer = VLLMInferencer(engine, processor, max_chinese_tokens_per_second=0)
            audio = np.ones(16, dtype=np.float32)
            inputs = inferencer.prepare(audio, 16000, context='会议', language='zh')
            stream = inferencer.transcribe_stream(inputs)
            self.assertEqual(await anext(stream), '你')
            await stream.aclose()
            self.assertTrue(engine.closed)
            self.assertEqual(engine.inputs['prompt'], 'prompt:language Chinese<asr_text>')
            self.assertIs(engine.inputs['multi_modal_data']['audio'][0][0], audio)
            self.assertEqual(processor.apply_chat_template.call_args.args[0][0]['content'], '会议')
            self.assertEqual(set(engine.inputs), {'prompt', 'multi_modal_data'})
            self.assertEqual((inputs.num_samples, inputs.sample_rate, inputs.force_language),
                             (16, 16000, 'Chinese'))
        finally:
            await executor.aclose()

    async def test_limit_closes_real_adapter_and_aborts_only_its_request(self):
        llm = FakeLLM(script_factory=lambda inp: [
            ('language Chinese<asr_text>你', False),
            ('language Chinese<asr_text>你好', False),
            ('language Chinese<asr_text>你好啊', True)])
        engine = VLLMEngine(llm, FakeSamplingParams())
        processor = Mock(tokenizer=TextTokenizer())
        processor.apply_chat_template.return_value = 'prompt:'
        inferencer = VLLMInferencer(engine, processor, max_chinese_tokens_per_second=1)
        inputs = inferencer.prepare(np.ones(16000, dtype=np.float32), 16000)
        stream = inferencer.transcribe_stream(inputs)
        self.assertEqual(await anext(stream), 'language Chinese<asr_text>你')
        with self.assertRaises(ASROutputLimitExceeded):
            await anext(stream)
        self.assertEqual(len(llm.llm_engine.aborted_ids), 1)
        self.assertEqual(llm.active_request_ids, set())
        self.assertEqual(engine._requests, set())
