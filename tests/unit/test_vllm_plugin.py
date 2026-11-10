import os
import unittest
from unittest.mock import patch

from qwen_asr.backends.vllm_plugin import register_qwen_asr


class VLLMPluginTest(unittest.TestCase):
    def test_registration_repeatable_and_selected(self):
        with patch.dict(os.environ, QWEN_ASR_BACKEND='cuda'), \
             patch('qwen_asr.backends.vllm_plugin.validate_device'), \
             patch('vllm.ModelRegistry.register_model') as register:
            register_qwen_asr()
            register_qwen_asr()
        self.assertEqual(register.call_count, 2)
        self.assertEqual(register.call_args.args[1],
                         'qwen_asr.backends.cuda.model:Qwen3ASRForConditionalGeneration')

    def test_310p_preserves_native_registration(self):
        with patch.dict(os.environ, QWEN_ASR_BACKEND='ascend-310p'), \
             patch('qwen_asr.backends.vllm_plugin.validate_device'), \
             patch('vllm.ModelRegistry.register_model') as register:
            register_qwen_asr()
            register.assert_not_called()
