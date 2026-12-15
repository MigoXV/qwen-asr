from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


@unittest.skipUnless(find_spec("vllm"), "requires vLLM multimodal processing")
class SoftPromptProcessingTest(unittest.TestCase):
    def test_soft_prompt_precedes_text_and_expanded_audio(self):
        import torch
        from vllm.multimodal.parse import EmbeddingItems, MultiModalDataItems
        from qwen_asr.models.vllm.processing import Qwen3ASRMultiModalProcessor

        tokenizer = Mock(pad_token_id=0)
        tokenizer.get_vocab.return_value = {"<|audio_pad|>": 7}
        tokenizer.encode.return_value = [7]
        processor = object.__new__(Qwen3ASRMultiModalProcessor)
        processor.info = Mock()
        processor.info.get_tokenizer.return_value = tokenizer
        processor.info.get_hf_processor.return_value = SimpleNamespace(audio_token="<|audio_pad|>")
        items = MultiModalDataItems({"soft_prompt": EmbeddingItems([torch.zeros(4, 8)], "soft_prompt")})
        fields = Mock()
        fields.get_data.return_value = {"audio_feature_lengths": torch.tensor([9])}
        updates = {update.modality: [[update.resolve(0)]]
                   for update in processor._get_prompt_updates(items, {}, fields)}

        ids, features = processor._apply_prompt_updates([1, 2, 7, 3], updates)

        self.assertEqual(ids, [0, 0, 0, 0, 1, 2, 7, 7, 3])
        self.assertEqual((features["soft_prompt"][0].start_idx, features["soft_prompt"][0].length), (0, 4))
        self.assertEqual((features["audio"][0].start_idx, features["audio"][0].length), (6, 2))
