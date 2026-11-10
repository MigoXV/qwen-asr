import os
import threading
import unittest

try:
    import torch
    from qwen_asr.backends.cuda.encoder_graph import EncoderGraphCache
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Torch not installed')
class EncoderGraphFallbackTest(unittest.TestCase):
    def test_cpu_falls_back_without_cuda_initialization(self):
        cache = EncoderGraphCache(lambda h, lengths, maximum: h+1)
        x = torch.zeros(2, 16)
        output = cache(x, torch.tensor([0, 2]), None)
        torch.testing.assert_close(output, x+1)
        self.assertEqual(cache.stats['eager'], 1)
        self.assertFalse(cache.entries)


@unittest.skipUnless(torch is not None and os.environ.get('QWEN_ASR_TEST_CUDA') == '1',
                     'Set CUDA_VISIBLE_DEVICES and QWEN_ASR_TEST_CUDA=1 for GPU validation')
class EncoderGraphTest(unittest.TestCase):
    @staticmethod
    def forward(hidden, lengths, maximum):
        return hidden.sin() + lengths[1].to(hidden.dtype)

    def test_replay_updates_lengths_and_preserves_retained_outputs(self):
        cache = EncoderGraphCache(self.forward)
        x = torch.randn(8, 1024, device='cuda', dtype=torch.bfloat16)
        lengths = torch.tensor([0, 3, 4, 8], device='cuda', dtype=torch.int32)
        maximum = torch.tensor(4)
        with torch.inference_mode():
            for _ in range(3):
                actual = cache(x, lengths, maximum)
                torch.testing.assert_close(actual, self.forward(x, lengths, maximum))
            retained = actual.clone()
            x.copy_(torch.randn_like(x))
            lengths.copy_(torch.tensor([0, 4, 5, 8], device='cuda', dtype=torch.int32))
            updated = cache(x, lengths, maximum)
            torch.testing.assert_close(updated, self.forward(x, lengths, maximum))
            torch.testing.assert_close(actual, retained)
        self.assertEqual(cache.stats['captures'], 1)
        self.assertEqual(cache.stats['replays'], 2)

    def test_profile_and_history_limits_evict_old_graphs(self):
        cache = EncoderGraphCache(self.forward)
        cache.max_entries = 1
        cache.max_history = 2
        with torch.inference_mode():
            for size in (4, 8, 12):
                x = torch.randn(size, 1024, device='cuda', dtype=torch.bfloat16)
                lengths = torch.tensor([0, size], device='cuda', dtype=torch.int32)
                maximum = torch.tensor(size)
                for _ in range(3):
                    actual = cache(x, lengths, maximum)
                    torch.testing.assert_close(actual, self.forward(x, lengths, maximum))
        self.assertEqual(len(cache.entries), 1)
        self.assertEqual(len(cache.seen), 2)
        self.assertEqual(cache.stats['evictions'], 2)

    def test_other_thread_cannot_use_worker_graph(self):
        cache = EncoderGraphCache(self.forward)
        errors = []
        def call():
            try:
                cache(torch.zeros(1, 1024), torch.tensor([0, 1]), None)
            except RuntimeError as error:
                errors.append(str(error))
        thread = threading.Thread(target=call)
        thread.start()
        thread.join()
        self.assertEqual(errors, ['Encoder graph must run on its owning Worker thread'])
