"""CPU 回退常规执行；实机测试须显式指定 CUDA 设备并开启开关。"""

import os
from types import SimpleNamespace
import unittest

try:
    import torch
    from qwen_asr.backends.cuda.linear import CUDASmallLinearMethod, small_linear
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Torch/vLLM/Triton not installed')
class LinearFallbackTest(unittest.TestCase):
    def test_cpu_and_bias_keep_original_linear_behavior(self):
        weight = torch.randn(12, 16)
        x = torch.randn(3, 16)
        bias = torch.randn(12)
        method = CUDASmallLinearMethod()
        actual = method.apply(SimpleNamespace(weight=weight), x, bias)
        torch.testing.assert_close(actual, torch.nn.functional.linear(x, weight, bias))


@unittest.skipUnless(torch is not None and os.environ.get('QWEN_ASR_TEST_CUDA') == '1',
                     'Set CUDA_VISIBLE_DEVICES and QWEN_ASR_TEST_CUDA=1 for GPU validation')
class CUDASmallLinearTest(unittest.TestCase):
    def test_supported_shapes_and_prefill_match_reference_without_mutating_weights(self):
        torch.manual_seed(20261105)
        for n, k in ((4096, 2048), (2048, 2048), (2048, 6144)):
            weight = torch.randn(n, k, device='cuda', dtype=torch.bfloat16) * .02
            saved = weight.clone()
            for m in (1, 2, 3, 4, 7, 8, 9, 32):
                with self.subTest(shape=(m, n, k)), torch.inference_mode():
                    x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
                    actual = small_linear(x, weight)
                    expected = torch.nn.functional.linear(x, weight)
                    self.assertLessEqual((actual.float()-expected.float()).abs().max().item(), .0625)
                    cosine = torch.nn.functional.cosine_similarity(
                        actual.float().flatten(), expected.float().flatten(), dim=0).item()
                    self.assertGreaterEqual(cosine, .9999)
            self.assertTrue(torch.equal(weight, saved))

    def test_noncontiguous_input_and_bias_use_original_method(self):
        method = CUDASmallLinearMethod()
        weight = torch.randn(2048, 2048, device='cuda', dtype=torch.bfloat16)
        x = torch.randn(4, 4096, device='cuda', dtype=torch.bfloat16)[:, ::2]
        bias = torch.randn(2048, device='cuda', dtype=torch.bfloat16)
        with torch.inference_mode():
            for value in (None, bias):
                actual = method.apply(SimpleNamespace(weight=weight), x, value)
                expected = torch.nn.functional.linear(x, weight, value)
                torch.testing.assert_close(actual, expected)

    def test_dynamic_compile_preserves_decode_after_prefill(self):
        class Projection(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.randn(4096, 2048, device='cuda', dtype=torch.bfloat16)*.02,
                    requires_grad=False)
                self.method = CUDASmallLinearMethod()

            def forward(self, x):
                return self.method.apply(self, x)

        module = Projection()
        compiled = torch.compile(module, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            for m in (32, 1, 4, 8):
                x = torch.randn(m, 2048, device='cuda', dtype=torch.bfloat16)
                torch.testing.assert_close(compiled(x), module(x), rtol=.01, atol=.02)
            x = torch.randn(4, 2048, device='cuda', dtype=torch.bfloat16)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profile:
                compiled(x)
                torch.cuda.synchronize()
        self.assertTrue(any('_split_k' in event.name for event in profile.events()),
                        'Decode kernel disappeared after tracing the prefill shape')

    def test_graph_replay_uses_new_inputs(self):
        x = torch.randn(4, 2048, device='cuda', dtype=torch.bfloat16)
        weight = torch.randn(4096, 2048, device='cuda', dtype=torch.bfloat16)*.02
        with torch.inference_mode():
            small_linear(x, weight)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = small_linear(x, weight)
            for _ in range(3):
                x.copy_(torch.randn_like(x))
                graph.replay()
                expected = torch.nn.functional.linear(x, weight)
                torch.testing.assert_close(output, expected, rtol=.01, atol=.02)

    def test_operator_schema_and_fake_tensor(self):
        x = torch.randn(4, 2048, device='cuda', dtype=torch.bfloat16)
        weight = torch.randn(4096, 2048, device='cuda', dtype=torch.bfloat16)*.02
        torch.library.opcheck(small_linear, (x, weight),
                              test_utils=('test_schema', 'test_faketensor'))
