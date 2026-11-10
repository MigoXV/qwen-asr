"""只检查组件选择，不创建 CUDA context 或加载模型权重。"""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from qwen_asr.backends.cuda.model import (
        BaseQwen3ASR, CUDAAudioEncoder, CUDASmallLinearMethod,
        Qwen3ASRForConditionalGeneration,
    )
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Torch/vLLM/Triton not installed')
class CUDAModelSelectionTest(unittest.TestCase):
    def make(self, *, eager=False, name='NVIDIA A100-PCIE-40GB', capability=(8, 0),
             tensor_parallel=1, dtype=None):
        dtype = torch.bfloat16 if dtype is None else dtype
        def initialize(model, **kwargs):
            torch.nn.Module.__init__(model)
            tower = CUDAAudioEncoder.__new__(CUDAAudioEncoder)
            torch.nn.Module.__init__(tower)
            tower.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(24)])
            tower.encoder_graph = None
            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(torch.empty(4096, 2048, dtype=dtype))
            layer.quant_method = UnquantizedLinearMethod()
            model.audio_tower = tower
            model.language_model = torch.nn.ModuleList([layer])
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=tensor_parallel, pipeline_parallel_size=1),
            model_config=SimpleNamespace(enforce_eager=eager))
        with patch.object(BaseQwen3ASR, '__init__', initialize), \
             patch('torch.cuda.get_device_capability', return_value=capability), \
             patch('torch.cuda.get_device_name', return_value=name):
            return Qwen3ASRForConditionalGeneration(vllm_config=config)

    def test_a100_selects_optimized_components(self):
        model = self.make()
        self.assertIsInstance(model.language_model[0].quant_method, CUDASmallLinearMethod)
        self.assertIsNotNone(model.audio_tower.encoder_graph)

    def test_enforce_eager_disables_encoder_graph(self):
        model = self.make(eager=True)
        self.assertIsNone(model.audio_tower.encoder_graph)
        self.assertIsInstance(model.language_model[0].quant_method, CUDASmallLinearMethod)

    def test_unvalidated_profiles_keep_original_methods(self):
        for options in ({'name': 'NVIDIA H100', 'capability': (9, 0)},
                        {'tensor_parallel': 2}, {'dtype': torch.float16}):
            with self.subTest(options=options):
                model = self.make(**options)
                self.assertIs(type(model.language_model[0].quant_method), UnquantizedLinearMethod)
                self.assertIsNone(model.audio_tower.encoder_graph)
