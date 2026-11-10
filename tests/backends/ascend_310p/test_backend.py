from __future__ import annotations
from tests.runtime import has_ascend_runtime

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from typer.testing import CliRunner



from qwen_asr.backends.vllm_plugin import register_qwen_asr


class Ascend310PConfigurationTest(TestCase):
    def test_encoder_lengths_are_shared_only_within_one_forward(self):
        import torch
        from torch import nn
        from qwen_asr.backends.ascend_310p.encoder import CPUWindowAttention, WindowLengths

        class RaggedAttention(nn.Module):
            def forward(self, query, key, value, cu_seqlens, **kwargs):
                output = torch.empty_like(query)
                for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
                    # Distinct windows must never see each other's values.
                    output[:, start:end] = value[:, start:end].mean(dim=1, keepdim=True)
                return output

        lengths = WindowLengths()
        first = CPUWindowAttention(RaggedAttention(), lengths)
        second = CPUWindowAttention(RaggedAttention(), lengths)
        device_tensor = Mock()
        device_tensor.to.side_effect = [torch.tensor([0, 2, 5]), torch.tensor([0, 1, 5])]
        values = torch.arange(5.0).reshape(1, 5, 1, 1)
        one = first(values, values, values, cu_seqlens=device_tensor)
        two = second(values, values, values, cu_seqlens=device_tensor)
        torch.testing.assert_close(one, two)
        torch.testing.assert_close(one.flatten(), torch.tensor([0.5, 0.5, 3., 3., 3.]))
        self.assertEqual(device_tensor.to.call_count, 1)
        # A later call can reuse the same device tensor/storage for new lengths.
        lengths.clear()
        three = first(values, values, values, cu_seqlens=device_tensor)
        torch.testing.assert_close(three.flatten(), torch.tensor([0., 2.5, 2.5, 2.5, 2.5]))
        self.assertEqual(device_tensor.to.call_count, 2)

@skipUnless(has_ascend_runtime("0.23"), "requires vllm-ascend 0.23 310P")
class Ascend310PWorkerTest(TestCase):
    def test_profiled_budget_is_bounded_and_overcommit_rejected(self):
        from qwen_asr.backends.ascend_310p.worker import BoundedNPUWorker310, NPUWorker310

        worker = object.__new__(BoundedNPUWorker310)
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=1024)
        with patch.object(NPUWorker310, "determine_available_memory", return_value=2048) as profile:
            self.assertEqual(worker.determine_available_memory(), 1024)
            profile.assert_called_once()
        with patch.object(NPUWorker310, "determine_available_memory", return_value=512):
            with self.assertRaises(ValueError):
                worker.determine_available_memory()
