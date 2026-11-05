from __future__ import annotations

from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from typer.testing import CliRunner

from tests.grpc_stub import install_fake_grpc

install_fake_grpc()

from qwen_asr.commands import app as app_module, serving
from qwen_asr.engines.vllm.ascend.config import build_engine_config
from qwen_asr.engines.vllm.plugin import register_qwen_asr


class Ascend310PConfigurationTest(TestCase):
    def test_encoder_lengths_are_shared_only_within_one_forward(self):
        import torch
        from torch import nn
        from qwen_asr.engines.vllm.ascend.encoder310p import CPUWindowAttention, WindowLengths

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

    def test_local_kv_sizing_does_not_import_accelerator_frameworks(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "config.json").write_text(json.dumps({"thinker_config": {
                "text_config": {"hidden_size": 64, "num_attention_heads": 4,
                                "num_hidden_layers": 2, "num_key_value_heads": 2}}}))
            result = subprocess.run([sys.executable, "-c",
                "import sys; from qwen_asr.engines.vllm.ascend.config import kv_cache_bytes; "
                "assert kv_cache_bytes(sys.argv[1], 2, 129) == 131072; "
                "assert 'torch' not in sys.modules; assert 'torch_npu' not in sys.modules",
                directory], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_profile_resolves_defaults_and_explicit_overrides(self):
        runner = CliRunner()
        for options, expected in (([], (896, 0.98, False, True)),
                                  (["--max-model-len", "2048", "--memory-utilization", "0.6",
                                    "--no-enforce-eager", "--async-scheduling"], (2048, 0.6, False, True))):
            with self.subTest(options=options), patch.object(serving, "start_vllm_ascend") as start:
                result = runner.invoke(app_module.app, ["vllm-ascend", "--model", "/model", *options],
                                       env={"QWEN_ASR_ASCEND_SOC": "310p"})
                self.assertEqual(result.exit_code, 0, result.output)
                config = start.call_args.kwargs
                self.assertEqual(tuple(config[k] for k in ("max_model_len", "memory_utilization",
                                                           "enforce_eager", "async_scheduling")), expected)
                self.assertEqual(config["workers"], 128)
                self.assertEqual(config["max_concurrent_rpcs"], 256)
                self.assertEqual(config["max_num_batched_tokens"], 65536)

    def test_910b_optimizations_are_rejected_before_loading(self):
        for flag in ("--triton-decode", "--native-fia-update", "--encoder-graph"):
            with self.subTest(flag=flag), patch.object(serving, "start_vllm_ascend") as start:
                result = CliRunner().invoke(app_module.app,
                    ["vllm-ascend", "--model", "/model", "--ascend-soc", "310p", flag])
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn("310P", result.output)
                start.assert_not_called()

    def test_fp16_config_keeps_upstream_310p_path_and_safe_capture_sizes(self):
        for workers in (4, 8, 16, 64, 128):
            with patch("qwen_asr.engines.vllm.ascend.config.kv_cache_bytes", return_value=1234):
                config = build_engine_config(model="/model", max_new_tokens=512, workers=workers,
                    memory_utilization=0.8, kv_cache_memory_mib=None, max_model_len=4096,
                    max_num_batched_tokens=4096, enforce_eager=False, graph_mode="FULL_DECODE_ONLY",
                    async_scheduling=False, ascend_soc="310p")
            self.assertEqual(config["dtype"], "float16")
            self.assertIn("worker310p.BoundedNPUWorker310", config["worker_cls"])
            self.assertNotIn("block_size", config)
            self.assertEqual(config["kv_cache_memory_bytes"], 1234)
            self.assertEqual(config["compilation_config"]["cudagraph_capture_sizes"],
                             [1 << i for i in range(workers.bit_length())])
            self.assertEqual(config["additional_config"]["ascend_compilation_config"],
                             {"fuse_norm_quant": False, "enable_npu_graph_ex": False})

    def test_native_registration_is_not_overwritten(self):
        with patch("qwen_asr.engines.vllm.plugin.uses_upstream_asr", return_value=True), \
             patch("vllm.ModelRegistry.register_model") as register:
            register_qwen_asr()
            register_qwen_asr()
            register.assert_not_called()


@skipUnless(find_spec("vllm_ascend") is not None, "requires vllm-ascend 0.23 310P")
class Ascend310PWorkerTest(TestCase):
    def test_profiled_budget_is_bounded_and_overcommit_rejected(self):
        from qwen_asr.engines.vllm.ascend.worker310p import BoundedNPUWorker310, NPUWorker310

        worker = object.__new__(BoundedNPUWorker310)
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=1024)
        with patch.object(NPUWorker310, "determine_available_memory", return_value=2048) as profile:
            self.assertEqual(worker.determine_available_memory(), 1024)
            profile.assert_called_once()
        with patch.object(NPUWorker310, "determine_available_memory", return_value=512):
            with self.assertRaises(ValueError):
                worker.determine_available_memory()
