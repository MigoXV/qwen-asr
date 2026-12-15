import os
import subprocess
import sys
import unittest
from unittest.mock import AsyncMock, patch

from typer.testing import CliRunner
from qwen_asr.commands import app as cli
from qwen_asr.application import resolve_configuration
from qwen_asr.configs import BackendName, EngineOptions, ServingConfig


class CLIConfigurationTest(unittest.TestCase):
    def test_required_backend_and_model(self):
        for args in ([], ["--backend", "cuda"], ["--model", "/model"]):
            result = CliRunner().invoke(cli.app, ["serve", *args], env={})
            self.assertNotEqual(result.exit_code, 0)

    def test_environment_and_cli_override(self):
        with patch.object(cli, "serve", new_callable=AsyncMock) as serve, patch.object(cli, "configure_logging"):
            result = CliRunner().invoke(cli.app, ["serve", "--port", "50052"], env={
                "QWEN_ASR_BACKEND": "cuda", "QWEN_ASR_MODEL": "/model",
                "QWEN_ASR_PORT": "50053", "QWEN_ASR_MAX_NUM_SEQS": "8"})
        self.assertEqual(result.exit_code, 0, result.output)
        backend, options, serving, _ = serve.call_args.args
        self.assertEqual((backend, options.model, options.max_num_seqs, serving.port),
                         (BackendName.CUDA, "/model", 8, 50052))
        self.assertEqual(serving.models_port, 50053)

    def test_http_configuration(self):
        with patch.object(cli, "serve", new_callable=AsyncMock) as serve, patch.object(cli, "configure_logging"):
            result = CliRunner().invoke(cli.app, ["serve", "--http-port", "8001"], env={
                "QWEN_ASR_BACKEND": "cuda", "QWEN_ASR_MODEL": "/model", "QWEN_ASR_HTTP_PORT": "8000",
                "QWEN_ASR_HTTP_REQUEST_TIMEOUT": "1234"})
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(serve.call_args.args[2].models_port, 8001)
        self.assertEqual(serve.call_args.args[2].http_request_timeout, 1234)
        for value in (0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "http_request_timeout"):
                ServingConfig(http_request_timeout=value)
        for kwargs in ({"port": 65535}, {"http_port": 50051}, {"http_port": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "http-port"):
                ServingConfig(**kwargs)

    def test_910b_flags_rejected_on_other_backends(self):
        for name in ("cpu", "cuda", "ascend-310p"):
            with self.subTest(name=name), patch.object(cli, "serve", new_callable=AsyncMock) as serve:
                result = CliRunner().invoke(cli.app,
                    ["serve", "--backend", name, "--model", "/model", "--triton-decode"])
                self.assertNotEqual(result.exit_code, 0)
                serve.assert_not_called()

    def test_soft_prompt_file_cli_and_environment(self):
        env = {"QWEN_ASR_BACKEND": "cuda", "QWEN_ASR_MODEL": "/model",
               "QWEN_ASR_SOFT_PROMPT_FILE": "/env.safetensors"}
        for args, expected in (([], "/env.safetensors"),
                               (["--soft-prompt-file", "/cli.safetensors"], "/cli.safetensors")):
            with patch.object(cli, "serve", new_callable=AsyncMock) as serve:
                result = CliRunner().invoke(cli.app, ["serve", *args], env=env)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(serve.call_args.args[2].soft_prompt_file, expected)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            resolve_configuration(BackendName.CPU, EngineOptions("/model"),
                                  ServingConfig(soft_prompt_file="/env.safetensors"))

    def test_chinese_token_rate_default_environment_override_and_disable(self):
        for args, env, expected in (
                ([], {}, 10),
                ([], {'QWEN_ASR_MAX_CHINESE_TOKENS_PER_SECOND': '3'}, 3),
                (['--max-chinese-tokens-per-second', '0'],
                 {'QWEN_ASR_MAX_CHINESE_TOKENS_PER_SECOND': '3'}, 0)):
            with self.subTest(expected=expected), patch.object(cli, 'serve', new_callable=AsyncMock) as serve:
                result = CliRunner().invoke(cli.app,
                    ['serve', '--backend', 'cuda', '--model', '/model', *args], env=env)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(serve.call_args.args[2].max_chinese_tokens_per_second, expected)
        for value in ('-1', '1.5'):
            result = CliRunner().invoke(cli.app, ['serve', '--backend', 'cuda',
                '--model', '/model', '--max-chinese-tokens-per-second', value])
            self.assertNotEqual(result.exit_code, 0)

    def test_programmatic_chinese_rate_validation(self):
        self.assertEqual(ServingConfig().max_chinese_tokens_per_second, 10)
        self.assertEqual(ServingConfig(max_chinese_tokens_per_second=0).max_chinese_tokens_per_second, 0)
        for value in (-1, 1.5, True, float('inf'), float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ServingConfig(max_chinese_tokens_per_second=value)

    def test_cli_and_registry_imports_are_host_only_and_lazy(self):
        result = subprocess.run([sys.executable, "-c", """
import sys
from qwen_asr.commands.app import app
from qwen_asr.backends.registry import get_backend
from qwen_asr.configs import BackendName
get_backend(BackendName.CUDA)
assert not any(n in sys.modules for n in ('vllm', 'torch', 'torch_npu'))
assert not any(n.startswith('qwen_asr.backends.ascend_') for n in sys.modules)
"""], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class BackendConfigurationTest(unittest.TestCase):
    def setUp(self):
        sizing = patch("qwen_asr.backends.cuda.backend.kv_cache_bytes", return_value=16 * 1024**2)
        sizing.start()
        self.addCleanup(sizing.stop)

    def test_defaults_and_overrides_for_all_backends(self):
        for name, expected in ((BackendName.CPU, (4, 1536, 32, None)),
                               (BackendName.CUDA, (4, 1536, 4, None)),
                               (BackendName.ASCEND_910B, (4, 1024, 32, 'bfloat16')),
                               (BackendName.ASCEND_310P, (128, 896, 256, 'float16'))):
            with self.subTest(name=name):
                # 显式 KV 避免本测试读取模型或下载配置。
                kv = None if name == BackendName.CPU else 128
                _, engine, serving = resolve_configuration(name,
                    EngineOptions('/model', kv_cache_memory_mib=kv), ServingConfig())
                args = engine.arguments
                self.assertEqual((args['max_num_seqs'], args['max_model_len'],
                                  serving.max_inflight, args.get('dtype')), expected)
                _, engine, serving = resolve_configuration(name,
                    EngineOptions('/model', max_num_seqs=2, max_model_len=2048,
                                  kv_cache_memory_mib=kv), ServingConfig(max_inflight=3))
                self.assertEqual((engine.arguments['max_num_seqs'], serving.max_inflight), (2, 3))

    def test_conflicts_are_rejected_at_program_boundary(self):
        from qwen_asr.backends.ascend_910b.config import DecodeOptions
        for options, decode in ((EngineOptions('/model'), DecodeOptions(True, True)),
                                (EngineOptions('/model', max_num_seqs=9), DecodeOptions(True)),
                                (EngineOptions('/model'), DecodeOptions(encoder_graph=True)),
                                (EngineOptions('/model', enforce_eager=True), DecodeOptions(True))):
            with self.subTest(options=options, decode=decode), self.assertRaises(ValueError):
                resolve_configuration(BackendName.ASCEND_910B, options, ServingConfig(), decode)
        with self.assertRaises(ValueError):
            resolve_configuration(BackendName.CUDA, EngineOptions('/model', max_num_seqs=8),
                                  ServingConfig(max_inflight=4))
        with self.assertRaises(ValueError):
            resolve_configuration(BackendName.ASCEND_310P, EngineOptions('/model'),
                                  ServingConfig(), DecodeOptions(True))

    def test_kv_sizing_does_not_import_accelerators(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'config.json').write_text(json.dumps({'thinker_config': {
                'text_config': {'hidden_size': 64, 'num_attention_heads': 4,
                                'num_hidden_layers': 2, 'num_key_value_heads': 2}}}))
            result = subprocess.run([sys.executable, '-c', """
import sys
from qwen_asr.backends.base import kv_cache_bytes
assert kv_cache_bytes(sys.argv[1], 2, 129) == 131072
assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules
""", directory], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_310p_capture_sizes_include_non_power_of_two_limit(self):
        _, config, _ = resolve_configuration(BackendName.ASCEND_310P,
            EngineOptions('/model', max_num_seqs=7, kv_cache_memory_mib=128), ServingConfig())
        self.assertEqual(config.arguments['compilation_config']['cudagraph_capture_sizes'], [1, 2, 4, 7])
        self.assertNotIn('block_size', config.arguments)

    def test_cuda_exact_context_budget_and_graph_sizes(self):
        import json
        import tempfile
        from pathlib import Path
        from qwen_asr.backends.base import kv_cache_bytes
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'config.json').write_text(json.dumps({'thinker_config': {
                'text_config': {'head_dim': 128, 'num_hidden_layers': 28,
                                'num_key_value_heads': 8}}}))
            with patch('qwen_asr.backends.cuda.backend.kv_cache_bytes', wraps=kv_cache_bytes):
                for slots, mib in ((4, 672), (8, 1344)):
                    _, config, serving = resolve_configuration(BackendName.CUDA,
                        EngineOptions(directory, max_num_seqs=slots), ServingConfig())
                    self.assertEqual(config.arguments['kv_cache_memory_bytes'], mib * 1024**2)
                    self.assertEqual(serving.max_inflight, slots)
                    self.assertEqual(config.arguments['compilation_config']['cudagraph_capture_sizes'],
                                     [n for n in (1, 2, 4, 8) if n <= slots])
                    with self.assertRaisesRegex(ValueError, 'concurrent contexts'):
                        resolve_configuration(BackendName.CUDA,
                            EngineOptions(directory, max_num_seqs=slots, kv_cache_memory_mib=mib-1),
                            ServingConfig())
