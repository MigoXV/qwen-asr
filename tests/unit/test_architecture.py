"""保护平台隔离和共享模型资产边界。"""

import ast
import subprocess
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


class ArchitectureTest(unittest.TestCase):
    def test_shared_execution_and_models_do_not_import_backends(self):
        self.assertTrue((ROOT / "src/qwen_asr/engines").is_dir())
        for folder in ('engines', 'models', 'inferencers', 'servicer'):
            for path in (ROOT / 'src/qwen_asr' / folder).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_text())):
                    names = ([node.module or ''] if isinstance(node, ast.ImportFrom) else
                             [a.name for a in node.names] if isinstance(node, ast.Import) else [])
                    self.assertFalse(any(n.startswith('qwen_asr.backends') for n in names), path)

    def test_shared_config_and_processor_can_load_without_vllm_or_npu(self):
        result = subprocess.run([sys.executable, '-c', """
import sys
from qwen_asr.models.qwen3_asr.config_model import Qwen3ASRConfig
from qwen_asr.models.qwen3_asr.processor import Qwen3ASRProcessor
config = Qwen3ASRConfig()
assert config.to_dict() == Qwen3ASRConfig.from_dict(config.to_dict()).to_dict()
assert 'vllm' not in sys.modules and 'torch_npu' not in sys.modules
"""], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
