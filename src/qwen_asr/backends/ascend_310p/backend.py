from qwen_asr.backends.base import Backend
from qwen_asr.backends.ascend_310p.config import configure
from qwen_asr.configs import BackendName

BACKEND = Backend(BackendName.ASCEND_310P, "npu", None,
                  "vllm.transformers_utils.processors.qwen3_asr:Qwen3ASRProcessor", 256, configure)
