from qwen_asr.backends.base import Backend
from qwen_asr.backends.ascend_910b.config import configure
from qwen_asr.configs import BackendName

BACKEND = Backend(BackendName.ASCEND_910B, "npu",
                  "qwen_asr.backends.ascend_910b.model:Qwen3ASRForConditionalGeneration",
                  "qwen_asr.models.qwen3_asr.processor:Qwen3ASRProcessor", 32, configure)
