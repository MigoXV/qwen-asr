from qwen_asr.backends.base import Backend, standard_config
from qwen_asr.configs import BackendName

BACKEND = Backend(BackendName.CPU, "cpu",
                  "qwen_asr.models.vllm.model:Qwen3ASRForConditionalGeneration",
                  "qwen_asr.models.qwen3_asr.processor:Qwen3ASRProcessor", 32, standard_config)
