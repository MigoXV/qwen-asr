"""固定的延迟后端选择；导入本模块不加载任何推理框架。"""

from importlib import import_module

from qwen_asr.backends.base import Backend
from qwen_asr.configs import BackendName

_MODULES = {BackendName.CPU: "cpu", BackendName.CUDA: "cuda",
            BackendName.ASCEND_910B: "ascend_910b", BackendName.ASCEND_310P: "ascend_310p"}


def get_backend(name: BackendName) -> Backend:
    return import_module(f"qwen_asr.backends.{_MODULES[BackendName(name)]}.backend").BACKEND


def validate_device(backend: Backend) -> None:
    from vllm.platforms import current_platform
    if current_platform.device_type != backend.device_type:
        raise ValueError(f"Requested {backend.name.value}, detected {current_platform.device_type}")
    if backend.device_type == "npu":
        from vllm_ascend.utils import is_310p
        if is_310p() != (backend.name == BackendName.ASCEND_310P):
            raise ValueError(f"Requested {backend.name.value} does not match the Ascend SoC")
