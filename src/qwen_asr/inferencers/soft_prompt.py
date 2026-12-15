"""读入实例的命名软提示，并解析客户端的选择器。"""

import re

_SELECTOR = re.compile(r"<soft-prompt ([^\s<>]+)>")
_KEY = re.compile(r"[^\s<>]+")


def load_prompts(path: str, model: str, max_model_len: int):
    """在 CPU 上保留只读使用的前缀，启动时校验模型宽度。"""
    from safetensors import SafetensorError
    from safetensors.torch import load_file
    import torch

    from qwen_asr.models.qwen3_asr.config_model import Qwen3ASRConfig

    width = Qwen3ASRConfig.from_pretrained(model).thinker_config.text_config.hidden_size
    try:
        prompts = load_file(path, device="cpu")
    except (OSError, SafetensorError) as exc:
        raise ValueError(f"Cannot load soft prompt file {path!r}: {exc}") from exc
    if not prompts:
        raise ValueError("Soft prompt file does not contain any tensors")
    for key, tensor in prompts.items():
        if not _KEY.fullmatch(key):
            raise ValueError(f"Invalid soft prompt key {key!r}")
        if (tensor.ndim != 2 or tensor.shape[1] != width
                or not 0 < tensor.shape[0] < max_model_len):
            raise ValueError(
                f"Soft prompt {key!r} has shape {tuple(tensor.shape)}. "
                f"Expected (N, {width}) with 0 < N < {max_model_len}"
            )
        if tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16) or not tensor.isfinite().all():
            raise ValueError(f"Soft prompt {key!r} must contain finite float32, bfloat16 or float16 values")
    return prompts


def select_prompt(first: str, available: frozenset[str]) -> str | None:
    """只解释第一项或首行，其余内容留给原有文本热词路径。"""
    first = first.strip()
    if not first.startswith("<soft-prompt"):
        return None
    match = _SELECTOR.fullmatch(first)
    if not match:
        raise ValueError("Expected <soft-prompt KEY>")
    key = match[1]
    if not available:
        raise ValueError("No soft prompt file is configured")
    if key not in available:
        raise ValueError(f"Unknown soft prompt {key!r}")
    return key
