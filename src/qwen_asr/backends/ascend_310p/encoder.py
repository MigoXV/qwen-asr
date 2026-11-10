"""Share immutable window metadata across the layers of one audio encoder call."""

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class WindowLengths:
    def __init__(self):
        self.clear()

    def clear(self, *args):
        self.source = None
        self.cpu = None

    def on_cpu(self, cu_seqlens: torch.Tensor) -> torch.Tensor:
        # The upstream encoder passes this same immutable tensor to every layer.
        # Clear at both boundaries of each encoder call, even if its storage is reused.
        if self.source is not cu_seqlens:
            self.cpu = cu_seqlens.to(device="cpu")
            self.source = cu_seqlens
        return self.cpu


class CPUWindowAttention(nn.Module):
    def __init__(self, attention: nn.Module, lengths: WindowLengths):
        super().__init__()
        self.attention = attention
        self.lengths = lengths

    def forward(self, query, key, value, cu_seqlens=None, **kwargs):
        if cu_seqlens is not None:
            cu_seqlens = self.lengths.on_cpu(cu_seqlens)
        # Keep the upstream 310P fused attention, layout, scale and precision.
        return self.attention(query=query, key=key, value=value,
                              cu_seqlens=cu_seqlens, **kwargs)


def install(encoder: nn.Module) -> None:
    from vllm_ascend._310p.ops.mm_encoder_attention import AscendMMEncoderAttention310

    if all(isinstance(layer.self_attn.attn, CPUWindowAttention) for layer in encoder.layers):
        return
    if not all(isinstance(layer.self_attn.attn, AscendMMEncoderAttention310) for layer in encoder.layers):
        raise TypeError("Expected the upstream 310P audio attention in every encoder layer")
    lengths = WindowLengths()
    encoder.register_forward_pre_hook(lengths.clear)
    encoder.register_forward_hook(lengths.clear, always_call=True)
    for layer in encoder.layers:
        layer.self_attn.attn = CPUWindowAttention(layer.self_attn.attn, lengths)
    logger.info("310P encoder: one CPU window-length transfer per forward, layers=%d", len(encoder.layers))
