from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

try:
    from .configuration_firered_vad_stream import FireRedVadStreamConfig
    from .module_firered_vad_stream import FireRedVadStreamModule
except ImportError:  # pragma: no cover - used by HF remote code loading.
    from configuration_firered_vad_stream import FireRedVadStreamConfig
    from module_firered_vad_stream import FireRedVadStreamModule


@dataclass
class FireRedVadStreamOutput(ModelOutput):
    probs: torch.Tensor | None = None
    caches: list[torch.Tensor] | None = None


class FireRedVadStreamModel(PreTrainedModel):
    config_class = FireRedVadStreamConfig
    base_model_prefix = "vad"
    main_input_name = "input_features"
    supports_gradient_checkpointing = False

    def __init__(self, config: FireRedVadStreamConfig) -> None:
        super().__init__(config)
        self.vad = FireRedVadStreamModule.from_config(config)
        self.post_init()

    def forward(
        self,
        input_features: torch.Tensor | None = None,
        caches: list[torch.Tensor] | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> FireRedVadStreamOutput | tuple[torch.Tensor, list[torch.Tensor]]:
        if input_features is None:
            input_features = kwargs.pop("feat", None)
        if input_features is None:
            raise ValueError("input_features is required")

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        probs, new_caches = self.vad(input_features, caches=caches)

        if not return_dict:
            return probs, new_caches
        return FireRedVadStreamOutput(probs=probs, caches=new_caches)
