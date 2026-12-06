from __future__ import annotations

from transformers import PretrainedConfig


class FireRedVadStreamConfig(PretrainedConfig):
    model_type = "firered-vad-stream"

    def __init__(
        self,
        idim: int = 80,
        odim: int = 1,
        R: int = 8,
        M: int = 1,
        H: int = 256,
        P: int = 128,
        N1: int = 20,
        S1: int = 1,
        N2: int = 0,
        S2: int = 1,
        dropout: float = 0.05,
        use_fp16: int = 0,
        label_pad_index: int = -1,
        ignore_index: int = -1,
        unk: str = "<unk>",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.idim = idim
        self.odim = odim
        self.R = R
        self.M = M
        self.H = H
        self.P = P
        self.N1 = N1
        self.S1 = S1
        self.N2 = N2
        self.S2 = S2
        self.dropout = dropout
        self.use_fp16 = use_fp16
        self.label_pad_index = label_pad_index
        self.ignore_index = ignore_index
        self.unk = unk
