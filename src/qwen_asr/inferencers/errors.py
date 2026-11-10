"""ASR 领域错误，与传输状态分离。"""


class ASROutputLimitExceeded(RuntimeError):
    """中文正文超过按音频时长计算的 token 预算。"""

    def __init__(self, *, budget: int, observed: int, num_samples: int,
                 sample_rate: int, rate: int):
        self.budget = budget
        self.observed = observed
        super().__init__(
            "CHINESE_OUTPUT_TOKEN_LIMIT_EXCEEDED: "
            f"language=Chinese body_tokens={observed} budget={budget} "
            f"audio_seconds={num_samples / sample_rate:.6f} tokens_per_second={rate}"
        )
