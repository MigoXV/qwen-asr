"""按原始生成 token 计数的中文输出保护；状态只属于单次请求。"""

from qwen_asr.engines.base import GenerationChunk
from qwen_asr.inferencers.base import PreparedASRInput
from qwen_asr.inferencers.errors import ASROutputLimitExceeded
from qwen_asr.inferencers.text.asr_output import parse_asr_language


class ChineseOutputLimiter:
    def __init__(self, tokenizer, prepared: PreparedASRInput, rate: int):
        self.tokenizer = tokenizer
        self.prepared = prepared
        self.rate = rate
        self.budget = prepared.num_samples * rate // prepared.sample_rate
        self.observed = 0
        self._enabled = rate > 0 and prepared.force_language in (None, "Chinese")
        self._pending = self._enabled
        self._header_ids: list[int] = []
        self._pending_text = ""
        # Qwen-ASR 的两个结束控制符分别对应 tokenizer 的 eos/pad。
        self._end_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id} if self._enabled else set()

    def push(self, chunk: GenerationChunk) -> str:
        if not self._enabled:
            return chunk.text
        if self._pending:
            self._pending_text += chunk.text
        for token_id in chunk.token_ids:
            if token_id in self._end_ids:
                continue
            if self._pending:
                self._header_ids.append(token_id)
                raw = self.tokenizer.decode(self._header_ids, skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
                if "<asr_text>" in raw:
                    header, body = raw.split("<asr_text>", 1)
                    self._enabled = (self.prepared.force_language == "Chinese"
                                     or parse_asr_language(header) == "Chinese")
                    self._pending = False
                    self._header_ids.clear()
                    if not self._enabled:
                        break
                    # 一个 token 横跨标签与正文时，该 token 计入正文。
                    count = int(bool(body))
                elif self.prepared.force_language == "Chinese":
                    lowered = raw.lstrip().lower()
                    if ("language ".startswith(lowered) or lowered.startswith("language ")
                            or "<asr_text>".startswith(lowered)):
                        continue
                    self._pending = False
                    count = len(self._header_ids)
                    self._header_ids.clear()
                else:
                    continue
            else:
                count = 1
            self.observed += count
            self._check_budget()
        if self._pending:
            return ""
        if self._pending_text:
            text, self._pending_text = self._pending_text, ""
            return text
        return chunk.text

    def finish(self) -> str:
        """没有完整语言标签时，保留原解析器对纯文本/不完整前缀的处理。"""
        if self._pending and self.prepared.force_language == "Chinese":
            self.observed += len(self._header_ids)
            self._check_budget()
        text, self._pending_text = self._pending_text, ""
        return text

    def _check_budget(self) -> None:
        if self.observed > self.budget:
            raise ASROutputLimitExceeded(budget=self.budget, observed=self.observed,
                num_samples=self.prepared.num_samples, sample_rate=self.prepared.sample_rate,
                rate=self.rate)
