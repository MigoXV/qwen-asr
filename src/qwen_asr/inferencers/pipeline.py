from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Tuple

from qwen_asr.inferencers.audio import decode_audio
from qwen_asr.inferencers.preprocessing import Preprocessor

from qwen_asr.inferencers.base import ASRInferencer
from qwen_asr.inferencers.text.transcript_parser import StreamingTranscriptParser

logger = logging.getLogger(__name__)

ASRResult = Tuple[str, str, bool]


class ASRPipeline:
    """
    与传输协议无关的 ASR 音频解码与流式转写编排。

    该类只处理普通 Python 数据，不依赖 gRPC context、状态码或 proto 对象。
    """

    def __init__(self, inferencer: ASRInferencer, preprocessing: Preprocessor | None = None,
                 *, inline_audio_bytes: int = 0) -> None:
        self.inferencer = inferencer
        self.preprocessing = preprocessing
        self.inline_audio_bytes = inline_audio_bytes
        self._warmed = False

    async def infer(
        self,
        *,
        audio_bytes: bytes,
        sample_rate: int,
        language_code: str,
        interim_results: bool,
        context: str = "",
        soft_prompt: str | None = None,
    ) -> AsyncIterator[ASRResult]:
        """解码音频字节并流式返回转写结果。"""
        args = (audio_bytes, sample_rate, context, language_code, soft_prompt)
        # CUDA 实测该范围的热准备 P95 < 0.2 ms；冷准备与大输入仍走有界线程池。
        inline = (self._warmed and len(audio_bytes) <= self.inline_audio_bytes
                  and len(context or "") <= 4096 and len(language_code or "") <= 64)
        if self.preprocessing is not None and not inline:
            inputs = await self.preprocessing.run(self._prepare, *args)
            self._warmed = True
        else:
            inputs = self._prepare(*args)
        transcript_parser = StreamingTranscriptParser(language_code=language_code)
        stream = self.inferencer.transcribe_stream(inputs)
        async with aclosing(stream):
            async for chunk in stream:
                # 将每个增量片段推入转写解析器，获取当前完整转写、增量文本和是否有更新。
                transcript, delta, changed = transcript_parser.push(chunk)
                # 如果启用中间结果且文本有更新，先返回增量片段；最后返回完整转写并标记结束。
                if interim_results and changed:
                    yield transcript, delta, False
        # 最后返回完整转写并标记结束
        yield transcript_parser.transcript, "", True

    def _prepare(self, audio_bytes: bytes, sample_rate: int, context: str, language: str, soft_prompt: str | None = None):
        # 一次 CPU 提交完成解码与任务适配，避免连续两次线程切换拆散到达批次。
        audio = decode_audio(audio_bytes, sample_rate)
        logger.debug("Received audio content: %d bytes (≈%.1fs at %dHz), language=%s",
                    len(audio_bytes), len(audio) / sample_rate, sample_rate, language)
        return self.inferencer.prepare(audio, sample_rate, context, language,
                                       **({"soft_prompt": soft_prompt} if soft_prompt is not None else {}))
