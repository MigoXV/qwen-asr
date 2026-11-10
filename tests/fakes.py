from __future__ import annotations

import itertools
import asyncio
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple


class TextTokenizer:
    """测试用确定性 token 表，含多字符和协议标签 token。"""

    eos_token_id = 0
    pad_token_id = 1
    merged = {2000000: '你好', 2000001: '<asr_text>', 2000002: '<asr_text>你好'}

    def decode(self, ids, **kwargs):
        return ''.join(self.merged[i] if i in self.merged else chr(i) for i in ids if i not in (0, 1))


class FakeSamplingParams:
    def __init__(self, output_kind=None) -> None:
        self.output_kind = output_kind

    def clone(self) -> "FakeSamplingParams":
        return FakeSamplingParams(output_kind=self.output_kind)


@dataclass
class FakeCompletionOutput:
    text: str
    token_ids: tuple[int, ...] = ()


class FakeRequestOutput:
    def __init__(self, request_id: str, text: str, finished: bool) -> None:
        self.request_id = request_id
        self.outputs = [FakeCompletionOutput(text=text, token_ids=tuple(map(ord, text)))]
        self.finished = finished


class FakeLLMEngine:
    def __init__(
        self,
        script_factory: Optional[Callable[[dict], Iterable[Tuple[str, bool]]]] = None,
        step_delay: float = 0.0,
    ) -> None:
        self.script_factory = script_factory or (lambda inp: inp["script"])
        self.step_delay = step_delay
        self.raise_on_generate: Optional[BaseException] = None
        self.aborted_ids: List[str] = []
        self._active: Dict[str, List[Tuple[str, bool]]] = {}
        self._lock = asyncio.Lock()

    async def add_request(self, request_id: str, inp: dict) -> None:
        async with self._lock:
            self._active[request_id] = list(self.script_factory(inp))

    async def abort_request(self, request_id: str) -> None:
        async with self._lock:
            self.aborted_ids.append(str(request_id))
            self._active.pop(str(request_id), None)

    async def generate(self, request_id: str, inp: dict):
        if self.raise_on_generate is not None:
            raise self.raise_on_generate

        await self.add_request(request_id, inp)
        while True:
            if self.step_delay:
                await asyncio.sleep(self.step_delay)

            async with self._lock:
                script = self._active.get(request_id)
                if script is None:
                    return
                if not script:
                    self._active.pop(request_id, None)
                    return
                text, finished = script.pop(0)
                if finished or not script:
                    self._active.pop(request_id, None)

            yield FakeRequestOutput(request_id, text, finished)
            if finished:
                return


class FakeLLM:
    def __init__(
        self,
        script_factory: Optional[Callable[[dict], Iterable[Tuple[str, bool]]]] = None,
        step_delay: float = 0.0,
    ) -> None:
        self.llm_engine = FakeLLMEngine(
            script_factory=script_factory,
            step_delay=step_delay,
        )
        self._counter = itertools.count()

    def _next_request_id(self) -> str:
        return f"engine-{next(self._counter)}"

    async def generate(
        self,
        inp,
        sampling_params,
        request_id=None,
        lora_request=None,
        priority=0,
    ):
        del lora_request, priority
        engine_request_id = str(request_id or self._next_request_id())
        output_kind = getattr(sampling_params, "output_kind", None)
        is_delta = str(getattr(output_kind, "name", output_kind)).lower() == "delta"
        previous_text = ""
        previous_tokens = 0
        async for output in self.llm_engine.generate(engine_request_id, inp):
            if is_delta:
                current_text = output.outputs[0].text
                if current_text.startswith(previous_text):
                    output.outputs[0].text = current_text[len(previous_text) :]
                    ids = output.outputs[0].token_ids
                    output.outputs[0].token_ids = ids[previous_tokens:]
                    previous_tokens = len(ids)
                previous_text = current_text
            yield output

    async def abort(self, request_id: str):
        await self.llm_engine.abort_request(request_id)

    @property
    def active_request_ids(self) -> set[str]:
        return set(self.llm_engine._active)


class FakeModel:
    def __init__(self, llm: FakeLLM) -> None:
        self.model = llm
        self.sampling_params = FakeSamplingParams()
        self._counter = itertools.count()
        self.seen_audios = []

    @staticmethod
    def _normalize_force_language(language):
        return language

    @staticmethod
    def _build_text_prompt(context: str, force_language: Optional[str]) -> str:
        suffix = force_language or "auto"
        return f"{context}|{suffix}"

    def prepare(self, audio, sample_rate, context="", language=None):
        return dict(audio=audio, sample_rate=sample_rate, context=context, language=language)

    async def transcribe_stream(self, inputs):
        audio, sample_rate = inputs['audio'], inputs['sample_rate']
        context, language = inputs['context'], inputs['language']
        request_id = f"request-{next(self._counter)}"
        prompt = self._build_text_prompt(context, self._normalize_force_language(language))
        self.seen_audios.append((audio, sample_rate))
        finished = False
        sampling_params = self.sampling_params.clone()
        sampling_params.output_kind = "delta"
        try:
            async for output in self.model.generate(
                {
                    "prompt": prompt,
                    "multi_modal_data": {"audio": [(audio, sample_rate)]},
                },
                sampling_params,
                request_id=request_id,
            ):
                delta_text = output.outputs[0].text or ""
                if delta_text:
                    yield delta_text
            finished = True
        finally:
            if not finished:
                await self.model.abort(request_id)


class FakeAbortError(RuntimeError):
    def __init__(self, code, details: str) -> None:
        super().__init__(f"{code}: {details}")
        self.code = code
        self.details = details


class FakeContext:
    def __init__(self, active: bool = True) -> None:
        self._active = active
        self.aborted = None

    def is_active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        self._active = active

    async def abort(self, code, details: str):
        self.aborted = (code, details)
        raise FakeAbortError(code, details)
