"""Direct asynchronous vLLM inference for the isolated demo."""

import asyncio
import math
from pathlib import Path
import subprocess
from uuid import uuid4

import numpy as np


MAX_AUDIO_SECONDS = 30
SAMPLE_RATE = 16_000
TOP_K = 10
MAX_TOKENS = 256
MODEL_LABEL = "Qwen3-ASR-1.7B"


def decode_audio(data: bytes) -> np.ndarray:
    """Normalize once and pass the same waveform to every generation."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-map", "0:a:0", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-t", str(MAX_AUDIO_SECONDS + 0.1), "-f", "f32le", "pipe:1"],
        input=data, capture_output=True, timeout=20, check=False,
    )
    audio = np.frombuffer(result.stdout, dtype="<f4")
    if result.returncode or len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("无法读取有效音频")
    if len(audio) > MAX_AUDIO_SECONDS * SAMPLE_RATE:
        raise ValueError(f"音频不能超过 {MAX_AUDIO_SECONDS} 秒")
    return audio.copy()


def context_text(domain: str, terms: list[str]) -> str:
    return "\n".join(part for part in (domain.strip(), "术语：" + "、".join(terms) if terms else "") if part)


def token_step(token_id, entries):
    chosen = entries.get(token_id)
    if chosen is None:
        raise RuntimeError(f"vLLM did not return raw log probability for token {token_id}")
    return {
        "selected": token_id,
        "logprob": chosen.logprob,
        "rank": chosen.rank,
        "candidates": [
            {
                "id": key, "text": value.decoded_token or "", "rank": value.rank,
                "logprob": value.logprob, "probability": math.exp(value.logprob),
            }
            for key, value in sorted(entries.items(), key=lambda item: item[1].logprob, reverse=True)
        ],
    }


class DirectEngine:
    def __init__(self, model: Path, dtype: str = "float16"):
        from qwen_asr.core.transformers_backend import Qwen3ASRProcessor
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        self.processor = Qwen3ASRProcessor.from_pretrained(str(model), fix_mistral_regex=True)
        self.tokenizer = self.processor.tokenizer
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=str(model), dtype=dtype, tensor_parallel_size=1, enforce_eager=True,
            max_model_len=2048, max_num_seqs=16, max_num_batched_tokens=2048,
            gpu_memory_utilization=0.3, max_logprobs=-1, logprobs_mode="raw_logprobs",
            enable_prefix_caching=True, generation_config="vllm", disable_log_stats=True,
            limit_mm_per_prompt={"audio": 1}, mm_processor_cache_gb=0.25,
        ))

    def close(self) -> None:
        self.engine.shutdown()

    def prompt(self, context: str) -> str:
        messages = [
            {"role": "system", "content": context},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
        ) + "language Chinese<asr_text>"

    async def generate(self, prompt, *, score_prompt: bool = False, params=None):
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        params = params or SamplingParams(
            temperature=0, max_tokens=1 if score_prompt else MAX_TOKENS,
            logprobs=None if score_prompt else TOP_K, prompt_logprobs=TOP_K if score_prompt else None,
            output_kind=RequestOutputKind.FINAL_ONLY, detokenize=True,
        )
        request_id = uuid4().hex
        stream = self.engine.generate(prompt, params, request_id)
        async def final_output():
            async for output in stream:
                if output.finished:
                    return output
            raise RuntimeError("vLLM did not return a final result")

        try:
            return await asyncio.wait_for(final_output(), timeout=90)
        finally:
            await stream.aclose()

    async def transcribe(self, audio: np.ndarray, context: str) -> dict:
        output = await self.generate({
            "prompt": self.prompt(context), "multi_modal_data": {"audio": [audio]},
        })
        completion = output.outputs[0]
        return {
            "text": completion.text.strip(),
            "steps": [
                token_step(token_id, logprobs)
                for token_id, logprobs in zip(completion.token_ids, completion.logprobs, strict=True)
            ],
            "finish_reason": completion.finish_reason,
        }

    async def score_term(self, audio: np.ndarray, context: str, reference: str, target: str) -> dict:
        start = reference.casefold().find(target.casefold())
        if start < 0:
            raise ValueError("Target term is absent in the reference")
        reference_tokens = self.tokenizer(reference, add_special_tokens=False, return_offsets_mapping=True)
        ids = reference_tokens.input_ids
        indexes = [
            index for index, (left, right) in enumerate(reference_tokens.offset_mapping)
            if left < start + len(target) and right > start
        ]
        if not indexes:
            raise ValueError("Target term has no corresponding tokens")
        suffix_ids = ids[:indexes[-1] + 1]
        prefix = self.tokenizer.encode(self.prompt(context), add_special_tokens=False)
        output = await self.generate({
            "prompt_token_ids": prefix + suffix_ids,
            "multi_modal_data": {"audio": [audio]},
        }, score_prompt=True)
        if list(output.prompt_token_ids[-len(suffix_ids):]) != suffix_ids:
            raise RuntimeError("Tokenized audio prompt does not preserve the reference suffix")
        steps = [
            token_step(ids[index], output.prompt_logprobs[index - len(suffix_ids)])
            for index in indexes
        ]
        return {
            "term": target, "prefix": self.tokenizer.decode(ids[:indexes[0]], skip_special_tokens=True),
            "logprob": math.fsum(step["logprob"] for step in steps), "steps": steps,
        }

    async def compare(self, audio: np.ndarray, domain: str, terms: list[str], *,
                      reference: str = "", target: str | None = None) -> dict:
        context = context_text(domain, terms)
        baseline = await self.transcribe(audio, "")
        contextual = await self.transcribe(audio, context)
        paired_steps = []
        for first, second in zip(baseline["steps"], contextual["steps"]):
            paired_steps.append({"baseline": first, "contextual": second})
            if first["selected"] != second["selected"]:
                break
        result = {"baseline": baseline, "contextual": contextual, "paired_steps": paired_steps}
        if target:
            result["term_score"] = {
                "baseline": await self.score_term(audio, "", reference, target),
                "contextual": await self.score_term(audio, context, reference, target),
            }
        return result
