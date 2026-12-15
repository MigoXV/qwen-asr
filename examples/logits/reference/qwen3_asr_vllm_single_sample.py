"""使用 Qwen3-ASR 官方 vLLM 封装，对本地音频做单条采样。"""

import math
import sys
from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

from packaging.version import Version


def _skip_incompatible_fa4() -> None:
    try:
        incompatible = (
            version("vllm") == "0.14.0"
            and version("flash-attn") == "2.8.3.post2"
            and Version(version("nvidia-cutlass-dsl")) >= Version("4.6")
        )
    except PackageNotFoundError:
        return
    if incompatible:
        # vLLM 会在注册模型时探测可选 FA4。旧 CuTe 与新版 CUTLASS 不兼容。
        # 只跳过当前进程的可选导入，保留 vLLM 自带的 FA2。
        sys.modules.setdefault("flash_attn.cute", None)


_skip_incompatible_fa4()

import torch

from qwen_asr import Qwen3ASRModel, parse_asr_output

from qwen3_asr_transformers_single_sample import (
    _audio_with_annotations,
    _print_result,
    _print_samples,
    _print_sentence_confidence,
    _print_topk,
    _token_text,
)


def _token_diagnostics(completion, tokenizer, chunk: int, top_k: int) -> list[dict]:
    token_ids = list(completion.token_ids)
    diagnostics = []
    for step, (selected, entries) in enumerate(zip(token_ids, completion.logprobs, strict=True)):
        ranked = sorted(entries.items(), key=lambda item: item[1].logprob, reverse=True)[:top_k]
        prefix = token_ids[:step]
        diagnostics.append({
            "chunk": chunk,
            "step": step,
            "selected_token_id": selected,
            "selected_token": _token_text(tokenizer, selected, prefix),
            "selected_token_logprob": entries[selected].logprob,
            "token_ids": [token_id for token_id, _ in ranked],
            "tokens": [_token_text(tokenizer, token_id, prefix) for token_id, _ in ranked],
            "logprobs": [entry.logprob for _, entry in ranked],
            "probs": [math.exp(entry.logprob) for _, entry in ranked],
        })
    return diagnostics


def _transcribe_with_samples(
    asr: Qwen3ASRModel,
    audio_path: str,
    sampling_params,
    token_top_k: int,
    *,
    context: str = "",
    language: str | None = None,
    return_time_stamps: bool = False,
):
    audio = _audio_with_annotations(audio_path)
    language = (language or "").strip() or None
    generate = asr.model.generate
    tokenizer = asr.processor.tokenizer
    diagnostics = []
    samples = []

    def capture_samples(*args, **kwargs):
        outputs = generate(*args, **kwargs)
        for request in outputs:
            main, *candidates = request.outputs
            diagnostics.append(_token_diagnostics(main, tokenizer, len(diagnostics) + 1, token_top_k))
            if candidates:
                samples.append([
                    parse_asr_output(candidate.text, user_language=language)[1]
                    for candidate in candidates
                ])
        # 官方 transcribe() 使用 outputs[0] 作为主转写。
        return outputs

    with (
        patch.object(asr, "sampling_params", new=sampling_params),
        patch.object(asr.model, "generate", new=capture_samples),
    ):
        results = asr.transcribe(
            audio=audio, context=context, language=language, return_time_stamps=return_time_stamps,
        )
    return results, diagnostics, samples


def main() -> None:
    try:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
    except ModuleNotFoundError as exc:
        if exc.name != "vllm":
            raise
        raise SystemExit("当前 Poetry 环境没有安装 vLLM。请执行 poetry install --extras vllm") from None

    ASR_MODEL_PATH = "./model-bin/Qwen3-ASR-1.7B"
    model_dtype = "float16" #"bfloat16"  # 也可设为 "float16" 或 "auto"
    FORCED_ALIGNER_PATH = None  # 可填本地对齐模型目录
    audio_path = "/workspace/repositories/opusi/Qwen3-ASR/data-bin/difficult/124.m4a"

    language = None  # 自动识别，也可填 "Chinese" 或 "English"
    prompt = ""
    context = ""
    hotwords = "电磁能,李亚峰,张晓燕,张文硕,韩玥莹,会议,歇口气"
    asr_context = "\n".join(part.strip() for part in (prompt, context, hotwords) if part.strip())

    gpu_memory_utilization = 0.8
    max_new_tokens = 256
    num_samples = 10  # 主转写之外的候选数。设为 0 时只返回主转写。
    token_top_k = 10  # 只控制诊断输出。设为 0 时只取选中 token 的概率。
    sampling_params = SamplingParams(
        n=1 + num_samples,
        temperature=0.01,  # Qwen 官方离线 vLLM 示例使用的温度
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=1.0,
        seed=None,
        max_tokens=max_new_tokens,
        logprobs=token_top_k,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    asr = Qwen3ASRModel.LLM(
        model=ASR_MODEL_PATH,
        dtype=model_dtype,
        gpu_memory_utilization=gpu_memory_utilization,
        logprobs_mode="raw_logprobs",
        forced_aligner=FORCED_ALIGNER_PATH,
        forced_aligner_kwargs=dict(dtype=torch.bfloat16, device_map="cuda:0"),
        max_inference_batch_size=1,
        max_new_tokens=max_new_tokens,
    )
    results, diagnostics, samples = _transcribe_with_samples(
        asr, audio_path, sampling_params, token_top_k,
        context=asr_context, language=language, return_time_stamps=bool(FORCED_ALIGNER_PATH),
    )
    _print_result(results, (audio_path,))
    _print_sentence_confidence(results[0].text, diagnostics, asr.processor.tokenizer)
    _print_samples(samples)
    if token_top_k:
        _print_topk(diagnostics)


if __name__ == "__main__":
    main()
