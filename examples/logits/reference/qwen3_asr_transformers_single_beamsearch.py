# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Examples for Qwen3ASRModel (Transformers backend).

Covers:
  - single-sample inference (local audio)
  - batch inference (mixed local file / base64 / (np.ndarray, sr))
  - returning time_stamps (single + batch) via Qwen3ForcedAligner
"""

import base64
import csv
import io
import glob
import math
import subprocess
from decimal import Decimal
from pathlib import Path
from typing import Tuple
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from qwen_asr import Qwen3ASRModel, parse_asr_output


def _read_wav_from_bytes(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    with io.BytesIO(audio_bytes) as f:
        wav, sr = sf.read(f, dtype="float32", always_2d=False)
    return np.asarray(wav, dtype=np.float32), int(sr)


def _annotation_seconds(value: str) -> Decimal:
    seconds = Decimal(0)
    for part in value.split(":"):
        seconds = seconds * 60 + Decimal(part.strip())
    return seconds


def _audio_with_annotations(audio_path: str) -> str | tuple[np.ndarray, int]:
    labels = Path(audio_path).with_suffix(".csv")
    if not labels.is_file():
        return audio_path

    with labels.open(encoding="utf-8-sig", newline="") as f:
        delimiter = "\t" if "\t" in f.readline() else ","
        f.seek(0)
        rows = csv.DictReader(f, delimiter=delimiter)
        if not {"Start", "Duration"}.issubset(rows.fieldnames or []):
            raise ValueError(f"标注文件需要 Start 和 Duration 列：{labels}")
        intervals = []
        for row in rows:
            start = _annotation_seconds(row["Start"])
            end = start + _annotation_seconds(row["Duration"])
            intervals.append((start, end))

    # FFmpeg 只解码到内存，保留输入采样率和声道。
    waveform, sample_rate = _read_wav_from_bytes(subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", audio_path, "-map", "0:a:0",
        "-c:a", "pcm_f32le", "-f", "wav", "pipe:1",
    ]))
    keep = np.zeros(len(waveform), dtype=bool)
    for start, end in intervals:
        lo = max(0, math.ceil(start * sample_rate))
        hi = min(len(waveform), math.ceil(end * sample_rate))
        if lo < hi:
            keep[lo:hi] = True
    if not keep.any():
        raise ValueError(f"标注没有覆盖有效的音频采样：{labels}")

    waveform[~keep] = 0.0
    return waveform, sample_rate


def _to_data_url_base64(audio_bytes: bytes, mime: str = "audio/wav") -> str:
    b64 = base64.b64encode(audio_bytes).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def _print_result(results, audio_paths: tuple[str, ...]) -> None:
    for i, (audio_path, r) in enumerate(zip(audio_paths, results, strict=True)):
        print(f"audio={Path(audio_path).name}, language={r.language!r}")
        print(f"=text={r.text!r}")
        if r.time_stamps is not None and len(r.time_stamps) > 0:
            head = r.time_stamps[0]
            tail = r.time_stamps[-1]
            print(f"=ts_first: {head.text!r} {head.start_time}->{head.end_time} s")
            print(f"=ts_last : {tail.text!r} {tail.start_time}->{tail.end_time} s")


def _token_text(tokenizer, token_id: int, prefix: list[int]) -> str:
    text = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
    if "\ufffd" not in text:
        return text

    # 有些 token 只携带 UTF-8 字符的一部分，结合已生成的前缀再尝试。
    before = tokenizer.decode(prefix, clean_up_tokenization_spaces=False).rstrip("\ufffd")
    after = tokenizer.decode([*prefix, token_id], clean_up_tokenization_spaces=False)
    if after.startswith(before):
        fragment = after[len(before):]
        if fragment and "\ufffd" not in fragment:
            return fragment
    return f"<UTF-8 片段: {tokenizer.convert_ids_to_tokens(token_id)}>"


def _sentence_candidates(asr, generate, beamsearch_top, args, kwargs, *, language: str | None):
    beam_kwargs = {
        **kwargs,
        "do_sample": False,
        "num_beams": max(2, beamsearch_top),
        "num_return_sequences": beamsearch_top,
        "output_logits": False,
        "output_scores": True,
    }
    output = generate(*args, **beam_kwargs)
    prompt_length = kwargs["input_ids"].shape[1]
    decoded = asr.processor.batch_decode(
        output.sequences[:, prompt_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return [
        {"text": parse_asr_output(text, user_language=language)[1], "beam_score": score}
        for text, score in zip(decoded, output.sequences_scores.tolist(), strict=True)
    ]


def _sentence_confidence(diagnostics, tokenizer) -> tuple[float | None, int]:
    text_tag = tokenizer.get_added_vocab().get("<asr_text>")
    excluded = set(tokenizer.all_special_ids) | {text_tag}
    text_logprobs = []
    for chunk in diagnostics:
        start = next(
            (i + 1 for i, step in enumerate(chunk) if step["selected_token_id"] == text_tag),
            0,
        )
        text_logprobs.extend(
            step["selected_token_logprob"]
            for step in chunk[start:]
            if step["selected_token_id"] not in excluded
        )

    count = len(text_logprobs)
    if count == 0:
        return None, 0
    return math.exp(math.fsum(text_logprobs) / count), count


def _transcribe_with_topk(
    asr: Qwen3ASRModel,
    audio_path: str,
    context: str,
    top_k: int,
    *,
    language: str | None = None,
    beamsearch_top: int = 10,
    return_time_stamps: bool = False,
):
    language = (language or "").strip() or None
    generate = asr.model.generate
    tokenizer = asr.processor.tokenizer
    diagnostics = []
    sentences = []

    def generate_with_topk(*args, **kwargs):
        if beamsearch_top:
            sentences.append(
                _sentence_candidates(asr, generate, beamsearch_top, args, kwargs, language=language)
            )

        kwargs["output_logits"] = True
        output = generate(*args, **kwargs)
        chunk = len(diagnostics) + 1
        selected = output.sequences[0, -len(output.logits):].tolist() if output.logits else []
        ranked = []
        for token_id, step_logits in zip(selected, output.logits, strict=True):
            logits = step_logits[0].float()  # 本脚本每次生成只处理一条音频片段。
            logprobs = logits.log_softmax(dim=-1)
            values, ids = logits.topk(min(top_k, logits.numel()))
            ranked.append((ids, values, logprobs[ids].exp(), logprobs[token_id]))
        if ranked:
            ids, values, probs, selected_logprobs = (
                torch.stack(items).tolist() for items in zip(*ranked)
            )
            diagnostics.append([
                {
                    "chunk": chunk,
                    "step": step,
                    "selected_token_id": token_id,
                    "selected_token": _token_text(tokenizer, token_id, selected[:step]),
                    "selected_token_logprob": selected_logprobs[step],
                    "token_ids": ids[step],
                    "tokens": [
                        _token_text(tokenizer, candidate, selected[:step])
                        for candidate in ids[step]
                    ],
                    "logits": values[step],
                    "probs": probs[step],
                }
                for step, token_id in enumerate(selected)
            ])
        return output

    audio = _audio_with_annotations(audio_path)
    with patch.object(asr.model, "generate", new=generate_with_topk):
        results = asr.transcribe(
            audio=audio,
            context=context,
            language=language,
            return_time_stamps=return_time_stamps,
        )
    return results, diagnostics, sentences


def _print_topk(diagnostics) -> None:
    for chunk in diagnostics:
        for step in chunk:
            print(f"token_topk={step}")


def _print_beamsearch_top(sentences) -> None:
    for chunk, candidates in enumerate(sentences, 1):
        label = "beamsearch_top" if len(sentences) == 1 else f"chunk_{chunk}_beamsearch_top"
        for rank, candidate in enumerate(candidates, 1):
            print(f"{label}[{rank}] score={candidate['beam_score']:.6f} text={candidate['text']!r}")


def _print_sentence_confidence(text: str, diagnostics, tokenizer) -> None:
    confidence, count = _sentence_confidence(diagnostics, tokenizer) if text.strip() else (None, 0)
    if confidence is None:
        print("sentence_confidence=N/A scored_tokens=0")
    else:
        print(f"sentence_confidence={confidence:.6f} scored_tokens={count}")


def test_single_local(
    asr: Qwen3ASRModel, audio_path: str, context: str = "", top_k: int = 10,
    beamsearch_top: int = 10, *, language: str | None = None,
) -> None:
    results, diagnostics, sentences = _transcribe_with_topk(
        asr, audio_path, context, top_k, language=language, beamsearch_top=beamsearch_top
    )
    assert isinstance(results, list) and len(results) == 1
    _print_result(results, (audio_path,))
    _print_sentence_confidence(results[0].text, diagnostics, asr.processor.tokenizer)
    _print_beamsearch_top(sentences)
    _print_topk(diagnostics)


def test_single_with_timestamps(
    asr: Qwen3ASRModel, audio_path: str, context: str = "", top_k: int = 10,
    beamsearch_top: int = 10, *, language: str | None = None,
) -> None:
    results, diagnostics, sentences = _transcribe_with_topk(
        asr, audio_path, context, top_k,
        language=language, beamsearch_top=beamsearch_top, return_time_stamps=True,
    )
    assert len(results) == 1
    assert results[0].time_stamps is not None
    _print_result(results, (audio_path,))
    _print_sentence_confidence(results[0].text, diagnostics, asr.processor.tokenizer)
    _print_beamsearch_top(sentences)
    _print_topk(diagnostics)

if __name__ == "__main__":
    ASR_MODEL_PATH = "./model-bin/Qwen3-ASR-1.7B"
    FORCED_ALIGNER_PATH = None # "Qwen/Qwen3-ForcedAligner-0.6B"  # 设为 None 时跳过时间戳

    data_dir = "/workspace/repositories/opusi/Qwen3-ASR/data-bin/simple/*.wav"
    language = '' # None  # 自动识别语种，也可填 "Chinese"、"English" 等
    prompt = ""  # 转写要求
    context = ""  # 音频主题、领域背景、上一段转写等
    hotwords = "稍微歇口气，歇口气，歇息" # "歇口气"
    asr_context = "\n".join(part.strip() for part in (prompt, context, hotwords) if part.strip())
    top_k = 10
    beamsearch_top = 10  # 设为 0 时跳过束搜索
    # audio_paths = sorted(glob.glob(data_dir, recursive=True))
    audio_path = "/workspace/repositories/opusi/Qwen3-ASR/data-bin/difficult/124.m4a"
    asr = Qwen3ASRModel.from_pretrained(
        ASR_MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        # attn_implementation="flash_attention_2",
        forced_aligner=FORCED_ALIGNER_PATH,
        forced_aligner_kwargs=dict(
            dtype=torch.bfloat16,
            device_map="cuda:0",
            # attn_implementation="flash_attention_2",
        ),
        max_inference_batch_size=1,
        max_new_tokens=256,
    )
    # for audio_path in audio_paths:
        # for i in range(10):
        #     print('------------------',i,'-------------------')
    test_single_local(asr, audio_path, asr_context, top_k, beamsearch_top, language=language)
    if FORCED_ALIGNER_PATH:
        test_single_with_timestamps(asr, audio_path, asr_context, top_k, beamsearch_top, language=language)
        # break
