"""Evaluate the source probe on the same short WAV in both environments."""

import argparse
import json
from pathlib import Path

import torch
from qwen_asr import Qwen3ASRModel

from qwen3_asr_transformers_single_beamsearch import _transcribe_with_topk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    asr = Qwen3ASRModel.from_pretrained(
        str(args.model.resolve()), dtype=torch.float16, device_map="cuda:0",
        max_inference_batch_size=1, max_new_tokens=256,
    )
    result = {}
    for name, context in (("baseline", ""), ("contextual", "我不能歇息，")):
        transcripts, diagnostics, _ = _transcribe_with_topk(
            asr, str(args.audio), context, 10, language="Chinese", beamsearch_top=0,
        )
        steps = diagnostics[0]
        prefix = ""
        for step in steps:
            if prefix == "只要稍微":
                result[name] = {
                    "text": transcripts[0].text,
                    "prefix": prefix,
                    "probabilities": dict(zip(step["tokens"], step["probs"], strict=True)),
                }
                break
            prefix += step["selected_token"]
        else:
            result[name] = {"text": transcripts[0].text, "prefix": None}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
