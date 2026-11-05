"""用上游原生模型生成参考转写，不经过项目引擎或 gRPC。"""

import json
import time
import hashlib
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)


@app.command()
def main(
    model: Path = typer.Option(..., exists=True),
    audio: list[Path] = typer.Option(...),
    output: Path = typer.Option(...),
    duration: list[float] = typer.Option([], help="额外循环/裁切到指定秒数，仅生成正确性参考。"),
    memory_utilization: float = typer.Option(0.8, min=0.01, max=0.9),
):
    import numpy as np
    from benchmark_asr import variants
    from qwen_asr.inferencers.text.asr_output import parse_asr_output
    from vllm import LLM, SamplingParams
    from vllm.transformers_utils.processors.qwen3_asr import Qwen3ASRProcessor

    processor = Qwen3ASRProcessor.from_pretrained(str(model), fix_mistral_regex=True)
    prompt = processor.apply_chat_template([
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ], add_generation_prompt=True, tokenize=False)
    engine = LLM(model=str(model), dtype="float16", tensor_parallel_size=1,
                 max_model_len=4096, max_num_seqs=4, max_num_batched_tokens=4096,
                 gpu_memory_utilization=memory_utilization, enforce_eager=True,
                 enable_prefix_caching=False, mm_processor_cache_gb=0,
                 limit_mm_per_prompt={"audio": 1}, async_scheduling=False,
                 additional_config={"ascend_compilation_config": {
                     "fuse_norm_quant": False, "enable_npu_graph_ex": False}})
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in audio:
        sr, inputs = variants(path, duration)
        for item in inputs:
            samples = np.frombuffer(item["pcm"], dtype="<i2").astype(np.float32) / 32768
            started = time.perf_counter()
            result = engine.generate([{"prompt": prompt, "multi_modal_data": {"audio": [(samples, sr)]}}],
                                     SamplingParams(temperature=0, max_tokens=512))
            out = result[0].outputs[0]
            row = {"file": path.name, "duration_s": len(samples) / sr, "text": out.text,
                   "model": str(model), "pcm_sha256": hashlib.sha256(item["pcm"]).hexdigest(),
                   "transcript": parse_asr_output(out.text)[1],
                   "finish_reason": out.finish_reason, "token_count": len(out.token_ids),
                   "elapsed_s": time.perf_counter() - started, "purpose": "correctness_reference_only"}
            rows.append(row)
            typer.echo(json.dumps(row, ensure_ascii=False))
            output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
            if out.finish_reason == "length" or not out.text.strip():
                raise RuntimeError(f"Native transcription empty or truncated: {path}")


if __name__ == "__main__":
    app()
