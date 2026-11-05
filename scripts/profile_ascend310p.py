"""用上游 CPU/NPU profiler 定位图模式热点；采集轮次不作为吞吐验收。"""

import cProfile
import json
import pstats
import time
import wave
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False)


@app.command()
def main(
    model: Path = typer.Option(..., exists=True),
    audio: Path = typer.Option(..., exists=True),
    output: Path = typer.Option(...),
    duration: float = typer.Option(30, min=0.1, max=30),
    workers: int = typer.Option(32, min=1, max=128),
    batch: list[int] = typer.Option([8, 32]),
    batched_tokens: int = typer.Option(4096, min=1),
    max_model_len: int = typer.Option(1024, min=1),
    memory_utilization: float = typer.Option(0.95, min=0.01, max=0.98),
    kv_cache_memory_mib: int | None = typer.Option(None, min=1),
    async_scheduling: bool = typer.Option(False),
    profile: bool = typer.Option(True, help="关闭时只做未采样的批量对照。"),
    rounds: int = typer.Option(3, min=1),
):
    from vllm import LLM, SamplingParams
    from vllm.transformers_utils.processors.qwen3_asr import Qwen3ASRProcessor

    from qwen_asr.engines.vllm.ascend.config import build_engine_config

    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise typer.BadParameter("请使用空输出目录")
    output.mkdir(parents=True, exist_ok=True)
    with wave.open(str(audio)) as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise typer.BadParameter("要求单声道 PCM16 WAV")
        sr = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
    length = round(sr * duration)
    samples = np.tile(samples, (length + len(samples) - 1) // len(samples))[:length]
    processor = Qwen3ASRProcessor.from_pretrained(str(model), fix_mistral_regex=True)
    prompt = processor.apply_chat_template([
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ], add_generation_prompt=True, tokenize=False)
    config = build_engine_config(model=str(model), max_new_tokens=512, workers=workers,
        memory_utilization=memory_utilization, kv_cache_memory_mib=kv_cache_memory_mib, max_model_len=max_model_len,
        max_num_batched_tokens=batched_tokens, enforce_eager=False,
        graph_mode="FULL_DECODE_ONLY", async_scheduling=async_scheduling, ascend_soc="310p")
    config.pop("ascend_soc")
    config.pop("max_new_tokens")
    config["profiler_config"] = {"profiler": "torch", "torch_profiler_dir": str(output / "traces"),
                                 "torch_profiler_record_shapes": True,
                                 "torch_profiler_with_stack": True}
    (output / "config.json").write_text(json.dumps(config, indent=2))
    engine = LLM(**config)
    params = SamplingParams(temperature=0, max_tokens=512)
    results = []
    for count in batch:
        inputs = [{"prompt": prompt, "multi_modal_data": {"audio": [(samples, sr)]}} for _ in range(count)]
        engine.generate(inputs, params)
        for index in range(rounds):
            started = time.perf_counter()
            outputs = engine.generate(inputs, params)
            elapsed = time.perf_counter() - started
            row = {"batch": count, "round": index + 1, "elapsed_s": elapsed,
                   "throughput_x": count * duration / elapsed,
                   "output_tokens": sum(len(o.outputs[0].token_ids) for o in outputs),
                   "finish_reasons": [o.outputs[0].finish_reason for o in outputs],
                   "transcripts": [o.outputs[0].text for o in outputs]}
            if any(reason != "stop" for reason in row["finish_reasons"]):
                raise RuntimeError("存在未正常完成的转写")
            results.append(row)
            typer.echo(json.dumps({k: v for k, v in row.items() if k != "transcripts"}))
            (output / "unprofiled.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    if not profile:
        return
    # 最后一档采集整个生成过程，包含 encoder、prefill 和图解码。
    frontend = cProfile.Profile()
    engine.start_profile(profile_prefix=f"asr06b-graph-batch{batch[-1]}")
    frontend.enable()
    try:
        engine.generate(inputs, params)
    finally:
        frontend.disable()
        engine.stop_profile()
    frontend.dump_stats(str(output / "frontend.pstats"))
    with (output / "frontend.txt").open("w") as stream:
        pstats.Stats(frontend, stream=stream).sort_stats("cumulative").print_stats(70)


if __name__ == "__main__":
    app()
