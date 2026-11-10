"""310P 单实例/双实例闭环压测；同一计时窗口计算整卡吞吐。"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import platform
import subprocess
import time
from contextlib import suppress
from pathlib import Path

import grpc
import numpy as np
import typer

from benchmark_asr import request, variants
from qwen_asr.protos.asr.ux_speech_pb2_grpc import UxSpeechStub

app = typer.Typer(add_completion=False)


def metrics(records: list[dict], elapsed: float) -> dict:
    good = [r for r in records if not r["error"]]
    result = {"elapsed_s": elapsed, "success": len(good), "errors": len(records) - len(good),
              "throughput_x": sum(r["audio_duration_s"] for r in good) / elapsed,
              "qps": len(good) / elapsed, "requests": len(records)}
    for key in ("latency_s", "first_packet_s", "first_text_s", "rtf"):
        values = [r[key] for r in good if r.get(key) is not None]
        for p in (50, 95, 99):
            result[f"{key}_p{p}"] = float(np.percentile(values, p)) if values else None
    return result


async def run_round(stubs, inputs, concurrency, seconds, min_requests, timeout):
    started_unix = time.time()
    started = time.perf_counter()
    records = []
    failed = False

    async def client(index):
        nonlocal failed
        sequence = 0
        while not failed and (time.perf_counter() - started < seconds or len(records) < min_requests):
            # 固定每个并发客户端的目标，避免两个服务各 32 容量时瞬时偏到一侧。
            # 总并发小于实例数时轮换目标，仍保持全局并发不变。
            target = (index if concurrency >= len(stubs) else index + sequence) % len(stubs)
            item = inputs[(index + sequence) % len(inputs)]
            result = await request(stubs[target], item["pcm"], item["sample_rate"], timeout)
            row = {"client": index, "sequence": sequence, "target": target,
                   "input": item["name"], "audio_duration_s": item["duration_s"],
                   **result, "rtf": result["latency_s"] / item["duration_s"]}
            records.append(row)
            failed = failed or bool(result["error"])
            sequence += 1

    await asyncio.gather(*(client(i) for i in range(concurrency)))
    elapsed = time.perf_counter() - started
    return {**metrics(records, elapsed), "started_unix": started_unix, "ended_unix": time.time(),
            "records": records,
            "per_target": {str(i): metrics([r for r in records if r["target"] == i], elapsed)
                           for i in range(len(stubs))}}


@app.command()
def main(
    output: Path = typer.Option(...),
    audio: list[Path] = typer.Option(..., help="单声道 PCM16 WAV，可重复指定；多文件轮换。"),
    model_name: str = typer.Option(..., help="实际部署的模型名称，避免混淆 0.6B 与 1.7B 指标。"),
    deployment_config: Path | None = typer.Option(None, exists=True, help="部署参数与版本证据 JSON。"),
    server: list[str] = typer.Option(["192.168.0.200:50011"], help="单/双实例目标，可重复指定。"),
    duration: list[float] = typer.Option([5.0, 10.0, 20.0]),
    clients: list[int] = typer.Option([1, 4, 16, 32, 64, 128]),
    rounds: int = typer.Option(3, min=1),
    seconds: float = typer.Option(60, min=0),
    min_requests: int = typer.Option(32, min=1),
    warmup: int = typer.Option(2, min=0),
    timeout: float = typer.Option(180, min=1),
    resource_host: str = typer.Option("w200", help="通过免密 SSH 每秒采样 npu-smi。"),
    execution_mode: str = typer.Option("FULL_DECODE_ONLY"),
    workers: int = typer.Option(128, min=1),
    mixed: bool = typer.Option(False, help="在同一轮内混合全部音频长度；用于长稳态。"),
):
    if output.exists() and any(output.iterdir()):
        raise typer.BadParameter("输出目录必须为空，避免混入其他配置的数据")
    if not clients or any(n < 1 or n > 256 for n in clients):
        raise typer.BadParameter("并发必须为 1..256")
    inputs = []
    for path in audio:
        sr, items = variants(path, duration)
        # 显式指定长度的正式矩阵不额外混入原音长度。
        selected = [item for item in items if not duration or any(abs(item["duration_s"] - d) < 1 / sr for d in duration)]
        inputs.extend({**item, "name": f"{path.stem}-{item['duration_s']:.3f}s", "sample_rate": sr}
                      for item in selected)
    output.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = {"revision": revision, "started_unix": time.time(),
                "workspace_diff": subprocess.check_output(["git", "diff", "--stat"], text=True),
                "model_name": model_name,
                "deployment": json.loads(deployment_config.read_text()) if deployment_config else None,
                "servers": server, "dtype": "float16", "workers_per_instance": workers,
                "execution_mode": execution_mode, "clients": clients, "rounds": rounds,
                "min_round_s": seconds, "min_requests": min_requests, "warmup": warmup,
                "python": platform.python_version(), "mixed": mixed,
                "audio_files": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in audio},
                "inputs": [{k: v for k, v in item.items() if k != "pcm"} for item in inputs],
                "definitions": {"throughput_x": "successful audio seconds / common round makespan",
                                "qps": "successful requests / common round makespan",
                                "rtf": "request completion latency / audio duration",
                                "upload": "complete PCM sent immediately; output deltas until final"}}
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))

    async def run():
        channels = [grpc.aio.insecure_channel(s) for s in server]
        stubs = [UxSpeechStub(c) for c in channels]
        summaries = []

        async def monitor():
            while True:
                command = ["npu-smi", "info"]
                if resource_host:
                    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", resource_host, *command]
                process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE,
                                                               stderr=asyncio.subprocess.PIPE)
                try:
                    data, error = await asyncio.wait_for(process.communicate(), 10)
                    row = {"time_unix": time.time(), "exit_code": process.returncode,
                           "npu_smi": data.decode(errors="replace"), "stderr": error.decode(errors="replace")}
                    with (output / "resources.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
                finally:
                    if process.returncode is None:
                        process.kill()
                        await process.wait()
                await asyncio.sleep(1)

        monitor_task = asyncio.create_task(monitor())
        try:
            await asyncio.wait_for(asyncio.gather(*(c.channel_ready() for c in channels)), 60)
            cases = [inputs] if mixed else [[item] for item in inputs]
            for case in cases:
                case_name = "mixed" if mixed else case[0]["name"]
                for concurrent in clients:
                    for _ in range(warmup):
                        warm = await asyncio.gather(*(
                            request(stubs[i % len(stubs)], case[i % len(case)]["pcm"],
                                    case[i % len(case)]["sample_rate"], timeout)
                            for i in range(concurrent)))
                        with (output / "warmup.jsonl").open("a") as f:
                            f.write(json.dumps({"case": case_name, "clients": concurrent,
                                                "records": warm}, ensure_ascii=False) + "\n")
                        if any(r["error"] for r in warm):
                            raise RuntimeError(f"Warmup failed: {warm}")
                    results = []
                    for round_index in range(rounds):
                        result = await run_round(stubs, case, concurrent, seconds, min_requests, timeout)
                        row = {"case": case_name, "clients": concurrent, "round": round_index + 1, **result}
                        with (output / "raw.jsonl").open("a") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        results.append(result)
                        typer.echo(f"{case_name} clients={concurrent} round={round_index+1} "
                                   f"speed={result['throughput_x']:.2f}x qps={result['qps']:.3f} errors={result['errors']}")
                        if result["errors"]:
                            raise RuntimeError("Benchmark request failed; raw records retained")
                    records = [r for result in results for r in result["records"]]
                    summary = {"case": case_name, "clients": concurrent,
                               **metrics(records, sum(r["elapsed_s"] for r in results)),
                               "throughput_x_median": float(np.median([r["throughput_x"] for r in results])),
                               "throughput_x_min": min(r["throughput_x"] for r in results),
                               "throughput_x_max": max(r["throughput_x"] for r in results)}
                    summaries.append(summary)
                    (output / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2))
                    with (output / "summary.csv").open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(summary))
                        writer.writeheader()
                        writer.writerows(summaries)
        finally:
            monitor_task.cancel()
            with suppress(asyncio.CancelledError):
                await monitor_task
            await asyncio.gather(*(c.close() for c in channels))

    asyncio.run(run())


if __name__ == "__main__":
    app()
