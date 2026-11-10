"""将中英文及不同长度的混合 RPC 与同权重原生转写逐字比较。"""

import asyncio
import json
from pathlib import Path

import grpc
import typer

from benchmark_asr import request, variants
from qwen_asr.protos.asr.ux_speech_pb2_grpc import UxSpeechStub

app = typer.Typer(add_completion=False)


@app.command()
def main(
    audio: list[Path] = typer.Option(...),
    reference: Path = typer.Option(..., exists=True),
    output: Path = typer.Option(...),
    server: str = typer.Option("192.168.0.200:50011"),
    duration: list[float] = typer.Option([10., 20.]),
    clients: list[int] = typer.Option([1, 3, 7, 17, 31, 32, 63, 64]),
    rounds: int = typer.Option(3, min=1),
):
    if any(n < 1 or n > 256 for n in clients):
        raise typer.BadParameter("并发必须为 1..256")
    output.mkdir(parents=True, exist_ok=False)
    oracle = {r["pcm_sha256"]: r for r in json.loads(reference.read_text())}
    inputs = []
    for path in audio:
        sr, items = variants(path, duration)
        for item in items:
            if item["sha256"] not in oracle:
                raise typer.BadParameter(f"原生参考缺少音频: {path} {item['duration_s']}")
            inputs.append({**item, "file": path.name, "sample_rate": sr})
    records = []

    async def run():
        async with grpc.aio.insecure_channel(server) as channel:
            await asyncio.wait_for(channel.channel_ready(), 60)
            stub = UxSpeechStub(channel)

            async def one(index, iteration, count):
                item = inputs[(index + iteration) % len(inputs)]
                result = await request(stub, item["pcm"], item["sample_rate"], 180)
                expected = oracle[item["sha256"]]["transcript"]
                row = {"file": item["file"], "duration_s": item["duration_s"],
                       "sha256": item["sha256"], "iteration": iteration, "clients": count,
                       "expected": expected, "exact_match": result["transcript"] == expected,
                       **result}
                records.append(row)
                with (output / "raw.jsonl").open("a") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            for iteration in range(rounds):
                for count in clients:
                    await asyncio.gather(*(one(i, iteration, count) for i in range(count)))

    asyncio.run(run())
    errors = [r for r in records if r["error"]]
    mismatches = [r for r in records if not r["exact_match"]]
    summary = {"requests": len(records), "errors": len(errors), "exact_matches": len(records)-len(mismatches),
               "mismatches": mismatches, "reference": str(reference), "clients": clients,
               "purpose": "correctness_only"}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    typer.echo(f"requests={len(records)} errors={len(errors)} mismatches={len(mismatches)}")
    if errors or mismatches:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
