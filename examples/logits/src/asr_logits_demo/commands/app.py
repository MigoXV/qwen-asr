import asyncio
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import subprocess
from typing import Optional

import typer

from asr_logits_demo.engine import DirectEngine, MODEL_LABEL, decode_audio
from asr_logits_demo.report import measure, summarize, summarize_distributions, write_json


app = typer.Typer()
logger = logging.getLogger(__name__)


@app.callback()
def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


async def evaluate(manifest_path: Path, model: Path, report: Path, dtype: str, limit: int,
                   detailed: bool = False) -> None:
    if report.resolve().parent != manifest_path.resolve().parent:
        raise typer.BadParameter("报告与清单应保存到同一个目录", param_hint="--report")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest["samples"][:limit]
    if not rows:
        raise typer.BadParameter("清单没有样本", param_hint="--manifest")
    engine = DirectEngine(model.resolve(), dtype)
    samples = []
    try:
        for item in rows:
            record = {**item}
            try:
                raw = (manifest_path.parent / item["audio"]).read_bytes()
                if sha256(raw).hexdigest() != item["sha256"]:
                    raise ValueError(f"Audio checksum mismatch for {item['id']}")
                audio = decode_audio(raw)
                if detailed:
                    from asr_logits_demo.distributions import compare_detailed

                    def progress(stage, done, total):
                        if done == total:
                            logger.info("%s %s %d/%d", item["id"], stage, done, total)

                    result = await compare_detailed(
                        engine, audio, manifest["context"], manifest["terms"],
                        reference=item["reference"], target=item["target"], progress=progress,
                    )
                else:
                    result = await engine.compare(
                        audio, manifest["context"], manifest["terms"],
                        reference=item["reference"], target=item["target"],
                    )
                record["result"] = result
                record["metrics"] = measure(item, result, manifest["terms"])
            except Exception as error:
                logger.exception("样本 %s 转写失败", item["id"])
                record["error"] = str(error)
            samples.append(record)
            logger.info("样本 %d/%d %s", len(samples), len(rows), item["id"])
    finally:
        engine.close()
    header = {key: value for key, value in manifest.items() if key != "samples"}
    selector = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_command = ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"]
    if selector:
        gpu_command.extend(["-i", selector])
    gpu = subprocess.check_output(gpu_command, text=True).strip().splitlines()
    payload = {
        **header, "format_version": 2 if detailed else 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "runtime": {"model": MODEL_LABEL, "model_path": str(model.resolve()), "dtype": dtype,
                    "vllm": version("vllm"), "torch": version("torch"), "gpu": gpu,
                    "decoding": "greedy", "language": "Chinese", "logprobs": "raw_logprobs"},
        "summary": summarize(samples), "samples": samples,
    }
    if detailed:
        payload["distribution_summary"] = summarize_distributions(samples)
    if payload["summary"]["complete"] != len(samples):
        failed = report.with_name(f"{report.stem}.failed{report.suffix}")
        write_json(failed, payload)
        logger.error("部分样本运行失败，诊断结果保存在 %s", failed)
        raise typer.Exit(1)
    write_json(report, payload)


@app.command()
def capture(
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    model: Path = typer.Option(..., exists=True, file_okay=False, envvar="ASR_LOGITS_MODEL"),
    report: Path = typer.Option(...),
    dtype: str = typer.Option("float16"),
    limit: int = typer.Option(20, min=1),
    detailed: bool = typer.Option(False, "--detailed"),
):
    """Run both conditions against a frozen validation manifest."""
    asyncio.run(evaluate(manifest, model, report, dtype, limit, detailed))


@app.command()
def serve(
    report: Path = typer.Option(..., dir_okay=False, envvar="ASR_LOGITS_REPORT"),
    highlights: Optional[Path] = typer.Option(None, dir_okay=False, envvar="ASR_LOGITS_HIGHLIGHTS"),
    model: Optional[Path] = typer.Option(None, file_okay=False, envvar="ASR_LOGITS_MODEL"),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8091),
    cert: Optional[Path] = typer.Option(None, exists=True, dir_okay=False, readable=True, envvar="ASR_LOGITS_TLS_CERT"),
    key: Optional[Path] = typer.Option(None, exists=True, dir_okay=False, readable=True, envvar="ASR_LOGITS_TLS_KEY"),
):
    """Serve the precomputed report and optional live comparison."""
    if (cert is None) != (key is None):
        raise typer.BadParameter("HTTPS 需要同时提供证书和私钥", param_hint="--cert / --key")

    import uvicorn
    from asr_logits_demo.web.app import create_app

    uvicorn.run(
        create_app(report.resolve(), model.resolve() if model else None,
                   highlights.resolve() if highlights else None),
        host=host, port=port, ssl_certfile=str(cert) if cert else None, ssl_keyfile=str(key) if key else None,
    )


if __name__ == "__main__":
    app()
