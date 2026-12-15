"""Serve cached evidence and optionally run a fresh paired experiment."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import subprocess
from time import monotonic
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from asr_logits_demo.distributions import compare_detailed

from asr_logits_demo.engine import DirectEngine, decode_audio
from asr_logits_demo.report import probability_example


logger = logging.getLogger(__name__)
WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"
MAX_BYTES = 25 * 1024 * 1024
MAX_GLOSSARY_CHARS = 1000


def create_app(report_path: Path, model: Path | None = None, highlights: Path | None = None) -> FastAPI:
    engine: DirectEngine | None = None
    engine_slot = asyncio.Lock()
    cached_reports: dict[Path, tuple[tuple[int, int, int], dict]] = {}
    jobs: dict[str, dict] = {}
    detailed_task: asyncio.Task | None = None

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            if detailed_task is not None and not detailed_task.done():
                detailed_task.cancel()
                await asyncio.gather(detailed_task, return_exceptions=True)
            if engine is not None:
                engine.close()

    app = FastAPI(title="电力电子 ASR 概率对照", lifespan=lifespan)

    def report_data(path: Path) -> dict:
        try:
            stamp = path.stat()
            current = stamp.st_mtime_ns, stamp.st_size, stamp.st_ino
            cached = cached_reports.get(path)
            if cached is None or cached[0] != current:
                candidate = json.loads(path.read_text(encoding="utf-8"))
                if candidate.get("format_version") not in {1, 2}:
                    raise ValueError("unknown report version")
                cached = cached_reports[path] = (current, candidate)
            return cached[1]
        except FileNotFoundError:
            raise HTTPException(404, "预计算报告尚未生成") from None
        except (ValueError, OSError) as error:
            logger.warning("无法读取预计算报告 %s", error)
            raise HTTPException(503, "预计算报告暂时无法读取") from None

    def sample_data(sample_id: str) -> tuple[dict, Path]:
        paths = [report_path]
        if highlights is not None and highlights != report_path and highlights.is_file():
            paths.append(highlights)
        for path in paths:
            for row in report_data(path)["samples"]:
                if row["id"] == sample_id:
                    return row, path.parent
        raise HTTPException(404, "样本不存在")

    @app.get("/api/status")
    async def status():
        return {"live_configured": model is not None, "live_ready": engine is not None,
                "detailed_configured": model is not None}

    @app.get("/api/report")
    def get_report():
        return {**report_overview(report_data(report_path)), "has_highlights": bool(highlights and highlights.is_file())}

    @app.get("/api/highlights")
    def get_highlights():
        if highlights is None:
            raise HTTPException(404, "全量筛选结果尚未发布")
        return report_overview(report_data(highlights))

    def report_overview(data):
        def sample_summary(row):
            keys = ("id", "duration", "target", "metrics", "error", "screening", "highlight_reasons", "rank")
            overview = {key: row[key] for key in keys if key in row}
            detail = row.get("result", {}).get("detail")
            if detail:
                overview["distribution"] = {
                    **detail["summary"],
                    "top10_mass": detail["sentences"]["top10_mass"],
                }
            return overview

        return {
            **{key: value for key, value in data.items() if key != "samples"},
            "probability_example": probability_example(data["samples"]),
            "samples": [sample_summary(row) for row in data["samples"]],
        }

    @app.get("/api/samples/{sample_id}")
    def get_sample(sample_id: str):
        return sample_data(sample_id)[0]

    @app.get("/api/samples/{sample_id}/audio")
    def get_audio(sample_id: str):
        row, directory = sample_data(sample_id)
        path = (directory / row["audio"]).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise HTTPException(404, "录音文件暂不可用")
        return FileResponse(path, media_type="audio/wav")

    def check_slot():
        if model is None:
            raise HTTPException(503, "现场推理未配置，可继续查看预计算报告")
        if engine_slot.locked() or (detailed_task is not None and not detailed_task.done()):
            raise HTTPException(409, "正在运行另一组对照，请稍后重试")

    async def prepare(audio: UploadFile, domain: str, glossary: str):
        terms = list(dict.fromkeys(
            term.strip() for term in glossary.replace("、", ",").replace("，", ",").replace("\n", ",").split(",")
            if term.strip()
        ))
        if not domain.strip() and not terms:
            raise HTTPException(422, "请输入领域背景或至少一个术语")
        data = await audio.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "音频文件不能超过 25 MB")
        try:
            return await asyncio.to_thread(decode_audio, data), terms
        except (ValueError, subprocess.TimeoutExpired) as error:
            raise HTTPException(422, "无法读取音频，请提供 30 秒以内的有效文件") from error

    async def get_engine() -> DirectEngine:
        nonlocal engine
        if engine is None:
            startup = asyncio.create_task(asyncio.to_thread(DirectEngine, model))
            try:
                engine = await asyncio.shield(startup)
            except asyncio.CancelledError:
                try:
                    engine = await startup
                except Exception:
                    logger.exception("取消期间加载模型失败")
                raise
        return engine

    def reset_failed_engine():
        nonlocal engine
        if engine is not None and engine.engine.errored:
            engine.close()
            engine = None

    @app.post("/api/compare")
    async def compare(
        audio: UploadFile = File(...),
        domain: str = Form("", max_length=400),
        glossary: str = Form("", max_length=MAX_GLOSSARY_CHARS),
    ):
        check_slot()
        async with engine_slot:
            waveform, terms = await prepare(audio, domain, glossary)
            try:
                return await (await get_engine()).compare(waveform, domain, terms)
            except asyncio.TimeoutError as error:
                raise HTTPException(504, "本次运行超时，可重新提交") from error
            except Exception as error:
                logger.exception("现场推理失败")
                reset_failed_engine()
                raise HTTPException(503, "现场推理失败，请稍后重试") from error

    def clean_jobs():
        for identifier in list(jobs):
            if monotonic() - jobs[identifier].get("ended", monotonic()) > 900:
                jobs.pop(identifier)
        while len(jobs) >= 8:
            jobs.pop(next(iter(jobs)))

    @app.post("/api/compare/detailed", status_code=202)
    async def start_detailed(
        audio: UploadFile = File(...),
        domain: str = Form("", max_length=400),
        glossary: str = Form("", max_length=MAX_GLOSSARY_CHARS),
    ):
        nonlocal detailed_task
        check_slot()
        async with engine_slot:
            waveform, terms = await prepare(audio, domain, glossary)
            clean_jobs()
            identifier = uuid4().hex
            job = jobs[identifier] = {"status": "running", "stage": "loading", "done": 0, "total": 1}

            def progress(stage, done, total):
                job.update(stage=stage, done=done, total=total)

            async def run():
                try:
                    instance = await get_engine()
                    job["result"] = await asyncio.wait_for(
                        compare_detailed(instance, waveform, domain, terms, progress=progress), timeout=300,
                    )
                    job["status"] = "complete"
                except asyncio.CancelledError:
                    job["status"] = "cancelled"
                    raise
                except asyncio.TimeoutError:
                    job.update(status="failed", error="详细分析超时，可重新提交较短的录音")
                except Exception:
                    logger.exception("现场详细分析失败")
                    reset_failed_engine()
                    job.update(status="failed", error="详细分析失败，可重新运行快速对照或重试")
                finally:
                    job["ended"] = monotonic()

            detailed_task = asyncio.create_task(run(), name=f"asr-detail-{identifier}")

            def finished(task):
                if task.cancelled():
                    job.update(status="cancelled", ended=monotonic())

            detailed_task.add_done_callback(finished)
        return {"id": identifier}

    @app.get("/api/compare/detailed/{identifier}")
    async def detailed_status(identifier: str):
        job = jobs.get(identifier)
        if job is None or monotonic() - job.get("ended", monotonic()) > 900:
            raise HTTPException(404, "这次分析已过期，可重新提交")
        return {key: value for key, value in job.items() if key != "ended"}

    @app.delete("/api/compare/detailed/{identifier}")
    async def cancel_detailed(identifier: str):
        job = jobs.get(identifier)
        if job is None:
            raise HTTPException(404, "没有找到这次分析")
        if job["status"] == "running" and detailed_task is not None:
            job["status"] = "cancelling"
            detailed_task.cancel()
        return {"status": job["status"]}

    @app.api_route("/api", methods=["GET", "HEAD"], include_in_schema=False)
    @app.api_route("/api/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def unknown_api():
        raise HTTPException(404, "API 路由不存在")

    app.frontend("/", directory=WEB_DIST, fallback="index.html")
    return app
