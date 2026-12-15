"""三个入口共享上传、录音分段、推理配额与取消路径。"""

import asyncio
from contextlib import aclosing
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event

from aiohttp import web

from qwen_asr.engines.errors import EngineCapacityExceeded, EngineUnavailable
from qwen_asr.inferencers.errors import ASROutputLimitExceeded
from qwen_asr.inferencers.recording import BYTES_PER_SECOND, RATE, SHORT_BYTES, RecordingTooLong, decode_recording
from qwen_asr.vad.protocol import DeadlineExceededError, EngineError, ResourceExhaustedError
from qwen_asr.vad.segments import SpeechBuffer
from .errors import RequestError
from .inputs import INLINE_LIMIT, read_form, read_json
from .output import Output

logger = logging.getLogger(__name__)
FILE_SECONDS = 7200
INLINE_SECONDS = 1200


def _error(exc):
    if isinstance(exc, RequestError):
        return exc
    if isinstance(exc, RecordingTooLong):
        return RequestError(str(exc), status=413, code="audio_too_long")
    if isinstance(exc, web.HTTPRequestEntityTooLarge):
        return RequestError("Upload too large", status=413, code="request_too_large")
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, DeadlineExceededError)):
        return RequestError("Transcription timed out", status=504, code="deadline_exceeded")
    if isinstance(exc, (EngineCapacityExceeded, ResourceExhaustedError, ASROutputLimitExceeded)):
        return RequestError(str(exc), status=429, code="resource_exhausted")
    if isinstance(exc, (EngineUnavailable, EngineError)):
        return RequestError("Transcription engine unavailable", status=503, code="service_unavailable")
    logger.exception("HTTP transcription failed")
    return RequestError("Transcription failed", status=500, code="server_error")


class TranscriptionHandler:
    def __init__(self, resources):
        self.resources = resources
        self.pool = resources.pipeline.preprocessing

    async def handle(self, request):
        capacity = self.resources.capacity
        if not capacity.acquire():
            return RequestError("ASR capacity reached", status=429, code="resource_exhausted").response()
        output = Output(request.match_info.route.name)
        try:
            return await asyncio.wait_for(self._run(request, output), self.resources.config.http_request_timeout)
        except ConnectionError:
            raise
        except Exception as exc:
            error = _error(exc)
            if output.stream is None:
                return error.response()
            await output.fail(error)
            return output.stream
        finally:
            capacity.release()

    async def _read(self, request, kind):
        if kind == "transcriptions":
            with NamedTemporaryFile(prefix="qwen-asr-upload-") as upload:
                options = await read_form(request, self.pool, upload)
                return await self._decode(options, Path(upload.name), FILE_SECONDS)
        if request.content_type != "application/json":
            raise RequestError("Expected application/json")
        body = bytearray()
        async for chunk in request.content.iter_chunked(256 * 1024):
            if len(body) + len(chunk) > INLINE_LIMIT + 1024**2:
                raise RequestError("JSON request too large", status=413, code="request_too_large")
            body.extend(chunk)
        options, data = await self.pool.run(read_json, body, kind == "chat")
        del body
        return await self._decode(options, data, INLINE_SECONDS)

    async def _decode(self, options, source, seconds):
        stopped = Event()
        try:
            recording, size = await self.pool.run(decode_recording, source, seconds, stopped,
                                                  expected=options.expected, pcm_rate=options.pcm_rate)
            return options, recording, size
        except RecordingTooLong:
            raise
        except ValueError as exc:
            raise RequestError("Invalid or unsupported audio recording", code="invalid_audio") from exc
        finally:
            stopped.set()

    async def _run(self, request, output):
        try:
            options, recording, size = await self._read(request, output.kind)
        except (RequestError, RecordingTooLong):
            raise
        except (ValueError, AssertionError, RecursionError, web.HTTPBadRequest) as exc:
            raise RequestError("Malformed request body") from exc
        output.model = options.model
        parts = []
        with recording:
            if options.stream:
                await output.start(request)
            async with aclosing(self._segments(recording, size)) as segments:
                async for pcm in segments:
                    parts.append(await asyncio.wait_for(self._recognize(pcm, options, output),
                                                        self.resources.config.request_timeout))
        text = "".join(parts)
        if options.stream:
            await output.finish(text)
            return output.stream
        response = output.result(text, options.response_format)
        await response.prepare(request)
        await response.write_eof()
        return response

    async def _segments(self, recording, size):
        if size <= SHORT_BYTES:
            yield recording.read()
            return
        async with self.resources.vad.stream(self.resources.vad_detector) as feed:
            speech = SpeechBuffer(feed, RATE)
            while chunk := await self.pool.run(recording.read, 4 * BYTES_PER_SECOND):
                async for event in speech.append(chunk):
                    if event.pcm:
                        yield event.pcm
            for event in await speech.finish():
                if event.pcm:
                    yield event.pcm

    async def _recognize(self, pcm, options, output):
        stream = self.resources.pipeline.infer(
            audio_bytes=pcm, sample_rate=RATE, language_code=options.language,
            interim_results=options.stream, context=options.context or self.resources.config.context,
        )
        sent = ""
        async with aclosing(stream):
            async for text, _, final in stream:
                if options.stream and text != sent:
                    if not text.startswith(sent):
                        raise RuntimeError("Cannot revise a previously streamed transcript")
                    await output.delta(text[len(sent):])
                    sent = text
                if final:
                    return text
        raise RuntimeError("Missing final transcript")
