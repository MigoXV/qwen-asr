"""单条 Connect 的音频时间轴、VAD 生命周期及分段转写。"""
import asyncio
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass
import logging
from uuid import uuid4

from qwen_asr.vad.protocol import EngineError, UnavailableError
from . import codec, settings

logger = logging.getLogger(__name__)
TRANSCRIPT = "conversation.item.input_audio_transcription."
MAX_SECONDS = 20
MAX_MANUAL_BYTES = 4 * 1024 * 1024


def identifier(prefix):
    return f"{prefix}_{uuid4().hex}"


@dataclass
class Segment:
    item: str
    turn: str
    physical: str
    start: int


@dataclass
class Job:
    item: str
    pcm: bytes
    rate: int
    language: str
    prompt: str


class RealtimeSession:
    def __init__(self, vad, pipeline, capacity, config, models, write):
        self.vad = vad
        self.pipeline = pipeline
        self.capacity = capacity
        self.config = config
        self.models = models
        self.write = write
        self.settings = settings.defaults(identifier("sess"))
        self.configured = False
        self.write_lock = asyncio.Lock()
        self.jobs = asyncio.Queue(maxsize=2)
        self.stack = AsyncExitStack()
        self.feed = None
        self.previous = None
        self.pending = set()
        self.active = None
        self.epoch_seconds = 0.
        self.position = 0
        self.base = 0
        self.pcm = bytearray()
        self.committed_through = 0

    @property
    def inputs(self):
        return self.settings["audio"]["input"]

    @property
    def rate(self):
        return self.inputs["format"]["rate"]

    def ms(self, index):
        return round(1000 * (self.epoch_seconds + index / self.rate))

    async def emit(self, kind, **fields):
        message = codec.encode_server_event(dict(type=kind, event_id=identifier("event"), **fields))
        async with self.write_lock:
            await self.write(message)

    async def error(self, code, detail, event_id=None, path=None):
        await self.emit("error", error=dict(type="invalid_request_error", code=code, message=detail,
                                            param=path, event_id=event_id))

    async def run(self, requests):
        await self.emit("session.created", session=self.settings)
        reader = asyncio.create_task(self.read(requests))
        consumer = asyncio.create_task(self.transcribe_jobs())
        completion = asyncio.gather(reader, consumer)
        failure = asyncio.create_task(self.vad.failed.wait())
        try:
            done, _ = await asyncio.wait((completion, failure), return_when=asyncio.FIRST_COMPLETED)
            if completion in done:
                await completion
            else:
                raise UnavailableError("VAD worker exited")
        except EngineError as exc:
            reader.cancel()
            consumer.cancel()
            await asyncio.gather(reader, consumer, return_exceptions=True)
            if self.active:
                self.pending.add(self.active.item)
            for item in tuple(self.pending):
                await self.failed(item, "vad_unavailable", str(exc))
            raise
        finally:
            failure.cancel()
            reader.cancel()
            consumer.cancel()
            await asyncio.gather(reader, consumer, completion, failure, return_exceptions=True)
            await self.stack.aclose()

    async def read(self, requests):
        async for message in requests:
            event = {}
            try:
                event = codec.decode_client_event(message)
                kind = event["type"]
                if kind == "session.update":
                    updated = settings.update(self.settings, event.get("session"), self.models)
                    if self.position or self.epoch_seconds:
                        model = updated["audio"]["input"]["transcription"]["model"]
                        if model != self.inputs["transcription"]["model"]:
                            raise settings.ConfigurationError(settings.MODEL_FIELD)
                    if self.position and updated != self.settings:
                        raise settings.ConfigurationError("session.audio.input")
                    self.settings = updated
                    self.configured = True
                    await self.emit("session.updated", session=self.settings)
                elif not self.configured:
                    await self.error("session_not_configured", "Send session.update first", event.get("event_id"))
                elif kind == "input_audio_buffer.append":
                    await self.append(event.get("audio", b""))
                elif kind == "input_audio_buffer.commit":
                    await self.commit(event.get("event_id"))
                elif kind == "input_audio_buffer.clear":
                    if self.active:
                        await self.failed(self.active.item, "audio_buffer_cleared", "Uncommitted audio cleared")
                    await self.reset_buffer()
                    await self.emit("input_audio_buffer.cleared")
                else:
                    await self.error("unsupported_event", kind, event.get("event_id"))
            except (ValueError, KeyError, TypeError) as exc:
                await self.error(getattr(exc, "code", "invalid_request"), str(exc),
                                 event.get("event_id"), getattr(exc, "path", None))
        if self.position:
            await self.commit(None, implicit=True)
        await self.jobs.put(None)

    async def reset_buffer(self):
        await self.stack.aclose()
        self.feed = None
        self.epoch_seconds += self.position / self.rate
        self.position = self.base = 0
        self.pcm.clear()
        self.committed_through = 0
        self.active = None

    async def append(self, pcm):
        if not pcm or len(pcm) % 2:
            raise ValueError("Audio must contain complete PCM16 samples")
        if self.inputs["turn_detection"] is None:
            if len(self.pcm) + len(pcm) > MAX_MANUAL_BYTES:
                raise ValueError("Manual audio buffer is full; commit or clear before appending")
            self.pcm.extend(pcm)
            self.position += len(pcm) // 2
            return
        if self.feed is None:
            detector = self.models[self.inputs["transcription"]["model"]]
            self.feed = await self.stack.enter_async_context(self.vad.stream(detector))
        # 限制每次 IPC 的音频时长，大包和实时小包产生同样的边界。
        step = self.rate // 5
        for offset in range(0, len(pcm), step):
            chunk = pcm[offset:offset + step]
            self.pcm.extend(chunk)
            self.position += len(chunk) // 2
            await self.boundaries(await self.feed(chunk, self.rate))

    async def start_segment(self, sample):
        seg = Segment(identifier("item"), identifier("vturn"), identifier("pseg"), sample)
        self.active = seg
        await self.emit("input_audio_buffer.speech_started", item_id=seg.item, audio_start_ms=self.ms(sample))
        await self.emit("x_aha.vad.physical_speech_started", item_id=seg.item, vad_turn_id=seg.turn,
                        physical_segment_id=seg.physical, audio_start_ms=self.ms(sample))

    async def stop_segment(self, sample):
        seg = self.active
        times = dict(audio_start_ms=self.ms(seg.start), audio_end_ms=self.ms(sample))
        await self.emit("x_aha.vad.physical_speech_stopped", item_id=seg.item, vad_turn_id=seg.turn,
                        physical_segment_id=seg.physical, **times)
        await self.emit("x_aha.vad.turn_completed", item_id=seg.item, vad_turn_id=seg.turn,
                        physical_segment_ids=[seg.physical], **times)
        await self.emit("input_audio_buffer.speech_stopped", item_id=seg.item, audio_end_ms=self.ms(sample))
        begin = (seg.start - self.base) * 2
        end = (sample - self.base) * 2
        pcm = bytes(self.pcm[begin:end])
        await self.submit(seg.item, pcm)
        self.active = None
        self.committed_through = self.position

    async def boundaries(self, events):
        for start, end, watermark in events:
            if start >= 0:
                await self.start_segment(round(start * self.rate))
            confirmed = round(watermark * self.rate)
            stop = round(end * self.rate) if end >= 0 else confirmed
            while self.active and stop > self.active.start + MAX_SECONDS * self.rate:
                cut = self.active.start + MAX_SECONDS * self.rate
                await self.stop_segment(cut)
                await self.start_segment(cut)
            if end >= 0 and self.active:
                await self.stop_segment(stop)
            discard = confirmed if self.active is None else min(confirmed, self.active.start)
            if discard > self.base:
                del self.pcm[:(discard - self.base) * 2]
                self.base = discard

    async def commit(self, event_id, implicit=False):
        if self.position == 0:
            await self.error("input_audio_buffer_commit_empty", "Audio buffer is empty", event_id)
            return
        if self.feed:
            previous = self.previous
            await self.boundaries(await self.feed(b"", self.rate, True))
            if self.previous == previous and not implicit:
                if self.committed_through == self.position:
                    await self.error("input_audio_buffer_commit_empty", "Audio already committed", event_id)
                else:
                    await self.error("input_audio_buffer_commit_no_speech", "No speech detected", event_id)
        else:
            await self.submit(identifier("item"), bytes(self.pcm))
        await self.reset_buffer()

    async def submit(self, item, pcm):
        self.pending.add(item)
        await self.emit("input_audio_buffer.committed", item_id=item, previous_item_id=self.previous)
        content = dict(id=item, object="realtime.item", type="message", role="user", status="completed",
                       content=[{"type": "input_audio"}])
        await self.emit("conversation.item.added", item=content, previous_item_id=self.previous)
        await self.emit("conversation.item.done", item=content, previous_item_id=None)
        self.previous = item
        options = self.inputs["transcription"]
        await self.jobs.put(Job(item, pcm, self.rate, options.get("language") or "",
                                options.get("prompt") or self.config.context))

    async def failed(self, item, code, message):
        await self.emit(TRANSCRIPT + "failed", content_index=0, item_id=item,
                        error=dict(type="server_error", code=code, message=message))
        self.pending.discard(item)

    async def transcribe_jobs(self):
        while (job := await self.jobs.get()) is not None:
            if not self.capacity.acquire():
                await self.failed(job.item, "resource_exhausted", "ASR request capacity reached")
                continue
            try:
                try:
                    text = await asyncio.wait_for(self.recognize(job), self.config.request_timeout)
                finally:
                    self.capacity.release()
            except asyncio.TimeoutError:
                await self.failed(job.item, "deadline_exceeded", "ASR request deadline exceeded")
            except Exception as exc:
                logger.exception("ASR failed for item %s", job.item)
                await self.failed(job.item, "transcription_failed", str(exc))
            else:
                await self.emit(TRANSCRIPT + "completed", item_id=job.item, content_index=0, transcript=text,
                                usage=dict(type="duration", seconds=len(job.pcm) / (job.rate * 2)))
                self.pending.discard(job.item)

    async def recognize(self, job):
        parts = []
        size = MAX_SECONDS * job.rate * 2
        for offset in range(0, len(job.pcm), size):
            chunk = job.pcm[offset:offset + size]
            if not chunk.strip(b"\0"):
                continue
            final = None
            stream = self.pipeline.infer(audio_bytes=chunk, sample_rate=job.rate, language_code=job.language,
                                         interim_results=True, context=job.prompt)
            async with aclosing(stream):
                async for text, delta, done in stream:
                    if done:
                        final = text
                    elif delta:
                        await self.emit(TRANSCRIPT + "delta", item_id=job.item, content_index=0, delta=delta)
            if final is None:
                raise RuntimeError("ASR ended without a final transcript")
            parts.append(final)
        return "".join(parts)
