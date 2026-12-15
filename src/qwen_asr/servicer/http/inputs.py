"""把三种 OpenAI 请求解析为单段录音及转写参数。"""

import base64
from dataclasses import dataclass
import json

from aiohttp import BodyPartReader

from qwen_asr.inferencers.language import resolve_language_code
from ..model_catalog import DEFAULT_MODEL
from .errors import RequestError

FILE_LIMIT = 256 * 1024**2
INLINE_LIMIT = 50 * 1024**2
FIELD_LIMIT = 64 * 1024
FORM_FIELDS = {"model", "file", "prompt", "language", "stream", "response_format", "chunking_strategy"}
MEDIA_TYPES = {
    "audio/wav": "wav", "audio/x-wav": "wav", "audio/mpeg": "mp3", "audio/mp3": "mp3",
    "audio/mp4": "mp4", "audio/m4a": "mp4", "audio/flac": "flac",
    "audio/ogg": "ogg", "audio/webm": "webm", "audio/pcm": "pcm",
}


@dataclass(frozen=True)
class Transcription:
    model: str
    stream: bool
    context: str
    language: str = ""
    response_format: str = "json"
    expected: str | None = None
    pcm_rate: int | None = None


def _fields(obj, allowed, path):
    if not isinstance(obj, dict):
        raise RequestError("Expected an object", path)
    for name in obj:
        if name not in allowed:
            raise RequestError("Unsupported field", f"{path}.{name}" if path else name)


def _model(obj):
    model = obj.get("model")
    if not isinstance(model, str) or not model:
        raise RequestError("Expected a model name", "model")
    if model != DEFAULT_MODEL:
        raise RequestError("Transcription model unavailable", "model", status=404, code="model_not_found")
    return model


async def read_form(request, pool, upload):
    if request.content_type != "multipart/form-data":
        raise RequestError("Expected multipart/form-data")
    values = {}
    reader = await request.multipart()
    async for part in reader:
        if not isinstance(part, BodyPartReader) or part.name not in FORM_FIELDS:
            raise RequestError("Unsupported multipart field", getattr(part, "name", None))
        name = part.name
        if name in values:
            raise RequestError("Duplicate field", name)
        if (part.headers.get("Content-Transfer-Encoding", "binary") not in ("binary", "8bit")
                or part.headers.get("Content-Encoding", "identity") != "identity"):
            raise RequestError("Expected unencoded multipart data", name)
        size = 0
        content = bytearray()
        while chunk := await part.read_chunk(256 * 1024):
            size += len(chunk)
            if size > (FILE_LIMIT if name == "file" else FIELD_LIMIT):
                raise RequestError("Multipart field too large", name, status=413, code="request_too_large")
            if name == "file":
                await pool.run(upload.write, chunk)
            else:
                content.extend(chunk)
        if name == "file" and not size:
            raise RequestError("Empty recording", name)
        values[name] = content.decode("utf-8")
    model = _model(values)
    if "file" not in values:
        raise RequestError("Missing recording", "file")
    language = values.get("language", "")
    if language and not resolve_language_code(language):
        raise RequestError("Unsupported language", "language")
    stream = values.get("stream", "false").lower()
    if stream not in ("true", "false"):
        raise RequestError("Expected true or false", "stream")
    fmt = values.get("response_format", "json")
    if fmt not in ("json", "text") or (fmt == "text" and stream == "true"):
        raise RequestError("Use json for streaming, json or text otherwise", "response_format")
    if values.get("chunking_strategy", "auto") != "auto":
        raise RequestError("Only automatic chunking is supported", "chunking_strategy")
    await pool.run(upload.flush)
    return Transcription(model, stream == "true", values.get("prompt", ""), language, fmt)


def _audio(part, path, chat):
    rate = None
    if chat:
        _fields(part, {"type", "input_audio"}, path)
        obj = part.get("input_audio")
        _fields(obj, {"data", "format"}, path + ".input_audio")
        data, fmt = obj.get("data"), obj.get("format")
        if fmt == "m4a":
            fmt = "mp4"
        if fmt not in ("wav", "mp3", "mp4", "ogg", "webm", "flac"):
            raise RequestError("Unsupported audio format", path + ".input_audio.format")
    else:
        _fields(part, {"type", "audio_url", "format"}, path)
        url = part.get("audio_url")
        if not isinstance(url, str) or not url.startswith("data:"):
            raise RequestError("Expected an inline audio data URL", path + ".audio_url")
        media, sep, data = url[5:].partition(";base64,")
        fmt = MEDIA_TYPES.get(media)
        if not sep or not fmt:
            raise RequestError("Invalid audio data URL", path + ".audio_url")
        if "format" in part or fmt == "pcm":
            config = part.get("format")
            _fields(config, {"type", "sample_rate"} if fmt == "pcm" else {"type"}, path + ".format")
            if config.get("type") != media:
                raise RequestError("Audio format does not match data URL", path + ".format.type")
            if fmt == "pcm":
                rate = config.get("sample_rate")
                if type(rate) is not int or not 8000 <= rate <= 48000:
                    raise RequestError("Expected 8000–48000 Hz", path + ".format.sample_rate")
    if not isinstance(data, str) or not data:
        raise RequestError("Missing audio data", path)
    if len(data) > INLINE_LIMIT:
        raise RequestError("Inline audio too large", path, status=413, code="audio_too_large")
    try:
        return base64.b64decode(data, validate=True), fmt, rate
    except ValueError as exc:
        raise RequestError("Invalid base64 audio", path) from exc


def read_json(body, chat):
    obj = json.loads(body)
    key, text_type = ("messages", "text") if chat else ("input", "input_text")
    allowed = {"model", "stream", "store", key}
    allowed.update({"modalities", "n"} if chat else {"instructions"})
    _fields(obj, allowed, "")
    model = _model(obj)
    if obj.get("store", False) is not False:
        raise RequestError("Response storage is unavailable", "store")
    stream = obj.get("stream", False)
    if not isinstance(stream, bool):
        raise RequestError("Expected a boolean", "stream")
    if "modalities" in obj and obj["modalities"] != ["text"]:
        raise RequestError("Only text output is supported", "modalities")
    if "n" in obj and (type(obj["n"]) is not int or obj["n"] != 1):
        raise RequestError("Only n=1 is supported", "n")

    texts = []

    def add_text(value, path):
        if not isinstance(value, str):
            raise RequestError("Expected text", path)
        if value.strip():
            texts.append(value.strip())

    if "instructions" in obj:
        add_text(obj["instructions"], "instructions")
    messages = obj.get(key)
    if not isinstance(messages, list) or not messages:
        raise RequestError("Expected a list of input messages", key)
    recording = None
    for i, message in enumerate(messages):
        path = f"{key}[{i}]"
        _fields(message, {"role", "content"} if chat else {"type", "role", "content"}, path)
        role = message.get("role")
        if message.get("type", "message") != "message" or role not in ("user", "system", "developer"):
            raise RequestError("Expected a user, system or developer message", path)
        content = message.get("content")
        if isinstance(content, str):
            add_text(content, path + ".content")
            continue
        if not isinstance(content, list):
            raise RequestError("Expected message content", path + ".content")
        for j, part in enumerate(content):
            field = f"{path}.content[{j}]"
            if not isinstance(part, dict):
                raise RequestError("Expected a content part", field)
            if part.get("type") == text_type:
                _fields(part, {"type", "text"}, field)
                add_text(part.get("text"), field + ".text")
            elif part.get("type") == "input_audio" and role == "user":
                if recording is not None:
                    raise RequestError("Expected exactly one audio input", field)
                recording = _audio(part, field, chat)
            else:
                raise RequestError("Unsupported content part", field)
    if recording is None:
        raise RequestError("Expected one user audio input", key)
    context = "\n".join(texts)
    if len(context.encode()) > FIELD_LIMIT:
        raise RequestError("Transcription context too large", key, status=413)
    data, fmt, rate = recording
    return Transcription(model, stream, context, expected=fmt, pcm_rate=rate), data
