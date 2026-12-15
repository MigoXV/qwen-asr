from copy import deepcopy

from ..model_catalog import DEFAULT_MODEL

MODEL_FIELD = "session.audio.input.transcription.model"
PROMPT_FIELD = "session.audio.input.transcription.prompt"


class ConfigurationError(ValueError):
    code = "invalid_request"

    def __init__(self, path, message=None):
        self.path = path
        super().__init__(message or f"Unsupported or invalid value for {path}")


class ModelNotFound(ConfigurationError):
    code = "model_not_found"

    def __init__(self, model):
        super().__init__(MODEL_FIELD, f"Transcription model unavailable: {model!r}")


def fields(value, allowed, path):
    if not isinstance(value, dict):
        raise ConfigurationError(path)
    for key in value.keys() - set(allowed):
        raise ConfigurationError(f"{path}.{key}")
    return value


def defaults(identifier):
    return {"id": identifier, "type": "transcription", "object": "realtime.transcription_session",
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000},
                                "turn_detection": {"type": "server_vad"},
                                "transcription": {"model": DEFAULT_MODEL}}}}


def update(current, patch):
    fields(patch, ("type", "audio"), "session")
    if patch.get("type", "transcription") != "transcription":
        raise ConfigurationError("session.type")
    audio = fields(patch.get("audio", {}), ("input",), "session.audio")
    inputs = fields(audio.get("input", {}), ("format", "turn_detection", "transcription", "noise_reduction"),
                    "session.audio.input")
    updated = deepcopy(current)
    target = updated["audio"]["input"]
    if "format" in inputs:
        fmt = fields(inputs["format"], ("type", "rate"), "session.audio.input.format")
        fmt = target["format"] | fmt
        if fmt["type"] != "audio/pcm" or not isinstance(fmt["rate"], int) or fmt["rate"] not in (16000, 24000):
            raise ConfigurationError("session.audio.input.format")
        target["format"] = fmt
    if "turn_detection" in inputs:
        detection = inputs["turn_detection"]
        if detection is not None:
            fields(detection, ("type", "create_response"), "session.audio.input.turn_detection")
            if detection.get("create_response", False) is not False:
                raise ConfigurationError("session.audio.input.turn_detection.create_response")
            if detection.get("type") != "server_vad":
                raise ConfigurationError("session.audio.input.turn_detection.type")
        target["turn_detection"] = detection
    if "noise_reduction" in inputs:
        if inputs["noise_reduction"] is not None:
            raise ConfigurationError("session.audio.input.noise_reduction")
        target["noise_reduction"] = None
    if "transcription" in inputs:
        transcription = fields(inputs["transcription"], ("model", "language", "prompt"),
                               "session.audio.input.transcription")
        model = transcription.get("model", target["transcription"]["model"])
        for key in ("language", "prompt"):
            if transcription.get(key) is not None and not isinstance(transcription[key], str):
                raise ConfigurationError(f"session.audio.input.transcription.{key}")
        if model != DEFAULT_MODEL:
            raise ModelNotFound(model)
        target["transcription"].update(transcription)
    return updated
