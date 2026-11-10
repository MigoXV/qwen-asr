"""所有后端共享的单声道 PCM16/WAV 解码与长度约束。"""

from io import BytesIO
import wave

import numpy as np

MAX_AUDIO_SECONDS = 30
MAX_AUDIO_BYTES = 4 * 1024 * 1024


def decode_audio(audio_bytes: bytes, sample_rate: int) -> np.ndarray:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if not audio_bytes or len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Audio must be nonempty and at most 4 MiB")
    if audio_bytes.startswith(b"RIFF"):
        try:
            with wave.open(BytesIO(audio_bytes), "rb") as source:
                if source.getnchannels() != 1 or source.getsampwidth() != 2:
                    raise ValueError("WAV must be mono PCM16")
                if source.getframerate() != sample_rate:
                    raise ValueError("WAV sample rate does not match the request")
                if source.getnframes() > sample_rate * MAX_AUDIO_SECONDS:
                    raise ValueError("Audio must be at most 30 seconds")
                expected = source.getnframes() * 2
                audio_bytes = source.readframes(source.getnframes())
                if len(audio_bytes) != expected:
                    raise ValueError("Truncated WAV data")
        except (wave.Error, EOFError) as exc:
            raise ValueError("Invalid PCM16 WAV") from exc
    if len(audio_bytes) % 2 or not 0 < len(audio_bytes) // 2 <= sample_rate * MAX_AUDIO_SECONDS:
        raise ValueError("Audio must contain complete PCM16 samples and be at most 30 seconds")
    return np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32) / 32768.0
