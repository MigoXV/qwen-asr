"""有界解码录音。只从已上传的字节读取，归一化后的 PCM 可按需分块读取。"""

from io import BytesIO
from pathlib import Path
from tempfile import SpooledTemporaryFile
from threading import Event

import av

from .audio import MAX_AUDIO_SECONDS

RATE = 16000
BYTES_PER_SECOND = RATE * 2
SHORT_BYTES = MAX_AUDIO_SECONDS * BYTES_PER_SECOND
# FFmpeg 的 MOV 和 Matroska 解复用器各自具有多个别名。
CONTAINERS = {
    "wav": "wav", "mp3": "mp3", "ogg": "ogg", "flac": "flac",
    "mov": "mp4", "matroska": "webm",
}


class RecordingTooLong(ValueError):
    pass


def decode_recording(source: bytes | Path, max_seconds: int, stopped: Event, *,
                     expected: str | None = None, pcm_rate: int | None = None):
    """在预处理线程解码。短录音留在内存，长录音落入自动回收的临时文件。"""
    options = {"protocol_whitelist": "pipe", "format_whitelist": ",".join(CONTAINERS)}
    if pcm_rate is not None:
        if len(source) % 2:
            raise ValueError("Expected complete PCM16 samples")
        options.update(sample_rate=str(pcm_rate), ch_layout="mono", format_whitelist="s16le")
    result = SpooledTemporaryFile(max_size=SHORT_BYTES, mode="w+b")
    try:
        with (source.open("rb") if isinstance(source, Path) else BytesIO(source)) as data:
            # Non-seekable WAV writers use 0xffffffff for the unknown RIFF length.
            header = data.read(12)
            data.seek(0)
            unbounded_wav = header == b"RIFF\xff\xff\xff\xffWAVE"
            with av.open(data, format="s16le" if pcm_rate else None, container_options=options) as container:
                if not container.streams.audio:
                    raise ValueError("Recording has no audio track")
                name = container.format.name.split(",")[0]
                if pcm_rate is None and (name not in CONTAINERS or (expected and CONTAINERS[name] != expected)):
                    raise ValueError("Unexpected audio format")
                stream = container.streams.audio[0]
                stream.thread_count = 1
                resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)

                def write_frames(frame):
                    for converted in resampler.resample(frame):
                        if result.tell() + converted.samples * 2 > max_seconds * BYTES_PER_SECOND:
                            raise RecordingTooLong(f"Recording exceeds {max_seconds} seconds")
                        # 音频平面尾部可能有对齐填充。
                        result.write(memoryview(converted.planes[0])[:converted.samples * 2])

                for packet in container.demux(stream):
                    if stopped.is_set():
                        raise InterruptedError("Recording cancelled")
                    if packet.is_corrupt and not unbounded_wav:
                        raise ValueError("Corrupt audio packet")
                    for frame in packet.decode():
                        write_frames(frame)
                write_frames(None)
        size = result.tell()
        if not size:
            raise ValueError("Empty audio recording")
        result.seek(0)
        return result, size
    except av.FFmpegError as exc:
        result.close()
        raise ValueError("Invalid or unsupported audio recording") from exc
    except BaseException:
        result.close()
        raise
