from io import BytesIO
from threading import Event
import unittest
import wave

import av

from qwen_asr.inferencers.recording import decode_recording, RecordingTooLong


def wav(samples, rate=16000, channels=1):
    data = BytesIO()
    with wave.open(data, "wb") as file:
        file.setparams((channels, 2, rate, 0, "NONE", ""))
        file.writeframes(samples)
    return data.getvalue()


class RecordingTest(unittest.TestCase):
    def test_pcm_is_exact_and_long_recordings_spool(self):
        samples = b"\x01\x04" * (16000 * 31)
        for source, options in ((samples, {"pcm_rate": 16000}), (wav(samples), {})):
            pcm, size = decode_recording(source, 31, Event(), **options)
            with pcm:
                self.assertEqual(size, len(samples))
                self.assertEqual(pcm.read(), samples)
            with self.assertRaises(RecordingTooLong):
                decode_recording(source, 30, Event(), **options)

    def test_stereo_resamples_to_mono(self):
        pcm, size = decode_recording(wav(bytes(48000 * 4), 48000, 2), 1, Event())
        with pcm:
            self.assertEqual(size, 32000)
            self.assertEqual(pcm.read(), bytes(size))

    def test_encoded_formats(self):
        for fmt, codec in (("mp3", "libmp3lame"), ("mp4", "aac"), ("flac", "flac"),
                           ("webm", "libopus"), ("ogg", "libopus")):
            with self.subTest(fmt=fmt):
                data = BytesIO()
                with av.open(data, "w", format=fmt) as container:
                    stream = container.add_stream(codec, rate=48000)
                    stream.layout = "mono"
                    frame = av.AudioFrame(format="s16", layout="mono", samples=48000)
                    frame.sample_rate = 48000
                    frame.pts = 0
                    frame.planes[0].update(bytes(96000))
                    container.mux(stream.encode(frame))
                    container.mux(stream.encode(None))
                pcm, size = decode_recording(data.getvalue(), 2, Event(), expected=fmt)
                with pcm:
                    self.assertAlmostEqual(size / 32000, 1, delta=.06)

    def test_invalid_truncated_and_cancelled(self):
        source = wav(bytes(32000))
        for data in (b"", b"broken", source[:-12], wav(b"")):
            with self.assertRaises(ValueError):
                decode_recording(data, 30, Event())
        with self.assertRaises(ValueError):
            decode_recording(source, 30, Event(), expected="mp3")
        stopped = Event()
        stopped.set()
        with self.assertRaises(InterruptedError):
            decode_recording(source, 30, stopped)
