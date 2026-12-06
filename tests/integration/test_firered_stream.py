"""显式提供真实权重时对照 fireredvad be066d2 的分段结果。"""
import asyncio
import os
from pathlib import Path
import unittest
import wave

import numpy as np
import soxr

from qwen_asr.vad.config import VadKind
from qwen_asr.vad.engine import VadEngine


@unittest.skipUnless(os.environ.get("QWEN_ASR_TEST_VAD_MODEL"), "requires local FireRedVAD weights")
class FireRedStreamTest(unittest.IsolatedAsyncioTestCase):
    async def test_two_rates_and_interleaved_sessions(self):
        filename = Path("data-bin/2026-10-14/rita.wav")
        if not filename.is_file():
            self.skipTest("requires rita.wav reference recording")
        with wave.open(str(filename)) as waveform:
            self.assertEqual(waveform.getframerate(), 16000)
            original = np.frombuffer(waveform.readframes(waveform.getnframes()), "<i2")
        engine = VadEngine(os.environ["QWEN_ASR_TEST_VAD_MODEL"], os.getenv("QWEN_ASR_TEST_VAD_DEVICE", "cpu"))
        self.addAsyncCleanup(engine.aclose)
        await engine.start()

        async def recognize(rate, detector):
            signal = original if rate == 16000 else soxr.resample(original, 16000, rate)
            pcm = np.pad(signal, (rate // 5, rate // 2)).tobytes()
            events = []
            async with engine.stream(detector) as feed:
                for offset in range(0, len(pcm), 3142):
                    events.extend(await feed(pcm[offset:offset + 3142], rate))
                events.extend(await feed(b"", rate, True))
            watermarks = [t for _, _, t in events]
            self.assertEqual(watermarks, sorted(watermarks))
            self.assertAlmostEqual(watermarks[-1], len(pcm) / 2 / rate)
            return events

        self.assertEqual(engine.detectors, {VadKind.ENERGY, VadKind.FIRERED})
        energy_reference = await recognize(16000, VadKind.ENERGY)
        self.assertTrue(any(s >= 0 for s, _, _ in energy_reference))
        fire_16k, fire_24k, energy = await asyncio.gather(
            recognize(16000, VadKind.FIRERED),
            recognize(24000, VadKind.FIRERED),
            recognize(16000, VadKind.ENERGY),
        )
        self.assertEqual(energy, energy_reference)
        for events, first_end in ((fire_16k, 2.98), (fire_24k, 2.99)):
            self.assertEqual([s for s, _, _ in events if s >= 0], [.44, 3.24])
            self.assertEqual([e for _, e, _ in events if e >= 0], [first_end, 5.28])
