import asyncio
import signal
import unittest

import numpy as np

from qwen_asr.vad.engine import VadEngine
from qwen_asr.vad.protocol import UnavailableError


class EnergyWorkerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = VadEngine()
        self.addAsyncCleanup(self.engine.aclose)
        await self.engine.start()

    async def test_partial_frames_hysteresis_and_isolation(self):
        loud = np.full(2300, 8000, dtype="<i2").tobytes()
        middle = np.full(3200, 360, dtype="<i2").tobytes()
        trailing = bytes(16000)
        async with self.engine.stream() as speech, self.engine.stream() as silence:
            await speech(bytes(9600), 16000)
            events = []
            for pcm in (loud[:202], loud[202:], middle, trailing):
                events.extend(await speech(pcm, 16000))
            quiet = await silence(bytes(32000), 16000, True)
            self.assertTrue(all(start < 0 and end < 0 for start, end, _ in quiet))
            self.assertAlmostEqual(next(s for s, _, _ in events if s >= 0), .1)
            self.assertTrue(.64 <= next(e for _, e, _ in events if e >= 0) < .67)

    async def test_tail_and_worker_death(self):
        async with self.engine.stream() as feed:
            await feed(np.full(2501, 10000, dtype="<i2").tobytes(), 24000)
            events = await feed(b"", 24000, True)
            self.assertAlmostEqual(events[-1][-1], 2501 / 24000)
            self.assertAlmostEqual(next(e for _, e, _ in events if e >= 0), 2501 / 24000)
        self.engine.process.terminate()
        with self.assertRaisesRegex(UnavailableError, f"exitcode={-signal.SIGTERM}"):
            await asyncio.wait_for(self.engine.wait_failure(), 3)

    async def test_bad_model_stops_before_ready_and_cleans_socket(self):
        from pathlib import Path
        engine = VadEngine("/missing-firered-model")
        directory = Path(engine.directory.name)
        try:
            with self.assertRaisesRegex(UnavailableError, "Missing VAD model file"):
                await engine.start()
        finally:
            await engine.aclose()
        self.assertFalse(directory.exists())
