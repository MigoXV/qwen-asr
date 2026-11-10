from __future__ import annotations

import asyncio
import sys
import unittest
from unittest.mock import patch

from scripts import benchmark_asr

with patch.dict(sys.modules, {"benchmark_asr": benchmark_asr}):
    from scripts import benchmark_ascend310p as benchmark


class AggregateThroughputTest(unittest.IsolatedAsyncioTestCase):
    def test_errors_do_not_add_audio_but_keep_the_common_makespan(self):
        rows = [{"audio_duration_s": 30, "latency_s": 2, "rtf": 2 / 30, "error": None},
                {"audio_duration_s": 10, "latency_s": 3, "rtf": 0.3, "error": None},
                {"audio_duration_s": 30, "latency_s": 9, "error": "timeout"}]
        result = benchmark.metrics(rows, 10)
        self.assertEqual(result["throughput_x"], 4)
        self.assertEqual(result["qps"], 0.2)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["requests"], 3)

    async def test_two_targets_share_one_window_and_receive_balanced_requests(self):
        async def request(*args):
            await asyncio.sleep(0)
            return {"latency_s": 0.01, "first_packet_s": 0.005, "first_text_s": 0.005,
                    "transcript": "test", "final": True, "error": None}

        inputs = [{"pcm": b"test", "sample_rate": 16000, "duration_s": 10, "name": "audio"}]
        with patch.object(benchmark, "request", side_effect=request):
            result = await benchmark.run_round([object(), object()], inputs, 2, 0, 32, 5)
        first, second = (result["per_target"][str(i)] for i in (0, 1))
        self.assertEqual(first["elapsed_s"], result["elapsed_s"])
        self.assertEqual(second["elapsed_s"], result["elapsed_s"])
        self.assertLessEqual(abs(first["success"] - second["success"]), 1)
        self.assertAlmostEqual(first["throughput_x"] + second["throughput_x"], result["throughput_x"])
