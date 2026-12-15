import math
import unittest
from unittest.mock import AsyncMock

import numpy as np

from asr_logits_demo.distributions import DetailedComparison, distribution_metrics, summarize_steps
from asr_logits_demo.report import summarize_distributions


class DistributionMetricsTests(unittest.TestCase):
    def test_entropy_and_distances_cover_identical_and_disjoint_distributions(self):
        uniform = np.array([0.5, 0.5])
        equal = distribution_metrics(uniform, uniform)
        self.assertEqual(equal, {
            "entropy_baseline": 1.0, "entropy_contextual": 1.0, "delta_entropy": 0.0, "js": 0.0, "tv": 0.0,
        })
        opposite = distribution_metrics(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        self.assertEqual(opposite["js"], 1.0)
        self.assertEqual(opposite["tv"], 1.0)

    def test_summary_weights_positions_and_keeps_candidate_mass_per_recording(self):
        first = {**distribution_metrics(np.array([0.5, 0.5]), np.array([1.0, 0.0])), "information": [1, 0]}
        second = {**distribution_metrics(np.array([0.5, 0.5]), np.array([0.5, 0.5])), "information": [1, 1]}
        samples = [
            {"result": {"detail": {"summary": summarize_steps([first]), "sentences": {"top10_mass": [0.4, 0.6]}}}},
            {"result": {"detail": {"summary": summarize_steps([second] * 3), "sentences": {"top10_mass": [0.8, 0.6]}}}},
        ]
        result = summarize_distributions(samples)
        self.assertEqual(result["positions"], 4)
        self.assertEqual(result["information"], [4, 3])
        self.assertEqual(result["delta_entropy"], -0.25)
        self.assertAlmostEqual(result["mean_top10_mass"][0], 0.6)

    def test_token_union_scores_candidates_outside_the_other_top10(self):
        comparison = DetailedComparison.__new__(DetailedComparison)
        comparison.decode = lambda ids: ""
        comparison.token_label = lambda token, *_: str(token)
        tail = 0.2 / 4
        first = np.array([0.08] * 10 + [tail] * 4)
        second = first[::-1]
        pair = comparison.token_pair(np.log(first), np.log(second), [], 6)
        row = next(row for row in pair["rows"] if row["id"] == 0)
        self.assertEqual(row["top"], [True, False])
        self.assertAlmostEqual(row["p"][1], tail)
        self.assertAlmostEqual(pair["information"][0], -math.log2(first[6]))


class CandidateRankingTests(unittest.IsolatedAsyncioTestCase):
    async def test_candidate_rank_changes_preserve_shared_mass_and_tail(self):
        comparison = DetailedComparison.__new__(DetailedComparison)
        comparison.search = AsyncMock(side_effect=[
            {str(i) for i in range(12)}, {str(i) for i in range(2, 14)},
        ])
        comparison.encode = lambda text: [int(text)]

        async def score(condition, ids):
            return math.log((14 - ids[0] if condition == 0 else ids[0] + 1) / 128)

        comparison.sequence_logprob = score
        result = await comparison.candidates(lambda *_: None)
        for index in range(2):
            self.assertEqual(sum(row["ranks"][index] is not None for row in result["rows"]), 10)
            self.assertAlmostEqual(result["union_mass"][index] + result["other_mass"][index], 1)
        row = next(row for row in result["rows"] if row["text"] == "0")
        self.assertEqual(row["ranks"], [1, None])
        self.assertAlmostEqual(row["p"][1], 1 / 128)
