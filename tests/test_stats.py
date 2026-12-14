"""İstatistik fonksiyonlarının testleri."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p16_stats import (
    confidence_interval,
    factor_effect,
    paired_confidence_interval,
    required_replications,
    run_to_precision,
)


class StatisticsTests(unittest.TestCase):
    def test_confidence_interval_uses_sample_standard_deviation_and_student_t(self):
        interval = confidence_interval([1, 2, 3, 4, 5, math.nan])
        expected_half_width = 2.776445105 * math.sqrt(2.5 / 5)

        self.assertEqual((interval.n_valid, interval.n_total), (5, 6))
        self.assertAlmostEqual(interval.mean, 3.0)
        self.assertAlmostEqual(interval.half_width, expected_half_width)
        self.assertAlmostEqual(interval.lower, 3.0 - expected_half_width)
        self.assertAlmostEqual(interval.upper, 3.0 + expected_half_width)

    def test_interval_is_undefined_with_one_valid_observation(self):
        interval = confidence_interval([math.nan, 3.0])

        self.assertEqual((interval.n_valid, interval.n_total), (1, 2))
        self.assertEqual(interval.mean, 3.0)
        self.assertTrue(math.isnan(interval.lower))
        self.assertTrue(math.isnan(interval.upper))
        self.assertTrue(math.isnan(interval.half_width))

    def test_required_replications_rounds_up_and_respects_pilot_size(self):
        pilot = [1, 2, 3, 4, 5]
        # The t-based estimate before rounding is about 19.27 for beta=1.
        self.assertEqual(required_replications(pilot, beta=1.0), 20)
        self.assertEqual(required_replications(pilot, beta=10.0), 5)

    def test_paired_interval_only_uses_shared_valid_positions(self):
        baseline = [5, 10, math.nan, 40]
        scenario = [6, math.nan, 30, 45]
        interval = paired_confidence_interval(baseline, scenario)

        self.assertEqual((interval.n_valid, interval.n_total), (2, 4))
        self.assertAlmostEqual(interval.mean, 3.0)
        self.assertAlmostEqual(interval.half_width, 12.706204736 * 2)
        with self.assertRaises(ValueError):
            paired_confidence_interval(baseline, scenario[:-1])

    def test_factor_effect_preserves_percentage_point_change_for_zero_baseline(self):
        effect = factor_effect([0, 0, 0], [2, 3, 4], percentage_points=True)

        self.assertEqual(effect.baseline_mean, 0)
        self.assertEqual(effect.scenario_mean, 3)
        self.assertEqual(effect.absolute, 3)
        self.assertTrue(math.isnan(effect.relative_pct))
        self.assertEqual(effect.percentage_point_difference, 3)
        self.assertEqual(effect.paired_ci.mean, 3)
        self.assertIs(effect.significant, True)

    def test_sequential_precision_keeps_the_same_replications_for_each_scenario(self):
        # The pilot estimate is 5, but the next two observations widen the CI.
        # The half-width drops below 2 only after both scenarios have 7 observations.
        varying = [0, 1, 2, 5, 5, 1, 1, 500]
        replications = [
            {"baseline": {"wait": 0}, "variant": {"wait": value}}
            for value in varying
        ]

        result = run_to_precision(replications, targets={"wait": 2.0}, pilot_size=3)

        self.assertEqual(len(result["baseline"]), 7)
        self.assertEqual([row["wait"] for row in result["variant"]], varying[:7])
        with self.assertRaises(RuntimeError):
            run_to_precision(replications[:6], targets={"wait": 2.0}, pilot_size=3)


if __name__ == "__main__":
    unittest.main()
