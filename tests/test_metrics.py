"""compute_metrics'in elle hesaplanan örnekle karşılaştırılması."""

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p16_contract import METRIC_KEYS, Params, build_records
from p16_fixture import FIXTURE_EXPECTED, FIXTURE_LITTLE, fixture_records
from p16_metrics import compute_metrics, time_integrals


class MetricsTests(unittest.TestCase):
    def test_fixture_matches_all_contract_metrics(self):
        actual = compute_metrics(fixture_records())
        self.assertEqual(actual.keys(), METRIC_KEYS.keys())
        self.assertEqual(actual.keys(), FIXTURE_EXPECTED.keys())
        for key, expected in FIXTURE_EXPECTED.items():
            with self.subTest(metric=key):
                self.assertAlmostEqual(actual[key], expected)

    def test_full_run_integrals_match_fixture_waiting_times(self):
        records = fixture_records()
        integrals = time_integrals(records, records.end_time)
        self.assertAlmostEqual(integrals["Q_R"], FIXTURE_LITTLE["sum_delay_R"])
        self.assertAlmostEqual(integrals["Q_P"], FIXTURE_LITTLE["sum_delay_P"])

    def test_empty_replication(self):
        params = Params(close_time=9.0)
        empty_state = dict(ref_id=None, Q_R=0, Q_P=0, N_B=0, S=0)
        events = [dict(t=0.0, event="init", **empty_state),
                  dict(t=params.close_time, event="close", **empty_state)]
        actual = compute_metrics(build_records([], [], events, params=params))
        self.assertEqual(actual["throughput_total"], 0)
        self.assertEqual(actual["utilization_pct"], 0.0)
        self.assertEqual(actual["abandonment_rate_pct"], 0.0)
        self.assertTrue(math.isnan(actual["wait_regular_abandoned"]))
        self.assertTrue(math.isnan(actual["tis_regular_abandoned"]))


if __name__ == "__main__":
    unittest.main()
