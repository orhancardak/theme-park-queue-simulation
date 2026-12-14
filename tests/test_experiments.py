"""Deney koşucusu testleri."""

import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p16_contract import METRIC_KEYS, SCENARIOS, replication_seeds
from p16_experiments import iter_seed_batches, write_replications


def fake_replication(params, seed, *, scenario):
    return seed, scenario


def fake_metrics(records):
    seed, scenario = records
    offset = seed + list(SCENARIOS).index(scenario) * len(METRIC_KEYS)
    return {key: offset + i for i, key in enumerate(METRIC_KEYS)}


class ExperimentTests(unittest.TestCase):
    def test_seed_batches_share_each_seed_across_all_scenarios(self):
        seeds = [17, 25]
        with (
            patch("p16_experiments.run_replication", side_effect=fake_replication) as run,
            patch("p16_experiments.compute_metrics", side_effect=fake_metrics) as compute,
        ):
            batches = list(iter_seed_batches(iter(seeds)))

        self.assertEqual([seed for seed, _ in batches], seeds)
        self.assertEqual(run.call_args_list, [
            call(params, seed, scenario=scenario)
            for seed in seeds
            for scenario, params in SCENARIOS.items()
        ])
        self.assertEqual(compute.call_args_list, [
            call((seed, scenario)) for seed in seeds for scenario in SCENARIOS
        ])
        for seed, batch in batches:
            self.assertEqual(list(batch), list(SCENARIOS))
            self.assertEqual(batch, {
                scenario: fake_metrics((seed, scenario)) for scenario in SCENARIOS
            })

    def test_write_replications_replaces_output_with_all_rows_and_columns(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "replications.csv"
            output.write_text("old results", encoding="utf-8")
            with (
                patch("p16_experiments.run_replication", side_effect=fake_replication),
                patch("p16_experiments.compute_metrics", side_effect=fake_metrics),
            ):
                write_replications(output, 2)

            with output.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ["seed", "scenario", *METRIC_KEYS])
                rows = list(reader)

        expected_rows = [
            {
                "seed": str(seed),
                "scenario": scenario,
                **{key: str(value) for key, value in fake_metrics((seed, scenario)).items()},
            }
            for seed in replication_seeds(2)
            for scenario in SCENARIOS
        ]
        self.assertEqual(rows, expected_rows)

    def test_failed_model_run_preserves_existing_output(self):
        initial = b"previous complete results\r\n"
        with TemporaryDirectory() as directory:
            output = Path(directory) / "replications.csv"
            output.write_bytes(initial)
            second_seed = replication_seeds(2)[1]

            def fail_on_second_seed(params, seed, *, scenario):
                if seed == second_seed:
                    raise RuntimeError("model run failed")
                return fake_replication(params, seed, scenario=scenario)

            with (
                patch("p16_experiments.run_replication", side_effect=fail_on_second_seed),
                patch("p16_experiments.compute_metrics", side_effect=fake_metrics),
                self.assertRaisesRegex(RuntimeError, "model run failed"),
            ):
                write_replications(output, 2)

            self.assertEqual(output.read_bytes(), initial)

    def test_write_replications_refuses_a_count_of_zero(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "replications.csv"
            with self.assertRaises(ValueError):
                write_replications(output, 0)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
