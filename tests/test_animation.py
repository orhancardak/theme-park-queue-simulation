"""Animasyonun kayıtlarla tutarlılık testleri."""
from dataclasses import replace
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch
import numpy as np
import unittest
import os
import re
from unittest.mock import patch
from p16_contract import Params, replication_seeds
from p16_model import run_replication
from p16_metrics import compute_metrics
from p16_animation import build_dashboard, get_dashboard_state, BLUE, ORANGE, SEAT_SIZE, create_animation


class TestAnimation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        params = Params()
        demand = replace(params, demand_scale=1.2)
        seed = replication_seeds(1)[0]
        cls.scenarios = (run_replication(params, seed=seed), params,
                         run_replication(demand, seed=seed), demand)

    def test_states_and_final_metrics(self):
        scenarios = self.scenarios
        for records in (scenarios[0], scenarios[2]):
            states = records.state_log.drop_duplicates(subset="t", keep="last")
            for row in states.itertuples():
                r, p, b, s, a = get_dashboard_state(records, row.t)
                assert (len(r), len(p), len(b), int(len(b)>0)) == (row.Q_R, row.Q_P, row.N_B, row.S)
            r, p, b, s, a = get_dashboard_state(records, records.meta["end_time"])
            assert len(r) == len(p) == len(b) == 0
            assert len(s) == compute_metrics(records)["throughput_total"]
            assert len(a) == (records.visitors["status"] == "abandoned").sum()
            assert len(s) + len(a) == len(records.visitors)


    def test_seats(self):
        scenarios = self.scenarios
        rec, params, demand, demand_params = scenarios
        fig, update, axes = build_dashboard(*scenarios)
        end = max(rec.meta["end_time"], demand.meta["end_time"])
        full = os.getenv("FULL") == "1"
        times = np.unique(np.concatenate([
            np.linspace(0, 30, 161 if full else 9), np.linspace(30, 590, 39 if full else 7),
            np.linspace(590, 600, 41 if full else 5), np.linspace(600, end, 81 if full else 9),
            [rec.meta["end_time"], demand.meta["end_time"]]
        ]))
        try:
            for t in times:
                update(t)
                for ax, records, config in zip(axes, (rec, demand), (params, demand_params)):
                    _, _, b, _, _ = get_dashboard_state(records, t)
                    seats = [p for p in ax.patches if isinstance(p, FancyBboxPatch)
                             and np.isclose(p.get_width(), SEAT_SIZE)]
                    assert len(seats) == config.capacity
                    assert sum(p.get_facecolor() == to_rgba(BLUE) for p in seats) == (b["vtype"] == "R").sum()
                    assert sum(p.get_facecolor() == to_rgba(ORANGE) for p in seats) == (b["vtype"] == "P").sum()
        finally:
            plt.close(fig)


    def test_params_mismatch(self):
        rec, params, demand, demand_params = self.scenarios
        with self.assertRaisesRegex(ValueError, "Params must match"):
            build_dashboard(rec, replace(params, capacity=30), demand, demand_params)

    def test_notebook_html(self):
        anim = create_animation(*self.scenarios)
        with patch("matplotlib.animation._log.warning") as warning:
            html = anim.to_jshtml()
        warning.assert_not_called()
        # 1600 × 960 kare, 61 kare ≈ 13 MB; dosya şişmesin diye üst sınır 16 MB
        self.assertLess(len(html.encode("utf-8")), 16_000_000)
        self.assertEqual(len(re.findall(r'frames\[\d+\]\s*=\s*"data:image/', html)), 61)


if __name__ == "__main__":
    unittest.main(verbosity=2)
