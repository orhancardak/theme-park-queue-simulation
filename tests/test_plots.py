"""B(t)/Q(t) grafiklerinin elle hesaplanan örnekle testi."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from p16_fixture import fixture_records
from p16_plots import plot_replication


class PlotTests(unittest.TestCase):
    def setUp(self):
        self.rec = fixture_records()
        self.original = self.rec.state_log.copy(deep=True)
        self.fig, self.axes = plot_replication(self.rec)

    def tearDown(self):
        plt.close(self.fig)

    def test_same_time_events(self):
        line = self.axes[0].lines[0]
        states = dict(zip(line.get_xdata(), line.get_ydata()))
        self.assertEqual(len(states), len(line.get_xdata()))
        self.assertEqual(states[5], 1)
        self.assertEqual(states[10], 1)
        self.assertEqual(states[14], 0)

    def test_queue_values(self):
        for ax, col in zip(self.axes[1:], ('Q_R', 'Q_P')):
            line = ax.lines[0]
            expected = self.original.groupby('t', sort=False)[col].last()
            self.assertEqual(list(line.get_xdata()), list(expected.index))
            self.assertEqual(list(line.get_ydata()), list(expected.values))
            self.assertEqual(line.get_drawstyle(), 'steps-post')

    def test_window_and_closing(self):
        for ax in self.axes:
            self.assertEqual(ax.get_xlim(), (0, 14))
            self.assertEqual(list(ax.lines[1].get_xdata()), [9, 9])

    def test_no_mutation(self):
        self.assertTrue(self.rec.state_log.equals(self.original))


if __name__ == '__main__':
    unittest.main()
