"""
SimPy modeli testleri.

Çalıştırma:  python tests/test_model.py        (yalnızca unittest; pytest gerekmez)
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p16_contract import (  # noqa: E402
    ABANDONED, SCENARIOS, SERVED, Params, build_records, replication_seeds, validate_records,
)
from p16_model import Streams, run_replication  # noqa: E402
from p16_trace import reference_run, trace_table  # noqa: E402

SEEDS = replication_seeds(5)


class FixedStreams:
    """Elle hesaplanabilir senaryolar için sabit değerli akış (Streams arayüzü)."""

    def __init__(self, ia_r, ia_p, patience, cycle):
        self.ia_r, self.ia_p, self.pat, self.cyc = ia_r, ia_p, patience, cycle

    def interarrival(self, vtype):
        return self.ia_r if vtype == "R" else self.ia_p

    def patience(self):
        return self.pat

    def cycle(self):
        return self.cyc


def frames_equal(a, b, ignore=()):
    for x, y in ((a.visitors, b.visitors), (a.departures, b.departures), (a.state_log, b.state_log)):
        x, y = x.drop(columns=[c for c in ignore if c in x]), y.drop(columns=[c for c in ignore if c in y])
        pd.testing.assert_frame_equal(x.reset_index(drop=True), y.reset_index(drop=True),
                                      check_exact=False, rtol=0, atol=1e-9)


# ---------------------------------------------------------------- bütünlük
class IntegrityTests(unittest.TestCase):
    def test_all_scenarios_satisfy_contract(self):
        """6 senaryo × 5 seed: validate_records (A1, kapasite, FCFS, tek sonuç, A2-A5)."""
        for name, p in SCENARIOS.items():
            for sd in SEEDS:
                with self.subTest(scenario=name, seed=sd):
                    r = run_replication(p, sd, name, validate=False)
                    self.assertEqual(validate_records(r, strict=False), [])

    def test_explicit_invariants(self):
        r = run_replication(SCENARIOS["Baseline"], SEEDS[0])
        v, d = r.visitors, r.departures
        self.assertEqual(len(v), int((v.status == SERVED).sum() + (v.status == ABANDONED).sum()))
        self.assertTrue(v[v.status == ABANDONED].ride_id.isna().all())         # terk eden binmez
        self.assertTrue((d.n_priority <= d.quota).all())                       # P ≤ K
        self.assertTrue((d.n_priority + d.n_regular <= d.capacity).all())      # toplam ≤ C
        self.assertTrue((d.n_priority + d.n_regular >= 1).all())               # A2: boş kalkış yok
        self.assertTrue((v.arrival_time < r.close_time).all())                  # kapanıştan sonra geliş yok
        self.assertGreaterEqual(r.end_time, r.close_time)                      # A5: kuyruk temizlenir
        self.assertTrue(((d.end_time - d.start_time).between(4, 7)).all())     # Tri(4,5,7)


# ---------------------------------------------------------------- elle hesaplanan senaryo
class HandComputedTests(unittest.TestCase):
    """C=4, K=2, yalnızca regular (her 1.5 dk), sabır 3.5 dk, cycle 5 dk, park 12 dk.

    R0 1.5 -> ride0 (1.5-6.5) | R1 3.0, R2 4.5, R3 6.0 -> ride1 6.5 (R1'in sabrı TAM 6.5'te
    dolar: A3 gereği biner) | R4 7.5 -> 11.0'da terk | R5 9.0, R6 10.5 -> ride2 11.5-16.5
    """

    def setUp(self):
        p = Params(quota=2, capacity=4, close_time=12.0)
        self.r = run_replication(p, None, streams=FixedStreams(1.5, 1000.0, 3.5, 5.0))

    def test_visitors(self):
        v = self.r.visitors.set_index("visitor_id")
        self.assertEqual(list(v.arrival_time), [1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5])
        self.assertEqual(list(v.status), ["served"] * 4 + ["abandoned"] + ["served"] * 2)
        self.assertEqual(v.loc[1, "board_time"], 6.5)       # A3: sabır sınırında binme
        self.assertEqual(v.loc[4, "depart_time"], 11.0)
        self.assertEqual(list(v.ride_id.fillna(-1)), [0, 1, 1, 1, -1, 2, 2])

    def test_departures(self):
        d = self.r.departures
        self.assertEqual(list(zip(d.start_time, d.end_time, d.n_priority, d.n_regular)),
                         [(1.5, 6.5, 0, 1), (6.5, 11.5, 0, 3), (11.5, 16.5, 0, 2)])

    def test_state_log_event_order(self):
        s = self.r.state_log
        got = list(zip(s.t, s.event, s.Q_R, s.N_B, s.S))
        exp = [(0.0, "init", 0, 0, 0), (1.5, "arrival_R", 1, 0, 0), (1.5, "ride_start", 0, 1, 1),
               (3.0, "arrival_R", 1, 1, 1), (4.5, "arrival_R", 2, 1, 1), (6.0, "arrival_R", 3, 1, 1),
               (6.5, "ride_end", 3, 0, 0), (6.5, "ride_start", 0, 3, 1),
               (7.5, "arrival_R", 1, 3, 1), (9.0, "arrival_R", 2, 3, 1), (10.5, "arrival_R", 3, 3, 1),
               (11.0, "abandon", 2, 3, 1), (11.5, "ride_end", 2, 0, 0), (11.5, "ride_start", 0, 2, 1),
               (12.0, "close", 0, 2, 1), (16.5, "ride_end", 0, 0, 0)]
        self.assertEqual(got, exp)
        self.assertEqual(self.r.end_time, 16.5)


# ---------------------------------------------------------------- RNG / CRN / overflow
class RandomnessTests(unittest.TestCase):
    def test_same_seed_same_result(self):
        frames_equal(run_replication(SCENARIOS["Baseline"], 42), run_replication(SCENARIOS["Baseline"], 42))

    def test_different_seed_different_result(self):
        a, b = run_replication(SCENARIOS["Baseline"], 42), run_replication(SCENARIOS["Baseline"], 43)
        self.assertFalse(a.visitors.arrival_time.equals(b.visitors.arrival_time))

    def test_crn_arrivals_identical_across_quota_and_capacity(self):
        base = run_replication(SCENARIOS["Baseline"], SEEDS[0])
        for name in ("Q4", "Q12", "C30"):
            r = run_replication(SCENARIOS[name], SEEDS[0])
            np.testing.assert_array_equal(r.visitors.arrival_time, base.visitors.arrival_time)
            np.testing.assert_array_equal(r.visitors.patience.fillna(-1), base.visitors.patience.fillna(-1))

    def test_crn_demand_scaling_by_inverse_transform(self):
        """Talep ölçeği aynı U dizisini kullanır: geliş zamanları tam olarak taban/ölçek."""
        base = run_replication(SCENARIOS["Baseline"], SEEDS[0])
        for name in ("D0.8", "D1.2"):
            sc = SCENARIOS[name].demand_scale
            r = run_replication(SCENARIOS[name], SEEDS[0])
            for vt in "RP":
                exp = base.visitors.loc[base.visitors.vtype == vt, "arrival_time"].to_numpy() / sc
                got = r.visitors.loc[r.visitors.vtype == vt, "arrival_time"].to_numpy()
                n = min(len(exp[exp < 600]), len(got))
                np.testing.assert_allclose(got[:n], exp[:n], rtol=1e-12, atol=1e-9)

    def test_distribution_means(self):
        st = Streams(SCENARIOS["Baseline"], 1)
        n = 100_000
        self.assertAlmostEqual(np.mean([st.cycle() for _ in range(n)]), 16 / 3, delta=0.01)
        self.assertAlmostEqual(np.mean([st.interarrival("R") for _ in range(n)]), 1 / 3, delta=0.005)
        self.assertAlmostEqual(np.mean([st.interarrival("P") for _ in range(n)]), 1.5, delta=0.02)
        self.assertAlmostEqual(np.mean([st.patience() for _ in range(n)]), 30, delta=0.4)
        c = [st.cycle() for _ in range(n)]
        self.assertTrue(4 <= min(c) and max(c) <= 7)

    def test_overflow_variant(self):
        """overflow=True: sözleşmeye uygun ve priority kalabalıkken K aşılabilir."""
        over = 0
        for sd in SEEDS:
            r = run_replication(SCENARIOS["Q4"].with_(overflow=True), sd)
            over += int((r.departures.n_priority > r.departures.quota).sum())
        self.assertGreater(over, 0)


# ---------------------------------------------------------------- aynı zamanlı olay önceliği
class SeqStreams:
    """Sırayla verilen değerleri döndüren akış (çakışan olay testleri için)."""

    def __init__(self, ia_r, ia_p, patience, cycle):
        self.r, self.p_, self.pat, self.cyc = iter(ia_r), iter(ia_p), iter(patience), iter(cycle)

    def interarrival(self, vtype):
        return next(self.r) if vtype == "R" else next(self.p_)

    def patience(self):
        return next(self.pat)

    def cycle(self):
        return next(self.cyc)


class SameTimePriorityTests(unittest.TestCase):
    """Ride Completion -> Ride Start -> Abandonment -> Arrival."""

    def test_ride_end_and_start_before_arrival(self):
        """B'nin senaryosu (PR #7): R 1. ve 6. dk, P 2. dk, cycle 5, sabır 100, kapanış 9.
        6. dakikada önce tur biter ve ikinci tura YALNIZCA bekleyen priority biner;
        6. dakikada gelen regular bir sonraki turu bekler."""
        r = run_replication(Params(close_time=9.0), None,
                            streams=SeqStreams([1.0, 5.0, 100.0], [2.0, 100.0], [100.0] * 5, [5.0] * 5))
        s = r.state_log
        got = list(zip(s.t, s.event, s.Q_R, s.Q_P, s.N_B, s.S))
        exp = [(0.0, "init", 0, 0, 0, 0),
               (1.0, "arrival_R", 1, 0, 0, 0), (1.0, "ride_start", 0, 0, 1, 1),
               (2.0, "arrival_P", 0, 1, 1, 1),
               (6.0, "ride_end", 0, 1, 0, 0), (6.0, "ride_start", 0, 0, 1, 1), (6.0, "arrival_R", 1, 0, 1, 1),
               (9.0, "close", 1, 0, 1, 1),
               (11.0, "ride_end", 1, 0, 0, 0), (11.0, "ride_start", 0, 0, 1, 1),
               (16.0, "ride_end", 0, 0, 0, 0)]
        self.assertEqual(got, exp)
        d = r.departures
        self.assertEqual(list(zip(d.n_priority, d.n_regular)), [(0, 1), (1, 0), (0, 1)])

    def test_abandonment_before_arrival(self):
        """R1'in sabrı 5. dakikada dolar ve R2 aynı anda gelir: önce terk, sonra geliş."""
        p = Params(close_time=9.0, cycle_max=10.0)       # tek uzun tur: 1-11
        r = run_replication(p, None,
                            streams=SeqStreams([1.0, 1.0, 3.0, 100.0], [1000.0], [3.0] * 5, [10.0] * 5))
        s = r.state_log
        got = list(zip(s.t, s.event, s.ref_id.astype("float"), s.Q_R))
        exp = [(0.0, "init", float("nan"), 0), (1.0, "arrival_R", 0.0, 1), (1.0, "ride_start", 0.0, 0),
               (2.0, "arrival_R", 1.0, 1), (5.0, "abandon", 1.0, 0), (5.0, "arrival_R", 2.0, 1),
               (8.0, "abandon", 2.0, 0), (9.0, "close", float("nan"), 0), (11.0, "ride_end", 0.0, 0)]
        self.assertEqual(len(got), len(exp))
        for g, e in zip(got, exp):
            self.assertEqual((g[0], g[1], g[3]), (e[0], e[1], e[3]))
            self.assertTrue(g[2] == e[2] or (np.isnan(g[2]) and np.isnan(e[2])))

    def test_quota_zero_is_rejected(self):
        with self.assertRaises(ValueError):
            Params(quota=0)


# ---------------------------------------------------------------- bağımsız uygulama
class ReferenceImplementationTests(unittest.TestCase):
    def test_simpy_model_equals_event_graph_reference(self):
        """SimPy modeli, Event Graph'ın SimPy'sız heap uygulamasıyla birebir aynı kaydı üretir."""
        for name, p in list(SCENARIOS.items()) + [("overflow", SCENARIOS["Q4"].with_(overflow=True))]:
            for sd in SEEDS[:3]:
                with self.subTest(scenario=name, seed=sd):
                    frames_equal(run_replication(p, sd), reference_run(p, sd))




class LatticeStreams(Streams):
    """Gerçek akışları ızgaraya yuvarlar -> çok sayıda TAM çakışma (aynı zamanlı olay) üretir."""

    def interarrival(self, vtype):
        return max(0.5, round(super().interarrival(vtype) * 2) / 2)      # 0.5 dk ızgara

    def patience(self):
        return float(max(1, round(super().patience())))                  # 1 dk ızgara

    def cycle(self):
        return float(round(super().cycle()))                             # 4, 5, 6 veya 7


class TieStressTests(unittest.TestCase):
    def test_simpy_equals_reference_under_many_exact_ties(self):
        """Izgaraya yuvarlanmış sürelerle binlerce eşzamanlı olay: SimPy, A3 önceliğini
        açıkça kodlayan bağımsız referansla olay sırası dahil birebir aynı kalmalı."""
        n_ties = 0
        for name in ("Baseline", "Q4", "D1.2"):
            p = SCENARIOS[name]
            for sd in SEEDS[:3]:
                with self.subTest(scenario=name, seed=sd):
                    a = run_replication(p, sd, streams=LatticeStreams(p, sd))
                    b = reference_run(p, sd, streams=LatticeStreams(p, sd))
                    frames_equal(a, b)
                    n_ties += int(a.state_log.t.duplicated().sum())
        self.assertGreater(n_ties, 1000)      # test gerçekten çakışma içeriyor


# ---------------------------------------------------------------- uç durumlar
class EdgeCaseTests(unittest.TestCase):
    def test_no_priority_makes_quota_irrelevant(self):
        """Priority geliş yokken quota etkisiz: Q4/Baseline/Q12 kayıtları birebir aynı (CRN)."""
        base = SCENARIOS["Baseline"].with_(mean_ia_priority=1e9)
        ref = run_replication(base, SEEDS[0])
        self.assertEqual(int((ref.visitors.vtype == "P").sum()), 0)
        for k in (4, 12):
            frames_equal(run_replication(base.with_(quota=k), SEEDS[0]), ref, ignore=("quota",))

    def test_huge_patience_gives_no_abandonment(self):
        r = run_replication(SCENARIOS["Baseline"].with_(mean_patience=1e9), SEEDS[0])
        self.assertEqual(int((r.visitors.status == ABANDONED).sum()), 0)

    def test_tiny_patience_mostly_abandons(self):
        r = run_replication(SCENARIOS["Baseline"].with_(mean_patience=0.01), SEEDS[0])
        reg = r.visitors[r.visitors.vtype == "R"]
        self.assertGreater((reg.status == ABANDONED).mean(), 0.9)


# ---------------------------------------------------------------- iz kontrolü
def _same_time_abandon_records(r1_boards: bool):
    """B'nin PR #9 örneği: C = K = 1, ilk tur 1-6. R1 2'de gelir ve sabrı TAM 6'da dolar,
    R2 3'te gelir. 6'da sıra ride_end -> ride_start -> abandon.
    r1_boards=True : doğru kayıt (A3: R1 biner, R2 sonraki turu bekler).
    r1_boards=False: kasıtlı hatalı kayıt (R2, kuyrukta hâlâ önde olan R1'in önüne geçer)."""
    p = Params(capacity=1, quota=1, close_time=9.0)
    z = lambda t, e, ref, qr, nb, s: dict(t=t, event=e, ref_id=ref, Q_R=qr, Q_P=0, N_B=nb, S=s)
    V = [dict(visitor_id=0, vtype="R", arrival_time=1.0, patience=50.0, board_time=1.0, depart_time=6.0,
              status="served", ride_id=0)]
    D = [dict(ride_id=0, start_time=1.0, end_time=6.0, n_priority=0, n_regular=1, capacity=1, quota=1),
         dict(ride_id=1, start_time=6.0, end_time=11.0, n_priority=0, n_regular=1, capacity=1, quota=1)]
    S = [z(0, "init", None, 0, 0, 0), z(1, "arrival_R", 0, 1, 0, 0), z(1, "ride_start", 0, 0, 1, 1),
         z(2, "arrival_R", 1, 1, 1, 1), z(3, "arrival_R", 2, 2, 1, 1), z(6, "ride_end", 0, 2, 0, 0),
         z(6, "ride_start", 1, 1, 1, 1)]
    if r1_boards:
        V += [dict(visitor_id=1, vtype="R", arrival_time=2.0, patience=4.0, board_time=6.0, depart_time=11.0,
                   status="served", ride_id=1),
              dict(visitor_id=2, vtype="R", arrival_time=3.0, patience=50.0, board_time=11.0, depart_time=16.0,
                   status="served", ride_id=2)]
        D += [dict(ride_id=2, start_time=11.0, end_time=16.0, n_priority=0, n_regular=1, capacity=1, quota=1)]
        S += [z(9, "close", None, 1, 1, 1), z(11, "ride_end", 1, 1, 0, 0), z(11, "ride_start", 2, 0, 1, 1),
              z(16, "ride_end", 2, 0, 0, 0)]
    else:
        V += [dict(visitor_id=1, vtype="R", arrival_time=2.0, patience=4.0, board_time=None, depart_time=6.0,
                   status="abandoned", ride_id=None),
              dict(visitor_id=2, vtype="R", arrival_time=3.0, patience=50.0, board_time=6.0, depart_time=11.0,
                   status="served", ride_id=1)]
        S += [z(6, "abandon", 1, 0, 1, 1), z(9, "close", None, 0, 1, 1), z(11, "ride_end", 1, 0, 0, 0)]
    return build_records(V, D, S, params=p)


class TraceTests(unittest.TestCase):
    def test_fcfs_uses_event_order_for_same_time_abandonment(self):
        """Regresyon (PR #9, B): kalkış ile aynı anda terk eden ziyaretçi kalkış anında hâlâ
        kuyruktadır; atlanırsa hem trace_table hem validate_records FCFS ihlali bildirmeli."""
        bad = _same_time_abandon_records(r1_boards=False)
        t = trace_table(bad, n_rides=2)
        self.assertEqual(list(t["FCFS"]), [True, False])
        self.assertEqual((t.loc[1, "Q_R önce"]), 2)                        # R1 ve R2 bekliyor
        errs = validate_records(bad, strict=False)
        self.assertTrue(any("FCFS ihlali" in e and "ride 1" in e for e in errs), errs)

        good = _same_time_abandon_records(r1_boards=True)
        self.assertEqual(validate_records(good, strict=False), [])
        self.assertTrue(trace_table(good, n_rides=3)["FCFS"].all())

    def test_trace_checks_hold_under_exact_ties(self):
        """C'nin PR #9 önerisi: eşzamanlı geliş/terk/kalkış içeren koşularda BÜTÜN turlar
        için trace_table kontrolleri (FCFS, A1, P ≤ K, toplam ≤ C, terk eden binmez) doğru kalmalı."""
        for name in ("Baseline", "Q4", "D1.2"):
            p = SCENARIOS[name]
            for sd in SEEDS[:2]:
                with self.subTest(scenario=name, seed=sd):
                    r = run_replication(p, sd, streams=LatticeStreams(p, sd))
                    s = r.state_log
                    same_t = s[s.t.duplicated(keep=False)]
                    self.assertTrue(same_t.event.isin(["arrival_R", "arrival_P"]).any()
                                    and same_t.event.isin(["abandon"]).any())   # gerçekten çakışma var
                    t = trace_table(r, n_rides=len(r.departures))
                    self.assertEqual(len(t), len(r.departures))
                    for col in ("P ≤ K", "toplam ≤ C", "A1 uyumlu", "FCFS", "terk eden binmedi"):
                        self.assertTrue(t[col].all(), col)

    def test_first_six_rides_trace(self):
        t = trace_table(run_replication(SCENARIOS["Baseline"], SEEDS[0]), 6)
        self.assertEqual(len(t), 6)
        for col in ("P ≤ K", "toplam ≤ C", "A1 uyumlu", "FCFS", "terk eden binmedi"):
            self.assertTrue(t[col].all(), col)


if __name__ == "__main__":
    unittest.main(verbosity=2)
