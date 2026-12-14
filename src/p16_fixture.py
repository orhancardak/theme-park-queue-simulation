"""
p16_fixture -- Elle hesaplanmış küçük örnek (sentetik kayıt)
================================================================

Amaç: metrik hesabını SimPy modelinden bağımsız olarak doğrulamak. Değerler
kâğıt üzerinde hesaplanmıştır; compute_metrics çıktısı FIXTURE_EXPECTED ile
karşılaştırılır (Ek B testleri).

Küçük parametreler: C = 4 koltuk, K = 2 priority quota, park 9 dk açık.
(Gerçek değerler: C = 20, K = 8, 600 dk -- burada elle izlenebilsin diye küçültüldü.)

Zaman çizelgesi (dk)                                   Q_R Q_P N_B S
  0.0  init                                              0   0   0  0
  1.0  R#0 gelir                                         1   0   0  0
  1.0  ride 0 kalkar: R#0 biner (A2: araç dolmayı beklemez)  0   0   1  1
  2.0  P#1 gelir                                         0   1   1  1
  2.5  R#2 gelir (sabır 1.5)                              1   1   1  1
  3.0  R#3 gelir (sabır 10)                               2   1   1  1
  3.5  P#4 gelir                                         2   2   1  1
  4.0  R#2 terk eder (2.5 + 1.5)                          1   2   1  1
  4.5  P#5 gelir                                         1   3   1  1
  5.0  ride 0 biter                                      1   3   0  0
  5.0  ride 1 kalkar: Q_P=3, Q_R=1 -> A1: P=min(3,2)=2 (#1,#4),
       R=min(1, 4-2)=1 (#3); 1 koltuk BOŞ gider, P#5 bekler  0   1   3  1
  6.0  R#6 gelir (sabır 2)                                1   1   3  1
  8.0  R#6 terk eder                                     0   1   3  1
  9.0  park kapanır (yeni geliş yok)                     0   1   3  1
 10.0  ride 1 biter                                      0   1   0  0
 10.0  ride 2 kalkar: P#5 biner                          0   0   1  1
 14.0  ride 2 biter -> sistem boş, simülasyon sonu        0   0   0  0

Bu örnek bilinçli olarak şunları içerir: A1 sert quota yüzünden boş koltuk
(ride 1), A2 tek kişiyle kalkış (ride 0, ride 2), renege (R#2, R#6),
kapanış sonrası hizmet (A5) ve kapanış sonrası throughput (A10).
"""
from __future__ import annotations

from p16_contract import (
    ABANDONED, EV_ABANDON, EV_ARRIVAL_P, EV_ARRIVAL_R, EV_CLOSE, EV_INIT,
    EV_RIDE_END, EV_RIDE_START, PRIORITY, REGULAR, SERVED, Params, Records,
    build_records,
)

FIXTURE_PARAMS = Params(quota=2, capacity=4, close_time=9.0)

NA = None
_VISITORS = [
    # id, tür, geliş, sabır, binme, ayrılış, durum, ride
    (0, REGULAR, 1.0, 20.0, 1.0, 5.0, SERVED, 0),
    (1, PRIORITY, 2.0, NA, 5.0, 10.0, SERVED, 1),
    (2, REGULAR, 2.5, 1.5, NA, 4.0, ABANDONED, NA),
    (3, REGULAR, 3.0, 10.0, 5.0, 10.0, SERVED, 1),
    (4, PRIORITY, 3.5, NA, 5.0, 10.0, SERVED, 1),
    (5, PRIORITY, 4.5, NA, 10.0, 14.0, SERVED, 2),
    (6, REGULAR, 6.0, 2.0, NA, 8.0, ABANDONED, NA),
]
_DEPARTURES = [
    # ride, başlangıç, bitiş, n_P, n_R
    (0, 1.0, 5.0, 0, 1),
    (1, 5.0, 10.0, 2, 1),
    (2, 10.0, 14.0, 1, 0),
]
_STATE = [
    # t, olay, ref, Q_R, Q_P, N_B, S
    (0.0, EV_INIT, NA, 0, 0, 0, 0),
    (1.0, EV_ARRIVAL_R, 0, 1, 0, 0, 0),
    (1.0, EV_RIDE_START, 0, 0, 0, 1, 1),
    (2.0, EV_ARRIVAL_P, 1, 0, 1, 1, 1),
    (2.5, EV_ARRIVAL_R, 2, 1, 1, 1, 1),
    (3.0, EV_ARRIVAL_R, 3, 2, 1, 1, 1),
    (3.5, EV_ARRIVAL_P, 4, 2, 2, 1, 1),
    (4.0, EV_ABANDON, 2, 1, 2, 1, 1),
    (4.5, EV_ARRIVAL_P, 5, 1, 3, 1, 1),
    (5.0, EV_RIDE_END, 0, 1, 3, 0, 0),
    (5.0, EV_RIDE_START, 1, 0, 1, 3, 1),
    (6.0, EV_ARRIVAL_R, 6, 1, 1, 3, 1),
    (8.0, EV_ABANDON, 6, 0, 1, 3, 1),
    (9.0, EV_CLOSE, NA, 0, 1, 3, 1),
    (10.0, EV_RIDE_END, 1, 0, 1, 0, 0),
    (10.0, EV_RIDE_START, 2, 0, 0, 1, 1),
    (14.0, EV_RIDE_END, 2, 0, 0, 0, 0),
]


def fixture_records() -> Records:
    """Yukarıdaki zaman çizelgesinin Records hali (model kurallarına uygun)."""
    p = FIXTURE_PARAMS
    vis = [
        dict(visitor_id=i, vtype=vt, arrival_time=a, patience=pat, board_time=b,
             depart_time=dep, status=st, ride_id=r)
        for i, vt, a, pat, b, dep, st, r in _VISITORS
    ]
    deps = [
        dict(ride_id=r, start_time=s, end_time=e, n_priority=npr, n_regular=nr,
             capacity=p.capacity, quota=p.quota)
        for r, s, e, npr, nr in _DEPARTURES
    ]
    st = [dict(t=t, event=e, ref_id=ref, Q_R=qr, Q_P=qp, N_B=nb, S=s)
          for t, e, ref, qr, qp, nb, s in _STATE]
    return build_records(vis, deps, st, params=p, seed=None, scenario="fixture")


# ---------------------------------------------------------------------------
# Elle hesaplanmış beklenen değerler (pencere = [0, close_time] = [0, 9])
# ---------------------------------------------------------------------------
# Bekleme (kuyruk gecikmesi):
#   R served : #0 -> 0.0, #3 -> 2.0                      ortalama 1.0
#   R aband. : #2 -> 1.5, #6 -> 2.0                      ortalama 1.75
#   R all    : (0 + 2 + 1.5 + 2) / 4                     = 1.375
#   P        : #1 -> 3.0, #4 -> 1.5, #5 -> 5.5           ortalama 10/3
# Sistemde geçen süre:
#   R served : 4.0, 7.0 -> 5.5    R aband.: 1.5, 2.0 -> 1.75
#   R all    : 14.5 / 4 = 3.625   P: 8.0, 6.5, 9.5 -> 8.0
#   herkes   : (14.5 + 24) / 7 = 5.5
# İntegraller 0-9:  ∫Q_R = 0.5+2+1+2 = 5.5   ∫Q_P = 1.5+2+1.5+4 = 9.0
#                   ∫N_B = 4 + 12 = 16       ∫S = 4 + 4 = 8
# Tam çalışma (0-14, Little testi): ∫Q_R = 5.5 = Σ R gecikme; ∫Q_P = 10.0 = Σ P gecikme
FIXTURE_EXPECTED = {
    "wait_regular_served": 1.0,
    "wait_regular_abandoned": 1.75,
    "wait_regular_all": 1.375,
    "wait_priority": 10.0 / 3.0,
    "abandonment_rate_pct": 50.0,
    "tis_regular_served": 5.5,
    "tis_regular_abandoned": 1.75,
    "tis_regular_all": 3.625,
    "tis_priority": 8.0,
    "tis_all": 5.5,
    "avg_occupied_seats": 5.0 / 3.0,
    "load_factor_pct": 100.0 * 5.0 / 12.0,
    "lq_regular": 5.5 / 9.0,
    "lq_priority": 1.0,
    "l_system": 30.5 / 9.0,
    "throughput_by_close": 1,
    "throughput_after_close": 4,
    "throughput_total": 5,
    "throughput_total_R": 2,
    "throughput_total_P": 3,
    "utilization_pct": 100.0 * 8.0 / 9.0,
}

# Little özdeşliği için tam çalışma integralleri ve gecikme toplamları
FIXTURE_LITTLE = {
    "int_Q_R_full": 5.5, "sum_delay_R": 5.5,
    "int_Q_P_full": 10.0, "sum_delay_P": 10.0,
    "end_time": 14.0,
}
