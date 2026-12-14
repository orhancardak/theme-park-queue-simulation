"""
p16_trace.py -- İz (trace) kontrolü ve bağımsız referans uygulama 
======================================================================

1) trace_table(records, n_rides): ilk kalkışların elle izlenebilir tablosu
   (ilk 5-6 turun elle iz kontrolü; Ek B).

2) reference_run(params, seed): Event Graph'ın SimPy KULLANMADAN, doğrudan olay
   listesiyle (heap) yazılmış bağımsız uygulaması. Aynı rastgele akışları (Streams)
   kullandığı için SimPy modeliyle BİREBİR aynı kayıtları üretmelidir. Bu, modelin
   Event Graph'a uyduğunun en güçlü kanıtıdır (Ek B).
   Aynı zamanlı olay önceliği A3'teki gibidir:
       Ride Completion (0) -> Ride Start (1) -> Abandonment (2) -> Arrival (3)
"""
from __future__ import annotations

import heapq
from collections import deque
from typing import Optional

import numpy as np
import pandas as pd

from p16_contract import (
    ABANDONED, EV_ABANDON, EV_ARRIVAL_P, EV_ARRIVAL_R, EV_CLOSE, EV_INIT,
    EV_RIDE_END, EV_RIDE_START, PRIORITY, REGULAR, SERVED, Params, Records,
    allocate_seats, build_records, replay_queues,
)


# ---------------------------------------------------------------------------
# 1) İz tablosu
# ---------------------------------------------------------------------------
def trace_table(rec: Records, n_rides: int = 6) -> pd.DataFrame:
    """İlk n_rides kalkış için kalkış anındaki kuyruklar, A1'e göre beklenen ve
    gerçekleşen binişler ve kontrol sütunları.

    Kalkıştan hemen önce kimin beklediği state_log OLAY SIRASIYLA oynatılarak
    bulunur (replay_queues); aynı anda olan kalkış ve terk doğru sırayla ele alınır.
    """
    p, v = rec.params, rec.visitors
    snapshots, fcfs_ok, _ = replay_queues(rec)
    rows = []
    for _, dep in rec.departures.head(n_rides).iterrows():
        rid = int(dep["ride_id"])
        q_p, q_r = snapshots[rid]
        exp_p, exp_r = allocate_seats(len(q_p), len(q_r), p.capacity, p.quota, overflow=p.overflow)
        riders = v[v["ride_id"] == rid]
        rows.append({
            "ride": rid,
            "kalkış (dk)": round(float(dep["start_time"]), 3),
            "varış (dk)": round(float(dep["end_time"]), 3),
            "Q_P önce": len(q_p), "Q_R önce": len(q_r),
            "beklenen P/R (A1)": f"{exp_p}/{exp_r}",
            "binen P/R": f"{int(dep['n_priority'])}/{int(dep['n_regular'])}",
            "boş koltuk": int(dep["capacity"] - dep["n_priority"] - dep["n_regular"]),
            "P ≤ K": bool(dep["n_priority"] <= p.quota or p.overflow),
            "toplam ≤ C": bool(dep["n_priority"] + dep["n_regular"] <= p.capacity),
            "A1 uyumlu": (int(dep["n_priority"]), int(dep["n_regular"])) == (exp_p, exp_r),
            "FCFS": bool(fcfs_ok[rid]),
            "terk eden binmedi": bool((riders["status"] == SERVED).all()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2) Bağımsız referans uygulama (SimPy'sız Event Graph)
# ---------------------------------------------------------------------------
_RIDE_END, _RIDE_START, _ABANDON, _ARRIVAL, _CLOSE = 0, 1, 2, 3, 4


def reference_run(params: Params, seed: Optional[int], streams=None) -> Records:
    from p16_model import Streams  # aynı rastgele akışlar
    p = params
    rs = streams if streams is not None else Streams(p, seed)
    fel, seq = [], 0                                  # future event list

    def schedule(t, prio, kind, data=None):
        nonlocal seq
        heapq.heappush(fel, (t, prio, seq, kind, data))
        seq += 1

    qR, qP, on_board = deque(), deque(), []
    S, vis, deps, log = 0, [], [], []
    rid = 0

    def write(t, ev, ref):
        log.append(dict(t=t, event=ev, ref_id=ref, Q_R=len(qR), Q_P=len(qP), N_B=len(on_board), S=S))

    write(0.0, EV_INIT, None)
    for vt in (REGULAR, PRIORITY):                    # Initialization -> Arrival {t + X < T}
        ia = rs.interarrival(vt)
        if ia < p.close_time:
            schedule(ia, _ARRIVAL, "arr", vt)
    schedule(p.close_time, _CLOSE, "close")           # Initialization -> Park Closing (T)
    start_pending = False

    while fel:
        t, _, _, kind, data = heapq.heappop(fel)
        if kind == "arr":
            ia = rs.interarrival(data)
            if t + ia < p.close_time:
                schedule(t + ia, _ARRIVAL, "arr", data)
            v = dict(visitor_id=len(vis), vtype=data, arrival_time=t, board_time=None,
                     depart_time=None, status="waiting", ride_id=None,
                     patience=rs.patience() if data == REGULAR else None)
            vis.append(v)
            (qR if data == REGULAR else qP).append(v)
            write(t, EV_ARRIVAL_R if data == REGULAR else EV_ARRIVAL_P, v["visitor_id"])
            if data == REGULAR:
                schedule(t + v["patience"], _ABANDON, "aband", v)
            if S == 0 and not start_pending:          # Arrival -> Ride Start {S = 0}, gecikme 0
                schedule(t, _RIDE_START, "start"); start_pending = True
        elif kind == "aband":
            if data["status"] == "waiting":           # yalnızca hâlâ bekliyorsa
                qR.remove(data); data.update(status=ABANDONED, depart_time=t)
                write(t, EV_ABANDON, data["visitor_id"])
        elif kind == "start":
            start_pending = False
            if S == 1 or not (qR or qP):
                continue
            n_p, n_r = allocate_seats(len(qP), len(qR), p.capacity, p.quota, overflow=p.overflow)
            if n_p + n_r == 0:
                continue
            on_board = [qP.popleft() for _ in range(n_p)] + [qR.popleft() for _ in range(n_r)]
            for v in on_board:
                v.update(status=SERVED, board_time=t, ride_id=rid)   # iptal: aband olayı etkisiz kalır
            S = 1
            end = t + rs.cycle()
            deps.append(dict(ride_id=rid, start_time=t, end_time=end, n_priority=n_p, n_regular=n_r,
                             capacity=p.capacity, quota=p.quota))
            write(t, EV_RIDE_START, rid)
            schedule(end, _RIDE_END, "end", rid)
            rid += 1
        elif kind == "end":
            for v in on_board:
                v["depart_time"] = t
            on_board, S = [], 0
            write(t, EV_RIDE_END, data)
            if qR or qP:                              # Ride Completion -> Ride Start, gecikme 0
                schedule(t, _RIDE_START, "start"); start_pending = True
        elif kind == "close":
            write(t, EV_CLOSE, None)

    return build_records(vis, deps, log, params=p, seed=seed, scenario="reference")
