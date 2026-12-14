"""p16_metrics -- Tek replikasyonun performans ölçütleri (21 gösterge)."""

from __future__ import annotations

from math import nan
from statistics import mean
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from p16_contract import Records


def time_integrals(records: Records, end_time: float) -> dict[str, float]:
    """Durum değişkenlerinin [0, end_time] üzerindeki zaman integrali: ∫Q_R, ∫Q_P, ∫N_B, ∫B dt."""
    # Her olay satırı, bir sonraki olaya kadar geçerli olan durumu tutar (basamak fonksiyonu).
    # Aralık genişliği × değer toplamı = integral; end_time'dan sonrası kesilir.
    state = records.state_log
    times = list(state["t"])
    widths = [
        min(float(right), end_time) - min(float(left), end_time)
        for left, right in zip(times, times[1:] + [end_time])
    ]
    return {
        column: sum((float(value) * width for value, width in zip(state[column], widths)), 0.0)
        for column in ("Q_R", "Q_P", "N_B", "S")
    }


def compute_metrics(records: Records) -> dict[str, float | int]:
    """Tamamlanmış bir replikasyonun 21 göstergesini hesaplar.

    Kuyrukta bekleme  d = board_time − arrival_time (terk edenlerde terk anı − geliş)
    Sistemde süre     w = depart_time − arrival_time
    Zaman ortalaması  L_q = ∫Q(t)dt / 600,  utilization = ∫B(t)dt / 600
    """
    visitors = records.visitors
    waits = {"regular_served": [], "regular_abandoned": [], "priority": []}
    system_times = {group: [] for group in waits}
    throughput_by_close = 0
    throughput_after_close = 0
    close_time = records.close_time

    # Her ziyaretçiyi grubuna ayır: priority, binen regular, terk eden regular.
    for kind, status, arrival, board, departure in zip(
        visitors["vtype"], visitors["status"], visitors["arrival_time"],
        visitors["board_time"], visitors["depart_time"],
    ):
        served = status == "served"
        if kind == "P":
            group = "priority"
        elif served:
            group = "regular_served"
        else:
            group = "regular_abandoned"
        # Kuyruk beklemesi: binenlerde biniş − geliş, terk edenlerde terk anı − geliş.
        waits[group].append(float(board if served else departure) - float(arrival))
        system_times[group].append(float(departure) - float(arrival))

        # Throughput: turu 600. dk'ya kadar ve sonra tamamlayanlar ayrı sayılır (A10).
        if served:
            if departure <= close_time:
                throughput_by_close += 1
            else:
                throughput_after_close += 1

    waits["regular_all"] = waits["regular_served"] + waits["regular_abandoned"]
    system_times["regular_all"] = system_times["regular_served"] + system_times["regular_abandoned"]
    system_times["all"] = system_times["regular_all"] + system_times["priority"]
    regular_count = len(waits["regular_all"])
    # Koltuk doluluğu kapanış sonrası dahil bütün kalkışlar üzerinden (A7).
    departures = records.departures
    occupied = int(sum(departures["n_regular"]) + sum(departures["n_priority"]))
    available = int(sum(departures["capacity"]))
    # Zaman ortalamaları 0–600 dk penceresinde (A6).
    integrals = time_integrals(records, close_time)

    return {
        **{f"wait_{group}": mean(values) if values else nan for group, values in waits.items()},
        "abandonment_rate_pct": 100 * len(waits["regular_abandoned"]) / regular_count if regular_count else 0.0,
        **{f"tis_{group}": mean(values) if values else nan for group, values in system_times.items()},
        "avg_occupied_seats": occupied / len(departures["capacity"]) if available else nan,
        "load_factor_pct": 100 * occupied / available if available else nan,
        "lq_regular": integrals["Q_R"] / close_time,
        "lq_priority": integrals["Q_P"] / close_time,
        "l_system": (integrals["Q_R"] + integrals["Q_P"] + integrals["N_B"]) / close_time,
        "throughput_by_close": throughput_by_close,
        "throughput_after_close": throughput_after_close,
        "throughput_total": throughput_by_close + throughput_after_close,
        "throughput_total_R": len(waits["regular_served"]),
        "throughput_total_P": len(waits["priority"]),
        "utilization_pct": 100 * integrals["S"] / close_time,
    }
