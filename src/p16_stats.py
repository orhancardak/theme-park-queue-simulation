"""p16_stats -- Student-t güven aralıkları, gerekli replikasyon sayısı n*, eşleştirilmiş CI ve faktör etkisi."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import ceil, isfinite, nan, sqrt
from statistics import mean, stdev

from scipy.stats import t

# Hata payı hedefleri β (güven aralığı yarı genişliği, %95 güven). Gerekçe Bölüm 5.1.
PRECISION_TARGETS = {
    "wait_regular_served": 1.0,
    "wait_regular_all": 1.0,
    "wait_priority": 0.25,
    "abandonment_rate_pct": 1.0,
}


@dataclass(frozen=True)
class ConfidenceInterval:
    n_valid: int
    n_total: int
    mean: float
    lower: float
    upper: float
    half_width: float


@dataclass(frozen=True)
class FactorEffect:
    baseline_mean: float
    scenario_mean: float
    absolute: float
    relative_pct: float
    percentage_point_difference: float
    paired_ci: ConfidenceInterval
    significant: bool | None


def confidence_interval(values: Iterable[float], confidence: float = 0.95) -> ConfidenceInterval:
    """x̄ ± t(1−α/2, n−1)·s/√n ; tanımsız (NaN) gözlemler dışlanır (A11)."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    observations = list(values)
    valid = [float(value) for value in observations if isfinite(value)]
    n = len(valid)
    average = mean(valid) if valid else nan
    if n < 2:
        return ConfidenceInterval(n, len(observations), average, nan, nan, nan)

    # t(1−α/2, n−1) kritik değeri; yarı genişlik h = t · s / √n
    critical_value = float(t.isf((1 - confidence) / 2, n - 1))
    half_width = critical_value * stdev(valid) / sqrt(n)
    return ConfidenceInterval(n, len(observations), average,
                              average - half_width, average + half_width, half_width)


def required_replications(pilot: Iterable[float], beta: float, confidence: float = 0.95) -> int:
    """n* = max(n0, ⌈(t·s0/β)²⌉) -- pilot standart sapmasından gereken replikasyon sayısı."""
    if not isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    interval = confidence_interval(pilot, confidence)
    if interval.n_valid < 2:
        raise ValueError("the pilot needs at least two defined observations")

    # Pilot yarı genişliği × √n0 = t · s0
    estimate = ceil((interval.half_width * sqrt(interval.n_valid) / beta) ** 2)
    return max(interval.n_total, estimate)


def paired_confidence_interval(
    baseline: Iterable[float], scenario: Iterable[float], confidence: float = 0.95,
) -> ConfidenceInterval:
    """Her ortak seed için (senaryo − Baseline) farklarının güven aralığı (CRN)."""
    # CRN: aynı seed'in iki senaryodaki sonuçları eşleştirilir, farkların CI'ı alınır.
    differences = [float(new) - float(base) for base, new in zip(baseline, scenario, strict=True)]
    return confidence_interval(differences, confidence)


def factor_effect(
    baseline: Iterable[float], scenario: Iterable[float], *,
    percentage_points: bool = False, confidence: float = 0.95,
) -> FactorEffect:
    """Mutlak / göreli etki ve eşleştirilmiş CI; CI sıfırı içermiyorsa anlamlı."""
    baseline = list(baseline)
    scenario = list(scenario)
    paired_ci = paired_confidence_interval(baseline, scenario, confidence)
    baseline_mean = confidence_interval(baseline, confidence).mean
    scenario_mean = confidence_interval(scenario, confidence).mean
    absolute = scenario_mean - baseline_mean
    relative_pct = 100 * absolute / baseline_mean if baseline_mean != 0 else nan
    # Eşleştirilmiş CI sıfırı içermiyorsa fark istatistiksel olarak anlamlıdır.
    significant = None if paired_ci.n_valid < 2 else paired_ci.lower > 0 or paired_ci.upper < 0
    return FactorEffect(baseline_mean, scenario_mean, absolute, relative_pct,
                        absolute if percentage_points else nan, paired_ci, significant)


def run_to_precision(
    replications: Iterable[Mapping[str, Mapping[str, float]]],
    targets: Mapping[str, float] = PRECISION_TARGETS,
    *, pilot_size: int = 20, confidence: float = 0.95,
) -> dict[str, list[dict[str, float]]]:
    """Ortak seed'lerle replikasyon ekler; bütün hedef aralıklar β'yı sağlayınca durur.

    Pilot (n0) sonunda en büyük n* ortak alt sınır olur; o sayıdan itibaren gözlenen
    yarı genişlikler kontrol edilir.
    """
    if pilot_size < 2 or not targets:
        raise ValueError("at least two pilot replications and one precision target are required")

    results: dict[str, list[dict[str, float]]] = {}
    minimum = pilot_size
    for count, batch in enumerate(replications, start=1):
        if count == 1:
            if not batch:
                raise ValueError("a replication must include at least one scenario")
            results = {scenario: [] for scenario in batch}
        if batch.keys() != results.keys():
            raise ValueError("each shared seed must include the same scenarios")
        for scenario, metrics in batch.items():
            results[scenario].append(dict(metrics))

        # Pilot tamamlanınca: bütün senaryo/hedefler için n* hesaplanır, en büyüğü alt sınır olur.
        if count == pilot_size:
            minimum = max(
                required_replications((row[metric] for row in rows), beta, confidence)
                for rows in results.values()
                for metric, beta in targets.items()
            )
        # Alt sınıra ulaşıldıktan sonra bütün yarı genişlikler β'nın altındaysa dur.
        if count >= minimum and all(
            confidence_interval((row[metric] for row in rows), confidence).half_width <= beta
            for rows in results.values()
            for metric, beta in targets.items()
        ):
            return results

    raise RuntimeError("replication results ended before the precision targets were met")
