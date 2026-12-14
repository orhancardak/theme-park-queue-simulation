"""p16_analysis -- Nihai replikasyonlar ve sonuç tabloları (özet, hassasiyet, faktör etkileri)."""

from csv import DictReader, DictWriter
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile

from p16_contract import BASE_SEED, METRIC_KEYS, SCENARIOS
from p16_stats import (
    PRECISION_TARGETS, confidence_interval, factor_effect, required_replications, run_to_precision,
)

PILOT_SIZE = 20
PERCENTAGE_METRICS = {"abandonment_rate_pct", "load_factor_pct", "utilization_pct"}


def load_replications(path: Path) -> tuple[list[int], dict[str, dict[str, list[float]]]]:
    """CSV'yi okur ve her senaryonun metrik serilerini seed sırasına göre hizalar."""
    rows = {name: {} for name in SCENARIOS}
    with path.open(encoding="utf-8", newline="") as source:
        reader = DictReader(source)
        if not {"seed", "scenario", *METRIC_KEYS}.issubset(reader.fieldnames or []):
            raise ValueError("The replication CSV is missing required columns")
        for row in reader:
            seed = int(row["seed"])
            name = row["scenario"]
            if name not in rows or seed in rows[name]:
                raise ValueError(f"Unexpected or duplicate scenario/seed: {name}, {seed}")
            rows[name][seed] = {metric: float(row[metric]) for metric in METRIC_KEYS}

    seeds = sorted(rows["Baseline"])
    if len(seeds) < PILOT_SIZE or any(values.keys() != rows["Baseline"].keys() for values in rows.values()):
        raise ValueError("All six scenarios must share the same set of at least 20 seeds")
    series = {
        name: {metric: [values[seed][metric] for seed in seeds] for metric in METRIC_KEYS}
        for name, values in rows.items()
    }
    return seeds, series


def build_tables(series: dict[str, dict[str, list[float]]]) -> dict[str, list[dict]]:
    """Özet (ortalama ± CI), pilot hassasiyet (n*) ve eşleştirilmiş faktör etkisi tabloları."""
    summary, precision, effects = [], [], []
    baseline = series["Baseline"]

    for scenario, columns in series.items():
        for metric, values in columns.items():
            # (1) Özet: ortalama ve %95 güven aralığı
            ci = confidence_interval(values)
            summary.append(dict(scenario=scenario, metric=metric, n_valid=ci.n_valid,
                                n_total=ci.n_total, mean=ci.mean, ci_lower=ci.lower,
                                ci_upper=ci.upper, half_width=ci.half_width))

            # (2) Hassasiyet: ilk 20 replikasyondan (pilot) n*, nihai n ile gözlenen yarı genişlik
            if metric in PRECISION_TARGETS:
                beta = PRECISION_TARGETS[metric]
                precision.append(dict(scenario=scenario, metric=metric, beta=beta,
                                      pilot_n_star=required_replications(values[:PILOT_SIZE], beta),
                                      observed_n=ci.n_total, observed_half_width=ci.half_width,
                                      target_met=ci.half_width <= beta))

            # (3) Faktör etkisi: senaryo − Baseline, eşleştirilmiş CI ile
            if scenario != "Baseline":
                effect = factor_effect(baseline[metric], values,
                                       percentage_points=metric in PERCENTAGE_METRICS)
                paired = effect.paired_ci
                effects.append(dict(scenario=scenario, metric=metric, baseline_mean=effect.baseline_mean,
                                    scenario_mean=effect.scenario_mean, absolute=effect.absolute,
                                    relative_pct=effect.relative_pct,
                                    percentage_point_difference=effect.percentage_point_difference,
                                    paired_n_valid=paired.n_valid, paired_n_total=paired.n_total,
                                    paired_mean=paired.mean, ci_lower=paired.lower, ci_upper=paired.upper,
                                    significant=effect.significant))

    return {"summary": summary, "pilot_precision": precision, "factor_effects": effects}


def run_final_replications(output: Path) -> None:
    """Pilot + ardışık ekleme: bütün β hedefleri sağlanana kadar ortak seed'lerle çalıştırır."""
    from p16_experiments import iter_seed_batches

    seeds: list[int] = []

    def batches():
        for seed, batch in iter_seed_batches(count(BASE_SEED)):
            seeds.append(seed)
            if len(seeds) == PILOT_SIZE or len(seeds) % 100 == 0:
                print(f"Senaryo başına {len(seeds)} replikasyon tamamlandı", flush=True)
            yield batch

    results = run_to_precision(batches(), pilot_size=PILOT_SIZE)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent,
                                  suffix=".csv.tmp", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            writer = DictWriter(temporary, fieldnames=["seed", "scenario", *METRIC_KEYS])
            writer.writeheader()
            for i, seed in enumerate(seeds):
                for name, rows in results.items():
                    writer.writerow({"seed": seed, "scenario": name, **rows[i]})
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)
