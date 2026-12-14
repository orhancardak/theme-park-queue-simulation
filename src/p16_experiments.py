"""p16_experiments -- Altı senaryoyu ortak seed'lerle (CRN) çalıştırır."""

from collections.abc import Iterable, Iterator
from csv import DictWriter
from pathlib import Path
from tempfile import NamedTemporaryFile

from p16_contract import METRIC_KEYS, SCENARIOS, replication_seeds
from p16_metrics import compute_metrics
from p16_model import run_replication


def iter_seed_batches(
    seeds: Iterable[int],
) -> Iterator[tuple[int, dict[str, dict[str, float | int]]]]:
    """Her ortak seed için altı senaryonun metriklerini birlikte üretir."""
    # Aynı seed bütün senaryolarda kullanılır (CRN); böylece senaryolar eşleştirilebilir.
    for seed in seeds:
        yield seed, {
            name: compute_metrics(run_replication(params, seed, scenario=name))
            for name, params in SCENARIOS.items()
        }


def write_replications(output: Path, replication_count: int) -> None:
    """Bütün sonuçları CSV'ye yazar; hedef dosya yalnızca başarılı koşudan sonra değişir."""
    if replication_count < 1:
        raise ValueError("replication count must be at least 1")

    output.parent.mkdir(parents=True, exist_ok=True)
    # Önce geçici dosyaya yazılır; koşu yarıda kesilirse eski sonuç dosyası bozulmaz.
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output.parent,
        suffix=".csv.tmp", delete=False,
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            writer = DictWriter(temporary, fieldnames=["seed", "scenario", *METRIC_KEYS])
            writer.writeheader()
            for seed, scenarios in iter_seed_batches(replication_seeds(replication_count)):
                for name, metrics in scenarios.items():
                    writer.writerow({"seed": seed, "scenario": name, **metrics})
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)
