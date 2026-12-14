# Theme Park Queue Simulation — Regular and Priority (Fast-Pass) Lines

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![SimPy](https://img.shields.io/badge/SimPy-4.1-6C8EBF)
![Tests](https://img.shields.io/badge/tests-60%20passing-2ea44f)
![Type](https://img.shields.io/badge/type-academic%20project-lightgrey)

A discrete-event simulation of a theme park ride with two queues: a regular line and a fast-pass (priority) line. The ride runs in batches, and visitors in the regular line give up if they wait too long. The model is built with **SimPy**, run over 3,108 simulated days with common random numbers, and used to measure how the fast-pass quota, the vehicle size and the demand level change waiting times, abandonment and seat use.

This was a term project for the **SENG 331** course at Ankara Bilim University (Fall 2026): *Discrete-Event Simulation using SimPy*.

![Animation of the simulation: baseline day vs. a day with 20% more demand](docs/images/animation.gif)

*Animation generated from the simulation's own event log. Left: baseline day; right: same random numbers with 20% more visitors.*

---

## Highlights

- **Event Graph → SimPy model**: every event in the Event Graph maps to one SimPy process; the model only records what happens and all statistics are computed from the records afterwards.
- **Deterministic tie-breaking**: events that happen at the same instant are processed in a fixed order (ride completion → ride start → abandonment → arrival) using priority-ordered timeouts.
- **Common random numbers (CRN)**: one independent random stream per source of randomness, so all scenarios see the same "days" and differences come from the factor, not from luck.
- **Statistically planned experiment**: 20 pilot replications → required sample size n\* = 518 per scenario for the target precision; 95% confidence intervals and paired CIs for every factor effect.
- **Verified two ways**: an independent event-list implementation written without SimPy produces identical records; a hand-calculated example, a rule validator, Little's law checks and 60 automated tests.
- **2D animation** rendered from the event log, comparing two scenarios side by side.

---

## The system

| Element | Value |
|---|---|
| Vehicle | 20 seats (30 in one experiment), one ride cycle = load + ride + unload ~ Triangular(4, 5, 7) min |
| Loading rule | Up to **K = 8** seats go to the priority line first; unused priority seats go to the regular line |
| Arrivals | Regular: exponential, mean 20 s · Priority: exponential, mean 90 s |
| Abandonment | Regular visitors leave when their patience runs out: exponential, mean 30 min |
| Operating day | 600 min; at closing no new arrivals, visitors already in line are still served |

Demand (3.67 visitors/min) is about 98% of the maximum the ride can carry (3.75 visitors/min), so the system runs close to its limit.

## Approach

**Event Graph.** Events are initialization, regular arrival, priority arrival, ride start, ride completion, abandonment (cancelled when the visitor boards), park closing and end of simulation.

<p align="center"><img src="docs/images/event_graph.png" width="85%" alt="Event Graph"></p>

**Model.** SimPy processes for arrivals, the ride cycle, patience and closing. Each replication returns three tables: visitors (arrival, boarding, departure, outcome), departures (who boarded each ride) and a state log after every event (queue lengths, people on board, vehicle busy). Metrics, plots and the animation all read from these tables.

**Statistics and experiments.**
- Terminating simulation: each replication is one park day, starting empty; no warm-up.
- 20 pilot replications → n\* = (t · s / β)² for every metric and scenario; the largest value, **518**, is used for all scenarios so that days can be paired.
- One-factor-at-a-time design, each scenario compared with the baseline using paired 95% confidence intervals.

| Scenario | Change from baseline (K = 8, C = 20, demand ×1) |
|---|---|
| Q4 / Q12 | Priority quota 4 / 12 seats |
| C30 | Vehicle capacity 30 seats (same cycle time) |
| D0.8 / D1.2 | All arrival rates × 0.8 / × 1.2 |

## Results

Averages over 518 days per scenario; 95% confidence half-widths are below 1% of the mean for nearly every metric.

| Metric | Baseline | Q4 | Q12 | C30 | D0.8 | D1.2 |
|---|---|---|---|---|---|---|
| Regular wait (min) | 3.23 | 3.12 | 3.24 | 2.55 | 2.65 | 5.68 |
| Priority wait (min) | 2.74 | **7.24** | 2.70 | 2.74 | 2.72 | 2.79 |
| Regular abandonment (%) | 10.78 | 10.40 | 10.79 | 8.52 | 8.80 | **18.94** |
| Seat occupancy (%) | 88.1 | 87.8 | 88.1 | **60.0** | 71.8 | 97.6 |
| Throughput (visitors/day) | 2008 | 2015 | 2008 | 2049 | 1635 | 2234 |

![Scenario comparison](docs/images/scenario_comparison.png)

**What the results say**
- **A quota of 8 is balanced.** Cutting it to 4 nearly triples the priority wait (2.74 → 7.24 min): about 3.56 priority visitors arrive per ride, so 4 seats are barely enough (utilization of the priority share ≈ 0.89). Raising it to 12 changes almost nothing, because 8 seats are already enough on 98.8% of departures.
- **A bigger vehicle helps the regular line, not the priority line**, and 40% of its seats go empty.
- **Demand is the most sensitive factor.** With 20% more visitors the regular wait and the abandonment rate nearly double, while priority visitors are barely affected.
- **Priority wait has a theoretical floor.** When the quota is not binding, a priority visitor only waits for the vehicle to come back: E[D²] / (2·E[D]) = 2.70 min, which is exactly what the simulation shows for K = 12.

<p align="center"><img src="docs/images/state_plots_full_day.png" width="85%" alt="B(t), Q(t) and N_B(t) over one simulated day"></p>

## Verification and validation

| Check | Result |
|---|---|
| Independent implementation (event list, no SimPy) | Identical records with the same random numbers |
| Hand-calculated example day | All metrics match the manual calculation |
| Rule validator (quota, capacity, FCFS, no boarding after abandonment) | No violations in 120 replications |
| Little's law (∫Q dt = Σ waiting times) | 36 comparisons, max difference 1.8e-12 |
| Input generators | Means and Kolmogorov–Smirnov tests consistent with the specified distributions |
| Extreme conditions (infinite patience, ×0.1 and ×2 demand, very large vehicle, K = 1) | Behaviour as expected in every case |
| Reproducibility | Same results on three different machines; a disjoint set of 518 seeds gives statistically identical results |
| Automated tests | 60 tests (pytest / unittest) |

No real park data was available, so validation relies on theory, extreme-condition tests, parameter sweeps and face validity (plots and animation).

## Repository structure

```
notebooks/theme_park_simulation.ipynb   Full report: problem, Event Graph, model, results, animation (with outputs)
src/
  p16_contract.py      Parameters, scenarios, record format, seat allocation rule, validator
  p16_model.py         SimPy model (run_replication)
  p16_trace.py         Independent event-list implementation used for verification
  p16_fixture.py       Hand-calculated example day
  p16_metrics.py       Metrics from the records
  p16_stats.py         Confidence intervals, required replications, paired comparisons
  p16_experiments.py   Runs all scenarios with common seeds
  p16_analysis.py      Summary, precision and factor-effect tables
  p16_plots.py         B(t), Q(t), N_B(t) plots
  p16_animation.py     2D animation from the event log
tests/                 60 automated tests
results/               Summary tables from the final 6 × 518 replications
docs/images/           Event Graph, plots, animation
```

## Getting started

```bash
git clone https://github.com/orhancardak/theme-park-queue-simulation.git
cd theme-park-queue-simulation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q tests                      # 60 tests, ~30 s
jupyter notebook notebooks/theme_park_simulation.ipynb
```

The notebook is self-contained: it embeds all modules and tests, so it can also be run on its own. The first full run takes about 3–4 minutes (3,108 simulated days). GitHub may not render the notebook because of its size (17 MB, the animation is embedded); [view it on nbviewer](https://nbviewer.org/github/orhancardak/theme-park-queue-simulation/blob/main/notebooks/theme_park_simulation.ipynb) instead.

## My role

This was a three-person team project. I was responsible for:

- **Simulation core:** the SimPy model, the record format shared by the team, the seat allocation rule and the record validator.
- **Randomness and experiment design support:** independent random streams per source, inverse-transform sampling and common random numbers across scenarios.
- **Verification:** the independent event-list implementation, the hand-calculated example, simultaneous-event stress tests and the model and contract test suites.
- **Integration:** merging the team's work into a single self-contained notebook, and the final report structure.
- **Experiment 1 (priority quota):** analysis and interpretation, including how often the quota is binding.

Teammates were responsible for the metrics and statistical analysis, the experiment runner, the plots and the animation.

## Tech stack

Python · SimPy · NumPy · pandas · SciPy · Matplotlib · Jupyter · pytest

---

## Türkçe özet

Bir lunapark aracının normal ve fast-pass (öncelikli) olmak üzere iki sıralı bir gününü SimPy ile modelleyen ayrık olaylı simülasyon. Ankara Bilim Üniversitesi SENG 331 dersi dönem projesi olarak üç kişilik bir ekiple hazırlanmıştır. Model 6 senaryo × 518 gün çalıştırılmış; fast-pass kotası, araç kapasitesi ve talep düzeyinin bekleme süresi, vazgeçme oranı ve koltuk doluluğu üzerindeki etkisi eşleştirilmiş güven aralıklarıyla ölçülmüştür. Model, SimPy'siz bağımsız bir ikinci uygulama, elle hesaplanmış örnek, Little özdeşliği ve 60 otomatik testle doğrulanmıştır. Projede SimPy çekirdeği, ortak veri yapısı, rastgele sayı düzeni, doğrulama testleri, notebook entegrasyonu ve kota deneyi benim sorumluluğumdaydı.
