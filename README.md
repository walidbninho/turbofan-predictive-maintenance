# Turbofan Predictive Maintenance & Reliability Engineering (NASA C-MAPSS)

[![Python 3.12+ | 3.14](https://img.shields.io/badge/Python-3.12%2B%20%7C%203.14-1B365D?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6%2B-0072B2?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Domain: Aerospace PHM](https://img.shields.io/badge/Domain-Aerospace%20PHM-009E73)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-E69F00.svg)](LICENSE)

An end-to-end, leakage-free **Prognostics & Health Management (PHM)** and **Reliability Engineering** pipeline for commercial turbofan engines on the **NASA C-MAPSS FD001** benchmark.
Built with classical aerospace reliability statistics (**2-parameter Weibull complete & right-censored MLE**) and interpretable **scikit-learn** models (causal rolling/EMA/slope features, Ridge Health Index, 5-fold `GroupKFold`, and 95% quantile prediction intervals).
Every stage—from raw sensor pruning to real-time shop-visit alerting—is fully reproducible via a single CLI command and visually documented below.

<p align="center">
  <img src="assets/animations/03_engine_rul_tracking.gif" alt="Live Engine RUL Tracking — FD001 Test Engine #81" width="855">
</p>

*Real-time prognostics replay on FD001 Test Engine `#81` (`213` cycles, final true RUL = `8`): predicted RUL with 95% quantile prediction intervals, Ridge Health Index gauge, and `SCHEDULE SHOP VISIT` alert triggered at cycle `190` (1 cycle ahead of the true 30-cycle threshold at cycle `191`).*

---

## Key Results (NASA C-MAPSS FD001, `seed = 42`)

All metrics are read verbatim from [`reports/metrics/`](reports/metrics/) (full tables in [`docs/results.md`](docs/results.md)).

| Pillar | Metric | Result | Notes |
|---|---|---:|---|
| **RUL Prediction (Official Test, Uncapped)** | RMSE / MAE / $R^2$ | **15.19** / `12.39` / `0.866` | Tuned `Ridge` (`alpha=0.8632`), 100 test units (last cycle) |
| **RUL Prediction (Official Test, Capped $\le 125$)** | RMSE / MAE / $R^2$ | **13.93** / `11.38` / `0.879` | 11 of 100 test units have true RUL $> 125$ (up to `145`) |
| **Safety-Weighted Score** | NASA PHM08 Score | **323.7** (uncapped) / **288.7** (capped) | Asymmetric penalty: late predictions penalized harder than early |
| **Uncertainty Quantification** | 95% Quantile PI Coverage | **91.0%** (capped) / `80.0%` (uncapped) | `GradientBoostingRegressor(loss="quantile")`, mean width `57.6` cyc |
| **Classical Reliability (Weibull MLE)** | Shape $\beta$ & MTTF | **$\beta = 4.41$** / **MTTF = `205.1` cyc** | Complete MLE (`N=100`); $\beta \gg 1$ confirms **wear-out** regime |
| **Right-Censored Reliability** | Combined $\beta$ & MTTF | **$\beta = 4.82$** / **MTTF = `216.8` cyc** | `N=100` failures + `100` right-censored test units (`CensoredData`) |
| **Health Index (`D9`)** | Test Last-Cycle Spearman $\rho$ | **0.832** (Ridge) vs `0.801` (PCA) | Strictly train-fitted, linear, `[1 healthy → 0 failure]` |

---

## Architecture

```mermaid
flowchart LR
    A["NASA C-MAPSS FD001\n(100 Train + 100 Test)"] --> B["Schema Validation\n& RUL Capping (R_early = 125)"]
    B --> C["Train-Only Sensor Pruning\n(21 -> 14 Sensors, std >= 0.01)"]
    C --> D["Causal Feature Engineering\n(159 Features: Roll/EMA/Slope + 4 Indicators)"]
    D --> E["Ridge Health Index\n(Train-Fitted, 1 -> 0)"]
    B --> F["Weibull Reliability MLE\n(Complete + Right-Censored)"]
    E --> G["5-Fold GroupKFold(unit_id)\n6-Model Benchmark & Tuning"]
    G --> H["Tuned Ridge + 95% Quantile PI\n& Subsystem Explainability"]
    H --> I["Official Last-Cycle Eval\n& Real-Time Shop-Visit Alert"]
```

---

## End-to-End Visual Walkthrough

### 1. Data Exploration, Sensor Pruning & Target Formulation

FD001 simulates a single sea-level operating condition with **High-Pressure Compressor (HPC) degradation**. Fitting `SensorPruner(std_threshold=0.01)` strictly on training data removes `7` near-constant sensors (`s1, s5, s6, s10, s16, s18, s19`) and `3` operational settings, retaining `14` informative channels ([`docs/sensors.md`](docs/sensors.md)).

![Sensor Overview — Variance Pruning & RUL Correlation](assets/plots/01_sensor_overview.png)

Aligning the top degrading sensors (`Ps30`, `T50`, `phi`, `P30`, `BPR`, `W32`) to each engine's failure cycle reveals coherent thermodynamic drift beginning roughly `125` cycles before failure:

![Degradation Trajectories Aligned to Failure](assets/plots/02_degradation_trajectories.png)

Because early-life degradation is physically unobservable, training RUL is capped at $R_{\text{early}} = 125$ cycles (all training lifetimes exceed `128` cycles):

![Piecewise-Linear vs Raw RUL Target](assets/plots/03_rul_target_piecewise.png)

The animation below illustrates the 4-stage preprocessing pipeline on a single engine—from raw noisy telemetry through constant-sensor removal, causal smoothing, and piecewise-linear RUL capping:

![Data Cleaning & Preprocessing Pipeline](assets/animations/01_data_cleaning.gif)

---

### 2. Causal Feature Engineering & Health Index (`D9`)

Every temporal feature (`rolling mean/std`, `EMA` over windows `[5, 15, 30]`, and `15`-cycle OLS linear slope) is strictly **causal** (`min_periods=1`, verified by a future-truncation property test). Four thermodynamic indicators (`T30/T24`, `T50/T30`, `P30/Ps30`, `W31+W32`) and a train-fitted **Ridge Health Index** (`HI(t)`) complete the `159`-feature matrix. Per Decision `D9`, Ridge HI outperforms PCA HI on both train (`0.803` vs `0.765`) and unseen test last-cycle (`0.832` vs `0.801`) Spearman correlation:

![Fleet Health Index Trajectories & Failure Separation](assets/plots/04_health_index.png)

---

### 3. Classical Reliability Engineering — 2-Parameter Weibull Analysis

Before ML prognostics, a 2-parameter Weibull MLE (`floc=0`) characterizes fleet failure behavior. Because C-MAPSS engines are **non-repairable**, we report **MTTF** (`205.1` cycles, 90% CI `[197.5, 213.2]`) rather than MTBF. Shape $\beta = 4.41$ (`[4.01, 5.22]`) confirms a strong **wear-out** regime (monotonically increasing hazard rate $h(t)$). Including the `100` surviving test engines as **right-censored** data (`scipy.stats.CensoredData`) increases characteristic life $\eta$ from `225.0` to `236.6` cycles:

![Weibull Probability Plot, Survival R(t), and Hazard Rate h(t)](assets/plots/05_weibull_reliability.png)

---

### 4. Leakage-Free ML Benchmark, Uncertainty & Subsystem Explainability

All `6` scikit-learn pipelines are benchmarked with **5-fold `GroupKFold(unit_id)`** (zero engine overlap, `StandardScaler` inside `Pipeline`). After causal smoothing and HI fusion, `Ridge` achieves both the lowest CV RMSE (`14.53 ± 1.01`) and the lowest asymmetric NASA score (`13,208`), outperforming tree ensembles and SVR while training in `0.25s`:

![5-Fold GroupKFold Model Benchmark](assets/plots/06_cv_model_benchmark.png)

To illustrate bias-variance dynamics in tree ensembles, the learning curve animation tracks staged `GradientBoostingRegressor` RMSE across boosting iterations on a grouped train/validation split (best validation RMSE `13.40` at iteration `277`):

![Gradient Boosting Learning Curve](assets/animations/02_learning_curve.gif)

Evaluating the tuned `Ridge` winner (`alpha = 0.8632`) on the official FD001 test set (last observed cycle of all `100` engines) yields **RMSE `15.19`** (uncapped) / **`13.93`** (capped) and **NASA Score `323.7`** / **`288.7`**:

![Official FD001 Test Parity Plot & Residual Distribution](assets/plots/07_test_parity_residuals.png)

Grouped permutation importance (tuned `Ridge`) and reference `RandomForest` impurity importance align closely with FD001's ground-truth **HPC degradation** fault mode, concentrating in **HPC**, **Rotor speed**, **LPT**, and **Combustor** subsystems—with the single `health_index` feature contributing `4.4%` permutation / `9.1%` impurity share:

![Feature Importance Grouped by Turbofan Subsystem](assets/plots/08_feature_importance_subsystem.png)

Two quantile `GradientBoostingRegressor` models (`alpha = 0.025 / 0.975`) provide **95% prediction intervals** (not confidence bands), achieving **91.0% empirical coverage** on capped test RUL (`80.0%` uncapped; the 11-point difference corresponds exactly to the 11 test engines with true RUL $> 125$):

![95% Quantile Prediction Intervals Across 100 FD001 Test Engines](assets/plots/09_prediction_intervals.png)

---

### 5. Real-Time Engine Prognostics Demo

The hero animation at the top of this README (`assets/animations/03_engine_rul_tracking.gif`) replays **FD001 Test Engine `#81`** (`213` observed cycles) cycle by cycle. When predicted RUL drops below the configured `30`-cycle threshold, the system raises a **`SCHEDULE SHOP VISIT`** alert at cycle **`190`** (compared to the true RUL crossing `30` at cycle `191`). See the interactive walkthrough in [`notebooks/01_end_to_end_phm_walkthrough.ipynb`](notebooks/01_end_to_end_phm_walkthrough.ipynb).

---

## Quickstart & Reproduction

### Windows (PowerShell 5.1)

```powershell
git clone https://github.com/walidbninho/turbofan-predictive-maintenance.git
cd turbofan-predictive-maintenance
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev,notebook]"

# Run the complete pipeline end-to-end on FD001 (~15 min; train stage ~14 min)
.\.venv\Scripts\python.exe main.py --stage all --dataset FD001

# Verify code quality, unit tests, and generated assets
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest -m assets -q
```

### Linux / macOS

```bash
git clone https://github.com/walidbninho/turbofan-predictive-maintenance.git
cd turbofan-predictive-maintenance
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e ".[dev,notebook]"

python main.py --stage all --dataset FD001
python -m ruff check src tests && python -m pytest -q && python -m pytest -m assets -q
```

### CLI Stages

Run individual stages via `python main.py --stage <stage> --dataset FD001`:

| Stage | Description | Wall-Clock Time (FD001) |
|---|---|---:|
| `download` | Download & SHA256-verify NASA C-MAPSS zip (with Zenodo fallback) | `0.01s` (cached) |
| `prepare` | Validate schema, cap RUL, prune sensors, engineer `159` causal features & HI | `1.26s` |
| `reliability` | Fit complete + right-censored Weibull MLE & 1,000-resample bootstrap CIs | `3.61s` |
| `train` | 5-fold `GroupKFold` 6-model CV, top-2 tuning, 95% quantile GBR models | `849.90s` |
| `evaluate` | Official last-cycle test metrics, PI coverage & subsystem importance | `12.97s` |
| `plots` | Generate all 9 static PNG figures (`assets/plots/`) | `6.70s` |
| `animations` | Render all 3 looping GIF animations (`assets/animations/`) | `69.61s` |
| `all` | Execute every stage sequentially and save `pipeline_timing_FD001.json` | `944.04s` |

---

## Extended Analyses (Multi-Regime, Maintenance Economics & Interactive App)

Beyond the core FD001 pipeline, the repository includes five production-grade extensions:

### 1. Multi-Regime Benchmark (`FD001`–`FD004`)
Using train-fitted `KMeans(k=6)` per-regime z-score normalization (`RegimeNormalizer`) on `FD002`/`FD004`, causal feature engineering, and 5-fold `GroupKFold(unit_id)` CV (`src/turbofan_pm/benchmark.py`):

| Subset | Regimes | Fault Modes | Best Model | Test Uncapped RMSE | Test Capped RMSE (`≤125`) | Test Uncapped NASA | Weibull `β` / MTTF |
|---|---:|---|---|---:|---:|---:|---:|
| **FD001** | 1 | HPC | `Ridge` | **15.19** | **13.94** | **324.1** | `4.41` / `205.1` cyc |
| **FD002** | 6 | HPC | `HistGradientBoosting` | **27.13** | **14.05** | `9,708.1` | `4.39` / `206.3` cyc |
| **FD003** | 1 | HPC + Fan | `HistGradientBoosting` | **16.40** | **15.05** | `499.4` | `2.93` / `247.3` cyc |
| **FD004** | 6 | HPC + Fan | `HistGradientBoosting` | **28.08** | **16.28** | **5,383.8** | `3.47` / `245.2` cyc |

![FD001–FD004 multi-regime benchmark](assets/plots/10_multiregime_benchmark.png)

### 2. Weibull Fleet Survival Replay (GIF 04)
Chronological replay of FD001's 100 complete run-to-failure engines showing the empirical Kaplan-Meier & Bernard survival curve emerging alongside the fitted Weibull $R(t)$, live 10×10 fleet status matrix, rising wear-out hazard $h(t)$ ($\beta = 4.41$), and **B10 / MTTF / B50** milestones lighting up in real time:

![Weibull fleet survival animation](assets/animations/04_weibull_fleet.gif)

### 3. Maintenance Alert Threshold Cost Optimization
Evaluating expected fleet maintenance cost per engine (`src/turbofan_pm/cost_model.py`) across alert thresholds $T_{\text{alert}} \in [5, 80]$ cycles (`$100k` planned shop visit, `$1k/cycle` wasted useful life, `3× / 5× / 10×` unplanned AOG failure penalties):

| AOG Cost Ratio | Optimal $T_{\text{alert}}^*$ | Optimal Cost / Engine | Empirical AOG Rate | Fixed `30`-cyc Policy | Reactive Cost | Savings vs Reactive |
|---|---:|---:|---:|---:|---:|---:|
| **3× (`$300k`)** | `28` cyc | `$131.3k` | `2.0%` | `$133.3k` | `$300.0k` | **56.2%** |
| **5× (`$500k`, baseline)** | **`34` cyc** | **`$133.2k`** | **`0.0%`** | `$137.3k` | `$500.0k` | **73.4%** |
| **10× (`$1,000k`)** | `34` cyc | `$133.2k` | `0.0%` | `$147.3k` | `$1,000.0k` | **86.7%** |

![Maintenance alert threshold cost optimization](assets/plots/11_maintenance_cost_optimization.png)

### 4. Interactive Streamlit Cockpit & Model Card
- **Interactive Dashboard** ([app/streamlit_app.py](app/streamlit_app.py)): Pick any FD001 test engine (default `#81`), scrub flight cycles interactively, tune the shop-visit threshold, and inspect live RUL ± 95% PI, Health Index gauge, and Weibull fleet survival position (`pip install -e ".[app]"` then `streamlit run app/streamlit_app.py`).
- **Model Card** ([docs/model_card.md](docs/model_card.md)): Mitchell et al. (2019)-style documentation covering architecture, FD001–FD004 metrics, asymmetric risk & `R_early=125` cap analysis, and FAA/EASA DO-178C / ARP4761 non-certification boundaries.

---

## Repository Structure

```text
turbofan-predictive-maintenance/
├── app/
│   └── streamlit_app.py                # Optional interactive PHM cockpit dashboard
├── assets/
│   ├── plots/                          # 11 publication PNGs (150–180 DPI, ≤ 1.5 MB)
│   └── animations/                     # 4 looping GIFs (≤ 900 px, ≤ 8 MB)
├── configs/default.yaml                # Single source of truth for all constants
├── docs/
│   ├── methodology.md                  # Mathematical definitions & anti-leakage protocol
│   ├── sensors.md                      # 21-sensor Saxena catalog & physical indicators
│   ├── results.md                      # Complete metrics tables & timing breakdown
│   └── model_card.md                   # Mitchell et al. (2019) Model Card & safety caveats
├── notebooks/
│   └── 01_end_to_end_phm_walkthrough.ipynb  # Executed educational walkthrough
├── reports/metrics/                    # Persisted JSON/CSV metrics (FD001–FD004 & cost)
├── src/turbofan_pm/
│   ├── config.py                       # YAML → dataclass loader
│   ├── data_loader.py                  # Download, SHA256 check, parser, schema checks
│   ├── preprocessing.py                # Piecewise RUL, SensorPruner, RegimeNormalizer
│   ├── features.py                     # Causal rolling/EMA/slope, physical ratios, HI
│   ├── reliability.py                  # Weibull MLE (complete & censored), B-lives, MTTF
│   ├── models.py                       # GroupKFold CV, tuning, 95% quantile GBR
│   ├── evaluation.py                   # RMSE, MAE, R², NASA PHM08 score, importance
│   ├── benchmark.py                    # FD001–FD004 multi-regime benchmark & Plot 10
│   ├── cost_model.py                   # Aerospace maintenance economics & Plot 11
│   ├── visualization/                  # Shared style, static plots, GIF generators
│   └── cli.py                          # Stage orchestrator & timing logger
├── tests/                              # Unit, anti-leakage, reliability & asset tests
├── main.py                             # Thin CLI entry point
├── pyproject.toml                      # Package metadata, ruff & pytest configuration
├── requirements.txt                    # Pinned reproducible dependencies
└── LICENSE                             # MIT
```

---

## Engineering Limitations & Caveats

1. **Simulated Degradation Data**: NASA C-MAPSS lifetimes are generated by a high-fidelity thermodynamic simulation with randomized initial wear and fault propagation. Weibull reliability parameters ($\beta = 4.41$, $\text{MTTF} = 205.1$ cycles) demonstrate classical reliability methodology rather than certified in-service airline fleet statistics.
2. **Single-Regime Core vs Multi-Regime Benchmark**: FD001 isolates a single operating condition and single fault mode (HPC degradation) for maximum physical interpretability. Multi-regime subsets (`FD002`, `FD004`, 6 flight conditions) use train-fitted `KMeans(k=6)` z-scoring (`RegimeNormalizer`) and are benchmarked in `src/turbofan_pm/benchmark.py` (capped test RMSE `14.05` on FD002 and `16.28` on FD004 with `HistGradientBoosting`).
3. **Piecewise-Linear Target Cap vs Uncapped Test RUL**: Training on $\text{RUL}_{\text{capped}} \le 125$ bounds both point predictions and upper 95% quantile intervals near `125` cycles. Because `11` of the `100` FD001 test engines have uncapped true RUL in `(125, 145]`, uncapped PI coverage (`80.0%`) is mechanically `11` percentage points lower than capped coverage (`91.0%`).

---

## References

1. **Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008).** *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.* Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO, pp. 1–9.
2. **Saxena, A., & Goebel, K. (2008).** *PHM08 Challenge Data Set.* NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
3. **Heimes, F. O. (2008).** *Recurrent Neural Networks for Remaining Useful Life Estimation.* Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO. (Piecewise-linear $R_{\text{early}}$ target convention.)
4. **Weibull, W. (1951).** *A Statistical Distribution Function of Wide Applicability.* Journal of Applied Mechanics, 18(3), 293–297.
