# Experimental Results — NASA C-MAPSS FD001

Every number in this report is sourced directly from the persisted pipeline artifacts under
[`reports/metrics/`](../reports/metrics/) produced by `python main.py --stage all --dataset FD001`
(`seed = 42`).

---

## 1. Dataset & Feature Engineering Summary

| Quantity | FD001 Value | Source |
|---|---:|---|
| Training units / rows | `100` units / `20,631` rows | `selected_sensors.json` |
| Training lifetimes (min / mean / max) | `128` / `206.31` / `362` cycles | `selected_sensors.json` |
| Test units / rows | `100` units / `13,096` rows | `selected_sensors.json` |
| Test trajectory lengths (min / max) | `31` / `303` cycles | `selected_sensors.json` |
| Official test last-cycle RUL (min / max) | `7` / `145` cycles (`11` units $> 125$) | `selected_sensors.json` |
| Sensors retained / pruned | `14` kept / `7` pruned (+ `3` op settings excluded) | `selected_sensors.json` |
| Engineered causal features | `159` (`14` raw + `140` rolling/EMA/slope + `4` physical + `1` HI) | `health_index_comparison.json` |

---

## 2. Health Index Comparison (Ridge vs PCA — Decision D9)

| Method | Selected | Train Spearman (uncapped) | Train Spearman (capped) | Test All-Cycles Spearman | Test Last-Cycle Spearman | Mean Unit Monotonicity | Mean $\lvert\Delta\text{HI}\rvert$ | Early-Life Mean HI | Failure Mean HI ($\pm\sigma$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ridge Regression** | **Yes (D9)** | **0.8031** | **0.8053** | **0.5437** | **0.8320** | **0.9316** | **0.0432** | `0.6814` | `0.0112 ± 0.0270` |
| PCA (`PC1`, 64.25% var) | No | `0.7647` | `0.7664` | `0.4848` | `0.8005` | `0.9250` | `0.0475` | `0.7816` | `0.0067 ± 0.0140` |

Ridge HI dominates PCA HI across every rank-correlation, monotonicity, and smoothness criterion on
both training and unseen test engines while remaining strictly linear and train-only.

---

## 3. Classical Reliability Engineering — Weibull MLE (`weibull.json`)

| Parameter | Complete MLE ($N = 100$ failures) | 90% Bootstrap CI ($B = 1{,}000$) | Right-Censored MLE ($N = 100 + 100$) | Censored vs Complete ($\Delta$) |
|---|---:|---|---:|---:|
| Shape $\beta$ | **4.41** (`4.4087`) | `[4.01, 5.22]` | **4.82** (`4.8200`) | `+0.41` (`+9.33%`) |
| Scale $\eta$ (cycles) | **225.0** (`225.03`) | `[215.7, 233.9]` | **236.6** (`236.63`) | `+11.6` (`+5.15%`) |
| $B_{10}$ life (cycles) | **135.1** (`135.07`) | `[128.1, 144.4]` | **148.4** (`148.35`) | `+13.3` (`+9.84%`) |
| $B_{50}$ median life (cycles) | **207.1** (`207.08`) | `[199.7, 215.0]` | **219.3** (`219.30`) | `+12.2` (`+5.90%`) |
| **MTTF** (cycles) | **205.1** (`205.11`) | `[197.5, 213.2]` | **216.8** (`216.80`) | `+11.7` (`+5.70%`) |

- **Failure regime**: $\beta = 4.41 \gg 1$ (90% CI entirely above `4.0`) confirms a pronounced
  **wear-out regime** with a monotonically increasing hazard rate $h(t)$, directly justifying
  condition-based / predictive maintenance over purely random-failure replacement policies.
- **Right-censoring effect**: Incorporating the 100 surviving test engines via
  `scipy.stats.CensoredData` shifts $\eta$ upward by `+11.6` cycles (`+5.15%`) and MTTF by `+11.7`
  cycles (`+5.70%`), demonstrating the statistical value of survivor information.
- **Goodness of fit (complete)**: Weibull probability plot $R^2 = 0.8535$; approximate KS
  statistic $D = 0.1565$ ($p = 0.0132$, conservative because parameters are sample-estimated).
- **Methodological caveat**: NASA C-MAPSS lifetimes are simulated by a thermodynamic engine model
  with randomized initial wear and fault propagation; these results illustrate classical Weibull
  methodology rather than certified in-service airline fleet reliability.

---

## 4. Leakage-Free 5-Fold `GroupKFold(unit_id)` Benchmark (`cv_results.csv`)

All 6 scikit-learn pipelines are evaluated on the 159-feature FD001 training matrix (`20,631` rows,
`100` engines, `20` engines per validation fold, zero `unit_id` overlap):

| Model | CV RMSE (mean ± std) | CV MAE (mean ± std) | CV $R^2$ (mean ± std) | CV NASA Score (mean ± std) | Total Fit Time (s) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Ridge** | **14.53 ± 1.01** | `11.86 ± 1.05` | **0.878 ± 0.017** | **13,207.6 ± 1,929.8** | **0.25** | Full training folds |
| `SVR_RBF` | `15.20 ± 0.72` | **11.00 ± 0.70** | `0.867 ± 0.012` | `48,751.3 ± 28,903.3` | `5.01` | Subsampled 5,000 rows/fold |
| `HistGradientBoosting` | `15.40 ± 0.55` | `11.11 ± 0.53` | `0.863 ± 0.010` | `20,526.6 ± 2,201.9` | `6.58` | Full training folds |
| `GradientBoosting` | `15.64 ± 0.64` | `11.36 ± 0.60` | `0.859 ± 0.012` | `22,878.2 ± 2,269.0` | `446.88` | Full training folds |
| `RandomForest` | `16.71 ± 0.64` | `11.94 ± 0.77` | `0.839 ± 0.012` | `31,491.4 ± 6,782.2` | `104.25` | Full training folds |
| `DummyMean` (baseline) | `41.67 ± 0.00` | `36.97 ± 0.00` | `0.000 ± 0.000` | `1,271,029.3 ± 1,223.7` | `0.03` | Constant mean baseline |

**Key insight**: After causal rolling/EMA/slope smoothing and Health Index fusion, degradation
trajectories on single-regime FD001 become strongly linear in feature space. `Ridge` achieves both
the **lowest CV RMSE (`14.53`)** and the **lowest CV NASA score (`13,208`)** — nearly $3.7\times$
better in asymmetric safety score than `SVR_RBF` — while training in `0.25s`.

---

## 5. Top-2 Hyperparameter Tuning (`tuning_results.json`)

The top-2 models by combined rank of CV RMSE and CV NASA score (`Ridge` and `HistGradientBoosting`)
were tuned with grouped `RandomizedSearchCV` (`n_iter = 25`, 5-fold `GroupKFold`):

| Model | Untuned CV RMSE | Tuned CV RMSE | $\Delta$ RMSE | Tuned CV NASA Score | Search Time (s) | Best Hyperparameters |
|---|---:|---:|---:|---:|---:|---|
| **Ridge (Winner)** | `14.53 ± 1.01` | **14.53 ± 1.01** | `-0.001` | **13,206.9 ± 1,921.0** | `6.41` | `alpha = 0.8632` |
| `HistGradientBoosting` | `15.40 ± 0.55` | `15.19 ± 0.66` | `-0.206` | `19,099.6 ± 1,191.9` | `249.21` | `lr=0.06, max_depth=4, max_iter=450, max_leaf_nodes=63, min_samples_leaf=20, l2=1.0` |

---

## 6. Official FD001 Test Evaluation & 95% Prediction Intervals (`test_metrics.json`)

Evaluated strictly on the **last observed cycle** of all `100` FD001 test engines (`Ridge`,
`alpha = 0.8632`, negative predictions clipped at `0`):

| Evaluation Target | Test RMSE (cyc) | Test MAE (cyc) | Test $R^2$ | NASA PHM08 Score | 95% PI Empirical Coverage | Mean / Median PI Width (cyc) |
|---|---:|---:|---:|---:|---:|---:|
| **Uncapped True RUL** (`100` units) | **15.19** | `12.39` | `0.866` | **323.7** | `80.0%` (`80/100`) | `57.6` / `63.7` |
| **Capped True RUL** ($\le 125$, `11` units capped) | **13.93** | `11.38` | `0.879` | **288.7** | **91.0%** (`91/100`) | `57.6` / `63.7` |

### Explaining the 91.0% vs 80.0% PI Coverage Gap

Both the point regressor and the 2.5%/97.5% quantile `GradientBoostingRegressor` models are trained
on the piecewise-linear target $\text{RUL}_{\text{capped}} \le 125$. Consequently, the upper
quantile bound $\hat{q}_{0.975}$ cannot exceed $\approx 125$ cycles. Because **exactly 11 of the
100 FD001 test engines** have uncapped true RUL in $(125, 145]$, all 11 necessarily sit above
$\hat{q}_{0.975}$ under the uncapped target (`91 - 11 = 80`), accounting for the entire 11-percentage-point
difference between capped (`91.0%`) and uncapped (`80.0%`) empirical coverage.

---

## 7. Subsystem Feature Importance (`feature_importance_FD001.json`)

| Subsystem | # Features | Ridge Permutation Share (%) | RF Impurity Share (%) |
|---|---:|---:|---:|
| **Rotor speed** (`Nf, Nc, NRf, NRc`) | `44` | **22.95%** | `14.04%` |
| **HPC** (`T30, P30, Ps30`) | `33` | **19.06%** | **27.81%** |
| **Combustor** (`phi`) | `11` | `11.87%` | `4.32%` |
| **Turbine cooling** (`W31, W32`) | `22` | `11.07%` | `9.61%` |
| **Bypass** (`BPR`) | `11` | `8.59%` | `5.27%` |
| **LPT** (`T50`) | `11` | `8.59%` | **19.57%** |
| **LPC** (`T24`) | `11` | `6.12%` | `6.73%` |
| **Bleed** (`htBleed`) | `11` | `5.70%` | `3.39%` |
| **Health Index** (`health_index`) | `1` | `4.40%` | `9.08%` |
| **Physical Indicators** (`4` ratios/sums) | `4` | `1.64%` | `0.19%` |

- **Top individual features (Ridge permutation)**: `s12_ema_15` (Combustor `phi`), `s11_ema_15`
  (HPC `Ps30`), `s15_ema_15` (Bypass `BPR`), `s4_ema_15` (LPT `T50`), and `health_index` (single
  feature contributing `4.40%` permutation / `9.08%` impurity share).
- **Physical alignment**: Both permutation and tree-impurity rankings concentrate heavily in the
  **HPC**, **Rotor speed**, and **LPT** subsystems—matching FD001's ground-truth HPC degradation
  fault mode.

---

## 8. End-to-End Pipeline Timing (`pipeline_timing_FD001.json`)

Full reproduction from a clean `data/processed/` directory (`python main.py --stage all --dataset FD001`,
Windows 11, Python 3.14.7, `seed = 42`):

| Stage | Wall-Clock Time (s) | Share (%) | Key Output |
|---|---:|---:|---|
| `download` | `0.01` | `0.0%` | Checksum-verified idempotent skip |
| `prepare` | `1.26` | `0.1%` | `selected_sensors.json`, `health_index_comparison.json`, `159`-feature parquets |
| `reliability` | `3.61` | `0.4%` | `weibull.json` (complete + censored MLE + 1,000-resample bootstrap CIs) |
| `train` | `849.90` | `90.0%` | `cv_results.csv`, `tuning_results.json`, `best_model_FD001.joblib`, `quantile_models_FD001.joblib` |
| `evaluate` | `12.97` | `1.4%` | `test_metrics.json`, `test_predictions_FD001.csv`, `feature_importance_FD001.json` |
| `plots` | `6.70` | `0.7%` | All 9 publication PNGs (`assets/plots/01..09_*.png`) |
| `animations` | `69.61` | `7.4%` | All 3 looping GIFs (`assets/animations/01..03_*.gif`) |
| **Total** | **944.04** (~15m 44s) | **100.0%** | 100% seed-reproducible end-to-end artifacts |
