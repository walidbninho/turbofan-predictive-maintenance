# Model Card — Turbofan Remaining Useful Life (RUL) Prognostics Suite

*Structured following Mitchell et al. (2019), "Model Cards for Model Reporting" (FAT\* 2019).*

---

## 1. Model Details

| Field | Specification |
|---|---|
| **Model Name** | `turbofan-pm` FD001 RUL Predictor (`Ridge`) + 95% Quantile GBR Prediction Intervals |
| **Version & Date** | `v1.1` (December 2026) |
| **Author** | Walid (MIT License, open-source educational PHM portfolio) |
| **Point-Estimate Architecture** | `sklearn.pipeline.Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=0.863201, random_state=42))])` on `159` causal engineered features |
| **Uncertainty Architecture** | Paired `GradientBoostingRegressor(loss="quantile", alpha ∈ {0.025, 0.975}, n_estimators=200, max_depth=4, lr=0.05)` producing monotonic, `>= 0`-clipped 95% prediction intervals |
| **Health Index (HI)** | Train-fitted `HealthIndexTransformer(method="regression")` (L2-regularized linear projection onto `[1 → 0]` unit life, clipped to `[0, 1]`) |
| **Multi-Regime Variant** | `HistGradientBoostingRegressor(max_iter=300, max_depth=6, lr=0.05)` + train-fitted `KMeans(k=6)` per-regime z-score normalization (`FD002`, `FD004`) |
| **Software Stack** | Python 3.14, Scikit-Learn `1.10.0`, SciPy `1.18.1`, NumPy `2.5.5`, Pandas `3.1.2` (zero deep-learning dependencies) |
| **Artifacts** | `models/best_model_FD001.joblib`, `models/quantile_models_FD001.joblib`, `reports/metrics/*.json` |

---

## 2. Intended Use & Out-of-Scope Uses

### Primary Intended Uses
- **Educational & methodological PHM reference**: demonstrating leakage-free time-series feature engineering, grouped cross-validation (`GroupKFold` by engine `unit_id`), classical 2-parameter Weibull reliability analysis (complete & right-censored), asymmetric NASA PHM08 scoring, and maintenance threshold cost optimization.
- **Benchmarking classical scikit-learn models** against literature baselines on NASA C-MAPSS (`FD001`–`FD004`).
- **Interactive decision-support prototyping** via the optional Streamlit cockpit (`app/streamlit_app.py`).

### Out-of-Scope & Prohibited Uses
> **Safety-Critical Non-Certification Notice:** This model is **NOT** certified, validated, or approved for operational aircraft flight dispatch, on-wing health monitoring, airworthiness release, or safety-critical maintenance scheduling.

- **No FAA / EASA certification**: Deployment on real commercial or military propulsion systems requires full certification under **DO-178C** (software), **ARP4761 / ARP4754A** (safety assessment & system development), OEM sensor qualification, and physical fleet validation.
- **Simulated domain boundary**: Trained exclusively on NASA C-MAPSS thermodynamic simulation trajectories; sensor noise spectra, maintenance interventions, bird-strike/FOD shocks, and real fleet censoring mechanisms differ materially from simulation.

---

## 3. Training & Evaluation Data

All experiments use the public **NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset** (Saxena et al., 2008; verified SHA256 `74BEF434A34DB25C7BF72E668EA4CD52AFE5F2CF8E44367C55A82BFD91A5A34F`):

| Subset | Train Units | Test Units | Op. Regimes | Fault Modes | Selected Sensors | Train Weibull `β` | Train MTTF (cyc) |
|---|---:|---:|---:|---|---:|---:|---:|
| **FD001** (core) | 100 | 100 | 1 (sea-level) | HPC degradation | 14 | 4.41 | 205.1 |
| **FD002** | 260 | 259 | 6 flight envelopes | HPC degradation | 20 | 4.39 | 206.3 |
| **FD003** | 100 | 100 | 1 (sea-level) | HPC + Fan degradation | 15 | 2.93 | 247.3 |
| **FD004** | 248 | 248 | 6 flight envelopes | HPC + Fan degradation | 21 | 3.47 | 245.2 |

### Anti-Leakage & Label Protocol
- **Piecewise-linear target**: Training RUL is capped at `R_early = 125` cycles (`min(max_cycle - cycle, 125)`), matching literature convention (Heimes, 2008) because early-life degradation is indistinguishable from nominal operation.
- **Strict unit grouping**: All CV splits use 5-fold `GroupKFold(unit_id)` with automated assertions verifying zero `unit_id` overlap.
- **Train-only fitting**: `RegimeNormalizer`, `SensorPruner`, `HealthIndexTransformer`, and `StandardScaler` are fitted strictly on training units only.
- **Causal rolling features**: Rolling mean/std (`w ∈ {5, 15, 30}`), EMA, and OLS slope (`w = 15`) use `min_periods=1`, never `center=True`, verified by property tests truncating future cycles.

---

## 4. Quantitative Performance

### Core Deliverable — FD001 Tuned `Ridge (alpha=0.863)` (Official Last-Cycle Test Protocol, `N = 100`)

| Evaluation Basis | RMSE (cycles) | MAE (cycles) | R² | NASA PHM08 Score | 95% PI Empirical Coverage | Mean PI Width |
|---|---:|---:|---:|---:|---:|---:|
| **5-Fold GroupKFold CV** | `14.53 ± 1.01` | `11.51` | `0.878` | `13,207` (fold sum) | — | — |
| **Official Test — Uncapped True RUL** | **15.19** | **12.39** | **0.866** | **323.7** | **80.0%** (`80/100`) | `57.6` cyc |
| **Official Test — Capped (`R_early = 125`)** | **13.93** | **11.38** | **0.879** | **288.7** | **91.0%** (`91/100`) | `57.6` cyc |

### Multi-Regime Benchmark — FD001–FD004 (`Ridge` vs `HistGradientBoosting`)

| Subset | Best Model | CV RMSE | Test Uncapped RMSE | Test Capped RMSE | Test Uncapped NASA | Test Capped NASA |
|---|---|---:|---:|---:|---:|---:|
| **FD001** | `Ridge` | `14.53 ± 1.01` | **15.19** | **13.94** | **324.1** | **289.1** |
| **FD002** | `HistGradientBoosting` | `16.64 ± 0.77` | **27.13** | **14.05** | 9,708.1 | **878.5** |
| **FD003** | `HistGradientBoosting` | `14.05 ± 0.91` | **16.40** | **15.05** | 499.4 | 455.7 |
| **FD004** | `HistGradientBoosting` | `15.64 ± 1.30` | **28.08** | **16.28** | **5,383.8** | 1,432.0 |

*Takeaway*: Linear `Ridge` leads on single-regime, single-fault `FD001`, whereas nonlinear `HistGradientBoosting` consistently wins once multiple flight regimes (`FD002`, `FD004`) or dual fault modes (`FD003`, `FD004`) are introduced.

---

## 5. Safety, Asymmetric Risk & Maintenance Economics Analysis

1. **Asymmetric Error Consequence**: Overestimating RUL (`d = RUL_pred - RUL_true > 0`, **late prediction**) risks an unscheduled in-service failure / Aircraft On Ground (AOG) event and is penalized exponentially harder by the NASA PHM08 metric (`exp(d/10) - 1` vs `exp(-d/13) - 1` for early errors).
2. **Effect of the `R_early = 125` Cap**: Exactly **11 of 100** FD001 test engines have true uncapped RUL in `(125, 145]` cycles. Because the model is trained on capped targets (`<= 125`), predictions and upper 95% PI bounds saturate near `125`, mechanically explaining the `11` percentage-point gap between capped (`91.0%`) and uncapped (`80.0%`) PI coverage. These `11` errors are strictly conservative (early) predictions on healthy engines and carry zero AOG safety risk.
3. **Economic Alert Threshold (`cost_model.py`)**: Sweeping `T_alert ∈ [5, 80]` cycles on FD001 test residuals (`C_planned = $100k`, `C_waste = $1k/cycle`) yields:
   - **Baseline `5×` AOG penalty (`$500k`)**: Optimal `T_alert* = 34` cycles → **`$133.2k/engine`** (`0.0%` AOG rate), saving **`73.4%`** (`$366.8k/engine`) vs reactive run-to-failure and `$4.1k/engine` vs a fixed `30`-cycle policy (`2.0%` AOG rate).
   - **Sensitivity**: `3×` AOG (`$300k`) → `T_alert* = 28` cycles (`$131.3k/engine`); `10×` AOG (`$1,000k`) → `T_alert* = 34` cycles (`$133.2k/engine`, `86.7%` savings vs reactive).

---

## 6. Monitoring, Maintenance & Reproducibility Recommendations

- **Drift & Regime Monitoring**: In any real-world adaptation, monitor Mahalanobis distance to training `KMeans` operating-regime centroids (`op_setting_1..3`), sensor dropout rates, and rolling empirical PI coverage; re-calibrate quantile models (e.g., split conformal prediction) whenever empirical coverage falls below `90%`.
- **Actionable Alert Policy**: Trigger shop-visit scheduling when **either** `RUL_pred <= T_alert*` (34 cycles under 5× AOG economics) **or** the lower 95% PI bound crosses a hard safety floor (e.g., `PI_low <= 10` cycles).
- **Reproducibility**: All seeds (`random_state=42`), thresholds, and hyperparameters are centralized in `configs/default.yaml`. Re-run `python main.py --stage all --dataset FD001` and `pytest -m assets` to verify bit-identical metrics and visual deliverables.

---

## 7. References

- Mitchell, M., Wu, S., Zaldivar, A., et al. (2019). *Model Cards for Model Reporting.* Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\* '19), pp. 220–229.
- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.* PHM08, Denver, CO.
