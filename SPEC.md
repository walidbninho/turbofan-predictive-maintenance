# SPEC — Turbofan Predictive Maintenance & Reliability Engineering (NASA C-MAPSS)

Status: v1.0 (11/12/2026). This file is the technical source of truth. Change it **before** changing direction.

## 1. Goal
A recruiter-ready, reproducible, **educational** PHM (Prognostics & Health Management) repository that:
1. Cleans and explains NASA C-MAPSS turbofan run-to-failure data.
2. Engineers physically interpretable degradation features and a Health Index (HI).
3. Performs classical reliability analysis (Weibull: R(t), F(t), h(t), B10/B50, MTTF).
4. Predicts Remaining Useful Life (RUL) with classical/ensemble scikit-learn models, leakage-free.
5. Visualizes **every step** with static figures and animated GIFs, presented in a flagship README.

Scope: **FD001 is the core deliverable.** FD002–FD004 benchmark is stretch (needs regime normalization).

## 2. Stack (aligned with CV)
| Purpose | Library |
|---|---|
| Data | NumPy, Pandas (+ PyArrow for parquet) |
| ML | Scikit-Learn (≥ 1.6) |
| Reliability/stats | SciPy (≥ 1.11, for `CensoredData`) |
| Viz | Matplotlib, Seaborn; GIFs via `matplotlib.animation.PillowWriter` (Pillow) |
| Config | PyYAML |
| Quality | pytest, ruff |
| Notebook | jupyter, nbconvert |

Python 3.14 (only version installed; launcher `py -3.14`). If a wheel is missing for 3.14, log it in `BLOCKERS.md`.
No deep learning, no gradient-boosting libraries outside scikit-learn.

## 3. Repository layout
```text
turbofan-predictive-maintenance/
├── .github/workflows/ci.yml        # ruff + pytest on push (uses synthetic fixture, no dataset download)
├── assets/
│   ├── plots/                      # PNG figures embedded in README (committed)
│   └── animations/                 # GIF animations (committed)
├── configs/default.yaml            # all constants
├── data/{raw,processed}/           # git-ignored
├── docs/                           # methodology.md, sensors.md, results.md
├── notebooks/01_end_to_end_phm_walkthrough.ipynb
├── reports/metrics/                # JSON/CSV metrics written by the pipeline (committed, small)
├── src/turbofan_pm/
│   ├── __init__.py
│   ├── config.py                   # loads YAML → dataclass
│   ├── data_loader.py              # download, checksum, parse, schema validation
│   ├── preprocessing.py            # RUL labels, sensor pruning, regime normalization
│   ├── features.py                 # rolling/EMA/slope, physical ratios, Health Index
│   ├── reliability.py              # Weibull fit, R/F/h, B-lives, MTTF, censored fit
│   ├── models.py                   # pipelines, GroupKFold CV, tuning, quantile model
│   ├── evaluation.py               # RMSE, MAE, R², NASA score, test-set protocol
│   ├── visualization/
│   │   ├── style.py
│   │   ├── plots.py                # static figures
│   │   └── animations.py           # GIF generators
│   └── cli.py                      # argparse entry point
├── tests/                          # unit + integration (synthetic fixture in conftest.py)
├── main.py                         # thin wrapper → turbofan_pm.cli
├── pyproject.toml                  # package metadata, deps, ruff + pytest config
├── requirements.txt                # pinned (pip freeze subset)
├── LICENSE                         # MIT
└── README.md
```
CLI: `python main.py --stage {download,prepare,reliability,train,evaluate,plots,animations,all} --dataset FD001`.

## 4. Data
**Source** (verified 11/12/2026):
- Primary: `https://data.nasa.gov/docs/legacy/CMAPSSData.zip`. Use **GET with a browser User-Agent**, because HEAD returns 403.
  Size 12,425,978 bytes, SHA256 `74BEF434A34DB25C7BF72E668EA4CD52AFE5F2CF8E44367C55A82BFD91A5A34F`.
- Fallback: Zenodo record 15346912 (`https://zenodo.org/records/15346912`); resolve the file link from the record API.
- Last resort: clear error message asking the user to place the zip in `data/raw/`.
- Zip is flat: `train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt`, `readme.txt`, `Damage Propagation Modeling.pdf`.

**Format**: whitespace-separated, no header, 26 columns:
`unit_id, cycle, op_setting_1..3, s1..s21` (strip trailing whitespace columns).

| Subset | Train units | Test units | Op. conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | HPC degradation |
| FD002 | 260 | 259 | 6 | HPC degradation |
| FD003 | 100 | 100 | 1 | HPC + Fan degradation |
| FD004 | 248 | 249 | 6 | HPC + Fan degradation |

**Verified FD001 facts** (tests should assert these):
- Train lifetimes: min 128, max 362, mean 206.3 cycles.
- Test trajectory lengths: min 31, max 303. True test RUL: min 7, max 145, **11 engines > 125**.
- Near-constant columns: op_setting_3, s1, s5, s10, s16, s18, s19 (σ = 0); s6 (2 distinct values, σ ≈ 0.0014).
  Prune with a **variance/σ threshold** (config), not `== 0`. op_setting_1/2 are noise in FD001, so drop them as features.

**Sensor map** (Saxena et al., 2008):
| Col | Symbol | Description | Unit | Subsystem |
|---|---|---|---|---|
| s1 | T2 | Fan inlet total temperature | °R | Fan/Inlet |
| s2 | T24 | LPC outlet total temperature | °R | LPC |
| s3 | T30 | HPC outlet total temperature | °R | HPC |
| s4 | T50 | LPT outlet total temperature | °R | LPT |
| s5 | P2 | Fan inlet pressure | psia | Fan/Inlet |
| s6 | P15 | Bypass-duct total pressure | psia | Bypass |
| s7 | P30 | HPC outlet total pressure | psia | HPC |
| s8 | Nf | Physical fan speed | rpm | Rotor speed |
| s9 | Nc | Physical core speed | rpm | Rotor speed |
| s10 | epr | Engine pressure ratio (P50/P2) | – | Overall |
| s11 | Ps30 | HPC outlet static pressure | psia | HPC |
| s12 | phi | Fuel flow / Ps30 | pps/psi | Combustor |
| s13 | NRf | Corrected fan speed | rpm | Rotor speed |
| s14 | NRc | Corrected core speed | rpm | Rotor speed |
| s15 | BPR | Bypass ratio | – | Bypass |
| s16 | farB | Burner fuel-air ratio | – | Combustor |
| s17 | htBleed | Bleed enthalpy | – | Bleed |
| s18 | Nf_dmd | Demanded fan speed | rpm | Control |
| s19 | PCNfR_dmd | Demanded corrected fan speed | rpm | Control |
| s20 | W31 | HPT coolant bleed | lbm/s | Turbine cooling |
| s21 | W32 | LPT coolant bleed | lbm/s | Turbine cooling |

## 5. Preprocessing
1. **Train RUL label**: `RUL = max_cycle(unit) - cycle`. Piecewise-linear target: `min(RUL, R_early)` with
   `R_early = 125` (config). Also keep uncapped RUL for plots.
2. **Test labels**: for each test unit, true RUL at the **last observed cycle** = value in `RUL_FD00x.txt`
   (row order = unit order). RUL at earlier cycle c = `RUL_last + (last_cycle − c)` (used only for tracking animation).
3. **Sensor pruning**: σ threshold computed on train only; list saved to `reports/metrics/selected_sensors.json`.
4. **Regime normalization (FD002/FD004)**: cluster `op_setting_1..3` (KMeans k=6, fitted on train, or rounding),
   z-score each sensor per regime with train statistics, **then** prune. FD001 = single regime (no-op).
5. Validate schema: no NaN, expected dtypes, unique `(unit_id, cycle)`, cycles contiguous from 1.

## 6. Feature engineering (per `unit_id`, causal only)
- Rolling mean and std for windows `[5, 15, 30]`, `min_periods=1`; EMA (`span` = same windows);
  rolling linear slope (window 15) as a degradation-rate feature.
- **Physical indicators** (only from non-constant sensors, labelled as *indicators*, not true efficiencies):
  - `T30/T24`: HPC temperature rise ratio
  - `T50/T30`: hot-section temperature ratio
  - `P30/Ps30`: HPC outlet total-to-static pressure ratio
  - `phi` is already fuel flow / Ps30 (kept as is)
  - `W31 + W32`: total turbine coolant bleed
  - **Not used on FD001**: `P30/P2` and `T24/T2` (P2 and T2 are constant, so these ratios carry no information).
- **Health Index (HI)**: PCA (1 component) on standardized selected sensors, **fitted on train only**. Orient the sign
  so HI decreases with cycles (correlation with RUL > 0), then min-max map to [1 healthy → 0 failure] using train
  early-life/end-of-life statistics. Clip to [0, 1]. Alternative to compare: linear regression of sensors on a
  linear 1→0 HI target. Document which one is used and why.

## 7. Reliability analysis (`reliability.py`)
- Data: train lifetimes (100 complete failures for FD001).
- 2-parameter Weibull MLE: `scipy.stats.weibull_min.fit(ttf, floc=0)` → `c = β` (shape), `scale = η`.
- Functions: R(t) = exp(−(t/η)^β), F(t) = 1 − R(t), h(t) = (β/η)(t/η)^(β−1).
- B-lives: `B_p = η·(−ln(1−p))^(1/β)` for p = 0.10, 0.50.
- **MTTF** (non-repairable, so *not* MTBF) = η·Γ(1 + 1/β).
- Uncertainty: bootstrap (1,000 resamples) 90% CI on β, η, B10, MTTF.
- Goodness of fit: Weibull probability plot (median ranks, Bernard's approximation) + KS statistic (labelled approximate,
  since parameters are estimated).
- **Censored extension**: test units are right-censored at their last observed cycle. Fit with
  `scipy.stats.CensoredData` and compare with the complete-data fit. Never treat test units as failures.
- Caveat in docs: C-MAPSS lifetimes are simulated (random initial wear), so the analysis is methodological.

## 8. Modelling & evaluation
- Input: one row per (unit, cycle) with engineered features. Target: capped RUL.
- CV: `GroupKFold(n_splits=5)` on `unit_id`. All transformations inside `sklearn.pipeline.Pipeline`.
- Models: `DummyRegressor` (baseline), `Ridge`, `SVR` (RBF, on a subsample if > 3 min), `RandomForestRegressor`,
  `GradientBoostingRegressor`, `HistGradientBoostingRegressor`.
- Tuning: `RandomizedSearchCV` (≤ 30 iterations, grouped CV) on the 2 best models only.
- **Test protocol (official)**: predict at the last cycle of each test unit and compare to `RUL_FD00x.txt`.
  Report metrics against (a) the true RUL and (b) the true RUL capped at 125 (stated explicitly in tables).
- Metrics: RMSE, MAE, R², **NASA PHM08 score**, with d = RUL_pred − RUL_true:
  `s = Σ exp(−d/13) − 1` if d < 0 (early) ; `exp(d/10) − 1` if d ≥ 0 (late, penalized more).
- **Prediction interval**: `GradientBoostingRegressor(loss="quantile", alpha=0.025 / 0.975)`. Report empirical
  coverage on test (target ≈ 95%). Call it a *prediction interval*, not a confidence band.
- Interpretability: permutation importance (on validation folds) + impurity importance, grouped by subsystem (§4 table).
- Indicative target (literature, FD001 classical ML): test RMSE ≈ 15–20 cycles. This is a sanity check, not a promise.
  Report whatever the run gives.
- Persist: `reports/metrics/{cv_results.csv, test_metrics.json, weibull.json}`; models saved with `joblib` in
  `models/` (git-ignored).

## 9. Visual deliverables
Static (`assets/plots/`, 150–200 DPI):
1. `01_sensor_overview.png`: per-sensor σ (pruned ones greyed) + correlation with RUL.
2. `02_degradation_trajectories.png`: selected sensors vs cycles-to-failure for all units, with mean trend and R_early knee.
3. `03_rul_target_piecewise.png`: linear vs piecewise-linear RUL target.
4. `04_health_index.png`: HI(t) for all train units + distribution at failure.
5. `05_weibull_reliability.png`: probability plot, R(t) with B10/B50/MTTF markers, h(t) (β > 1 = wear-out).
6. `06_cv_model_benchmark.png`: RMSE/MAE/NASA score ± std over folds, plus training time.
7. `07_test_parity_residuals.png`: predicted vs true RUL, with early/late zones shaded, plus residual histogram.
8. `08_feature_importance_subsystem.png`: importance coloured by subsystem.
9. `09_prediction_intervals.png`: test units sorted by true RUL with 95% PI.

Animations (`assets/animations/`, ≤ 8 MB each):
1. `01_data_cleaning.gif`: raw noisy sensor, then constant sensors removed, then rolling/EMA smoothing, then RUL capping.
2. `02_learning_curve.gif`: GB staged predictions; train vs validation RMSE over boosting iterations (under/over-fitting).
3. `03_engine_rul_tracking.gif`: one test engine cycle by cycle, with HI gauge, predicted RUL and PI vs true RUL, and a
   "SCHEDULE SHOP VISIT" alert when predicted RUL < threshold (config, e.g. 30 cycles).
4. (stretch) `04_weibull_fleet.gif`: survival curve emerging as engines fail one by one.

## 10. Tests (minimum)
- Loader: shapes, 26 columns, FD001 unit counts, verified facts from §4.
- Labels: RUL monotonic decreasing per unit, cap respected, test RUL mapping correct.
- **Leakage**: no `unit_id` shared between train/validation folds; scaler is fitted inside the pipeline; rolling
  features at cycle c depend only on cycles ≤ c (property test: truncating future rows must not change past features).
- Reliability: on synthetic Weibull samples (β=2.5, η=200, n=5000), fit recovers parameters within 5%; MTTF formula.
- NASA score: hand-computed examples (d = −13 gives e−1; d = 10 gives e−1; d = 0 gives 0).
- Assets: every file in §9 exists, non-empty, within size limits (marked `@pytest.mark.assets`, run after pipeline).
- CI uses a small **synthetic fixture** (no network).

## 11. Definition of Done (v1)
- `python main.py --stage all --dataset FD001` runs end-to-end from a fresh clone (after download) on Windows.
- `ruff check` clean, `pytest` green, CI green on GitHub.
- All §9 figures (1–9) and GIFs (1–3) generated and embedded in README.
- README: badges, summary, Mermaid pipeline diagram, educational sections, **real** metrics tables, reproduce
  instructions, limitations, references (Saxena et al. 2008, PHM08).
- Executed notebook committed. Public GitHub repo with topics, pushed `main`.

## 12. Decision log
| # | Decision | Reason |
|---|---|---|
| D1 | FD001 core, FD002–4 stretch | Single regime makes it explainable; multi-regime needs extra normalization |
| D2 | R_early = 125 | Literature convention; min train life (128) > 125 |
| D3 | No DL | Align with CV stack; explainability |
| D4 | MTTF instead of MTBF | Non-repairable failure-to-retirement data |
| D5 | GIF ≤ 8 MB, PNG ≤ 200 DPI | README load time on GitHub |
| D6 | `src/turbofan_pm` package | Avoid importing a package named `src` |
| D7 | `gh` CLI instead of GitHub MCP | Already authenticated, fewer moving parts |
| D8 | GitHub repo private until T7.2 | Avoid exposing an unfinished repo; flip to public at publish |
| D9 | Ridge Regression HI over PCA HI | Outperforms PCA on FD001 train (Spearman 0.803 vs 0.765), unseen test last-cycle (0.832 vs 0.801), monotonicity (0.932 vs 0.925), and step smoothness (0.043 vs 0.047) while remaining linear, interpretable, and train-only |
