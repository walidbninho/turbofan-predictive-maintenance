# TASKS — Backlog

Legend: `[ ]` todo · `[x]` done (add a one-line result) · `[!]` blocked (see BLOCKERS.md)
Rule: one task at a time, in order, verification gate before each commit (see AGENTS.md §4).
Shortcut: `PY = .\.venv\Scripts\python.exe`

## Phase 0: Bootstrap (branch `feat/bootstrap`)
- [x] **T0.1 Git init** — done 11/12/2026: repo initialised, private GitHub remote `origin` created and pushed;
  full dataset (FD001–FD004, SHA256 verified) extracted in `data/raw/` (git-ignored).: `git init -b main`; `.gitignore` (Python, `.venv/`, `data/raw/`, `data/processed/`, `models/`,
  `.ipynb_checkpoints/`, `.ruff_cache/`, `Overnight Autonomous AI Coding.txt`, `PROMPT_DEMARRAGE.md`).
  First commit: `chore: project brief (AGENTS, SPEC, TASKS)`.
  *Accept*: `git status` clean; `git check-ignore "Overnight Autonomous AI Coding.txt"` matches.
- [x] **T0.2 Environment** — done 11/12/2026: `.venv` (Python 3.14.7), `pyproject.toml` + pinned `requirements.txt` (`scikit-learn==1.10.0`, `scipy==1.18.1`, `pandas==3.1.2`, `numpy==2.5.5`), editable `turbofan_pm` installed and verified.: `py -3.14 -m venv .venv`; install deps from SPEC §2; write `pyproject.toml`
  (package `turbofan_pm`, src-layout, ruff + pytest config) and pinned `requirements.txt`; `pip install -e .`.
  *Accept*: `PY -c "import turbofan_pm, sklearn, scipy, pandas; print(sklearn.__version__)"` works.
- [x] **T0.3 Skeleton** — done 11/12/2026: directory tree, `configs/default.yaml` (all SPEC constants + 21-sensor metadata), `config.py`, `cli.py` + `main.py`, MIT `LICENSE`, synthetic 5-unit fixture & 6 unit tests green.: folders from SPEC §3, `configs/default.yaml`, `config.py`, `cli.py` + `main.py` (stages stubbed),
  `LICENSE` (MIT, Walid), `tests/conftest.py` with a synthetic C-MAPSS-like fixture (5 units, 26 cols).
  *Accept*: `PY main.py --help` lists stages; `pytest` green; `ruff check` clean.
- [!] **T0.4 CI** — workflow written & YAML-validated on local branch `feat/ci-workflow` (`9f8b69c`); isolated from `main` push because `gh` keyring OAuth lacks `workflow` scope (see `BLOCKERS.md`).: `.github/workflows/ci.yml` (Python 3.12 + 3.14 matrix if wheels allow, ruff + pytest, no network).
  *Accept*: YAML valid; tests do not touch the network.

## Phase 1: Data (branch `feat/data`)
- [x] **T1.1 Download** — done 13/12/2026: `data_loader.download_dataset()` + `--stage download` wired (GET+UA, SHA256 check, Zenodo API fallback, manual-placement error, idempotent skip verified on 2 runs; 4 offline unit tests green).: `data_loader.download()` with GET + User-Agent, SHA256 check, Zenodo fallback,
  manual-placement message, idempotent (skip if checksum ok).
  *Accept*: `PY main.py --stage download` creates the 12 txt files in `data/raw/`; second run skips.
- [x] **T1.2 Parse & validate** — done 13/12/2026: `load_subset()` + `validate_cmapss_frame()` implemented; FD001 verified (100 train units, lifetimes 128–362, mean 206.31; 100 test units, lengths 31–303; true RUL 7–145, 11 units > 125; 14 tests green).: `load_subset("FD001")` returns train/test/rul DataFrames with named columns; schema checks.
  *Accept*: tests assert the verified FD001 facts (SPEC §4).
- [x] **T1.3 Labels** — done 13/12/2026: `add_train_rul()`, `map_test_last_cycle_rul()`, and `add_test_rul_trajectories()` implemented in `preprocessing.py` (`R_early=125`); 3 unit tests verify monotonicity, cap, and exact mapping (17 tests green).: train RUL (raw + capped), test last-cycle RUL mapping, full test RUL trajectories.
  *Accept*: tests for monotonicity, cap, mapping.
- [x] **T1.4 Pruning & regimes** — done 13/12/2026: `RegimeNormalizer` (no-op on FD001/FD003, KMeans k=6 on FD002/FD004), `SensorPruner` (train-fitted σ=0.01), and `--stage prepare` wired; FD001 selects 14 informative sensors (`s2,s3,s4,s7,s8,s9,s11,s12,s13,s14,s15,s17,s20,s21`), prunes 7 (`s1,s5,s6,s10,s16,s18,s19`) + `op_setting_1..3`; saved `reports/metrics/selected_sensors.json` and processed parquets (22 tests green).: σ-threshold pruning (train-fitted), regime normalizer class (no-op on FD001,
  KMeans on FD002/4). Save `selected_sensors.json`.
  *Accept*: FD001 prunes exactly op3, s1, s5, s6, s10, s16, s18, s19 (+ op1/op2 excluded as features).
- [x] **T1.5 Plots 01–03** — done 13/12/2026: `visualization/style.py` (aerospace colorblind-safe theme, subsystem palette, 150–180 DPI PNG exporter) + `plots.py` + `--stage plots` wired; visually inspected all 3 PNGs (zero text overlap, units & captions verified): `01_sensor_overview.png` (293.6 KB: log-scale σ + Spearman/Pearson RUL correlations, 14 retained vs 7 pruned), `02_degradation_trajectories.png` (1083.6 KB: 2×3 grid of Ps30/T50/phi/P30/BPR/W32 aligned to failure with fleet mean ±1σ & R_early=125 knee), `03_rul_target_piecewise.png` (216.7 KB: linear vs capped RUL for Units 39/79/69 + train lifetime histogram); 24 unit tests + 1 assets test green.: sensor overview, degradation trajectories, piecewise RUL target.
  *Accept*: files exist, sizes ok, visually checked (open the PNG and describe it in the task note).

## Phase 2: Features & Health Index (branch `feat/features`)
- [x] **T2.1 Rolling features** — done 13/12/2026: `add_rolling_features()` in `features.py` computes causal per-unit rolling mean/std (`w=[5,15,30]`, `min_periods=1`), EMA (`adjust=False`), and vectorized OLS rolling slope (`w=15`, `min_periods=2`) with zero leakage (truncation property test passes to `1e-12` across cutoffs 1–95; 32 tests green).: rolling mean/std, EMA, slope per unit, causal.
  *Accept*: property test (truncating future rows leaves past features unchanged).
- [x] **T2.2 Physical indicators** — done 13/12/2026: `add_physical_indicators()` computes 4 non-constant thermodynamic/bleed indicators (`hpc_temp_ratio` T30/T24, `hot_section_temp_ratio` T50/T30, `hpc_pressure_ratio` P30/Ps30, `total_coolant_bleed` W31+W32; omits P30/P2 & T24/T2) with zero-division guard and graceful missing-sensor handling (34 tests green).: ratios from SPEC §6 (no P30/P2, no T24/T2 on FD001), with docstrings citing sensors.
- [x] **T2.3 Health Index** — done 13/12/2026: `HealthIndexTransformer` (PCA & Ridge regression modes, train-only fit, `[0, 1]` bounded, sign-oriented) + `engineer_features()` wired into `--stage prepare` (159 features -> `train/test_features_FD001.parquet`); Ridge HI selected over PCA (D9 in SPEC §12: train Spearman `0.8031` vs `0.7647`, test last-cycle `0.8320` vs `0.8005`, monotonicity `0.9316` vs `0.9250`); saved `reports/metrics/health_index_comparison.json` (38 tests green).: sklearn-compatible transformer (fit on train), sign orientation, [1→0] mapping; compare PCA vs
  regression HI (Spearman correlation with RUL) and record the choice in SPEC §12.
- [x] **T2.4 Plot 04 + GIF 01** — done 13/12/2026: `plot_health_index()` (`04_health_index.png`, 613.3 KB, visually inspected: 100 train HI trajectories + fleet mean ±1σ + Units 39/79/69 highlighted, clear early-life `0.68±0.11` vs failure `0.01±0.03` separation) and `animate_data_cleaning()` (`01_data_cleaning.gif`, 2.22 MB, 855×468 px, 101 frames @ 12 FPS, `loop=0`, 4 titled pipeline stages) wired into `--stage plots` / `--stage animations` (39 unit tests + 1 assets test green). (data cleaning animation).
  *Accept*: GIF ≤ 8 MB, loops, ≥ 4 clearly titled stages.

## Phase 3: Reliability (branch `feat/reliability`)
- [x] **T3.1 Weibull core** — done 13/12/2026: `reliability.py` implements 2-parameter Weibull MLE (`floc=0`), `reliability_R`, `cdf_F`, `hazard_h`, `b_life` (B10/B50), and `mttf = eta * Gamma(1 + 1/beta)` (non-repairable); SPEC §10 synthetic recovery test (`n=5000`, β=2.5, η=200, seed 42) recovers β and η within 5% (42 tests green).: fit (floc=0), R, F, h, B10/B50, MTTF; synthetic-recovery test.
- [x] **T3.2 Bootstrap CI + KS + probability plot data** — done 13/12/2026: added seeded `bootstrap_weibull_ci()` (90% percentile CIs for β, η, B10, B50, MTTF + pointwise `R(t)` band), approximate `ks_goodness_of_fit()`, and `weibull_probability_plot_data()` (Bernard median ranks + MLE line + `R^2`); 2 new unit tests verify bracketing, seed reproducibility, rank bounds, and KS output (44 tests green). (Bernard median ranks).
- [x] **T3.3 Censored fit** — done 13/12/2026: `fit_weibull_censored()` uses `scipy.stats.CensoredData(uncensored=..., right=...)` (`floc=0`) + `compare_complete_vs_censored()`; unit test verifies recovery under non-informative right-censoring and confirms censored MLE exceeds naive failure-treated η/MTTF (45 tests green). with `scipy.stats.CensoredData` using test units as right-censored; compare to complete fit.
- [x] **T3.4 Plot 05** — done 13/12/2026: wired `--stage reliability` and `plot_weibull_reliability()` into `--stage plots`; FD001 complete-data Weibull MLE (`N=100` failures): β=4.41 [90% CI 4.01–5.22], η=225.0 [215.7–233.9], B10=135.1 [128.1–144.4], B50=207.1 [199.7–215.0], MTTF=205.1 [197.5–213.2] cyc (approx. KS D=0.157, p=0.013; prob-plot R²=0.854); combined right-censored fit (`N=100+100`): β=4.82, η=236.6, B10=148.4, B50=219.3, MTTF=216.8 cyc; β = 4.41 > 1 confirms a pronounced **wear-out** regime (monotonically increasing hazard rate h(t), motivating predictive maintenance); saved `reports/metrics/weibull.json` & `assets/plots/05_weibull_reliability.png` (331.1 KB, visually inspected: zero overlap, clean annotations/units; 46 unit + 1 assets tests green). + `reports/metrics/weibull.json` (β, η, B10, B50, MTTF + CIs).
  *Accept*: β > 1 interpreted in the note (wear-out), numbers come from the run.

## Phase 4: Modelling (branch `feat/models`)
- [x] **T4.1 Metrics** — done 13/12/2026: `evaluation.py` implements `rmse`, `mae`, `r2`, official asymmetric `nasa_phm08_score`, `compute_all_metrics`, and `evaluate_test_last_cycle` (both uncapped & capped `R_early=125` with `<0` clipping); 4 new unit tests verify SPEC §10 hand-computed NASA examples (`d=-13 -> e-1`, `d=+10 -> e-1`, `d=0 -> 0`, late > early penalty) and last-cycle protocol (50 tests green).: RMSE, MAE, R², NASA score (+ hand-computed tests from SPEC §10).
- [x] **T4.2 CV benchmark** — done 13/12/2026: 6 leakage-free `Pipeline` models evaluated with 5-fold `GroupKFold(unit_id)` on FD001 (159 features); top-3 by CV RMSE: `Ridge` (`14.53±1.01`, R² `0.878`, NASA `13,208`, 0.29s), `SVR_RBF` (`15.20±0.72`, R² `0.867`, NASA `48,751`, 4.70s, 5k rows/fold), `HistGradientBoosting` (`15.40±0.55`, R² `0.863`, NASA `20,527`, 6.42s), vs `GradientBoosting` (`15.64±0.64`), `RandomForest` (`16.71±0.64`), `DummyMean` (`41.67±0.00`); saved `reports/metrics/cv_results.csv`; anti-leakage tests (zero `unit_id` overlap + in-pipeline `StandardScaler`) pass (53 tests green).: 6 models with GroupKFold(5) pipelines; `cv_results.csv` (mean ± std, fit time).
  *Accept*: leakage test (no shared unit_id across folds) passes.
- [x] **T4.3 Tuning** — done 13/12/2026: grouped `RandomizedSearchCV` (`n_iter=20`, 5-fold `GroupKFold`) tuned top-2 models (`Ridge` & `HistGradientBoosting`); `Ridge` (`alpha=0.863`) wins with CV RMSE `14.53±1.01`, R² `0.878`, NASA `13,207`; `HistGradientBoosting` improved CV RMSE `15.40 -> 15.19±0.66` & NASA `20,527 -> 19,100`; refitted winner saved to `models/best_model_FD001.joblib` (git-ignored) and results to `reports/metrics/tuning_results.json` (54 tests green).: RandomizedSearchCV (≤ 30 iters, grouped) on the top-2 models; save best params.
- [x] **T4.4 Test evaluation** — done 13/12/2026: wired `--stage train` & `--stage evaluate` in `cli.py`; evaluated tuned `Ridge` (`alpha=0.863`) on all 100 FD001 test engines (last cycle, `<0` clipped): **Uncapped** RMSE `15.19`, MAE `12.39`, R² `0.866`, NASA `323.7`; **Capped (`<=125`)** RMSE `13.93`, MAE `11.38`, R² `0.879`, NASA `288.7` (11 units > 125); saved `reports/metrics/test_metrics.json` & `test_predictions_FD001.csv` (54 tests green).: official last-cycle protocol, metrics vs true RUL and vs capped RUL → `test_metrics.json`.
- [x] **T4.5 Quantile model** — done 13/12/2026: trained 2.5%/97.5% `GradientBoostingRegressor(loss="quantile")` PI models (`19.3s`, saved `models/quantile_models_FD001.joblib`, monotonic & `>=0` clipped); FD001 test empirical 95% PI coverage = **91.0% (91/100)** vs capped RUL and **80.0% (80/100)** vs uncapped RUL (gap = the 11 units > `R_early=125`), mean width `57.6` cycles; recorded in `test_metrics.json` & `test_predictions_FD001.csv`; synthetic PI unit test passes (55 tests green).: 2.5% / 97.5% GB models; empirical PI coverage on test.
- [x] **T4.6 Importance** — done 13/12/2026: `compute_feature_importance()` computes 5-fold grouped validation permutation importance (`n_repeats=5`) for tuned `Ridge` + reference `RandomForest` impurity importance, mapped to SPEC §4 subsystems; top subsystems: **Rotor speed** `23.0%` & **HPC** `19.1%` (permutation) / **HPC** `27.8%` & **LPT** `19.6%` (tree impurity, matching FD001 HPC degradation fault mode), with `health_index` alone accounting for `4.4%` perm / `9.1%` impurity; saved `reports/metrics/feature_importance_FD001.json` (57 tests green).: permutation + impurity, grouped by subsystem.
- [x] **T4.7 Plots 06–09 + GIF 02** — done 13/12/2026: generated & visually inspected all 4 PNGs (zero text overlap, units & captions verified): `06_cv_model_benchmark.png` (`225.9 KB`), `07_test_parity_residuals.png` (`226.2 KB`), `08_feature_importance_subsystem.png` (`203.9 KB`), `09_prediction_intervals.png` (`289.8 KB`), plus `02_learning_curve.gif` (`0.53 MB`, `855×468 px`, 52 frames @ 12 FPS, `loop=0`, grouped split best val RMSE `13.40` @ iter 277); updated `tests/test_plots.py` for Plots 01–09 & GIFs 01–02 (58 unit + 1 assets tests green). (learning curve over boosting stages).

## Phase 5: Prognostics demo (branch `feat/demo`)
- [x] **T5.1 GIF 03** — done 13/12/2026: `generate_engine_rul_tracking_gif()` wired into `--stage animations` for FD001 Test Unit 81 (213 cycles, final true RUL `8` / pred `0.0`, `SCHEDULE SHOP VISIT` alert triggered at cycle `190` vs true `191`); saved `assets/animations/03_engine_rul_tracking.gif` (`1.52 MB`, `855×486 px`, 66 optimized frames @ 12 FPS, `loop=0`, keyframes visually verified with zero text overlap); added `tests/test_assets.py` covering all 9 PNGs + 3 GIFs + metrics (58 unit + 3 asset tests green).: engine RUL tracking dashboard (pick a test engine with a long trajectory; HI gauge, RUL ± PI,
  true RUL, alert threshold from config).
- [x] **T5.2 `--stage all`** — done 13/12/2026: added per-stage & total wall-clock timing logger + `reports/metrics/pipeline_timing_FD001.json` in `cli.py`; verified full end-to-end run from clean `data/processed/` (`944.04s` total: `download` `0.01s`, `prepare` `1.26s`, `reliability` `3.61s`, `train` `849.90s`, `evaluate` `12.97s`, `plots` `6.70s`, `animations` `69.61s`); 100% seed-reproducible metrics (`test_metrics.json` & `weibull.json` zero diff); `ruff check` + 58 unit + 3 asset tests green.: full pipeline end-to-end from clean `data/processed`, with timing log.
  *Accept*: completes without error; assets test (`pytest -m assets`) green.

## Phase 6: Documentation (branch `feat/docs`)
- [x] **T6.1 Notebook** — done 13/12/2026: built & executed `notebooks/01_end_to_end_phm_walkthrough.ipynb` (20 cells: 8 markdown + 12 code, 5 embedded inline Matplotlib charts, 0 errors, `9.61s` via `nbconvert --execute --inplace`, importing exclusively from `turbofan_pm`, live test inference verified against `test_metrics.json` to `1e-6`, Engine `#81` alert at cycle `190`).: `01_end_to_end_phm_walkthrough.ipynb` importing `turbofan_pm`, educational markdown between
  steps; executed with `jupyter nbconvert --to notebook --execute --inplace`.
- [x] **T6.2 docs/** — done 13/12/2026: authored `docs/methodology.md` (LaTeX equations for RUL cap, causal rolling/EMA/OLS slope, Ridge vs PCA HI D9, 2-param Weibull MLE complete & censored, MTTF vs MTBF, Bernard ranks, NASA PHM08 score, 95% quantile PI, anti-leakage `GroupKFold`), `docs/sensors.md` (complete 21-sensor Saxena table with exact FD001 σ/correlations + 4 physical indicators + P30/P2 & T24/T2 exclusion), and `docs/results.md` (all persisted metrics tables + 11-unit PI cap analysis + 944.04s timing breakdown).: `methodology.md` (equations: RUL cap, NASA score, Weibull, HI), `sensors.md`, `results.md`.
- [ ] **T6.3 README**: badges, 3-line pitch, hero GIF (03), Mermaid pipeline, sections Data → Cleaning → Features/HI →
  Reliability → ML benchmark → Prognostics demo, real metrics tables, reproduce steps (Windows + Linux),
  project structure, limitations, references.
  *Accept*: every image link resolves (script check); no metric absent from `reports/metrics/`.

## Phase 7: Publish (on `main`)
- [ ] **T7.1 Final gate**: merge all branches into `main`, `ruff` + full `pytest` (incl. assets) green, `git log` clean.
- [ ] **T7.2 GitHub**: `git push origin main`; `gh repo edit --visibility public --accept-visibility-change-consequences
  --description "Aerospace PHM: NASA C-MAPSS RUL prediction & Weibull reliability with scikit-learn"`; then
  `gh repo edit --add-topic predictive-maintenance,aerospace-engineering,nasa-cmapss,reliability-engineering,scikit-learn,prognostics,remaining-useful-life`.
  *Accept*: `gh repo view --web` URL printed; CI run green (`gh run list`).

## Stretch (only after Phase 7)
- [ ] S1 FD002–FD004 benchmark with regime normalization (results table + plot).
- [ ] S2 GIF 04: Weibull fleet survival animation.
- [ ] S3 Streamlit dashboard (`app/streamlit_app.py`) replaying the tracking demo (optional dependency).
- [ ] S4 Maintenance cost model: optimal alert threshold vs cost of early/late maintenance.
- [ ] S5 Model card (`docs/model_card.md`).
