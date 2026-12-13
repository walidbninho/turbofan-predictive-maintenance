# Engineering Methodology — Turbofan PHM & Reliability Analysis

This document specifies the mathematical definitions, statistical estimators, and anti-leakage
protocols implemented in `src/turbofan_pm/`. All constants are configured in
[`configs/default.yaml`](../configs/default.yaml).

---

## 1. Remaining Useful Life (RUL) Formulation

### 1.1 Run-to-Failure Training Target (Piecewise-Linear Cap)

For a training engine $i$ observed over operating cycles $t \in \{1, 2, \dots, T_i\}$, where $T_i$
is its failure cycle, the uncapped Remaining Useful Life is:

$$\text{RUL}_{\text{raw}}(i, t) = T_i - t$$

Early in an engine's service life, component wear is physically negligible and indistinguishable
from sensor measurement noise. Training a regressor to predict $\text{RUL} = 300$ vs $200$ from
identical healthy sensor signatures introduces high-variance label noise. Following standard
C-MAPSS PHM practice (Heimes, 2008), we apply a **piecewise-linear degradation cap** at
$R_{\text{early}} = 125$ cycles (note that the shortest FD001 training lifetime is $128 > 125$):

$$\text{RUL}_{\text{capped}}(i, t) = \min\!\big(T_i - t,\; R_{\text{early}}\big)$$

### 1.2 Official Test-Set Evaluation Protocol

Test engines in NASA C-MAPSS are **right-censored**: sensor histories terminate at an engine's
last observed cycle $L_j$ prior to failure, and `RUL_FD00x.txt` supplies the true remaining life
$y_j = \text{RUL}_{\text{true}}(j, L_j)$ at that final cycle.

- **Official benchmark metrics** are computed strictly on the **last observed cycle** $L_j$ of
  each test engine ($N = 100$ for FD001), with negative predictions clipped at zero
  ($\widehat{y}_j = \max(\widehat{\text{RUL}}_j, 0)$).
- Because $11$ of the $100$ FD001 test engines have $y_j > 125$ (up to $145$ cycles) while models
  are trained on $\text{RUL}_{\text{capped}} \le 125$, we report every test metric against **both**:
  1. **Uncapped true RUL** ($y_j$), and
  2. **Capped true RUL** ($\min(y_j, 125)$).
- For cycle-by-cycle prognostics visualization only (e.g., Test Engine `#81`), true RUL at
  earlier cycles $t \le L_j$ is reconstructed as $\text{RUL}_{\text{raw}}(j, t) = y_j + (L_j - t)$.

---

## 2. Causal Feature Engineering

Every temporal feature is computed **per `unit_id`** using strictly **causal** operations
(`min_periods=1`, never `center=True`, never backward-filled). A dedicated property test
(`tests/test_features.py`) verifies that truncating future cycles $t > c$ leaves all engineered
features at cycles $\le c$ unchanged to floating-point precision ($10^{-12}$).

For each of the $14$ retained sensors $x_{i,t}$ on unit $i$ and windows $W \in \{5, 15, 30\}$:

- **Causal Rolling Mean & Standard Deviation** (sample std with `ddof=1`, $0$ at $t=1$):
  $$\mu_{W}(t) = \frac{1}{k}\sum_{\tau=t-k+1}^{t} x_{\tau}, \qquad \sigma_{W}(t) = \sqrt{\frac{1}{k-1}\sum_{\tau=t-k+1}^{t}\big(x_{\tau} - \mu_{W}(t)\big)^2}, \qquad k = \min(t, W)$$

- **Exponentially Weighted Moving Average (EMA)** (`adjust=False`, smoothing factor $\alpha = \frac{2}{W + 1}$):
  $$\text{EMA}_{W}(1) = x_1, \qquad \text{EMA}_{W}(t) = \alpha\, x_t + (1 - \alpha)\,\text{EMA}_{W}(t-1)$$

- **Causal Rolling OLS Degradation Slope** ($W_s = 15$, `min_periods=2`, $0$ at $t=1$):
  Over the last $k = \min(t, 15)$ points indexed by local time $u \in \{0, 1, \dots, k-1\}$, the
  ordinary least-squares degradation rate is:
  $$\hat{b}_{15}(t) = \frac{\sum_{u=0}^{k-1}(u - \bar{u})(x_{t-k+1+u} - \bar{x})}{\sum_{u=0}^{k-1}(u - \bar{u})^2}$$

Combined with the $14$ raw selected sensors, $4$ physical indicators (see [`sensors.md`](sensors.md)),
and $1$ Health Index, the feature matrix contains $14 \times (1 + 3\times 3 + 1) + 4 + 1 = 159$ features.

---

## 3. Health Index (HI) Construction — Ridge vs PCA (Decision D9)

A **Health Index** compresses multivariate sensor trajectories into a single monotonic degradation
indicator $\text{HI}(t) \in [0, 1]$, where $1$ denotes a healthy engine and $0$ denotes imminent
failure. Both candidate methods are fitted **exclusively on the training set** using standardized
selected sensors:

1. **PCA Health Index (unsupervised)**: first principal component $\text{PC}_1(t)$ of the
   standardized sensor matrix, sign-oriented so $\text{Corr}(\text{PC}_1, \text{RUL}_{\text{train}}) > 0$.
2. **Ridge Regression Health Index (supervised, selected — Decision D9)**: $\ell_2$-regularized
   linear regression (`Ridge(alpha=1.0)`) fitted on standardized training sensors against a
   unit-normalized linear health target $h_{\text{target}}(i, t) = \text{RUL}_{\text{raw}}(i, t) / (T_i - 1) \in [0, 1]$.

Raw scores $z(t)$ are mapped onto $[0, 1]$ using training-set 1st and 99th percentiles
$(q_{0.01}, q_{0.99})$ and clipped:

$$\text{HI}(t) = \text{clip}\!\left(\frac{z(t) - q_{0.01}}{q_{0.99} - q_{0.01}},\; 0,\; 1\right)$$

**Why Ridge HI over PCA HI (`D9`)**: On FD001, Ridge HI remains linear, interpretable, and
train-only while outperforming PCA HI on train Spearman correlation (`0.8031` vs `0.7647`),
unseen test last-cycle Spearman correlation (`0.8320` vs `0.8005`), mean per-unit monotonicity
(`0.9316` vs `0.9250`), and step-to-step smoothness (`0.0432` vs `0.0475`).

---

## 4. Classical Reliability Engineering — 2-Parameter Weibull Analysis

### 4.1 Parametric Functions & Non-Repairable Lifetime Metric (MTTF vs MTBF)

Given engine time-to-failure $T > 0$, the **2-parameter Weibull distribution** (location fixed at
$\gamma = 0$, i.e. `floc=0`) is parameterized by shape $\beta > 0$ and scale (characteristic life)
$\eta > 0$:

- **Reliability (Survival) Function**:
  $$R(t) = P(T > t) = \exp\!\left(-\left(\frac{t}{\eta}\right)^{\beta}\right)$$
- **Cumulative Failure Distribution (Unreliability)**:
  $$F(t) = 1 - R(t) = 1 - \exp\!\left(-\left(\frac{t}{\eta}\right)^{\beta}\right)$$
- **Hazard Rate (Instantaneous Failure Rate)**:
  $$h(t) = \frac{f(t)}{R(t)} = \frac{\beta}{\eta}\left(\frac{t}{\eta}\right)^{\beta - 1}$$
  - $\beta < 1$: infant mortality (decreasing hazard),
  - $\beta = 1$: random/constant failure rate (exponential),
  - $\beta > 1$: **wear-out** (monotonically increasing hazard — justifies condition-based / predictive maintenance).
- **$B_p$ Life** (cycle by which $100p\%$ of the fleet has failed):
  $$B_p = \eta\,\big(-\ln(1 - p)\big)^{1/\beta} \qquad (p \in \{0.10, 0.50\})$$
- **Mean Time To Failure (MTTF)**:
  $$\text{MTTF} = \mathbb{E}[T] = \eta\,\Gamma\!\left(1 + \frac{1}{\beta}\right)$$

> **Why MTTF and NOT MTBF?** NASA C-MAPSS trajectories represent **non-repairable** run-to-failure
> cycles until engine retirement/overhaul. *Mean Time Between Failures* (MTBF) applies strictly to
> repairable systems returned to service after failure; reporting MTTF is the correct aerospace
> reliability convention (Decision `D4`).

### 4.2 Complete vs Right-Censored Maximum Likelihood Estimation

- **Complete MLE** (`N = 100` FD001 training failures): maximizes
  $\ell(\beta, \eta) = \sum_{i=1}^{N} \ln f(T_i; \beta, \eta)$ via `scipy.stats.weibull_min.fit(ttf, floc=0)`.
- **Right-Censored MLE** (`N = 100` train failures + `100` right-censored test survivors): test
  units have survived to cycle $L_j$ without failing, contributing survival probability $R(L_j)$
  rather than failure density $f(L_j)$:
  $$\ell_{\text{cens}}(\beta, \eta) = \sum_{i \in \text{fail}} \ln f(T_i; \beta, \eta) + \sum_{j \in \text{cens}} \ln R(L_j; \beta, \eta)$$
  implemented via `scipy.stats.CensoredData(uncensored=train_ttf, right=test_lengths)`. Test units
  are **never** treated as failures, which would downward-bias $\eta$ and $\text{MTTF}$.

### 4.3 Uncertainty Quantification & Goodness of Fit

- **Bootstrap Confidence Intervals**: non-parametric percentile bootstrap ($B = 1{,}000$ resamples,
  `seed=42`) produces 90% CIs for $\beta, \eta, B_{10}, B_{50}, \text{MTTF}$ and pointwise $R(t)$ bands.
- **Weibull Probability Plot (Bernard's Median Ranks)**: for sorted failure times
  $t_{(1)} \le \dots \le t_{(n)}$, empirical unreliability is estimated via Bernard's approximation:
  $$\hat{F}_i = \frac{i - 0.3}{n + 0.4}$$
  and linearized via the double-log transform:
  $$\ln\!\big(-\ln(1 - \hat{F}_i)\big) = \beta \ln(t_{(i)}) - \beta \ln(\eta)$$
- **Kolmogorov-Smirnov (KS) Statistic**: reported explicitly as **approximate**, because $(\hat{\beta}, \hat{\eta})$
  are estimated from the same sample (making the standard KS null distribution conservative).

---

## 5. Evaluation Metrics & NASA PHM08 Asymmetric Score

Let $d_i = \widehat{\text{RUL}}_i - \text{RUL}_i$ denote the prediction error for engine $i$.
Alongside standard **RMSE**, **MAE**, and **$R^2$**, we evaluate the official **NASA PHM08
asymmetric scoring function** (Saxena et al., 2008):

$$S = \sum_{i=1}^{N} s(d_i), \qquad s(d_i) = \begin{cases} \exp\!\left(-\dfrac{d_i}{13}\right) - 1, & d_i < 0 \quad (\text{early prediction}) \\[10pt] \exp\!\left(\dfrac{d_i}{10}\right) - 1, & d_i \ge 0 \quad (\text{late prediction}) \end{cases}$$

**Safety asymmetry**: predicting failure *too late* ($d_i > 0$, overestimating RUL) risks an
in-flight shutdown or unscheduled AOG event and is penalized exponentially harder ($a_2 = 10$) than
predicting failure *too early* ($d_i < 0$, $a_1 = 13$), which incurs only conservative early maintenance.
At $d_i = 0$, $s(0) = 0$; $s(-13) = e - 1 \approx 1.718$; $s(+10) = e - 1 \approx 1.718$.

---

## 6. Quantile Prediction Intervals (95% PI)

To quantify predictive uncertainty for individual engines, we fit two separate
`GradientBoostingRegressor(loss="quantile")` models at $\alpha_{\text{lo}} = 0.025$ and
$\alpha_{\text{hi}} = 0.975$ minimizing the pinball (check) loss:

$$\mathcal{L}_{\alpha}(y, \hat{q}) = \max\!\big(\alpha(y - \hat{q}),\; (\alpha - 1)(y - \hat{q})\big)$$

Predictions are clipped at zero and enforced monotonic ($\hat{q}_{0.025} \le \hat{q}_{0.975}$).
Empirical coverage is the fraction of test engines whose true RUL falls inside $[\hat{q}_{0.025}, \hat{q}_{0.975}]$.

> **Prediction Interval vs Confidence Band**: These bounds are **prediction intervals** estimating
> where an individual future observation $y$ will fall with $95\%$ nominal probability—**not**
> confidence intervals for the conditional mean $\mathbb{E}[Y \mid X]$.

---

## 7. Anti-Leakage Validation Protocol

Preventing data leakage in run-to-failure time-series prognostics is non-negotiable:

1. **Unit-Grouped Cross-Validation**: All 6 candidate models (`DummyMean`, `Ridge`, `SVR_RBF`,
   `RandomForest`, `GradientBoosting`, `HistGradientBoosting`) and hyperparameter tuning
   (`RandomizedSearchCV`) use **5-fold `GroupKFold`** grouped by `unit_id`. No engine ever appears
   in both training and validation folds (asserted by `tests/test_models.py`).
2. **In-Pipeline Scaling**: `StandardScaler` is encapsulated inside `sklearn.pipeline.Pipeline`, so
   feature means and variances are computed strictly on each training fold.
3. **Train-Only Preprocessing**: `SensorPruner`, `RegimeNormalizer`, and `HealthIndexTransformer`
   are fitted exclusively on training data and applied unchanged to test data.
4. **Causal Feature Engineering**: All rolling statistics, EMAs, and slopes use only past and
   current cycles $\le t$ (verified by truncation property tests).
5. **Reproducibility**: Global `seed = 42` controls CV, randomized search, tree ensembles, quantile
   models, permutation importance, and Weibull bootstrap resampling.
