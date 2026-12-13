# Sensor Map & Physical Indicators — NASA C-MAPSS FD001

This document catalogs all 21 NASA C-MAPSS turbofan sensors (Saxena et al., 2008), their FD001
variance-pruning statistics from [`reports/metrics/selected_sensors.json`](../reports/metrics/selected_sensors.json),
and the physical rationale behind the engineered thermodynamic indicators.

---

## 1. Complete 21-Sensor Catalog (FD001 Training Statistics)

Sensor pruning applies a **train-only standard deviation threshold** of $\sigma \ge 0.01$
(`preprocessing.std_threshold` in `configs/default.yaml`). On FD001 (`20,631` training rows across
`100` engines), **14 sensors are retained** and **7 near-constant sensors are pruned**.

| Col | Symbol | Physical Description | Unit | Subsystem | FD001 Train $\sigma$ | Pearson(RUL) | Spearman(RUL) | Status |
|---|---|---|---|---|---:|---:|---:|---|
| `s1` | `T2` | Fan inlet total temperature | °R | Fan/Inlet | `0.0000` | — | — | Pruned ($\sigma < 0.01$) |
| `s2` | `T24` | LPC outlet total temperature | °R | LPC | `0.5001` | `-0.678` | `-0.631` | **Kept** |
| `s3` | `T30` | HPC outlet total temperature | °R | HPC | `6.1311` | `-0.655` | `-0.609` | **Kept** |
| `s4` | `T50` | LPT outlet total temperature | °R | LPT | `9.0006` | `-0.757` | `-0.705` | **Kept** |
| `s5` | `P2` | Fan inlet pressure | psia | Fan/Inlet | `0.0000` | — | — | Pruned ($\sigma < 0.01$) |
| `s6` | `P15` | Bypass-duct total pressure | psia | Bypass | `0.0014` | `-0.108` | `-0.117` | Pruned ($\sigma < 0.01$, 2 values) |
| `s7` | `P30` | HPC outlet total pressure | psia | HPC | `0.8851` | `+0.733` | `+0.682` | **Kept** |
| `s8` | `Nf` | Physical fan speed | rpm | Rotor speed | `0.0710` | `-0.625` | `-0.573` | **Kept** |
| `s9` | `Nc` | Physical core speed | rpm | Rotor speed | `22.0829` | `-0.462` | `-0.327` | **Kept** |
| `s10` | `epr` | Engine pressure ratio ($P_{50}/P_2$) | – | Overall | `0.0000` | — | — | Pruned ($\sigma < 0.01$) |
| `s11` | `Ps30` | HPC outlet static pressure | psia | HPC | `0.2671` | `-0.775` | `-0.720` | **Kept** |
| `s12` | `phi` | Fuel flow / $P_{s30}$ | pps/psi | Combustor | `0.7376` | `+0.749` | `+0.695` | **Kept** |
| `s13` | `NRf` | Corrected fan speed | rpm | Rotor speed | `0.0719` | `-0.624` | `-0.572` | **Kept** |
| `s14` | `NRc` | Corrected core speed | rpm | Rotor speed | `19.0762` | `-0.370` | `-0.209` | **Kept** |
| `s15` | `BPR` | Bypass ratio | – | Bypass | `0.0375` | `-0.721` | `-0.670` | **Kept** |
| `s16` | `farB` | Burner fuel-air ratio | – | Combustor | `0.0000` | — | — | Pruned ($\sigma < 0.01$) |
| `s17` | `htBleed` | Bleed enthalpy | – | Bleed | `1.5488` | `-0.681` | `-0.635` | **Kept** |
| `s18` | `Nf_dmd` | Demanded fan speed | rpm | Control | `0.0000` | — | — | Pruned ($\sigma < 0.01$) |
| `s19` | `PCNfR_dmd` | Demanded corrected fan speed | rpm | Control | `0.0000` | — | — | Pruned ($\sigma < 0.01$) |
| `s20` | `W31` | HPT coolant bleed | lbm/s | Turbine cooling | `0.1807` | `+0.705` | `+0.658` | **Kept** |
| `s21` | `W32` | LPT coolant bleed | lbm/s | Turbine cooling | `0.1083` | `+0.707` | `+0.660` | **Kept** |

*Note*: `s5` ($\sigma = 5.33 \times 10^{-15}$) and `s16` ($\sigma = 3.47 \times 10^{-18}$) have
floating-point rounding noise around a single unique value (`n_unique = 1`); using a variance
threshold ($\sigma < 0.01$) rather than exact equality (`== 0`) robustly prunes both as well as
the 2-level sensor `s6` ($\sigma = 0.0014$).

---

## 2. Operational Settings (`op_setting_1..3`)

| Column | FD001 Train $\sigma$ | Range (Min / Max) | Unique Values | Pearson(RUL) | Status on FD001 |
|---|---:|---|---:|---:|---|
| `op_setting_1` | `0.0022` | `-0.0087` to `+0.0087` | `158` | `-0.006` | Excluded (single-regime noise) |
| `op_setting_2` | `0.0003` | `-0.0006` to `+0.0006` | `13` | `-0.007` | Excluded (single-regime noise) |
| `op_setting_3` | `0.0000` | `100.0` to `100.0` | `1` | — | Excluded (constant) |

On single-regime subsets (`FD001`, `FD003`), `RegimeNormalizer` is a no-op and operational settings
are dropped as features because they reflect negligible controller jitter uncorrelated with RUL.
On multi-regime subsets (`FD002`, `FD004`, 6 flight conditions), `RegimeNormalizer` clusters
`op_setting_1..3` via train-fitted `KMeans(n_clusters=6)` and z-scores each sensor per regime
before pruning.

---

## 3. Physical Degradation Signature of HPC Fault Mode (FD001)

In FD001, engines degrade through **High-Pressure Compressor (HPC) efficiency and flow loss**.
The signs of the RUL correlations above follow gas-turbine thermodynamics:

- As HPC efficiency drops (RUL $\to 0$), the compressor requires more work and discharges hotter
  air (`T30` / `s3` rises, $r = -0.655$), the fuel controller increases fuel flow to maintain
  thrust, raising turbine exhaust temperature (`T50` / `s4`, $r = -0.757$) and core/fan speeds
  (`Nf` / `s8`, `Nc` / `s9`), while HPC outlet total pressure (`P30` / `s7`, $r = +0.733$) and
  turbine cooling bleeds (`W31` / `s20`, `W32` / `s21`) decline.
- Consequently, `s11` (`Ps30`, $|r| = 0.775$), `s4` (`T50`, $|r| = 0.757$), `s12` (`phi`, $|r| = 0.749$),
  `s7` (`P30`, $|r| = 0.733$), and `s15` (`BPR`, $|r| = 0.721$) carry the strongest univariate
  degradation signals.

---

## 4. Engineered Physical Indicators

To expose cross-station thermodynamic shifts directly to linear and tree models,
`add_physical_indicators()` computes **4 dimensionless / aggregate physical indicators** strictly
from non-constant sensors (labelled as *indicators*, not true isentropic component efficiencies):

| Feature Name | Formula | Sensors Used | Physical Meaning |
|---|---|---|---|
| `hpc_temp_ratio` | $T_{30} / T_{24}$ | `s3 / s2` | HPC temperature rise ratio; increases as HPC adiabatic efficiency degrades |
| `hot_section_temp_ratio` | $T_{50} / T_{30}$ | `s4 / s3` | Hot-section (combustor + turbine) temperature ratio tracking thermal loading |
| `hpc_pressure_ratio` | $P_{30} / P_{s30}$ | `s7 / s11` | HPC exit total-to-static pressure ratio (proxy for diffuser Mach/flow loss) |
| `total_coolant_bleed` | $W_{31} + W_{32}$ | `s20 + s21` | Combined HPT + LPT turbine cooling bleed mass flow (lbm/s) |

Additionally, `s12` (`phi`, fuel flow / $P_{s30}$) is already a physical ratio and is kept as is.

### Why `P30/P2` and `T24/T2` Are Excluded on FD001

Overall pressure ratio ($P_{30}/P_2$, `s7/s5`) and LPC temperature ratio ($T_{24}/T_2$, `s2/s1`)
are standard gas-turbine cycle quantities, **but on FD001 both inlet measurements $P_2$ (`s5` = `14.62` psia)
and $T_2$ (`s1` = `518.67` °R) are strictly constant**. Dividing by a constant simply rescales `s7`
and `s2` with zero new physical information and introduces exact collinearity; therefore both ratios
are intentionally omitted on FD001 (per SPEC §6).
