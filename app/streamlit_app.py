"""Interactive Streamlit PHM Dashboard for NASA C-MAPSS FD001 (Stretch S3).

Launch locally (after installing optional dependency ``pip install -e ".[app]"`` and
running ``python main.py --stage all --dataset FD001``):

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from turbofan_pm.config import Config, load_config
from turbofan_pm.models import predict_prediction_intervals
from turbofan_pm.reliability import reliability_R
from turbofan_pm.visualization.style import PALETTE, apply_style

REPO_ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_dashboard_artifacts() -> tuple[
    Config,
    pd.DataFrame,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any] | None,
]:
    """Load config, engineered FD001 test features, trained models, and persisted metrics."""
    cfg = load_config(root=REPO_ROOT)
    test_path = cfg.paths.processed / "test_features_FD001.parquet"
    model_path = cfg.paths.models / "best_model_FD001.joblib"
    quantile_path = cfg.paths.models / "quantile_models_FD001.joblib"
    weibull_path = cfg.paths.metrics / "weibull.json"
    bench_path = cfg.paths.metrics / "multiregime_benchmark.json"

    missing = [p for p in (test_path, model_path, quantile_path, weibull_path) if not p.is_file()]
    if missing:
        missing_str = ", ".join(str(p.relative_to(REPO_ROOT)) for p in missing)
        raise FileNotFoundError(
            f"Missing pipeline artifacts: {missing_str}. "
            "Run `python main.py --stage all --dataset FD001` first."
        )

    test_df = pd.read_parquet(test_path)
    model_bundle = joblib.load(model_path)
    q_bundle = joblib.load(quantile_path)
    weibull_data = json.loads(weibull_path.read_text(encoding="utf-8"))
    bench_data = (
        json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else None
    )
    return cfg, test_df, model_bundle, q_bundle, weibull_data, bench_data


@st.cache_data
def predict_unit_trajectory(
    _test_df: pd.DataFrame,
    _model_bundle: dict[str, Any],
    _q_bundle: dict[str, Any],
    unit_id: int,
    r_early: int,
) -> pd.DataFrame:
    """Compute cycle-by-cycle RUL predictions, 95% PI, and Health Index for one engine."""
    u_df = (
        _test_df[_test_df["unit_id"] == unit_id]
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    feat_cols: list[str] = list(_model_bundle["feature_columns"])
    q_cols: list[str] = list(_q_bundle["feature_columns"])

    pred_rul = np.clip(
        np.asarray(_model_bundle["estimator"].predict(u_df[feat_cols].to_numpy(dtype=float))),
        0.0,
        None,
    )
    pi_low, pi_high = predict_prediction_intervals(
        _q_bundle, u_df[q_cols].to_numpy(dtype=float), clip_zero=True
    )

    true_cap = (
        u_df["rul"].to_numpy(dtype=float)
        if "rul" in u_df.columns
        else np.minimum(u_df["rul_uncapped"].to_numpy(dtype=float), float(r_early))
    )
    true_unc = (
        u_df["rul_uncapped"].to_numpy(dtype=float)
        if "rul_uncapped" in u_df.columns
        else true_cap.copy()
    )
    hi_vals = (
        u_df["health_index"].to_numpy(dtype=float)
        if "health_index" in u_df.columns
        else np.clip(pred_rul / max(float(r_early), 1.0), 0.0, 1.0)
    )

    return pd.DataFrame(
        {
            "cycle": u_df["cycle"].to_numpy(dtype=int),
            "pred_rul": pred_rul,
            "pi_low": pi_low,
            "pi_high": pi_high,
            "true_rul_capped": true_cap,
            "true_rul_uncapped": true_unc,
            "health_index": hi_vals,
        }
    )


def _plot_rul_trajectory(
    traj: pd.DataFrame,
    curr_cycle: int,
    alert_thr: int,
    r_early: int,
) -> plt.Figure:
    """Render interactive RUL ± 95% PI tracking plot up to ``curr_cycle``."""
    apply_style()
    sub = traj[traj["cycle"] <= curr_cycle]
    max_cycle = int(traj["cycle"].iloc[-1])

    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=130)
    ax.axhspan(0.0, float(alert_thr), color=PALETTE["vermilion"], alpha=0.09)
    ax.axhline(
        float(alert_thr),
        color=PALETTE["vermilion"],
        ls="--",
        lw=1.4,
        label=f"Alert Threshold ({alert_thr} cyc)",
    )
    ax.fill_between(
        sub["cycle"],
        sub["pi_low"],
        sub["pi_high"],
        color=PALETTE["sky"],
        alpha=0.28,
        label="95% Prediction Interval",
    )
    ax.plot(
        sub["cycle"],
        sub["true_rul_capped"],
        color=PALETTE["slate"],
        lw=1.8,
        ls="-.",
        label=f"True RUL (capped <= {r_early})",
    )
    ax.plot(
        sub["cycle"],
        sub["pred_rul"],
        color=PALETTE["blue"],
        lw=2.3,
        label="Predicted RUL (Ridge)",
    )

    # First alert crossing marker if triggered by curr_cycle
    hits = sub[sub["pred_rul"] <= float(alert_thr)]
    if not hits.empty:
        first_hit = hits.iloc[0]
        ax.scatter(
            [first_hit["cycle"]],
            [first_hit["pred_rul"]],
            marker="X",
            s=85,
            color=PALETTE["vermilion"],
            edgecolors=PALETTE["navy"],
            zorder=7,
            label=f"Shop Visit Alert @ Cycle {int(first_hit['cycle'])}",
        )

    ax.axvline(curr_cycle, color=PALETTE["navy"], ls=":", lw=1.3, alpha=0.85)
    ax.set_xlim(1, max_cycle * 1.03)
    ax.set_ylim(-4.0, max(float(r_early) + 25.0, float(traj["pi_high"].max()) * 1.05))
    ax.set_xlabel("Operating Cycle")
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.set_title("Cycle-by-Cycle RUL Prediction & 95% Prediction Interval")
    ax.legend(loc="upper right", fontsize=8.2)
    fig.tight_layout()
    return fig


def _plot_hi_and_weibull(
    traj: pd.DataFrame,
    curr_cycle: int,
    weibull_complete: dict[str, Any],
) -> plt.Figure:
    """Render Health Index gauge + HI trend + Weibull fleet survival position."""
    apply_style()
    sub = traj[traj["cycle"] <= curr_cycle]
    curr_hi = float(sub["health_index"].iloc[-1])

    beta = float(weibull_complete["beta"])
    eta = float(weibull_complete["eta"])
    b10 = float(weibull_complete["B10"])
    b50 = float(weibull_complete["B50"])
    mttf_val = float(weibull_complete["MTTF"])

    fig, (ax_hi, ax_wb) = plt.subplots(2, 1, figsize=(5.2, 5.2), dpi=130)

    # Panel 1: Health Index bar + degradation curve
    hi_color = (
        PALETTE["teal"]
        if curr_hi >= 0.45
        else (PALETTE["amber"] if curr_hi >= 0.25 else PALETTE["vermilion"])
    )
    ax_hi.axhspan(0.0, 0.25, color=PALETTE["vermilion"], alpha=0.08)
    ax_hi.plot(sub["cycle"], sub["health_index"], color=hi_color, lw=2.1)
    ax_hi.scatter([curr_cycle], [curr_hi], color=hi_color, s=48, zorder=6)
    ax_hi.set_xlim(1, int(traj["cycle"].iloc[-1]) * 1.03)
    ax_hi.set_ylim(-0.04, 1.05)
    ax_hi.set_xlabel("Operating Cycle")
    ax_hi.set_ylabel("Health Index HI(t)")
    ax_hi.set_title(f"Health Index Gauge: HI = {curr_hi:.3f} (1=Healthy → 0=Worn)")

    # Compact horizontal gauge inset in bottom-left
    bar_bg = mpatches.Rectangle((0.03, 0.08), 0.36, 0.09, transform=ax_hi.transAxes,
                                facecolor=PALETTE["light_grey"], edgecolor=PALETTE["slate"], lw=0.7)
    bar_fg = mpatches.Rectangle((0.03, 0.08), 0.36 * curr_hi, 0.09, transform=ax_hi.transAxes,
                                facecolor=hi_color, edgecolor="none")
    ax_hi.add_patch(bar_bg)
    ax_hi.add_patch(bar_fg)

    # Panel 2: Fleet Weibull Survival R(t) with current cycle position
    t_max = max(365.0, float(curr_cycle) * 1.1)
    t_grid = np.linspace(0.0, t_max, 240)
    r_grid = reliability_R(t_grid, beta, eta) * 100.0
    r_now = float(reliability_R(float(curr_cycle), beta, eta)) * 100.0

    ax_wb.plot(t_grid, r_grid, color=PALETTE["navy"], lw=2.0, label="Weibull R(t)")
    ax_wb.axvline(b10, color=PALETTE["amber"], ls="--", lw=1.1, label=f"B10={b10:.0f}")
    ax_wb.axvline(mttf_val, color=PALETTE["teal"], ls=":", lw=1.2, label=f"MTTF={mttf_val:.0f}")
    ax_wb.axvline(b50, color=PALETTE["vermilion"], ls="--", lw=1.1, label=f"B50={b50:.0f}")
    ax_wb.scatter(
        [curr_cycle],
        [r_now],
        s=65,
        color=PALETTE["blue"],
        edgecolors="#FFFFFF",
        linewidths=1.0,
        zorder=7,
        label=f"Current Cycle ({r_now:.1f}%)",
    )
    ax_wb.set_xlim(0.0, t_max)
    ax_wb.set_ylim(-3.0, 105.0)
    ax_wb.set_xlabel("Fleet Operating Cycles (t)")
    ax_wb.set_ylabel("Survival R(t) (%)")
    ax_wb.set_title(f"Fleet Weibull Position (β = {beta:.2f}, η = {eta:.1f})")
    ax_wb.legend(loc="lower left", fontsize=7.5, ncol=2)

    fig.tight_layout()
    return fig


def main() -> None:
    """Render the interactive Streamlit PHM dashboard."""
    st.set_page_config(
        page_title="Turbofan PHM — Interactive RUL Cockpit",
        page_icon="✈️",
        layout="wide",
    )
    st.title("✈️ Turbofan Predictive Maintenance — Interactive PHM Cockpit (FD001)")
    st.caption(
        "NASA C-MAPSS FD001 | Leakage-free scikit-learn Ridge RUL model + "
        "95% Quantile GBR Prediction Intervals + 2-Parameter Weibull Fleet Reliability"
    )

    try:
        cfg, test_df, model_bundle, q_bundle, weibull_data, bench_data = (
            load_dashboard_artifacts()
        )
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    unit_ids = sorted(int(u) for u in test_df["unit_id"].unique())
    default_unit = 81 if 81 in unit_ids else unit_ids[0]

    with st.sidebar:
        st.header("Cockpit Controls")
        selected_unit = st.selectbox(
            "Select FD001 Test Engine",
            options=unit_ids,
            index=unit_ids.index(default_unit),
            format_func=lambda u: f"Engine #{u}",
        )
        traj = predict_unit_trajectory(
            test_df, model_bundle, q_bundle, selected_unit, cfg.r_early
        )
        max_cycle = int(traj["cycle"].iloc[-1])

        curr_cycle = st.slider(
            "Flight Cycle Replay",
            min_value=1,
            max_value=max_cycle,
            value=max_cycle,
            step=1,
        )
        alert_thr = st.slider(
            "Shop-Visit Alert Threshold (cycles)",
            min_value=5,
            max_value=80,
            value=int(cfg.alert_threshold),
            step=1,
        )
        st.divider()
        st.markdown(
            "**Educational PHM Demo Notice:** Not certified for flight dispatch "
            "or safety-critical maintenance scheduling (see `docs/model_card.md`)."
        )

    row = traj[traj["cycle"] == curr_cycle].iloc[0]
    pred_now = float(row["pred_rul"])
    pi_lo_now = float(row["pi_low"])
    pi_hi_now = float(row["pi_high"])
    true_now = float(row["true_rul_uncapped"])
    hi_now = float(row["health_index"])
    wb_comp = weibull_data["complete_fit"]
    surv_now = float(reliability_R(float(curr_cycle), wb_comp["beta"], wb_comp["eta"])) * 100.0

    # Status Banner
    monitor_thr = max(alert_thr * 2, 60)
    if pred_now <= float(alert_thr):
        st.error(
            f"🚨 **SCHEDULE SHOP VISIT** — Engine #{selected_unit} @ Cycle {curr_cycle}: "
            f"Predicted RUL = **{pred_now:.1f} cycles** (≤ threshold {alert_thr} cycles)."
        )
    elif pred_now <= float(monitor_thr):
        st.warning(
            f"⚠️ **WEAR ONSET — MONITOR CLOSELY** — Engine #{selected_unit} @ Cycle {curr_cycle}: "
            f"Predicted RUL = **{pred_now:.1f} cycles**."
        )
    else:
        st.success(
            f"✅ **NOMINAL OPERATION** — Engine #{selected_unit} @ Cycle {curr_cycle}: "
            f"Predicted RUL = **{pred_now:.1f} cycles**."
        )

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Flight Cycle", f"{curr_cycle} / {max_cycle}")
    c2.metric(
        "Predicted RUL",
        f"{pred_now:.1f} cyc",
        delta=f"95% PI [{pi_lo_now:.0f}, {pi_hi_now:.0f}]",
    )
    c3.metric("True RUL (offline)", f"{true_now:.0f} cyc", delta=f"Err {pred_now - true_now:+.1f}")
    c4.metric("Health Index HI(t)", f"{hi_now:.3f}")
    c5.metric("Fleet Survival R(t)", f"{surv_now:.1f}%")

    # Main Visuals
    left_col, right_col = st.columns([1.45, 1.0])
    with left_col:
        fig_rul = _plot_rul_trajectory(traj, curr_cycle, alert_thr, cfg.r_early)
        st.pyplot(fig_rul, clear_figure=True)
    with right_col:
        fig_side = _plot_hi_and_weibull(traj, curr_cycle, wb_comp)
        st.pyplot(fig_side, clear_figure=True)

    # Optional Multi-Regime Benchmark Table
    if bench_data is not None:
        with st.expander("Multi-Regime Benchmark Summary (FD001–FD004)"):
            rows = []
            for sub_name, sub_info in bench_data["subsets"].items():
                best_m = sub_info["best_model_by_test_rmse"]
                m_res = sub_info["models"][best_m]
                rows.append(
                    {
                        "Subset": sub_name,
                        "Regimes": sub_info["operating_regimes"],
                        "Fault Modes": sub_info["fault_modes"],
                        "Best Model": best_m,
                        "Test Uncapped RMSE": m_res["test_uncapped"]["rmse"],
                        "Test Capped RMSE": m_res["test_capped"]["rmse"],
                        "Test NASA Score": m_res["test_uncapped"]["nasa_score"],
                        "Weibull β": sub_info["weibull"]["beta"],
                        "MTTF (cyc)": sub_info["weibull"]["MTTF"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
