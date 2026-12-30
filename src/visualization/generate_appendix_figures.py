"""Technical diagnostic figures reserved exclusively for the Peer-Review Technical Appendix.

Relocates all machine-learning cross-validation and causal econometric comparison
charts out of the main policy report so that zero statistical rigor is lost while
keeping the executive report completely jargon-free:

1. ``fig_app01_ml_cv_benchmarks`` — Tier 1 Panel-Aware Cross-Validation Accuracy
   (50-State LOSO CV, 8-Region Spatial-Block CV, Post-COVID Temporal CV 2022–2025).
2. ``fig_app02_causal_dml_vs_twfe`` — Tier 3 Causal DoubleML (``LinearDML``) vs.
   Two-Way Fixed Effects (``PanelOLS``, Driscoll–Kraay 95% CIs) across levels & growth.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.config import PATHS, SEED, set_global_seed
from src.visualization.usu_economist_viz import (
    COLORS,
    add_economist_chrome,
    format_economist_axes,
    save_figure,
    set_theme,
)

logger = logging.getLogger(__name__)
SOURCE_INSTITUTION = "Institute of Outdoor Recreation and Tourism, Utah State University"


def _ensure_white_canvas(fig: plt.Figure) -> None:
    fig.patch.set_facecolor(COLORS["fighting_white"])
    for ax in fig.axes:
        ax.set_facecolor(COLORS["fighting_white"])


def _add_clean_legend(
    fig: plt.Figure,
    handles: list,
    labels: list[str],
    *,
    x: float = 0.03,
    y: float = 0.985,
) -> None:
    """Place a crisp frameless horizontal legend at the top of a title-free figure."""
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(x, y),
        ncol=len(labels),
        frameon=False,
        fontsize=8.3,
        handlelength=1.4,
        handletextpad=0.5,
        columnspacing=1.3,
        borderaxespad=0.0,
    )


def _save_appendix_fig(fig: plt.Figure, stem: str, out_dir: Path | None = None) -> Path:
    target_dir = out_dir or PATHS.outputs_figures
    target_dir.mkdir(parents=True, exist_ok=True)
    _ensure_white_canvas(fig)
    save_figure(fig, target_dir / stem, formats=("png", "pdf", "svg"), dpi=300)
    plt.close(fig)
    return target_dir / f"{stem}.png"


def make_fig_app01_ml_cv_benchmarks(*, clean: bool = False, out_dir: Path | None = None) -> None:
    """Appendix Figure A1: Panel-Aware Cross-Validation RMSE Comparison Across 5 Model Families."""
    set_theme(mode="print")
    cv_df = pd.read_csv(PATHS.outputs_tables / "cv_performance_summary.csv")

    if clean:
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.10))
        fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.12, wspace=0.25)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.1))
        fig.subplots_adjust(left=0.07, right=0.97, top=0.75, bottom=0.17, wspace=0.25)

    model_order = [
        ("xgboost", "XGBoost", COLORS["aggie_blue"]),
        ("lightgbm", "LightGBM", COLORS["sky_blue"]),
        ("catboost", "CatBoost", COLORS["hunter_green"]),
        ("elastic_net_fe", "Elastic Net FE", COLORS["tangerine"]),
        ("random_forest", "Random Forest", COLORS["gray"]),
    ]

    # Panel A: Headline Real ORSA VA YoY % (LOSO, Spatial-Block, Post-COVID Temporal)
    ax0 = axes[0]
    sub_a = cv_df[cv_df["spec_key"] == "orsa_real_va_yoy_pct"]
    scheme_order = [
        ("loso_state", "LOSO CV\n(50 States)"),
        ("spatial_block_bea", "Spatial-Block\n(8 BEA Regions)"),
        ("expanding_window_2022_2025", "Temporal CV\n(2022–2025)"),
    ]
    x = np.arange(len(scheme_order))
    width = 0.15
    bar_handles = []
    for m_idx, (mkey, mlbl, mcol) in enumerate(model_order):
        vals = [
            float(sub_a[(sub_a["cv_scheme"] == sk) & (sub_a["model"] == mkey)]["rmse"].iloc[0])
            for sk, _ in scheme_order
        ]
        offset = (m_idx - 2) * width
        ax0.bar(x + offset, vals, width=width * 0.92, color=mcol, edgecolor="none", label=mlbl)
        bar_handles.append(Patch(facecolor=mcol, label=mlbl))

    ax0.set_xticks(x)
    ax0.set_xticklabels([lbl for _, lbl in scheme_order], fontsize=8.4)
    ax0.set_ylim(0, 6.2)
    format_economist_axes(ax0, kind="bar", y_axis="left", grid=True)
    ax0.set_ylabel("Out-of-sample RMSE (pct pts, lower is better)", fontsize=8.4, color=COLORS["ink"], labelpad=6)
    ax0.set_title("A. Headline Real ORSA VA YoY %", loc="left", fontsize=9.8, fontweight="bold", color=COLORS["ink"], pad=8)

    # Panel B: Non-COVID Growth & Subsector Comparison (8-Region Spatial-Block CV RMSE)
    ax1 = axes[1]
    spec_order = [
        ("orsa_real_va_yoy_pct_nocovid", "Excl. COVID\n(2013–19, 22–25)"),
        ("orsa_conv_real_va_yoy_pct", "Conventional\nActivities"),
        ("orsa_supp_real_va_yoy_pct", "Supporting\nActivities"),
    ]
    x1 = np.arange(len(spec_order))
    for m_idx, (mkey, _mlbl, mcol) in enumerate(model_order):
        vals = [
            float(
                cv_df[
                    (cv_df["spec_key"] == sk)
                    & (cv_df["cv_scheme"] == "spatial_block_bea")
                    & (cv_df["model"] == mkey)
                ]["rmse"].iloc[0]
            )
            for sk, _ in spec_order
        ]
        offset = (m_idx - 2) * width
        ax1.bar(x1 + offset, vals, width=width * 0.92, color=mcol, edgecolor="none")

    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in spec_order], fontsize=8.4)
    ax1.set_ylim(0, 8.2)
    format_economist_axes(ax1, kind="bar", y_axis="left", grid=True)
    ax1.set_ylabel("Spatial-Block CV RMSE (pct pts)", fontsize=8.4, color=COLORS["ink"], labelpad=6)
    ax1.set_title("B. Sensitivity & subsector Spatial-Block accuracy", loc="left", fontsize=9.8, fontweight="bold", color=COLORS["ink"], pad=8)

    if clean:
        _add_clean_legend(fig, bar_handles, [m[1] for m in model_order], x=0.07, y=0.985)
    else:
        add_economist_chrome(
            fig,
            "Regularized boosting matches or beats Elastic Net FE across spatial and post-COVID CV",
            "Tier 1 out-of-sample RMSE across Optuna-tuned ML models (max_depth ≤ 4, SEED = 42), 50 U.S. states, 2013–2025",
            source=f"Tier 1 ML CV suite (src/modeling/tier1_ml.py) | {SOURCE_INSTITUTION}",
            note="Panel A headline LOSO R² = 0.831 (XGBoost/LightGBM); Spatial-Block R² = 0.816 (Elastic Net FE), 0.811 (CatBoost); Post-COVID Temporal CV winner: XGBoost (RMSE 4.65 vs. 4.84 for Elastic Net FE).",
            legend=(bar_handles, [m[1] for m in model_order]),
        )
    _save_appendix_fig(fig, "fig_app01_ml_cv_benchmarks", out_dir=out_dir)


def make_fig_app02_causal_dml_vs_twfe(*, clean: bool = False, out_dir: Path | None = None) -> None:
    """Appendix Figure A2: EconML LinearDML vs. linearmodels PanelOLS TWFE (Driscoll–Kraay 95% CI)."""
    set_theme(mode="print")
    comp = pd.read_csv(PATHS.outputs_tables / "twfe_vs_dml_comparison.csv")

    if clean:
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15))
        fig.subplots_adjust(left=0.24, right=0.96, top=0.83, bottom=0.12, wspace=0.22)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.2))
        fig.subplots_adjust(left=0.24, right=0.96, top=0.75, bottom=0.16, wspace=0.22)

    lever_order = [
        ("parks_rec_exp_real_pc_lag1", "Parks & Rec Spending\n(+$50 real/capita, t−1)"),
        ("has_state_oor", "State Office of Outdoor\nRecreation (0 to 1)"),
        ("log1p_wildfire_acres_burned_per_1000sqmi", "Wildfire Acres Burned\n(+1 log unit / 1k sq mi)"),
        ("poor_air_quality_days", "Poor Air Quality / Smoke\n(+10 days AQI > 100)"),
    ]
    lever_order = list(reversed(lever_order))

    panels = [
        ("log_orsa_real_va_pc", 100.0, "A. Real ORSA VA per capita level (% effect)", "Estimated % change in per-capita output (95% CI)"),
        ("orsa_real_va_yoy_pct_nocovid", 1.0, "B. Annual real ORSA VA growth (ex-COVID, pp)", "Estimated pp change in annual growth (95% CI)"),
    ]

    for ax, (sk, mult, title, xlabel) in zip(axes, panels, strict=False):
        sub = comp[comp["spec_key"] == sk].set_index("treatment")
        y = np.arange(len(lever_order))
        ax.axvline(0.0, color=COLORS["ink"], linewidth=1.0, linestyle="-", zorder=1)
        for sep in range(len(lever_order) - 1):
            ax.axhline(sep + 0.5, color=COLORS["grid"], linewidth=0.6, linestyle="-", zorder=0)

        for i, (tr, _) in enumerate(lever_order):
            row = sub.loc[tr]
            d_est = float(row["dml_ate"]) * mult
            d_ci = 1.96 * float(row["dml_se"]) * mult
            ax.errorbar(
                d_est,
                i + 0.14,
                xerr=d_ci,
                fmt="o",
                color=COLORS["aggie_blue"],
                ecolor=COLORS["aggie_blue"],
                elinewidth=1.8,
                capsize=3.5,
                markersize=6.5,
                zorder=3,
            )
            star = "***" if row["dml_pval"] < 0.001 else ("**" if row["dml_pval"] < 0.01 else ("*" if row["dml_pval"] < 0.05 else ""))
            val_txt = "0.0" if abs(d_est) < 0.05 else f"{d_est:+.1f}"
            ax.annotate(
                f"{val_txt}{star}",
                (d_est, i + 0.25),
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold" if star else "normal",
                color=COLORS["aggie_blue"],
                bbox={"facecolor": COLORS["fighting_white"], "edgecolor": "none", "alpha": 0.92, "pad": 0.7},
                zorder=4,
            )

            if pd.notna(row["twfe_coef"]):
                t_est = float(row["twfe_coef"]) * mult
                t_ci = 1.96 * float(row["twfe_se_dk"]) * mult
                ax.errorbar(
                    t_est,
                    i - 0.14,
                    xerr=t_ci,
                    fmt="D",
                    color=COLORS["tangerine"],
                    ecolor=COLORS["tangerine"],
                    elinewidth=1.5,
                    capsize=3.0,
                    markersize=5.5,
                    zorder=2,
                )

        ax.set_yticks(y)
        if ax is axes[0]:
            ax.set_yticklabels([lbl for _, lbl in lever_order], fontsize=8.5)
        else:
            ax.set_yticklabels(["" for _ in lever_order])
        ax.set_ylim(-0.55, len(lever_order) - 0.30)
        format_economist_axes(ax, kind="dumbbell", grid=True)
        ax.set_xlabel(xlabel, fontsize=8.4, color=COLORS["ink"])
        ax.set_title(title, loc="left", fontsize=9.8, fontweight="bold", color=COLORS["ink"], pad=8)

    handles = [
        Line2D([0], [0], marker="o", color=COLORS["aggie_blue"], lw=1.8, markersize=6.5, label="DoubleML (LinearDML)"),
        Line2D([0], [0], marker="D", color=COLORS["tangerine"], lw=1.5, markersize=5.5, label="TWFE (Driscoll–Kraay SE)"),
    ]
    if clean:
        _add_clean_legend(fig, handles, ["DoubleML (LinearDML)", "TWFE (Driscoll–Kraay SE)"], x=0.24, y=0.985)
    else:
        add_economist_chrome(
            fig,
            "Causal DoubleML vs. TWFE estimates across policy investments and wildfire shocks",
            "Point estimates and 95% confidence intervals from EconML LinearDML and PanelOLS TWFE, 50 U.S. states, 2013–2025",
            source=f"EconML LinearDML (state-grouped 5-fold CV) & linearmodels PanelOLS | {SOURCE_INSTITUTION}",
            note="Panel A log-point estimates multiplied by 100 (approximate % effect). Significance on DML: *** p < 0.001, ** p < 0.01, * p < 0.05. Parks investment (+3.86%) and poor air quality (−13.94%) are highly significant in levels.",
            legend=(handles, ["DoubleML (LinearDML)", "TWFE (Driscoll–Kraay SE)"]),
        )
    _save_appendix_fig(fig, "fig_app02_causal_dml_vs_twfe", out_dir=out_dir)


def generate_all_appendix_figures(*, clean: bool = False, out_dir: Path | None = None) -> list[Path]:
    """Generate both technical diagnostic figures; optionally title/note-free."""
    set_global_seed(SEED)
    target_dir = out_dir or (PATHS.outputs_figures / "no_titles_notes" if clean else PATHS.outputs_figures)
    target_dir.mkdir(parents=True, exist_ok=True)
    generators = [
        ("fig_app01_ml_cv_benchmarks", lambda: make_fig_app01_ml_cv_benchmarks(clean=clean, out_dir=target_dir)),
        ("fig_app02_causal_dml_vs_twfe", lambda: make_fig_app02_causal_dml_vs_twfe(clean=clean, out_dir=target_dir)),
    ]
    produced: list[Path] = []
    mode_lbl = "clean (no titles/notes)" if clean else "full"
    for name, fn in generators:
        logger.info("Rendering appendix figure %s [%s] (PNG/PDF/SVG)...", name, mode_lbl)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn()
        produced.append(target_dir / f"{name}.png")
    return produced


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    files = generate_all_appendix_figures()
    print(f"Successfully generated {len(files)} technical appendix figures (PNG + PDF + SVG).")
