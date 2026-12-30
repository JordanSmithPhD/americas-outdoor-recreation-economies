"""Regenerate all nine pure-vector manuscript and Supplementary Information PDF figures.

Writes strictly into ``outputs/figures/manuscript/`` (or a caller-specified ``--out-dir``):
  Main Manuscript Figures:
    1. ``fig1_spatial_temporal_overview.pdf`` — 2x2 choropleths + core/supporting & regional trajectories
    2. ``fig2_treeshap_domains.pdf``          — 4-panel domain shares & top 10 individual TreeSHAP drivers
    3. ``fig3a_thresholds_work_housing.pdf``  — Nonlinear thresholds: remote work & housing rent parity
    4. ``fig3b_thresholds_heat_lands.pdf``    — Nonlinear thresholds: summer heat & federal park/forest lands
    5. ``fig4_causal_dml_vs_twfe.pdf``        — DoubleML (LinearDML) vs. TWFE (Driscoll–Kraay 95% CIs)
    6. ``fig5_state_policy_archetypes.pdf``   — Supervised TreeSHAP state archetypes & 4-domain profiles
  Supplementary Information Figures:
    7. ``figS1_methodology_diagram.pdf``      — Three-stage empirical workflow diagram
    8. ``figS2_cv_benchmarks.pdf``            — Tier 1 panel-aware CV RMSE comparison across 5 model families
    9. ``figS3_state_growth_anatomy.pdf``     — State-level TreeSHAP growth waterfalls (fastest vs. lagging)

100% offline: uses ``data/processed/panel.csv``, ``data/processed/cb_2023_us_state_20m.zip``,
``outputs/tables/``, and ``outputs/modeling/shap/``.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from src.config import PATHS, SEED, set_global_seed
from src.constants import FIPS_TO_BEA_REGION
from src.modeling.archetype_clustering import DOM_ORDER, run_archetype_clustering
from src.visualization.generate_appendix_figures import (
    make_fig_app01_ml_cv_benchmarks,
    make_fig_app02_causal_dml_vs_twfe,
)
from src.visualization.generate_methodology_diagram import render_vector_methodology_diagram
from src.visualization.generate_policy_figures import (
    DOMAIN_COLORS,
    PLAIN_ENGLISH_LABELS,
    _load_us_states_gdf,
    _place_all_50_state_labels,
    _plot_threshold_panel,
    _plot_us_choropleth_panel,
    make_fig05_state_growth_anatomy,
    make_fig06_split_thresholds,
)
from src.visualization.usu_economist_viz import (
    COLORS,
    add_recession_band,
    format_economist_axes,
    get_colormap,
    set_theme,
)

logger = logging.getLogger(__name__)

DEFAULT_MANUSCRIPT_FIG_DIR = PATHS.outputs_figures / "manuscript"

MANUSCRIPT_FIGURE_FILES: tuple[str, ...] = (
    "fig1_spatial_temporal_overview.pdf",
    "fig2_treeshap_domains.pdf",
    "fig3a_thresholds_work_housing.pdf",
    "fig3b_thresholds_heat_lands.pdf",
    "fig4_causal_dml_vs_twfe.pdf",
    "fig5_state_policy_archetypes.pdf",
    "figS1_methodology_diagram.pdf",
    "figS2_cv_benchmarks.pdf",
    "figS3_state_growth_anatomy.pdf",
)


def _draw_endpoint_label(
    ax: plt.Axes,
    x_end: float,
    y_end: float,
    y_label: float,
    primary: str,
    *,
    secondary: str | None = None,
    line_color: str,
    text_color: str,
    primary_fs: float,
    secondary_fs: float,
) -> None:
    ax.scatter(
        [x_end],
        [y_end],
        s=20,
        color=line_color,
        edgecolor=COLORS["fighting_white"],
        linewidth=0.6,
        zorder=5,
        clip_on=False,
    )
    ax.plot(
        [x_end + 0.16, x_end + 0.50, x_end + 0.72],
        [y_end, y_label, y_label],
        color=line_color,
        lw=0.82,
        alpha=0.88,
        clip_on=False,
        zorder=4,
    )
    if secondary:
        ax.text(
            x_end + 0.85,
            y_label + 1.0,
            primary,
            ha="left",
            va="bottom",
            fontsize=primary_fs,
            fontweight="bold",
            color=text_color,
            clip_on=False,
            zorder=6,
        )
        ax.text(
            x_end + 0.85,
            y_label - 1.5,
            secondary,
            ha="left",
            va="top",
            fontsize=secondary_fs,
            color=COLORS["footer"],
            clip_on=False,
            zorder=6,
        )
    else:
        ax.text(
            x_end + 0.85,
            y_label,
            primary,
            ha="left",
            va="center",
            fontsize=primary_fs,
            fontweight="bold",
            color=text_color,
            clip_on=False,
            zorder=6,
        )


def build_fig1_spatial_temporal_overview(out_dir: Path) -> Path:
    """Figure 1 (Panels A–D): 50-state choropleths, core/supporting split, and regional trajectories."""
    set_theme(mode="print")
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    panel_df = pd.read_csv(PATHS.data_processed / "panel.csv", dtype={"state_fips": str})
    panel_df["state_fips"] = panel_df["state_fips"].str.zfill(2)
    gdf = _load_us_states_gdf()

    d12 = panel_df[panel_df["year"] == 2012].set_index("state_fips")
    d25 = panel_df[panel_df["year"] == 2025].set_index("state_fips")
    metrics = pd.DataFrame(
        {
            "state_fips": d25.index,
            "orsa_gdp_share_2025": d25["orsa_gdp_share_pct"].to_numpy(),
            "real_va_cagr_pct": (((d25["orsa_real_va"] / d12["orsa_real_va"]) ** (1.0 / 13.0)) - 1.0).to_numpy()
            * 100.0,
        }
    )
    gdf = gdf.merge(metrics, on="state_fips", how="left")
    gdf["bea_region"] = gdf["state_fips"].map(FIPS_TO_BEA_REGION)
    med_cagr = float(metrics["real_va_cagr_pct"].median())

    fig = plt.figure(figsize=(9.2, 6.50))
    gs_a = fig.add_gridspec(1, 1, left=0.012, right=0.492, top=0.940, bottom=0.525)
    gs_b = fig.add_gridspec(1, 1, left=0.508, right=0.988, top=0.940, bottom=0.525)
    gs_c = fig.add_gridspec(1, 1, left=0.068, right=0.328, top=0.382, bottom=0.065)
    gs_d = fig.add_gridspec(1, 1, left=0.562, right=0.822, top=0.382, bottom=0.065)

    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_b = fig.add_subplot(gs_b[0, 0])
    ax_c = fig.add_subplot(gs_c[0, 0])
    ax_d = fig.add_subplot(gs_d[0, 0])

    callouts_a = [("MT", "MT: 4.9%", (-90_000, 510_000)), ("VT", "VT: 4.4%", (-380_000, 410_000))]
    callouts_b = [
        ("ID", "ID: +4.9%/yr", (-270_000, 530_000)),
        ("TN", "TN: +4.5%/yr", (1_180_000, -150_000)),
        ("LA", "LA: −0.4%/yr", (-110_000, -450_000)),
    ]

    _plot_us_choropleth_panel(
        ax_a,
        gdf,
        "orsa_gdp_share_2025",
        cmap=get_colormap("sequential_blue"),
        norm=Normalize(vmin=1.0, vmax=6.2),
        panel_title="",
        cbar_label="Share of state economy (% of GDP)",
        cbar_ticks=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        cbar_fmt="{:.0f}%",
        callouts=callouts_a,
        stacked_layout=False,
    )
    _plot_us_choropleth_panel(
        ax_b,
        gdf,
        "real_va_cagr_pct",
        cmap=get_colormap("diverging_usu_r"),
        norm=TwoSlopeNorm(vmin=-0.5, vcenter=med_cagr, vmax=5.0),
        panel_title="",
        cbar_label="Average annual real growth (%/year)",
        cbar_ticks=[0.0, 1.3, round(med_cagr, 1), 3.8, 5.0],
        cbar_fmt="{:+.1f}%",
        callouts=callouts_b,
        stacked_layout=False,
    )

    fig.text(0.015, 0.952, "A. Outdoor recreation share of state GDP, 2025", ha="left", va="bottom", fontsize=8.6, fontweight="bold", color=COLORS["ink"])
    fig.text(0.510, 0.952, "B. Average annual real growth, 2012–2025", ha="left", va="bottom", fontsize=8.6, fontweight="bold", color=COLORS["ink"])

    us_ann = panel_df.groupby("year", as_index=False)[["orsa_real_va", "orsa_conv_real_va", "orsa_supp_real_va"]].sum()
    for col in ("orsa_real_va", "orsa_conv_real_va", "orsa_supp_real_va"):
        us_ann[f"{col}_idx"] = (us_ann[col] / float(us_ann.loc[us_ann["year"] == 2012, col].iloc[0])) * 100.0

    title_fs, annot_fs, lbl_fs, sub_lbl_fs = 8.6, 7.0, 7.5, 6.6
    add_recession_band(ax_c, 2019.6, 2021.4, label="")
    ax_c.text(2020.5, 163.5, "COVID-19", ha="center", va="bottom", fontsize=6.6, color=COLORS["footer"])
    ax_c.plot(us_ann["year"], us_ann["orsa_supp_real_va_idx"], color=COLORS["tangerine"], lw=2.1, ls="-")
    ax_c.plot(us_ann["year"], us_ann["orsa_real_va_idx"], color=COLORS["aggie_blue"], lw=2.3, ls="-")
    ax_c.plot(us_ann["year"], us_ann["orsa_conv_real_va_idx"], color=COLORS["hunter_green"], lw=2.1, ls="--")

    ax_c.set_ylim(70, 174)
    ax_c.set_xlim(2011.8, 2025.2)
    ax_c.set_xticks([2012, 2015, 2018, 2021, 2025])
    ax_c.set_xticklabels(["2012", "2015", "2018", "2021", "2025"])
    ax_c.set_yticks([80, 100, 120, 140, 160])
    format_economist_axes(ax_c, kind="line", y_axis="left")
    ax_c.tick_params(labelsize=7.5)
    ax_c.set_ylabel("Index (2012 = 100)", fontsize=7.6, color=COLORS["footer"], labelpad=4)
    fig.text(0.015, 0.398, "C. Industry split: core activities vs. supporting travel", ha="left", va="bottom", fontsize=title_fs, fontweight="bold", color=COLORS["ink"])

    trough_2020 = float(us_ann.loc[us_ann["year"] == 2020, "orsa_supp_real_va_idx"].iloc[0])
    ax_c.annotate(
        "2020 pandemic split:\nCore +7.4% · Travel −39.6%",
        xy=(2019.90, trough_2020 + 0.8),
        xytext=(2012.05, 74.5),
        fontsize=annot_fs,
        linespacing=1.18,
        color=COLORS["ink"],
        arrowprops={"arrowstyle": "-", "color": COLORS["ink"], "lw": 0.72},
    )

    supp_25 = float(us_ann.loc[us_ann["year"] == 2025, "orsa_supp_real_va_idx"].iloc[0])
    tot_25 = float(us_ann.loc[us_ann["year"] == 2025, "orsa_real_va_idx"].iloc[0])
    conv_25 = float(us_ann.loc[us_ann["year"] == 2025, "orsa_conv_real_va_idx"].iloc[0])

    _draw_endpoint_label(ax_c, 2025.0, supp_25, 159.0, f"Supporting Travel (+{supp_25 - 100:.0f}%)", secondary="Trips, lodging & transport", line_color=COLORS["tangerine"], text_color="#B85600", primary_fs=lbl_fs, secondary_fs=sub_lbl_fs)
    _draw_endpoint_label(ax_c, 2025.0, tot_25, 130.5, f"Total Outdoor (+{tot_25 - 100:.0f}%)", secondary="All 50 states combined", line_color=COLORS["aggie_blue"], text_color=COLORS["aggie_blue"], primary_fs=lbl_fs, secondary_fs=sub_lbl_fs)
    _draw_endpoint_label(ax_c, 2025.0, conv_25, 100.5, f"Core Activities (+{conv_25 - 100:.0f}%)", secondary="Boating, RV, snow & hunt", line_color=COLORS["hunter_green"], text_color=COLORS["hunter_green"], primary_fs=lbl_fs, secondary_fs=sub_lbl_fs)

    reg_ann = panel_df.groupby(["bea_region", "year"], as_index=False)["orsa_real_va"].sum()
    base_reg = reg_ann[reg_ann["year"] == 2012].set_index("bea_region")["orsa_real_va"]
    reg_ann["idx"] = (reg_ann["orsa_real_va"] / reg_ann["bea_region"].map(base_reg)) * 100.0

    focus_regions = [
        ("Rocky Mountain", "Rocky Mountain", COLORS["aggie_blue"], COLORS["aggie_blue"], "-", 2.3, 163.8),
        ("Southeast", "Southeast", COLORS["sky_blue"], "#1A6B9A", "-", 2.0, 146.0),
        ("Far West", "Far West", COLORS["hunter_green"], COLORS["hunter_green"], "--", 1.9, 128.5),
        ("Great Lakes", "Great Lakes", COLORS["tangerine"], "#B85600", "-.", 1.9, 111.0),
        ("Mideast", "Mid-Atlantic", COLORS["gray"], "#58636E", ":", 1.9, 93.5),
    ]

    add_recession_band(ax_d, 2019.6, 2021.4, label="")
    ax_d.text(2020.5, 163.5, "COVID-19", ha="center", va="bottom", fontsize=6.6, color=COLORS["footer"])
    for rkey, rdisp, lcol, tcol, ls, lw, ly in focus_regions:
        sub = reg_ann[reg_ann["bea_region"] == rkey]
        ax_d.plot(sub["year"], sub["idx"], color=lcol, linestyle=ls, linewidth=lw)
        end_val = float(sub.loc[sub["year"] == 2025, "idx"].iloc[0])
        _draw_endpoint_label(ax_d, 2025.0, end_val, ly, f"{rdisp} (+{end_val - 100:.0f}%)", line_color=lcol, text_color=tcol, primary_fs=lbl_fs, secondary_fs=sub_lbl_fs)

    rm_25 = float(reg_ann[(reg_ann["bea_region"] == "Rocky Mountain") & (reg_ann["year"] == 2025)]["idx"].iloc[0])
    rm_22 = float(reg_ann[(reg_ann["bea_region"] == "Rocky Mountain") & (reg_ann["year"] == 2022)]["idx"].iloc[0])
    ax_d.annotate(
        f"Post-2020 surge:\n+{rm_25 - 100:.0f}% since 2012",
        xy=(2022.0, rm_22 + 0.5),
        xytext=(2012.05, 149.0),
        fontsize=annot_fs,
        fontweight="bold",
        linespacing=1.18,
        color=COLORS["aggie_blue"],
        arrowprops={"arrowstyle": "-", "color": COLORS["aggie_blue"], "lw": 0.72},
    )

    ax_d.set_ylim(70, 174)
    ax_d.set_xlim(2011.8, 2025.2)
    ax_d.set_xticks([2012, 2015, 2018, 2021, 2025])
    ax_d.set_xticklabels(["2012", "2015", "2018", "2021", "2025"])
    ax_d.set_yticks([80, 100, 120, 140, 160])
    format_economist_axes(ax_d, kind="line", y_axis="left")
    ax_d.tick_params(labelsize=7.5)
    ax_d.set_ylabel("Index (2012 = 100)", fontsize=7.6, color=COLORS["footer"], labelpad=4)
    fig.text(0.510, 0.398, "D. Regional inflation-adjusted growth trajectories", ha="left", va="bottom", fontsize=title_fs, fontweight="bold", color=COLORS["ink"])

    fig.patch.set_facecolor(COLORS["fighting_white"])
    for ax in fig.axes:
        if ax.get_facecolor() != (0.0, 0.0, 0.0, 0.0):
            ax.set_facecolor(COLORS["fighting_white"])

    out_pdf = out_dir / "fig1_spatial_temporal_overview.pdf"
    fig.savefig(out_pdf, format="pdf", bbox_inches=None)
    plt.close(fig)
    return out_pdf


def build_fig2_treeshap_domains(out_dir: Path) -> Path:
    """Figure 2 (Panels A–D): Four-domain TreeSHAP shares & top 10 individual predictors."""
    set_theme(mode="print")
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    dom_df = pd.read_csv(PATHS.outputs_tables / "shap_domain_importance.csv")
    glob_df = pd.read_csv(PATHS.outputs_tables / "shap_global_importance.csv")
    piv = dom_df.pivot(index="spec_key", columns="domain", values="domain_pct_share").fillna(0.0)

    fig = plt.figure(figsize=(8.6, 7.85))
    gs_a = fig.add_gridspec(1, 1, left=0.025, right=0.975, top=0.960, bottom=0.750)
    gs_b = fig.add_gridspec(1, 1, left=0.265, right=0.818, top=0.688, bottom=0.408)
    gs_c = fig.add_gridspec(1, 1, left=0.265, right=0.490, top=0.305, bottom=0.058)
    gs_d = fig.add_gridspec(1, 1, left=0.750, right=0.975, top=0.305, bottom=0.058)

    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_b = fig.add_subplot(gs_b[0, 0])
    ax_c = fig.add_subplot(gs_c[0, 0])
    ax_d = fig.add_subplot(gs_d[0, 0])

    panel_title_fs = 9.0
    ax_a.set_xlim(0.0, 100.0)
    ax_a.set_ylim(0.0, 30.0)
    ax_a.set_axis_off()
    fig.text(0.025, 0.968, "A. Four major factor groups measured across all 50 states (43 indicators)", ha="left", va="bottom", fontsize=panel_title_fs, fontweight="bold", color=COLORS["ink"])

    factor_cards = [
        ("economic", "Economic & Infrastructure", "9 indicators", "Broader state GDP growth, unemployment, air travel,\nhighway traffic, income, housing rents & cost of living", COLORS["aggie_blue"], "#F1F5F9", "#C8D4E0"),
        ("environmental", "Nature, Climate & Public Lands", "15 indicators", "Protected public lands, National Parks & Forests, lakes\n& coasts, temperatures, summer heat, drought & smoke", COLORS["hunter_green"], "#F1F7F4", "#C3D9CE"),
        ("social", "People, Lifestyle & Migration", "11 indicators", "Population size & growth, domestic migration, remote\nwork, broadband access, active lifestyles, age & education", COLORS["sky_blue"], "#F1F8FC", "#C1DCF0"),
        ("political", "Public Policy & Funding", "8 indicators", "State & local parks budgets, natural resource spending,\nState Outdoor Offices, federal grants, taxes & zoning", COLORS["tangerine"], "#FEF6EE", "#F3D2B1"),
    ]

    card_w, card_h, col_gap, row_gap = 48.8, 13.5, 2.4, 2.4
    for idx, (_, name, count_txt, desc, accent, bg, border) in enumerate(factor_cards):
        row, col = idx // 2, idx % 2
        cx = col * (card_w + col_gap)
        cy = (1 - row) * (card_h + row_gap) + 0.25
        ax_a.add_patch(FancyBboxPatch((cx, cy), card_w, card_h, boxstyle="round,pad=0.0,rounding_size=1.0", facecolor=bg, edgecolor=border, linewidth=0.85, zorder=2))
        ax_a.add_patch(FancyBboxPatch((cx, cy + 0.15), 1.6, card_h - 0.30, boxstyle="round,pad=0.0,rounding_size=0.45", facecolor=accent, edgecolor="none", zorder=3))
        ax_a.text(cx + 2.7, cy + card_h - 2.0, name, ha="left", va="top", fontsize=8.4, fontweight="bold", color=COLORS["ink"], zorder=4)
        ax_a.text(cx + card_w - 1.4, cy + card_h - 2.15, count_txt, ha="right", va="top", fontsize=7.1, fontweight="medium", color=COLORS["footer"], zorder=4)
        ax_a.text(cx + 2.7, cy + card_h - 6.1, desc, ha="left", va="top", fontsize=7.4, linespacing=1.22, color="#2C3844", zorder=4)

    fig.text(0.025, 0.698, "B. Relative share of influence (%) across annual fluctuations and long-term specialization", ha="left", va="bottom", fontsize=panel_title_fs, fontweight="bold", color=COLORS["ink"])

    spec_order = list(
        reversed(
            [
                ("orsa_supp_real_va_yoy_pct", "Supporting Travel & Tourism\n(Annual Growth %)"),
                ("orsa_real_va_yoy_pct", "Total Outdoor Economy\n(All Years, 2013–2025)"),
                ("orsa_real_va_yoy_pct_nocovid", "Typical-Year Overall Growth\n(Excl. 2020–21 Pandemic)"),
                ("orsa_conv_real_va_yoy_pct", "Core Activities & Gear\n(Annual Growth %)"),
                ("orsa_real_va_pc", "Outdoor Output per Resident\n(Inflation-Adjusted $)"),
                ("orsa_gdp_share_pct", "Outdoor Share of State GDP\n(Economic Specialization %)"),
            ]
        )
    )
    y_pos = np.array([0.0, 1.02, 2.68, 3.68, 4.68, 5.68], dtype=float)
    bar_h = 0.60
    left_acc = np.zeros(len(spec_order))

    for dom in DOM_ORDER:
        vals = np.array([piv.loc[sk, dom] for sk, _ in spec_order], dtype=float)
        ax_b.barh(y_pos, vals, left=left_acc, height=bar_h, color=DOMAIN_COLORS[dom], edgecolor=COLORS["fighting_white"], linewidth=0.8, zorder=3)
        txt_color = COLORS["fighting_white"] if dom in ("economic", "environmental") else COLORS["ink"]
        for i, v in enumerate(vals):
            if v >= 2.5:
                fs = 7.7 if v >= 6.0 else (6.9 if v >= 4.2 else 6.3)
                ax_b.text(left_acc[i] + v / 2.0, y_pos[i], f"{v:.0f}%", ha="center", va="center", fontsize=fs, fontweight="bold", color=txt_color, zorder=4)
        left_acc += vals

    red_outline = "#D61F2C"
    pad_y = 0.082

    def _draw_dashed_red_box(x0: float, x1: float, y_center: float) -> None:
        y0, y1 = y_center - bar_h / 2.0 - pad_y, y_center + bar_h / 2.0 + pad_y
        xs, ys = [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]
        ax_b.plot(xs, ys, color=COLORS["fighting_white"], linewidth=2.5, linestyle="-", zorder=6, clip_on=False)
        ax_b.plot(xs, ys, color=red_outline, linewidth=1.5, linestyle=(0, (3.5, 2.0)), dash_capstyle="butt", zorder=7, clip_on=False)

    _draw_dashed_red_box(0.25, float(piv.loc["orsa_real_va_yoy_pct", "economic"]), float(y_pos[4]))
    gdp_econ_x = float(piv.loc["orsa_gdp_share_pct", "economic"])
    gdp_nat_soc_end = gdp_econ_x + float(piv.loc["orsa_gdp_share_pct", "environmental"] + piv.loc["orsa_gdp_share_pct", "social"])
    _draw_dashed_red_box(gdp_econ_x, gdp_nat_soc_end, float(y_pos[0]))

    y_div = 1.85
    ax_b.axhline(y_div, color="#8D9FAE", lw=0.95, ls="--", zorder=2)
    div_bbox = {"facecolor": COLORS["fighting_white"], "edgecolor": "none", "alpha": 0.94, "pad": 1.0}
    ax_b.text(1.0, y_div + 0.09, "Annual Fluctuations (YoY Growth)", ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=COLORS["footer"], bbox=div_bbox, zorder=5)
    ax_b.text(1.0, y_div - 0.09, "Long-Term Economic Specialization", ha="left", va="top", fontsize=7.2, fontweight="bold", color=COLORS["aggie_blue"], bbox=div_bbox, zorder=5)

    for ry, rtxt, rcol in [
        (y_pos[5], "80% Economic", COLORS["aggie_blue"]),
        (y_pos[4], "70% Economic", red_outline),
        (y_pos[3], "44% Non-Economic", COLORS["footer"]),
        (y_pos[2], "54% Non-Economic", COLORS["hunter_green"]),
        (y_pos[0], "71% Nature & People", red_outline),
    ]:
        ax_b.text(102.2, ry, rtxt, ha="left", va="center", fontsize=7.4, fontweight="bold", color=rcol, clip_on=False, zorder=5)

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl in spec_order], fontsize=7.4, linespacing=1.06)
    ax_b.set_ylim(-0.56, 6.24)
    ax_b.set_xlim(0, 100)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.7)
    format_economist_axes(ax_b, kind="barh", grid=True)
    ax_b.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
    ax_b.set_axisbelow(True)
    ax_b.set_xlabel("Relative share of total explanatory influence (%)", fontsize=7.8, color=COLORS["footer"], labelpad=3)

    fig.text(0.025, 0.317, "C. Top 10 drivers of typical-year growth (excl. 2020–21)", ha="left", va="bottom", fontsize=panel_title_fs, fontweight="bold", color=COLORS["ink"])
    fig.text(0.535, 0.317, "D. Top 10 drivers of long-term economic specialization", ha="left", va="bottom", fontsize=panel_title_fs, fontweight="bold", color=COLORS["ink"])

    for ax_sub, sk in ((ax_c, "orsa_real_va_yoy_pct_nocovid"), (ax_d, "orsa_gdp_share_pct")):
        sub = glob_df[glob_df["spec_key"] == sk].head(10).iloc[::-1].reset_index(drop=True)
        y = np.arange(len(sub))
        ax_sub.barh(y, sub["pct_share"], height=0.68, color=[DOMAIN_COLORS[d] for d in sub["domain"]], edgecolor="none", zorder=3)
        plain_lbls = [PLAIN_ENGLISH_LABELS.get(f, lbl) for f, lbl in zip(sub["feature"], sub["feature_label"], strict=False)]
        ax_sub.set_yticks(y)
        ax_sub.set_yticklabels(plain_lbls, fontsize=7.3, color=COLORS["ink"])
        ax_sub.set_xlim(0, 26.5)
        ax_sub.set_xticks([0, 5, 10, 15, 20])
        ax_sub.set_xticklabels(["0%", "5%", "10%", "15%", "20%"], fontsize=7.6)
        format_economist_axes(ax_sub, kind="barh", grid=True)
        ax_sub.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
        ax_sub.set_axisbelow(True)
        ax_sub.set_xlabel("Share of explanatory influence (%)", fontsize=7.7, color=COLORS["footer"], labelpad=3)
        for i, r in sub.iterrows():
            sign = "+" if r["spearman_direction"] > 0.08 else ("−" if r["spearman_direction"] < -0.08 else "±")
            ax_sub.annotate(f"{r['pct_share']:.1f}% ({sign})", (r["pct_share"], i), xytext=(3.5, 0), textcoords="offset points", va="center", ha="left", fontsize=7.1, fontweight="medium", color=COLORS["ink"], zorder=4)

    fig.patch.set_facecolor(COLORS["fighting_white"])
    for ax in fig.axes:
        ax.set_facecolor(COLORS["fighting_white"])

    out_pdf = out_dir / "fig2_treeshap_domains.pdf"
    fig.savefig(out_pdf, format="pdf", bbox_inches=None)
    plt.close(fig)
    return out_pdf


def build_fig3b_thresholds_heat_lands(out_dir: Path) -> Path:
    """Figure 3 (Panels C–D): Summer cooling degree days and National Park/Forest land thresholds."""
    set_theme(mode="print")
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    s_gdp = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_gdp_share_pct.parquet")
    fig_b, axes_b = plt.subplots(1, 2, figsize=(7.5, 3.28))
    fig_b.subplots_adjust(left=0.075, right=0.975, top=0.885, bottom=0.175, wspace=0.20)
    style_kw = {"compact": True, "title_fs": 8.3, "xlabel_fs": 7.9, "note_fs": 7.1, "callout_fs": 7.0, "tick_fs": 7.5}

    _plot_threshold_panel(
        axes_b[0],
        s_gdp["val__cdd_annual"].to_numpy(),
        s_gdp["shap__cdd_annual"].to_numpy(),
        panel_title="C. Extreme summer heat caps GDP specialization",
        xlabel="Annual summer heat exposure (cooling degree days)",
        ylabel_note="Estimated effect on outdoor share of GDP (pct pts)",
        dot_color=COLORS["watermelon"],
        trend_color=COLORS["aggie_blue"],
        threshold_x=1000.0,
        callout_text="Advantage disappears\nabove ~1,000 heat units",
        callout_xy=(1000.0, -0.05),
        callout_xytext=(1580.0, 0.065),
        **style_kw,
    )
    axes_b[0].text(
        0.985,
        0.835,
        "WHAT IS A HEAT UNIT?\nCooling Degree Days: daily\ndegrees above 65°F, summed\nyearly (85°F day = 20 units).",
        transform=axes_b[0].transAxes,
        ha="right",
        va="top",
        multialignment="left",
        fontsize=6.25,
        linespacing=1.24,
        color="#2C3844",
        bbox={"boxstyle": "round,pad=0.38,rounding_size=0.22", "facecolor": "#F6F8FA", "edgecolor": "#C9D4DF", "linewidth": 0.65, "alpha": 0.96},
        zorder=6,
    )
    _plot_threshold_panel(
        axes_b[1],
        s_gdp["val__nps_usfs_land_share_pct"].to_numpy(),
        s_gdp["shap__nps_usfs_land_share_pct"].to_numpy(),
        panel_title="D. National parks & forests lift GDP specialization",
        xlabel="National Park & Forest land (% of state land area)",
        ylabel_note="Estimated effect on outdoor share of GDP (pct pts)",
        dot_color=COLORS["sage_green"],
        trend_color=COLORS["hunter_green"],
        threshold_x=9.0,
        callout_text="Step-change boost\nby 8–10% land share",
        callout_xy=(9.5, 0.205),
        callout_xytext=(17.5, -0.26),
        **style_kw,
    )

    fig_b.patch.set_facecolor(COLORS["fighting_white"])
    for ax in fig_b.axes:
        ax.set_facecolor(COLORS["fighting_white"])

    out_pdf = out_dir / "fig3b_thresholds_heat_lands.pdf"
    fig_b.savefig(out_pdf, format="pdf", bbox_inches=None)
    plt.close(fig_b)
    return out_pdf


def build_fig5_state_policy_archetypes(out_dir: Path, cluster_bundle: dict | None = None) -> Path:
    """Figure 5 (Panels A–C): Supervised TreeSHAP clusters & signed four-domain signatures."""
    set_theme(mode="print")
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    if cluster_bundle is None:
        cluster_bundle = run_archetype_clustering(write_tables=False)

    st = cluster_bundle["clusters_df"].copy()
    st["cagr_pct"] = st["cagr_2012_2025_pct"]
    arch_order: tuple[str, ...] = cluster_bundle["arch_order"]
    dom_means_g: dict[str, dict[str, float]] = cluster_bundle["dom_means_growth"]
    dom_means_s: dict[str, dict[str, float]] = cluster_bundle["dom_means_share"]

    counts = st["archetype"].value_counts().to_dict()
    arch_labels = {a: f"{a} (n = {counts[a]})" for a in arch_order}
    arch_colors = {
        arch_order[0]: COLORS["hunter_green"],
        arch_order[1]: COLORS["sky_blue"],
        arch_order[2]: COLORS["tangerine"],
    }
    arch_markers = {arch_order[0]: "o", arch_order[1]: "s", arch_order[2]: "^"}
    dom_display = {
        "economic": "Economic &\nInfrastructure",
        "environmental": "Nature, Climate\n& Public Lands",
        "social": "People, Lifestyle\n& Migration",
        "political": "Public Policy\n& Funding",
    }

    fig = plt.figure(figsize=(9.8, 5.45))
    gs_a = fig.add_gridspec(1, 1, left=0.060, right=0.612, top=0.865, bottom=0.100)
    gs_b = fig.add_gridspec(1, 1, left=0.752, right=0.984, top=0.865, bottom=0.552)
    gs_c = fig.add_gridspec(1, 1, left=0.752, right=0.984, top=0.402, bottom=0.100)

    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_b = fig.add_subplot(gs_b[0, 0])
    ax_c = fig.add_subplot(gs_c[0, 0])

    arch_handles = [
        Line2D([0], [0], marker=arch_markers[a], color="none", markerfacecolor=arch_colors[a], markeredgecolor=COLORS["fighting_white"], markeredgewidth=0.6, markersize=6.6, label=arch_labels[a])
        for a in arch_order
    ]
    fig.legend(arch_handles, [arch_labels[a] for a in arch_order], loc="upper center", bbox_to_anchor=(0.50, 0.992), ncol=3, frameon=False, fontsize=7.9, handlelength=1.1, handletextpad=0.35, columnspacing=1.15, borderaxespad=0.0)

    fig.text(0.018, 0.880, "A. Supervised TreeSHAP clusters mapped to 2025 specialization & growth", ha="left", va="bottom", fontsize=8.6, fontweight="bold", color=COLORS["ink"])

    med_x = float(st["gdp_share_2025"].median())
    med_y = float(st["cagr_pct"].median())
    ax_a.axvline(med_x, color=COLORS["gray"], lw=0.90, ls="--", zorder=1)
    ax_a.axhline(med_y, color=COLORS["gray"], lw=0.90, ls="--", zorder=1)

    marker_size = 38
    marker_r_pt = float(np.sqrt(marker_size / np.pi))
    for arch in arch_order:
        sub_a = st[st["archetype"] == arch]
        ax_a.scatter(sub_a["gdp_share_2025"], sub_a["cagr_pct"], s=marker_size, marker=arch_markers[arch], color=arch_colors[arch], alpha=0.90, edgecolor=COLORS["fighting_white"], linewidth=0.65, zorder=3)

    excl_artists = [
        ax_a.text(med_x + 0.08, 5.32, f"U.S. median ({med_x:.2f}%)", fontsize=6.9, color=COLORS["footer"], ha="left", va="top", zorder=2),
        ax_a.text(6.26, med_y + 0.10, f"U.S. median (+{med_y:.1f}%/yr)", fontsize=6.9, color=COLORS["footer"], ha="right", va="bottom", zorder=2),
    ]

    ax_a.set_xlim(1.24, 6.32)
    ax_a.set_ylim(-0.68, 5.45)
    ax_a.set_xticks([2, 3, 4, 5, 6])
    ax_a.set_yticks([0, 1, 2, 3, 4, 5])
    format_economist_axes(ax_a, kind="scatter", grid=True)
    ax_a.grid(True, linestyle="-", linewidth=0.52, color=COLORS["grid"])
    ax_a.tick_params(axis="both", labelsize=7.7, pad=3.2)
    ax_a.set_xlabel("Outdoor recreation share of state GDP in 2025 (%)", fontsize=8.0, color=COLORS["ink"], labelpad=4.0)
    ax_a.set_ylabel("Average annual real growth, 2012–2025 (%/yr)", fontsize=8.0, color=COLORS["ink"], labelpad=4.0)

    _place_all_50_state_labels(fig, ax_a, st, excl_artists, state_fs=6.4, marker_radius_pt=marker_r_pt, leader_threshold_pt=7.0)

    def _plot_domain_bars(ax: plt.Axes, means_dict: dict[str, dict[str, float]], xlim: tuple[float, float], xticks: list[float], xlabel: str, panel_hdr_y: float, panel_hdr_txt: str) -> None:
        fig.text(0.642, panel_hdr_y, panel_hdr_txt, ha="left", va="bottom", fontsize=8.3, fontweight="bold", color=COLORS["ink"])
        y_base = np.arange(len(DOM_ORDER))[::-1]
        bar_h = 0.235
        offsets = [+bar_h, 0.0, -bar_h]
        ax.axvline(0.0, color=COLORS["ink"], lw=0.85, zorder=2)

        for arch, dy in zip(arch_order, offsets, strict=False):
            vals = [means_dict[arch][d] for d in DOM_ORDER]
            ax.barh(y_base + dy, vals, height=bar_h * 0.90, color=arch_colors[arch], edgecolor="none", alpha=0.92, zorder=3)
            for yb, v in zip(y_base, vals, strict=False):
                if abs(v) >= 0.14:
                    ha = "left" if v >= 0 else "right"
                    dx_pt = 2.6 if v >= 0 else -2.6
                    lbl_txt = f"+{v:.2f}" if v >= 0 else f"\u2212{abs(v):.2f}"
                    ax.annotate(lbl_txt, (v, yb + dy), xytext=(dx_pt, 0), textcoords="offset points", va="center", ha=ha, fontsize=6.4, fontweight="bold", color=COLORS["ink"], zorder=4)

        ax.set_yticks(y_base)
        ax.set_yticklabels([dom_display[d] for d in DOM_ORDER], fontsize=7.0, linespacing=1.02, color=COLORS["ink"])
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"+{x:.1f}" if x > 0 else (f"\u2212{abs(x):.1f}" if x < 0 else "0") for x in xticks], fontsize=7.2)
        ax.set_ylim(-0.55, 3.55)
        format_economist_axes(ax, kind="barh", grid=True)
        ax.xaxis.grid(True, linestyle="-", linewidth=0.50, color=COLORS["grid"])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel, fontsize=7.4, color=COLORS["footer"], labelpad=2.5)

    _plot_domain_bars(ax_b, dom_means_g, (-0.62, 0.80), [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6], "Mean TreeSHAP shift (pp/yr vs. U.S. mean)", 0.880, "B. Annual fluctuations TreeSHAP signature")
    _plot_domain_bars(ax_c, dom_means_s, (-0.62, 0.80), [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6], "Mean TreeSHAP shift (pp of state GDP vs. mean)", 0.418, "C. Economic specialization TreeSHAP signature")

    fig.patch.set_facecolor(COLORS["fighting_white"])
    for ax in fig.axes:
        ax.set_facecolor(COLORS["fighting_white"])

    out_pdf = out_dir / "fig5_state_policy_archetypes.pdf"
    fig.savefig(out_pdf, format="pdf", bbox_inches=None)
    plt.close(fig)
    return out_pdf


def generate_all_manuscript_figures(
    out_dir: Path = DEFAULT_MANUSCRIPT_FIG_DIR,
    *,
    cluster_bundle: dict | None = None,
) -> list[Path]:
    """Generate all 6 main-text and 3 SI pure-vector PDF figures into ``out_dir``."""
    set_global_seed(SEED)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []
    generated.append(build_fig1_spatial_temporal_overview(out_dir))
    generated.append(build_fig2_treeshap_domains(out_dir))
    generated.append(build_fig3b_thresholds_heat_lands(out_dir))
    generated.append(build_fig5_state_policy_archetypes(out_dir, cluster_bundle=cluster_bundle))

    # Render clean title-free shared figures in a scratch dir so only clean PDFs land in out_dir
    with tempfile.TemporaryDirectory(prefix="orsa_manuscript_figs_") as tmp:
        tmp_dir = Path(tmp)
        make_fig06_split_thresholds(clean=True, out_dir=tmp_dir)
        make_fig_app02_causal_dml_vs_twfe(clean=True, out_dir=tmp_dir)
        make_fig_app01_ml_cv_benchmarks(clean=True, out_dir=tmp_dir)
        make_fig05_state_growth_anatomy(clean=True, out_dir=tmp_dir)
        render_vector_methodology_diagram(tmp_dir / "methodology_diagram.png", export_vector_formats=True)

        copy_map = {
            "fig06a_thresholds_work_and_housing.pdf": "fig3a_thresholds_work_housing.pdf",
            "fig_app02_causal_dml_vs_twfe.pdf": "fig4_causal_dml_vs_twfe.pdf",
            "methodology_diagram.pdf": "figS1_methodology_diagram.pdf",
            "fig_app01_ml_cv_benchmarks.pdf": "figS2_cv_benchmarks.pdf",
            "fig05_state_growth_anatomy.pdf": "figS3_state_growth_anatomy.pdf",
        }
        for src_name, dst_name in copy_map.items():
            dst = out_dir / dst_name
            shutil.copy2(tmp_dir / src_name, dst)
            generated.append(dst)

    logger.info("Generated %d manuscript and SI vector PDFs in %s", len(generated), out_dir)
    return sorted(generated)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all manuscript and SI vector PDF figures.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_MANUSCRIPT_FIG_DIR,
        help="Output directory for generated manuscript/SI PDFs.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    files = generate_all_manuscript_figures(out_dir=args.out_dir)
    for f in files:
        print(f"  {f.name:40s} ({f.stat().st_size / 1024:6.1f} KB)")


if __name__ == "__main__":
    main()
