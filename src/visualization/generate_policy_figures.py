"""Executive-ready, standalone figure suite for the IORT Policy Report.

Adheres strictly to the USU x Economist Visual Style Guide with pure Fighting White
(``#FFFFFF``) canvases, Aggie Blue (``#0F2439``) structural anchors, colorblind-safe
brand tokens, takeaway headlines, plain-English axis labels, and direct in-chart
callouts. Zero statistical, econometric, or machine learning terminology appears in
any rendered title, subtitle, axis label, annotation, legend, note, or source.

Policy Report Figures (300 DPI PNG + vector PDF/SVG in ``outputs/figures/``):
1. ``fig01_us_choropleth_orsa_2025`` — 50-state outdoor recreation GDP share & growth map.
2. ``fig02_national_and_regional_trajectories`` — Core recreation vs. travel/tourism & regions.
3. ``fig03_domain_drivers_comparison`` — Four major factor groups across growth & GDP reliance.
4. ``fig04_top_drivers_growth_vs_level`` — Top 10 state factors ranked by share of influence (%).
5. ``fig05_state_growth_anatomy`` — Growth anatomy of America's fastest-growing vs. lagging states.
6. ``fig06_nonlinear_thresholds`` — Tipping points in remote work, housing costs, heat, & federal lands.
7. ``fig07_policy_and_hazard_impacts`` — Estimated impact of state investments, governance, & smoke.
8. ``fig08_state_policy_archetypes`` — 50-state strategic outdoor recreation playbooks quadrant.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from src.config import PATHS, SEED, set_global_seed
from src.constants import FIPS_TO_BEA_REGION, VALID_STATE_FIPS
from src.ingestion.http_utils import build_http_session, download_cached
from src.visualization.usu_economist_viz import (
    COLORS,
    add_economist_chrome,
    add_recession_band,
    format_economist_axes,
    get_colormap,
    save_figure,
    set_theme,
)

logger = logging.getLogger(__name__)

CENSUS_STATES_SHP_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip"
SOURCE_INSTITUTION = "Institute of Outdoor Recreation and Tourism, Utah State University"

# Canonical semantic domain palette using exact USU brand tokens
DOMAIN_COLORS: dict[str, str] = {
    "economic": COLORS["aggie_blue"],        # #0F2439
    "environmental": COLORS["hunter_green"], # #124734
    "social": COLORS["sky_blue"],            # #288DC2
    "political": COLORS["tangerine"],        # #F58220
}
DOMAIN_LABELS: dict[str, str] = {
    "economic": "Economic & Infrastructure",
    "environmental": "Nature, Climate & Public Lands",
    "social": "People, Lifestyle & Migration",
    "political": "Public Policy & Funding",
}

# Plain-English display dictionary (zero statistical/econometric/technical acronyms)
PLAIN_ENGLISH_LABELS: dict[str, str] = {
    "unemployment_rate_pct_chg_pp": "Annual Change in Unemployment",
    "unemployment_rate_pct": "State Unemployment Rate",
    "faa_enplanements_pc_yoy_pct": "Commercial Air Passenger Growth",
    "faa_enplanements_pc_lag1": "Air Passengers per Resident",
    "non_orsa_real_gdp_yoy_pct": "Broader State Economic Growth",
    "broadband_adoption_pct_lag1": "Household Broadband Access",
    "winter_temp_anomaly_f": "Milder Winter Temperatures",
    "state_local_tax_burden_pct_lag1": "State & Local Tax Burden",
    "wfh_share_pct_lag1": "Remote-Work Adoption Rate",
    "physical_inactivity_pct_lag1": "Physical Inactivity Rate",
    "poor_air_quality_days": "Wildfire Smoke / Poor Air Days",
    "fhfa_hpi_yoy_pct_lag1": "Recent Home Price Growth",
    "log1p_population": "Total State Population",
    "public_land_share_pct": "Public Protected Land Share",
    "nps_usfs_land_share_pct": "National Park & Forest Share",
    "urbanization_rate_pct": "Urban Population Share",
    "cdd_annual": "Extreme Summer Heat",
    "temp_mean_f": "Average Annual Temperature",
    "hdd_annual": "Four-Season / Cooler Climate",
    "land_use_reg_index": "Local Land-Use Restrictions",
    "pop_growth_yoy_pct_lag1": "State Population Growth",
    "median_age_lag1": "Resident Median Age",
    "log1p_wildfire_acres_burned_per_1000sqmi": "Wildfire Activity",
    "rpp_all_items_lag1": "Overall Cost of Living",
    "rpp_housing_lag1": "Housing Rent Cost Index",
    "parks_rec_exp_real_pc_lag1": "Parks & Recreation Spending",
    "natural_res_exp_real_pc_lag1": "Natural Resource Spending",
    "obesity_prevalence_pct_lag1": "Adult Obesity Rate",
    "net_domestic_migration_rate_lag1": "Domestic In-Migration Rate",
    "real_pc_personal_income_lag1": "Income per Resident",
    "pct_bachelors_plus_lag1": "College-Educated Workforce",
    "lwcf_apportionment_real_pc_lag1": "Federal Conservation Grants",
    "rtp_apportionment_real_pc_lag1": "Federal Trail Grants",
    "fhwa_vmt_pc_lag1": "Highway Travel per Resident",
    "water_area_share_pct": "Water & Lake Area Share",
    "has_ocean_or_great_lakes_coast": "Ocean or Great Lakes Coast",
    "has_state_oor": "State Office of Outdoor Recreation",
    "oor_years_since_est": "Years With State Outdoor Office",
    "temp_anomaly_f": "Annual Temperature Departure",
    "precip_anomaly_pct": "Annual Rainfall Departure",
    "drought_pdsi_mean": "Drought Conditions",
    "usdm_severe_drought_pct": "Severe Drought Area",
    "pm25_annual_mean": "Fine Particle Air Pollution",
    "share_age_25_44_pct_lag1": "Prime Working-Age Share (25–44)",
    "share_age_65_plus_pct_lag1": "Retiree Share (Age 65+)",
}


def _ensure_white_canvas(fig: plt.Figure) -> None:
    """Guarantee pure Fighting White (#FFFFFF) canvas on figure and every axes."""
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


def _save_policy_fig(fig: plt.Figure, stem: str, out_dir: Path | None = None) -> Path:
    """Ensure pure white background and save PNG (300 DPI), PDF, and SVG."""
    target_dir = out_dir or PATHS.outputs_figures
    target_dir.mkdir(parents=True, exist_ok=True)
    _ensure_white_canvas(fig)
    save_figure(fig, target_dir / stem, formats=("png", "pdf", "svg"), dpi=300)
    plt.close(fig)
    return target_dir / f"{stem}.png"


def _load_us_states_gdf() -> gpd.GeoDataFrame:
    """Load official U.S. Census 20m state cartographic boundaries (offline-first)."""
    processed_zip = PATHS.data_processed / "cb_2023_us_state_20m.zip"
    if processed_zip.is_file():
        zip_path = processed_zip
    else:
        shp_dir = PATHS.data_raw / "shapefiles"
        zip_path = shp_dir / "cb_2023_us_state_20m.zip"
        if not zip_path.is_file():
            session = build_http_session()
            download_cached(session, CENSUS_STATES_SHP_URL, zip_path, timeout=60, force=False)
    gdf = gpd.read_file(f"zip://{zip_path}")
    gdf = gdf[gdf["STATEFP"].isin(VALID_STATE_FIPS)].copy()
    gdf = gdf.rename(columns={"STATEFP": "state_fips"})
    return gdf


# Official 8 BEA Economic Region label anchors in EPSG:5070 (Albers Equal Area)
# Tuple: (label_x, label_y, display_text, leader_target_xy_or_None)
BEA_REGION_LABEL_SPECS: dict[str, tuple[float, float, str, tuple[float, float] | None]] = {
    "Far West": (-1_935_000, 1_960_000, "FAR\nWEST", None),
    "Rocky Mountain": (-1_140_000, 2_050_000, "ROCKY\nMOUNTAIN", None),
    "Southwest": (-450_000, 1_040_000, "SOUTHWEST", None),
    "Plains": (-110_000, 2_130_000, "PLAINS", None),
    "Great Lakes": (735_000, 2_150_000, "GREAT\nLAKES", None),
    "Southeast": (770_000, 1_020_000, "SOUTHEAST", None),
    "Mideast": (2_130_000, 1_900_000, "MID-\nATLANTIC", (1_720_000, 2_080_000)),
    "New England": (2_340_000, 2_480_000, "NEW\nENGLAND", (2_030_000, 2_530_000)),
}


def _plot_us_choropleth_panel(
    ax: plt.Axes,
    gdf: gpd.GeoDataFrame,
    value_col: str,
    cmap: matplotlib.colors.Colormap,
    norm: Normalize,
    panel_title: str,
    cbar_label: str,
    cbar_ticks: list[float],
    cbar_fmt: str,
    callouts: list[tuple[str, str, tuple[float, float]]] | None = None,
    *,
    stacked_layout: bool = False,
) -> None:
    """Render CONUS + AK/HI choropleth with bold 8-region BEA outlines and labels."""
    work = gdf.copy()
    if "bea_region" not in work.columns:
        work["bea_region"] = work["state_fips"].map(FIPS_TO_BEA_REGION)

    conus = work[~work["state_fips"].isin(["02", "15"])].to_crs("EPSG:5070")
    conus_regions = conus.dissolve(by="bea_region")
    alaska = work[work["state_fips"] == "02"].to_crs("EPSG:3338")
    hawaii = work[work["state_fips"] == "15"].to_crs("EPSG:4326")

    # 1. State choropleth fills with thin white state lines
    conus.plot(
        column=value_col,
        cmap=cmap,
        norm=norm,
        linewidth=0.42,
        edgecolor=COLORS["fighting_white"],
        ax=ax,
        zorder=1,
    )
    # 2. Bold 8-region BEA boundaries (white halo + Aggie Blue stroke so borders pop over dark fills)
    conus_regions.boundary.plot(
        ax=ax,
        color=COLORS["fighting_white"],
        linewidth=2.1 if stacked_layout else 1.9,
        zorder=2,
    )
    conus_regions.boundary.plot(
        ax=ax,
        color=COLORS["aggie_blue"],
        linewidth=1.25 if stacked_layout else 1.15,
        zorder=3,
    )

    ax.set_axis_off()
    title_fs = 9.2 if stacked_layout else 8.6
    if stacked_layout:
        ax.text(
            -0.25,
            1.02,
            panel_title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=title_fs,
            fontweight="bold",
            color=COLORS["ink"],
            zorder=7,
        )
    else:
        ax.set_title(panel_title, loc="left", fontsize=title_fs, fontweight="bold", color=COLORS["ink"], pad=4)

    minx, miny, maxx, maxy = conus.total_bounds
    yrange = maxy - miny
    if stacked_layout:
        ax.set_xlim(minx - 120_000, maxx + 760_000)
        ax.set_ylim(miny - 0.13 * yrange, maxy + 0.13 * yrange)
    else:
        ax.set_xlim(minx - 80_000, maxx + 620_000)
        ax.set_ylim(miny - 0.28 * yrange, maxy + 0.14 * yrange)

    # 3. Direct BEA Region labels (all 8 regions) with crisp translucent white stroke
    reg_fs = 6.9 if stacked_layout else 5.8
    halo = [pe.withStroke(linewidth=2.5 if stacked_layout else 2.2, foreground=COLORS["fighting_white"], alpha=0.94)]
    for _, (lx, ly, txt, anchor) in BEA_REGION_LABEL_SPECS.items():
        if anchor is None:
            ax.text(
                lx,
                ly,
                txt,
                ha="center",
                va="center",
                fontsize=reg_fs,
                fontweight="bold",
                color=COLORS["aggie_blue"],
                path_effects=halo,
                linespacing=0.95,
                zorder=5,
            )
        else:
            ax.annotate(
                txt,
                xy=anchor,
                xytext=(lx, ly),
                ha="left",
                va="center",
                fontsize=reg_fs,
                fontweight="bold",
                color=COLORS["aggie_blue"],
                path_effects=halo,
                linespacing=0.95,
                arrowprops={"arrowstyle": "-", "color": COLORS["aggie_blue"], "lw": 0.72},
                zorder=5,
            )

    # 4. Direct callouts for standout states (cleanly clear of all 8 region labels)
    if callouts:
        conus_idx = conus.set_index("STUSPS")
        callout_fs = 7.0 if stacked_layout else 6.2
        for abbr, label, (dx, dy) in callouts:
            if abbr not in conus_idx.index:
                continue
            pt = conus_idx.loc[abbr].geometry.representative_point()
            ax.annotate(
                label,
                xy=(pt.x, pt.y),
                xytext=(pt.x + dx, pt.y + dy),
                fontsize=callout_fs,
                fontweight="bold",
                color=COLORS["ink"],
                ha="center",
                va="center",
                bbox={
                    "facecolor": COLORS["fighting_white"],
                    "edgecolor": COLORS["gray"],
                    "alpha": 0.94,
                    "pad": 1.3,
                    "lw": 0.55,
                },
                arrowprops={"arrowstyle": "-", "color": COLORS["ink"], "lw": 0.70},
                zorder=6,
            )

    # 5. Alaska & Hawaii insets with Far West BEA region border & label
    ak_rect = [-0.26, 0.46, 0.25, 0.46] if stacked_layout else [0.00, 0.025, 0.27, 0.29]
    hi_rect = [-0.24, 0.07, 0.21, 0.28] if stacked_layout else [0.275, 0.025, 0.17, 0.21]
    inset_lbl_fs = 6.5 if stacked_layout else 5.7

    ax_ak = ax.inset_axes(ak_rect)
    alaska.plot(
        column=value_col,
        cmap=cmap,
        norm=norm,
        linewidth=0.72,
        edgecolor=COLORS["aggie_blue"],
        ax=ax_ak,
    )
    ax_ak.set_xlim(-2_150_000, 1_550_000)
    ax_ak.set_ylim(180_000, 2_450_000)
    ax_ak.set_axis_off()
    ax_ak.set_facecolor("none")
    ax_ak.text(
        0.46,
        -0.03,
        "AK (Far West)",
        transform=ax_ak.transAxes,
        ha="center",
        va="top",
        fontsize=inset_lbl_fs,
        fontweight="bold",
        color=COLORS["aggie_blue"],
    )

    ax_hi = ax.inset_axes(hi_rect)
    hawaii.plot(
        column=value_col,
        cmap=cmap,
        norm=norm,
        linewidth=0.65,
        edgecolor=COLORS["aggie_blue"],
        ax=ax_hi,
    )
    ax_hi.set_xlim(-160.5, -154.5)
    ax_hi.set_ylim(18.2, 22.4)
    ax_hi.set_axis_off()
    ax_hi.set_facecolor("none")
    ax_hi.text(
        0.50,
        -0.05,
        "HI (Far West)",
        transform=ax_hi.transAxes,
        ha="center",
        va="top",
        fontsize=inset_lbl_fs,
        fontweight="bold",
        color=COLORS["aggie_blue"],
    )

    # 6. Colorbar (vertical on right for 2x1 stacked clean layout; horizontal below for 1x2 full layout)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    if stacked_layout:
        cax = ax.inset_axes([1.06, 0.08, 0.030, 0.80])
        cbar = ax.figure.colorbar(sm, cax=cax, orientation="vertical")
        cbar.outline.set_linewidth(0.5)
        cbar.outline.set_edgecolor(COLORS["gray"])
        cbar.set_ticks(cbar_ticks)
        cbar.set_ticklabels([cbar_fmt.format(t) for t in cbar_ticks])
        cbar.ax.tick_params(labelsize=7.5, length=2.4, color=COLORS["footer"], labelcolor=COLORS["ink"])
        cbar.set_label(cbar_label, fontsize=7.9, color=COLORS["ink"], labelpad=5)
    else:
        cax = ax.inset_axes([0.07, -0.09, 0.80, 0.052])
        cbar = ax.figure.colorbar(sm, cax=cax, orientation="horizontal")
        cbar.outline.set_linewidth(0.5)
        cbar.outline.set_edgecolor(COLORS["gray"])
        cbar.set_ticks(cbar_ticks)
        cbar.set_ticklabels([cbar_fmt.format(t) for t in cbar_ticks])
        cbar.ax.tick_params(labelsize=7.2, length=2.3, color=COLORS["footer"], labelcolor=COLORS["ink"])
        cbar.set_label(cbar_label, fontsize=7.6, color=COLORS["ink"], labelpad=2.5)


def make_fig01_choropleth(
    panel_df: pd.DataFrame, *, clean: bool = False, out_dir: Path | None = None
) -> None:
    """Figure 1: 2025 Outdoor Recreation Share of State GDP & 2012–2025 Real Growth (7.5w x 5.45t)."""
    set_theme(mode="print")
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

    # Exact 7.5w x 5.45t aspect ratio:
    # - Clean version (no title/subtitle/note) stacks 2x1 to fill 96% of 7.5 x 5.45 with large maps
    # - Full version uses 1x2 side-by-side to balance Economist chrome cleanly within 7.5 x 5.45
    if clean:
        fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.45))
        fig.subplots_adjust(left=0.165, right=0.810, top=0.935, bottom=0.025, hspace=0.15)
        callouts_a = [
            ("MT", "MT: 4.9%", (-90_000, 470_000)),
            ("VT", "VT: 4.4%", (-420_000, 390_000)),
        ]
        callouts_b = [
            ("ID", "ID: +4.9%/yr", (-310_000, 490_000)),
            ("TN", "TN: +4.5%/yr", (1_160_000, -140_000)),
            ("LA", "LA: −0.4%/yr", (-180_000, -450_000)),
        ]
        cbar_lbl_a = "Share of state\neconomy (% GDP)"
        cbar_lbl_b = "Avg. annual real\ngrowth (%/yr)"
    else:
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 5.45))
        fig.subplots_adjust(left=0.012, right=0.988, top=0.77, bottom=0.22, wspace=0.015)
        callouts_a = [
            ("MT", "MT: 4.9%", (-90_000, 510_000)),
            ("VT", "VT: 4.4%", (-380_000, 410_000)),
        ]
        callouts_b = [
            ("ID", "ID: +4.9%/yr", (-270_000, 530_000)),
            ("TN", "TN: +4.5%/yr", (1_180_000, -150_000)),
            ("LA", "LA: −0.4%/yr", (-110_000, -450_000)),
        ]
        cbar_lbl_a = "Share of state economy (% of GDP)"
        cbar_lbl_b = "Average annual real growth (%/year)"

    _plot_us_choropleth_panel(
        axes[0],
        gdf,
        "orsa_gdp_share_2025",
        cmap=get_colormap("sequential_blue"),
        norm=Normalize(vmin=1.0, vmax=6.2),
        panel_title="A. Outdoor recreation share of state GDP, 2025",
        cbar_label=cbar_lbl_a,
        cbar_ticks=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        cbar_fmt="{:.0f}%",
        callouts=callouts_a,
        stacked_layout=clean,
    )
    _plot_us_choropleth_panel(
        axes[1],
        gdf,
        "real_va_cagr_pct",
        cmap=get_colormap("diverging_usu_r"),
        norm=TwoSlopeNorm(vmin=-0.5, vcenter=med_cagr, vmax=5.0),
        panel_title="B. Average annual real growth, 2012–2025",
        cbar_label=cbar_lbl_b,
        cbar_ticks=[0.0, 1.3, round(med_cagr, 1), 3.8, 5.0],
        cbar_fmt="{:+.1f}%",
        callouts=callouts_b,
        stacked_layout=clean,
    )

    if not clean:
        add_economist_chrome(
            fig,
            "Mountain West leads outdoor reliance; Idaho, Tennessee, and Utah grew fastest",
            "Outdoor recreation share of state GDP in 2025 (left) and average annual inflation-adjusted growth, 2012–2025 (right), by BEA region",
            source=f"Analysis of U.S. Bureau of Economic Analysis (ORSA & State GDP) data, 2012–2025 | {SOURCE_INSTITUTION}",
            note=f"Bold outlines delineate the eight BEA Economic Regions used in regional comparisons. Right map centered on 50-state median (+{med_cagr:.1f}%/yr). Highest 2025 GDP shares: HI (6.1%), AK (5.3%), MT (4.9%), VT (4.4%), WY (4.4%).",
            title_size=11.4,
            subtitle_size=8.3,
            footer_size=6.8,
        )
    _save_policy_fig(fig, "fig01_us_choropleth_orsa_2025", out_dir=out_dir)


def make_fig02_trajectories(
    panel_df: pd.DataFrame, *, clean: bool = False, out_dir: Path | None = None
) -> None:
    """Figure 2: Core Outdoor Activities vs. Supporting Travel & Tourism & Regional Trajectories (7.5w x 5.24t)."""
    set_theme(mode="print")
    if clean:
        fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.24))
        fig.subplots_adjust(left=0.085, right=0.645, top=0.925, bottom=0.075, hspace=0.30)
    else:
        fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.24))
        fig.subplots_adjust(left=0.085, right=0.645, top=0.765, bottom=0.180, hspace=0.48)

    us_ann = panel_df.groupby("year", as_index=False)[
        ["orsa_real_va", "orsa_conv_real_va", "orsa_supp_real_va"]
    ].sum()
    for col in ("orsa_real_va", "orsa_conv_real_va", "orsa_supp_real_va"):
        us_ann[f"{col}_idx"] = (us_ann[col] / float(us_ann.loc[us_ann["year"] == 2012, col].iloc[0])) * 100.0

    # Shared helper for crisp right-hand endpoint dots, leader ticks, and rich direct labels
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
            s=22,
            color=line_color,
            edgecolor=COLORS["fighting_white"],
            linewidth=0.6,
            zorder=5,
            clip_on=False,
        )
        # Clean elbow connector from endpoint dot into right-hand label gutter
        ax.plot(
            [x_end + 0.14, x_end + 0.42, x_end + 0.62],
            [y_end, y_label, y_label],
            color=line_color,
            lw=0.85,
            alpha=0.85,
            clip_on=False,
            zorder=4,
        )
        if secondary:
            ax.text(
                x_end + 0.72,
                y_label + 1.2,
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
                x_end + 0.72,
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
                x_end + 0.72,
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

    title_fs = 9.3 if clean else 8.7
    annot_fs = 7.7 if clean else 7.2
    lbl_fs = 8.2 if clean else 7.7
    sub_lbl_fs = 7.2 if clean else 6.8

    # -----------------------------------------------------------------------
    # PANEL A: National Industry Segments
    # -----------------------------------------------------------------------
    ax0 = axes[0]
    add_recession_band(ax0, 2019.6, 2021.4, label="")
    ax0.text(
        2020.5,
        163.0,
        "COVID-19",
        ha="center",
        va="bottom",
        fontsize=7.2 if clean else 6.7,
        color=COLORS["footer"],
    )
    ax0.plot(us_ann["year"], us_ann["orsa_supp_real_va_idx"], color=COLORS["tangerine"], lw=2.2, ls="-")
    ax0.plot(us_ann["year"], us_ann["orsa_real_va_idx"], color=COLORS["aggie_blue"], lw=2.4, ls="-")
    ax0.plot(us_ann["year"], us_ann["orsa_conv_real_va_idx"], color=COLORS["hunter_green"], lw=2.2, ls="--")

    ax0.set_ylim(70, 174)
    ax0.set_xlim(2011.8, 2025.2)
    ax0.set_xticks([2012, 2015, 2018, 2021, 2025])
    ax0.set_xticklabels(["2012", "2015", "2018", "2021", "2025"])
    ax0.set_yticks([80, 100, 120, 140, 160])
    format_economist_axes(ax0, kind="line", y_axis="left")
    ax0.tick_params(labelsize=8.0 if clean else 7.6)
    ax0.set_ylabel("Index (2012 = 100)", fontsize=7.9 if clean else 7.4, color=COLORS["footer"], labelpad=4)
    ax0.set_title(
        "A. Industry split: core outdoor activities vs. supporting travel & tourism",
        loc="left",
        fontsize=title_fs,
        fontweight="bold",
        color=COLORS["ink"],
        pad=8 if clean else 6,
    )

    trough_2020 = float(us_ann.loc[us_ann["year"] == 2020, "orsa_supp_real_va_idx"].iloc[0])
    ax0.annotate(
        "2020 pandemic split:\nCore activities +7.4% · Supporting travel −39.6%",
        xy=(2019.92, trough_2020 + 0.8),
        xytext=(2012.15, 76.5 if clean else 74.5),
        fontsize=annot_fs,
        linespacing=1.18,
        color=COLORS["ink"],
        arrowprops={"arrowstyle": "-", "color": COLORS["ink"], "lw": 0.75},
    )

    supp_25 = float(us_ann.loc[us_ann["year"] == 2025, "orsa_supp_real_va_idx"].iloc[0])
    tot_25 = float(us_ann.loc[us_ann["year"] == 2025, "orsa_real_va_idx"].iloc[0])
    conv_25 = float(us_ann.loc[us_ann["year"] == 2025, "orsa_conv_real_va_idx"].iloc[0])

    # Rich descriptive direct labels in right-hand gutter (high contrast, zero overlap)
    _draw_endpoint_label(
        ax0,
        2025.0,
        supp_25,
        159.0,
        f"Supporting Travel & Tourism (+{supp_25 - 100:.0f}%)",
        secondary="Trips, lodging, transport & construction",
        line_color=COLORS["tangerine"],
        text_color="#B85600",
        primary_fs=lbl_fs,
        secondary_fs=sub_lbl_fs,
    )
    _draw_endpoint_label(
        ax0,
        2025.0,
        tot_25,
        130.5,
        f"Total Outdoor Economy (+{tot_25 - 100:.0f}%)",
        secondary="All 50 states combined",
        line_color=COLORS["aggie_blue"],
        text_color=COLORS["aggie_blue"],
        primary_fs=lbl_fs,
        secondary_fs=sub_lbl_fs,
    )
    _draw_endpoint_label(
        ax0,
        2025.0,
        conv_25,
        100.5,
        f"Core Outdoor Activities & Gear (+{conv_25 - 100:.0f}%)",
        secondary="Boating, RVing, snow, fishing & hunting",
        line_color=COLORS["hunter_green"],
        text_color=COLORS["hunter_green"],
        primary_fs=lbl_fs,
        secondary_fs=sub_lbl_fs,
    )

    # -----------------------------------------------------------------------
    # PANEL B: Regional Inflation-Adjusted Trajectories (Mid-Atlantic replaces Mideast)
    # -----------------------------------------------------------------------
    reg_ann = panel_df.groupby(["bea_region", "year"], as_index=False)["orsa_real_va"].sum()
    base_reg = reg_ann[reg_ann["year"] == 2012].set_index("bea_region")["orsa_real_va"]
    reg_ann["idx"] = (reg_ann["orsa_real_va"] / reg_ann["bea_region"].map(base_reg)) * 100.0

    # (data_region_key, display_label, line_color, text_color, linestyle, lw, label_y)
    focus_regions = [
        ("Rocky Mountain", "Rocky Mountain", COLORS["aggie_blue"], COLORS["aggie_blue"], "-", 2.4, 163.8),
        ("Southeast", "Southeast", COLORS["sky_blue"], "#1A6B9A", "-", 2.1, 146.5),
        ("Far West", "Far West", COLORS["hunter_green"], COLORS["hunter_green"], "--", 2.0, 129.5),
        ("Great Lakes", "Great Lakes", COLORS["tangerine"], "#B85600", "-.", 2.0, 112.5),
        ("Mideast", "Mid-Atlantic", COLORS["gray"], "#58636E", ":", 2.0, 95.5),
    ]

    ax1 = axes[1]
    add_recession_band(ax1, 2019.6, 2021.4, label="")
    for rkey, rdisp, lcol, tcol, ls, lw, ly in focus_regions:
        sub = reg_ann[reg_ann["bea_region"] == rkey]
        ax1.plot(sub["year"], sub["idx"], color=lcol, linestyle=ls, linewidth=lw)
        end_val = float(sub.loc[sub["year"] == 2025, "idx"].iloc[0])
        _draw_endpoint_label(
            ax1,
            2025.0,
            end_val,
            ly,
            f"{rdisp} (+{end_val - 100:.0f}%)",
            line_color=lcol,
            text_color=tcol,
            primary_fs=lbl_fs,
            secondary_fs=sub_lbl_fs,
        )

    rm_25 = float(reg_ann[(reg_ann["bea_region"] == "Rocky Mountain") & (reg_ann["year"] == 2025)]["idx"].iloc[0])
    ax1.annotate(
        f"Post-2020 surge:\n+{rm_25 - 100:.0f}% since 2012",
        xy=(2022.0, float(reg_ann[(reg_ann["bea_region"] == "Rocky Mountain") & (reg_ann["year"] == 2022)]["idx"].iloc[0]) + 0.5),
        xytext=(2012.15, 148.5),
        fontsize=annot_fs,
        fontweight="bold",
        linespacing=1.18,
        color=COLORS["aggie_blue"],
        arrowprops={"arrowstyle": "-", "color": COLORS["aggie_blue"], "lw": 0.75},
    )

    ax1.set_ylim(70, 174)
    ax1.set_xlim(2011.8, 2025.2)
    ax1.set_xticks([2012, 2015, 2018, 2021, 2025])
    ax1.set_xticklabels(["2012", "2015", "2018", "2021", "2025"])
    ax1.set_yticks([80, 100, 120, 140, 160])
    format_economist_axes(ax1, kind="line", y_axis="left")
    ax1.tick_params(labelsize=8.0 if clean else 7.6)
    ax1.set_ylabel("Index (2012 = 100)", fontsize=7.9 if clean else 7.4, color=COLORS["footer"], labelpad=4)
    ax1.set_title(
        "B. Regional inflation-adjusted growth trajectories",
        loc="left",
        fontsize=title_fs,
        fontweight="bold",
        color=COLORS["ink"],
        pad=8 if clean else 6,
    )

    if not clean:
        add_economist_chrome(
            fig,
            "U.S. outdoor recreation expanded 42% since 2012, led by the Rocky Mountain West",
            "Inflation-adjusted economic output indexed to 2012 = 100 across industry segments (top) and U.S. regions (bottom), 50 states, 2012–2025",
            source=f"Analysis of U.S. Bureau of Economic Analysis (ORSA) data, 2012–2025 | {SOURCE_INSTITUTION}",
            note="Total 50-state inflation-adjusted output rose from $379.7B (2012) to $538.2B (2025). Core outdoor activities cover boating, fishing, RVing, snow sports, hunting, and gear; supporting travel & tourism covers trips, lodging, transport, and construction.",
            title_size=11.2,
            subtitle_size=8.1,
            footer_size=6.7,
        )
    _save_policy_fig(fig, "fig02_national_and_regional_trajectories", out_dir=out_dir)


def make_fig03_domain_drivers(*, clean: bool = False, out_dir: Path | None = None) -> None:
    """Figure 3: Relative Contribution of Four Major Factor Groups Across Growth & Specialization."""
    set_theme(mode="print")
    dom_df = pd.read_csv(PATHS.outputs_tables / "shap_domain_importance.csv")
    piv = dom_df.pivot(index="spec_key", columns="domain", values="domain_pct_share").fillna(0.0)

    spec_order = [
        ("orsa_supp_real_va_yoy_pct", "Travel & Tourism Growth\n(Annual % Change)"),
        ("orsa_real_va_yoy_pct", "Total Outdoor Growth\n(All Years, 2013–2025)"),
        ("orsa_real_va_yoy_pct_nocovid", "Typical-Year Outdoor Growth\n(Excl. 2020–21 Pandemic)"),
        ("orsa_conv_real_va_yoy_pct", "Core Recreation & Gear Growth\n(Annual % Change)"),
        ("orsa_real_va_pc", "Outdoor Output per Resident\n(Inflation-Adjusted Dollars)"),
        ("orsa_gdp_share_pct", "Outdoor Share of State GDP\n(Long-Term Reliance %)"),
    ]
    spec_order = list(reversed(spec_order))
    dom_order = ["economic", "environmental", "social", "political"]

    if clean:
        fig, ax = plt.subplots(figsize=(9.5, 3.85))
        fig.subplots_adjust(left=0.27, right=0.96, top=0.86, bottom=0.11)
    else:
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y_pos = np.arange(len(spec_order))
    left = np.zeros(len(spec_order))

    handles = []
    for dom in dom_order:
        vals = np.array([piv.loc[sk, dom] for sk, _ in spec_order], dtype=float)
        color = DOMAIN_COLORS[dom]
        ax.barh(y_pos, vals, left=left, height=0.60, color=color, edgecolor=COLORS["fighting_white"], linewidth=0.8)
        handles.append(Patch(facecolor=color, label=DOMAIN_LABELS[dom]))

        txt_color = COLORS["fighting_white"] if dom in ("economic", "environmental") else COLORS["ink"]
        for i, v in enumerate(vals):
            if v >= 2.5:
                ax.text(
                    left[i] + v / 2.0,
                    y_pos[i],
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8.3 if v >= 6.0 else (7.5 if v >= 4.2 else 7.0),
                    fontweight="bold",
                    color=txt_color,
                )
        left += vals

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in spec_order], fontsize=8.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    format_economist_axes(ax, kind="barh", grid=True, unit="%")
    ax.xaxis.grid(True, linestyle="-", linewidth=0.6, color=COLORS["grid"])
    ax.set_axisbelow(True)

    if clean:
        _add_clean_legend(fig, handles, [DOMAIN_LABELS[d] for d in dom_order], x=0.03, y=0.975)
    else:
        add_economist_chrome(
            fig,
            "Economic conditions drive annual swings; nature and lifestyle build long-term reliance",
            "Contribution of four major factor groups (%) to outdoor recreation growth and GDP share, 50 U.S. states, 2013–2025",
            source=f"Analysis of BEA (ORSA), U.S. Census Bureau, BLS, USGS, and NOAA data, 2012–2025 | {SOURCE_INSTITUTION}",
            note="Short-term travel and tourism swings are 80% tied to broader economic and air-travel conditions; long-term outdoor share of state GDP is 71% anchored by public lands, climate, and active communities.",
            legend=(handles, [DOMAIN_LABELS[d] for d in dom_order]),
        )
    _save_policy_fig(fig, "fig03_domain_drivers_comparison", out_dir=out_dir)


def make_fig03_domain_drivers_alternative(
    *, clean: bool = False, out_dir: Path | None = None
) -> None:
    """Alternative Figure 3: Connected-Dot Crossover Profile (non-stacked bar, exact 7.5w x 5h)."""
    set_theme(mode="print")
    dom_df = pd.read_csv(PATHS.outputs_tables / "shap_domain_importance.csv")
    piv = dom_df.pivot(index="spec_key", columns="domain", values="domain_pct_share").fillna(0.0)

    # Ordered left-to-right along the Short-Term Cyclical -> Long-Term Structural continuum
    spec_order = [
        ("orsa_supp_real_va_yoy_pct", "Supporting\nTravel\n(Annual %)"),
        ("orsa_real_va_yoy_pct", "Total Outdoor\nAll Years\n(2013–2025)"),
        ("orsa_real_va_yoy_pct_nocovid", "Typical-Year\nGrowth\n(Excl. COVID)"),
        ("orsa_conv_real_va_yoy_pct", "Core Gear &\nActivities\n(Annual %)"),
        ("orsa_real_va_pc", "Output per\nResident\n(Real $)"),
        ("orsa_gdp_share_pct", "Share of\nState GDP\n(Reliance %)"),
    ]
    x_pos = np.arange(len(spec_order), dtype=float)

    # (domain_key, display_title, plain_examples, line_color, text_color, marker, linestyle, lw, right_label_y)
    series_specs = [
        (
            "economic",
            "Economic & Infrastructure",
            "Jobs, air travel & broader GDP",
            COLORS["aggie_blue"],
            COLORS["aggie_blue"],
            "o",
            "-",
            2.4,
            19.5,
        ),
        (
            "environmental",
            "Nature, Climate & Public Lands",
            "Public lands, cool summers & clean air",
            COLORS["hunter_green"],
            COLORS["hunter_green"],
            "s",
            "-",
            2.4,
            51.0,
        ),
        (
            "social",
            "People, Lifestyle & Migration",
            "Active residents, remote work & age",
            COLORS["sky_blue"],
            "#1A6B9A",
            "D",
            "-",
            2.2,
            35.5,
        ),
        (
            "political",
            "Public Policy & Funding",
            "Parks budgets, taxes & trail grants",
            COLORS["tangerine"],
            "#B85600",
            "^",
            "-",
            2.1,
            4.5,
        ),
    ]

    if clean:
        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        fig.subplots_adjust(left=0.085, right=0.670, top=0.910, bottom=0.165)
    else:
        fig, ax = plt.subplots(figsize=(7.5, 5.0))
        fig.subplots_adjust(left=0.085, right=0.670, top=0.775, bottom=0.225)

    # Subtle shaded background separating Long-Term Economic Scale (x = 4, 5) from Annual Growth Swings (x = 0..3)
    ax.axvspan(3.5, 5.32, color="#F3F6FA", zorder=0)
    ax.axvline(3.5, color="#B8C4CF", lw=0.95, ls="--", zorder=1)

    # Subtle vertical guide lines at each of the 6 ordered outcomes
    for xv in x_pos:
        ax.axvline(xv, color="#E8EDF2", lw=0.6, zorder=1)

    # Top continuum zone labels (generously clear of all callouts)
    zone_fs = 7.4 if clean else 7.0
    ax.text(
        1.5,
        93.8,
        "SHORT-TERM ANNUAL GROWTH SWINGS",
        ha="center",
        va="bottom",
        fontsize=zone_fs,
        fontweight="bold",
        color=COLORS["footer"],
        zorder=4,
    )
    ax.text(
        4.42,
        93.8,
        "LONG-TERM SCALE",
        ha="center",
        va="bottom",
        fontsize=zone_fs,
        fontweight="bold",
        color=COLORS["aggie_blue"],
        zorder=4,
    )

    # Careful per-point (dx, dy, ha, va) label offsets in data units so ZERO numbers ever overlap
    pt_offsets: dict[str, list[tuple[float, float, str, str]]] = {
        "economic": [
            (0.0, 3.2, "center", "bottom"),     # 80%
            (0.0, 3.2, "center", "bottom"),     # 70%
            (0.0, 3.2, "center", "bottom"),     # 56%
            (0.0, 3.2, "center", "bottom"),     # 46%
            (-0.14, -1.2, "right", "top"),      # 31% (tucked cleanly left of navy dot, above blue line)
            (0.0, -3.6, "center", "top"),       # 22%
        ],
        "environmental": [
            (0.0, 3.2, "center", "bottom"),     # 10%
            (0.0, 3.0, "center", "bottom"),     # 15%
            (0.0, 3.2, "center", "bottom"),     # 17% (above tie with People 17%)
            (0.0, 3.2, "center", "bottom"),     # 24% (above People 22%)
            (0.0, 3.2, "center", "bottom"),     # 34% (overtakes Economic!)
            (0.0, 3.2, "center", "bottom"),     # 40%
        ],
        "social": [
            (0.16, 0.2, "left", "center"),      # 7%
            (0.15, -0.4, "left", "center"),     # 10%
            (0.17, -2.0, "left", "top"),        # 17% (below tie with Nature 17%)
            (0.0, -3.6, "center", "top"),       # 22%
            (0.0, -3.8, "center", "top"),       # 24%
            (0.0, 3.0, "center", "bottom"),     # 31%
        ],
        "political": [
            (0.0, -3.0, "center", "top"),       # 3%
            (0.0, -3.2, "center", "top"),       # 5%
            (0.0, -3.4, "center", "top"),       # 10%
            (0.0, -3.4, "center", "top"),       # 8%
            (0.0, -3.4, "center", "top"),       # 12%
            (0.0, -3.4, "center", "top"),       # 6%
        ],
    }

    halo = [pe.withStroke(linewidth=2.4, foreground=COLORS["fighting_white"], alpha=0.92)]
    val_fs = 7.6 if clean else 7.2
    lbl_fs = 7.8 if clean else 7.4
    sub_fs = 6.8 if clean else 6.5

    for dom, title_txt, ex_txt, lcol, tcol, mk, ls, lw, right_y in series_specs:
        vals = np.array([piv.loc[sk, dom] for sk, _ in spec_order], dtype=float)
        ax.plot(
            x_pos,
            vals,
            color=lcol,
            lw=lw,
            ls=ls,
            marker=mk,
            markersize=5.6 if mk != "D" else 5.0,
            markerfacecolor=lcol,
            markeredgecolor=COLORS["fighting_white"],
            markeredgewidth=0.8,
            zorder=4,
        )
        # Direct percentage value labels on points 0..4 (point 5 includes % in right-hand endpoint label)
        for i in range(len(x_pos) - 1):
            dx, dy, ha, va = pt_offsets[dom][i]
            ax.text(
                x_pos[i] + dx,
                vals[i] + dy,
                f"{vals[i]:.0f}%",
                ha=ha,
                va=va,
                fontsize=val_fs,
                fontweight="bold",
                color=tcol,
                path_effects=halo,
                zorder=5,
            )

        # Direct right-hand descriptive endpoint label at x = 5
        end_v = float(vals[-1])
        ax.plot(
            [5.08, 5.24, 5.36],
            [end_v, right_y, right_y],
            color=lcol,
            lw=0.85,
            alpha=0.85,
            clip_on=False,
            zorder=4,
        )
        ax.text(
            5.42,
            right_y + 1.0,
            f"{title_txt} ({end_v:.0f}%)",
            ha="left",
            va="bottom",
            fontsize=lbl_fs,
            fontweight="bold",
            color=tcol,
            clip_on=False,
            zorder=6,
        )
        ax.text(
            5.42,
            right_y - 1.2,
            ex_txt,
            ha="left",
            va="top",
            fontsize=sub_fs,
            color=COLORS["footer"],
            clip_on=False,
            zorder=6,
        )

    # Three non-overlapping narrative callouts placed strictly in open whitespace
    callout_fs = 7.1 if clean else 6.7
    # 1. Supporting travel & tourism 80% economic callout (upper-center, clear of 70% & divider)
    ax.annotate(
        "Supporting travel & tourism:\n80% tied to jobs, air travel\n& broader economic cycles",
        xy=(0.12, 79.7),
        xytext=(1.55, 81.5),
        ha="left",
        va="center",
        fontsize=callout_fs,
        linespacing=1.16,
        color=COLORS["aggie_blue"],
        bbox={"facecolor": COLORS["fighting_white"], "edgecolor": "#D5DEE6", "alpha": 0.95, "pad": 2.3, "lw": 0.65},
        arrowprops={"arrowstyle": "-", "color": COLORS["aggie_blue"], "lw": 0.75},
        zorder=6,
    )
    # 2. Core gear & activities 54% non-economic callout (placed in wide-open mid-left white triangle!)
    ax.annotate(
        "Core gear & activities:\n54% non-economic drivers\n(nature, people & policy)",
        xy=(2.92, 24.4),
        xytext=(1.12, 37.5),
        ha="center",
        va="center",
        fontsize=callout_fs,
        linespacing=1.16,
        color=COLORS["hunter_green"],
        bbox={"facecolor": COLORS["fighting_white"], "edgecolor": "#C9DDD4", "alpha": 0.95, "pad": 2.3, "lw": 0.65},
        arrowprops={"arrowstyle": "->", "color": COLORS["hunter_green"], "lw": 0.78, "shrinkB": 2},
        zorder=6,
    )
    # 3. Long-term GDP reliance 71% nature & people callout (strictly inside upper-right shaded zone!)
    ax.annotate(
        "Long-term GDP share:\n71% rooted in public lands,\nclimate & active residents",
        xy=(4.95, 42.5),
        xytext=(4.42, 76.5),
        ha="center",
        va="center",
        fontsize=callout_fs,
        fontweight="bold",
        linespacing=1.16,
        color=COLORS["hunter_green"],
        bbox={"facecolor": COLORS["fighting_white"], "edgecolor": "#B9D1C6", "alpha": 0.96, "pad": 2.4, "lw": 0.75},
        arrowprops={"arrowstyle": "->", "color": COLORS["hunter_green"], "lw": 0.85, "shrinkB": 2},
        zorder=6,
    )

    ax.set_xlim(-0.34, 5.32)
    ax.set_ylim(-7.5, 96.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in spec_order], fontsize=7.4 if clean else 7.0, linespacing=1.14)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=7.9 if clean else 7.5)
    format_economist_axes(ax, kind="line", y_axis="left")
    ax.tick_params(axis="x", length=3, pad=4)
    ax.set_ylabel("Share of total influence (%)", fontsize=8.0 if clean else 7.6, color=COLORS["footer"], labelpad=5)

    if not clean:
        add_economist_chrome(
            fig,
            "Economic cycles drive annual swings; nature and lifestyle anchor long-term reliance",
            "Relative share of influence (%) of four major factor groups from short-term growth swings (left) to long-term economic scale (right), 50 U.S. states, 2013–2025",
            source=f"Analysis of BEA (ORSA), U.S. Census Bureau, BLS, USGS, and NOAA data, 2012–2025 | {SOURCE_INSTITUTION}",
            note="All four factor groups sum to 100% at each outcome. Notice the sharp crossover: economic conditions fall from 80% on annual travel swings to 22% on long-term GDP share, while nature, climate, and active residents climb from 17% to 71%.",
            title_size=11.0,
            subtitle_size=8.0,
            footer_size=6.7,
        )
    _save_policy_fig(fig, "fig03_domain_drivers_alternative", out_dir=out_dir)


def make_fig03_domain_drivers_twopanel(
    *, clean: bool = False, out_dir: Path | None = None
) -> None:
    """Two-Panel Figure 3: Panel A explains the 4 factor groups; Panel B shows stacked bar associations (7.5w x 5.5h)."""
    set_theme(mode="print")
    dom_df = pd.read_csv(PATHS.outputs_tables / "shap_domain_importance.csv")
    piv = dom_df.pivot(index="spec_key", columns="domain", values="domain_pct_share").fillna(0.0)

    # Exact 7.5w x 5.5h canvas with two vertically stacked panels:
    # Panel A (full width): 2x2 color-coded explainer cards for the 4 factor groups
    # Panel B (bottom): Stacked horizontal bar chart showing exact associations across all 6 outcomes
    fig = plt.figure(figsize=(7.5, 5.5))
    if clean:
        gs_a = fig.add_gridspec(1, 1, left=0.03, right=0.97, top=0.925, bottom=0.585)
        gs_b = fig.add_gridspec(1, 1, left=0.265, right=0.815, top=0.502, bottom=0.082)
    else:
        gs_a = fig.add_gridspec(1, 1, left=0.03, right=0.97, top=0.825, bottom=0.568)
        gs_b = fig.add_gridspec(1, 1, left=0.265, right=0.815, top=0.492, bottom=0.148)

    ax_a = fig.add_subplot(gs_a[0, 0])
    ax_b = fig.add_subplot(gs_b[0, 0])

    # -----------------------------------------------------------------------
    # PANEL A: 2x2 Color-Coded Explainer Cards for the 4 Major Factor Groups
    # -----------------------------------------------------------------------
    ax_a.set_xlim(0.0, 100.0)
    ax_a.set_ylim(0.0, 30.0)
    ax_a.set_axis_off()

    panel_title_fs = 9.2 if clean else 8.6
    ax_a.text(
        0.0,
        31.2 if clean else 31.8,
        "A. Four major factor groups measured across all 50 states (43 indicators)",
        ha="left",
        va="bottom",
        fontsize=panel_title_fs,
        fontweight="bold",
        color=COLORS["ink"],
        clip_on=False,
    )

    factor_cards = [
        (
            "economic",
            "Economic & Infrastructure",
            "9 indicators",
            "Broader state GDP growth, unemployment, air travel,\nhighway traffic, income, housing rents & cost of living",
            COLORS["aggie_blue"],
            "#F1F5F9",
            "#C8D4E0",
        ),
        (
            "environmental",
            "Nature, Climate & Public Lands",
            "15 indicators",
            "Protected public lands, National Parks & Forests, lakes\n& coasts, temperatures, summer heat, drought & smoke",
            COLORS["hunter_green"],
            "#F1F7F4",
            "#C3D9CE",
        ),
        (
            "social",
            "People, Lifestyle & Migration",
            "11 indicators",
            "Population size & growth, domestic migration, remote\nwork, broadband access, active lifestyles, age & education",
            COLORS["sky_blue"],
            "#F1F8FC",
            "#C1DCF0",
        ),
        (
            "political",
            "Public Policy & Funding",
            "8 indicators",
            "State & local parks budgets, natural resource spending,\nState Outdoor Offices, federal grants, taxes & zoning",
            COLORS["tangerine"],
            "#FEF6EE",
            "#F3D2B1",
        ),
    ]

    card_w = 48.8
    card_h = 13.6
    col_gap = 2.4
    row_gap = 2.4
    hdr_fs = 8.4 if clean else 8.0
    badge_fs = 7.1 if clean else 6.8
    desc_fs = 7.45 if clean else 7.0

    for idx, (_, name, count_txt, desc, accent, bg, border) in enumerate(factor_cards):
        row = idx // 2
        col = idx % 2
        cx = col * (card_w + col_gap)
        cy = (1 - row) * (card_h + row_gap) + 0.2

        card = FancyBboxPatch(
            (cx, cy),
            card_w,
            card_h,
            boxstyle="round,pad=0.0,rounding_size=1.0",
            facecolor=bg,
            edgecolor=border,
            linewidth=0.85,
            zorder=2,
        )
        ax_a.add_patch(card)

        # Bold left color key strip matching Panel B's exact stacked bar color
        bar = FancyBboxPatch(
            (cx, cy + 0.15),
            1.65,
            card_h - 0.30,
            boxstyle="round,pad=0.0,rounding_size=0.45",
            facecolor=accent,
            edgecolor="none",
            zorder=3,
        )
        ax_a.add_patch(bar)

        # Factor group title + muted indicator count pill
        ax_a.text(
            cx + 2.8,
            cy + card_h - (2.2 if clean else 1.8),
            name,
            ha="left",
            va="top",
            fontsize=hdr_fs,
            fontweight="bold",
            color=COLORS["ink"],
            zorder=4,
        )
        ax_a.text(
            cx + card_w - 1.5,
            cy + card_h - (2.35 if clean else 1.95),
            count_txt,
            ha="right",
            va="top",
            fontsize=badge_fs,
            fontweight="medium",
            color=COLORS["footer"],
            zorder=4,
        )
        ax_a.text(
            cx + 2.8,
            cy + card_h - (6.3 if clean else 6.1),
            desc,
            ha="left",
            va="top",
            fontsize=desc_fs,
            linespacing=1.24 if clean else 1.18,
            color="#2C3844",
            zorder=4,
        )

    # -----------------------------------------------------------------------
    # PANEL B: Stacked Horizontal Bar Chart Showing Exact Associations
    # -----------------------------------------------------------------------
    spec_order = [
        ("orsa_supp_real_va_yoy_pct", "Supporting Travel & Tourism\n(Annual Growth %)"),
        ("orsa_real_va_yoy_pct", "Total Outdoor Economy\n(All Years, 2013–2025)"),
        ("orsa_real_va_yoy_pct_nocovid", "Typical-Year Overall Growth\n(Excl. 2020–21 Pandemic)"),
        ("orsa_conv_real_va_yoy_pct", "Core Activities & Gear\n(Annual Growth %)"),
        ("orsa_real_va_pc", "Outdoor Output per Resident\n(Inflation-Adjusted $)"),
        ("orsa_gdp_share_pct", "Outdoor Share of State GDP\n(Long-Term Reliance %)"),
    ]
    spec_order = list(reversed(spec_order))
    dom_order = ["economic", "environmental", "social", "political"]

    # Generous vertical gap between Long-Term Trends (bottom 2: y = 0, 1.02) and Annual Growth Swings (top 4: y = 2.68..5.68)
    y_pos = np.array([0.0, 1.02, 2.68, 3.68, 4.68, 5.68], dtype=float)
    bar_h = 0.60
    left_acc = np.zeros(len(spec_order))

    for dom in dom_order:
        vals = np.array([piv.loc[sk, dom] for sk, _ in spec_order], dtype=float)
        color = DOMAIN_COLORS[dom]
        ax_b.barh(
            y_pos,
            vals,
            left=left_acc,
            height=bar_h,
            color=color,
            edgecolor=COLORS["fighting_white"],
            linewidth=0.8,
            zorder=3,
        )
        txt_color = COLORS["fighting_white"] if dom in ("economic", "environmental") else COLORS["ink"]
        for i, v in enumerate(vals):
            if v >= 2.5:
                fs = (7.8 if clean else 7.3) if v >= 6.0 else ((7.0 if clean else 6.6) if v >= 4.2 else (6.4 if clean else 6.0))
                ax_b.text(
                    left_acc[i] + v / 2.0,
                    y_pos[i],
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=fs,
                    fontweight="bold",
                    color=txt_color,
                    zorder=4,
                )
        left_acc += vals

    # Dashed red highlight outlines around the two headline takeaways:
    # 1) 70% Economic & Infrastructure segment on Total Outdoor Economy (2nd row from top = index 4)
    # 2) Combined 71% (40% Nature/Climate/Public Lands + 31% People/Lifestyle/Migration) on Outdoor Share of State GDP (6th row = index 0)
    red_outline = "#D61F2C"
    pad_y = 0.082

    def _draw_dashed_red_box(x0: float, x1: float, y_center: float) -> None:
        y0 = y_center - bar_h / 2.0 - pad_y
        y1 = y_center + bar_h / 2.0 + pad_y
        xs = [x0, x1, x1, x0, x0]
        ys = [y0, y0, y1, y1, y0]
        # Solid white backing + crisp vivid dashed red frame so all 4 edges pop in PNG, PDF, and SVG
        ax_b.plot(xs, ys, color=COLORS["fighting_white"], linewidth=2.6, linestyle="-", zorder=6, clip_on=False)
        ax_b.plot(
            xs,
            ys,
            color=red_outline,
            linewidth=1.55,
            linestyle=(0, (3.5, 2.0)),
            dash_capstyle="butt",
            zorder=7,
            clip_on=False,
        )

    econ_total_w = float(piv.loc["orsa_real_va_yoy_pct", "economic"])
    _draw_dashed_red_box(0.25, econ_total_w, float(y_pos[4]))

    gdp_econ_x = float(piv.loc["orsa_gdp_share_pct", "economic"])
    gdp_nat_soc_end = gdp_econ_x + float(
        piv.loc["orsa_gdp_share_pct", "environmental"] + piv.loc["orsa_gdp_share_pct", "social"]
    )
    _draw_dashed_red_box(gdp_econ_x, gdp_nat_soc_end, float(y_pos[0]))

    # Horizontal dashed divider clearly labeled above ("Annual Growth Swings") and below ("Long-Term Trends")
    y_div = 1.85
    ax_b.axhline(y_div, color="#8D9FAE", lw=0.95, ls="--", zorder=2)
    div_lbl_fs = 7.45 if clean else 6.95
    div_bbox = {"facecolor": COLORS["fighting_white"], "edgecolor": "none", "alpha": 0.94, "pad": 1.0}
    ax_b.text(
        1.0,
        y_div + 0.09,
        "Annual Growth Swings",
        ha="left",
        va="bottom",
        fontsize=div_lbl_fs,
        fontweight="bold",
        color=COLORS["footer"],
        bbox=div_bbox,
        zorder=5,
    )
    ax_b.text(
        1.0,
        y_div - 0.09,
        "Long-Term Trends",
        ha="left",
        va="top",
        fontsize=div_lbl_fs,
        fontweight="bold",
        color=COLORS["aggie_blue"],
        bbox=div_bbox,
        zorder=5,
    )

    # Compact right-side executive takeaway annotations aligned cleanly beside key rows
    tag_fs = 7.4 if clean else 7.0
    right_tags = [
        (y_pos[5], "80% Economic", COLORS["aggie_blue"]),
        (y_pos[4], "70% Economic", red_outline),
        (y_pos[3], "44% Non-Economic", COLORS["footer"]),
        (y_pos[2], "54% Non-Economic", COLORS["hunter_green"]),
        (y_pos[0], "71% Nature & People", red_outline),
    ]
    for ry, rtxt, rcol in right_tags:
        ax_b.text(
            102.2,
            ry,
            rtxt,
            ha="left",
            va="center",
            fontsize=tag_fs,
            fontweight="bold",
            color=rcol,
            clip_on=False,
            zorder=5,
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(
        [lbl for _, lbl in spec_order],
        fontsize=7.45 if clean else 6.65,
        linespacing=1.08 if clean else 1.02,
    )
    ax_b.set_ylim(-0.56, 6.24)
    ax_b.set_xlim(0, 100)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.8 if clean else 7.3)
    format_economist_axes(ax_b, kind="barh", grid=True)
    ax_b.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
    ax_b.set_axisbelow(True)
    ax_b.set_xlabel(
        "Relative share of total explanatory influence (%)",
        fontsize=7.9 if clean else 7.3,
        color=COLORS["footer"],
        labelpad=3 if clean else 2,
    )

    # Panel B header flush-left with Panel A's left edge (x = 0.03 in figure coords)
    ax_b.text(
        -0.427,
        1.035 if clean else 1.045,
        "B. Relative share of influence (%) across short-term growth and long-term scale",
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=panel_title_fs,
        fontweight="bold",
        color=COLORS["ink"],
        clip_on=False,
    )

    if not clean:
        # Exact USU x Economist editorial chrome drawn directly in figure coordinates
        # so Panel A retains full 7.05 in width and Panel B keeps un-cramped row spacing
        fig.add_artist(
            Line2D(
                [0.0, 1.0],
                [0.980, 0.980],
                transform=fig.transFigure,
                color=COLORS["aggie_blue"],
                linewidth=0.95,
            )
        )
        fig.add_artist(
            Rectangle(
                (0.03, 0.980),
                0.060,
                0.015,
                transform=fig.transFigure,
                facecolor=COLORS["aggie_blue"],
                edgecolor="none",
            )
        )
        fig.text(
            0.03,
            0.956,
            "Economic conditions drive annual swings; nature and lifestyle build long-term reliance",
            ha="left",
            va="top",
            fontsize=11.0,
            fontweight="bold",
            color=COLORS["ink"],
        )
        fig.text(
            0.03,
            0.916,
            "Four major state factor groups (top) and their share of influence (%) on outdoor growth and scale (bottom), 50 states, 2013–2025",
            ha="left",
            va="top",
            fontsize=7.9,
            color="#333F48",
        )
        fig.text(
            0.03,
            0.072,
            "Note: Dashed gray line separates Annual Growth Swings (top four bars) from Long-Term Trends (bottom two bars). Dashed red outlines highlight\n"
            "the 70% economic share of annual swings and the combined 71% nature and people share of long-term GDP reliance.",
            ha="left",
            va="top",
            fontsize=6.55,
            linespacing=1.28,
            color=COLORS["footer"],
        )
        fig.text(
            0.03,
            0.024,
            f"Source: Analysis of BEA (ORSA), U.S. Census Bureau, BLS, USGS, and NOAA data, 2012–2025 | {SOURCE_INSTITUTION}",
            ha="left",
            va="top",
            fontsize=6.55,
            color=COLORS["footer"],
        )
    _save_policy_fig(fig, "fig03_domain_drivers_twopanel", out_dir=out_dir)


def make_fig04_top_drivers(*, clean: bool = False, out_dir: Path | None = None) -> None:
    """Figure 4: Top 10 State Factors Ranked by Relative Share of Influence (%) (exact 7.5w x 5.5h)."""
    set_theme(mode="print")
    glob_df = pd.read_csv(PATHS.outputs_tables / "shap_global_importance.csv")

    fig = plt.figure(figsize=(7.5, 5.5))
    if clean:
        gs = fig.add_gridspec(2, 1, left=0.315, right=0.965, top=0.888, bottom=0.105, hspace=0.16)
    else:
        gs = fig.add_gridspec(2, 1, left=0.315, right=0.965, top=0.785, bottom=0.175, hspace=0.19)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]

    specs = [
        ("orsa_real_va_yoy_pct_nocovid", "A. Top 10 drivers of typical-year growth (excl. 2020–21 pandemic)"),
        ("orsa_gdp_share_pct", "B. Top 10 drivers of long-term outdoor share of state GDP"),
    ]

    # Shared 0%–23.5% scale across both vertically aligned panels enables direct visual comparison
    shared_xmax = 23.5
    ytick_fs = 8.0 if clean else 7.25
    val_fs = 7.7 if clean else 7.05
    title_fs = 9.0 if clean else 8.35

    for idx, (ax, (sk, title)) in enumerate(zip(axes, specs, strict=False)):
        sub = glob_df[glob_df["spec_key"] == sk].head(10).iloc[::-1].reset_index(drop=True)
        y = np.arange(len(sub))
        bar_colors = [DOMAIN_COLORS[d] for d in sub["domain"]]
        ax.barh(y, sub["pct_share"], height=0.68, color=bar_colors, edgecolor="none", zorder=3)

        plain_lbls = [PLAIN_ENGLISH_LABELS.get(f, lbl) for f, lbl in zip(sub["feature"], sub["feature_label"], strict=False)]
        ax.set_yticks(y)
        ax.set_yticklabels(plain_lbls, fontsize=ytick_fs, color=COLORS["ink"])
        ax.set_xlim(0, shared_xmax)
        ax.set_xticks([0, 5, 10, 15, 20])
        format_economist_axes(ax, kind="barh", grid=True)
        ax.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
        ax.set_axisbelow(True)

        if idx == 1:
            ax.set_xticklabels(["0%", "5%", "10%", "15%", "20%"], fontsize=7.9 if clean else 7.4)
            ax.set_xlabel(
                "Share of total explanatory influence (%)",
                fontsize=8.1 if clean else 7.5,
                color=COLORS["footer"],
                labelpad=4 if clean else 3,
            )
        else:
            ax.tick_params(axis="x", length=0, labelbottom=False)

        # Panel title aligned flush-left with figure margin (x = 0.03)
        ax.text(
            -0.438,
            1.028 if clean else 1.035,
            title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=title_fs,
            fontweight="bold",
            color=COLORS["ink"],
            clip_on=False,
        )

        for i, r in sub.iterrows():
            sign = "+" if r["spearman_direction"] > 0.08 else ("−" if r["spearman_direction"] < -0.08 else "±")
            ax.annotate(
                f"{r['pct_share']:.1f}% ({sign})",
                (r["pct_share"], i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=val_fs,
                fontweight="medium",
                color=COLORS["ink"],
                zorder=4,
            )

    dom_keys = ("economic", "environmental", "social", "political")
    handles = [Patch(facecolor=DOMAIN_COLORS[d], label=DOMAIN_LABELS[d]) for d in dom_keys]
    legend_labels = [DOMAIN_LABELS[d] for d in dom_keys]

    if clean:
        fig.legend(
            handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.025, 0.985),
            ncol=4,
            frameon=False,
            fontsize=7.35,
            handlelength=1.15,
            handletextpad=0.4,
            columnspacing=0.95,
            borderaxespad=0.0,
        )
    else:
        from matplotlib.patches import Rectangle

        fig.add_artist(
            Line2D(
                [0.0, 1.0],
                [0.980, 0.980],
                transform=fig.transFigure,
                color=COLORS["aggie_blue"],
                linewidth=0.95,
            )
        )
        fig.add_artist(
            Rectangle(
                (0.03, 0.980),
                0.060,
                0.015,
                transform=fig.transFigure,
                facecolor=COLORS["aggie_blue"],
                edgecolor="none",
            )
        )
        fig.text(
            0.03,
            0.957,
            "Job markets and air access drive annual growth; public lands anchor long-term reliance",
            ha="left",
            va="top",
            fontsize=10.8,
            fontweight="bold",
            color=COLORS["ink"],
        )
        fig.text(
            0.03,
            0.918,
            "Top 10 state factors ranked by share of explanatory influence (%) on typical-year growth (top) and GDP share (bottom), 50 states, 2013–2025",
            ha="left",
            va="top",
            fontsize=7.65,
            color="#333F48",
        )
        fig.legend(
            handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.028, 0.880),
            ncol=4,
            frameon=False,
            fontsize=7.25,
            handlelength=1.15,
            handletextpad=0.4,
            columnspacing=0.90,
            borderaxespad=0.0,
        )
        fig.text(
            0.03,
            0.078,
            "Note: Both panels share an identical 0%–20% horizontal scale for direct comparison. Parenthetical signs show direction of effect: (+) higher levels\n"
            "boost outdoor recreation; (−) higher levels reduce it; (±) peaks in moderate climates.",
            ha="left",
            va="top",
            fontsize=6.55,
            linespacing=1.26,
            color=COLORS["footer"],
        )
        fig.text(
            0.03,
            0.025,
            f"Source: Analysis of BEA (ORSA), U.S. Census Bureau, BLS, FAA, USGS, EPA, and NOAA data, 2012–2025 | {SOURCE_INSTITUTION}",
            ha="left",
            va="top",
            fontsize=6.55,
            color=COLORS["footer"],
        )

    _save_policy_fig(fig, "fig04_top_drivers_growth_vs_level", out_dir=out_dir)


def make_fig05_state_growth_anatomy(*, clean: bool = False, out_dir: Path | None = None) -> None:
    """Figure 5: Growth Anatomy of America's Fastest-Growing vs. Lagging States (exact 7.5w x 5.5h)."""
    set_theme(mode="print")
    wf = pd.read_csv(PATHS.outputs / "modeling" / "shap" / "state_waterfalls_orsa_real_va_yoy_pct_nocovid.csv")
    wf_all = wf[wf["period"] == "all_years"].copy()

    high_states = sorted(wf_all[wf_all["state_group"] == "high_growth"]["state_abbr"].unique())
    low_states = sorted(wf_all[wf_all["state_group"] == "lagging"]["state_abbr"].unique())
    high_order = [s for s in ("ID", "TN", "UT") if s in high_states] or high_states[:3]
    low_order = [s for s in ("LA", "WV", "WY") if s in low_states] or low_states[:3]

    fig = plt.figure(figsize=(7.5, 5.5))
    if clean:
        gs = fig.add_gridspec(2, 1, left=0.325, right=0.965, top=0.888, bottom=0.105, hspace=0.17)
    else:
        gs = fig.add_gridspec(2, 1, left=0.325, right=0.965, top=0.785, bottom=0.175, hspace=0.20)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]

    panel_specs = [
        (high_order, "A. Fastest-growing leaders (ID, TN, UT average)"),
        (low_order, "B. Slower-growing states (LA, WV, WY average)"),
    ]

    # Shared horizontal scale across both panels aligns the 0.0 U.S. average baseline vertically!
    shared_xlim = (-0.39, 0.56)
    shared_xticks = [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    shared_xticklabels = ["−0.3", "−0.2", "−0.1", "0.0", "+0.1", "+0.2", "+0.3", "+0.4", "+0.5"]
    ytick_fs = 8.1 if clean else 7.45
    val_fs = 7.9 if clean else 7.25
    title_fs = 9.0 if clean else 8.35

    for idx, (ax, (st_list, title)) in enumerate(zip(axes, panel_specs, strict=False)):
        sub = (
            wf_all[wf_all["state_abbr"].isin(st_list)]
            .groupby(["feature", "feature_label", "domain"], as_index=False)["mean_shap"]
            .mean()
        )
        sub["abs_s"] = sub["mean_shap"].abs()
        top8 = sub.nlargest(8, "abs_s").sort_values("mean_shap", ascending=True).reset_index(drop=True)

        y = np.arange(len(top8))
        colors = [COLORS["aggie_blue"] if v >= 0 else COLORS["tangerine"] for v in top8["mean_shap"]]
        ax.barh(y, top8["mean_shap"], height=0.66, color=colors, edgecolor="none", zorder=3)

        plain_lbls = [PLAIN_ENGLISH_LABELS.get(f, lbl) for f, lbl in zip(top8["feature"], top8["feature_label"], strict=False)]
        ax.set_yticks(y)
        ax.set_yticklabels(plain_lbls, fontsize=ytick_fs, color=COLORS["ink"])
        ax.set_xlim(*shared_xlim)
        ax.set_xticks(shared_xticks)
        format_economist_axes(ax, kind="barh", grid=True)
        ax.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
        ax.set_axisbelow(True)
        ax.axvline(0.0, color=COLORS["ink"], linewidth=1.05, zorder=4)

        if idx == 1:
            ax.set_xticklabels(shared_xticklabels, fontsize=7.8 if clean else 7.3)
            ax.set_xlabel(
                "Estimated annual growth effect vs. U.S. average (percentage points/year)",
                fontsize=8.0 if clean else 7.45,
                color=COLORS["footer"],
                labelpad=4 if clean else 3,
            )
        else:
            ax.tick_params(axis="x", length=0, labelbottom=False)

        # Panel title aligned flush-left with figure margin (x = 0.03)
        ax.text(
            -0.461,
            1.03 if clean else 1.04,
            title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=title_fs,
            fontweight="bold",
            color=COLORS["ink"],
            clip_on=False,
        )

        for i, r in top8.iterrows():
            v = float(r["mean_shap"])
            offset = 4.5 if v >= 0 else -4.5
            ha = "left" if v >= 0 else "right"
            lbl_txt = f"+{v:.2f}" if v >= 0 else f"−{abs(v):.2f}"
            ax.annotate(
                lbl_txt,
                (v, i),
                xytext=(offset, 0),
                textcoords="offset points",
                va="center",
                ha=ha,
                fontsize=val_fs,
                fontweight="medium",
                color=COLORS["ink"],
                zorder=5,
            )

    handles = [
        Patch(facecolor=COLORS["aggie_blue"], label="Boosts growth above U.S. average (+)"),
        Patch(facecolor=COLORS["tangerine"], label="Pulls growth below U.S. average (−)"),
    ]
    legend_labels = ["Boosts growth above U.S. average (+)", "Pulls growth below U.S. average (−)"]

    if clean:
        fig.legend(
            handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.025, 0.985),
            ncol=2,
            frameon=False,
            fontsize=7.9,
            handlelength=1.25,
            handletextpad=0.45,
            columnspacing=1.5,
            borderaxespad=0.0,
        )
    else:
        from matplotlib.patches import Rectangle

        fig.add_artist(
            Line2D(
                [0.0, 1.0],
                [0.980, 0.980],
                transform=fig.transFigure,
                color=COLORS["aggie_blue"],
                linewidth=0.95,
            )
        )
        fig.add_artist(
            Rectangle(
                (0.03, 0.980),
                0.060,
                0.015,
                transform=fig.transFigure,
                facecolor=COLORS["aggie_blue"],
                edgecolor="none",
            )
        )
        fig.text(
            0.03,
            0.957,
            "Fastest-growing states stack economic momentum, lower taxes, and active lifestyles",
            ha="left",
            va="top",
            fontsize=10.8,
            fontweight="bold",
            color=COLORS["ink"],
        )
        fig.text(
            0.03,
            0.918,
            "Estimated annual growth advantage or drag (pct pts/year vs. U.S. average) across top 8 factors, typical years 2013–2025",
            ha="left",
            va="top",
            fontsize=7.75,
            color="#333F48",
        )
        fig.legend(
            handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.028, 0.880),
            ncol=2,
            frameon=False,
            fontsize=7.65,
            handlelength=1.25,
            handletextpad=0.45,
            columnspacing=1.4,
            borderaxespad=0.0,
        )
        fig.text(
            0.03,
            0.078,
            "Note: Both panels share an identical 0.0 U.S. average baseline (+3.1%/yr typical-year pace). Compares average drivers for top growth leaders\n"
            "(ID +4.9%, TN +4.5%, UT +4.2%/yr) against lagging states (LA −0.4%, WV +1.3%, WY +1.6%/yr).",
            ha="left",
            va="top",
            fontsize=6.55,
            linespacing=1.26,
            color=COLORS["footer"],
        )
        fig.text(
            0.03,
            0.025,
            f"Source: Analysis of BEA (ORSA), U.S. Census Bureau, BLS, CDC, FAA, and USGS data, 2012–2025 | {SOURCE_INSTITUTION}",
            ha="left",
            va="top",
            fontsize=6.55,
            color=COLORS["footer"],
        )

    _save_policy_fig(fig, "fig05_state_growth_anatomy", out_dir=out_dir)


def _plot_threshold_panel(
    ax: plt.Axes,
    x: np.ndarray,
    y_eff: np.ndarray,
    panel_title: str,
    xlabel: str,
    ylabel_note: str,
    dot_color: str,
    trend_color: str,
    threshold_x: float,
    callout_text: str,
    callout_xy: tuple[float, float],
    callout_xytext: tuple[float, float],
    *,
    compact: bool = False,
    title_fs: float | None = None,
    xlabel_fs: float | None = None,
    note_fs: float | None = None,
    callout_fs: float | None = None,
    tick_fs: float | None = None,
) -> None:
    """Plot clean plain-English threshold curve with vertical inflection marker and callout."""
    ax.axhline(0.0, color=COLORS["gray"], linewidth=0.85, linestyle="--", zorder=1)
    ax.axvline(threshold_x, color=COLORS["footer"], linewidth=0.85, linestyle=":", zorder=1)
    ax.scatter(
        x,
        y_eff,
        s=15 if compact else 24,
        color=dot_color,
        alpha=0.52,
        edgecolor=COLORS["fighting_white"],
        linewidth=0.35 if compact else 0.4,
        zorder=2,
    )
    tmp = pd.DataFrame({"x": x, "y": y_eff}).dropna()
    try:
        tmp["bin"] = pd.qcut(tmp["x"], q=10, duplicates="drop")
        binned = tmp.groupby("bin", observed=True).agg(xm=("x", "mean"), ym=("y", "mean")).sort_values("xm")
        ax.plot(binned["xm"], binned["ym"], color=trend_color, linewidth=2.0 if compact else 2.3, zorder=3)
    except Exception:
        pass

    format_economist_axes(ax, kind="scatter", grid=True)
    y_lo, y_hi = ax.get_ylim()
    yr = y_hi - y_lo
    ax.set_ylim(y_lo - 0.06 * yr, y_hi + (0.28 if compact else 0.24) * yr)
    if tick_fs is not None:
        ax.tick_params(labelsize=tick_fs)
    ax.set_xlabel(xlabel, fontsize=xlabel_fs if xlabel_fs is not None else 8.4, color=COLORS["ink"], labelpad=3 if compact else 4)
    ax.set_title(
        panel_title,
        loc="left",
        fontsize=title_fs if title_fs is not None else 9.8,
        fontweight="bold",
        color=COLORS["ink"],
        pad=4 if compact else 6,
    )
    ax.text(
        0.015,
        0.96,
        ylabel_note,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=note_fs if note_fs is not None else 7.7,
        color=COLORS["footer"],
        bbox={"facecolor": COLORS["fighting_white"], "edgecolor": "none", "alpha": 0.90, "pad": 1.0},
    )
    ax.annotate(
        callout_text,
        xy=callout_xy,
        xytext=callout_xytext,
        fontsize=callout_fs if callout_fs is not None else 7.6,
        fontweight="bold",
        linespacing=1.15,
        color=COLORS["ink"],
        bbox={"facecolor": COLORS["fighting_white"], "edgecolor": COLORS["grid"], "alpha": 0.94, "pad": 1.8},
        arrowprops={"arrowstyle": "-", "color": COLORS["ink"], "lw": 0.75},
        zorder=5,
    )


def make_fig06_nonlinear_thresholds(*, clean: bool = False, out_dir: Path | None = None) -> None:
    """Figure 6: Four Clear Tipping Points Across Remote Work, Housing Costs, Heat, and Federal Lands."""
    set_theme(mode="print")
    s_nc = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_real_va_yoy_pct_nocovid.parquet")
    s_conv = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_conv_real_va_yoy_pct.parquet")
    s_gdp = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_gdp_share_pct.parquet")

    if clean:
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.70))
        fig.subplots_adjust(left=0.07, right=0.96, top=0.93, bottom=0.09, hspace=0.46, wspace=0.22)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.1))
        fig.subplots_adjust(left=0.07, right=0.96, top=0.81, bottom=0.13, hspace=0.46, wspace=0.22)

    _plot_threshold_panel(
        axes[0, 0],
        s_nc["val__wfh_share_pct_lag1"].to_numpy(),
        s_nc["shap__wfh_share_pct_lag1"].to_numpy(),
        panel_title="A. Remote work unlocks faster growth",
        xlabel="Share of workers working remotely (%)",
        ylabel_note="Estimated boost to annual growth (pct pts)",
        dot_color=COLORS["sky_blue"],
        trend_color=COLORS["aggie_blue"],
        threshold_x=6.5,
        callout_text="Growth jumps above\n6–8% remote work",
        callout_xy=(6.5, 0.04),
        callout_xytext=(13.5, -0.14),
    )
    _plot_threshold_panel(
        axes[0, 1],
        s_conv["val__rpp_housing_lag1"].to_numpy(),
        s_conv["shap__rpp_housing_lag1"].to_numpy(),
        panel_title="B. High housing costs drag core recreation",
        xlabel="State housing rent cost index (U.S. average = 100)",
        ylabel_note="Estimated effect on core recreation growth (pct pts)",
        dot_color=COLORS["tangerine"],
        trend_color=COLORS["aggie_blue"],
        threshold_x=120.0,
        callout_text="Affordability drag sharpens\nabove rent index 120",
        callout_xy=(125.0, -0.12),
        callout_xytext=(72.0, -0.37),
    )
    _plot_threshold_panel(
        axes[1, 0],
        s_gdp["val__cdd_annual"].to_numpy(),
        s_gdp["shap__cdd_annual"].to_numpy(),
        panel_title="C. Extreme summer heat caps GDP reliance",
        xlabel="Annual summer heat exposure (cooling degree days)",
        ylabel_note="Estimated effect on outdoor share of GDP (pct pts)",
        dot_color=COLORS["watermelon"],
        trend_color=COLORS["aggie_blue"],
        threshold_x=1000.0,
        callout_text="Advantage disappears\nabove ~1,000 heat units",
        callout_xy=(1000.0, -0.05),
        callout_xytext=(1950.0, 0.16),
    )
    _plot_threshold_panel(
        axes[1, 1],
        s_gdp["val__nps_usfs_land_share_pct"].to_numpy(),
        s_gdp["shap__nps_usfs_land_share_pct"].to_numpy(),
        panel_title="D. National parks & forests lift GDP reliance",
        xlabel="National Park & Forest land (% of state land area)",
        ylabel_note="Estimated effect on outdoor share of GDP (pct pts)",
        dot_color=COLORS["sage_green"],
        trend_color=COLORS["hunter_green"],
        threshold_x=9.0,
        callout_text="Step-change boost\nby 8–10% land share",
        callout_xy=(9.5, 0.21),
        callout_xytext=(19.5, -0.22),
    )

    if not clean:
        add_economist_chrome(
            fig,
            "Outdoor growth hits clear tipping points in remote work, housing costs, heat, and public lands",
            "Estimated effect of four key drivers across state conditions (percentage points vs. national baseline), 50 U.S. states, 2013–2025",
            source=f"Analysis of BEA (ORSA), U.S. Census Bureau, USGS, and NOAA data, 2012–2025 | {SOURCE_INSTITUTION}",
            note="Each dot represents a state-year observation; solid lines trace average estimated effects across states. Horizontal dashed zero lines mark the national average baseline; vertical dotted lines highlight policy tipping points.",
        )
    _save_policy_fig(fig, "fig06_nonlinear_thresholds", out_dir=out_dir)


def make_fig06_split_thresholds(*, clean: bool = False, out_dir: Path | None = None) -> tuple[Path, Path]:
    """Split Figure 6 into two standalone 1x2 figures (Panels A&B and Panels C&D), each exact 7.5w x 3.28h."""
    from matplotlib.patches import Rectangle

    set_theme(mode="print")
    s_nc = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_real_va_yoy_pct_nocovid.parquet")
    s_conv = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_conv_real_va_yoy_pct.parquet")
    s_gdp = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_gdp_share_pct.parquet")

    def _draw_compact_chrome(fig: plt.Figure, headline: str, subtitle: str, note: str, source: str) -> None:
        fig.add_artist(
            Line2D([0.0, 1.0], [0.972, 0.972], transform=fig.transFigure, color=COLORS["aggie_blue"], linewidth=0.95)
        )
        fig.add_artist(
            Rectangle((0.028, 0.972), 0.058, 0.022, transform=fig.transFigure, facecolor=COLORS["aggie_blue"], edgecolor="none")
        )
        fig.text(0.028, 0.942, headline, ha="left", va="top", fontsize=9.8, fontweight="bold", color=COLORS["ink"])
        fig.text(0.028, 0.868, subtitle, ha="left", va="top", fontsize=7.25, color="#333F48")
        fig.text(0.028, 0.095, note, ha="left", va="top", fontsize=6.15, color=COLORS["footer"])
        fig.text(0.028, 0.042, source, ha="left", va="top", fontsize=6.15, color=COLORS["footer"])

    style_kw = (
        {"compact": True, "title_fs": 8.7, "xlabel_fs": 7.9, "note_fs": 7.1, "callout_fs": 7.0, "tick_fs": 7.5}
        if clean
        else {"compact": True, "title_fs": 8.0, "xlabel_fs": 7.3, "note_fs": 6.5, "callout_fs": 6.45, "tick_fs": 7.0}
    )

    # -----------------------------------------------------------------------
    # Figure 6A: Panels A & B (Remote Work & Housing Costs -> Annual Growth)
    # -----------------------------------------------------------------------
    fig_a, axes_a = plt.subplots(1, 2, figsize=(7.5, 3.28))
    if clean:
        fig_a.subplots_adjust(left=0.075, right=0.975, top=0.885, bottom=0.175, wspace=0.20)
    else:
        fig_a.subplots_adjust(left=0.075, right=0.975, top=0.735, bottom=0.255, wspace=0.20)

    _plot_threshold_panel(
        axes_a[0],
        s_nc["val__wfh_share_pct_lag1"].to_numpy(),
        s_nc["shap__wfh_share_pct_lag1"].to_numpy(),
        panel_title="A. Remote work unlocks faster growth",
        xlabel="Share of workers working remotely (%)",
        ylabel_note="Estimated boost to annual growth (pct pts)",
        dot_color=COLORS["sky_blue"],
        trend_color=COLORS["aggie_blue"],
        threshold_x=6.5,
        callout_text="Growth jumps above\n6–8% remote work",
        callout_xy=(6.5, 0.04),
        callout_xytext=(12.2, -0.17),
        **style_kw,
    )
    _plot_threshold_panel(
        axes_a[1],
        s_conv["val__rpp_housing_lag1"].to_numpy(),
        s_conv["shap__rpp_housing_lag1"].to_numpy(),
        panel_title="B. High housing costs drag core recreation",
        xlabel="State housing rent cost index (U.S. average = 100)",
        ylabel_note="Estimated effect on core recreation growth (pct pts)",
        dot_color=COLORS["tangerine"],
        trend_color=COLORS["aggie_blue"],
        threshold_x=120.0,
        callout_text="Affordability drag sharpens\nabove rent index 120",
        callout_xy=(124.5, -0.115),
        callout_xytext=(57.0, -0.41),
        **style_kw,
    )

    if not clean:
        _draw_compact_chrome(
            fig_a,
            "Remote work unlocks outdoor growth, while high housing costs drag core recreation",
            "Estimated effect of remote work (left) and housing rent costs (right) on annual growth (pct pts vs. baseline), 50 states, 2013–2025",
            note="Note: Each dot is a state-year observation; solid lines trace average effects. Dashed zero lines mark the national baseline; dotted lines highlight tipping points.",
            source=f"Source: Analysis of BEA (ORSA), U.S. Census Bureau, and BEA Regional Price Parities data, 2012–2025 | {SOURCE_INSTITUTION}",
        )
    path_a = _save_policy_fig(fig_a, "fig06a_thresholds_work_and_housing", out_dir=out_dir)

    # -----------------------------------------------------------------------
    # Figure 6B: Panels A & B (Summer Heat & National Parks/Forests -> GDP Share)
    # -----------------------------------------------------------------------
    fig_b, axes_b = plt.subplots(1, 2, figsize=(7.5, 3.28))
    if clean:
        fig_b.subplots_adjust(left=0.075, right=0.975, top=0.885, bottom=0.175, wspace=0.20)
    else:
        fig_b.subplots_adjust(left=0.075, right=0.975, top=0.735, bottom=0.255, wspace=0.20)

    _plot_threshold_panel(
        axes_b[0],
        s_gdp["val__cdd_annual"].to_numpy(),
        s_gdp["shap__cdd_annual"].to_numpy(),
        panel_title="A. Extreme summer heat caps GDP reliance",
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
    # Compact left-aligned definition box explaining heat units (NOAA Cooling Degree Days)
    axes_b[0].text(
        0.985,
        0.835 if clean else 0.825,
        "WHAT IS A HEAT UNIT?\n"
        "Cooling Degree Days: daily\n"
        "degrees above 65°F, summed\n"
        "yearly (85°F day = 20 units).",
        transform=axes_b[0].transAxes,
        ha="right",
        va="top",
        multialignment="left",
        fontsize=6.25 if clean else 5.75,
        linespacing=1.24,
        color="#2C3844",
        bbox={
            "boxstyle": "round,pad=0.38,rounding_size=0.22",
            "facecolor": "#F6F8FA",
            "edgecolor": "#C9D4DF",
            "linewidth": 0.65,
            "alpha": 0.96,
        },
        zorder=6,
    )
    _plot_threshold_panel(
        axes_b[1],
        s_gdp["val__nps_usfs_land_share_pct"].to_numpy(),
        s_gdp["shap__nps_usfs_land_share_pct"].to_numpy(),
        panel_title="B. National parks & forests lift GDP reliance",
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

    if not clean:
        _draw_compact_chrome(
            fig_b,
            "Summer heat caps outdoor GDP reliance, while national parks and forests create a clear lift",
            "Estimated effect of summer heat (left) and National Park & Forest land share (right) on outdoor GDP share (pct pts), 50 states, 2013–2025",
            note="Note: Each dot is a state-year observation; solid lines trace average effects. Dashed zero lines mark the national baseline; dotted lines highlight tipping points.",
            source=f"Source: Analysis of BEA (ORSA), USGS PAD-US, and NOAA NCEI climate data, 2012–2025 | {SOURCE_INSTITUTION}",
        )
    path_b = _save_policy_fig(fig_b, "fig06b_thresholds_heat_and_public_lands", out_dir=out_dir)
    return path_a, path_b


def make_fig07_policy_and_hazard_impacts(*, clean: bool = False, out_dir: Path | None = None) -> None:
    """Figure 7: Plain-English Executive Policy & Wildfire/Smoke Impact Chart (exact 7.5w x 2.9h)."""
    from matplotlib.patches import Rectangle

    set_theme(mode="print")
    comp = pd.read_csv(PATHS.outputs_tables / "twfe_vs_dml_comparison.csv")
    sub = comp[comp["spec_key"] == "log_orsa_real_va_pc"].set_index("treatment")

    # Pull live estimated percent impacts (100 * theta on per-capita real output)
    v_parks = float(sub.loc["parks_rec_exp_real_pc_lag1", "dml_ate"]) * 100.0
    v_oor = float(sub.loc["has_state_oor", "dml_ate"]) * 100.0
    v_fire = float(sub.loc["log1p_wildfire_acres_burned_per_1000sqmi", "dml_ate"]) * 100.0
    v_smoke = float(sub.loc["poor_air_quality_days", "dml_ate"]) * 100.0

    def _fmt_pct(val: float) -> str:
        return f"+{val:.1f}%" if val >= 0 else f"−{abs(val):.1f}%"

    rows = [
        (
            "Wildfire Smoke & Unhealthy Air\n(+10 poor air-quality days/year)",
            v_smoke,
            COLORS["watermelon"],
            _fmt_pct(v_smoke),
            "Severe loss: trims outdoor GDP share by 0.54 pct pts",
        ),
        (
            "Major Wildfire Burn Season\n(High burned acreage across state)",
            v_fire,
            COLORS["sand"],
            _fmt_pct(v_fire),
            "Modest direct footprint drag once smoke is separated",
        ),
        (
            "Dedicated State Outdoor Office\n(Establishing a formal State OOR)",
            v_oor,
            COLORS["sky_blue"],
            _fmt_pct(v_oor),
            "Early signal (most launched 2019–24; still maturing)",
        ),
        (
            "State & Local Parks Funding\n(+$50/resident annual spending)",
            v_parks,
            COLORS["hunter_green"],
            _fmt_pct(v_parks),
            "Well-established gain (~+$57/res.; ~1.15× return)",
        ),
    ]

    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    if clean:
        fig.subplots_adjust(left=0.285, right=0.975, top=0.855, bottom=0.195)
    else:
        fig.subplots_adjust(left=0.285, right=0.975, top=0.700, bottom=0.255)

    y = np.arange(len(rows))
    val_fs = 8.0 if clean else 7.35
    note_fs = 6.65 if clean else 6.2
    ytick_fs = 7.65 if clean else 6.85

    for i, (_lbl, val, col, val_txt, note_txt) in enumerate(rows):
        ax.barh(
            i,
            val,
            height=0.58 if clean else 0.60,
            color=col,
            edgecolor="none",
            zorder=3,
        )
        if val >= 0:
            ax.annotate(
                val_txt,
                (val, i),
                xytext=(4.5, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=val_fs,
                fontweight="bold",
                color=COLORS["ink"],
                zorder=4,
            )
            ax.annotate(
                note_txt,
                (val, i),
                xytext=(36 if clean else 33, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=note_fs,
                color=COLORS["footer"],
                zorder=4,
            )
        else:
            ax.annotate(
                val_txt,
                (val, i),
                xytext=(-4.5, 0),
                textcoords="offset points",
                va="center",
                ha="right",
                fontsize=val_fs,
                fontweight="bold",
                color=COLORS["ink"],
                zorder=4,
            )
            ax.annotate(
                note_txt,
                (0.0, i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=note_fs,
                color=COLORS["footer"],
                zorder=4,
            )

    ax.set_yticks(y)
    ax.set_xlim(-18.5, 25.5)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15, 20])
    format_economist_axes(ax, kind="barh", grid=True)
    # Set tick labels AFTER format_economist_axes so custom compact typography is preserved
    ax.set_yticklabels([r[0] for r in rows], fontsize=ytick_fs, linespacing=1.12, color=COLORS["ink"])
    ax.set_xticklabels(
        ["−15%", "−10%", "−5%", "0%", "+5%", "+10%", "+15%", "+20%"],
        fontsize=7.4 if clean else 6.9,
    )
    ax.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
    ax.set_axisbelow(True)
    ax.axvline(0.0, color=COLORS["ink"], linewidth=1.05, zorder=4)
    ax.set_xlabel(
        "Estimated change in inflation-adjusted outdoor economic output per resident (%)",
        fontsize=7.6 if clean else 7.0,
        color=COLORS["footer"],
        labelpad=3.5 if clean else 2.5,
    )

    handles = [
        Patch(facecolor=COLORS["hunter_green"], label="Well-established positive return"),
        Patch(facecolor=COLORS["sky_blue"], label="Emerging effect (still maturing)"),
        Patch(facecolor=COLORS["watermelon"], label="Well-established economic loss"),
    ]
    legend_labels = ["Well-established positive return", "Emerging effect (still maturing)", "Well-established economic loss"]

    if clean:
        fig.legend(
            handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.025, 0.978),
            ncol=3,
            frameon=False,
            fontsize=7.45,
            handlelength=1.25,
            handletextpad=0.45,
            columnspacing=1.25,
            borderaxespad=0.0,
        )
    else:
        fig.add_artist(
            Line2D([0.0, 1.0], [0.970, 0.970], transform=fig.transFigure, color=COLORS["aggie_blue"], linewidth=0.95)
        )
        fig.add_artist(
            Rectangle((0.028, 0.970), 0.058, 0.024, transform=fig.transFigure, facecolor=COLORS["aggie_blue"], edgecolor="none")
        )
        fig.text(
            0.028,
            0.938,
            "Parks funding lifts state outdoor economies; wildfire smoke inflicts severe losses",
            ha="left",
            va="top",
            fontsize=9.8,
            fontweight="bold",
            color=COLORS["ink"],
        )
        fig.text(
            0.028,
            0.856,
            "Estimated percent change in inflation-adjusted outdoor output per resident, 50 U.S. states, 2013–2025",
            ha="left",
            va="top",
            fontsize=7.3,
            color="#333F48",
        )
        fig.legend(
            handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.025, 0.790),
            ncol=3,
            frameon=False,
            fontsize=6.95,
            handlelength=1.20,
            handletextpad=0.4,
            columnspacing=1.15,
            borderaxespad=0.0,
        )
        fig.text(
            0.028,
            0.095,
            "Note: Estimates isolate each policy or hazard shock from differences in income, population, public lands, climate, and national trends (see Technical Appendix).",
            ha="left",
            va="top",
            fontsize=5.95,
            color=COLORS["footer"],
        )
        fig.text(
            0.028,
            0.042,
            f"Source: Analysis of BEA (ORSA), U.S. Census Bureau, EPA, and NIFC data, 2012–2025 | {SOURCE_INSTITUTION}",
            ha="left",
            va="top",
            fontsize=5.95,
            color=COLORS["footer"],
        )

    _save_policy_fig(fig, "fig07_policy_and_hazard_impacts", out_dir=out_dir)


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Return True if open line segments (a1-a2) and (b1-b2) cross."""
    def _ccw(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    d1 = _ccw(a1, a2, b1)
    d2 = _ccw(a1, a2, b2)
    d3 = _ccw(b1, b2, a1)
    d4 = _ccw(b1, b2, a2)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def _point_to_segment_dist(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    """Shortest Euclidean distance from point ``p`` to segment ``a-b``."""
    abx, aby = b[0] - a[0], b[1] - a[1]
    apx, apy = p[0] - a[0], p[1] - a[1]
    ab_len2 = abx * abx + aby * aby
    if ab_len2 < 1e-12:
        return float(np.hypot(apx, apy))
    t = max(0.0, min(1.0, (apx * abx + apy * aby) / ab_len2))
    return float(np.hypot(p[0] - (a[0] + t * abx), p[1] - (a[1] + t * aby)))


def _place_all_50_state_labels(
    fig: plt.Figure,
    ax: plt.Axes,
    st: pd.DataFrame,
    exclusion_artists: list,
    *,
    state_fs: float,
    marker_radius_pt: float,
    leader_threshold_pt: float = 5.2,
) -> tuple[int, int]:
    """Deterministically place all 50 state labels in point space with crisp leader lines.

    Guarantees zero label-label, label-dot, or label-badge overlaps and applies
    2-opt uncrossing to eliminate intersecting leader lines.
    Returns ``(n_overlaps, n_crossings)`` for verification.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = float(fig.dpi)
    px_to_pt = 72.0 / dpi

    ax_bbox_px = ax.get_window_extent(renderer=renderer)
    ax_x0, ax_y0 = ax_bbox_px.x0 * px_to_pt, ax_bbox_px.y0 * px_to_pt
    ax_w, ax_h = ax_bbox_px.width * px_to_pt, ax_bbox_px.height * px_to_pt

    def _data_to_ax_pt(xd: float, yd: float) -> tuple[float, float]:
        disp = ax.transData.transform((xd, yd))
        return (disp[0] * px_to_pt - ax_x0, disp[1] * px_to_pt - ax_y0)

    def _ax_pt_to_data(xp: float, yp: float) -> tuple[float, float]:
        disp = ((xp + ax_x0) / px_to_pt, (yp + ax_y0) / px_to_pt)
        xd, yd = ax.transData.inverted().transform(disp)
        return (float(xd), float(yd))

    # Measure fixed exclusion rectangles (quadrant badges & median callouts) in ax-relative pts
    excl_boxes: list[tuple[float, float, float, float]] = []
    badge_pad = 2.2
    for art in exclusion_artists:
        bb = art.get_window_extent(renderer=renderer)
        excl_boxes.append(
            (
                bb.x0 * px_to_pt - ax_x0 - badge_pad,
                bb.y0 * px_to_pt - ax_y0 - badge_pad,
                bb.x1 * px_to_pt - ax_x0 + badge_pad,
                bb.y1 * px_to_pt - ax_y0 + badge_pad,
            )
        )

    # Measure exact rendered width & height of every 2-letter state label
    records: list[dict[str, object]] = []
    for _, r in st.iterrows():
        abbr = str(r["state_abbr"])
        px, py = _data_to_ax_pt(float(r["gdp_share_2025"]), float(r["cagr_pct"]))
        tmp = ax.text(0.5, 0.5, abbr, transform=ax.transAxes, fontsize=state_fs, fontweight="bold")
        bb = tmp.get_window_extent(renderer=renderer)
        tmp.remove()
        w_pt = bb.width * px_to_pt + 1.5
        h_pt = bb.height * px_to_pt + 1.1
        records.append(
            {
                "abbr": abbr,
                "xd": float(r["gdp_share_2025"]),
                "yd": float(r["cagr_pct"]),
                "px": px,
                "py": py,
                "w": w_pt,
                "h": h_pt,
            }
        )

    n = len(records)
    pts = [(float(rec["px"]), float(rec["py"])) for rec in records]

    # Compute dense cluster centroid (median of lower-left/central cloud) for natural radial fan-out
    cx_pt, cy_pt = _data_to_ax_pt(2.18, 2.42)

    # Compute nearest-neighbor distance in points to order isolated vs. clustered states
    nn_dist: list[float] = []
    for i in range(n):
        dmin = min(
            float(np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]))
            for j in range(n)
            if j != i
        )
        nn_dist.append(dmin)

    # Place isolated states first (hugging their dot closely), then dense cluster states from outer rim inward
    isolated_idx = sorted([i for i in range(n) if nn_dist[i] >= 12.5], key=lambda i: -nn_dist[i])
    dense_idx = sorted(
        [i for i in range(n) if nn_dist[i] < 12.5],
        key=lambda i: -float(np.hypot(pts[i][0] - cx_pt, pts[i][1] - cy_pt)),
    )
    order = isolated_idx + dense_idx

    dot_clear = marker_radius_pt + 1.5
    margin_x, margin_y = 2.0, 2.0

    def _box_from_center(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
        return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)

    def _boxes_overlap(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> bool:
        return not (b1[2] <= b2[0] or b2[2] <= b1[0] or b1[3] <= b2[1] or b2[3] <= b1[1])

    def _box_hits_dot(b: tuple[float, float, float, float], px: float, py: float, r: float) -> bool:
        nx = max(b[0], min(px, b[2]))
        ny = max(b[1], min(py, b[3]))
        return (px - nx) ** 2 + (py - ny) ** 2 < r * r

    def _valid_box(b: tuple[float, float, float, float], placed_boxes: dict[int, tuple[float, float, float, float]], skip_idx: int = -1) -> bool:
        if b[0] < margin_x or b[2] > (ax_w - margin_x) or b[1] < margin_y or b[3] > (ax_h - margin_y):
            return False
        for eb in excl_boxes:
            if _boxes_overlap(b, eb):
                return False
        for _j, (dpx, dpy) in enumerate(pts):
            if _box_hits_dot(b, dpx, dpy, dot_clear):
                return False
        return all(not (j != skip_idx and _boxes_overlap(b, pb)) for j, pb in placed_boxes.items())

    placed_centers: dict[int, tuple[float, float]] = {}
    placed_boxes: dict[int, tuple[float, float, float, float]] = {}

    scale_f = max(1.0, state_fs / 5.2)
    angles = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    radii = [r * scale_f for r in (5.6, 7.0, 8.8, 11.0, 13.5, 16.5, 20.0, 24.5, 29.5, 35.0, 42.0, 50.0, 60.0, 72.0)]

    def _seg_hits_box(a: tuple[float, float], b: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
        """Check if segment a-b intersects rectangle box (sampled along segment)."""
        for t in (0.2, 0.35, 0.5, 0.65, 0.8):
            sx = a[0] + t * (b[0] - a[0])
            sy = a[1] + t * (b[1] - a[1])
            if box[0] <= sx <= box[2] and box[1] <= sy <= box[3]:
                return True
        return False

    for i in order:
        px, py = pts[i]
        w, h = float(records[i]["w"]), float(records[i]["h"])
        out_ang = float(np.arctan2(py - cy_pt, px - cx_pt))
        is_isolated = nn_dist[i] >= 12.5

        best_score = float("inf")
        best_c: tuple[float, float] | None = None

        for rad in radii:
            if best_c is not None and rad > best_score + 10.0:
                break
            for ang in angles:
                cx = px + rad * float(np.cos(ang))
                cy = py + rad * float(np.sin(ang))
                b = _box_from_center(cx, cy, w, h)
                if not _valid_box(b, placed_boxes):
                    continue

                score = rad
                if is_isolated:
                    score += 1.4 * abs(float(np.sin(ang)))
                else:
                    ang_diff = abs(((ang - out_ang + np.pi) % (2.0 * np.pi)) - np.pi)
                    score += 3.2 * (ang_diff / np.pi)

                # Strongly penalize leader crossings, cutting over other dots, or sitting closer to a neighbor's dot
                for j, (jcx, jcy) in placed_centers.items():
                    if _segments_intersect((px, py), (cx, cy), pts[j], (jcx, jcy)):
                        score += 160.0
                min_other_dot = min(
                    float(np.hypot(cx - dpx, cy - dpy))
                    for j, (dpx, dpy) in enumerate(pts)
                    if j != i
                )
                if min_other_dot < rad - 1.5:
                    score += 48.0
                if rad > leader_threshold_pt + 1.0:
                    for j, (dpx, dpy) in enumerate(pts):
                        if j != i and _point_to_segment_dist((dpx, dpy), (px, py), (cx, cy)) < (marker_radius_pt + 1.1):
                            score += 45.0
                    for _j, pb in placed_boxes.items():
                        if _seg_hits_box((px, py), (cx, cy), pb):
                            score += 55.0

                if score < best_score:
                    best_score = score
                    best_c = (cx, cy)

        # Fallback: fine grid search across plot if radial rings were all blocked
        if best_c is None:
            for gx in np.linspace(margin_x + w / 2.0, ax_w - margin_x - w / 2.0, 64):
                for gy in np.linspace(margin_y + h / 2.0, ax_h - margin_y - h / 2.0, 32):
                    b = _box_from_center(float(gx), float(gy), w, h)
                    if _valid_box(b, placed_boxes):
                        d = float(np.hypot(gx - px, gy - py))
                        if d < best_score:
                            best_score = d
                            best_c = (float(gx), float(gy))

        assert best_c is not None, f"Could not place label for {records[i]['abbr']}"
        placed_centers[i] = best_c
        placed_boxes[i] = _box_from_center(best_c[0], best_c[1], w, h)

    # Stage B: Local 2-opt swap pass to eliminate leader crossings & shorten nearby leaders
    max_swap_pair = 36.0 * scale_f
    max_swap_leader = 32.0 * scale_f
    for _ in range(12):
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                pi, pj = pts[i], pts[j]
                # Only ever consider swapping nearby states (never teleport across the chart!)
                if float(np.hypot(pi[0] - pj[0], pi[1] - pj[1])) > max_swap_pair:
                    continue
                ci, cj = placed_centers[i], placed_centers[j]
                # Never create a long leader via swapping
                if max(float(np.hypot(cj[0] - pi[0], cj[1] - pi[1])), float(np.hypot(ci[0] - pj[0], ci[1] - pj[1]))) > max_swap_leader:
                    continue
                bi_new = _box_from_center(cj[0], cj[1], float(records[i]["w"]), float(records[i]["h"]))
                bj_new = _box_from_center(ci[0], ci[1], float(records[j]["w"]), float(records[j]["h"]))
                if _boxes_overlap(bi_new, bj_new):
                    continue
                reduced = {k: v for k, v in placed_boxes.items() if k not in (i, j)}
                if not (_valid_box(bi_new, reduced) and _valid_box(bj_new, reduced)):
                    continue

                def _pair_cost(
                    c_i: tuple[float, float],
                    c_j: tuple[float, float],
                    *,
                    idx_i: int = i,
                    idx_j: int = j,
                    pt_i: tuple[float, float] = pi,
                    pt_j: tuple[float, float] = pj,
                ) -> tuple[int, float]:
                    cross = 1 if _segments_intersect(pt_i, c_i, pt_j, c_j) else 0
                    dot_hits = 0
                    for k in range(n):
                        if k in (idx_i, idx_j):
                            continue
                        ck = placed_centers[k]
                        if _segments_intersect(pt_i, c_i, pts[k], ck):
                            cross += 1
                        if _segments_intersect(pt_j, c_j, pts[k], ck):
                            cross += 1
                        if _point_to_segment_dist(pts[k], pt_i, c_i) < (marker_radius_pt + 1.0):
                            dot_hits += 1
                        if _point_to_segment_dist(pts[k], pt_j, c_j) < (marker_radius_pt + 1.0):
                            dot_hits += 1
                    dist = float(np.hypot(c_i[0] - pt_i[0], c_i[1] - pt_i[1]) + np.hypot(c_j[0] - pt_j[0], c_j[1] - pt_j[1]))
                    return (cross, dist + 14.0 * dot_hits)

                if _pair_cost(cj, ci) < _pair_cost(ci, cj):
                    placed_centers[i], placed_centers[j] = cj, ci
                    placed_boxes[i], placed_boxes[j] = bi_new, bj_new
                    improved = True
        if not improved:
            break

    # Final verification & drawing (explicit z-order: leader lines behind dots & labels!)
    assert n == 50, f"Expected 50 states, got {n}"
    n_overlaps = 0
    n_crossings = 0
    for i in range(n):
        for j in range(i + 1, n):
            if _boxes_overlap(placed_boxes[i], placed_boxes[j]):
                n_overlaps += 1
            if _segments_intersect(pts[i], placed_centers[i], pts[j], placed_centers[j]):
                n_crossings += 1

    halo = [pe.withStroke(linewidth=2.0 if state_fs >= 6.5 else 1.6, foreground=COLORS["fighting_white"]), pe.Normal()]
    leader_lw = 0.62 if state_fs >= 6.5 else 0.50
    for i, rec in enumerate(records):
        cx, cy = placed_centers[i]
        px, py = pts[i]
        w, h = float(rec["w"]), float(rec["h"])
        # Closest point on label box boundary to marker center
        nx = max(cx - w / 2.0, min(px, cx + w / 2.0))
        ny = max(cy - h / 2.0, min(py, cy + h / 2.0))
        edge_dist = float(np.hypot(px - nx, py - ny))

        lx_d, ly_d = _ax_pt_to_data(cx, cy)
        if edge_dist > leader_threshold_pt:
            # Draw crisp leader line strictly BEHIND dots (zorder=2.2) stopping cleanly at label edge
            vx, vy = nx - px, ny - py
            vlen = float(np.hypot(vx, vy))
            if vlen > 1e-6:
                ex = nx - 1.0 * (vx / vlen)
                ey = ny - 1.0 * (vy / vlen)
                ex_d, ey_d = _ax_pt_to_data(ex, ey)
                ax.plot(
                    [float(rec["xd"]), ex_d],
                    [float(rec["yd"]), ey_d],
                    color="#7E8B98",
                    linewidth=leader_lw,
                    solid_capstyle="round",
                    zorder=2.2,
                )

        ax.text(
            lx_d,
            ly_d,
            str(rec["abbr"]),
            ha="center",
            va="center",
            fontsize=state_fs,
            fontweight="bold",
            color=COLORS["ink"],
            path_effects=halo,
            zorder=5,
        )

    return n_overlaps, n_crossings


def make_fig08_state_policy_archetypes(
    panel_df: pd.DataFrame, *, clean: bool = False, out_dir: Path | None = None
) -> None:
    """Figure 8: Standalone 50-State Strategic Policy Archetype Quadrant (7.5w x 6.0h), all 50 states labeled."""
    set_theme(mode="print")
    d12 = panel_df[panel_df["year"] == 2012].set_index("state_fips")
    d25 = panel_df[panel_df["year"] == 2025].set_index("state_fips")
    st = pd.DataFrame(
        {
            "state_abbr": d25["state_abbr"],
            "bea_region": d25["bea_region"],
            "gdp_share_2025": d25["orsa_gdp_share_pct"],
            "cagr_pct": (((d25["orsa_real_va"] / d12["orsa_real_va"]) ** (1.0 / 13.0)) - 1.0) * 100.0,
            "public_land": d25["public_land_share_pct"],
            "conv_share": d25["orsa_conv_share_pct"],
        }
    )

    def _archetype(row: pd.Series) -> str:
        if row["public_land"] >= 30.0 and row["bea_region"] in ("Rocky Mountain", "Far West", "Southwest"):
            return "High-Amenity Western Gateways"
        if (
            row["state_abbr"] == "WV"
            or row["conv_share"] >= 37.5
            or row["bea_region"] in ("Great Lakes", "Mideast", "New England")
        ):
            return "Manufacturing & Legacy Economies"
        return "Emerging Sunbelt & Coastal Markets"

    st["archetype"] = st.apply(_archetype, axis=1)
    arch_order = (
        "High-Amenity Western Gateways",
        "Emerging Sunbelt & Coastal Markets",
        "Manufacturing & Legacy Economies",
    )
    arch_colors = {
        "High-Amenity Western Gateways": COLORS["hunter_green"],
        "Emerging Sunbelt & Coastal Markets": COLORS["sky_blue"],
        "Manufacturing & Legacy Economies": COLORS["tangerine"],
    }
    arch_markers = {
        "High-Amenity Western Gateways": "o",
        "Emerging Sunbelt & Coastal Markets": "s",
        "Manufacturing & Legacy Economies": "^",
    }

    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    if clean:
        fig.subplots_adjust(left=0.092, right=0.975, top=0.925, bottom=0.105)
    else:
        fig.subplots_adjust(left=0.092, right=0.975, top=0.818, bottom=0.168)

    med_x = float(st["gdp_share_2025"].median())
    med_y = float(st["cagr_pct"].median())
    ax.axvline(med_x, color=COLORS["gray"], lw=0.95, ls="--", zorder=1)
    ax.axhline(med_y, color=COLORS["gray"], lw=0.95, ls="--", zorder=1)

    marker_size = 54 if clean else 46
    marker_r_pt = float(np.sqrt(marker_size / np.pi))
    for arch in arch_order:
        sub_a = st[st["archetype"] == arch]
        ax.scatter(
            sub_a["gdp_share_2025"],
            sub_a["cagr_pct"],
            s=marker_size,
            marker=arch_markers[arch],
            color=arch_colors[arch],
            alpha=0.88,
            edgecolor=COLORS["fighting_white"],
            linewidth=0.65,
            zorder=3,
        )

    # Quadrant strategic callout badges (clean corner whitespace; below scatter zorder so dots never clip)
    badge_fs = 7.05 if clean else 6.85
    badge_bbox = {"facecolor": COLORS["fighting_white"], "edgecolor": "none", "alpha": 0.92, "pad": 1.3}
    excl_artists = [
        ax.text(
            6.30, 5.56,
            "HIGH RELIANCE · FAST GROWTH\nDefend workforce housing & air quality",
            ha="right", va="top", fontsize=badge_fs, fontweight="bold", linespacing=1.18,
            color=COLORS["hunter_green"], bbox=badge_bbox, zorder=2,
        ),
        ax.text(
            1.18, 5.56,
            "EMERGING GROWTH MARKETS\nLock in parks & public access early",
            ha="left", va="top", fontsize=badge_fs, fontweight="bold", linespacing=1.18,
            color=COLORS["sky_blue"], bbox=badge_bbox, zorder=2,
        ),
        ax.text(
            6.30, -0.62,
            "HIGH RELIANCE · SLOWER GROWTH\nDiversify beyond seasonal tourism peaks",
            ha="right", va="bottom", fontsize=badge_fs, fontweight="bold", linespacing=1.18,
            color=COLORS["footer"], bbox=badge_bbox, zorder=2,
        ),
        ax.text(
            1.18, -0.62,
            "DIVERSIFIED & LEGACY ECONOMIES\nModernize gear clusters & rural broadband",
            ha="left", va="bottom", fontsize=badge_fs, fontweight="bold", linespacing=1.18,
            color=COLORS["tangerine"], bbox=badge_bbox, zorder=2,
        ),
    ]

    # Label median crosshairs cleanly in open whitespace
    med_fs = 7.1 if clean else 6.85
    excl_artists.append(
        ax.text(med_x + 0.06, 5.56, f"U.S. median ({med_x:.2f}%)", fontsize=med_fs, color=COLORS["footer"], ha="left", va="top", zorder=2)
    )
    excl_artists.append(
        ax.text(6.30, med_y + 0.08, f"U.S. median (+{med_y:.1f}%/yr)", fontsize=med_fs, color=COLORS["footer"], ha="right", va="bottom", zorder=2)
    )

    ax.set_xlim(1.15, 6.38)
    ax.set_ylim(-0.75, 5.68)
    ax.set_xticks([2, 3, 4, 5, 6])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    format_economist_axes(ax, kind="scatter", grid=True)
    ax.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
    ax.tick_params(axis="both", labelsize=8.4 if clean else 8.0, pad=3.8)
    ax.set_xlabel(
        "Outdoor recreation share of state GDP in 2025 (%)",
        fontsize=8.6 if clean else 8.2,
        color=COLORS["ink"],
        labelpad=5.0,
    )
    ax.set_ylabel(
        "Average annual inflation-adjusted growth, 2012–2025 (%/year)",
        fontsize=8.6 if clean else 8.2,
        color=COLORS["ink"],
        labelpad=6.0,
    )

    # Place ALL 50 state labels collision-free with automatic leader lines where fanned out
    n_ov, n_cr = _place_all_50_state_labels(
        fig,
        ax,
        st,
        excl_artists,
        state_fs=7.2 if clean else 6.85,
        marker_radius_pt=marker_r_pt,
        leader_threshold_pt=8.0 if clean else 7.4,
    )
    logger.info("Figure 8 [%s]: labeled all 50 states (overlaps=%d, leader crossings=%d).", "clean" if clean else "full", n_ov, n_cr)

    arch_handles = [
        Line2D(
            [0],
            [0],
            marker=arch_markers[a],
            color="none",
            markerfacecolor=arch_colors[a],
            markeredgecolor=COLORS["fighting_white"],
            markeredgewidth=0.6,
            markersize=6.8 if clean else 6.2,
            label=a,
        )
        for a in arch_order
    ]
    legend_labels = list(arch_order)
    if clean:
        fig.legend(
            arch_handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.025, 0.985),
            ncol=3,
            frameon=False,
            fontsize=8.3,
            handlelength=1.2,
            handletextpad=0.40,
            columnspacing=1.25,
            borderaxespad=0.0,
        )
    else:
        fig.add_artist(
            Line2D([0.0, 1.0], [0.982, 0.982], transform=fig.transFigure, color=COLORS["aggie_blue"], linewidth=0.95)
        )
        fig.add_artist(
            Rectangle((0.028, 0.982), 0.058, 0.014, transform=fig.transFigure, facecolor=COLORS["aggie_blue"], edgecolor="none")
        )
        fig.text(
            0.028,
            0.960,
            "U.S. states fall into three distinct outdoor recreation policy playbooks",
            ha="left",
            va="top",
            fontsize=11.1,
            fontweight="bold",
            color=COLORS["ink"],
        )
        fig.text(
            0.028,
            0.920,
            "Outdoor recreation share of state GDP in 2025 vs. average annual inflation-adjusted growth (2012–2025), 50 U.S. states",
            ha="left",
            va="top",
            fontsize=7.9,
            color="#333F48",
        )
        fig.legend(
            arch_handles,
            legend_labels,
            loc="upper left",
            bbox_to_anchor=(0.024, 0.882),
            ncol=3,
            frameon=False,
            fontsize=7.85,
            handlelength=1.15,
            handletextpad=0.35,
            columnspacing=1.15,
            borderaxespad=0.0,
        )
        fig.text(
            0.028,
            0.072,
            f"Note: Dashed lines divide states at 50-state medians ({med_x:.2f}% share of state GDP; +{med_y:.1f}%/yr real growth). Marker shapes and colors\n"
            "reflect each state's primary structural playbook; thin leader lines connect densely clustered states to their labels.",
            ha="left",
            va="top",
            fontsize=6.6,
            linespacing=1.26,
            color=COLORS["footer"],
        )
        fig.text(
            0.028,
            0.023,
            f"Source: Analysis of U.S. Bureau of Economic Analysis (ORSA & State GDP) and USGS data, 2012–2025 | {SOURCE_INSTITUTION}",
            ha="left",
            va="top",
            fontsize=6.6,
            color=COLORS["footer"],
        )
    _save_policy_fig(fig, "fig08_state_policy_archetypes", out_dir=out_dir)


def generate_all_policy_figures(*, clean: bool = False, out_dir: Path | None = None) -> list[Path]:
    """Generate all 8 executive policy figures (PNG/PDF/SVG); optionally title/note-free."""
    set_global_seed(SEED)
    target_dir = out_dir or (PATHS.outputs_figures / "no_titles_notes" if clean else PATHS.outputs_figures)
    target_dir.mkdir(parents=True, exist_ok=True)
    panel_df = pd.read_parquet(PATHS.data_processed / "panel.parquet")

    generators = [
        ("fig01_us_choropleth_orsa_2025", lambda: make_fig01_choropleth(panel_df, clean=clean, out_dir=target_dir)),
        ("fig02_national_and_regional_trajectories", lambda: make_fig02_trajectories(panel_df, clean=clean, out_dir=target_dir)),
        ("fig03_domain_drivers_comparison", lambda: make_fig03_domain_drivers(clean=clean, out_dir=target_dir)),
        ("fig04_top_drivers_growth_vs_level", lambda: make_fig04_top_drivers(clean=clean, out_dir=target_dir)),
        ("fig05_state_growth_anatomy", lambda: make_fig05_state_growth_anatomy(clean=clean, out_dir=target_dir)),
        ("fig06_nonlinear_thresholds", lambda: make_fig06_nonlinear_thresholds(clean=clean, out_dir=target_dir)),
        ("fig07_policy_and_hazard_impacts", lambda: make_fig07_policy_and_hazard_impacts(clean=clean, out_dir=target_dir)),
        ("fig08_state_policy_archetypes", lambda: make_fig08_state_policy_archetypes(panel_df, clean=clean, out_dir=target_dir)),
    ]

    produced: list[Path] = []
    mode_lbl = "clean (no titles/notes)" if clean else "full"
    for name, fn in generators:
        logger.info("Rendering policy figure %s [%s] (PNG/PDF/SVG)...", name, mode_lbl)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn()
        produced.append(target_dir / f"{name}.png")
    logger.info("Generated %d policy figures [%s] in %s", len(produced), mode_lbl, target_dir)
    return produced


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    files = generate_all_policy_figures()
    print(f"Successfully generated {len(files)} executive policy figures (PNG + PDF + SVG).")
