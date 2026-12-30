"""Generate LinkedIn-optimized square (1500x1500 px) PNGs for all Policy Report visuals.

Covers every figure and table in the Executive Policy Report (excluding Technical
Appendix figures/tables), splitting multi-panel figures into standalone 1:1
mobile-readable cards:
  - Figure 1  -> 01a (GDP share map), 01b (Annual growth map)
  - Figure 2  -> 02a (Core vs. tourism trajectories), 02b (Regional trajectories)
  - Figure 3  -> 03a (Four factor groups explained), 03b (Factor shares stacked bars)
  - Figure 4  -> 04a (Top 10 annual growth drivers), 04b (Top 10 long-term GDP drivers)
  - Figure 5  -> 05a (Fastest-growing leaders anatomy), 05b (Slower-growing states anatomy)
  - Figure 6  -> 06a (Remote work), 06b (Housing rents), 06c (Summer heat + definition), 06d (Federal lands)
  - Figure 7  -> 07  (Parks funding vs. wildfire smoke)
  - Figure 8  -> 08  (50-state policy playbooks quadrant)
  - Table 1   -> 09  (Fastest-growing vs. slower-growing states)
  - Table 2   -> 10  (Policy levers and wildfire shock impacts)

Every exported PNG is rendered at exact 1500x1500 px (5.0" x 5.0" at 300 DPI) and
re-encoded from raw RGB pixel bytes with Pillow so only minimal structural PNG
chunks (IHDR, IDAT, IEND) remain — zero EXIF, XMP, ICC, software, timestamp, or
text metadata chunks.

Exports to ``outputs/linkedin/``.
"""

from __future__ import annotations

import io
import logging
import struct
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from src.config import PATHS, SEED, set_global_seed
from src.constants import FIPS_TO_BEA_REGION
from src.visualization.generate_policy_figures import (
    BEA_REGION_LABEL_SPECS,
    DOMAIN_COLORS,
    PLAIN_ENGLISH_LABELS,
    _load_us_states_gdf,
)
from src.visualization.usu_economist_viz import (
    COLORS,
    add_recession_band,
    format_economist_axes,
    get_colormap,
    set_theme,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canvas & Brand Constants (5.0" x 5.0" @ 300 DPI = 1500 x 1500 px square)
# ---------------------------------------------------------------------------
FIG_SIZE = (5.0, 5.0)
DPI = 300
OUT_DIR = PATHS.outputs / "linkedin"

LATO_BOLD_PATH = Path.home() / "Library/Fonts/Lato-Bold.ttf"
LATO_REGULAR_PATH = Path.home() / "Library/Fonts/Lato-Regular.ttf"
LATO_ITALIC_PATH = Path.home() / "Library/Fonts/Lato-Italic.ttf"
LATO_BOLD_ITALIC_PATH = Path.home() / "Library/Fonts/Lato-BoldItalic.ttf"

MERRI_DIR = Path("/usr/local/texlive/2023/texmf-dist/fonts/opentype/sorkin/merriweather")
MERRI_REGULAR_PATH = MERRI_DIR / "Merriweather-Regular.otf"
MERRI_BOLD_PATH = MERRI_DIR / "Merriweather-Bold.otf"
MERRI_ITALIC_PATH = MERRI_DIR / "Merriweather-Italic.otf"

AGGIE_BLUE = COLORS["aggie_blue"]        # #0F2439
HUNTER_GREEN = COLORS["hunter_green"]    # #124734
SKY_BLUE = COLORS["sky_blue"]            # #288DC2
SKY_TEXT = "#1A6B9A"
TANGERINE = COLORS["tangerine"]          # #F58220
TANGERINE_TEXT = "#B85600"
WATERMELON = COLORS["watermelon"]        # #D64550
CRIMSON = "#B8293D"
INK = COLORS["ink"]                      # #1A1F24
SUBTITLE_GRAY = "#3B4754"
FOOTER_GRAY = "#5A6570"
WHITE = "#FFFFFF"
LIGHT_BG = "#F6F8FA"
RULE_GRAY = "#D6DFE7"

INSTITUTION_TAG = "Institute of Outdoor Recreation & Tourism · Utah State University"
SHORT_BRAND_TAG = "IORT · Utah State University"

# Concise domain names for mobile-readable 2x2 legends
MOBILE_DOMAIN_LABELS: dict[str, str] = {
    "economic": "Economic & Infrastructure",
    "environmental": "Nature, Climate & Public Lands",
    "social": "People, Lifestyle & Migration",
    "political": "Public Policy & Funding",
}


def _register_fonts() -> dict[str, FontProperties]:
    """Load Lato and Merriweather directly from disk and set Lato as default sans."""
    paths = {
        "lato_bold": LATO_BOLD_PATH,
        "lato_reg": LATO_REGULAR_PATH,
        "lato_ital": LATO_ITALIC_PATH,
        "lato_bold_ital": LATO_BOLD_ITALIC_PATH,
        "merri_reg": MERRI_REGULAR_PATH,
        "merri_bold": MERRI_BOLD_PATH,
        "merri_ital": MERRI_ITALIC_PATH,
    }
    props: dict[str, FontProperties] = {}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Required font file missing: {p}")
        font_manager.fontManager.addfont(str(p))
        props[key] = FontProperties(fname=str(p))
    return props


def _apply_linkedin_theme() -> None:
    """Apply clean print theme overridden with Lato for crisp smartphone legibility."""
    set_theme(mode="print")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Lato", "Helvetica", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _draw_linkedin_chrome(
    fig: plt.Figure,
    headline: str,
    subtitle: str,
    source_line: str,
    *,
    note_line: str | None = None,
    headline_fs: float = 13.6,
    subtitle_fs: float = 9.2,
    subtitle_y: float = 0.858,
) -> None:
    """Draw USU x Economist square LinkedIn card chrome (top rule, tag, headline, footer)."""
    fig.patch.set_facecolor(WHITE)
    for ax in fig.axes:
        if ax.get_facecolor() != (0.0, 0.0, 0.0, 0.0):
            ax.set_facecolor(WHITE)

    # Top Aggie Blue rule + signature corner accent block
    fig.add_artist(
        Line2D([0.045, 0.955], [0.966, 0.966], transform=fig.transFigure, color=AGGIE_BLUE, linewidth=1.35)
    )
    fig.add_artist(
        Rectangle((0.045, 0.966), 0.092, 0.018, transform=fig.transFigure, facecolor=AGGIE_BLUE, edgecolor="none")
    )

    # Punchy 2-line takeaway headline
    fig.text(
        0.045,
        0.946,
        headline,
        ha="left",
        va="top",
        fontsize=headline_fs,
        fontweight="bold",
        linespacing=1.18,
        color=INK,
        parse_math=False,
    )
    # Concise subtitle
    fig.text(
        0.045,
        subtitle_y,
        subtitle,
        ha="left",
        va="top",
        fontsize=subtitle_fs,
        linespacing=1.22,
        color=SUBTITLE_GRAY,
        parse_math=False,
    )

    # Bottom hairline rule + clean split institutional attribution (never clips!)
    footer_rule_y = 0.092 if note_line else 0.078
    fig.add_artist(
        Line2D([0.045, 0.955], [footer_rule_y, footer_rule_y], transform=fig.transFigure, color=RULE_GRAY, linewidth=0.8)
    )
    if note_line:
        fig.text(
            0.045,
            0.079,
            note_line,
            ha="left",
            va="top",
            fontsize=7.25,
            color=FOOTER_GRAY,
            parse_math=False,
        )
        fig.text(
            0.045,
            0.044,
            source_line,
            ha="left",
            va="top",
            fontsize=7.1,
            color=FOOTER_GRAY,
            parse_math=False,
        )
        fig.text(
            0.955,
            0.044,
            SHORT_BRAND_TAG,
            ha="right",
            va="top",
            fontsize=7.4,
            fontweight="bold",
            color=AGGIE_BLUE,
            parse_math=False,
        )
    else:
        fig.text(
            0.045,
            0.062,
            source_line,
            ha="left",
            va="top",
            fontsize=7.4,
            color=FOOTER_GRAY,
            parse_math=False,
        )
        fig.text(
            0.045,
            0.031,
            INSTITUTION_TAG,
            ha="left",
            va="top",
            fontsize=7.6,
            fontweight="bold",
            color=AGGIE_BLUE,
            parse_math=False,
        )


def _verify_zero_metadata_png(path: Path) -> list[str]:
    """Read raw PNG binary chunks and assert ONLY structural IHDR/IDAT/IEND exist."""
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG signature: {path}"
    pos = 8
    chunks: list[str] = []
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8].decode("ascii")
        chunks.append(ctype)
        pos += 12 + length
    allowed = {"IHDR", "IDAT", "IEND"}
    extra = sorted(set(chunks) - allowed)
    if extra:
        raise AssertionError(f"Unexpected non-structural PNG metadata chunks in {path.name}: {extra}")
    return chunks


def _save_linkedin_png(fig: plt.Figure, filename: str, out_dir: Path = OUT_DIR) -> Path:
    """Render figure to exact 1500x1500 px RGB PNG with ALL metadata chunks stripped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches=None, facecolor=WHITE)
    plt.close(fig)

    buf.seek(0)
    with Image.open(buf) as src_img:
        rgb = src_img.convert("RGB")
        # Rebuild fresh Image from raw RGB bytes -> zero .info, EXIF, ICC, tEXt, iTXt, pHYs, tIME
        clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())

    out_path = out_dir / filename
    clean.save(out_path, format="PNG", optimize=True)
    _verify_zero_metadata_png(out_path)
    assert clean.size == (1500, 1500), f"Expected 1500x1500 px, got {clean.size} for {filename}"
    return out_path


# ---------------------------------------------------------------------------
# 1. Figure 1A & 1B: US Choropleth Maps (Split into 2 standalone square maps)
# ---------------------------------------------------------------------------
def make_linkedin_fig01(panel_df: pd.DataFrame, out_dir: Path = OUT_DIR) -> list[Path]:
    _apply_linkedin_theme()
    gdf = _load_us_states_gdf()
    d12 = panel_df[panel_df["year"] == 2012].set_index("state_fips")
    d25 = panel_df[panel_df["year"] == 2025].set_index("state_fips")
    metrics = pd.DataFrame(
        {
            "state_fips": d25.index,
            "orsa_gdp_share_2025": d25["orsa_gdp_share_pct"].to_numpy(),
            "real_va_cagr_pct": (((d25["orsa_real_va"] / d12["orsa_real_va"]) ** (1.0 / 13.0)) - 1.0).to_numpy() * 100.0,
        }
    )
    gdf = gdf.merge(metrics, on="state_fips", how="left")
    gdf["bea_region"] = gdf["state_fips"].map(FIPS_TO_BEA_REGION)
    med_cagr = float(metrics["real_va_cagr_pct"].median())

    def _render_single_map(
        *,
        filename: str,
        headline: str,
        subtitle: str,
        note_line: str,
        value_col: str,
        cmap,
        norm: Normalize,
        cbar_label: str,
        cbar_ticks: list[float],
        cbar_fmt: str,
        callouts: list[tuple[str, str, tuple[float, float]]],
        ak_stat: str,
        hi_stat: str,
    ) -> Path:
        fig = plt.figure(figsize=FIG_SIZE)
        ax = fig.add_axes([0.025, 0.285, 0.950, 0.540])

        conus = gdf[~gdf["state_fips"].isin(["02", "15"])].to_crs("EPSG:5070")
        conus_regions = conus.dissolve(by="bea_region")
        alaska = gdf[gdf["state_fips"] == "02"].to_crs("EPSG:3338")
        hawaii = gdf[gdf["state_fips"] == "15"].to_crs("EPSG:4326")

        conus.plot(
            column=value_col,
            cmap=cmap,
            norm=norm,
            linewidth=0.55,
            edgecolor=WHITE,
            ax=ax,
            zorder=1,
        )
        conus_regions.boundary.plot(ax=ax, color=WHITE, linewidth=2.3, zorder=2)
        conus_regions.boundary.plot(ax=ax, color=AGGIE_BLUE, linewidth=1.35, zorder=3)
        ax.set_axis_off()

        minx, miny, maxx, maxy = conus.total_bounds
        yrange = maxy - miny
        ax.set_xlim(minx - 100_000, maxx + 690_000)
        ax.set_ylim(miny - 0.16 * yrange, maxy + 0.14 * yrange)

        # Crisp mobile-readable BEA region labels
        halo = [pe.withStroke(linewidth=2.8, foreground=WHITE, alpha=0.95)]
        for _, (lx, ly, txt, anchor) in BEA_REGION_LABEL_SPECS.items():
            if anchor is None:
                ax.text(
                    lx, ly, txt,
                    ha="center", va="center", fontsize=7.6, fontweight="bold",
                    color=AGGIE_BLUE, path_effects=halo, linespacing=0.95, zorder=5,
                )
            else:
                ax.annotate(
                    txt, xy=anchor, xytext=(lx, ly),
                    ha="left", va="center", fontsize=7.5, fontweight="bold",
                    color=AGGIE_BLUE, path_effects=halo, linespacing=0.95,
                    arrowprops={"arrowstyle": "-", "color": AGGIE_BLUE, "lw": 0.85},
                    zorder=5,
                )

        # Bold mobile-readable state callout badges
        conus_idx = conus.set_index("STUSPS")
        for abbr, label, (dx, dy) in callouts:
            if abbr not in conus_idx.index:
                continue
            pt = conus_idx.loc[abbr].geometry.representative_point()
            ax.annotate(
                label,
                xy=(pt.x, pt.y),
                xytext=(pt.x + dx, pt.y + dy),
                fontsize=8.6,
                fontweight="bold",
                color=INK,
                ha="center",
                va="center",
                bbox={"facecolor": WHITE, "edgecolor": AGGIE_BLUE, "alpha": 0.96, "pad": 2.2, "lw": 0.75},
                arrowprops={"arrowstyle": "-", "color": AGGIE_BLUE, "lw": 0.95},
                zorder=6,
            )

        # Alaska & Hawaii insets placed cleanly in bottom-left whitespace below CONUS
        ax_ak = fig.add_axes([0.045, 0.242, 0.225, 0.160])
        alaska.plot(column=value_col, cmap=cmap, norm=norm, linewidth=0.8, edgecolor=AGGIE_BLUE, ax=ax_ak)
        ax_ak.set_xlim(-2_150_000, 1_550_000)
        ax_ak.set_ylim(180_000, 2_450_000)
        ax_ak.set_axis_off()
        ax_ak.set_facecolor("none")
        ax_ak.text(
            0.46, -0.02, ak_stat, transform=ax_ak.transAxes,
            ha="center", va="top", fontsize=8.3, fontweight="bold", color=INK,
        )

        ax_hi = fig.add_axes([0.285, 0.245, 0.16, 0.122])
        hawaii.plot(column=value_col, cmap=cmap, norm=norm, linewidth=0.75, edgecolor=AGGIE_BLUE, ax=ax_hi)
        ax_hi.set_xlim(-160.5, -154.5)
        ax_hi.set_ylim(18.2, 22.4)
        ax_hi.set_axis_off()
        ax_hi.set_facecolor("none")
        ax_hi.text(
            0.50, -0.04, hi_stat, transform=ax_hi.transAxes,
            ha="center", va="top", fontsize=8.3, fontweight="bold", color=INK,
        )

        # Big horizontal colorbar cleanly anchored well above bottom footer rule
        cax = fig.add_axes([0.11, 0.184, 0.78, 0.026])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cbar.outline.set_linewidth(0.6)
        cbar.outline.set_edgecolor(COLORS["gray"])
        cbar.set_ticks(cbar_ticks)
        cbar.set_ticklabels([cbar_fmt.format(t) for t in cbar_ticks])
        cbar.ax.tick_params(labelsize=8.7, length=3.0, color=FOOTER_GRAY, labelcolor=INK)
        cbar.set_label(cbar_label, fontsize=8.8, fontweight="bold", color=INK, labelpad=3.5)

        _draw_linkedin_chrome(
            fig,
            headline=headline,
            subtitle=subtitle,
            source_line="Source: BEA ORSA & State GDP (2012–2025)",
            note_line=note_line,
            headline_fs=13.6,
            subtitle_fs=9.3,
            subtitle_y=0.855,
        )
        return _save_linkedin_png(fig, filename, out_dir=out_dir)

    p1 = _render_single_map(
        filename="01a_fig01_state_gdp_share_2025.png",
        headline="Mountain West, Alaska, and Hawaii rely\nmost on outdoor recreation",
        subtitle="Outdoor recreation share of state GDP in 2025 (%), across 8 BEA regions",
        note_line="Top 5 states: Hawaii (6.1%), Alaska (5.3%), Montana (4.9%), Vermont (4.4%), Wyoming (4.4%).",
        value_col="orsa_gdp_share_2025",
        cmap=get_colormap("sequential_blue"),
        norm=Normalize(vmin=1.0, vmax=6.2),
        cbar_label="Share of state economy (% of GDP)",
        cbar_ticks=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        cbar_fmt="{:.0f}%",
        callouts=[
            ("MT", "MT: 4.9%", (-90_000, 490_000)),
            ("VT", "VT: 4.4%", (-420_000, 420_000)),
        ],
        ak_stat="AK: 5.3%",
        hi_stat="HI: 6.1%",
    )
    p2 = _render_single_map(
        filename="01b_fig01_state_annual_growth_2012_2025.png",
        headline="Idaho, Tennessee, and Utah led U.S.\noutdoor economic growth since 2012",
        subtitle="Average annual inflation-adjusted growth (%/year), 2012–2025",
        note_line=f"Centered on 50-state median (+{med_cagr:.1f}%/yr). Leaders: ID (+4.9%), TN (+4.5%), UT (+4.2%).",
        value_col="real_va_cagr_pct",
        cmap=get_colormap("diverging_usu_r"),
        norm=TwoSlopeNorm(vmin=-0.5, vcenter=med_cagr, vmax=5.0),
        cbar_label="Average annual real growth (%/year)",
        cbar_ticks=[0.0, 1.3, round(med_cagr, 1), 3.8, 5.0],
        cbar_fmt="{:+.1f}%",
        callouts=[
            ("ID", "ID: +4.9%/yr", (-280_000, 510_000)),
            ("TN", "TN: +4.5%/yr", (1_180_000, -140_000)),
            ("LA", "LA: −0.4%/yr", (-90_000, -470_000)),
        ],
        ak_stat="AK: +4.2%/yr",
        hi_stat="HI: +2.0%/yr",
    )
    return [p1, p2]


# ---------------------------------------------------------------------------
# 2. Figure 2A & 2B: National Segment Split & Regional Growth Trajectories
# ---------------------------------------------------------------------------
def make_linkedin_fig02(panel_df: pd.DataFrame, out_dir: Path = OUT_DIR) -> list[Path]:
    _apply_linkedin_theme()

    # Panel A: Industry Segments
    us_ann = panel_df.groupby("year", as_index=False)[
        ["orsa_real_va", "orsa_conv_real_va", "orsa_supp_real_va"]
    ].sum()
    for col in ("orsa_real_va", "orsa_conv_real_va", "orsa_supp_real_va"):
        us_ann[f"{col}_idx"] = (us_ann[col] / float(us_ann.loc[us_ann["year"] == 2012, col].iloc[0])) * 100.0

    supp_25 = float(us_ann.loc[us_ann["year"] == 2025, "orsa_supp_real_va_idx"].iloc[0])
    tot_25 = float(us_ann.loc[us_ann["year"] == 2025, "orsa_real_va_idx"].iloc[0])
    conv_25 = float(us_ann.loc[us_ann["year"] == 2025, "orsa_conv_real_va_idx"].iloc[0])
    trough_2020 = float(us_ann.loc[us_ann["year"] == 2020, "orsa_supp_real_va_idx"].iloc[0])

    fig_a = plt.figure(figsize=FIG_SIZE)
    ax0 = fig_a.add_axes([0.125, 0.165, 0.525, 0.635])
    add_recession_band(ax0, 2019.6, 2021.4, label="")
    ax0.text(2020.5, 165.0, "COVID-19", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=FOOTER_GRAY)

    ax0.plot(us_ann["year"], us_ann["orsa_supp_real_va_idx"], color=TANGERINE, lw=2.8, ls="-", zorder=3)
    ax0.plot(us_ann["year"], us_ann["orsa_real_va_idx"], color=AGGIE_BLUE, lw=3.0, ls="-", zorder=4)
    ax0.plot(us_ann["year"], us_ann["orsa_conv_real_va_idx"], color=HUNTER_GREEN, lw=2.8, ls="--", zorder=4)

    def _end_label(ax, y_end, y_lbl, main_txt, sub_txt, lcol, tcol):
        ax.scatter([2025.0], [y_end], s=36, color=lcol, edgecolor=WHITE, linewidth=0.9, zorder=6, clip_on=False)
        ax.plot([2025.15, 2025.55, 2025.85], [y_end, y_lbl, y_lbl], color=lcol, lw=1.1, alpha=0.88, clip_on=False, zorder=5)
        if sub_txt:
            ax.text(2026.0, y_lbl + 1.4, main_txt, ha="left", va="bottom", fontsize=9.3, fontweight="bold", color=tcol, clip_on=False, linespacing=1.12)
            ax.text(2026.0, y_lbl - 1.2, sub_txt, ha="left", va="top", fontsize=7.9, color=FOOTER_GRAY, clip_on=False, linespacing=1.12)
        else:
            ax.text(2026.0, y_lbl, main_txt, ha="left", va="center", fontsize=9.3, fontweight="bold", color=tcol, clip_on=False)

    _end_label(ax0, supp_25, 158.0, f"Travel & Tourism\n(+{supp_25 - 100:.0f}%)", "Trips & lodging", TANGERINE, TANGERINE_TEXT)
    _end_label(ax0, tot_25, 130.0, f"Total Outdoor\n(+{tot_25 - 100:.0f}%)", "All 50 states", AGGIE_BLUE, AGGIE_BLUE)
    _end_label(ax0, conv_25, 102.0, f"Core Gear &\nActivities (+{conv_25 - 100:.0f}%)", "Boating, RV, snow", HUNTER_GREEN, HUNTER_GREEN)

    ax0.annotate(
        "2020 pandemic split:\nCore +7.4%\nTravel −39.6%",
        xy=(2019.95, trough_2020 + 0.5),
        xytext=(2012.2, 77.0),
        fontsize=8.6,
        fontweight="bold",
        linespacing=1.22,
        color=INK,
        bbox={"facecolor": WHITE, "edgecolor": RULE_GRAY, "pad": 3.0, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.95},
        zorder=6,
    )

    ax0.set_ylim(70, 174)
    ax0.set_xlim(2011.8, 2025.2)
    ax0.set_xticks([2012, 2016, 2020, 2025])
    ax0.set_xticklabels(["2012", "2016", "2020", "2025"])
    ax0.set_yticks([80, 100, 120, 140, 160])
    format_economist_axes(ax0, kind="line", y_axis="left")
    ax0.tick_params(labelsize=9.4)
    ax0.set_ylabel("Real output index (2012 = 100)", fontsize=9.5, fontweight="bold", color=FOOTER_GRAY, labelpad=6)

    _draw_linkedin_chrome(
        fig_a,
        headline="Core recreation grew through 2020\neven as travel and tourism plunged",
        subtitle="U.S. inflation-adjusted outdoor output (2012 = 100), 2012–2025",
        source_line="Source: BEA ORSA data (50 states, 2012–2025)",
        note_line="Total inflation-adjusted U.S. outdoor output expanded 42% ($379.7B to $538.2B).",
        subtitle_y=0.855,
    )
    pa = _save_linkedin_png(fig_a, "02a_fig02_core_vs_tourism_trajectories.png", out_dir=out_dir)

    # Panel B: Regional Trajectories
    reg_ann = panel_df.groupby(["bea_region", "year"], as_index=False)["orsa_real_va"].sum()
    base_reg = reg_ann[reg_ann["year"] == 2012].set_index("bea_region")["orsa_real_va"]
    reg_ann["idx"] = (reg_ann["orsa_real_va"] / reg_ann["bea_region"].map(base_reg)) * 100.0

    focus_regions = [
        ("Rocky Mountain", "Rocky Mountain", AGGIE_BLUE, AGGIE_BLUE, "-", 3.0, 163.5),
        ("Southeast", "Southeast", SKY_BLUE, SKY_TEXT, "-", 2.6, 146.5),
        ("Far West", "Far West", HUNTER_GREEN, HUNTER_GREEN, "--", 2.5, 130.5),
        ("Great Lakes", "Great Lakes", TANGERINE, TANGERINE_TEXT, "-.", 2.4, 114.5),
        ("Mideast", "Mid-Atlantic", COLORS["gray"], "#55616D", ":", 2.4, 98.5),
    ]

    fig_b = plt.figure(figsize=FIG_SIZE)
    ax1 = fig_b.add_axes([0.125, 0.165, 0.515, 0.635])
    add_recession_band(ax1, 2019.6, 2021.4, label="")
    ax1.text(2020.5, 165.0, "COVID-19", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=FOOTER_GRAY)

    for rkey, rdisp, lcol, tcol, ls, lw, ly in focus_regions:
        sub = reg_ann[reg_ann["bea_region"] == rkey]
        ax1.plot(sub["year"], sub["idx"], color=lcol, linestyle=ls, linewidth=lw, zorder=4 if rkey == "Rocky Mountain" else 3)
        end_val = float(sub.loc[sub["year"] == 2025, "idx"].iloc[0])
        _end_label(ax1, end_val, ly, f"{rdisp}\n(+{end_val - 100:.0f}%)", None, lcol, tcol)

    rm_22 = float(reg_ann[(reg_ann["bea_region"] == "Rocky Mountain") & (reg_ann["year"] == 2022)]["idx"].iloc[0])
    rm_25 = float(reg_ann[(reg_ann["bea_region"] == "Rocky Mountain") & (reg_ann["year"] == 2025)]["idx"].iloc[0])
    ax1.annotate(
        f"Rocky Mountain surge:\n+{rm_25 - 100:.0f}% since 2012",
        xy=(2022.0, rm_22 + 0.8),
        xytext=(2012.2, 148.0),
        fontsize=8.8,
        fontweight="bold",
        linespacing=1.22,
        color=AGGIE_BLUE,
        bbox={"facecolor": WHITE, "edgecolor": "#C8D4E0", "pad": 3.0, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": AGGIE_BLUE, "lw": 0.95},
        zorder=6,
    )

    ax1.set_ylim(74, 174)
    ax1.set_xlim(2011.8, 2025.2)
    ax1.set_xticks([2012, 2016, 2020, 2025])
    ax1.set_xticklabels(["2012", "2016", "2020", "2025"])
    ax1.set_yticks([80, 100, 120, 140, 160])
    format_economist_axes(ax1, kind="line", y_axis="left")
    ax1.tick_params(labelsize=9.4)
    ax1.set_ylabel("Real output index (2012 = 100)", fontsize=9.5, fontweight="bold", color=FOOTER_GRAY, labelpad=6)

    _draw_linkedin_chrome(
        fig_b,
        headline="The Rocky Mountain West pulled far\nahead of every other U.S. region",
        subtitle="Regional inflation-adjusted outdoor output (2012 = 100), 2012–2025",
        source_line="Source: BEA ORSA data across 8 U.S. regions (2012–2025)",
        note_line="Rocky Mountain (+64%) and Southeast (+46%) outpaced Mid-Atlantic (+29%) growth.",
        subtitle_y=0.855,
    )
    pb = _save_linkedin_png(fig_b, "02b_fig02_regional_growth_trajectories.png", out_dir=out_dir)
    return [pa, pb]


# ---------------------------------------------------------------------------
# 3. Figure 3A & 3B: Four Factor Groups Explained & Stacked Bar Associations
# ---------------------------------------------------------------------------
def make_linkedin_fig03(out_dir: Path = OUT_DIR) -> list[Path]:
    _apply_linkedin_theme()

    # Panel A: 4 clean full-width stacked factor cards (ideal for square mobile!)
    fig_a = plt.figure(figsize=FIG_SIZE)
    ax = fig_a.add_axes([0.045, 0.115, 0.910, 0.705])
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.set_axis_off()

    cards = [
        (
            "Economic & Infrastructure",
            "9 indicators",
            "Broader state GDP growth, unemployment, commercial air travel,\nhighway traffic, personal income, housing rents & cost of living",
            AGGIE_BLUE, "#F1F5F9", "#C5D2DF",
        ),
        (
            "Nature, Climate & Public Lands",
            "15 indicators",
            "Protected public lands, National Parks & Forests, water & coasts,\nseasonal temperatures, summer heat, drought & wildfire smoke",
            HUNTER_GREEN, "#F1F7F4", "#C1D8CC",
        ),
        (
            "People, Lifestyle & Migration",
            "11 indicators",
            "Population size & growth, domestic migration, remote-work share,\nbroadband access, physically active residents, age & education",
            SKY_BLUE, "#F1F8FC", "#BFDCEF",
        ),
        (
            "Public Policy & Funding",
            "8 indicators",
            "State & local parks budgets, natural resource spending, State\nOffices of Outdoor Recreation, federal grants, taxes & zoning",
            TANGERINE, "#FEF6EE", "#F2CFA9",
        ),
    ]

    card_h = 21.8
    gap = 4.2
    for i, (name, badge, desc, accent, bg, border) in enumerate(cards):
        cy = 100.0 - (i + 1) * card_h - i * gap
        ax.add_patch(
            FancyBboxPatch(
                (0.5, cy), 99.0, card_h,
                boxstyle="round,pad=0.0,rounding_size=1.8",
                facecolor=bg, edgecolor=border, linewidth=1.05, zorder=2,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (0.5, cy + 0.3), 2.8, card_h - 0.6,
                boxstyle="round,pad=0.0,rounding_size=0.8",
                facecolor=accent, edgecolor="none", zorder=3,
            )
        )
        ax.text(
            5.4, cy + card_h - 3.0, name,
            ha="left", va="top", fontsize=11.0, fontweight="bold", color=INK, zorder=4,
        )
        ax.text(
            96.5, cy + card_h - 3.4, badge,
            ha="right", va="top", fontsize=8.8, fontweight="bold", color=FOOTER_GRAY, zorder=4,
        )
        ax.text(
            5.4, cy + card_h - 10.6, desc,
            ha="left", va="top", fontsize=9.0, linespacing=1.28, color="#2A3642", zorder=4,
        )

    _draw_linkedin_chrome(
        fig_a,
        headline="Four major factor groups shape state\noutdoor recreation economies",
        subtitle="43 state-level indicators analyzed across all 50 states, 2012–2025",
        source_line="Source: BEA (ORSA), U.S. Census, BLS, USGS, NOAA, EPA & FAA",
        subtitle_y=0.855,
    )
    pa = _save_linkedin_png(fig_a, "03a_fig03_four_factor_groups_explained.png", out_dir=out_dir)

    # Panel B: Stacked Horizontal Bar Chart
    dom_df = pd.read_csv(PATHS.outputs_tables / "shap_domain_importance.csv")
    piv = dom_df.pivot(index="spec_key", columns="domain", values="domain_pct_share").fillna(0.0)
    spec_order = list(
        reversed(
            [
                ("orsa_supp_real_va_yoy_pct", "Travel & Tourism\n(Annual Growth)"),
                ("orsa_real_va_yoy_pct", "Total Outdoor\n(All Years)"),
                ("orsa_real_va_yoy_pct_nocovid", "Typical-Year\n(Excl. Pandemic)"),
                ("orsa_conv_real_va_yoy_pct", "Core Gear &\nActivities Growth"),
                ("orsa_real_va_pc", "Output per\nResident (Real $)"),
                ("orsa_gdp_share_pct", "Share of State\nGDP (Reliance)"),
            ]
        )
    )
    dom_order = ["economic", "environmental", "social", "political"]

    fig_b = plt.figure(figsize=FIG_SIZE)
    ax_b = fig_b.add_axes([0.285, 0.202, 0.670, 0.525])

    y_pos = np.array([0.0, 1.0, 2.65, 3.65, 4.65, 5.65], dtype=float)
    bar_h = 0.66
    left_acc = np.zeros(len(spec_order))
    handles = []

    for dom in dom_order:
        vals = np.array([piv.loc[sk, dom] for sk, _ in spec_order], dtype=float)
        color = DOMAIN_COLORS[dom]
        ax_b.barh(y_pos, vals, left=left_acc, height=bar_h, color=color, edgecolor=WHITE, linewidth=0.9, zorder=3)
        handles.append(Patch(facecolor=color, label=MOBILE_DOMAIN_LABELS[dom]))
        txt_col = WHITE if dom in ("economic", "environmental") else INK
        for i, v in enumerate(vals):
            if v >= 2.5:
                ax_b.text(
                    left_acc[i] + v / 2.0, y_pos[i], f"{v:.0f}%",
                    ha="center", va="center",
                    fontsize=9.1 if v >= 8.0 else (7.9 if v >= 4.5 else 7.2),
                    fontweight="bold", color=txt_col, zorder=4,
                )
        left_acc += vals

    # Match the two headline highlights in fig03_domain_drivers_twopanel.
    # Use exact shares for the box boundaries; round only the displayed labels.
    row_y = {sk: float(y) for (sk, _), y in zip(spec_order, y_pos, strict=False)}

    def _draw_dashed_red_box(x0: float, x1: float, spec_key: str) -> None:
        y_center = row_y[spec_key]
        pad_y = 0.082
        y0 = y_center - bar_h / 2.0 - pad_y
        y1 = y_center + bar_h / 2.0 + pad_y
        xs = [x0, x1, x1, x0, x0]
        ys = [y0, y0, y1, y1, y0]
        # White backing keeps every dashed edge visible over the bars and axis.
        ax_b.plot(xs, ys, color=WHITE, linewidth=2.6, linestyle="-", zorder=6, clip_on=False)
        ax_b.plot(
            xs, ys, color="#D61F2C", linewidth=1.55,
            linestyle=(0, (3.5, 2.0)), dash_capstyle="butt",
            zorder=7, clip_on=False,
        )

    econ_total_share = float(piv.loc["orsa_real_va_yoy_pct", "economic"])
    _draw_dashed_red_box(0.25, econ_total_share, "orsa_real_va_yoy_pct")

    gdp_econ_share = float(piv.loc["orsa_gdp_share_pct", "economic"])
    gdp_nature_people_share = float(
        piv.loc["orsa_gdp_share_pct", "environmental"] + piv.loc["orsa_gdp_share_pct", "social"]
    )
    _draw_dashed_red_box(
        gdp_econ_share, gdp_econ_share + gdp_nature_people_share, "orsa_gdp_share_pct"
    )

    ax_b.axhline(1.825, color="#9FB0C0", lw=1.0, ls="--", zorder=2)
    ax_b.text(99.0, 1.94, "ANNUAL GROWTH SWINGS", ha="right", va="bottom", fontsize=7.4, fontweight="bold", color=FOOTER_GRAY)
    ax_b.text(99.0, 1.70, "LONG-TERM SCALE", ha="right", va="top", fontsize=7.4, fontweight="bold", color=AGGIE_BLUE)

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl in spec_order], fontsize=8.7, linespacing=1.10, color=INK)
    ax_b.set_ylim(-0.55, 6.22)
    ax_b.set_xlim(0, 100)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    format_economist_axes(ax_b, kind="barh", grid=True)
    ax_b.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.9)
    ax_b.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
    ax_b.set_axisbelow(True)
    ax_b.set_xlabel("Share of explanatory influence (%)", fontsize=9.0, fontweight="bold", color=FOOTER_GRAY, labelpad=4)

    fig_b.legend(
        handles,
        [MOBILE_DOMAIN_LABELS[d] for d in dom_order],
        loc="upper left",
        bbox_to_anchor=(0.042, 0.818),
        ncol=2,
        frameon=False,
        fontsize=8.3,
        handlelength=1.15,
        handletextpad=0.45,
        columnspacing=1.1,
        borderaxespad=0.0,
    )

    _draw_linkedin_chrome(
        fig_b,
        headline="Economics drives annual swings;\nnature & lifestyle build GDP reliance",
        subtitle="Factor-group share of influence (%), 50 U.S. states, 2013–2025",
        source_line="Source: BEA (ORSA), Census, BLS, USGS & NOAA",
        note_line=(
            f"Red outlines: growth is {econ_total_share:.0f}% economic; "
            f"GDP reliance is {gdp_nature_people_share:.0f}% nature & people."
        ),
        subtitle_y=0.855,
    )
    pb = _save_linkedin_png(fig_b, "03b_fig03_factor_shares_growth_vs_gdp.png", out_dir=out_dir)
    return [pa, pb]


# ---------------------------------------------------------------------------
# 4. Figure 4A & 4B: Top 10 Drivers (Growth vs. Long-Term GDP Share)
# ---------------------------------------------------------------------------
def make_linkedin_fig04(out_dir: Path = OUT_DIR) -> list[Path]:
    _apply_linkedin_theme()
    glob_df = pd.read_csv(PATHS.outputs_tables / "shap_global_importance.csv")
    dom_keys = ("economic", "environmental", "social", "political")
    handles = [Patch(facecolor=DOMAIN_COLORS[d], label=MOBILE_DOMAIN_LABELS[d]) for d in dom_keys]

    def _render_top10(
        *,
        spec_key: str,
        filename: str,
        headline: str,
        subtitle: str,
        note_line: str,
        xmax: float,
        xticks: list[int],
    ) -> Path:
        sub = glob_df[glob_df["spec_key"] == spec_key].head(10).iloc[::-1].reset_index(drop=True)
        fig = plt.figure(figsize=FIG_SIZE)
        ax = fig.add_axes([0.435, 0.200, 0.515, 0.530])

        y = np.arange(len(sub))
        bar_colors = [DOMAIN_COLORS[d] for d in sub["domain"]]
        ax.barh(y, sub["pct_share"], height=0.68, color=bar_colors, edgecolor="none", zorder=3)

        plain_lbls = [PLAIN_ENGLISH_LABELS.get(f, lbl) for f, lbl in zip(sub["feature"], sub["feature_label"], strict=False)]
        ax.set_yticks(y)
        ax.set_xlim(0, xmax)
        ax.set_xticks(xticks)
        format_economist_axes(ax, kind="barh", grid=True)
        ax.set_yticklabels(plain_lbls, fontsize=8.65, color=INK)
        ax.set_xticklabels([f"{t}%" for t in xticks], fontsize=9.0)
        ax.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
        ax.set_axisbelow(True)
        ax.set_xlabel("Share of explanatory influence (%)", fontsize=9.1, fontweight="bold", color=FOOTER_GRAY, labelpad=5)

        for i, r in sub.iterrows():
            sign = "+" if r["spearman_direction"] > 0.08 else ("−" if r["spearman_direction"] < -0.08 else "±")
            ax.annotate(
                f"{r['pct_share']:.1f}% ({sign})",
                (r["pct_share"], i),
                xytext=(4.5, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=8.6,
                fontweight="bold",
                color=INK,
                zorder=4,
            )

        fig.legend(
            handles,
            [MOBILE_DOMAIN_LABELS[d] for d in dom_keys],
            loc="upper left",
            bbox_to_anchor=(0.042, 0.818),
            ncol=2,
            frameon=False,
            fontsize=8.2,
            handlelength=1.15,
            handletextpad=0.45,
            columnspacing=1.05,
            borderaxespad=0.0,
        )
        _draw_linkedin_chrome(
            fig,
            headline=headline,
            subtitle=subtitle,
            source_line="Source: BEA, Census, BLS, FAA, USGS, EPA & NOAA",
            note_line=note_line,
            subtitle_y=0.855,
        )
        return _save_linkedin_png(fig, filename, out_dir=out_dir)

    pa = _render_top10(
        spec_key="orsa_real_va_yoy_pct_nocovid",
        filename="04a_fig04_top10_annual_growth_drivers.png",
        headline="Job markets and air travel lead\ntypical-year outdoor growth",
        subtitle="Top 10 state factors by influence (%) on annual growth, excl. 2020–21",
        note_line="Signs show direction: (+) higher values lift growth; (−) reduce growth; (±) curved.",
        xmax=26.5,
        xticks=[0, 5, 10, 15, 20],
    )
    pb = _render_top10(
        spec_key="orsa_gdp_share_pct",
        filename="04b_fig04_top10_longterm_gdp_drivers.png",
        headline="Public lands, lower density, and cooler\nsummers anchor outdoor GDP share",
        subtitle="Top 10 state factors by influence (%) on long-term outdoor GDP share",
        note_line="Signs show direction: (+) lifts outdoor GDP share; (−) lowers it; (±) moderate peak.",
        xmax=16.0,
        xticks=[0, 4, 8, 12],
    )
    return [pa, pb]


# ---------------------------------------------------------------------------
# 5. Figure 5A & 5B: Growth Anatomy (Fastest-Growing vs. Slower-Growing)
# ---------------------------------------------------------------------------
def make_linkedin_fig05(out_dir: Path = OUT_DIR) -> list[Path]:
    _apply_linkedin_theme()
    wf = pd.read_csv(PATHS.outputs / "modeling" / "shap" / "state_waterfalls_orsa_real_va_yoy_pct_nocovid.csv")
    wf_all = wf[wf["period"] == "all_years"].copy()

    handles = [
        Patch(facecolor=AGGIE_BLUE, label="Boosts growth above U.S. avg. (+)"),
        Patch(facecolor=TANGERINE, label="Pulls growth below U.S. avg. (−)"),
    ]

    def _render_anatomy(
        *,
        states: list[str],
        filename: str,
        headline: str,
        subtitle: str,
        note_line: str,
        xlim: tuple[float, float],
        xticks: list[float],
    ) -> Path:
        sub = (
            wf_all[wf_all["state_abbr"].isin(states)]
            .groupby(["feature", "feature_label", "domain"], as_index=False)["mean_shap"]
            .mean()
        )
        sub["abs_s"] = sub["mean_shap"].abs()
        top8 = sub.nlargest(8, "abs_s").sort_values("mean_shap", ascending=True).reset_index(drop=True)

        fig = plt.figure(figsize=FIG_SIZE)
        ax = fig.add_axes([0.435, 0.200, 0.515, 0.550])

        y = np.arange(len(top8))
        colors = [AGGIE_BLUE if v >= 0 else TANGERINE for v in top8["mean_shap"]]
        ax.barh(y, top8["mean_shap"], height=0.64, color=colors, edgecolor="none", zorder=3)

        plain_lbls = [PLAIN_ENGLISH_LABELS.get(f, lbl) for f, lbl in zip(top8["feature"], top8["feature_label"], strict=False)]
        ax.set_yticks(y)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        format_economist_axes(ax, kind="barh", grid=True)
        ax.set_yticklabels(plain_lbls, fontsize=8.85, color=INK)
        ax.set_xticklabels(
            [("0.0" if abs(t) < 1e-9 else (f"+{t:.1f}" if t > 0 else f"−{abs(t):.1f}")) for t in xticks],
            fontsize=8.9,
        )
        ax.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
        ax.set_axisbelow(True)
        ax.axvline(0.0, color=INK, linewidth=1.2, zorder=4)
        ax.set_xlabel("Annual growth effect vs. U.S. avg. (pct pts/yr)", fontsize=8.9, fontweight="bold", color=FOOTER_GRAY, labelpad=5)

        for i, r in top8.iterrows():
            v = float(r["mean_shap"])
            off = 4.5 if v >= 0 else -4.5
            ha = "left" if v >= 0 else "right"
            lbl = f"+{v:.2f}" if v >= 0 else f"−{abs(v):.2f}"
            ax.annotate(
                lbl, (v, i), xytext=(off, 0), textcoords="offset points",
                va="center", ha=ha, fontsize=8.9, fontweight="bold", color=INK, zorder=5,
            )

        fig.legend(
            handles,
            ["Boosts growth (+)", "Pulls growth down (−)"],
            loc="upper left",
            bbox_to_anchor=(0.042, 0.815),
            ncol=2,
            frameon=False,
            fontsize=8.8,
            handlelength=1.2,
            handletextpad=0.45,
            columnspacing=1.2,
            borderaxespad=0.0,
        )
        _draw_linkedin_chrome(
            fig,
            headline=headline,
            subtitle=subtitle,
            source_line="Source: BEA, Census, BLS, CDC, FAA & USGS",
            note_line=note_line,
            subtitle_y=0.855,
        )
        return _save_linkedin_png(fig, filename, out_dir=out_dir)

    pa = _render_anatomy(
        states=["ID", "TN", "UT"],
        filename="05a_fig05_fastest_growing_states_anatomy.png",
        headline="Fastest-growing states stack booming\neconomies, low taxes, and active lifestyles",
        subtitle="Top 8 growth drivers vs. U.S. avg. (pct pts/yr): ID, TN, UT average",
        note_line="Average annual real growth: Idaho (+4.9%), Tennessee (+4.5%), Utah (+4.2%).",
        xlim=(-0.32, 0.60),
        xticks=[-0.2, 0.0, 0.2, 0.4],
    )
    pb = _render_anatomy(
        states=["LA", "WV", "WY"],
        filename="05b_fig05_slower_growing_states_anatomy.png",
        headline="Slower-growing states face compounding\neconomic, health, and funding drags",
        subtitle="Top 8 growth drivers vs. U.S. avg. (pct pts/yr): LA, WV, WY average",
        note_line="Average annual real growth: Louisiana (−0.4%), West Virginia (+1.3%), Wyoming (+1.6%).",
        xlim=(-0.40, 0.15),
        xticks=[-0.3, -0.2, -0.1, 0.0, 0.1],
    )
    return [pa, pb]


# ---------------------------------------------------------------------------
# 6. Figure 6A–6D: Four Standalone Nonlinear Tipping Point Cards
# ---------------------------------------------------------------------------
def make_linkedin_fig06(out_dir: Path = OUT_DIR) -> list[Path]:
    _apply_linkedin_theme()
    s_nc = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_real_va_yoy_pct_nocovid.parquet")
    s_conv = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_conv_real_va_yoy_pct.parquet")
    s_gdp = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_gdp_share_pct.parquet")

    def _render_threshold(
        *,
        filename: str,
        headline: str,
        subtitle: str,
        x: np.ndarray,
        y_eff: np.ndarray,
        xlabel: str,
        ylabel: str,
        dot_color: str,
        trend_color: str,
        threshold_x: float,
        callout_text: str,
        callout_xy: tuple[float, float],
        callout_xytext: tuple[float, float],
        source_line: str,
        extra_box: tuple[float, float, str] | None = None,
    ) -> Path:
        fig = plt.figure(figsize=FIG_SIZE)
        ax = fig.add_axes([0.145, 0.205, 0.805, 0.595])

        ax.axhline(0.0, color=COLORS["gray"], linewidth=1.1, linestyle="--", zorder=1)
        ax.axvline(threshold_x, color=FOOTER_GRAY, linewidth=1.1, linestyle=":", zorder=1)
        ax.scatter(
            x, y_eff, s=28, color=dot_color, alpha=0.55,
            edgecolor=WHITE, linewidth=0.45, zorder=2,
        )
        tmp = pd.DataFrame({"x": x, "y": y_eff}).dropna()
        tmp["bin"] = pd.qcut(tmp["x"], q=10, duplicates="drop")
        binned = tmp.groupby("bin", observed=True).agg(xm=("x", "mean"), ym=("y", "mean")).sort_values("xm")
        ax.plot(binned["xm"], binned["ym"], color=trend_color, linewidth=2.8, zorder=3)

        format_economist_axes(ax, kind="scatter", grid=True)
        y_lo, y_hi = ax.get_ylim()
        yr = y_hi - y_lo
        ax.set_ylim(y_lo - 0.08 * yr, y_hi + 0.18 * yr)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(
                lambda v, _: "0" if abs(v) < 1e-9 else (f"−{abs(v):g}" if v < 0 else f"{v:g}")
            )
        )
        ax.tick_params(labelsize=9.2)
        ax.set_xlabel(xlabel, fontsize=9.2, fontweight="bold", color=INK, labelpad=4.5)
        ax.set_ylabel(ylabel, fontsize=9.2, fontweight="bold", color=FOOTER_GRAY, labelpad=6)

        ax.annotate(
            callout_text,
            xy=callout_xy,
            xytext=callout_xytext,
            fontsize=9.1,
            fontweight="bold",
            linespacing=1.22,
            color=INK,
            bbox={"facecolor": WHITE, "edgecolor": AGGIE_BLUE, "alpha": 0.96, "pad": 3.2, "lw": 0.85},
            arrowprops={"arrowstyle": "->", "color": AGGIE_BLUE, "lw": 1.05},
            zorder=5,
        )

        if extra_box is not None:
            bx, by, btxt = extra_box
            ax.text(
                bx, by, btxt,
                transform=ax.transAxes,
                ha="right", va="top", multialignment="left",
                fontsize=8.0, linespacing=1.25, color="#24303C",
                bbox={
                    "boxstyle": "round,pad=0.42,rounding_size=0.25",
                    "facecolor": LIGHT_BG, "edgecolor": "#C5D2DF",
                    "linewidth": 0.8, "alpha": 0.97,
                },
                zorder=6,
            )

        _draw_linkedin_chrome(
            fig,
            headline=headline,
            subtitle=subtitle,
            source_line=source_line,
            note_line="Dots = state-years (2013–2025); solid curve = average effect vs. dashed national baseline.",
            subtitle_y=0.855,
        )
        return _save_linkedin_png(fig, filename, out_dir=out_dir)

    p1 = _render_threshold(
        filename="06a_fig06_tipping_point_remote_work.png",
        headline="Remote work unlocks faster outdoor\ngrowth once adoption tops 6–8%",
        subtitle="Estimated effect on annual outdoor growth (pct pts vs. baseline)",
        x=s_nc["val__wfh_share_pct_lag1"].to_numpy(),
        y_eff=s_nc["shap__wfh_share_pct_lag1"].to_numpy(),
        xlabel="Share of workers working remotely (%)",
        ylabel="Effect on annual growth (pct pts)",
        dot_color=SKY_BLUE,
        trend_color=AGGIE_BLUE,
        threshold_x=6.5,
        callout_text="Growth jumps above\n6–8% remote work",
        callout_xy=(6.5, 0.04),
        callout_xytext=(12.2, -0.17),
        source_line="Source: BEA ORSA & U.S. Census ACS",
    )
    p2 = _render_threshold(
        filename="06b_fig06_tipping_point_housing_rents.png",
        headline="High housing rents drag core outdoor\nrecreation once costs pass index 120",
        subtitle="Estimated effect on core recreation growth (pct pts vs. baseline)",
        x=s_conv["val__rpp_housing_lag1"].to_numpy(),
        y_eff=s_conv["shap__rpp_housing_lag1"].to_numpy(),
        xlabel="State housing rent cost index (U.S. avg. = 100)",
        ylabel="Effect on core growth (pct pts)",
        dot_color=TANGERINE,
        trend_color=AGGIE_BLUE,
        threshold_x=120.0,
        callout_text="Affordability drag sharpens\nabove rent index 120",
        callout_xy=(124.5, -0.115),
        callout_xytext=(58.0, -0.39),
        source_line="Source: BEA ORSA & Regional Price Parities",
    )
    p3 = _render_threshold(
        filename="06c_fig06_tipping_point_summer_heat.png",
        headline="Extreme summer heat caps outdoor\nGDP reliance above 1,000 heat units",
        subtitle="Estimated effect on outdoor share of state GDP (pct pts vs. baseline)",
        x=s_gdp["val__cdd_annual"].to_numpy(),
        y_eff=s_gdp["shap__cdd_annual"].to_numpy(),
        xlabel="Annual summer heat exposure (cooling degree days)",
        ylabel="Effect on GDP share (pct pts)",
        dot_color=WATERMELON,
        trend_color=AGGIE_BLUE,
        threshold_x=1000.0,
        callout_text="Advantage disappears\nabove ~1,000 heat units",
        callout_xy=(1000.0, -0.05),
        callout_xytext=(1650.0, 0.05),
        source_line="Source: BEA ORSA & NOAA NCEI Climate Data",
        extra_box=(
            0.985,
            0.975,
            "WHAT IS A HEAT UNIT?\nCooling Degree Days: daily\ndegrees above 65°F, summed\nyearly (85°F day = 20 units).",
        ),
    )
    p4 = _render_threshold(
        filename="06d_fig06_tipping_point_federal_lands.png",
        headline="National parks and forests trigger a\nstep-change lift by 8–10% land share",
        subtitle="Estimated effect on outdoor share of state GDP (pct pts vs. baseline)",
        x=s_gdp["val__nps_usfs_land_share_pct"].to_numpy(),
        y_eff=s_gdp["shap__nps_usfs_land_share_pct"].to_numpy(),
        xlabel="National Park & Forest land (% of state area)",
        ylabel="Effect on GDP share (pct pts)",
        dot_color=COLORS["sage_green"],
        trend_color=HUNTER_GREEN,
        threshold_x=9.0,
        callout_text="Step-change lift by\n8–10% land share",
        callout_xy=(9.5, 0.21),
        callout_xytext=(17.5, -0.24),
        source_line="Source: BEA ORSA & USGS PAD-US",
    )
    return [p1, p2, p3, p4]


# ---------------------------------------------------------------------------
# 7. Figure 7: Parks Funding vs. Wildfire Smoke Impact
# ---------------------------------------------------------------------------
def make_linkedin_fig07(out_dir: Path = OUT_DIR) -> Path:
    _apply_linkedin_theme()
    comp = pd.read_csv(PATHS.outputs_tables / "twfe_vs_dml_comparison.csv")
    sub = comp[comp["spec_key"] == "log_orsa_real_va_pc"].set_index("treatment")

    v_parks = float(sub.loc["parks_rec_exp_real_pc_lag1", "dml_ate"]) * 100.0
    v_oor = float(sub.loc["has_state_oor", "dml_ate"]) * 100.0
    v_fire = float(sub.loc["log1p_wildfire_acres_burned_per_1000sqmi", "dml_ate"]) * 100.0
    v_smoke = float(sub.loc["poor_air_quality_days", "dml_ate"]) * 100.0

    def _fmt(val: float) -> str:
        return f"+{val:.1f}%" if val >= 0 else f"−{abs(val):.1f}%"

    rows = [
        (
            "Wildfire Smoke &\nUnhealthy Air\n(+10 poor-air days/yr)",
            v_smoke,
            WATERMELON,
            CRIMSON,
            _fmt(v_smoke),
            "Trims outdoor GDP\nshare by 0.54 pct pts",
        ),
        (
            "Major Wildfire\nBurn Season\n(High burned acreage)",
            v_fire,
            COLORS["sand"],
            TANGERINE_TEXT,
            _fmt(v_fire),
            "Modest direct drag once\nsmoke is separated",
        ),
        (
            "Dedicated State\nOutdoor Office\n(Formal State OOR)",
            v_oor,
            SKY_BLUE,
            SKY_TEXT,
            _fmt(v_oor),
            "Early signal (most\nlaunched 2019–2024)",
        ),
        (
            "State & Local\nParks Funding\n(+$50/resident/yr)",
            v_parks,
            HUNTER_GREEN,
            HUNTER_GREEN,
            _fmt(v_parks),
            "~+$57/resident output\n(~1.15× annual return)",
        ),
    ]

    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_axes([0.335, 0.200, 0.615, 0.525])

    y = np.arange(len(rows))
    for i, (_lbl, val, bar_col, txt_col, val_txt, note_txt) in enumerate(rows):
        ax.barh(i, val, height=0.56, color=bar_col, edgecolor="none", zorder=3)
        if val >= 0:
            ax.annotate(
                val_txt, (val, i), xytext=(5, 7), textcoords="offset points",
                va="center", ha="left", fontsize=11.0, fontweight="bold", color=txt_col, zorder=5,
            )
            ax.annotate(
                note_txt, (val, i), xytext=(5, -8.5), textcoords="offset points",
                va="center", ha="left", fontsize=7.9, color=FOOTER_GRAY, linespacing=1.12, zorder=5,
            )
        else:
            # Put big negative percentage right next to bar, note neatly to right of zero line
            ax.annotate(
                val_txt, (val, i), xytext=(-5, 0), textcoords="offset points",
                va="center", ha="right", fontsize=11.0, fontweight="bold", color=txt_col, zorder=5,
            )
            ax.annotate(
                note_txt, (0.0, i), xytext=(6, 0), textcoords="offset points",
                va="center", ha="left", fontsize=8.0, color=FOOTER_GRAY, linespacing=1.14, zorder=5,
            )

    ax.set_yticks(y)
    ax.set_xlim(-21.5, 19.5)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    format_economist_axes(ax, kind="barh", grid=True)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.6, linespacing=1.12, color=INK)
    ax.set_xticklabels(["−15%", "−10%", "−5%", "0%", "+5%", "+10%", "+15%"], fontsize=8.7)
    ax.xaxis.grid(True, linestyle="-", linewidth=0.55, color=COLORS["grid"])
    ax.set_axisbelow(True)
    ax.axvline(0.0, color=INK, linewidth=1.25, zorder=4)
    ax.set_xlabel("Change in real outdoor output per resident (%)", fontsize=9.0, fontweight="bold", color=FOOTER_GRAY, labelpad=5)

    handles = [
        Patch(facecolor=HUNTER_GREEN, label="Established gain"),
        Patch(facecolor=SKY_BLUE, label="Emerging effect"),
        Patch(facecolor=WATERMELON, label="Established loss"),
    ]
    fig.legend(
        handles,
        ["Established gain", "Emerging effect", "Established loss"],
        loc="upper left",
        bbox_to_anchor=(0.042, 0.808),
        ncol=3,
        frameon=False,
        fontsize=8.35,
        handlelength=1.1,
        handletextpad=0.38,
        columnspacing=0.95,
        borderaxespad=0.0,
    )
    _draw_linkedin_chrome(
        fig,
        headline="Park and infrastructure funding boosts state\noutdoor recreation-related economic output",
        subtitle="Estimated % change in real outdoor output per resident, 50 states, 2013–2025",
        source_line="Source: BEA ORSA, Census, EPA & NIFC",
        note_line="Estimates isolate each lever from income, population, public lands, climate & national trends.",
        subtitle_y=0.855,
    )
    return _save_linkedin_png(fig, "07_fig07_parks_funding_vs_wildfire_smoke.png", out_dir=out_dir)


# ---------------------------------------------------------------------------
# 8. Figure 8: 50-State Strategic Policy Archetypes Quadrant
# ---------------------------------------------------------------------------
def make_linkedin_fig08(panel_df: pd.DataFrame, out_dir: Path = OUT_DIR) -> Path:
    _apply_linkedin_theme()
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
            return "Western Gateways"
        if (
            row["state_abbr"] == "WV"
            or row["conv_share"] >= 37.5
            or row["bea_region"] in ("Great Lakes", "Mideast", "New England")
        ):
            return "Legacy & Mfg. States"
        return "Emerging Sunbelt & Coastal"

    st["archetype"] = st.apply(_archetype, axis=1)
    arch_order = ("Western Gateways", "Emerging Sunbelt & Coastal", "Legacy & Mfg. States")
    arch_colors = {
        "Western Gateways": HUNTER_GREEN,
        "Emerging Sunbelt & Coastal": SKY_BLUE,
        "Legacy & Mfg. States": TANGERINE,
    }
    arch_markers = {
        "Western Gateways": "o",
        "Emerging Sunbelt & Coastal": "s",
        "Legacy & Mfg. States": "^",
    }

    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_axes([0.135, 0.202, 0.820, 0.535])

    med_x = float(st["gdp_share_2025"].median())
    med_y = float(st["cagr_pct"].median())
    ax.axvline(med_x, color=COLORS["gray"], lw=1.0, ls="--", zorder=1)
    ax.axhline(med_y, color=COLORS["gray"], lw=1.0, ls="--", zorder=1)

    for arch in arch_order:
        sub_a = st[st["archetype"] == arch]
        ax.scatter(
            sub_a["gdp_share_2025"],
            sub_a["cagr_pct"],
            s=46,
            marker=arch_markers[arch],
            color=arch_colors[arch],
            alpha=0.88,
            edgecolor=WHITE,
            linewidth=0.65,
            zorder=3,
        )

    # Crisp corner quadrant strategic badges (strictly inside each quadrant, zero overlap!)
    badge_bbox = {"facecolor": WHITE, "edgecolor": "none", "alpha": 0.92, "pad": 1.0}
    ax.text(
        6.30, 5.66, "HIGH RELIANCE · FAST GROWTH\nDefend housing & clean air",
        ha="right", va="top", fontsize=7.4, fontweight="bold", linespacing=1.15,
        color=HUNTER_GREEN, bbox=badge_bbox, zorder=2,
    )
    ax.text(
        1.28, 5.66, "EMERGING\nMARKETS\nLock in parks\n& access",
        ha="left", va="top", fontsize=7.2, fontweight="bold", linespacing=1.12,
        color=SKY_TEXT, bbox=badge_bbox, zorder=2,
    )
    ax.text(
        6.30, -0.70, "HIGH RELIANCE · SLOWER\nDiversify beyond peak season",
        ha="right", va="bottom", fontsize=7.4, fontweight="bold", linespacing=1.15,
        color=FOOTER_GRAY, bbox=badge_bbox, zorder=2,
    )
    ax.text(
        1.28, -0.70, "DIVERSIFIED &\nLEGACY STATES\nModernize gear\n& broadband",
        ha="left", va="bottom", fontsize=7.1, fontweight="bold", linespacing=1.12,
        color=TANGERINE_TEXT, bbox=badge_bbox, zorder=2,
    )

    label_specs: dict[str, tuple[float, float, str, str]] = {
        "ID": (6.0, 0.0, "left", "center"),
        "TN": (6.0, 0.0, "left", "center"),
        "UT": (5.5, 2.0, "left", "center"),
        "CO": (6.0, 1.0, "left", "center"),
        "IN": (-2.5, -5.5, "right", "top"),
        "AK": (-6.0, -1.0, "right", "center"),
        "HI": (-6.0, -2.0, "right", "center"),
        "MT": (-6.0, 0.0, "right", "center"),
        "VT": (6.0, -1.0, "left", "center"),
        "WY": (6.0, 0.0, "left", "center"),
        "FL": (6.0, 1.0, "left", "center"),
        "ME": (5.0, 3.0, "left", "bottom"),
        "OR": (6.0, -1.5, "left", "top"),
        "LA": (6.0, 0.0, "left", "center"),
        "WV": (6.0, -1.0, "left", "center"),
        "CT": (5.5, -2.0, "left", "top"),
    }
    halo = [pe.withStroke(linewidth=2.2, foreground=WHITE)]
    for _, r in st[st["state_abbr"].isin(label_specs.keys())].iterrows():
        dx, dy, ha_v, va_v = label_specs[r["state_abbr"]]
        ax.annotate(
            r["state_abbr"],
            (r["gdp_share_2025"], r["cagr_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_v, va=va_v,
            fontsize=8.3, fontweight="bold", color=INK,
            path_effects=halo, zorder=5,
        )

    ax.text(med_x + 0.07, 5.66, f"Median\n({med_x:.2f}%)", fontsize=7.3, color=FOOTER_GRAY, ha="left", va="top", linespacing=1.1, zorder=2)
    ax.text(6.30, med_y + 0.12, f"Median (+{med_y:.1f}%/yr)", fontsize=7.3, color=FOOTER_GRAY, ha="right", va="bottom", zorder=2)

    ax.set_xlim(1.25, 6.38)
    ax.set_ylim(-0.82, 5.82)
    ax.set_xticks([2, 3, 4, 5, 6])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    format_economist_axes(ax, kind="scatter", grid=True)
    ax.grid(True, linestyle="-", linewidth=0.5, color=COLORS["grid"])
    ax.tick_params(labelsize=9.0)
    ax.set_xlabel("Outdoor share of state GDP in 2025 (%)", fontsize=9.1, fontweight="bold", color=INK, labelpad=4.5)
    ax.set_ylabel("Avg. annual real growth (%/yr)", fontsize=9.2, fontweight="bold", color=INK, labelpad=5)

    arch_handles = [
        Line2D([0], [0], marker=arch_markers[a], color="none", markerfacecolor=arch_colors[a], markeredgecolor=WHITE, markersize=6.8, label=a)
        for a in arch_order
    ]
    fig.legend(
        arch_handles,
        list(arch_order),
        loc="upper left",
        bbox_to_anchor=(0.038, 0.808),
        ncol=3,
        frameon=False,
        fontsize=7.9,
        handlelength=1.0,
        handletextpad=0.28,
        columnspacing=0.65,
        borderaxespad=0.0,
    )
    _draw_linkedin_chrome(
        fig,
        headline="U.S. states fall into three distinct\noutdoor recreation policy playbooks",
        subtitle="2025 outdoor GDP share (%) vs. annual real growth (2012–2025), 50 states",
        source_line="Source: BEA ORSA, State GDP & USGS data",
        note_line=f"Dashed lines mark 50-state medians ({med_x:.2f}% GDP share; +{med_y:.1f}%/yr growth).",
        subtitle_y=0.855,
    )
    return _save_linkedin_png(fig, "08_fig08_state_policy_archetypes.png", out_dir=out_dir)


# ---------------------------------------------------------------------------
# 9. Table 1 (Square Mobile-Optimized Card Table)
# ---------------------------------------------------------------------------
def make_linkedin_table01(fonts: dict[str, FontProperties], out_dir: Path = OUT_DIR) -> Path:
    _apply_linkedin_theme()

    top5 = [
        ("Idaho (ID)", "Rocky Mountain", "$3.42B", "+4.93%", "3.24%", "34.2%", "No"),
        ("Tennessee (TN)", "Southeast", "$11.85B", "+4.51%", "2.64%", "26.9%", "Yes"),
        ("Utah (UT)", "Rocky Mountain", "$7.25B", "+4.23%", "2.96%", "35.7%", "Yes"),
        ("Alaska (AK)", "Far West", "$3.00B", "+4.16%", "5.31%", "12.0%", "No"),
        ("Colorado (CO)", "Rocky Mountain", "$14.16B", "+3.83%", "3.21%", "30.6%", "Yes"),
    ]
    bot5 = [
        ("Louisiana (LA)", "Southeast", "$7.66B", "−0.37%", "2.92%", "23.2%", "No"),
        ("West Virginia (WV)", "Southeast", "$1.77B", "+1.25%", "2.07%", "30.3%", "No"),
        ("Wyoming (WY)", "Rocky Mountain", "$1.77B", "+1.63%", "4.40%", "24.3%", "Yes"),
        ("Oklahoma (OK)", "Southwest", "$4.63B", "+1.65%", "2.20%", "32.6%", "No"),
        ("Connecticut (CT)", "New England", "$4.74B", "+1.67%", "1.62%", "33.7%", "Yes"),
    ]

    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=DPI)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(0.0, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    x_left, x_right = 0.225, 4.775
    table_w = x_right - x_left  # 4.55 in

    # 6 clean mobile-readable columns (Region shown neatly as sub-line under State!)
    col_defs = [
        ("State & Region", 1.55, "left"),
        ("2025 Output\n(2017 $)", 0.72, "right"),
        ("Annual\nGrowth", 0.68, "right"),
        ("GDP\nShare", 0.56, "right"),
        ("Core\nShare", 0.54, "right"),
        ("Outdoor\nOffice", 0.50, "center"),
    ]
    assert abs(sum(c[1] for c in col_defs) - table_w) < 1e-6

    col_bounds: list[tuple[float, float]] = []
    cx = x_left
    for _, cw, _ in col_defs:
        col_bounds.append((cx, cx + cw))
        cx += cw

    # Header band
    hdr_top = 4.10
    hdr_h = 0.35
    hdr_bot = hdr_top - hdr_h
    ax.add_patch(Rectangle((x_left, hdr_bot), table_w, hdr_h, facecolor=AGGIE_BLUE, edgecolor="none", zorder=2))

    hdr_fp = fonts["merri_bold"].copy()
    hdr_fp.set_size(7.6)
    grp_fp = fonts["merri_bold"].copy()
    grp_fp.set_size(7.7)
    st_bold_fp = fonts["merri_bold"].copy()
    st_bold_fp.set_size(7.8)
    reg_fp = fonts["lato_reg"].copy()
    reg_fp.set_size(6.8)
    num_reg_fp = fonts["merri_reg"].copy()
    num_reg_fp.set_size(7.8)
    num_bold_fp = fonts["merri_bold"].copy()
    num_bold_fp.set_size(7.8)

    for (htxt, _, align), (x0, x1) in zip(col_defs, col_bounds, strict=False):
        tx = x0 + 0.06 if align == "left" else (x1 - 0.06 if align == "right" else (x0 + x1) / 2.0)
        ax.text(tx, hdr_bot + hdr_h / 2.0, htxt, ha=align, va="center", fontproperties=hdr_fp, linespacing=1.15, color=WHITE, parse_math=False, zorder=4)

    grp_h = 0.23
    row_h = 0.278
    curr_y = hdr_bot

    def _banner(label: str, bg: str, fg: str, top_rule: bool = False) -> None:
        nonlocal curr_y
        yb = curr_y - grp_h
        ax.add_patch(Rectangle((x_left, yb), table_w, grp_h, facecolor=bg, edgecolor="none", zorder=2))
        if top_rule:
            ax.add_line(Line2D([x_left, x_right], [curr_y, curr_y], color=AGGIE_BLUE, lw=0.85, zorder=4))
        ax.add_line(Line2D([x_left, x_right], [yb, yb], color=RULE_GRAY, lw=0.55, zorder=4))
        ax.text(x_left + 0.06, yb + grp_h / 2.0, label, ha="left", va="center", fontproperties=grp_fp, color=fg, parse_math=False, zorder=5)
        curr_y = yb

    def _rows(data: list[tuple[str, ...]], is_top: bool, closing: bool = False) -> None:
        nonlocal curr_y
        for idx, (state, region, out_v, gr_v, gdp_v, core_v, oor_v) in enumerate(data):
            yb = curr_y - row_h
            bg = "#F7F9FB" if (idx % 2 == 1) else WHITE
            ax.add_patch(Rectangle((x_left, yb), table_w, row_h, facecolor=bg, edgecolor="none", zorder=2))
            is_last = idx == len(data) - 1
            if is_last and closing:
                ax.add_line(Line2D([x_left, x_right], [yb, yb], color=AGGIE_BLUE, lw=1.35, zorder=5))
            elif not is_last:
                ax.add_line(Line2D([x_left, x_right], [yb, yb], color=RULE_GRAY, lw=0.45, zorder=4))

            # Col 0: State bold + Region muted directly beneath
            x0, _ = col_bounds[0]
            ax.text(x0 + 0.06, yb + row_h * 0.65, state, ha="left", va="center", fontproperties=st_bold_fp, color=INK, parse_math=False, zorder=5)
            ax.text(x0 + 0.06, yb + row_h * 0.25, region, ha="left", va="center", fontproperties=reg_fp, color=FOOTER_GRAY, parse_math=False, zorder=5)

            # Cols 1..5
            vals = [out_v, gr_v, gdp_v, core_v, oor_v]
            for c_idx, val in enumerate(vals, start=1):
                _, _, align = col_defs[c_idx]
                bx0, bx1 = col_bounds[c_idx]
                tx = bx1 - 0.06 if align == "right" else (bx0 + bx1) / 2.0
                if c_idx == 2:
                    fp = num_bold_fp
                    col = CRIMSON if val.startswith("−") else (HUNTER_GREEN if is_top else INK)
                elif c_idx == 5:
                    fp = num_bold_fp if val == "Yes" else num_reg_fp
                    col = HUNTER_GREEN if val == "Yes" else FOOTER_GRAY
                else:
                    fp = num_reg_fp
                    col = INK
                ax.text(tx, yb + row_h / 2.0, val, ha=align, va="center", fontproperties=fp, color=col, parse_math=False, zorder=5)
            curr_y = yb

    _banner("Top 5 Fastest-Growing States", "#EEF5F1", HUNTER_GREEN, top_rule=False)
    _rows(top5, is_top=True, closing=False)
    _banner("Bottom 5 Slower-Growing States", "#FEF6EE", TANGERINE_TEXT, top_rule=True)
    _rows(bot5, is_top=False, closing=True)

    _draw_linkedin_chrome(
        fig,
        headline="Fastest-growing vs. slower-growing\nstate outdoor economies, 2012–2025",
        subtitle="Real output (2017 $), annual growth, GDP share, core share & state office status",
        source_line="Source: BEA ORSA & State GDP data",
        note_line="Outdoor Office = active by 2025 (24 states; 26 including IA & KY in 2026).",
        headline_fs=13.5,
        subtitle_fs=8.6,
        subtitle_y=0.855,
    )
    return _save_linkedin_png(fig, "09_table01_fastest_and_slower_states.png", out_dir=out_dir)


# ---------------------------------------------------------------------------
# 10. Table 2 (Square Mobile-Optimized Executive Card Table)
# ---------------------------------------------------------------------------
def make_linkedin_table02(fonts: dict[str, FontProperties], out_dir: Path = OUT_DIR) -> Path:
    _apply_linkedin_theme()

    items = [
        (
            "+3.9%",
            HUNTER_GREEN,
            "#EEF5F1",
            "#C1D8CC",
            "State & Local Parks Spending (+$50/resident/yr)",
            "Adds roughly +$57 per resident in annual outdoor output (~$1.15\nreturn per $1 invested) via trails, boat ramps & park capacity.",
            "Well-established long-term return",
        ),
        (
            "+3.4%",
            SKY_TEXT,
            "#F0F7FC",
            "#BFDCEF",
            "Dedicated State Office of Outdoor Recreation",
            "Points to higher output per resident, though most offices launched\nin 2019–2024 and need capital backing to realize full gains.",
            "Promising early signal (maturing)",
        ),
        (
            "−1.0%",
            TANGERINE_TEXT,
            "#FEF6EE",
            "#F2CFA9",
            "Major Wildfire Burn Season (High burned acreage)",
            "Creates a modest direct drag on state output and GDP share once\nemergency firefighting outlays and smoke plumes are separated.",
            "Modest loss",
        ),
        (
            "−13.9%",
            CRIMSON,
            "#FDF2F3",
            "#EAC2C7",
            "Wildfire Smoke & Unhealthy Air (+10 poor-air days/yr)",
            "Inflicts the steepest environmental loss in the study, trimming\noutdoor recreation's share of state GDP by 0.54 percentage points.",
            "Well-established severe loss",
        ),
    ]

    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=DPI)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(0.0, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    x_left, x_right = 0.225, 4.775
    card_w = x_right - x_left  # 4.55 in
    card_h = 0.805
    gap = 0.088
    top_y = 4.10

    big_fp = fonts["merri_bold"].copy()
    big_fp.set_size(14.5)
    title_fp = fonts["merri_bold"].copy()
    title_fp.set_size(8.15)
    body_fp = fonts["merri_reg"].copy()
    body_fp.set_size(7.35)
    mat_fp = fonts["merri_ital"].copy()
    mat_fp.set_size(7.25)

    for i, (stat, col, tint, border, heading, desc, maturity) in enumerate(items):
        cy = top_y - (i + 1) * card_h - i * gap
        # Card frame
        ax.add_patch(
            FancyBboxPatch(
                (x_left, cy), card_w, card_h,
                boxstyle="round,pad=0.0,rounding_size=0.07",
                facecolor=WHITE, edgecolor=border, linewidth=1.05, zorder=2,
            )
        )
        # Left impact stat badge
        badge_w = 0.98
        ax.add_patch(
            FancyBboxPatch(
                (x_left, cy), badge_w, card_h,
                boxstyle="round,pad=0.0,rounding_size=0.07",
                facecolor=tint, edgecolor="none", zorder=3,
            )
        )
        ax.add_patch(Rectangle((x_left + badge_w - 0.08, cy), 0.08, card_h, facecolor=tint, edgecolor="none", zorder=3))
        ax.add_line(Line2D([x_left + badge_w, x_left + badge_w], [cy, cy + card_h], color=border, lw=0.8, zorder=4))

        ax.text(
            x_left + badge_w / 2.0, cy + card_h / 2.0, stat,
            ha="center", va="center", fontproperties=big_fp, color=col, parse_math=False, zorder=5,
        )

        # Right content block (generous vertical clearance between heading, desc & maturity)
        tx = x_left + badge_w + 0.12
        ax.text(tx, cy + card_h - 0.075, heading, ha="left", va="top", fontproperties=title_fp, color=INK, parse_math=False, zorder=5)
        ax.text(tx, cy + card_h - 0.275, desc, ha="left", va="top", fontproperties=body_fp, linespacing=1.22, color="#2C3844", parse_math=False, zorder=5)
        ax.text(tx, cy + 0.068, f"Evidence maturity: {maturity}", ha="left", va="bottom", fontproperties=mat_fp, color=col, parse_math=False, zorder=5)

    _draw_linkedin_chrome(
        fig,
        headline="How parks funding, outdoor offices,\nand wildfire smoke move state output",
        subtitle="Estimated impact on real outdoor output per resident, 50 states, 2013–2025",
        source_line="Source: BEA ORSA, Census, EPA & NIFC",
        note_line="Estimates isolate each lever from state income, population, public lands, climate & national trends.",
        headline_fs=13.5,
        subtitle_fs=8.9,
        subtitle_y=0.855,
    )
    return _save_linkedin_png(fig, "10_table02_policy_and_wildfire_impacts.png", out_dir=out_dir)


# ---------------------------------------------------------------------------
# Master Entrypoint
# ---------------------------------------------------------------------------
def generate_all_linkedin_images(out_dir: Path | None = None) -> list[Path]:
    """Generate all 18 metadata-free 1500x1500 px LinkedIn images for the Policy Report."""
    set_global_seed(SEED)
    target = out_dir or OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    fonts = _register_fonts()
    panel_df = pd.read_parquet(PATHS.data_processed / "panel.parquet")

    produced: list[Path] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        produced.extend(make_linkedin_fig01(panel_df, out_dir=target))
        produced.extend(make_linkedin_fig02(panel_df, out_dir=target))
        produced.extend(make_linkedin_fig03(out_dir=target))
        produced.extend(make_linkedin_fig04(out_dir=target))
        produced.extend(make_linkedin_fig05(out_dir=target))
        produced.extend(make_linkedin_fig06(out_dir=target))
        produced.append(make_linkedin_fig07(out_dir=target))
        produced.append(make_linkedin_fig08(panel_df, out_dir=target))
        produced.append(make_linkedin_table01(fonts, out_dir=target))
        produced.append(make_linkedin_table02(fonts, out_dir=target))

    return produced


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    paths = generate_all_linkedin_images()
    print(f"\nGenerated {len(paths)} metadata-free 1500x1500 px LinkedIn PNGs in {OUT_DIR}:")
    for p in paths:
        chunks = _verify_zero_metadata_png(p)
        print(f"  {p.name:48s} | {p.stat().st_size / 1024:6.1f} KB | chunks={sorted(set(chunks))}")
