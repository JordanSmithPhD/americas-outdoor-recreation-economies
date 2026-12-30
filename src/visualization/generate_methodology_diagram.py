"""Generate the Technical Appendix methodological workflow diagram.

Provides two engines:
1. ``--engine vector`` (default): Deterministic, publication-grade Matplotlib vector
   schematic exporting 300 DPI PNG, vector PDF, and editable vector SVG
   (``outputs/figures/methodology_diagram.{png,pdf,svg}``). Guarantees exact flat-color
   connecting arrows extending directly from each individual Stage 2 analytical method
   box to each individual Stage 3 Key Empirical Finding card (zero gradients, zero
   bounding-box line ambiguity, clean white crossing halos), plus exact Technical
   Appendix and Policy Report Table/Figure cross-references inside every card.
2. ``--engine paperbanana``: Invokes an optional local PaperBanana installation
   (configured via ``PAPERBANANA_DIR``) with credentials loaded from ``.env``.

Usage:
    python -m src.visualization.generate_methodology_diagram
    python -m src.visualization.generate_methodology_diagram --engine paperbanana --iterations 3
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import dotenv_values
from matplotlib.patches import FancyBboxPatch, Rectangle

from src.config import PATHS, SEED

logger = logging.getLogger(__name__)

PAPERBANANA_DIR = Path(os.getenv("PAPERBANANA_DIR", str(Path.home() / "paperbanana")))
DEFAULT_PAPERBANANA_BIN = Path(os.getenv("PAPERBANANA_BIN", shutil.which("paperbanana") or "paperbanana"))
DEFAULT_OUTPUT_PATH = PATHS.outputs_figures / "methodology_diagram.png"

# ---------------------------------------------------------------------------
# USU / IORT Muted Editorial Palette (Flat, Colorblind-Safe, Zero Gradients)
# ---------------------------------------------------------------------------
WHITE = "#FFFFFF"
INK = "#16202A"
SUB_INK = "#3D4B58"
MUTED_REF = "#4A5A6B"
REF_BG = "#EDF2F7"
REF_BORDER = "#D0DAE5"

# Stage container tones
STAGE1_HDR = "#0F2439"
STAGE1_BG = "#F3F6FA"
STAGE1_BORDER = "#B6C4D4"

STAGE2_HDR = "#24474B"
STAGE2_BG = "#F4F8F7"
STAGE2_BORDER = "#B5C9C5"

STAGE3_HDR = "#45525E"
STAGE3_BG = "#FAF8F5"
STAGE3_BORDER = "#CFC8BE"

# Stage 1 domain accent bars & soft fills
DOM_SOCIAL = ("#288DC2", "#EAF4FA")
DOM_POLITICAL = ("#C46210", "#FCF3EA")
DOM_ECONOMIC = ("#334E68", "#EDF1F6")
DOM_ENV = ("#1E6049", "#ECF5F1")

# Stage 2 individual method flat solid arrow colors (zero gradients)
COL_TIER1 = "#288DC2"   # Steel Blue  — Tier 1: Predictive Machine Learning
COL_TIER2 = "#1E6049"   # Forest Green — Tier 2: Explainable AI (TreeSHAP)
COL_TIER3A = "#C46210"  # Muted Amber  — Tier 3A: Double/Debiased ML
COL_TIER3B = "#6C4F77"  # Muted Plum   — Tier 3B: Two-Way Fixed Effects
COL_BUS = "#0F2439"     # Deep Navy    — Stage 1 -> Stage 2 Panel Feed
COL_INTERNAL = "#6B7B8C"  # Neutral Slate — Internal Stage 2 vertical links

FONT_FAMILY = "Helvetica Neue"


# ---------------------------------------------------------------------------
# Vector Diagram Drawing Primitives
# ---------------------------------------------------------------------------
def _draw_stage_container(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    header_h: float,
    header_color: str,
    body_bg: str,
    border_color: str,
    title: str,
    subtitle: str,
    title_size: float = 11.4,
    subtitle_size: float = 8.9,
) -> None:
    """Draw a rounded stage container with a crisp flat header banner."""
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=1.2",
        facecolor=body_bg,
        edgecolor=border_color,
        linewidth=1.2,
        zorder=1,
    )
    ax.add_patch(outer)

    hdr_y = y + h - header_h
    hdr_top = FancyBboxPatch(
        (x, hdr_y + 0.6),
        w,
        header_h - 0.6,
        boxstyle="round,pad=0.0,rounding_size=1.2",
        facecolor=header_color,
        edgecolor="none",
        zorder=2,
    )
    hdr_bot = Rectangle(
        (x, hdr_y),
        w,
        1.5,
        facecolor=header_color,
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(hdr_top)
    ax.add_patch(hdr_bot)

    outer_stroke = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=1.2",
        facecolor="none",
        edgecolor=border_color,
        linewidth=1.2,
        zorder=3,
    )
    ax.add_patch(outer_stroke)

    ax.text(
        x + w / 2.0,
        hdr_y + header_h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=WHITE,
        family=FONT_FAMILY,
        zorder=4,
    )
    ax.text(
        x + w / 2.0,
        hdr_y + header_h * 0.25,
        subtitle,
        ha="center",
        va="center",
        fontsize=subtitle_size,
        style="italic",
        color="#DCE5EE",
        family=FONT_FAMILY,
        zorder=4,
    )


def _draw_ref_pill(
    ax: plt.Axes,
    x_anchor: float,
    y_anchor: float,
    text: str,
    *,
    align: str = "left",
    fontsize: float = 8.4,
) -> None:
    """Draw a crisp Table/Figure cross-reference pill (left-aligned under title or flush-right)."""
    ax.text(
        x_anchor,
        y_anchor,
        text,
        ha=align,
        va="top",
        fontsize=fontsize,
        fontweight="medium",
        color=MUTED_REF,
        family=FONT_FAMILY,
        bbox={
            "boxstyle": "round,pad=0.22,rounding_size=0.28",
            "facecolor": REF_BG,
            "edgecolor": REF_BORDER,
            "linewidth": 0.7,
        },
        zorder=7,
    )


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str,
    bullets: list[str],
    ref_text: str | None = None,
    pill_placement: str = "below",
    facecolor: str = WHITE,
    edgecolor: str = "#B9C5D1",
    right_accent: str | None = None,
    left_accent: str | None = None,
    title_size: float = 10.7,
    bullet_size: float = 9.5,
    pill_size: float = 8.3,
    line_step: float = 2.25,
    wrap_step: float = 1.75,
    header_offset: float = 0.95,
    pill_offset: float = 3.10,
    bullets_top_gap: float = 5.75,
) -> None:
    """Draw a clean academic card with optional flat accent bar and Table/Figure ref pill."""
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.75",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(card)

    if right_accent:
        bar = FancyBboxPatch(
            (x + w - 0.72, y + 0.14),
            0.72,
            h - 0.28,
            boxstyle="round,pad=0.0,rounding_size=0.28",
            facecolor=right_accent,
            edgecolor="none",
            zorder=5,
        )
        ax.add_patch(bar)

    if left_accent:
        bar = FancyBboxPatch(
            (x, y + 0.14),
            0.65,
            h - 0.28,
            boxstyle="round,pad=0.0,rounding_size=0.28",
            facecolor=left_accent,
            edgecolor="none",
            zorder=5,
        )
        ax.add_patch(bar)

    pad_l = 1.15 if left_accent else 1.05
    ax.text(
        x + pad_l,
        y + h - header_offset,
        title,
        ha="left",
        va="top",
        fontsize=title_size,
        fontweight="bold",
        color=INK,
        family=FONT_FAMILY,
        zorder=6,
    )

    if ref_text:
        if pill_placement == "top_right":
            pill_x = x + w - (1.25 if right_accent else 0.95)
            _draw_ref_pill(
                ax,
                pill_x,
                y + h - header_offset + 0.10,
                ref_text,
                align="right",
                fontsize=pill_size,
            )
        else:
            _draw_ref_pill(
                ax,
                x + pad_l + 0.15,
                y + h - pill_offset,
                ref_text,
                align="left",
                fontsize=pill_size,
            )

    curr_y = y + h - bullets_top_gap
    for item in bullets:
        parts = item.split("\n")
        for idx, subline in enumerate(parts):
            x_text = x + pad_l if idx == 0 else x + pad_l + 1.15
            ax.text(
                x_text,
                curr_y,
                subline,
                ha="left",
                va="top",
                fontsize=bullet_size,
                color=SUB_INK,
                family=FONT_FAMILY,
                zorder=6,
            )
            curr_y -= wrap_step if idx < len(parts) - 1 else line_step


def _draw_ortho_connector(
    ax: plt.Axes,
    x_start: float,
    y_start: float,
    x_channel: float,
    targets: list[tuple[float, float]],
    *,
    color: str,
    lw: float = 2.1,
    zorder: int = 8,
    draw_port_dot: bool = True,
) -> None:
    """Draw a flat-color orthogonal trunk + branches with white crossing halos (zero gradients)."""
    all_ys = [y_start] + [ty for _, ty in targets]
    y_min, y_max = min(all_ys), max(all_ys)

    halo_lw = lw + 3.2
    halo_z = zorder - 0.2

    # 1. Start stub: (x_start, y_start) -> (x_channel, y_start)
    ax.plot([x_start, x_channel], [y_start, y_start], color=WHITE, lw=halo_lw, solid_capstyle="butt", zorder=halo_z)
    ax.plot([x_start, x_channel], [y_start, y_start], color=color, lw=lw, solid_capstyle="round", zorder=zorder)

    # 2. Vertical bus spine along x_channel
    if y_max > y_min + 1e-6:
        ax.plot([x_channel, x_channel], [y_min, y_max], color=WHITE, lw=halo_lw, solid_capstyle="butt", zorder=halo_z)
        ax.plot([x_channel, x_channel], [y_min, y_max], color=color, lw=lw, solid_capstyle="round", zorder=zorder)

    # 3. Horizontal target branches with crisp solid arrowheads
    for tx, ty in targets:
        direction = 1.0 if tx >= x_channel else -1.0
        ax.plot([x_channel, tx - direction * 0.55], [ty, ty], color=WHITE, lw=halo_lw, solid_capstyle="butt", zorder=halo_z)
        ax.annotate(
            "",
            xy=(tx, ty),
            xytext=(x_channel, ty),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.60,head_width=0.38",
                "color": color,
                "lw": lw,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
                "joinstyle": "miter",
            },
            zorder=zorder + 0.1,
        )

    # 4. Crisp solid origin dot on the method card's edge
    if draw_port_dot:
        ax.scatter(
            [x_start],
            [y_start],
            s=42,
            facecolor=color,
            edgecolor=WHITE,
            linewidth=1.2,
            zorder=zorder + 0.5,
        )


def _draw_down_arrow(ax: plt.Axes, x: float, y_top: float, y_bot: float, color: str = COL_INTERNAL) -> None:
    ax.annotate(
        "",
        xy=(x, y_bot),
        xytext=(x, y_top),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.55,head_width=0.36",
            "color": color,
            "lw": 1.9,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        zorder=7,
    )


def render_vector_methodology_diagram(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    *,
    export_vector_formats: bool = True,
) -> dict[str, Path]:
    """Render the publication-grade portrait methodological workflow diagram in PNG, PDF, and SVG."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [FONT_FAMILY, "Helvetica", "Arial", "DejaVu Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42

    # Portrait 10.0 x 12.8 in (~7:9 ratio, matching a full US Letter report page for large legible type)
    fig, ax = plt.subplots(figsize=(10.0, 12.8), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 128.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    # -----------------------------------------------------------------------
    # Three Outer Stage Containers (Portrait: Stage 1 full-width top; Stage 2 left -> Stage 3 right)
    # -----------------------------------------------------------------------
    _draw_stage_container(
        ax,
        x=3.8,
        y=86.2,
        w=94.6,
        h=40.8,
        header_h=5.8,
        header_color=STAGE1_HDR,
        body_bg=STAGE1_BG,
        border_color=STAGE1_BORDER,
        title="STAGE 1: DATA ACQUISITION & PANEL CONSTRUCTION",
        subtitle="Balanced 50-State Panel, 2012–2025 (59 Registered Variables)",
        title_size=12.2,
        subtitle_size=9.3,
    )
    _draw_stage_container(
        ax,
        x=3.8,
        y=7.2,
        w=45.2,
        h=77.2,
        header_h=5.8,
        header_color=STAGE2_HDR,
        body_bg=STAGE2_BG,
        border_color=STAGE2_BORDER,
        title="STAGE 2: MULTI-TIER ANALYTICAL PIPELINE",
        subtitle="Panel-Aware ML, Explainable AI & Causal Benchmarks",
        title_size=11.0,
        subtitle_size=8.6,
    )
    _draw_stage_container(
        ax,
        x=56.0,
        y=7.2,
        w=42.4,
        h=77.2,
        header_h=5.8,
        header_color=STAGE3_HDR,
        body_bg=STAGE3_BG,
        border_color=STAGE3_BORDER,
        title="STAGE 3: KEY EMPIRICAL FINDINGS",
        subtitle="Verified Results Cross-Referenced to Appendix",
        title_size=11.0,
        subtitle_size=8.6,
    )

    # -----------------------------------------------------------------------
    # STAGE 1 CARDS (Full width: x = 5.0 .. 97.2, y = 87.4 .. 120.0)
    # -----------------------------------------------------------------------
    # Card 1A: Dependent Variables (Left half of top row)
    _draw_card(
        ax,
        5.0,
        100.4,
        39.8,
        19.6,
        title="Dependent Variables (BEA ORSA)",
        ref_text="Table A1 · Policy Figs. 1–2, Table 1",
        pill_placement="below",
        bullets=[
            "• Real Value Added (chained 2017 $,\nYoY % growth & per capita)",
            "• Share of State GDP (%) & annual pp change",
            "• Wage-and-salary jobs & real comp./worker",
            "• Conventional (core rec/gear) vs.\nSupporting (travel & tourism) split",
        ],
        title_size=11.1,
        bullet_size=9.75,
        pill_size=8.6,
        line_step=2.30,
        wrap_step=1.78,
        header_offset=0.88,
        pill_offset=3.15,
        bullets_top_gap=6.05,
    )

    # Clean '+' merge symbol between Card 1A and Card 1B
    ax.text(
        46.4,
        110.2,
        "+",
        ha="center",
        va="center",
        fontsize=19,
        fontweight="bold",
        color=STAGE1_HDR,
        family=FONT_FAMILY,
        zorder=6,
    )

    # Card 1B: Predictor Domains & Public Sources (Right half of top row, 2x2 grid)
    p_x, p_y, p_w, p_h = 48.0, 100.4, 49.2, 19.6
    p_card = FancyBboxPatch(
        (p_x, p_y),
        p_w,
        p_h,
        boxstyle="round,pad=0.0,rounding_size=0.75",
        facecolor=WHITE,
        edgecolor="#B9C5D1",
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(p_card)
    ax.text(
        p_x + 1.05,
        p_y + p_h - 0.88,
        "Predictor Domains & Public Sources (43 Vars)",
        ha="left",
        va="top",
        fontsize=11.1,
        fontweight="bold",
        color=INK,
        family=FONT_FAMILY,
        zorder=6,
    )
    _draw_ref_pill(
        ax,
        p_x + p_w - 0.95,
        p_y + p_h - 0.80,
        "Table A1",
        align="right",
        fontsize=8.6,
    )

    domain_specs = [
        (
            "Social (11 vars)",
            "U.S. Census (PEP, ACS 1-Yr),\nCDC BRFSS / PLACES",
            DOM_SOCIAL,
        ),
        (
            "Political (8 vars)",
            "State OOR Registry, Census Gov\nFinances, LWCF, RTP, WRLURI",
            DOM_POLITICAL,
        ),
        (
            "Economic (9 vars)",
            "BEA Regional (GDP, RPP), FRED,\nBLS LAUS, FHFA, FAA & FHWA",
            DOM_ECONOMIC,
        ),
        (
            "Environmental (15 vars)",
            "USGS PAD-US, NOAA NCEI, USDM\nDrought, NIFC Wildfire, EPA AQS",
            DOM_ENV,
        ),
    ]
    tile_w = 23.0
    tile_h = 7.15
    col_gap = 1.1
    row_gap = 0.85
    grid_x0 = p_x + 1.05
    grid_top = p_y + p_h - 3.60

    for idx, (d_hdr, d_src, (bar_col, bg_col)) in enumerate(domain_specs):
        row = idx // 2
        col = idx % 2
        sx = grid_x0 + col * (tile_w + col_gap)
        sy = grid_top - (row + 1) * tile_h - row * row_gap
        strip = FancyBboxPatch(
            (sx, sy),
            tile_w,
            tile_h,
            boxstyle="round,pad=0.0,rounding_size=0.45",
            facecolor=bg_col,
            edgecolor="none",
            zorder=5,
        )
        ax.add_patch(strip)
        bar = FancyBboxPatch(
            (sx, sy),
            0.60,
            tile_h,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            facecolor=bar_col,
            edgecolor="none",
            zorder=6,
        )
        ax.add_patch(bar)
        ax.text(
            sx + 1.05,
            sy + tile_h - 0.60,
            d_hdr,
            ha="left",
            va="top",
            fontsize=9.75,
            fontweight="bold",
            color=INK,
            family=FONT_FAMILY,
            zorder=7,
        )
        ax.text(
            sx + 1.05,
            sy + tile_h - 2.68,
            d_src,
            ha="left",
            va="top",
            fontsize=8.75,
            linespacing=1.28,
            color=SUB_INK,
            family=FONT_FAMILY,
            zorder=7,
        )

    # Short downward merge arrows into Balanced State-Year Panel
    _draw_down_arrow(ax, 24.9, 100.4, 98.4, color=STAGE1_HDR)
    _draw_down_arrow(ax, 72.6, 100.4, 98.4, color=STAGE1_HDR)

    # Card 1C: Balanced State-Year Panel & Preprocessing (Full-width bottom strip, 2 columns)
    c1_x, c1_y, c1_w, c1_h = 5.0, 87.4, 92.2, 10.8
    c1_card = FancyBboxPatch(
        (c1_x, c1_y),
        c1_w,
        c1_h,
        boxstyle="round,pad=0.0,rounding_size=0.75",
        facecolor=WHITE,
        edgecolor="#B9C5D1",
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(c1_card)
    ax.text(
        c1_x + 1.05,
        c1_y + c1_h - 0.88,
        "Balanced State-Year Panel & Preprocessing",
        ha="left",
        va="top",
        fontsize=11.1,
        fontweight="bold",
        color=INK,
        family=FONT_FAMILY,
        zorder=6,
    )
    _draw_ref_pill(
        ax,
        c1_x + c1_w - 0.95,
        c1_y + c1_h - 0.80,
        "Table A2",
        align="right",
        fontsize=8.6,
    )

    c1_left_bullets = [
        "• N = 50 states, T = 14 years (n = 700; 650 annual growth obs.)",
        "• Activity-specific 2017 $ chain-index & PCEPI deflation",
    ]
    c1_right_bullets = [
        "• Non-ORSA GDP subtraction eliminates mechanical endogeneity",
        "• 1-year causal lags (t−1); fold-local zero-leakage imputation",
    ]
    for i, b_txt in enumerate(c1_left_bullets):
        ax.text(
            c1_x + 1.05,
            c1_y + c1_h - 4.05 - i * 3.05,
            b_txt,
            ha="left",
            va="top",
            fontsize=9.75,
            color=SUB_INK,
            family=FONT_FAMILY,
            zorder=6,
        )
    for i, b_txt in enumerate(c1_right_bullets):
        ax.text(
            c1_x + 46.8,
            c1_y + c1_h - 4.05 - i * 3.05,
            b_txt,
            ha="left",
            va="top",
            fontsize=9.75,
            color=SUB_INK,
            family=FONT_FAMILY,
            zorder=6,
        )

    # -----------------------------------------------------------------------
    # STAGE 2 STANDALONE METHOD CARDS (x = 5.0 .. 47.8, w = 42.8)
    # Zero nested sub-bounding boxes; every arrow originates from its method card!
    # -----------------------------------------------------------------------
    s2_x, s2_w = 5.0, 42.8

    # Validation & Regularization Strip (top)
    cv_y, cv_h = 67.6, 10.0
    _draw_card(
        ax,
        s2_x,
        cv_y,
        s2_w,
        cv_h,
        title="Panel-Aware CV & Regularization",
        ref_text="Fig. A2 · Table A4",
        pill_placement="top_right",
        facecolor="#E4ECF3",
        edgecolor="#96ACC2",
        bullets=[
            "• Temporal (2020–25 & 2022–25), 8-Region\nSpatial-Block & 50-State LOSO CV",
            "• Optuna tuning: max_depth ≤ 4, SEED = 42 (zero leakage)",
        ],
        title_size=10.8,
        bullet_size=9.55,
        pill_size=8.4,
        line_step=2.20,
        wrap_step=1.78,
        header_offset=0.88,
        bullets_top_gap=3.65,
    )
    _draw_down_arrow(ax, s2_x + s2_w / 2.0, cv_y, 65.8, color=COL_INTERNAL)

    # Tier 1: Predictive Machine Learning (Steel Blue)
    t1_y, t1_h = 51.3, 14.3
    _draw_card(
        ax,
        s2_x,
        t1_y,
        s2_w,
        t1_h,
        title="Tier 1: Predictive Machine Learning",
        ref_text="Fig. A2 · Tables A3–A4",
        pill_placement="below",
        right_accent=COL_TIER1,
        edgecolor="#9ABFD4",
        bullets=[
            "• Linear Baseline: Elastic Net (State + Year FE)",
            "• Trees: Random Forest, XGBoost, LightGBM, CatBoost",
            "• Generalization: LOSO R² = 0.831 | Spatial R² = 0.816",
            "• Nonlinearity: GDP Share Trees R² = 0.93 vs. 0.72",
        ],
        title_size=11.0,
        bullet_size=9.75,
        pill_size=8.55,
        line_step=2.12,
        header_offset=0.80,
        pill_offset=3.02,
        bullets_top_gap=5.72,
    )
    _draw_down_arrow(ax, s2_x + s2_w / 2.0, t1_y, 49.5, color=COL_INTERNAL)

    # Tier 2: Explainable AI (TreeSHAP) (Forest Green)
    t2_y, t2_h = 37.2, 12.1
    _draw_card(
        ax,
        s2_x,
        t2_y,
        s2_w,
        t2_h,
        title="Tier 2: Explainable AI (TreeSHAP)",
        ref_text="Tables A5.1–A5.3 · Policy Figs. 3–7",
        pill_placement="below",
        right_accent=COL_TIER2,
        edgecolor="#9CC0B1",
        bullets=[
            "• Exact additive attribution on trees (error < 10⁻¹²)",
            "• 4-domain shares & Top-15 predictors (Spearman ρ)",
            "• Nonlinear threshold curves & pairwise interactions",
        ],
        title_size=11.0,
        bullet_size=9.75,
        pill_size=8.55,
        line_step=2.18,
        header_offset=0.80,
        pill_offset=3.02,
        bullets_top_gap=5.75,
    )

    # Subtle dotted separator between Predictive/XAI and Causal/Econometric (no vertical arrow!)
    ax.plot(
        [s2_x + 1.2, s2_x + s2_w - 1.2],
        [36.0, 36.0],
        color="#C2D0CC",
        lw=0.95,
        ls=":",
        zorder=3,
    )

    # Tier 3A: Double/Debiased ML (Muted Amber)
    t3a_y, t3a_h = 22.6, 12.2
    _draw_card(
        ax,
        s2_x,
        t3a_y,
        s2_w,
        t3a_h,
        title="Tier 3A: Double/Debiased ML",
        ref_text="Fig. A3 · Tables A6.1, A6.3 · Policy Fig. 8",
        pill_placement="below",
        right_accent=COL_TIER3A,
        edgecolor="#D6B393",
        bullets=[
            "• LinearDML & CausalForestDML (5-fold state CV)",
            "• Orthogonalization removes 30+ observed confounders",
            "• Isolates policy & hazard ATEs + subgroup CATEs",
        ],
        title_size=11.0,
        bullet_size=9.75,
        pill_size=8.55,
        line_step=2.18,
        header_offset=0.80,
        pill_offset=3.02,
        bullets_top_gap=5.75,
    )

    # Tier 3B: Two-Way Fixed Effects (TWFE) (Muted Plum)
    t3b_y, t3b_h = 8.4, 12.3
    _draw_card(
        ax,
        s2_x,
        t3b_y,
        s2_w,
        t3b_h,
        title="Tier 3B: Two-Way Fixed Effects (TWFE)",
        ref_text="Fig. A3 · Tables A6.1–A6.2",
        pill_placement="below",
        right_accent=COL_TIER3B,
        edgecolor="#BCAAC4",
        bullets=[
            "• PanelOLS with State + Year Fixed Effects (6 models)",
            "• Driscoll–Kraay & state-clustered standard errors",
            "• Cross-checks housing drag, levels & fire bias",
        ],
        title_size=11.0,
        bullet_size=9.75,
        pill_size=8.55,
        line_step=2.18,
        header_offset=0.80,
        pill_offset=3.02,
        bullets_top_gap=5.75,
    )

    # -----------------------------------------------------------------------
    # STAGE 3 KEY EMPIRICAL FINDINGS CARDS (x = 57.2 .. 97.2, w = 40.0)
    # -----------------------------------------------------------------------
    s3_x, s3_w = 57.2, 40.0
    f1_y, f1_h = 61.8, 15.8
    f2_y, f2_h = 44.0, 15.8
    f3_y, f3_h = 26.2, 15.8
    f4_y, f4_h = 8.4, 15.8

    _draw_card(
        ax,
        s3_x,
        f1_y,
        s3_w,
        f1_h,
        title="Short-Run vs. Long-Run Drivers",
        ref_text="Tables A5.1–A5.2 · Policy Figs. 3–5",
        pill_placement="below",
        edgecolor="#B9C4CF",
        bullets=[
            "• Tourism growth swings: 80% Economic",
            "• Typical-year (ex-COVID): 56% Economic,\n44% Non-Economic",
            "• Core recreation & gear: 54% Non-Economic",
            "• Long-run GDP share: 71% Environmental & Social",
        ],
        title_size=11.0,
        bullet_size=9.7,
        pill_size=8.55,
        line_step=2.10,
        wrap_step=1.64,
        header_offset=0.76,
        pill_offset=2.92,
        bullets_top_gap=5.52,
    )

    _draw_card(
        ax,
        s3_x,
        f2_y,
        s3_w,
        f2_h,
        title="Nonlinear Tipping Points",
        ref_text="Tables A5.3, A6.2 · Policy Figs. 6–7",
        pill_placement="below",
        edgecolor="#B9C4CF",
        bullets=[
            "• Trees beat linear on GDP share (R² 0.93 vs. 0.72)",
            "• Remote work > 6–8% lifts growth (+0.3–0.4 pp)",
            "• Housing rents > 120 drag core (−0.075 pp/pt, TWFE)",
            "• Summer heat caps GDP share;\nNPS/USFS step-up at 8–10%",
        ],
        title_size=11.0,
        bullet_size=9.7,
        pill_size=8.55,
        line_step=2.10,
        wrap_step=1.64,
        header_offset=0.76,
        pill_offset=2.92,
        bullets_top_gap=5.52,
    )

    _draw_card(
        ax,
        s3_x,
        f3_y,
        s3_w,
        f3_h,
        title="Public Parks & State OORs",
        ref_text="Fig. A3 · Tables A6.1–A6.3 · Policy Fig. 8, Table 2",
        pill_placement="below",
        edgecolor="#B9C4CF",
        bullets=[
            "• Parks (+$50/cap): +3.9% output/cap (p < 0.001)",
            "• State OORs (24): +3.4% early gain (p = 0.171)",
            "• Both DML & TWFE: gains compound in levels,\nnot 1-year spikes",
            "• Subgroup CATE 95% CIs cross zero (exploratory)",
        ],
        title_size=11.0,
        bullet_size=9.7,
        pill_size=8.55,
        line_step=2.10,
        wrap_step=1.64,
        header_offset=0.76,
        pill_offset=2.92,
        bullets_top_gap=5.52,
    )

    _draw_card(
        ax,
        s3_x,
        f4_y,
        s3_w,
        f4_h,
        title="Wildfire Smoke & Hazard Shocks",
        ref_text="Fig. A3 · Tables A6.1–A6.2 · Policy Fig. 8",
        pill_placement="below",
        edgecolor="#B9C4CF",
        bullets=[
            "• Smoke (+10 AQI > 100 days): −13.9% output/cap\n(p < 0.001)",
            "• Smoke trims ORSA GDP share −0.54 pp (p < 0.001)",
            "• DoubleML removes TWFE fire-suppression bias",
            "• Wildfire burn drag: −0.059 pp GDP share (p = 0.005)",
        ],
        title_size=11.0,
        bullet_size=9.7,
        pill_size=8.55,
        line_step=2.10,
        wrap_step=1.64,
        header_offset=0.76,
        pill_offset=2.92,
        bullets_top_gap=5.52,
    )

    # -----------------------------------------------------------------------
    # STAGE 1 -> STAGE 2 FEED BUS (Dedicated Left Gutter, x = 1.85)
    # Feeds directly from Balanced Panel into CV, Tier 3A, and Tier 3B!
    # -----------------------------------------------------------------------
    _draw_ortho_connector(
        ax,
        x_start=c1_x,
        y_start=c1_y + c1_h / 2.0,
        x_channel=1.85,
        targets=[
            (s2_x, cv_y + cv_h / 2.0),   # Panel-Aware CV & Regularization
            (s2_x, t3a_y + t3a_h / 2.0), # Tier 3A: DoubleML
            (s2_x, t3b_y + t3b_h / 2.0), # Tier 3B: TWFE
        ],
        color=COL_BUS,
        lw=2.1,
        zorder=8,
    )

    # -----------------------------------------------------------------------
    # STAGE 2 -> STAGE 3 INDIVIDUAL METHOD-TO-FINDING ARROWS (Center Corridor)
    # Four flat solid colors (ZERO gradients), clean orthogonal crossings!
    # -----------------------------------------------------------------------
    s2_right = s2_x + s2_w  # 47.8

    # 1. Tier 1: Predictive ML (Steel Blue) -> Finding 2 (Nonlinear Tipping Points)
    _draw_ortho_connector(
        ax,
        x_start=s2_right,
        y_start=t1_y + t1_h * 0.48,
        x_channel=50.2,
        targets=[(s3_x, f2_y + f2_h * 0.74)],
        color=COL_TIER1,
        lw=2.2,
        zorder=9,
    )

    # 2. Tier 2: TreeSHAP (Forest Green) -> Finding 1 & Finding 2
    _draw_ortho_connector(
        ax,
        x_start=s2_right,
        y_start=t2_y + t2_h * 0.50,
        x_channel=51.7,
        targets=[
            (s3_x, f1_y + f1_h * 0.50),
            (s3_x, f2_y + f2_h * 0.50),
        ],
        color=COL_TIER2,
        lw=2.2,
        zorder=10,
    )

    # 3. Tier 3A: DoubleML (Muted Amber) -> Finding 3 & Finding 4
    _draw_ortho_connector(
        ax,
        x_start=s2_right,
        y_start=t3a_y + t3a_h * 0.50,
        x_channel=53.2,
        targets=[
            (s3_x, f3_y + f3_h * 0.65),
            (s3_x, f4_y + f4_h * 0.65),
        ],
        color=COL_TIER3A,
        lw=2.2,
        zorder=11,
    )

    # 4. Tier 3B: TWFE (Muted Plum) -> Finding 2, Finding 3, & Finding 4
    _draw_ortho_connector(
        ax,
        x_start=s2_right,
        y_start=t3b_y + t3b_h * 0.50,
        x_channel=54.7,
        targets=[
            (s3_x, f2_y + f2_h * 0.24),
            (s3_x, f3_y + f3_h * 0.34),
            (s3_x, f4_y + f4_h * 0.34),
        ],
        color=COL_TIER3B,
        lw=2.2,
        zorder=12,
    )

    # -----------------------------------------------------------------------
    # Bottom Method-to-Finding Line Color Key + Footer Credit
    # -----------------------------------------------------------------------
    leg_y = 3.9
    leg_box = FancyBboxPatch(
        (3.8, 2.0),
        94.6,
        3.8,
        boxstyle="round,pad=0.0,rounding_size=0.65",
        facecolor="#F7F9FB",
        edgecolor="#D6DFE8",
        linewidth=0.95,
        zorder=3,
    )
    ax.add_patch(leg_box)

    ax.text(
        5.0,
        leg_y,
        "Line Color Key:",
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=INK,
        family=FONT_FAMILY,
        zorder=5,
    )

    legend_items = [
        (18.2, COL_TIER1, "Tier 1: Predictive ML"),
        (38.6, COL_TIER2, "Tier 2: TreeSHAP"),
        (56.4, COL_TIER3A, "Tier 3A: DoubleML"),
        (74.8, COL_TIER3B, "Tier 3B: TWFE (PanelOLS)"),
    ]
    for lx, lcol, llbl in legend_items:
        ax.annotate(
            "",
            xy=(lx + 3.0, leg_y),
            xytext=(lx, leg_y),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.50,head_width=0.32",
                "color": lcol,
                "lw": 2.3,
            },
            zorder=6,
        )
        ax.text(
            lx + 3.6,
            leg_y,
            llbl,
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="medium",
            color=INK,
            family=FONT_FAMILY,
            zorder=6,
        )

    ax.text(
        3.9,
        0.95,
        "Institute of Outdoor Recreation and Tourism (IORT), Utah State University",
        ha="left",
        va="center",
        fontsize=8.8,
        style="italic",
        color=MUTED_REF,
        family=FONT_FAMILY,
        zorder=5,
    )

    # Save 300 DPI PNG + vector PDF + editable vector SVG
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    produced: dict[str, Path] = {}
    fig.savefig(output_path, dpi=300, facecolor=WHITE)
    produced["png"] = output_path

    if export_vector_formats:
        for ext in ("pdf", "svg"):
            vec_path = output_path.with_suffix(f".{ext}")
            fig.savefig(vec_path, facecolor=WHITE)
            produced[ext] = vec_path

    plt.close(fig)
    logger.info("Rendered vector methodology diagram to %s (+ PDF/SVG).", output_path)
    return produced


# ---------------------------------------------------------------------------
# Optional PaperBanana AI Engine (Preserved for Reproducibility)
# ---------------------------------------------------------------------------
METHODOLOGY_CONTEXT = """
Three-stage empirical research pipeline for Drivers of U.S. Outdoor Recreation Industry Growth (2012–2025):
Stage 1: Data Acquisition & Panel Construction (BEA ORSA outcomes + 43 predictors across Social, Political, Economic, Environmental domains -> Balanced N=50, T=14, n=700 panel; Tables A1–A2).
Stage 2: Multi-Tier Analytical Pipeline with four standalone method boxes — Tier 1 Predictive ML (Fig. A2; Tables A3–A4), Tier 2 TreeSHAP (Tables A5.1–A5.3; Policy Figs. 3–7), Tier 3A DoubleML (Fig. A3; Tables A6.1, A6.3; Policy Fig. 8, Table 2), and Tier 3B TWFE PanelOLS (Fig. A3; Tables A6.1–A6.2) — each connecting with its own flat solid color line (no gradients) to individual Stage 3 Key Empirical Findings.
Stage 3: Short-Run vs. Long-Run Drivers, Nonlinear Tipping Points, Public Parks & State OORs, Wildfire Smoke & Hazard Shocks.
""".strip()

FIGURE_CAPTION = (
    "Left-to-right three-stage academic workflow diagram on a pure white background with flat-color "
    "connecting lines extending directly from four individual Stage 2 analytical method boxes to "
    "individual Stage 3 Key Empirical Findings, with Table and Figure cross-references."
)


def load_api_env(env_path: Path | None = None) -> dict[str, str]:
    """Load workspace .env and normalize API key names expected by PaperBanana."""
    env_file = env_path or (PATHS.root / ".env")
    values = dotenv_values(env_file) if env_file.exists() else {}
    env = os.environ.copy()
    for k, v in values.items():
        if v is not None and k not in env:
            env[k] = v

    gemini_key = env.get("GOOGLE_API_KEY") or env.get("GEMINI_API_KEY")
    if gemini_key:
        env["GOOGLE_API_KEY"] = gemini_key
        env["GEMINI_API_KEY"] = gemini_key
    openai_key = env.get("OPENAI_API_KEY") or env.get("OPEN_AI_API_KEY")
    if openai_key:
        env["OPENAI_API_KEY"] = openai_key

    existing_pp = env.get("PYTHONPATH", "")
    pb_str = str(PAPERBANANA_DIR)
    env["PYTHONPATH"] = f"{pb_str}:{existing_pp}" if existing_pp else pb_str
    return env


def resolve_paperbanana_command() -> list[str]:
    if DEFAULT_PAPERBANANA_BIN.exists():
        return [str(DEFAULT_PAPERBANANA_BIN)]
    found = shutil.which("paperbanana")
    if found:
        return [found]
    pb_venv_py = PAPERBANANA_DIR / ".venv" / "bin" / "python"
    if pb_venv_py.exists():
        return [str(pb_venv_py), "-m", "paperbanana.cli"]
    raise FileNotFoundError(f"Could not locate PaperBanana CLI at {DEFAULT_PAPERBANANA_BIN}")


def generate_methodology_diagram_paperbanana(
    *,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    provider: str = "gemini",
    iterations: int = 3,
    aspect_ratio: str = "16:9",
    seed: int = SEED,
    keep_run_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Path]:
    """Invoke local PaperBanana CLI (read-only) to generate a raster diagram."""
    env = load_api_env()
    provider_norm = provider.lower().strip()
    if provider_norm == "gemini":
        vlm_provider, vlm_model = "gemini", "gemini-2.5-flash"
        img_provider, img_model = "google_imagen", "gemini-3-pro-image-preview"
    elif provider_norm == "openai":
        vlm_provider, vlm_model = "openai", "gpt-5.2"
        img_provider, img_model = "openai_imagen", "gpt-image-1.5"
    else:
        raise ValueError(f"Unsupported provider '{provider}'.")

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pb_cmd = resolve_paperbanana_command()

    with tempfile.TemporaryDirectory(prefix="paperbanana_orsa_") as tmpdir:
        tmp_path = Path(tmpdir)
        input_txt = tmp_path / "methodology_context.txt"
        input_txt.write_text(METHODOLOGY_CONTEXT, encoding="utf-8")
        run_out_dir = Path(keep_run_dir).resolve() if keep_run_dir else (tmp_path / "runs")
        run_out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            *pb_cmd,
            "generate",
            "--input",
            str(input_txt),
            "--caption",
            FIGURE_CAPTION,
            "--output",
            str(output_path),
            "--output-dir",
            str(run_out_dir),
            "--vlm-provider",
            vlm_provider,
            "--vlm-model",
            vlm_model,
            "--image-provider",
            img_provider,
            "--image-model",
            img_model,
            "--iterations",
            str(iterations),
            "--aspect-ratio",
            aspect_ratio,
            "--format",
            "png",
            "--seed",
            str(seed),
            "--verbose",
        ]
        if dry_run:
            cmd.append("--dry-run")

        res = subprocess.run(cmd, cwd=str(PAPERBANANA_DIR), env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"PaperBanana exited with code {res.returncode}:\n{res.stderr[-2000:]}")
        if dry_run:
            return {}
        final_candidates = sorted(run_out_dir.rglob("final_output.png"), key=lambda p: p.stat().st_mtime)
        if final_candidates:
            shutil.copy2(final_candidates[-1], output_path)
        return {"png": output_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Technical Appendix methodological workflow diagram.")
    parser.add_argument(
        "--engine",
        choices=("vector", "paperbanana"),
        default="vector",
        help="Rendering engine: 'vector' (default, exact flat-color routing + PNG/PDF/SVG) or 'paperbanana'.",
    )
    parser.add_argument("--provider", choices=("gemini", "openai"), default="gemini")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--keep-run-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    if args.engine == "vector":
        produced = render_vector_methodology_diagram(output_path=args.output, export_vector_formats=True)
    else:
        produced = generate_methodology_diagram_paperbanana(
            output_path=args.output,
            provider=args.provider,
            iterations=args.iterations,
            keep_run_dir=args.keep_run_dir,
            dry_run=args.dry_run,
        )

    for fmt, path in produced.items():
        print(f"{fmt}: {path} ({path.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
