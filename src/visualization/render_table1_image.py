"""Render Policy Report Table 1 as a publication-grade 7.5" x 3.5" graphic.

Typography specification:
- Title: Lato Bold
- Table headers, group subheaders, and body text: Merriweather (Regular & Bold)
- Footnote & source: Lato (gray, italicized labels / emphasis as appropriate)

Exports exact 7.50" x 3.50" PNG (300 DPI = 2250 x 1050 px), vector PDF, and SVG
to ``outputs/tables/table1_state_leaders.{png,pdf,svg}``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from src.config import PATHS

logger = logging.getLogger(__name__)

# Verified local font files on disk
LATO_BOLD_PATH = Path.home() / "Library/Fonts/Lato-Bold.ttf"
LATO_REGULAR_PATH = Path.home() / "Library/Fonts/Lato-Regular.ttf"
LATO_ITALIC_PATH = Path.home() / "Library/Fonts/Lato-Italic.ttf"
LATO_BOLD_ITALIC_PATH = Path.home() / "Library/Fonts/Lato-BoldItalic.ttf"

MERRI_DIR = Path("/usr/local/texlive/2023/texmf-dist/fonts/opentype/sorkin/merriweather")
MERRI_REGULAR_PATH = MERRI_DIR / "Merriweather-Regular.otf"
MERRI_BOLD_PATH = MERRI_DIR / "Merriweather-Bold.otf"

# USU / IORT Brand Palette
AGGIE_BLUE = "#0F2439"
HUNTER_GREEN = "#124734"
BURNT_TANGERINE = "#B85600"
CRIMSON = "#B8293D"
INK = "#1A1F24"
NOTE_GRAY = "#5A6570"
NOTE_LEAD_GRAY = "#47525C"
WHITE = "#FFFFFF"
ZEBRA_BG = "#F7F9FB"
GREEN_TINT = "#EEF5F1"
AMBER_TINT = "#FEF6EE"
RULE_GRAY = "#D6DFE7"

TABLE1_TOP5 = [
    ("Idaho (ID)", "Rocky Mountain", "$3.42B", "+4.93%", "3.24%", "34.2%", "No"),
    ("Tennessee (TN)", "Southeast", "$11.85B", "+4.51%", "2.64%", "26.9%", "Yes"),
    ("Utah (UT)", "Rocky Mountain", "$7.25B", "+4.23%", "2.96%", "35.7%", "Yes"),
    ("Alaska (AK)", "Far West", "$3.00B", "+4.16%", "5.31%", "12.0%", "No"),
    ("Colorado (CO)", "Rocky Mountain", "$14.16B", "+3.83%", "3.21%", "30.6%", "Yes"),
]

TABLE1_BOT5 = [
    ("Louisiana (LA)", "Southeast", "$7.66B", "−0.37%", "2.92%", "23.2%", "No"),
    ("West Virginia (WV)", "Southeast", "$1.77B", "+1.25%", "2.07%", "30.3%", "No"),
    ("Wyoming (WY)", "Rocky Mountain", "$1.77B", "+1.63%", "4.40%", "24.3%", "Yes"),
    ("Oklahoma (OK)", "Southwest", "$4.63B", "+1.65%", "2.20%", "32.6%", "No"),
    ("Connecticut (CT)", "New England", "$4.74B", "+1.67%", "1.62%", "33.7%", "Yes"),
]


def _load_fonts() -> dict[str, FontProperties]:
    """Load exact Lato and Merriweather font faces directly from disk."""
    paths = {
        "lato_bold": LATO_BOLD_PATH,
        "lato_reg": LATO_REGULAR_PATH,
        "lato_ital": LATO_ITALIC_PATH,
        "lato_bold_ital": LATO_BOLD_ITALIC_PATH,
        "merri_reg": MERRI_REGULAR_PATH,
        "merri_bold": MERRI_BOLD_PATH,
    }
    props: dict[str, FontProperties] = {}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Required font file missing: {p}")
        font_manager.fontManager.addfont(str(p))
        props[key] = FontProperties(fname=str(p))
    return props


def render_table1_image(
    output_stem: Path | None = None,
    *,
    dpi: int = 300,
) -> dict[str, Path]:
    """Render Policy Report Table 1 at exact 7.50 in x 3.50 in (PNG, PDF, SVG)."""
    fonts = _load_fonts()

    # Keep text as crisp vector outlines in SVG and standard embedded fonts in PDF
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["pdf.fonttype"] = 42

    fig_w, fig_h = 7.50, 3.50
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0.0, fig_w)
    ax.set_ylim(0.0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    x_left = 0.08
    x_right = 7.42
    table_w = x_right - x_left  # 7.34 in

    # -----------------------------------------------------------------------
    # 1. Title — Lato Bold (exact text requested)
    # -----------------------------------------------------------------------
    title_fp = fonts["lato_bold"].copy()
    title_fp.set_size(10.5)
    ax.text(
        x_left,
        3.40,
        "Table 1: Fastest-growing and slower-growing state outdoor recreation economies, 2012-2025.",
        ha="left",
        va="top",
        fontproperties=title_fp,
        color=AGGIE_BLUE,
        zorder=5,
    )

    # -----------------------------------------------------------------------
    # 2. Column Geometry (7 columns spanning 7.34 in)
    # -----------------------------------------------------------------------
    # (header_text, col_width, alignment, text_x_offset_from_col_edge)
    col_defs = [
        ("State", 1.56, "left"),
        ("Region", 1.24, "left"),
        ("2025 Output\n(2017 $)", 1.02, "right"),
        ("Avg. Annual\nGrowth", 0.98, "right"),
        ("2025 Share\nof GDP", 0.92, "right"),
        ("Core Rec\nShare", 0.78, "right"),
        ("Outdoor Office\n(2025)", 0.84, "center"),
    ]
    assert abs(sum(c[1] for c in col_defs) - table_w) < 1e-6

    col_bounds: list[tuple[float, float]] = []
    cx = x_left
    for _, cw, _ in col_defs:
        col_bounds.append((cx, cx + cw))
        cx += cw

    # -----------------------------------------------------------------------
    # 3. Header Band — Merriweather Bold (white on Aggie Blue)
    # -----------------------------------------------------------------------
    hdr_top = 3.16
    hdr_h = 0.34
    hdr_bot = hdr_top - hdr_h

    ax.add_patch(
        Rectangle((x_left, hdr_bot), table_w, hdr_h, facecolor=AGGIE_BLUE, edgecolor="none", zorder=2)
    )

    hdr_fp = fonts["merri_bold"].copy()
    hdr_fp.set_size(7.15)

    for (htxt, _, align), (x0, x1) in zip(col_defs, col_bounds, strict=False):
        if align == "left":
            tx = x0 + 0.08
        elif align == "right":
            tx = x1 - 0.08
        else:
            tx = (x0 + x1) / 2.0
        ax.text(
            tx,
            hdr_bot + hdr_h / 2.0,
            htxt,
            ha=align,
            va="center",
            fontproperties=hdr_fp,
            linespacing=1.18,
            color=WHITE,
            zorder=4,
        )

    # -----------------------------------------------------------------------
    # 4. Data Sections — Merriweather Regular & Merriweather Bold
    # -----------------------------------------------------------------------
    grp_fp = fonts["merri_bold"].copy()
    grp_fp.set_size(7.15)
    body_reg_fp = fonts["merri_reg"].copy()
    body_reg_fp.set_size(7.25)
    body_bold_fp = fonts["merri_bold"].copy()
    body_bold_fp.set_size(7.25)

    grp_h = 0.205
    row_h = 0.194
    curr_y = hdr_bot

    def _draw_group_banner(label: str, bg: str, fg: str, top_rule: bool = False) -> None:
        nonlocal curr_y
        y_bot = curr_y - grp_h
        ax.add_patch(Rectangle((x_left, y_bot), table_w, grp_h, facecolor=bg, edgecolor="none", zorder=2))
        if top_rule:
            ax.add_line(Line2D([x_left, x_right], [curr_y, curr_y], color=AGGIE_BLUE, lw=0.75, zorder=4))
        ax.add_line(Line2D([x_left, x_right], [y_bot, y_bot], color=RULE_GRAY, lw=0.55, zorder=4))
        ax.text(
            x_left + 0.08,
            y_bot + grp_h / 2.0,
            label,
            ha="left",
            va="center",
            fontproperties=grp_fp,
            color=fg,
            zorder=5,
        )
        curr_y = y_bot

    def _draw_state_rows(rows: list[tuple[str, ...]], is_top_group: bool, draw_closing_rule: bool = False) -> None:
        nonlocal curr_y
        for r_idx, vals in enumerate(rows):
            y_bot = curr_y - row_h
            bg = ZEBRA_BG if (r_idx % 2 == 1) else WHITE
            ax.add_patch(Rectangle((x_left, y_bot), table_w, row_h, facecolor=bg, edgecolor="none", zorder=2))

            is_last_row = r_idx == len(rows) - 1
            if is_last_row and draw_closing_rule:
                ax.add_line(Line2D([x_left, x_right], [y_bot, y_bot], color=AGGIE_BLUE, lw=1.25, zorder=5))
            elif not is_last_row:
                ax.add_line(Line2D([x_left, x_right], [y_bot, y_bot], color=RULE_GRAY, lw=0.45, zorder=4))

            for c_idx, (val, (_, _, align), (x0, x1)) in enumerate(zip(vals, col_defs, col_bounds, strict=False)):
                if align == "left":
                    tx = x0 + 0.08
                elif align == "right":
                    tx = x1 - 0.08
                else:
                    tx = (x0 + x1) / 2.0

                # Typography & semantic color hierarchy using Merriweather Bold as appropriate
                if c_idx == 0:
                    fp = body_bold_fp
                    col = INK
                elif c_idx == 3:
                    fp = body_bold_fp
                    if val.startswith("−") or val.startswith("-"):
                        col = CRIMSON
                    elif is_top_group:
                        col = HUNTER_GREEN
                    else:
                        col = INK
                elif c_idx == 6:
                    fp = body_bold_fp if val == "Yes" else body_reg_fp
                    col = HUNTER_GREEN if val == "Yes" else NOTE_GRAY
                else:
                    fp = body_reg_fp
                    col = INK

                ax.text(
                    tx,
                    y_bot + row_h / 2.0,
                    val,
                    ha=align,
                    va="center",
                    fontproperties=fp,
                    color=col,
                    zorder=5,
                )
            curr_y = y_bot

    _draw_group_banner("Top 5 Fastest-Growing States", GREEN_TINT, HUNTER_GREEN, top_rule=False)
    _draw_state_rows(TABLE1_TOP5, is_top_group=True, draw_closing_rule=False)
    _draw_group_banner("Bottom 5 Slower-Growing States", AMBER_TINT, BURNT_TANGERINE, top_rule=True)
    _draw_state_rows(TABLE1_BOT5, is_top_group=False, draw_closing_rule=True)

    # -----------------------------------------------------------------------
    # 5. Footnote & Source — Lato (gray, italicized lead-ins & notes)
    # -----------------------------------------------------------------------
    note_y = curr_y - 0.075
    note_ital_fp = fonts["lato_bold_ital"].copy()
    note_ital_fp.set_size(6.85)
    note_reg_fp = fonts["lato_reg"].copy()
    note_reg_fp.set_size(6.85)
    note_em_fp = fonts["lato_ital"].copy()
    note_em_fp.set_size(6.85)

    # Line 1: italicized "Note:" lead-in + regular gray Lato prose
    ax.text(
        x_left,
        note_y,
        "Note:",
        ha="left",
        va="top",
        fontproperties=note_ital_fp,
        color=NOTE_LEAD_GRAY,
        zorder=5,
    )
    ax.text(
        x_left + 0.285,
        note_y,
        "Economic output is expressed in inflation-adjusted 2017 billions. Avg. Annual Growth reflects each state's 2012–2025 annualized pace.",
        ha="left",
        va="top",
        fontproperties=note_reg_fp,
        color=NOTE_GRAY,
        zorder=5,
    )
    # Line 2: regular gray Lato prose
    ax.text(
        x_left,
        note_y - 0.122,
        "Core Rec Share denotes core outdoor activities and gear as a share of each state's total outdoor economy in 2025. Outdoor Office indicates a",
        ha="left",
        va="top",
        fontproperties=note_reg_fp,
        color=NOTE_GRAY,
        zorder=5,
    )
    # Line 3: completion + italicized "Source:" lead-in + italicized institutional source
    ax.text(
        x_left,
        note_y - 0.244,
        "formal state office by 2025 (24 states; 26 including IA & KY in 2026).",
        ha="left",
        va="top",
        fontproperties=note_reg_fp,
        color=NOTE_GRAY,
        zorder=5,
    )
    ax.text(
        x_left + 3.04,
        note_y - 0.244,
        "Source:",
        ha="left",
        va="top",
        fontproperties=note_ital_fp,
        color=NOTE_LEAD_GRAY,
        zorder=5,
    )
    ax.text(
        x_left + 3.395,
        note_y - 0.244,
        "Analysis of U.S. Bureau of Economic Analysis (ORSA & State GDP) data.",
        ha="left",
        va="top",
        fontproperties=note_em_fp,
        color=NOTE_GRAY,
        zorder=5,
    )

    stem = Path(output_stem) if output_stem else (PATHS.outputs_tables / "table1_state_leaders")
    stem.parent.mkdir(parents=True, exist_ok=True)

    produced: dict[str, Path] = {}
    png_path = stem.with_suffix(".png")
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches=None, facecolor=WHITE)
    produced["png"] = png_path

    # Export vector SVG and PDF as well (note: OTF Merriweather embeds cleanly via pdf.fonttype=3/42)
    svg_path = stem.with_suffix(".svg")
    fig.savefig(svg_path, format="svg", bbox_inches=None, facecolor=WHITE)
    produced["svg"] = svg_path

    pdf_path = stem.with_suffix(".pdf")
    try:
        fig.savefig(pdf_path, format="pdf", bbox_inches=None, facecolor=WHITE)
    except Exception:
        with matplotlib.rc_context({"pdf.fonttype": 3}):
            fig.savefig(pdf_path, format="pdf", bbox_inches=None, facecolor=WHITE)
    produced["pdf"] = pdf_path

    plt.close(fig)
    logger.info("Rendered Table 1 image (7.5 x 3.5 in) to %s (+ PDF/SVG).", png_path)
    return produced


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = render_table1_image()
    for fmt, p in out.items():
        print(f"{fmt}: {p} ({p.stat().st_size / 1024:.1f} KB)")
