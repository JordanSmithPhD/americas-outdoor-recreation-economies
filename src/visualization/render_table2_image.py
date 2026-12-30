"""Render Policy Report Table 2 as a publication-grade 7.5"-wide graphic.

Matches Table 1 (``render_table1_image.py``) identically in font families, font
sizes, line spacing, vertical cell padding, color tokens, and border rules, with
figure height determined directly by those typography and row-spacing specs:
- Title: Lato Bold (10.5 pt)
- Table headers and body text: Merriweather (Bold 7.15–7.25 pt, Regular 7.25 pt, Italic 7.25 pt)
- Footnote & source: Lato (gray, 6.85 pt, italicized lead-ins & source)

Exports exact 7.50"-wide PNG (300 DPI), vector PDF, and SVG to
``outputs/tables/table2_policy_and_wildfire_impacts.{png,pdf,svg}``.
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

# Verified local font files on disk (identical to Table 1)
LATO_BOLD_PATH = Path.home() / "Library/Fonts/Lato-Bold.ttf"
LATO_REGULAR_PATH = Path.home() / "Library/Fonts/Lato-Regular.ttf"
LATO_ITALIC_PATH = Path.home() / "Library/Fonts/Lato-Italic.ttf"
LATO_BOLD_ITALIC_PATH = Path.home() / "Library/Fonts/Lato-BoldItalic.ttf"

MERRI_DIR = Path("/usr/local/texlive/2023/texmf-dist/fonts/opentype/sorkin/merriweather")
MERRI_REGULAR_PATH = MERRI_DIR / "Merriweather-Regular.otf"
MERRI_BOLD_PATH = MERRI_DIR / "Merriweather-Bold.otf"
MERRI_ITALIC_PATH = MERRI_DIR / "Merriweather-Italic.otf"

# USU / IORT Brand Palette (identical to Table 1)
AGGIE_BLUE = "#0F2439"
HUNTER_GREEN = "#124734"
SKY_BLUE = "#1A6B9A"
BURNT_TANGERINE = "#B85600"
CRIMSON = "#B8293D"
INK = "#1A1F24"
NOTE_GRAY = "#5A6570"
NOTE_LEAD_GRAY = "#47525C"
WHITE = "#FFFFFF"
ZEBRA_BG = "#F7F9FB"
RULE_GRAY = "#D6DFE7"

# Exact Policy Report Table 2 content (4 rows)
# Tuple: (lever_text, effect_text, effect_color, meaning_text, maturity_text)
TABLE2_ROWS: list[tuple[str, str, str, str, str]] = [
    (
        "State & Local Parks Spending\n(+$50 per resident/year)",
        "+3.9%",
        HUNTER_GREEN,
        "Adds roughly +$57 per resident in annual outdoor economic output\n"
        "(~$1.15 return per $1 invested) by expanding durable trails, boat\n"
        "ramps, and park capacity.",
        "Well-established\nlong-term return",
    ),
    (
        "Dedicated State Office of\nOutdoor Recreation",
        "+3.4%",
        SKY_BLUE,
        "Points to higher output per resident in states with dedicated\n"
        "offices, though most launched in 2019–2024 and require capital\n"
        "backing to realize full gains.",
        "Promising early\nsignal (maturing)",
    ),
    (
        "Major Wildfire Burn Season\n(High burned acreage)",
        "−1.0%",
        BURNT_TANGERINE,
        "Creates a modest direct drag on state output and GDP\n"
        "share once emergency firefighting outlays and broad\n"
        "smoke plumes are separated.",
        "Modest loss",
    ),
    (
        "Wildfire Smoke & Unhealthy Air\n(+10 poor-air days/year)",
        "−13.9%",
        CRIMSON,
        "Inflicts the steepest environmental loss in the study, trimming\n"
        "outdoor recreation's share of state GDP by 0.54 percentage points.",
        "Well-established\nsevere loss",
    ),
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
        "merri_ital": MERRI_ITALIC_PATH,
    }
    props: dict[str, FontProperties] = {}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Required font file missing: {p}")
        font_manager.fontManager.addfont(str(p))
        props[key] = FontProperties(fname=str(p))
    return props


def render_table2_image(
    output_stem: Path | None = None,
    *,
    dpi: int = 300,
) -> dict[str, Path]:
    """Render Policy Report Table 2 at exact 7.50 in width with height derived from Table 1 spacing."""
    fonts = _load_fonts()

    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["pdf.fonttype"] = 42

    # -----------------------------------------------------------------------
    # Exact Vertical Spacing Spec Matched 1-to-1 with Table 1
    # -----------------------------------------------------------------------
    top_pad = 0.10          # Table 1: 3.50 - 3.40 = 0.10 in
    title_h = 0.35          # Two lines of 10.5 pt Lato Bold
    title_gap = 0.08        # Crisp breathing room above header band (matches Table 1)
    hdr_h = 0.34            # Exact Table 1 header band height
    base_row_h = 0.235      # Single-line baseline + Table 1 vertical padding for multi-line clarity
    extra_line_h = 0.148    # Comfortable leading per wrapped line at 7.25 pt Merriweather
    note_gap = 0.075        # Exact Table 1 gap below closing rule
    note_line_step = 0.122  # Exact Table 1 gray Lato 6.85 pt line spacing
    note_lines = 2          # Two crisp lines for Table 2 note + source
    note_block_h = note_lines * note_line_step + 0.02
    bottom_pad = 0.095      # Clean bottom margin matching Table 1

    row_heights = [
        base_row_h + (max(cell.count("\n") + 1 for cell in (r[0], r[1], r[3], r[4])) - 1) * extra_line_h
        for r in TABLE2_ROWS
    ]

    fig_w = 7.50
    fig_h = round(
        top_pad + title_h + title_gap + hdr_h + sum(row_heights) + note_gap + note_block_h + bottom_pad,
        2,
    )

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
    # 1. Title — Lato Bold (10.5 pt, identical to Table 1)
    # -----------------------------------------------------------------------
    title_fp = fonts["lato_bold"].copy()
    title_fp.set_size(10.5)
    title_y = fig_h - top_pad
    ax.text(
        x_left,
        title_y,
        "Table 2: Estimated impact of state policy levers and wildfire shocks\n"
        "on outdoor output per resident, 2013-2025.",
        ha="left",
        va="top",
        fontproperties=title_fp,
        linespacing=1.22,
        color=AGGIE_BLUE,
        zorder=5,
    )

    # -----------------------------------------------------------------------
    # 2. Column Geometry (4 columns spanning exact 7.34 in)
    # -----------------------------------------------------------------------
    col_defs = [
        ("State Lever or\nEnvironmental Shock", 1.74, "left"),
        ("Estimated Effect on\nOutput per Resident", 1.12, "center"),
        ("Practical Economic Meaning", 3.44, "left"),
        ("Evidence Maturity", 1.04, "left"),
    ]
    assert abs(sum(c[1] for c in col_defs) - table_w) < 1e-6

    col_bounds: list[tuple[float, float]] = []
    cx = x_left
    for _, cw, _ in col_defs:
        col_bounds.append((cx, cx + cw))
        cx += cw

    # -----------------------------------------------------------------------
    # 3. Header Band — Merriweather Bold (7.15 pt, white on Aggie Blue)
    # -----------------------------------------------------------------------
    hdr_top = title_y - title_h - title_gap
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
    # 4. Data Rows — Merriweather (7.25 pt, identical to Table 1)
    # -----------------------------------------------------------------------
    body_reg_fp = fonts["merri_reg"].copy()
    body_reg_fp.set_size(7.25)
    body_bold_fp = fonts["merri_bold"].copy()
    body_bold_fp.set_size(7.25)
    body_ital_fp = fonts["merri_ital"].copy()
    body_ital_fp.set_size(7.25)

    curr_y = hdr_bot
    for r_idx, ((lever, effect, eff_col, meaning, maturity), rh) in enumerate(zip(TABLE2_ROWS, row_heights, strict=False)):
        y_bot = curr_y - rh
        bg = ZEBRA_BG if (r_idx % 2 == 1) else WHITE
        ax.add_patch(Rectangle((x_left, y_bot), table_w, rh, facecolor=bg, edgecolor="none", zorder=2))

        is_last = r_idx == len(TABLE2_ROWS) - 1
        if is_last:
            ax.add_line(Line2D([x_left, x_right], [y_bot, y_bot], color=AGGIE_BLUE, lw=1.25, zorder=5))
        else:
            ax.add_line(Line2D([x_left, x_right], [y_bot, y_bot], color=RULE_GRAY, lw=0.45, zorder=4))

        cell_specs = [
            (lever, body_bold_fp, INK, "left"),
            (effect, body_bold_fp, eff_col, "center"),
            (meaning, body_reg_fp, INK, "left"),
            (maturity, body_ital_fp, AGGIE_BLUE, "left"),
        ]
        for (txt, fp, col, align), (x0, x1) in zip(cell_specs, col_bounds, strict=False):
            if align == "left":
                tx = x0 + 0.08
            elif align == "right":
                tx = x1 - 0.08
            else:
                tx = (x0 + x1) / 2.0
            ax.text(
                tx,
                y_bot + rh / 2.0,
                txt,
                ha=align,
                va="center",
                fontproperties=fp,
                linespacing=1.35,
                color=col,
                parse_math=False,
                zorder=5,
            )
        curr_y = y_bot

    # -----------------------------------------------------------------------
    # 5. Footnote & Source — Lato (gray 6.85 pt, identical to Table 1)
    # -----------------------------------------------------------------------
    note_y = curr_y - note_gap
    note_ital_fp = fonts["lato_bold_ital"].copy()
    note_ital_fp.set_size(6.85)
    note_reg_fp = fonts["lato_reg"].copy()
    note_reg_fp.set_size(6.85)
    note_em_fp = fonts["lato_ital"].copy()
    note_em_fp.set_size(6.85)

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
        "Estimates isolate each factor from differences in state income, population, public lands, climate, and national trends across all",
        ha="left",
        va="top",
        fontproperties=note_reg_fp,
        color=NOTE_GRAY,
        zorder=5,
    )
    ax.text(
        x_left,
        note_y - note_line_step,
        "50 states (2013–2025). See Technical Appendix for estimation details.",
        ha="left",
        va="top",
        fontproperties=note_reg_fp,
        color=NOTE_GRAY,
        zorder=5,
    )
    ax.text(
        x_left + 3.04,
        note_y - note_line_step,
        "Source:",
        ha="left",
        va="top",
        fontproperties=note_ital_fp,
        color=NOTE_LEAD_GRAY,
        zorder=5,
    )
    ax.text(
        x_left + 3.395,
        note_y - note_line_step,
        "Analysis of BEA (ORSA), U.S. Census Bureau, EPA, and NIFC data.",
        ha="left",
        va="top",
        fontproperties=note_em_fp,
        color=NOTE_GRAY,
        zorder=5,
    )

    stem = Path(output_stem) if output_stem else (PATHS.outputs_tables / "table2_policy_and_wildfire_impacts")
    stem.parent.mkdir(parents=True, exist_ok=True)

    produced: dict[str, Path] = {}
    png_path = stem.with_suffix(".png")
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches=None, facecolor=WHITE)
    produced["png"] = png_path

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
    logger.info("Rendered Table 2 image (%.2f x %.2f in) to %s (+ PDF/SVG).", fig_w, fig_h, png_path)
    return produced


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = render_table2_image()
    for fmt, p in out.items():
        print(f"{fmt}: {p} ({p.stat().st_size / 1024:.1f} KB)")
