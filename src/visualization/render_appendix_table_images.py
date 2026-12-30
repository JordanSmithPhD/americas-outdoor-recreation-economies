"""Render all 10 Technical Appendix tables as publication-grade 7.5"-wide graphics.

Matches Policy Report Tables 1 & 2 (``render_table1_image.py``,
``render_table2_image.py``) identically in font families, font sizes, row
spacing, vertical cell padding, color palette, and border rules:
- Title: Lato Bold (10.5 pt, Aggie Blue)
- Column headers: Merriweather Bold (7.15 pt, white on Aggie Blue)
- Table body: Merriweather Regular / Bold / Italic (7.25 pt)
- Footnote: Lato (gray, 6.85 pt, italicized ``Note:`` lead-in; no ``Source:`` line)

Width is fixed at exact 7.50" (2250 px at 300 DPI) and height is derived
directly from the font and row-spacing specifications. Any table taller than
9.58" is automatically broken at a logical group boundary into two images, with
the second repeating the column header band and clearly labeled ``(continued)``.

Exports PNG (300 DPI), vector PDF, and vector SVG to
``outputs/tables/technical_appendix/``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from src.config import PATHS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Verified local font files on disk (identical to Policy Report Tables 1 & 2)
# ---------------------------------------------------------------------------
LATO_BOLD_PATH = Path.home() / "Library/Fonts/Lato-Bold.ttf"
LATO_REGULAR_PATH = Path.home() / "Library/Fonts/Lato-Regular.ttf"
LATO_ITALIC_PATH = Path.home() / "Library/Fonts/Lato-Italic.ttf"
LATO_BOLD_ITALIC_PATH = Path.home() / "Library/Fonts/Lato-BoldItalic.ttf"

MERRI_DIR = Path("/usr/local/texlive/2023/texmf-dist/fonts/opentype/sorkin/merriweather")
MERRI_REGULAR_PATH = MERRI_DIR / "Merriweather-Regular.otf"
MERRI_BOLD_PATH = MERRI_DIR / "Merriweather-Bold.otf"
MERRI_ITALIC_PATH = MERRI_DIR / "Merriweather-Italic.otf"
MERRI_BOLD_ITALIC_PATH = MERRI_DIR / "Merriweather-BoldItalic.otf"

# ---------------------------------------------------------------------------
# USU / IORT Brand Palette (identical to Policy Report Tables 1 & 2)
# ---------------------------------------------------------------------------
AGGIE_BLUE = "#0F2439"
HUNTER_GREEN = "#124734"
SKY_BLUE = "#1A6B9A"
BURNT_TANGERINE = "#B85600"
CRIMSON = "#B8293D"
INK = "#1A1F24"
MUTED_INK = "#64707C"
NOTE_GRAY = "#5A6570"
NOTE_LEAD_GRAY = "#47525C"
WHITE = "#FFFFFF"
ZEBRA_BG = "#F7F9FB"
SUMMARY_BG = "#EEF3F8"
GREEN_TINT = "#EEF5F1"
BLUE_TINT = "#EEF4F9"
AMBER_TINT = "#FEF6EE"
SLATE_TINT = "#F0F3F6"
RULE_GRAY = "#D6DFE7"
GROUP_RULE_GRAY = "#9EB0C0"

# ---------------------------------------------------------------------------
# Layout & Vertical Spacing Constants (exact match to Tables 1 & 2)
# ---------------------------------------------------------------------------
FIG_W = 7.50
MAX_HEIGHT_IN = 9.58
X_LEFT = 0.08
X_RIGHT = 7.42
TABLE_W = X_RIGHT - X_LEFT  # 7.34 in
CELL_PAD = 0.075  # horizontal padding inside each cell edge (matches Table 1/2 0.08")

TOP_PAD = 0.10
TITLE_LINE_H = 0.175     # 1 line -> 0.175 in; 2 lines -> 0.35 in (exact match to Table 2)
TITLE_GAP = 0.08         # crisp gap below title above header band (exact match to Table 2)
HDR_H_2LINE = 0.34       # exact Table 1 & 2 header band height
HDR_H_1LINE = 0.28       # clean single-line header band height
GRP_H = 0.205            # exact Table 1 tinted group banner height
ROW_H_1LINE = 0.194      # exact Table 1 single-line row height (7.25 pt Merriweather + 0.093" pad)
EXTRA_LINE_H = 0.126     # crisp 1.25x line step per wrapped line preserving Table 1 cell padding
COEF_SE_ROW_H = 0.305    # crisp 2-line stacked coef / (SE) row height (Table A6.2)
NOTE_GAP = 0.075         # exact Table 1 & 2 gap below closing rule
NOTE_LINE_STEP = 0.122   # exact Table 1 & 2 gray Lato 6.85 pt line spacing
BOTTOM_PAD = 0.095       # exact Table 1 & 2 bottom margin


def _assert_glyphs_present(text: str, fp: FontProperties) -> None:
    """Verify every non-whitespace character in ``text`` exists in the font cmap."""
    from matplotlib.ft2font import FT2Font

    ft = FT2Font(str(fp.get_file()))
    cmap = ft.get_charmap()
    missing = sorted({ch for ch in text if not ch.isspace() and ord(ch) not in cmap})
    if missing:
        raise ValueError(
            f"Missing glyph(s) {missing} in font {Path(str(fp.get_file())).name} for text: {text!r}"
        )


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
        "merri_bold_ital": MERRI_BOLD_ITALIC_PATH,
    }
    props: dict[str, FontProperties] = {}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Required font file missing: {p}")
        font_manager.fontManager.addfont(str(p))
        props[key] = FontProperties(fname=str(p))
    return props


class TextMeasurer:
    """Exact rendered text-width measurer (in inches) using Matplotlib Agg."""

    def __init__(self, dpi: int = 300) -> None:
        self.dpi = dpi
        self._fig = plt.Figure(figsize=(FIG_W, 2.0), dpi=dpi)
        self._canvas = FigureCanvasAgg(self._fig)
        self._canvas.draw()
        self._renderer = self._canvas.get_renderer()
        self._cache: dict[tuple[str, str, float], float] = {}

    def width_in(self, text: str, fp: FontProperties) -> float:
        """Return exact rendered width of single-line ``text`` in inches."""
        key = (text, str(fp.get_file()), float(fp.get_size()))
        if key in self._cache:
            return self._cache[key]
        t = self._fig.text(0.0, 0.0, text, fontproperties=fp, parse_math=False)
        bbox = t.get_window_extent(renderer=self._renderer)
        w_in = float(bbox.width) / self.dpi
        t.remove()
        self._cache[key] = w_in
        return w_in

    def wrap_lines(self, text: str, fp: FontProperties, max_w_in: float) -> list[str]:
        """Word-wrap ``text`` into lines guaranteed <= ``max_w_in`` inches."""
        if not text:
            return [""]
        out: list[str] = []
        for para in text.split("\n"):
            words = para.split()
            if not words:
                out.append("")
                continue
            cur = words[0]
            for word in words[1:]:
                cand = f"{cur} {word}"
                if self.width_in(cand, fp) <= max_w_in:
                    cur = cand
                else:
                    out.append(cur)
                    cur = word
            out.append(cur)
        return out


# ---------------------------------------------------------------------------
# Text sanitization & markdown table parsing
# ---------------------------------------------------------------------------
def _clean_md_cell(raw: str) -> str:
    """Convert Markdown/LaTeX cell markup to clean Unicode typography."""
    s = raw.strip()
    # Strip markdown bold/code wrappers
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = s.replace("`", "")
    # Replace common math tokens
    s = s.replace("$\\rho$", "r").replace("$p$", "p").replace("$N$", "N")
    s = s.replace("$R^2$", "R²").replace("$F$", "F")
    # Convert dashes cleanly
    s = s.replace("---", "—")
    s = s.replace("--", "–")
    # Convert ASCII hyphen before numbers to typographic minus sign (−)
    s = re.sub(r"(?<=[\s(\[,])-(?=\d)", "−", s)
    s = re.sub(r"^-(?=\d)", "−", s)
    return s


def parse_appendix_markdown_tables(md_path: Path) -> list[tuple[list[str], list[list[str]]]]:
    """Parse all 10 Markdown pipe tables from ``technical_appendix.md`` in order."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    raw_tables: list[list[str]] = []
    cur: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            cur.append(s)
        elif cur:
            raw_tables.append(cur)
            cur = []
    if cur:
        raw_tables.append(cur)

    parsed: list[tuple[list[str], list[list[str]]]] = []
    for block in raw_tables:
        header = [_clean_md_cell(c) for c in block[0].strip("|").split("|")]
        rows = [
            [_clean_md_cell(c) for c in ln.strip("|").split("|")]
            for ln in block[2:]  # skip separator row
        ]
        parsed.append((header, rows))
    return parsed


# ---------------------------------------------------------------------------
# Styled cell & table configuration dataclasses
# ---------------------------------------------------------------------------
@dataclass
class CellStyle:
    font_key: str = "merri_reg"
    color: str = INK
    align: str | None = None
    linespacing: float = 1.32


@dataclass
class ColDef:
    header: str
    width: float
    align: str  # "left", "right", "center"


@dataclass
class PreparedRow:
    cells: list[str]
    styles: list[CellStyle]
    height: float
    group_key: str = ""
    top_rule_color: str | None = None
    top_rule_lw: float = 0.0
    bg_override: str | None = None
    linespacing_override: float | None = None
    is_banner: bool = False
    banner_label: str = ""
    banner_fg: str = AGGIE_BLUE


@dataclass
class NoteRun:
    text: str
    font_key: str  # "lato_bold_ital", "lato_reg", "lato_ital"
    color: str


@dataclass
class TableConfig:
    table_id: str         # e.g. "Table A1"
    slug: str             # e.g. "table_a1_variable_registry"
    title_rest: str       # e.g. "Complete registry of all 59 panel variables..."
    col_defs: list[ColDef]
    note_text: str        # prose after "Note:"
    source_text: str      # prose after "Source:"
    group_col: int | None = None
    banner_from_raw_col: int | None = None  # hoist raw column into Table 1-style group banners
    banner_meta: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    compact_two_line_se: bool = False  # for Table A6.2 stacked coef / (SE)
    summary_tail_rows: int = 0         # for Table A6.2 bottom summary rows
    header_height: float = HDR_H_2LINE
    cell_pad: float = CELL_PAD
    table_index: int = 0               # 0-based index into parsed markdown tables
    extra_col_wrap: dict[int, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Semantic per-table row preparation & styling
# ---------------------------------------------------------------------------
def _parse_leading_rmse(val: str) -> float | None:
    """Extract numeric RMSE from strings like '4.22 (0.831)'."""
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*\(", val)
    return float(m.group(1)) if m else None


def _is_significant(val: str) -> tuple[bool, bool]:
    """Return (is_sig, is_positive) for coefficient strings with */**/***."""
    if "*" not in val:
        return (False, True)
    stripped = val.strip()
    is_neg = stripped.startswith("−") or stripped.startswith("-")
    return (True, not is_neg)


def _prepare_rows_for_table(
    cfg: TableConfig,
    raw_rows: list[list[str]],
    fonts: dict[str, FontProperties],
    measurer: TextMeasurer,
) -> list[PreparedRow]:
    """Wrap cell text using exact font metrics and assign semantic styles."""
    fp_cache: dict[str, FontProperties] = {}
    for k in ("merri_reg", "merri_bold", "merri_ital", "merri_bold_ital"):
        fp = fonts[k].copy()
        fp.set_size(7.25)
        fp_cache[k] = fp

    # Precompute best (lowest RMSE) model per Target Outcome & CV column for Table A3
    a3_best: dict[tuple[str, int], float] = {}
    if cfg.table_id == "Table A3":
        for row in raw_rows:
            outcome = row[0]
            for c_idx in range(2, 6):
                rmse = _parse_leading_rmse(row[c_idx])
                if rmse is not None:
                    k = (outcome, c_idx)
                    if k not in a3_best or rmse < a3_best[k]:
                        a3_best[k] = rmse

    n_rows = len(raw_rows)
    prepared: list[PreparedRow] = []
    prev_group: str | None = None

    for r_idx, raw_row in enumerate(raw_rows):
        is_summary = cfg.summary_tail_rows > 0 and r_idx >= (n_rows - cfg.summary_tail_rows)

        # Optionally hoist a grouping column into Table 1-style tinted subheader banners
        if cfg.banner_from_raw_col is not None and not is_summary:
            b_key = raw_row[cfg.banner_from_raw_col]
            row = [v for i, v in enumerate(raw_row) if i != cfg.banner_from_raw_col]
            if b_key != prev_group:
                b_label, b_bg, b_fg = cfg.banner_meta.get(b_key, (b_key, SLATE_TINT, AGGIE_BLUE))
                prepared.append(
                    PreparedRow(
                        cells=[],
                        styles=[],
                        height=GRP_H,
                        group_key=b_key,
                        top_rule_color=AGGIE_BLUE if len(prepared) > 0 else None,
                        top_rule_lw=0.75 if len(prepared) > 0 else 0.0,
                        bg_override=b_bg,
                        is_banner=True,
                        banner_label=b_label,
                        banner_fg=b_fg,
                    )
                )
            group_key = b_key
            is_group_start = False  # handled by the banner above
        else:
            row = raw_row
            group_key = row[cfg.group_col] if (cfg.group_col is not None and not is_summary) else ""
            is_group_start = (cfg.group_col is not None) and (group_key != prev_group) and (not is_summary)

        wrapped_cells: list[str] = []
        styles: list[CellStyle] = []
        max_lines = 1

        for c_idx, (val, col_def) in enumerate(zip(row, cfg.col_defs, strict=False)):
            txt = val
            st = CellStyle(font_key="merri_reg", color=INK)

            # ---- Per-table typography & semantic color accents ----
            if cfg.table_id == "Table A1":
                # After hoisting Role/Domain into banners: 0=Variable, 1=Unit, 2=Direction, 3=Source
                if c_idx == 0:
                    st.font_key = "merri_bold"
                elif c_idx == 2:
                    if "Positive" in txt:
                        st.font_key = "merri_bold"
                        st.color = HUNTER_GREEN
                    elif "Negative" in txt:
                        st.font_key = "merri_bold"
                        st.color = CRIMSON
                    elif "Ambiguous" in txt:
                        st.font_key = "merri_bold"
                        st.color = BURNT_TANGERINE
                    else:
                        st.color = NOTE_GRAY

            elif cfg.table_id == "Table A2":
                if c_idx == 0:
                    st.font_key = "merri_bold"
                elif c_idx == 3:
                    st.font_key = "merri_bold"
                    st.color = BURNT_TANGERINE if ("14.3%" in txt or "8.0%" in txt) else INK

            elif cfg.table_id == "Table A3":
                if c_idx == 0:
                    st.font_key = "merri_bold" if is_group_start else "merri_reg"
                    st.color = INK if is_group_start else MUTED_INK
                elif c_idx == 1:
                    st.font_key = "merri_bold" if txt == "Elastic Net FE" else "merri_reg"
                elif c_idx >= 2:
                    rmse = _parse_leading_rmse(txt)
                    if rmse is not None and abs(rmse - a3_best.get((row[0], c_idx), -1.0)) < 1e-9:
                        st.font_key = "merri_bold"
                        st.color = HUNTER_GREEN
                    elif txt == "—":
                        st.color = NOTE_GRAY

            elif cfg.table_id == "Table A4":
                if c_idx == 0:
                    st.font_key = "merri_bold"
                elif c_idx in (1, 2):
                    st.font_key = "merri_bold"
                    st.color = AGGIE_BLUE

            elif cfg.table_id == "Table A5.1":
                if c_idx == 0:
                    st.font_key = "merri_bold"
                elif c_idx == 1:
                    st.font_key = "merri_ital"
                    st.color = AGGIE_BLUE
                elif c_idx >= 2:
                    # Bold the dominant domain share on each row
                    vals_pct = [float(x.rstrip("%")) for x in row[2:]]
                    cur_v = float(txt.rstrip("%"))
                    if abs(cur_v - max(vals_pct)) < 1e-9:
                        st.font_key = "merri_bold"
                        st.color = HUNTER_GREEN if c_idx == 3 else AGGIE_BLUE

            elif cfg.table_id == "Table A5.2":
                if c_idx == 0:
                    st.font_key = "merri_bold"
                    st.color = AGGIE_BLUE
                elif c_idx in (2, 4):
                    st.font_key = "merri_bold"
                    if "(+" in txt:
                        st.color = HUNTER_GREEN
                    elif "(−" in txt:
                        st.color = CRIMSON
                    else:
                        st.color = INK

            elif cfg.table_id == "Table A5.3":
                if c_idx == 0 or c_idx in (2, 4):
                    st.font_key = "merri_bold"
                    st.color = AGGIE_BLUE

            elif cfg.table_id == "Table A6.1":
                if c_idx == 0:
                    st.font_key = "merri_bold" if is_group_start else "merri_reg"
                    st.color = INK if is_group_start else MUTED_INK
                elif c_idx == 1:
                    st.font_key = "merri_reg"
                elif c_idx in (2, 3):
                    if txt == "—":
                        st.color = NOTE_GRAY
                    else:
                        sig, pos = _is_significant(txt)
                        if sig:
                            st.font_key = "merri_bold"
                            st.color = HUNTER_GREEN if pos else CRIMSON

            elif cfg.table_id == "Table A6.2":
                if is_summary:
                    st.font_key = "merri_bold"
                    st.color = AGGIE_BLUE
                elif c_idx == 0:
                    st.font_key = "merri_bold" if any("*" in v for v in row[1:]) else "merri_reg"
                else:
                    # Format "+0.030** (0.011)" -> "+0.030**\n(0.011)"
                    if " (" in txt and txt.endswith(")"):
                        coef_part, se_part = txt.split(" (", 1)
                        txt = f"{coef_part}\n({se_part}"
                    sig, pos = _is_significant(txt)
                    if sig:
                        st.font_key = "merri_bold"
                        st.color = HUNTER_GREEN if pos else CRIMSON

            elif cfg.table_id == "Table A6.3":
                if c_idx == 0:
                    st.font_key = "merri_bold" if is_group_start else "merri_reg"
                    st.color = INK if is_group_start else MUTED_INK
                    # Break long lever parentheticals cleanly onto line 2 (matching Table 2)
                    if " (+" in txt and measurer.width_in(txt, fp_cache[st.font_key]) > (col_def.width - 2.0 * cfg.cell_pad):
                        txt = txt.replace(" (+", "\n(+", 1)
                elif c_idx == 1:
                    st.font_key = "merri_reg"

            # ---- Exact-metric wrapping inside column inner width ----
            inner_w = col_def.width - 2.0 * cfg.cell_pad
            if c_idx in cfg.extra_col_wrap:
                inner_w = cfg.extra_col_wrap[c_idx]
            if "\n" in txt:
                lines = []
                for seg in txt.split("\n"):
                    lines.extend(measurer.wrap_lines(seg, fp_cache[st.font_key], inner_w))
            else:
                lines = measurer.wrap_lines(txt, fp_cache[st.font_key], inner_w)

            wrapped_cells.append("\n".join(lines))
            styles.append(st)
            max_lines = max(max_lines, len(lines))

        # Compute exact row height using Tables 1 & 2 specifications
        if cfg.compact_two_line_se and not is_summary and max_lines == 2:
            rh = COEF_SE_ROW_H
            ls_override = 1.18
        elif max_lines == 1:
            rh = ROW_H_1LINE
            ls_override = None
        else:
            rh = ROW_H_1LINE + (max_lines - 1) * EXTRA_LINE_H
            ls_override = 1.28

        # Group separator rules & summary block styling
        top_rule_color: str | None = None
        top_rule_lw = 0.0
        bg_override: str | None = None
        if is_summary:
            bg_override = SUMMARY_BG
            if r_idx == (n_rows - cfg.summary_tail_rows):
                top_rule_color = AGGIE_BLUE
                top_rule_lw = 0.85
        elif r_idx > 0 and is_group_start:
            top_rule_color = GROUP_RULE_GRAY
            top_rule_lw = 0.70

        prepared.append(
            PreparedRow(
                cells=wrapped_cells,
                styles=styles,
                height=rh,
                group_key=group_key,
                top_rule_color=top_rule_color,
                top_rule_lw=top_rule_lw,
                bg_override=bg_override,
                linespacing_override=ls_override,
            )
        )
        if not is_summary:
            prev_group = group_key

    return prepared


# ---------------------------------------------------------------------------
# Rich inline-styled gray Lato footnote layout
# ---------------------------------------------------------------------------
def _layout_note_lines(
    runs: list[NoteRun],
    fonts: dict[str, FontProperties],
    measurer: TextMeasurer,
    max_w: float,
) -> list[list[tuple[str, str, str, float]]]:
    """Lay out mixed bold-italic / regular / italic Lato runs into wrapped lines.

    Returns a list of lines; each line is a list of ``(text, font_key, color, x_offset)``.
    """
    fp_map: dict[str, FontProperties] = {}
    for k in ("lato_bold_ital", "lato_reg", "lato_ital"):
        fp = fonts[k].copy()
        fp.set_size(6.85)
        fp_map[k] = fp

    # Tokenize each run into word tokens (preserving explicit spacer runs)
    tokens: list[tuple[str, str, str, bool]] = []  # (word, font_key, color, is_gap)
    for run in runs:
        if run.text == "  ":
            tokens.append(("   ", run.font_key, run.color, True))
            continue
        words = run.text.split()
        for w in words:
            tokens.append((w, run.font_key, run.color, False))

    lines: list[list[tuple[str, str, str, float]]] = []
    cur_line: list[tuple[str, str, str, float]] = []
    cur_x = 0.0
    space_w = measurer.width_in(" ", fp_map["lato_reg"])

    for word, fk, col, is_gap in tokens:
        if is_gap:
            gap_w = 0.14
            if cur_line and cur_x + gap_w <= max_w:
                cur_x += gap_w
            continue

        w_in = measurer.width_in(word, fp_map[fk])
        # Determine preceding space (none at start of line, slight extra after Note:/Source:)
        if not cur_line:
            lead = 0.0
        else:
            prev_word = cur_line[-1][0]
            lead = 0.055 if prev_word in ("Note:", "Source:") else space_w

        if cur_line and (cur_x + lead + w_in > max_w):
            lines.append(cur_line)
            cur_line = [(word, fk, col, 0.0)]
            cur_x = w_in
        else:
            cur_x += lead
            # Merge adjacent tokens with identical font_key & color when normal space
            if cur_line and cur_line[-1][1] == fk and cur_line[-1][2] == col and lead == space_w:
                prev_txt, _, _, prev_x = cur_line[-1]
                merged = f"{prev_txt} {word}"
                cur_line[-1] = (merged, fk, col, prev_x)
                cur_x = prev_x + measurer.width_in(merged, fp_map[fk])
            else:
                cur_line.append((word, fk, col, cur_x))
                cur_x += w_in

    if cur_line:
        lines.append(cur_line)
    return lines


def _compute_image_height(
    title_lines: list[str],
    hdr_h: float,
    rows: list[PreparedRow],
    note_lines_count: int,
) -> float:
    """Compute exact figure height in inches from typography & row-spacing specs."""
    title_h = TITLE_LINE_H * len(title_lines)
    note_block_h = note_lines_count * NOTE_LINE_STEP + 0.025 if note_lines_count > 0 else 0.0
    total = (
        TOP_PAD
        + title_h
        + TITLE_GAP
        + hdr_h
        + sum(r.height for r in rows)
        + (NOTE_GAP + note_block_h if note_lines_count > 0 else 0.0)
        + BOTTOM_PAD
    )
    return round(total, 2)


# ---------------------------------------------------------------------------
# Automatic split logic for tables > 9.58"
# ---------------------------------------------------------------------------
def _choose_split_index(
    rows: list[PreparedRow],
    chrome_p1: float,
    chrome_p2: float,
    prefer_group_boundary: bool,
) -> int:
    """Pick optimal split index so BOTH Part 1 and Part 2 are strictly <= MAX_HEIGHT_IN."""
    n = len(rows)
    heights = [r.height for r in rows]
    prefix = [0.0] * (n + 1)
    for i in range(n):
        prefix[i + 1] = prefix[i] + heights[i]
    total_data = prefix[n]

    # Collect valid split indices (1 .. n-1) where both parts <= MAX_HEIGHT_IN
    valid_group: list[int] = []
    valid_any: list[int] = []
    for k in range(1, n):
        # Never leave a group banner orphaned at the very bottom of Part 1
        if rows[k - 1].is_banner:
            continue
        # If splitting mid-bannered-group, Part 2 gets a repeated "(continued)" banner
        mid_banner_split = (not rows[k].is_banner) and any(r.is_banner for r in rows[:k])
        extra_p2 = GRP_H if mid_banner_split else 0.0
        h1 = round(chrome_p1 + prefix[k], 2)
        h2 = round(chrome_p2 + extra_p2 + (total_data - prefix[k]), 2)
        if h1 <= MAX_HEIGHT_IN and h2 <= MAX_HEIGHT_IN:
            valid_any.append(k)
            if prefer_group_boundary and rows[k].group_key != rows[k - 1].group_key:
                valid_group.append(k)

    candidates = valid_group if valid_group else valid_any
    if not candidates:
        raise RuntimeError(
            f"Table total data height ({total_data:.2f} in) cannot fit in 2 parts <= {MAX_HEIGHT_IN} in."
        )

    # Pick the candidate minimizing |h1 - h2| (clean visual balance across both pages)
    best_k = min(
        candidates,
        key=lambda k: abs((chrome_p1 + prefix[k]) - (chrome_p2 + (total_data - prefix[k]))),
    )
    return best_k


# ---------------------------------------------------------------------------
# Core single-image renderer (PNG + PDF + SVG)
# ---------------------------------------------------------------------------
def _render_single_table_panel(
    *,
    title: str,
    col_defs: list[ColDef],
    rows: list[PreparedRow],
    note_runs: list[NoteRun],
    hdr_h: float,
    cell_pad: float,
    output_stem: Path,
    fonts: dict[str, FontProperties],
    measurer: TextMeasurer,
    dpi: int = 300,
) -> tuple[float, dict[str, Path]]:
    """Render one table image (exact 7.50 in wide) and export PNG, PDF, SVG."""
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["pdf.fonttype"] = 42

    title_fp = fonts["lato_bold"].copy()
    title_fp.set_size(10.5)
    title_lines = measurer.wrap_lines(title, title_fp, TABLE_W)

    note_layout = _layout_note_lines(note_runs, fonts, measurer, TABLE_W) if note_runs else []
    fig_h = _compute_image_height(title_lines, hdr_h, rows, len(note_layout))

    fig, ax = plt.subplots(figsize=(FIG_W, fig_h), dpi=dpi)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    # 1. Title — Lato Bold 10.5 pt
    _assert_glyphs_present(title, title_fp)
    title_y = fig_h - TOP_PAD
    ax.text(
        X_LEFT,
        title_y,
        "\n".join(title_lines),
        ha="left",
        va="top",
        fontproperties=title_fp,
        linespacing=1.22,
        color=AGGIE_BLUE,
        parse_math=False,
        zorder=5,
    )

    # 2. Column bounds
    assert abs(sum(c.width for c in col_defs) - TABLE_W) < 1e-6, (
        f"Column widths sum to {sum(c.width for c in col_defs):.4f}, expected {TABLE_W:.4f}"
    )
    col_bounds: list[tuple[float, float]] = []
    cx = X_LEFT
    for c in col_defs:
        col_bounds.append((cx, cx + c.width))
        cx += c.width

    # 3. Header Band — Merriweather Bold 7.15 pt (white on Aggie Blue)
    title_h = TITLE_LINE_H * len(title_lines)
    hdr_top = title_y - title_h - TITLE_GAP
    hdr_bot = hdr_top - hdr_h

    ax.add_patch(
        Rectangle((X_LEFT, hdr_bot), TABLE_W, hdr_h, facecolor=AGGIE_BLUE, edgecolor="none", zorder=2)
    )
    hdr_fp = fonts["merri_bold"].copy()
    hdr_fp.set_size(7.15)

    for c_def, (x0, x1) in zip(col_defs, col_bounds, strict=False):
        _assert_glyphs_present(c_def.header, hdr_fp)
        for hline in c_def.header.split("\n"):
            hw = measurer.width_in(hline, hdr_fp)
            if hw > (c_def.width - 2.0 * cell_pad + 0.02):
                logger.warning("Header %r (%.2f in) tight for col %.2f in", hline, hw, c_def.width)
        if c_def.align == "left":
            tx = x0 + cell_pad
        elif c_def.align == "right":
            tx = x1 - cell_pad
        else:
            tx = (x0 + x1) / 2.0
        ax.text(
            tx,
            hdr_bot + hdr_h / 2.0,
            c_def.header,
            ha=c_def.align,
            va="center",
            fontproperties=hdr_fp,
            linespacing=1.18,
            color=WHITE,
            parse_math=False,
            zorder=4,
        )

    # 4. Data Rows — Merriweather 7.25 pt (+ Table 1-style group banners at 7.15 pt)
    body_fps: dict[str, FontProperties] = {}
    for k in ("merri_reg", "merri_bold", "merri_ital", "merri_bold_ital"):
        fp = fonts[k].copy()
        fp.set_size(7.25)
        body_fps[k] = fp
    grp_fp = fonts["merri_bold"].copy()
    grp_fp.set_size(7.15)

    curr_y = hdr_bot
    zebra_counter = 0
    for r_idx, row in enumerate(rows):
        y_bot = curr_y - row.height

        if row.is_banner:
            zebra_counter = 0
            ax.add_patch(
                Rectangle((X_LEFT, y_bot), TABLE_W, row.height, facecolor=row.bg_override or SLATE_TINT, edgecolor="none", zorder=2)
            )
            if r_idx > 0 and row.top_rule_color:
                ax.add_line(Line2D([X_LEFT, X_RIGHT], [curr_y, curr_y], color=row.top_rule_color, lw=row.top_rule_lw, zorder=5))
            ax.add_line(Line2D([X_LEFT, X_RIGHT], [y_bot, y_bot], color=RULE_GRAY, lw=0.55, zorder=4))
            _assert_glyphs_present(row.banner_label, grp_fp)
            ax.text(
                X_LEFT + cell_pad,
                y_bot + row.height / 2.0,
                row.banner_label,
                ha="left",
                va="center",
                fontproperties=grp_fp,
                color=row.banner_fg,
                parse_math=False,
                zorder=5,
            )
            curr_y = y_bot
            continue

        bg = row.bg_override if row.bg_override else (ZEBRA_BG if (zebra_counter % 2 == 1) else WHITE)
        zebra_counter += 1
        ax.add_patch(Rectangle((X_LEFT, y_bot), TABLE_W, row.height, facecolor=bg, edgecolor="none", zorder=2))

        # Optional group-boundary top rule (skip on first row of a panel right below header band)
        if r_idx > 0 and row.top_rule_color:
            ax.add_line(
                Line2D([X_LEFT, X_RIGHT], [curr_y, curr_y], color=row.top_rule_color, lw=row.top_rule_lw, zorder=5)
            )

        is_last = r_idx == len(rows) - 1
        next_is_banner = (not is_last) and rows[r_idx + 1].is_banner
        if is_last:
            ax.add_line(Line2D([X_LEFT, X_RIGHT], [y_bot, y_bot], color=AGGIE_BLUE, lw=1.25, zorder=5))
        elif not next_is_banner:
            ax.add_line(Line2D([X_LEFT, X_RIGHT], [y_bot, y_bot], color=RULE_GRAY, lw=0.45, zorder=4))

        for c_idx, (txt, st, c_def, (x0, x1)) in enumerate(zip(row.cells, row.styles, col_defs, col_bounds, strict=False)):
            align = st.align or c_def.align
            if align == "left":
                tx = x0 + cell_pad
            elif align == "right":
                tx = x1 - cell_pad
            else:
                tx = (x0 + x1) / 2.0

            # If this is the first row of a continued panel, bold group_col label cleanly
            fk = st.font_key
            col = st.color
            if r_idx == 0 and c_idx == 0 and col == MUTED_INK:
                fk = "merri_bold"
                col = INK

            _assert_glyphs_present(txt, body_fps[fk])
            ax.text(
                tx,
                y_bot + row.height / 2.0,
                txt,
                ha=align,
                va="center",
                fontproperties=body_fps[fk],
                linespacing=row.linespacing_override or st.linespacing,
                color=col,
                parse_math=False,
                zorder=5,
            )
        curr_y = y_bot

    # 5. Footnote & Source — Lato (gray 6.85 pt)
    if note_layout:
        note_fps: dict[str, FontProperties] = {}
        for k in ("lato_bold_ital", "lato_reg", "lato_ital"):
            fp = fonts[k].copy()
            fp.set_size(6.85)
            note_fps[k] = fp

        note_y = curr_y - NOTE_GAP
        for ln_idx, line_items in enumerate(note_layout):
            ly = note_y - ln_idx * NOTE_LINE_STEP
            for txt, fk, col, x_off in line_items:
                _assert_glyphs_present(txt, note_fps[fk])
                ax.text(
                    X_LEFT + x_off,
                    ly,
                    txt,
                    ha="left",
                    va="top",
                    fontproperties=note_fps[fk],
                    color=col,
                    parse_math=False,
                    zorder=5,
                )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    produced: dict[str, Path] = {}

    png_path = output_stem.with_suffix(".png")
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches=None, facecolor=WHITE)
    produced["png"] = png_path

    svg_path = output_stem.with_suffix(".svg")
    fig.savefig(svg_path, format="svg", bbox_inches=None, facecolor=WHITE)
    produced["svg"] = svg_path

    pdf_path = output_stem.with_suffix(".pdf")
    try:
        fig.savefig(pdf_path, format="pdf", bbox_inches=None, facecolor=WHITE)
    except Exception:
        with matplotlib.rc_context({"pdf.fonttype": 3}):
            fig.savefig(pdf_path, format="pdf", bbox_inches=None, facecolor=WHITE)
    produced["pdf"] = pdf_path

    plt.close(fig)
    return fig_h, produced


# ---------------------------------------------------------------------------
# All 10 Technical Appendix table specifications
# ---------------------------------------------------------------------------
def _build_table_configs() -> list[TableConfig]:
    """Return layout, title, and footnote specs for all 10 Technical Appendix tables."""
    return [
        TableConfig(
            table_id="Table A1",
            slug="table_a1_variable_registry",
            title_rest="Registry of all 59 panel variables, units, directions, and public sources.",
            table_index=0,
            group_col=None,
            banner_from_raw_col=1,
            banner_meta={
                "Identifier": ("Panel Identifiers (5 Variables)", SLATE_TINT, AGGIE_BLUE),
                "Primary Target": ("Primary Dependent Variables (8 Variables)", BLUE_TINT, SKY_BLUE),
                "Secondary Target": ("Secondary Dependent Variables (3 Variables)", BLUE_TINT, SKY_BLUE),
                "Social": ("Social Domain Predictors (11 Variables)", GREEN_TINT, HUNTER_GREEN),
                "Political": ("Political & Fiscal Domain Predictors (8 Variables)", AMBER_TINT, BURNT_TANGERINE),
                "Economic": ("Economic Domain Predictors (9 Variables)", BLUE_TINT, AGGIE_BLUE),
                "Environmental": ("Environmental & Climate Domain Predictors (15 Variables)", GREEN_TINT, HUNTER_GREEN),
            },
            cell_pad=0.048,
            col_defs=[
                ColDef("Variable", 2.48, "left"),
                ColDef("Measurement\nUnit", 1.08, "left"),
                ColDef("Expected\nDirection", 0.86, "center"),
                ColDef("Primary Public Source", 2.92, "left"),
            ],
            note_text=(
                "All 59 canonical variables across 50 U.S. states (2012–2025; 700 state-years, 650 growth observations) grouped by role and domain. "
                "Expected direction reflects regional economics literature (+ lifts outdoor recreation; − reduces it; ± competing forces)."
            ),
            source_text="IORT balanced 50-state panel (BEA ORSA, Census, BLS, NOAA, USGS, EPA, NIFC, FAA, FHWA).",
        ),
        TableConfig(
            table_id="Table A2",
            slug="table_a2_missingness_audit",
            title_rest="Missingness audit for all base panel variables with non-zero missing observations (700 state-years).",
            table_index=1,
            group_col=None,
            cell_pad=0.050,
            col_defs=[
                ColDef("Variable", 2.16, "left"),
                ColDef("Domain", 1.04, "left"),
                ColDef("Valid\nObs.", 0.40, "right"),
                ColDef("Missing\nObs. (%)", 0.76, "right"),
                ColDef("Affected\nYears", 0.86, "left"),
                ColDef("Reason for Missingness", 2.12, "left"),
            ],
            note_text=(
                "Reports every base variable with any missing entries out of 700 possible state-year cells (50 states × 14 years). "
                "Nearly all missingness reflects either the initial 2012 panel year (no prior year for growth rates) or standard 1-year federal reporting lags for 2025."
            ),
            source_text="IORT Technical Appendix missingness audit (50 U.S. states, 2012–2025).",
        ),
        TableConfig(
            table_id="Table A3",
            slug="table_a3_cv_accuracy",
            title_rest="Tier 1 panel-aware cross-validation accuracy: RMSE (R²) across all 9 target outcomes.",
            table_index=2,
            group_col=0,
            col_defs=[
                ColDef("Target Outcome", 1.94, "left"),
                ColDef("Model\nFamily", 0.92, "left"),
                ColDef("Temporal CV\n(2020–25)", 1.11, "right"),
                ColDef("Temporal CV\n(2022–25)", 1.11, "right"),
                ColDef("Spatial-Block CV\n(8 Regions)", 1.13, "right"),
                ColDef("LOSO CV\n(50 States)", 1.13, "right"),
            ],
            note_text=(
                "Each cell reports Out-of-Sample RMSE (typical prediction error in the outcome's native units; lower is better) followed in parentheses by "
                "Out-of-Sample R² (higher is better; negative values occur when forecasting through the COVID-19 shock underperforms the historical mean). "
                "Green bold marks the lowest RMSE within each outcome and holdout scheme."
            ),
            source_text="IORT Tier 1 panel-aware cross-validation benchmarks (50 U.S. states, 2012–2025; SEED = 42).",
        ),
        TableConfig(
            table_id="Table A4",
            slug="table_a4_hyperparameters",
            title_rest="Selected best regularized tree ensembles and Optuna-tuned complexity guardrails.",
            table_index=3,
            group_col=None,
            cell_pad=0.06,
            col_defs=[
                ColDef("Target Outcome", 1.92, "left"),
                ColDef("Selected\nTree Model", 0.76, "left"),
                ColDef("Max\nDepth", 0.48, "center"),
                ColDef("Trees &\nLearning Rate", 1.22, "left"),
                ColDef("Regularization & Sampling Guards", 2.96, "left"),
            ],
            note_text=(
                "Best-performing tree ensemble per core outcome selected via 25-trial Optuna Bayesian tuning (SEED = 42) scored strictly on inner 8-Region "
                "Spatial-Block CV. Max Depth is capped at ≤ 4 alongside leaf minimums, L1/L2 penalties, and subsampling to prevent small-sample overfitting."
            ),
            source_text="IORT Tier 1 Optuna hyperparameter optimization log (50 U.S. states, 2012–2025).",
        ),
        TableConfig(
            table_id="Table A5.1",
            slug="table_a5_1_domain_shap",
            title_rest="Four-domain TreeSHAP attribution share (% of mean |TreeSHAP|) across all outcomes.",
            table_index=4,
            group_col=None,
            col_defs=[
                ColDef("Target Outcome", 2.40, "left"),
                ColDef("Selected\nEnsemble", 0.94, "left"),
                ColDef("Economic", 1.00, "right"),
                ColDef("Environmental", 1.08, "right"),
                ColDef("Social", 0.96, "right"),
                ColDef("Political", 0.96, "right"),
            ],
            note_text=(
                "Each row sums to 100% across the four domains, showing each domain's share of total explanatory influence (mean |TreeSHAP|). "
                "Bold values highlight the largest domain share for each target outcome. Exact TreeSHAP additivity verified (< 1e−12 max error)."
            ),
            source_text="IORT Tier 2 exact TreeSHAP decompositions (50 U.S. states, 2012–2025).",
        ),
        TableConfig(
            table_id="Table A5.2",
            slug="table_a5_2_top15_shap",
            title_rest="Top 15 ranked TreeSHAP predictors: typical-year growth (excl. COVID) vs. ORSA share of state GDP.",
            table_index=5,
            group_col=None,
            cell_pad=0.055,
            col_defs=[
                ColDef("Rank", 0.38, "center"),
                ColDef("Typical-Year Growth Driver\n(Excl. COVID)", 2.62, "left"),
                ColDef("Share\n(Spearman r)", 0.86, "right"),
                ColDef("Long-Term ORSA Share of\nState GDP Driver", 2.62, "left"),
                ColDef("Share\n(Spearman r)", 0.86, "right"),
            ],
            note_text=(
                "Predictors ranked 1–15 by share of total explanatory influence (mean |TreeSHAP|). Parentheses report the Spearman rank correlation "
                "(ρ, from −1.0 to +1.0) between each predictor and its TreeSHAP effect: green (+) indicates higher values generally boost the outcome, "
                "red (−) indicates higher values generally reduce it, and values near zero indicate curved peaks."
            ),
            source_text="IORT Tier 2 exact TreeSHAP decompositions (XGBoost for growth excl. COVID; LightGBM for GDP share).",
        ),
        TableConfig(
            table_id="Table A5.3",
            slug="table_a5_3_shap_interactions",
            title_rest="Top 10 pairwise TreeSHAP interaction strengths (average absolute interaction magnitude).",
            table_index=6,
            group_col=None,
            cell_pad=0.055,
            col_defs=[
                ColDef("Rank", 0.38, "center"),
                ColDef("Typical-Year Growth\nInteraction Pair", 2.84, "left"),
                ColDef("Avg. Mag.\n(pp)", 0.64, "right"),
                ColDef("ORSA GDP Share\nInteraction Pair", 2.84, "left"),
                ColDef("Avg. Mag.\n(pp)", 0.64, "right"),
            ],
            note_text=(
                "Values report each variable pair's average absolute pairwise interaction (mean |SHAP interaction|) in percentage points of annual growth "
                "(left) and percentage points of state GDP share (right). Higher values indicate pairs whose joint effect diverges most from additive main effects."
            ),
            source_text="IORT Tier 2 pairwise TreeSHAP interaction diagnostics (50 U.S. states, 2012–2025).",
        ),
        TableConfig(
            table_id="Table A6.1",
            slug="table_a6_1_dml_vs_twfe",
            title_rest="Complete Tier 3 causal comparison: DoubleML (LinearDML) vs. TWFE (PanelOLS, Driscoll–Kraay SE).",
            table_index=7,
            group_col=0,
            cell_pad=0.055,
            col_defs=[
                ColDef("Target Outcome", 1.90, "left"),
                ColDef("Policy or Environmental Lever", 2.36, "left"),
                ColDef("DoubleML (LinearDML)\nATE (SE, p)", 1.54, "right"),
                ColDef("TWFE (PanelOLS)\nCoef. (DK SE, p)", 1.54, "right"),
            ],
            note_text=(
                "Compares state-grouped 5-fold orthogonalized LinearDML ATEs against Two-Way Fixed Effects (State + Year FE) linear slopes with "
                "Driscoll–Kraay SEs (*** p < 0.001, ** p < 0.01, * p < 0.05; green = significant positive, red = significant negative). "
                "For Log Real ORSA VA per Capita, multiply estimates by 100 for approximate percent changes."
            ),
            source_text="IORT Tier 3 causal estimation pipeline (BEA ORSA, U.S. Census Gov. Finances, EPA AQS, NIFC; 2013–2025).",
        ),
        TableConfig(
            table_id="Table A6.2",
            slug="table_a6_2_twfe_regressions",
            title_rest="Complete Two-Way Fixed Effects (PanelOLS) estimates across six specifications (State + Year FE).",
            table_index=8,
            group_col=None,
            compact_two_line_se=True,
            summary_tail_rows=3,
            cell_pad=0.048,
            col_defs=[
                ColDef("Predictor", 2.52, "left"),
                ColDef("All-Year\nGrowth", 0.80, "right"),
                ColDef("Excl.\nCOVID", 0.78, "right"),
                ColDef("Conventional", 0.84, "right"),
                ColDef("Supporting", 0.80, "right"),
                ColDef("GDP\nShare", 0.80, "right"),
                ColDef("Log\nVA/Cap", 0.80, "right"),
            ],
            note_text=(
                "Each column reports a separate TWFE regression absorbing State and Year Fixed Effects, with linear slope on line 1 and Driscoll–Kraay "
                "standard error in parentheses below (*** p < 0.001, ** p < 0.01, * p < 0.05; green = significant positive, red = significant negative). "
                "Columns 1–4 report pp changes in annual growth; GDP Share reports pp of state GDP; Log VA/Cap reports proportional changes (×100 for %)."
            ),
            source_text="IORT Tier 3 PanelOLS TWFE benchmark regressions (50 U.S. states, 2013–2025).",
        ),
        TableConfig(
            table_id="Table A6.3",
            slug="table_a6_3_cate_heterogeneity",
            title_rest="CausalForestDML treatment effect heterogeneity (Mean CATE [95% CI]) on annual growth.",
            table_index=9,
            group_col=0,
            cell_pad=0.045,
            col_defs=[
                ColDef("Policy or Hazard Lever", 2.19, "left"),
                ColDef("Structural Modifier", 1.82, "left"),
                ColDef("Low Third (T1)\nMean [95% CI]", 1.11, "right"),
                ColDef("Middle Third (T2)\nMean [95% CI]", 1.11, "right"),
                ColDef("High Third (T3)\nMean [95% CI]", 1.11, "right"),
            ],
            note_text=(
                "Splits the 50 states into Low (T1), Middle (T2), and High (T3) thirds along each structural modifier. Cells report estimated mean annual "
                "real ORSA growth effects (pp) with 95% confidence intervals in brackets; intervals spanning zero indicate no statistically distinguishable subgroup difference."
            ),
            source_text="IORT Tier 3 exploratory CausalForestDML subgroup heterogeneity diagnostics (50 U.S. states, 2013–2025).",
        ),
    ]


def render_all_appendix_tables(
    md_path: Path | None = None,
    out_dir: Path | None = None,
    *,
    dpi: int = 300,
) -> list[dict[str, object]]:
    """Render all 10 Technical Appendix tables (auto-splitting any table > 9.58 in)."""
    src_md = md_path or (PATHS.outputs_report / "technical_appendix.md")
    target_dir = out_dir or (PATHS.outputs_tables / "technical_appendix")
    target_dir.mkdir(parents=True, exist_ok=True)

    fonts = _load_fonts()
    measurer = TextMeasurer(dpi=dpi)
    parsed_tables = parse_appendix_markdown_tables(src_md)
    configs = _build_table_configs()
    assert len(parsed_tables) == len(configs), f"Expected {len(configs)} tables, found {len(parsed_tables)}"

    manifest: list[dict[str, object]] = []

    for cfg in configs:
        _, raw_rows = parsed_tables[cfg.table_index]
        prepared = _prepare_rows_for_table(cfg, raw_rows, fonts, measurer)

        title_full = f"{cfg.table_id}: {cfg.title_rest}"
        title_cont = f"{cfg.table_id} (continued): {cfg.title_rest}"

        full_note_runs = [
            NoteRun("Note:", "lato_bold_ital", NOTE_LEAD_GRAY),
            NoteRun(cfg.note_text, "lato_reg", NOTE_GRAY),
        ]

        title_fp = fonts["lato_bold"].copy()
        title_fp.set_size(10.5)
        t_lines_full = measurer.wrap_lines(title_full, title_fp, TABLE_W)
        n_lines_full = _layout_note_lines(full_note_runs, fonts, measurer, TABLE_W)
        total_h = _compute_image_height(t_lines_full, cfg.header_height, prepared, len(n_lines_full))

        if total_h <= MAX_HEIGHT_IN:
            stem = target_dir / cfg.slug
            fig_h, paths = _render_single_table_panel(
                title=title_full,
                col_defs=cfg.col_defs,
                rows=prepared,
                note_runs=full_note_runs,
                hdr_h=cfg.header_height,
                cell_pad=cfg.cell_pad,
                output_stem=stem,
                fonts=fonts,
                measurer=measurer,
                dpi=dpi,
            )
            manifest.append(
                {
                    "table_id": cfg.table_id,
                    "part": "single",
                    "rows": f"1–{len(prepared)} ({len(prepared)})",
                    "width_in": FIG_W,
                    "height_in": fig_h,
                    "png": paths["png"],
                    "pdf": paths["pdf"],
                    "svg": paths["svg"],
                }
            )
        else:
            # Split cleanly into two images <= 9.58"
            part1_note_runs = [
                NoteRun("Note:", "lato_bold_ital", NOTE_LEAD_GRAY),
                NoteRun(
                    f"Continued in {cfg.table_id} (continued). See continuation table for full explanatory notes.",
                    "lato_ital",
                    NOTE_GRAY,
                ),
            ]
            t_lines_cont = measurer.wrap_lines(title_cont, title_fp, TABLE_W)
            n_lines_p1 = _layout_note_lines(part1_note_runs, fonts, measurer, TABLE_W)

            chrome_p1 = _compute_image_height(t_lines_full, cfg.header_height, [], len(n_lines_p1))
            chrome_p2 = _compute_image_height(t_lines_cont, cfg.header_height, [], len(n_lines_full))

            split_idx = _choose_split_index(
                prepared,
                chrome_p1=chrome_p1,
                chrome_p2=chrome_p2,
                prefer_group_boundary=(cfg.group_col is not None or cfg.banner_from_raw_col is not None),
            )
            rows_p1 = prepared[:split_idx]
            rows_p2 = prepared[split_idx:]
            # If a bannered group spans the break, repeat its banner with "(continued)" at top of Part 2
            if rows_p2 and (not rows_p2[0].is_banner):
                last_banners = [r for r in rows_p1 if r.is_banner]
                if last_banners:
                    lb = last_banners[-1]
                    cont_banner = PreparedRow(
                        cells=[],
                        styles=[],
                        height=GRP_H,
                        group_key=lb.group_key,
                        top_rule_color=None,
                        top_rule_lw=0.0,
                        bg_override=lb.bg_override,
                        is_banner=True,
                        banner_label=f"{lb.banner_label.split(' (')[0]} (continued)",
                        banner_fg=lb.banner_fg,
                    )
                    rows_p2 = [cont_banner, *rows_p2]
            data_count_p1 = sum(1 for r in rows_p1 if not r.is_banner)
            data_count_p2 = sum(1 for r in rows_p2 if not r.is_banner)

            stem_p1 = target_dir / f"{cfg.slug}_part1"
            h1, paths1 = _render_single_table_panel(
                title=title_full,
                col_defs=cfg.col_defs,
                rows=rows_p1,
                note_runs=part1_note_runs,
                hdr_h=cfg.header_height,
                cell_pad=cfg.cell_pad,
                output_stem=stem_p1,
                fonts=fonts,
                measurer=measurer,
                dpi=dpi,
            )
            stem_p2 = target_dir / f"{cfg.slug}_part2_continued"
            h2, paths2 = _render_single_table_panel(
                title=title_cont,
                col_defs=cfg.col_defs,
                rows=rows_p2,
                note_runs=full_note_runs,
                hdr_h=cfg.header_height,
                cell_pad=cfg.cell_pad,
                output_stem=stem_p2,
                fonts=fonts,
                measurer=measurer,
                dpi=dpi,
            )
            assert h1 <= MAX_HEIGHT_IN and h2 <= MAX_HEIGHT_IN, (
                f"{cfg.table_id} exceeded max height after split: {h1:.2f} / {h2:.2f} in"
            )
            manifest.append(
                {
                    "table_id": cfg.table_id,
                    "part": "part 1 of 2",
                    "rows": f"1–{data_count_p1} ({data_count_p1})",
                    "width_in": FIG_W,
                    "height_in": h1,
                    "png": paths1["png"],
                    "pdf": paths1["pdf"],
                    "svg": paths1["svg"],
                }
            )
            manifest.append(
                {
                    "table_id": f"{cfg.table_id} (continued)",
                    "part": "part 2 of 2",
                    "rows": f"{data_count_p1 + 1}–{data_count_p1 + data_count_p2} ({data_count_p2})",
                    "width_in": FIG_W,
                    "height_in": h2,
                    "png": paths2["png"],
                    "pdf": paths2["pdf"],
                    "svg": paths2["svg"],
                }
            )

    return manifest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    results = render_all_appendix_tables()
    print(f"\nRendered {len(results)} Technical Appendix table image sets (PNG/PDF/SVG):")
    for item in results:
        png: Path = item["png"]  # type: ignore[assignment]
        w_px = int(round(float(item["width_in"]) * 300))  # type: ignore[arg-type]
        h_px = int(round(float(item["height_in"]) * 300))  # type: ignore[arg-type]
        print(
            f"  {str(item['table_id']):22s} | {str(item['part']):11s} | rows {str(item['rows']):11s} | "
            f"{float(item['width_in']):.2f}\" x {float(item['height_in']):.2f}\" ({w_px}x{h_px} px) | {png.name}"
        )
