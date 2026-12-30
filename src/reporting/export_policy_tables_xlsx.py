"""Export Policy Report Tables 1 and 2 as publication-styled Excel (.xlsx) workbooks.

Outputs (written to ``outputs/tables/``):
1. ``policy_report_table1_state_leaders.xlsx``
   - Sheet 1 (``Table 1 (Policy Report)``): Exact Top 5 Fastest-Growing and Bottom 5
     Slower-Growing State Outdoor Recreation Economies (2012–2025) matching Policy
     Report Table 1 verbatim, with live numeric values, Excel number formatting,
     and 50-state benchmark summary row.
   - Sheet 2 (``All 50 States (2012-2025)``): Complete 50-state ranked reference table
     with Excel formulas for national totals and medians plus AutoFilter.
2. ``policy_report_table2_policy_and_wildfire_impacts.xlsx``
   - Sheet 1 (``Table 2 (Policy Report)``): Estimated Impact of State Policy Levers
     and Wildfire Shocks on Outdoor Output per Resident (2013–2025), matching Policy
     Report Table 2 verbatim with live numeric percentage values and plain-English
     economic interpretation (zero statistical jargon).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.config import PATHS

logger = logging.getLogger(__name__)

# USU / IORT Brand Palette (matching Executive Policy Report PDF & Figures)
AGGIE_BLUE = "0F2439"
HUNTER_GREEN = "124734"
SKY_BLUE = "288DC2"
TANGERINE = "C46210"
CRIMSON = "B8293D"
INK = "1A1F24"
MUTED = "59626A"
WHITE = "FFFFFF"
ZEBRA_BG = "F7F9FB"
GREEN_TINT = "EEF5F1"
AMBER_TINT = "FEF7F1"
BENCHMARK_BG = "EEF3F8"
RULE_GRAY = "D8DFE5"

FONT_FAMILY = "Helvetica Neue"

THIN_GRAY = Side(border_style="thin", color=RULE_GRAY)
MED_NAVY = Side(border_style="medium", color=AGGIE_BLUE)
THIN_NAVY = Side(border_style="thin", color=AGGIE_BLUE)


def _configure_print_setup(ws: openpyxl.worksheet.worksheet.Worksheet, *, landscape: bool = True) -> None:
    ws.views.sheetView[0].showGridLines = True
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE if landscape else ws.ORIENTATION_PORTRAIT
    ws.page_setup.paperSize = ws.PAPERSIZE_LETTER
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1
    ws.page_margins.left = 0.5
    ws.page_margins.right = 0.5
    ws.page_margins.top = 0.6
    ws.page_margins.bottom = 0.6


def _apply_banner(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    *,
    title: str,
    subtitle: str,
    n_cols: int,
) -> None:
    last_col = get_column_letter(n_cols)
    ws.merge_cells(f"A1:{last_col}1")
    ws.merge_cells(f"A2:{last_col}2")

    c1 = ws["A1"]
    c1.value = title
    c1.font = Font(name=FONT_FAMILY, size=13, bold=True, color=AGGIE_BLUE)
    c1.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 24

    c2 = ws["A2"]
    c2.value = subtitle
    c2.font = Font(name=FONT_FAMILY, size=9.5, italic=True, color=HUNTER_GREEN)
    c2.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[2].height = 18

    # Accent underline below subtitle
    for col_idx in range(1, n_cols + 1):
        ws.cell(row=2, column=col_idx).border = Border(bottom=MED_NAVY)

    ws.row_dimensions[3].height = 8


def _style_header_row(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    row_idx: int,
    headers: list[str],
    alignments: list[str],
) -> None:
    fill = PatternFill(start_color=AGGIE_BLUE, end_color=AGGIE_BLUE, fill_type="solid")
    font = Font(name=FONT_FAMILY, size=10, bold=True, color=WHITE)
    border = Border(top=MED_NAVY, bottom=MED_NAVY)
    ws.row_dimensions[row_idx].height = 28
    for idx, (text, h_align) in enumerate(zip(headers, alignments, strict=False), start=1):
        cell = ws.cell(row=row_idx, column=idx, value=text)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal=h_align, vertical="center", wrap_text=True)
        cell.border = border


def _add_note_row(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    row_idx: int,
    text: str,
    n_cols: int,
    est_chars_per_line: int = 120,
) -> None:
    last_col = get_column_letter(n_cols)
    ws.merge_cells(f"A{row_idx}:{last_col}{row_idx}")
    c = ws.cell(row=row_idx, column=1, value=text)
    c.font = Font(name=FONT_FAMILY, size=8.5, italic=True, color=MUTED)
    c.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    lines = max(2, math.ceil(len(text) / est_chars_per_line))
    ws.row_dimensions[row_idx].height = lines * 14 + 6


def export_policy_table1_xlsx(ctx: dict[str, Any], out_path: Path | None = None) -> Path:
    """Create policy_report_table1_state_leaders.xlsx with Policy Table 1 and 50-state data."""
    target = out_path or (PATHS.outputs_tables / "policy_report_table1_state_leaders.xlsx")
    target.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()

    # -----------------------------------------------------------------------
    # Sheet 1: Policy Report Table 1 (Exact Top 5 + Bottom 5)
    # -----------------------------------------------------------------------
    ws = wb.active
    ws.title = "Table 1 (Policy Report)"
    _configure_print_setup(ws, landscape=True)

    headers = [
        "State",
        "Region",
        "2025 Output (2017 $)",
        "Avg. Annual Growth",
        "2025 Share of GDP",
        "Core Rec Share",
        "Outdoor Office (2025)",
    ]
    aligns = ["left", "left", "right", "right", "right", "right", "center"]
    n_cols = len(headers)

    _apply_banner(
        ws,
        title="Table 1: Fastest-Growing and Slower-Growing State Outdoor Recreation Economies, 2012–2025",
        subtitle="Institute of Outdoor Recreation and Tourism (IORT), Utah State University | Source: U.S. Bureau of Economic Analysis (ORSA & State GDP)",
        n_cols=n_cols,
    )
    _style_header_row(ws, 4, headers, aligns)

    def _write_group_banner(row_idx: int, label: str, fill_hex: str, text_hex: str) -> None:
        ws.merge_cells(f"A{row_idx}:G{row_idx}")
        fill = PatternFill(start_color=fill_hex, end_color=fill_hex, fill_type="solid")
        border = Border(top=THIN_NAVY, bottom=THIN_GRAY)
        ws.row_dimensions[row_idx].height = 22
        for col_idx in range(1, n_cols + 1):
            c = ws.cell(row=row_idx, column=col_idx)
            c.fill = fill
            c.border = border
        c0 = ws.cell(row=row_idx, column=1, value=label)
        c0.font = Font(name=FONT_FAMILY, size=10, bold=True, color=text_hex)
        c0.alignment = Alignment(horizontal="left", vertical="center")

    def _write_state_row(row_idx: int, rec: Any, zebra: bool, is_last: bool = False) -> None:
        fill = PatternFill(start_color=ZEBRA_BG if zebra else WHITE, end_color=ZEBRA_BG if zebra else WHITE, fill_type="solid")
        bottom_side = MED_NAVY if is_last else THIN_GRAY
        border = Border(bottom=bottom_side)
        ws.row_dimensions[row_idx].height = 21

        values = [
            f"{rec['state_name']} ({rec['state_abbr']})",
            str(rec["bea_region"]),
            float(rec["real_va_2025_b"]),
            float(rec["cagr_pct"]) / 100.0,
            float(rec["gdp_share_2025"]) / 100.0,
            float(rec["conv_share_2025"]) / 100.0,
            "Yes" if int(rec["has_oor_2025"]) == 1 else "No",
        ]
        num_formats = [
            "@",
            "@",
            '$#,##0.00"B"',
            "+0.00%;-0.00%;0.00%",
            "0.00%",
            "0.0%",
            "@",
        ]
        for col_idx, (val, fmt, h_align) in enumerate(zip(values, num_formats, aligns, strict=False), start=1):
            c = ws.cell(row=row_idx, column=col_idx, value=val)
            c.fill = fill
            c.border = border
            c.number_format = fmt
            c.alignment = Alignment(horizontal=h_align, vertical="center")
            if col_idx == 4:
                c.font = Font(
                    name=FONT_FAMILY,
                    size=10,
                    bold=True,
                    color=HUNTER_GREEN if val >= 0.03 else (CRIMSON if val < 0 else INK),
                )
            else:
                c.font = Font(name=FONT_FAMILY, size=10, bold=(col_idx == 1), color=INK)

    row = 5
    _write_group_banner(row, "Top 5 Fastest-Growing States", GREEN_TINT, HUNTER_GREEN)
    row += 1
    top5 = ctx["top5_cagr"]
    for i, (_, rec) in enumerate(top5.iterrows()):
        _write_state_row(row, rec, zebra=(i % 2 == 1))
        row += 1

    _write_group_banner(row, "Bottom 5 Slower-Growing States", AMBER_TINT, TANGERINE)
    row += 1
    bot5 = ctx["bot5_cagr"]
    for i, (_, rec) in enumerate(bot5.iterrows()):
        _write_state_row(row, rec, zebra=(i % 2 == 1), is_last=(i == len(bot5) - 1))
        row += 1

    # 50-State Benchmark Summary Row (dynamic formulas referencing Sheet 2)
    state_tbl = ctx["state_tbl"]
    bench_fill = PatternFill(start_color=BENCHMARK_BG, end_color=BENCHMARK_BG, fill_type="solid")
    bench_border = Border(top=THIN_NAVY, bottom=MED_NAVY)
    ws.row_dimensions[row].height = 23
    bench_vals = [
        "50-State Benchmark (Total / Median)",
        "All 50 States",
        "='All 50 States (2012-2025)'!D55",
        "='All 50 States (2012-2025)'!F55",
        "='All 50 States (2012-2025)'!G55",
        "='All 50 States (2012-2025)'!H55",
        f"{int(ctx['n_oor_2025'])} of 50 States",
    ]
    bench_fmts = ["@", "@", '$#,##0.00"B"', "+0.00%;-0.00%;0.00%", "0.00%", "0.0%", "@"]
    for col_idx, (val, fmt, h_align) in enumerate(zip(bench_vals, bench_fmts, aligns, strict=False), start=1):
        c = ws.cell(row=row, column=col_idx, value=val)
        c.fill = bench_fill
        c.border = bench_border
        c.number_format = fmt
        c.font = Font(name=FONT_FAMILY, size=9.5, bold=True, color=AGGIE_BLUE)
        c.alignment = Alignment(horizontal=h_align, vertical="center")
    row += 2

    note_text = (
        "Note: Economic output is expressed in inflation-adjusted 2017 billions. Average Annual Growth reflects "
        "each state's 2012–2025 annualized pace. Core Rec Share denotes core outdoor recreation activities and gear "
        "as a percentage of each state's total outdoor economy in 2025. Outdoor Office indicates whether a state "
        "operated a formal Office of Outdoor Recreation by 2025 (24 states; 26 states including Iowa and Kentucky in 2026). "
        "Benchmark row reports U.S. 50-state total output and 50-state medians across all other numeric metrics. "
        "Source: Analysis of U.S. Bureau of Economic Analysis (ORSA and State GDP) and Confluence of States data."
    )
    _add_note_row(ws, row, note_text, n_cols=n_cols, est_chars_per_line=118)

    col_widths_s1 = [24, 18, 20, 19, 18, 16, 20]
    for col_idx, width in enumerate(col_widths_s1, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = width
    ws.freeze_panes = "A5"

    # -----------------------------------------------------------------------
    # Sheet 2: All 50 States Complete Ranked Reference Data
    # -----------------------------------------------------------------------
    ws2 = wb.create_sheet(title="All 50 States (2012-2025)")
    _configure_print_setup(ws2, landscape=True)

    s2_headers = [
        "Growth Rank",
        "State",
        "Region",
        "2025 Output (2017 $)",
        "2012 Output (2017 $)",
        "Avg. Annual Growth",
        "2025 Share of GDP",
        "Core Rec Share",
        "2025 Output per Resident (2017 $)",
        "Outdoor Office (2025)",
    ]
    s2_aligns = ["center", "left", "left", "right", "right", "right", "right", "right", "right", "center"]
    s2_cols = len(s2_headers)

    _apply_banner(
        ws2,
        title="All 50 U.S. States: Outdoor Recreation Output, Growth, GDP Reliance, and Outdoor Office Status (2012–2025)",
        subtitle="Ranked from fastest to slowest 2012–2025 annual inflation-adjusted output growth | Institute of Outdoor Recreation and Tourism (IORT), Utah State University",
        n_cols=s2_cols,
    )
    _style_header_row(ws2, 4, s2_headers, s2_aligns)

    ranked = state_tbl.sort_values("cagr_pct", ascending=False).reset_index(drop=True)
    for idx, (_, rec) in enumerate(ranked.iterrows(), start=1):
        r = 4 + idx  # Rows 5..54
        zebra = idx % 2 == 0
        fill = PatternFill(start_color=ZEBRA_BG if zebra else WHITE, end_color=ZEBRA_BG if zebra else WHITE, fill_type="solid")
        border = Border(bottom=THIN_GRAY)
        ws2.row_dimensions[r].height = 19.5

        vals = [
            idx,
            f"{rec['state_name']} ({rec['state_abbr']})",
            str(rec["bea_region"]),
            float(rec["real_va_2025_b"]),
            float(rec["real_va_2012_b"]),
            float(rec["cagr_pct"]) / 100.0,
            float(rec["gdp_share_2025"]) / 100.0,
            float(rec["conv_share_2025"]) / 100.0,
            float(rec["real_va_pc_2025"]),
            "Yes" if int(rec["has_oor_2025"]) == 1 else "No",
        ]
        fmts = [
            "0",
            "@",
            "@",
            '$#,##0.00"B"',
            '$#,##0.00"B"',
            "+0.00%;-0.00%;0.00%",
            "0.00%",
            "0.0%",
            "$#,##0",
            "@",
        ]
        for col_idx, (val, fmt, h_align) in enumerate(zip(vals, fmts, s2_aligns, strict=False), start=1):
            c = ws2.cell(row=r, column=col_idx, value=val)
            c.fill = fill
            c.border = border
            c.number_format = fmt
            c.font = Font(name=FONT_FAMILY, size=9.5, bold=(col_idx == 2), color=INK)
            c.alignment = Alignment(horizontal=h_align, vertical="center")

    # Row 55: Formula-driven 50-State Total / Median Summary Row
    sum_row = 55
    ws2.row_dimensions[sum_row].height = 23
    s2_summary_vals = [
        "—",
        "50-State Total / Median",
        "All 50 States",
        "=SUM(D5:D54)",
        "=SUM(E5:E54)",
        "=MEDIAN(F5:F54)",
        "=MEDIAN(G5:G54)",
        "=MEDIAN(H5:H54)",
        "=MEDIAN(I5:I54)",
        '=COUNTIF(J5:J54,"Yes")&" of 50"',
    ]
    s2_summary_fmts = [
        "@",
        "@",
        "@",
        '$#,##0.00"B"',
        '$#,##0.00"B"',
        "+0.00%;-0.00%;0.00%",
        "0.00%",
        "0.0%",
        "$#,##0",
        "@",
    ]
    for col_idx, (val, fmt, h_align) in enumerate(zip(s2_summary_vals, s2_summary_fmts, s2_aligns, strict=False), start=1):
        c = ws2.cell(row=sum_row, column=col_idx, value=val)
        c.fill = bench_fill
        c.border = bench_border
        c.number_format = fmt
        c.font = Font(name=FONT_FAMILY, size=9.5, bold=True, color=AGGIE_BLUE)
        c.alignment = Alignment(horizontal=h_align, vertical="center")

    _add_note_row(
        ws2,
        57,
        "Note: Summary row (Row 55) displays 50-state totals for 2025 and 2012 inflation-adjusted output (Columns D–E), "
        "50-state medians for growth, GDP share, core share, and output per resident (Columns F–I), and the count of states "
        "operating a formal Office of Outdoor Recreation by 2025 (Column J). Source: U.S. BEA (ORSA & State GDP) and Confluence of States.",
        n_cols=s2_cols,
        est_chars_per_line=155,
    )

    col_widths_s2 = [13, 22, 17, 19, 19, 18, 17, 15, 22, 19]
    for col_idx, width in enumerate(col_widths_s2, start=1):
        ws2.column_dimensions[get_column_letter(col_idx)].width = width
    ws2.auto_filter.ref = "A4:J54"
    ws2.freeze_panes = "A5"

    wb.save(target)
    logger.info("Exported Policy Report Table 1 XLSX: %s (%.1f KB)", target.name, target.stat().st_size / 1024.0)
    return target


def export_policy_table2_xlsx(ctx: dict[str, Any], out_path: Path | None = None) -> Path:
    """Create policy_report_table2_policy_and_wildfire_impacts.xlsx matching Policy Report Table 2."""
    target = out_path or (PATHS.outputs_tables / "policy_report_table2_policy_and_wildfire_impacts.xlsx")
    target.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Table 2 (Policy Report)"
    _configure_print_setup(ws, landscape=True)

    headers = [
        "State Lever or Environmental Shock",
        "Estimated Effect on Output per Resident",
        "Practical Economic Meaning",
        "Evidence Maturity",
    ]
    aligns = ["left", "center", "left", "left"]
    n_cols = len(headers)

    _apply_banner(
        ws,
        title="Table 2: Estimated Impact of State Policy Levers and Wildfire Shocks on Outdoor Output per Resident (2013–2025)",
        subtitle="Institute of Outdoor Recreation and Tourism (IORT), Utah State University | Source: Analysis of BEA (ORSA), U.S. Census Bureau, EPA, and NIFC data across 50 states",
        n_cols=n_cols,
    )
    _style_header_row(ws, 4, headers, aligns)

    parks_pct = float(ctx["dml_parks_pc"]["dml_ate"])  # ~+0.0386 -> +3.9%
    oor_pct = float(ctx["dml_oor_pc"]["dml_ate"])  # ~+0.0337 -> +3.4%
    fire_pct = float(ctx["dml_fire_pc"]["dml_ate"])  # ~-0.0103 -> -1.0%
    smoke_pct = float(ctx["dml_smoke_pc"]["dml_ate"])  # ~-0.1394 -> -13.9%
    smoke_gdp_pp = abs(float(ctx["dml_smoke_gdp"]["dml_ate"]))  # ~0.544 pp

    rows_data = [
        (
            "State & Local Parks Spending (+$50 per resident/year)",
            parks_pct,
            HUNTER_GREEN,
            "Adds roughly +$57 per resident in annual outdoor economic output (~$1.15 return per $1 invested) "
            "by expanding durable trails, boat ramps, and park capacity.",
            "Well-established long-term return",
        ),
        (
            "Dedicated State Office of Outdoor Recreation",
            oor_pct,
            SKY_BLUE,
            "Points to higher output per resident in states with dedicated offices, though most launched in "
            "2019–2024 and require capital backing to realize full gains.",
            "Promising early signal (maturing)",
        ),
        (
            "Major Wildfire Burn Season (High burned acreage)",
            fire_pct,
            TANGERINE,
            "Creates a modest direct drag on state output and GDP share once emergency firefighting outlays "
            "and broad smoke plumes are separated.",
            "Modest direct footprint drag",
        ),
        (
            "Wildfire Smoke & Unhealthy Air (+10 poor-air days/year)",
            smoke_pct,
            CRIMSON,
            f"Inflicts the steepest environmental loss in the study, trimming outdoor recreation's share of "
            f"state GDP by {smoke_gdp_pp:.2f} percentage points.",
            "Well-established severe loss",
        ),
    ]

    for idx, (lever, eff_val, accent_hex, meaning, maturity) in enumerate(rows_data):
        r = 5 + idx
        is_last = idx == len(rows_data) - 1
        zebra = idx % 2 == 1
        fill = PatternFill(start_color=ZEBRA_BG if zebra else WHITE, end_color=ZEBRA_BG if zebra else WHITE, fill_type="solid")
        border = Border(bottom=MED_NAVY if is_last else THIN_GRAY)
        ws.row_dimensions[r].height = 42

        c1 = ws.cell(row=r, column=1, value=lever)
        c1.font = Font(name=FONT_FAMILY, size=10, bold=True, color=INK)
        c1.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

        c2 = ws.cell(row=r, column=2, value=eff_val)
        c2.number_format = "+0.0%;-0.0%;0.0%"
        c2.font = Font(name=FONT_FAMILY, size=11, bold=True, color=accent_hex)
        c2.alignment = Alignment(horizontal="center", vertical="center")

        c3 = ws.cell(row=r, column=3, value=meaning)
        c3.font = Font(name=FONT_FAMILY, size=9.5, color=INK)
        c3.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

        c4 = ws.cell(row=r, column=4, value=maturity)
        c4.font = Font(name=FONT_FAMILY, size=9.5, italic=True, color=AGGIE_BLUE)
        c4.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

        for c in (c1, c2, c3, c4):
            c.fill = fill
            c.border = border

    note_text = (
        "Note: Estimates isolate each factor from differences in state income, population, public lands, climate, "
        "and national trends across all 50 states (2013–2025). Cells in Column B store full numeric percentages "
        "formatted to one decimal place to match the Executive Policy Report. For technical estimation details and "
        "full sensitivity results, see the accompanying Technical Appendix."
    )
    _add_note_row(ws, 10, note_text, n_cols=n_cols, est_chars_per_line=130)

    col_widths = [38, 22, 62, 30]
    for col_idx, width in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = width
    ws.freeze_panes = "A5"

    wb.save(target)
    logger.info("Exported Policy Report Table 2 XLSX: %s (%.1f KB)", target.name, target.stat().st_size / 1024.0)
    return target


def export_all_policy_tables_xlsx(ctx: dict[str, Any] | None = None) -> dict[str, Path]:
    """Export both Policy Report tables as standalone styled Excel (.xlsx) files."""
    if ctx is None:
        from src.reporting.build_reports import compute_report_context

        ctx = compute_report_context()

    return {
        "policy_report_table1_xlsx": export_policy_table1_xlsx(ctx),
        "policy_report_table2_xlsx": export_policy_table2_xlsx(ctx),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = export_all_policy_tables_xlsx()
    for key, path in out.items():
        print(f"{key}: {path} ({path.stat().st_size / 1024.0:.1f} KB)")
