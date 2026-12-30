"""Export all 10 Technical Appendix tables as publication-styled Excel (.xlsx) workbooks.

Saves all 10 workbooks cleanly inside ``outputs/tables/technical_appendix/`` matching the
Peer-Review Technical Appendix (``technical_appendix.pdf`` Tables 1–10 / ``technical_appendix.md``
Tables A1–A6.3) verbatim with human-readable labels, USU/IORT styling, "How to read"
banners, print-ready landscape setups, and (where Sheet 1 displays compact multi-metric
cells such as ``est (SE, p)``) a companion Sheet 2 containing separated live numeric columns.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.config import PATHS
from src.reporting.build_reports import fmt_p, fmt_sig_stars, fmt_year_ranges
from src.reporting.export_policy_tables_xlsx import (
    AGGIE_BLUE,
    BENCHMARK_BG,
    FONT_FAMILY,
    HUNTER_GREEN,
    INK,
    MED_NAVY,
    THIN_GRAY,
    THIN_NAVY,
    WHITE,
    ZEBRA_BG,
    _apply_banner,
    _configure_print_setup,
    _style_header_row,
)
from src.reporting.technical_appendix import (
    CLEAN_FEATURE_LABELS,
    DERIVED_VAR_LABELS,
    DOMAIN_TITLE_MAP,
    UNIT_LABELS,
    _clean_treatment_label,
)

logger = logging.getLogger(__name__)

CALLOUT_BG = "F4F7FA"
GREEN_SIDE = openpyxl.styles.Side(border_style="medium", color=HUNTER_GREEN)

SPEC_SHORT: dict[str, str] = {
    "orsa_real_va_yoy_pct": "Real ORSA VA Growth (All Yrs)",
    "orsa_real_va_yoy_pct_nocovid": "Real ORSA VA Growth (Excl. COVID)",
    "orsa_gdp_share_chg_pp": "ORSA GDP Share Change (pp)",
    "orsa_emp_yoy_pct": "ORSA Employment Growth (%)",
    "orsa_real_comp_per_worker_yoy_pct": "Real Comp./Worker Growth (%)",
    "orsa_real_va_pc": "Real ORSA VA per Capita ($)",
    "log_orsa_real_va_pc": "Log Real ORSA VA per Capita",
    "orsa_gdp_share_pct": "ORSA Share of State GDP (%)",
    "orsa_conv_real_va_yoy_pct": "Conventional Activities Growth (%)",
    "orsa_supp_real_va_yoy_pct": "Supporting Activities Growth (%)",
}

MODEL_SHORT: dict[str, str] = {
    "elastic_net_fe": "Elastic Net FE",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}

TWFE_VAR_LABELS: dict[str, str] = {
    "has_state_oor": "Active State Outdoor Office (0/1)",
    "parks_rec_exp_real_pc_lag1": "Prior-Year Parks & Rec Spending (+$50/cap)",
    "natural_res_exp_real_pc_lag1": "Prior-Year Natural Resource Spending (+$50/cap)",
    "lwcf_apportionment_real_pc_lag1": "Prior-Year Federal LWCF Grants ($/cap)",
    "state_local_tax_burden_pct_lag1": "Prior-Year State & Local Tax Burden (%)",
    "net_domestic_migration_rate_lag1": "Prior-Year Net Domestic Migration (per 1k)",
    "wfh_share_pct_lag1": "Prior-Year Remote Work / WFH Share (%)",
    "pct_bachelors_plus_lag1": "Prior-Year Bachelor's Degree+ Share (%)",
    "physical_inactivity_pct_lag1": "Prior-Year Physical Inactivity Rate (%)",
    "real_pc_personal_income_lag1": "Prior-Year Real Income per Capita (+$10k)",
    "non_orsa_real_gdp_yoy_pct": "Non-ORSA Real State GDP Growth (%)",
    "unemployment_rate_pct_chg_pp": "Annual Unemployment Rate Change (pp)",
    "fhfa_hpi_yoy_pct_lag1": "Prior-Year House Price Growth (%)",
    "rpp_housing_lag1": "Prior-Year Housing Rent Price Parity",
    "faa_enplanements_pc_yoy_pct": "Commercial Air Enplanements Growth (%)",
    "broadband_adoption_pct_lag1": "Prior-Year Household Broadband Share (%)",
    "temp_anomaly_f": "Annual Mean Temperature Anomaly (°F)",
    "winter_temp_anomaly_f": "Winter Temperature Anomaly (°F)",
    "precip_anomaly_pct": "Annual Precipitation Anomaly (%)",
    "usdm_severe_drought_pct": "Severe Drought Area Share (%)",
    "log1p_wildfire_acres_burned_per_1000sqmi": "Log Wildfire Acres Burned (per 1k sq mi)",
    "poor_air_quality_days": "Poor Air Quality / Smoke (+10 days)",
    "oor_x_public_land_10pp": "State Outdoor Office × Public Land (+10 pp)",
}

MOD_LABELS: dict[str, str] = {
    "public_land_share_pct": "Public Protected Land Share (%)",
    "wfh_share_pct_lag1": "Prior-Year Remote Work Share (%)",
    "net_domestic_migration_rate_lag1": "Prior-Year Net Domestic Migration",
    "real_pc_personal_income_lag1": "Prior-Year Real Income per Capita",
}

SUBTITLE_BASE = (
    "Peer-Review Technical Appendix | Institute of Outdoor Recreation and Tourism (IORT), "
    "Utah State University | 50 U.S. States, 2012–2025 (SEED = 42)"
)


def _add_guide_row(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    row_idx: int,
    text: str,
    n_cols: int,
    est_chars_per_line: int = 128,
) -> None:
    """Insert a subtle Hunter-Green-accented 'How to read this table' callout row."""
    last_col = get_column_letter(n_cols)
    ws.merge_cells(f"A{row_idx}:{last_col}{row_idx}")
    fill = PatternFill(start_color=CALLOUT_BG, end_color=CALLOUT_BG, fill_type="solid")
    for col_idx in range(1, n_cols + 1):
        c = ws.cell(row=row_idx, column=col_idx)
        c.fill = fill
        if col_idx == 1:
            c.border = Border(left=GREEN_SIDE, top=THIN_GRAY, bottom=THIN_GRAY)
        elif col_idx == n_cols:
            c.border = Border(right=THIN_GRAY, top=THIN_GRAY, bottom=THIN_GRAY)
        else:
            c.border = Border(top=THIN_GRAY, bottom=THIN_GRAY)

    c0 = ws.cell(row=row_idx, column=1, value=text)
    c0.font = Font(name=FONT_FAMILY, size=9, italic=False, color=INK)
    c0.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    lines = max(2, math.ceil(len(text) / est_chars_per_line))
    ws.row_dimensions[row_idx].height = lines * 14 + 8


def _write_table_rows(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    start_row: int,
    rows: list[list[Any]],
    *,
    aligns: list[str],
    num_formats: list[str] | None = None,
    bold_cols: set[int] | None = None,
    font_size: float = 9.5,
    base_row_height: float = 20.0,
    wrap_widths: list[int] | None = None,
    add_bottom_navy: bool = True,
) -> int:
    """Write formatted zebra-striped rows and return the next free row index."""
    bold_cols = bold_cols or set()
    n_rows = len(rows)
    for r_offset, vals in enumerate(rows):
        r = start_row + r_offset
        is_last = add_bottom_navy and (r_offset == n_rows - 1)
        zebra = r_offset % 2 == 1
        fill = PatternFill(start_color=ZEBRA_BG if zebra else WHITE, end_color=ZEBRA_BG if zebra else WHITE, fill_type="solid")
        border = Border(bottom=MED_NAVY if is_last else THIN_GRAY)

        max_lines = 1
        for col_idx, val in enumerate(vals, start=1):
            c = ws.cell(row=r, column=col_idx, value=val)
            c.fill = fill
            c.border = border
            if num_formats and col_idx <= len(num_formats) and num_formats[col_idx - 1]:
                c.number_format = num_formats[col_idx - 1]
            c.font = Font(name=FONT_FAMILY, size=font_size, bold=(col_idx in bold_cols), color=INK)
            c.alignment = Alignment(horizontal=aligns[col_idx - 1], vertical="center", wrap_text=True)
            if wrap_widths and isinstance(val, str):
                w = max(10, wrap_widths[col_idx - 1] - 3)
                lines = sum(max(1, math.ceil(len(seg) / w)) for seg in val.split("\n"))
                max_lines = max(max_lines, lines)
        ws.row_dimensions[r].height = max(base_row_height, max_lines * 13.5 + 6)
    return start_row + n_rows


def _finalize_sheet(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    col_widths: list[int],
    *,
    header_row: int,
    last_data_row: int,
    enable_autofilter: bool = False,
    fit_one_page_tall: bool = False,
) -> None:
    for idx, w in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w
    ws.freeze_panes = f"A{header_row + 1}"
    if enable_autofilter and last_data_row > header_row:
        last_col = get_column_letter(len(col_widths))
        ws.auto_filter.ref = f"A{header_row}:{last_col}{last_data_row}"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1 if fit_one_page_tall else 0


# ---------------------------------------------------------------------------
# Table 1 (A1): Complete 59-Variable Registry
# ---------------------------------------------------------------------------
def _export_table01_registry(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table01_variable_registry.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Table A1 (Variable Registry)"
    _configure_print_setup(ws, landscape=True)

    variables = ctx["registry"].get("variables", [])
    headers = ["Variable", "Role / Domain", "Measurement Unit", "Expected Direction", "Primary Public Source"]
    aligns = ["left", "left", "left", "center", "left"]
    widths = [40, 18, 22, 18, 52]

    _apply_banner(
        ws,
        title=f"Table A1 (PDF Table 1): Complete Registry of All {len(variables)} Panel Variables, Units, Expected Directions, and Public Sources",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A1: Each row lists one of the 59 canonical panel variables organized by analytical role "
        "(panel identifiers, dependent variables, and four predictor domains), its measurement unit, its expected directional "
        "relationship from regional economics literature (+ higher values lift outdoor recreation; − reduces it; ± competing forces), "
        "and its official federal or institutional data source.",
        n_cols=len(headers),
        est_chars_per_line=145,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    role_map = {
        ("identifier", "identifier"): "Identifier",
        ("target_primary", "target"): "Primary Target",
        ("target_secondary", "target"): "Secondary Target",
    }
    domain_map = {"social": "Social", "political": "Political", "economic": "Economic", "environmental": "Environmental"}
    sign_map = {"+": "Positive (+)", "-": "Negative (−)", "+/-": "Ambiguous (±)", "na": "N/A"}

    rows = []
    for meta in variables:
        vlabel = meta.get("label", meta.get("name", "—"))
        sec_lbl = role_map.get((meta.get("role", ""), meta.get("domain", "")), domain_map.get(meta.get("domain", ""), "—"))
        unit_raw = meta.get("units", "—")
        unit_clean = UNIT_LABELS.get(unit_raw, unit_raw.replace("_", " "))
        sign_clean = sign_map.get(meta.get("expected_sign", "na"), "—")
        src = meta.get("source", "—")
        rows.append([vlabel, sec_lbl, unit_clean, sign_clean, src])

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, bold_cols={1}, wrap_widths=widths)
    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, enable_autofilter=True)
    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Table 2 (A2): Missingness Audit
# ---------------------------------------------------------------------------
def _export_table02_missingness(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table02_missingness_audit.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Table A2 (Missingness Audit)"
    _configure_print_setup(ws, landscape=True)

    reg_label_by_name = {m.get("name", ""): m.get("label", m.get("name", "")) for m in ctx["registry"].get("variables", [])}
    miss_df = ctx["miss_df"]
    nz = miss_df[miss_df["n_missing"] > 0].sort_values(["missing_pct", "variable"], ascending=[False, True])
    nz_core = nz[~nz["variable"].str.endswith("_lag1")].copy()

    headers = ["Variable", "Domain", "Valid Obs.", "Missing Obs.", "Missing Share", "Affected Years", "Reason for Missingness"]
    aligns = ["left", "left", "right", "right", "right", "left", "left"]
    fmts = ["@", "@", "#,##0", "#,##0", "0.0%", "@", "@"]
    widths = [44, 19, 12, 13, 14, 20, 44]

    _apply_banner(
        ws,
        title="Table A2 (PDF Table 2): Missingness Audit for All Base Panel Variables with Non-Zero Missing Observations (700 State-Years)",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A2: Out of 700 possible state-year observations (50 states × 14 years), this audit lists every "
        "base variable with any missing values, the count and share missing, the affected calendar years, and the specific cause. "
        "Nearly all missingness reflects either the initial 2012 panel year (no prior year for growth rates) or standard 1-year federal publishing lags for 2025.",
        n_cols=len(headers),
        est_chars_per_line=155,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    rows = []
    for _, r in nz_core.iterrows():
        raw_v = str(r["variable"])
        clean_v, reason = DERIVED_VAR_LABELS.get(
            raw_v, (reg_label_by_name.get(raw_v, raw_v.replace("_", " ").title()), "Source reporting gap")
        )
        dom_clean = DOMAIN_TITLE_MAP.get(str(r["domain"]), str(r["domain"]).title())
        myrs = fmt_year_ranges(r["missing_years"]).replace("--", "–")
        rows.append([clean_v, dom_clean, int(r["n_obs"]), int(r["n_missing"]), float(r["missing_pct"]) / 100.0, myrs, reason])

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, num_formats=fmts, bold_cols={1}, wrap_widths=widths)
    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, enable_autofilter=True, fit_one_page_tall=True)
    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Table 3 (A3): Tier 1 Cross-Validation Benchmarks (Formatted + Tidy Numeric)
# ---------------------------------------------------------------------------
def _export_table03_cv_accuracy(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table03_cv_accuracy.xlsx"
    wb = openpyxl.Workbook()

    # Sheet 1: Exact Appendix Formatted Table
    ws = wb.active
    ws.title = "Table A3 (CV Accuracy)"
    _configure_print_setup(ws, landscape=True)

    cv_df = ctx["cv_df"]
    headers = [
        "Target Outcome",
        "Model Family",
        "Temporal CV (2020–25)",
        "Temporal CV (2022–25)",
        "Spatial-Block CV (8 Regions)",
        "LOSO CV (50 States)",
    ]
    aligns = ["left", "left", "right", "right", "right", "right"]
    widths = [34, 18, 22, 22, 24, 22]

    _apply_banner(
        ws,
        title="Table A3 (PDF Table 3): Complete Tier 1 Panel-Aware Cross-Validation Accuracy — RMSE (R²) Across All 9 Target Outcomes",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A3: Each cell reports Out-of-Sample RMSE (typical prediction error in the outcome's native units—lower "
        "is better) followed in parentheses by Out-of-Sample R² (share of unseen variation explained—higher is better; negative values "
        "indicate forecasting through an unprecedented shock like COVID-19 performed worse than predicting the historical average). "
        "See Sheet 2 ('Numeric (Tidy)') for separated live numeric RMSE, MAE, and R² columns.",
        n_cols=len(headers),
        est_chars_per_line=140,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    rows = []
    tidy_rows = []
    scheme_labels = {
        "expanding_window": "Temporal CV (2020–25)",
        "expanding_window_2022_2025": "Temporal CV (2022–25)",
        "spatial_block_bea": "Spatial-Block CV (8 Regions)",
        "loso_state": "LOSO CV (50 States)",
    }

    for sk, slbl in SPEC_SHORT.items():
        if sk == "log_orsa_real_va_pc":
            continue
        sub_s = cv_df[cv_df["spec_key"] == sk]
        for mk, mlbl in MODEL_SHORT.items():
            sub_m = sub_s[sub_s["model"] == mk].set_index("cv_scheme")
            if sub_m.empty:
                continue

            def _cell(scheme: str, df_m: pd.DataFrame = sub_m) -> str:
                if scheme not in df_m.index:
                    return "—"
                row = df_m.loc[scheme]
                return f"{row['rmse']:.2f} ({row['r2']:.3f})"

            rows.append([slbl, mlbl, _cell("expanding_window"), _cell("expanding_window_2022_2025"), _cell("spatial_block_bea"), _cell("loso_state")])
            for sch_key, sch_lbl in scheme_labels.items():
                if sch_key in sub_m.index:
                    row = sub_m.loc[sch_key]
                    tidy_rows.append([
                        slbl,
                        mlbl,
                        sch_lbl,
                        float(row["rmse"]),
                        float(row["mae"]) if "mae" in row and pd.notna(row["mae"]) else None,
                        float(row["r2"]),
                        int(row["n_eval"]) if "n_eval" in row and pd.notna(row["n_eval"]) else None,
                    ])

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, bold_cols={1}, wrap_widths=widths)
    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, enable_autofilter=True)

    # Sheet 2: Separated Live Numeric Data
    ws2 = wb.create_sheet(title="Numeric (Tidy)")
    _configure_print_setup(ws2, landscape=True)
    h2 = ["Target Outcome", "Model Family", "Cross-Validation Protocol", "Out-of-Sample RMSE", "Out-of-Sample MAE", "Out-of-Sample R²", "Eval Obs. (N)"]
    a2 = ["left", "left", "left", "right", "right", "right", "right"]
    f2 = ["@", "@", "@", "0.000", "0.000", "0.000", "#,##0"]
    w2 = [34, 18, 26, 20, 18, 18, 14]
    _apply_banner(ws2, title="Table A3 — Separated Live Numeric Cross-Validation Metrics (RMSE, MAE, R²)", subtitle=SUBTITLE_BASE, n_cols=len(h2))
    _style_header_row(ws2, 4, h2, a2)
    n2 = _write_table_rows(ws2, 5, tidy_rows, aligns=a2, num_formats=f2, bold_cols={1}, wrap_widths=w2)
    _finalize_sheet(ws2, w2, header_row=4, last_data_row=n2 - 1, enable_autofilter=True)

    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Table 4 (A4): Optuna Hyperparameter Regularization Guardrails
# ---------------------------------------------------------------------------
def _export_table04_hyperparameters(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table04_hyperparameters.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Table A4 (Regularization)"
    _configure_print_setup(ws, landscape=True)

    tuned = ctx["tuned"]
    hp_specs = [
        "orsa_real_va_yoy_pct",
        "orsa_real_va_yoy_pct_nocovid",
        "orsa_gdp_share_pct",
        "orsa_conv_real_va_yoy_pct",
        "orsa_supp_real_va_yoy_pct",
    ]
    headers = ["Target Outcome", "Selected Tree Model", "Max Depth", "Trees", "Learning Rate", "Regularization & Sampling Guards"]
    aligns = ["left", "left", "center", "right", "right", "left"]
    fmts = ["@", "@", "0", "#,##0", "0.000", "@"]
    widths = [34, 20, 13, 12, 15, 56]

    _apply_banner(
        ws,
        title="Table A4 (PDF Table 4): Selected Best Regularized Tree Ensembles and Optuna-Tuned Complexity Guardrails",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A4: For each core outcome, the table identifies the top-performing tree ensemble selected on inner "
        "8-Region Spatial-Block CV alongside its tuned complexity caps: Max Depth limits how many variables can interact along one branch "
        "(strictly capped at ≤ 4), Trees and Learning Rate govern gradual step-by-step fitting, and Regularization & Sampling Guards "
        "prevent small-sample overfitting on the 50-state panel.",
        n_cols=len(headers),
        est_chars_per_line=145,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    rows = []
    for sk in hp_specs:
        best_m = tuned["best_tree_by_spec"][sk]
        p = tuned["params"][sk][best_m]
        depth = int(p.get("max_depth", p.get("depth", 0)))
        n_trees = int(p.get("n_estimators", p.get("iterations", 0)))
        lr = float(p.get("learning_rate", 0.0))
        subsample = float(p.get("subsample", 1.0))
        if best_m == "catboost":
            reg_desc = f"L2 penalty {p['l2_leaf_reg']:.1f}; row subsample {subsample:.0%}"
        elif best_m == "xgboost":
            reg_desc = (
                f"Min leaf weight {p['min_child_weight']:.1f}; L1={p['reg_alpha']:.2f}, "
                f"L2={p['reg_lambda']:.1f}; feature/row subsamples {p['colsample_bytree']:.0%}/{subsample:.0%}"
            )
        else:
            reg_desc = (
                f"Min leaf obs {p['min_child_samples']}; L1={p['reg_alpha']:.2f}, "
                f"L2={p['reg_lambda']:.1f}; feature/row subsamples {p['colsample_bytree']:.0%}/{subsample:.0%}"
            )
        rows.append([SPEC_SHORT[sk], MODEL_SHORT[best_m], depth, n_trees, lr, reg_desc])

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, num_formats=fmts, bold_cols={1}, wrap_widths=widths, base_row_height=24)
    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, fit_one_page_tall=True)
    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Table 5 (A5.1): Four-Domain TreeSHAP Attribution Share
# ---------------------------------------------------------------------------
def _export_table05_domain_shap(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table05_domain_shap.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Table A5.1 (Domain TreeSHAP)"
    _configure_print_setup(ws, landscape=True)

    dom_piv = ctx["dom_piv"]
    tuned = ctx["tuned"]
    spec_list = [
        "orsa_supp_real_va_yoy_pct",
        "orsa_real_va_yoy_pct",
        "orsa_real_va_yoy_pct_nocovid",
        "orsa_conv_real_va_yoy_pct",
        "orsa_emp_yoy_pct",
        "orsa_real_va_pc",
        "orsa_gdp_share_pct",
    ]
    headers = ["Target Outcome", "Selected Ensemble", "Economic", "Environmental", "Social", "Political", "Total Check"]
    aligns = ["left", "left", "right", "right", "right", "right", "right"]
    fmts = ["@", "@", "0.0%", "0.0%", "0.0%", "0.0%", "0.0%"]
    widths = [36, 20, 16, 17, 15, 15, 15]

    _apply_banner(
        ws,
        title="Table A5.1 (PDF Table 5): Four-Domain TreeSHAP Attribution Share (% of Total Mean |TreeSHAP|) Across All Decomposed Outcomes",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A5.1: Each row sums to 100% across the four theoretical domains, reporting the percentage share "
        "of the selected model's total explanatory influence (mean |TreeSHAP|) coming from each domain. Comparing rows from top "
        "(short-term travel/tourism swings) to bottom (long-term state GDP share) shows the shift from macroeconomics to natural and demographic endowments.",
        n_cols=len(headers),
        est_chars_per_line=135,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    rows = []
    for _idx, sk in enumerate(spec_list):
        if sk not in dom_piv.index:
            continue
        r = dom_piv.loc[sk]
        excel_row = 6 + len(rows)
        best_m = MODEL_SHORT.get(tuned["best_tree_by_spec"].get(sk, ""), "")
        rows.append([
            SPEC_SHORT.get(sk, sk),
            best_m,
            float(r["economic"]) / 100.0,
            float(r["environmental"]) / 100.0,
            float(r["social"]) / 100.0,
            float(r["political"]) / 100.0,
            f"=SUM(C{excel_row}:F{excel_row})",
        ])

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, num_formats=fmts, bold_cols={1}, wrap_widths=widths, base_row_height=22)
    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, fit_one_page_tall=True)
    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Table 6 (A5.2): Top 15 Ranked TreeSHAP Predictors (Formatted + Numeric)
# ---------------------------------------------------------------------------
def _export_table06_top15_shap(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table06_top15_shap.xlsx"
    wb = openpyxl.Workbook()

    glob_df = ctx["glob_df"]
    g_nc = glob_df[glob_df["spec_key"] == "orsa_real_va_yoy_pct_nocovid"].head(15).reset_index(drop=True)
    g_gdp = glob_df[glob_df["spec_key"] == "orsa_gdp_share_pct"].head(15).reset_index(drop=True)

    # Sheet 1: Exact Side-by-Side Appendix Table
    ws = wb.active
    ws.title = "Table A5.2 (Top 15 TreeSHAP)"
    _configure_print_setup(ws, landscape=True)

    headers = [
        "Rank",
        "Typical-Year Growth Driver (Excl. COVID)",
        "Growth Share (ρ)",
        "Long-Term ORSA Share of State GDP Driver",
        "GDP Share (ρ)",
    ]
    aligns = ["center", "left", "right", "left", "right"]
    fmts = ["0", "@", "@", "@", "@"]
    widths = [8, 46, 18, 46, 18]

    _apply_banner(
        ws,
        title="Table A5.2 (PDF Table 6): Top 15 Ranked TreeSHAP Predictors — Typical-Year Growth (Excl. COVID) vs. ORSA Share of State GDP",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A5.2: Factors are ranked 1–15 by share of total explanatory influence (mean |TreeSHAP|). "
        "Parentheses report the Spearman rank correlation (ρ) between each factor and its TreeSHAP effect (from −1.0 to +1.0), "
        "indicating whether higher values generally lift (+) or reduce (−) the outcome, or peak in intermediate ranges (near 0). "
        "See Sheet 2 ('Numeric (Separated)') for separate live numeric share and ρ columns.",
        n_cols=len(headers),
        est_chars_per_line=140,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    rows = []
    num_rows = []
    for i in range(15):
        r1 = g_nc.iloc[i]
        r2 = g_gdp.iloc[i]
        l1 = CLEAN_FEATURE_LABELS.get(r1["feature"], r1["feature_label"])
        l2 = CLEAN_FEATURE_LABELS.get(r2["feature"], r2["feature_label"])
        d1 = DOMAIN_TITLE_MAP.get(r1["domain"], str(r1["domain"]).title())
        d2 = DOMAIN_TITLE_MAP.get(r2["domain"], str(r2["domain"]).title())
        rows.append([
            i + 1,
            f"{l1} ({d1})",
            f"{r1['pct_share']:.1f}% ({r1['spearman_direction']:+.2f})",
            f"{l2} ({d2})",
            f"{r2['pct_share']:.1f}% ({r2['spearman_direction']:+.2f})",
        ])
        num_rows.append([
            i + 1,
            l1,
            d1,
            float(r1["pct_share"]) / 100.0,
            float(r1["spearman_direction"]),
            l2,
            d2,
            float(r2["pct_share"]) / 100.0,
            float(r2["spearman_direction"]),
        ])

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, num_formats=fmts, bold_cols={1}, wrap_widths=widths)
    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, fit_one_page_tall=True)

    # Sheet 2: Live Numeric Columns
    ws2 = wb.create_sheet(title="Numeric (Separated)")
    _configure_print_setup(ws2, landscape=True)
    h2 = [
        "Rank",
        "Typical-Year Growth Factor",
        "Domain (Growth)",
        "Growth Share (%)",
        "Growth Spearman ρ",
        "ORSA GDP Share Factor",
        "Domain (GDP Share)",
        "GDP Share (%)",
        "GDP Share Spearman ρ",
    ]
    a2 = ["center", "left", "left", "right", "right", "left", "left", "right", "right"]
    f2 = ["0", "@", "@", "0.0%", "+0.00;-0.00;0.00", "@", "@", "0.0%", "+0.00;-0.00;0.00"]
    w2 = [8, 38, 16, 16, 17, 38, 18, 15, 19]
    _apply_banner(ws2, title="Table A5.2 — Separated Live Numeric TreeSHAP Shares & Spearman Rank Correlations", subtitle=SUBTITLE_BASE, n_cols=len(h2))
    _style_header_row(ws2, 4, h2, a2)
    n2 = _write_table_rows(ws2, 5, num_rows, aligns=a2, num_formats=f2, bold_cols={1}, wrap_widths=w2)
    _finalize_sheet(ws2, w2, header_row=4, last_data_row=n2 - 1, fit_one_page_tall=True)

    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Table 7 (A5.3): Top 10 Pairwise TreeSHAP Interaction Strengths
# ---------------------------------------------------------------------------
def _export_table07_shap_interactions(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table07_shap_interactions.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Table A5.3 (Interactions)"
    _configure_print_setup(ws, landscape=True)

    inter_nc = ctx["inter_nc"]
    inter_gdp = ctx["inter_gdp"]

    headers = [
        "Rank",
        "Typical-Year Growth Interaction Pair",
        "Avg. Magnitude (pp)",
        "ORSA GDP Share Interaction Pair",
        "Avg. Magnitude (pp)",
    ]
    aligns = ["center", "left", "right", "left", "right"]
    fmts = ["0", "@", "0.000", "@", "0.000"]
    widths = [8, 56, 18, 56, 18]

    _apply_banner(
        ws,
        title="Table A5.3 (PDF Table 7): Top 10 Pairwise TreeSHAP Interaction Strengths (Average Absolute Interaction Magnitude)",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A5.3: Each numeric value reports the pair's average absolute joint interaction (mean |SHAP interaction|) "
        "in percentage points of annual growth on the left and percentage points of state GDP share on the right. Larger values "
        "indicate factor pairs that amplify or dampen each other beyond their separate main effects.",
        n_cols=len(headers),
        est_chars_per_line=150,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    rows = []
    for i in range(10):
        r1 = inter_nc.iloc[i]
        r2 = inter_gdp.iloc[i]
        p1 = f"{CLEAN_FEATURE_LABELS.get(r1['feature_1'], r1['label_1'])} × {CLEAN_FEATURE_LABELS.get(r1['feature_2'], r1['label_2'])}"
        p2 = f"{CLEAN_FEATURE_LABELS.get(r2['feature_1'], r2['label_1'])} × {CLEAN_FEATURE_LABELS.get(r2['feature_2'], r2['label_2'])}"
        rows.append([i + 1, p1, float(r1["mean_abs_interaction"]), p2, float(r2["mean_abs_interaction"])])

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, num_formats=fmts, bold_cols={1}, wrap_widths=widths)
    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, fit_one_page_tall=True)
    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Table 8 (A6.1): DoubleML (LinearDML) vs. TWFE (PanelOLS) Comparison
# ---------------------------------------------------------------------------
def _export_table08_dml_vs_twfe(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table08_dml_vs_twfe.xlsx"
    wb = openpyxl.Workbook()

    comp_df = ctx["comp_df"]

    # Sheet 1: Exact Formatted Comparison Table
    ws = wb.active
    ws.title = "Table A6.1 (DML vs TWFE)"
    _configure_print_setup(ws, landscape=True)

    headers = [
        "Target Outcome",
        "Policy or Environmental Lever",
        "DoubleML (LinearDML) ATE (SE, p)",
        "TWFE (PanelOLS) Coef. (DK SE, p)",
    ]
    aligns = ["left", "left", "left", "left"]
    widths = [34, 42, 30, 30]

    _apply_banner(
        ws,
        title="Table A6.1 (PDF Table 8): Complete Tier 3 Causal Comparison — LinearDML vs. PanelOLS TWFE (Driscoll–Kraay SE)",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A6.1: Each row compares our orthogonalized LinearDML Average Treatment Effect (ATE) against a standard "
        "Two-Way Fixed Effects (TWFE) linear slope for the same outcome and policy or hazard lever. Cells display the point estimate "
        "followed in parentheses by its standard error and p-value (*** p < 0.001, ** p < 0.01, * p < 0.05). Multiply Log Real ORSA VA "
        "per Capita estimates by 100 for approximate percentage effects. See Sheet 2 ('Numeric (Full Stats)') for separated numeric values.",
        n_cols=len(headers),
        est_chars_per_line=145,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    rows = []
    num_rows = []
    for _, r in comp_df.iterrows():
        sk_lbl = SPEC_SHORT.get(r["spec_key"], r["spec_key"])
        tr_clean = _clean_treatment_label(str(r["treatment_label"]))
        dml_s = f"{r['dml_ate']:+.3f} ({r['dml_se']:.3f}, {fmt_p(r['dml_pval'])})"
        has_twfe = pd.notna(r["twfe_coef"])
        twfe_s = f"{r['twfe_coef']:+.3f} ({r['twfe_se_dk']:.3f}, {fmt_p(r['twfe_pval_dk'])})" if has_twfe else "—"
        rows.append([sk_lbl, tr_clean, dml_s, twfe_s])
        num_rows.append([
            sk_lbl,
            tr_clean,
            float(r["dml_ate"]),
            float(r["dml_se"]),
            float(r["dml_pval"]),
            float(r["twfe_coef"]) if has_twfe else None,
            float(r["twfe_se_dk"]) if has_twfe else None,
            float(r["twfe_pval_dk"]) if has_twfe else None,
        ])

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, bold_cols={1}, wrap_widths=widths)
    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, enable_autofilter=True)

    # Sheet 2: Separated Live Numeric Values
    ws2 = wb.create_sheet(title="Numeric (Full Stats)")
    _configure_print_setup(ws2, landscape=True)
    h2 = [
        "Target Outcome",
        "Policy or Environmental Lever",
        "DoubleML ATE",
        "DoubleML SE",
        "DoubleML p-value",
        "TWFE Coef.",
        "TWFE DK SE",
        "TWFE DK p-value",
    ]
    a2 = ["left", "left", "right", "right", "right", "right", "right", "right"]
    f2 = ["@", "@", "+0.0000;-0.0000;0.0000", "0.0000", "0.0000", "+0.0000;-0.0000;0.0000", "0.0000", "0.0000"]
    w2 = [34, 42, 15, 14, 17, 15, 14, 17]
    _apply_banner(ws2, title="Table A6.1 — Separated Live Numeric DoubleML & TWFE Causal Estimates", subtitle=SUBTITLE_BASE, n_cols=len(h2))
    _style_header_row(ws2, 4, h2, a2)
    n2 = _write_table_rows(ws2, 5, num_rows, aligns=a2, num_formats=f2, bold_cols={1}, wrap_widths=w2)
    _finalize_sheet(ws2, w2, header_row=4, last_data_row=n2 - 1, enable_autofilter=True)

    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Table 9 (A6.2): Complete Two-Way Fixed Effects (PanelOLS) Regression Table
# ---------------------------------------------------------------------------
def _export_table09_twfe_regressions(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table09_twfe_regressions.xlsx"
    wb = openpyxl.Workbook()

    twfe_df = ctx["twfe_df"]
    fit_idx = ctx["fit_df"].set_index("spec_key")
    twfe_specs = [
        ("orsa_real_va_yoy_pct", "All-Year Growth"),
        ("orsa_real_va_yoy_pct_nocovid", "Excl. COVID"),
        ("orsa_conv_real_va_yoy_pct", "Conventional"),
        ("orsa_supp_real_va_yoy_pct", "Supporting"),
        ("orsa_gdp_share_pct", "GDP Share"),
        ("log_orsa_real_va_pc", "Log VA/Cap"),
    ]
    twfe_vars = list(twfe_df[twfe_df["spec_key"] == "orsa_real_va_yoy_pct"]["variable"])

    # Sheet 1: Formatted 6-Column Regression Table
    ws = wb.active
    ws.title = "Table A6.2 (TWFE Regressions)"
    _configure_print_setup(ws, landscape=True)

    headers = ["Predictor"] + [lbl for _, lbl in twfe_specs]
    aligns = ["left"] + ["right"] * len(twfe_specs)
    widths = [44, 18, 18, 18, 18, 19, 19]

    _apply_banner(
        ws,
        title="Table A6.2 (PDF Table 9): Complete Two-Way Fixed Effects (PanelOLS) Estimates Across Six Specifications (State + Year FE)",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A6.2: Each column shows a separate Two-Way Fixed Effects regression absorbing both State and Year "
        "Fixed Effects, reporting slope coefficients with Driscoll–Kraay standard errors in parentheses (*** p < 0.001, ** p < 0.01, "
        "* p < 0.05). Columns 1–4 measure percentage-point changes in annual growth; GDP Share measures percentage points of state GDP; "
        "Log VA/Cap measures approximate proportional changes (multiply by 100 for %). See Sheet 2 ('Numeric (Full Stats)') for raw floats.",
        n_cols=len(headers),
        est_chars_per_line=155,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    rows = []
    for v in twfe_vars:
        vlbl = TWFE_VAR_LABELS.get(v, v)
        row_cells = [vlbl]
        for sk, _ in twfe_specs:
            sub = twfe_df[(twfe_df["spec_key"] == sk) & (twfe_df["variable"] == v)]
            if sub.empty:
                row_cells.append("—")
            else:
                r = sub.iloc[0]
                st = fmt_sig_stars(r["pval_driscoll_kraay"])
                dec = 3 if sk in ("log_orsa_real_va_pc", "orsa_gdp_share_pct") else 2
                row_cells.append(f"{r['coef']:+.{dec}f}{st} ({r['se_driscoll_kraay']:.{dec}f})")
        rows.append(row_cells)

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, bold_cols={1}, wrap_widths=widths, add_bottom_navy=False)

    # Summary statistics footer (Observations, Inclusive R², F-Statistic)
    bench_fill = PatternFill(start_color=BENCHMARK_BG, end_color=BENCHMARK_BG, fill_type="solid")
    summary_specs = [
        ("Observations (N)", [int(fit_idx.loc[sk, "n_obs"]) for sk, _ in twfe_specs], "#,##0"),
        ("Inclusive R²", [float(fit_idx.loc[sk, "r2_inclusive"]) for sk, _ in twfe_specs], "0.000"),
        ("Model F-Statistic", [float(fit_idx.loc[sk, "f_stat"]) for sk, _ in twfe_specs], "0.00"),
    ]
    for s_idx, (s_lbl, s_vals, s_fmt) in enumerate(summary_specs):
        r = next_r + s_idx
        ws.row_dimensions[r].height = 20
        top_side = THIN_NAVY if s_idx == 0 else None
        bot_side = MED_NAVY if s_idx == len(summary_specs) - 1 else THIN_GRAY
        border = Border(top=top_side, bottom=bot_side)
        c0 = ws.cell(row=r, column=1, value=s_lbl)
        c0.font = Font(name=FONT_FAMILY, size=9.5, bold=True, color=AGGIE_BLUE)
        c0.fill = bench_fill
        c0.border = border
        c0.alignment = Alignment(horizontal="left", vertical="center")
        for col_idx, val in enumerate(s_vals, start=2):
            c = ws.cell(row=r, column=col_idx, value=val)
            c.font = Font(name=FONT_FAMILY, size=9.5, bold=True, color=AGGIE_BLUE)
            c.fill = bench_fill
            c.border = border
            c.number_format = s_fmt
            c.alignment = Alignment(horizontal="right", vertical="center")

    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, fit_one_page_tall=True)

    # Sheet 2: Tidy Numeric Regression Statistics (including both DK and State-Clustered SEs)
    ws2 = wb.create_sheet(title="Numeric (Full Stats)")
    _configure_print_setup(ws2, landscape=True)
    has_cl = "se_clustered" in twfe_df.columns
    h2 = ["Specification", "Predictor", "Coefficient", "Driscoll–Kraay SE", "DK p-value"]
    a2 = ["left", "left", "right", "right", "right"]
    f2 = ["@", "@", "+0.0000;-0.0000;0.0000", "0.0000", "0.0000"]
    w2 = [24, 44, 15, 18, 14]
    if has_cl:
        h2.extend(["State-Clustered SE", "Clustered p-value"])
        a2.extend(["right", "right"])
        f2.extend(["0.0000", "0.0000"])
        w2.extend([19, 17])

    tidy_twfe = []
    for sk, slbl in twfe_specs:
        sub = twfe_df[twfe_df["spec_key"] == sk]
        for _, r in sub.iterrows():
            entry = [
                slbl,
                TWFE_VAR_LABELS.get(r["variable"], r["variable"]),
                float(r["coef"]),
                float(r["se_driscoll_kraay"]),
                float(r["pval_driscoll_kraay"]),
            ]
            if has_cl:
                entry.extend([
                    float(r["se_clustered"]) if pd.notna(r["se_clustered"]) else None,
                    float(r["pval_clustered"]) if "pval_clustered" in r and pd.notna(r["pval_clustered"]) else None,
                ])
            tidy_twfe.append(entry)

    _apply_banner(ws2, title="Table A6.2 — Full Numeric PanelOLS TWFE Estimates (Driscoll–Kraay & State-Clustered SEs)", subtitle=SUBTITLE_BASE, n_cols=len(h2))
    _style_header_row(ws2, 4, h2, a2)
    n2 = _write_table_rows(ws2, 5, tidy_twfe, aligns=a2, num_formats=f2, bold_cols={1}, wrap_widths=w2)
    _finalize_sheet(ws2, w2, header_row=4, last_data_row=n2 - 1, enable_autofilter=True)

    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Table 10 (A6.3): CausalForestDML Subgroup Heterogeneity (CATEs)
# ---------------------------------------------------------------------------
def _export_table10_cate_heterogeneity(ctx: dict[str, Any], out_dir: Path) -> Path:
    target = out_dir / "appendix_table10_cate_heterogeneity.xlsx"
    wb = openpyxl.Workbook()

    cate_df = ctx["cate_df"]

    # Sheet 1: Exact Formatted Tertile Comparison Table
    ws = wb.active
    ws.title = "Table A6.3 (CATE Subgroups)"
    _configure_print_setup(ws, landscape=True)

    headers = [
        "Policy or Hazard Lever",
        "Structural Modifier",
        "Low Third (T1) Mean [95% CI]",
        "Middle Third (T2) Mean [95% CI]",
        "High Third (T3) Mean [95% CI]",
    ]
    aligns = ["left", "left", "right", "right", "right"]
    widths = [42, 34, 24, 24, 24]

    _apply_banner(
        ws,
        title="Table A6.3 (PDF Table 10): CausalForestDML Conditional Average Treatment Effects (Mean CATE [95% CI]) on Annual Real ORSA Growth",
        subtitle=SUBTITLE_BASE,
        n_cols=len(headers),
    )
    _add_guide_row(
        ws,
        3,
        "How to read Table A6.3: Each row splits the 50 states into Low (bottom third, T1), Middle (middle third, T2), and High "
        "(top third, T3) groups along a structural modifier. Cells report estimated mean annual growth effects (in percentage points) "
        "with 95% confidence intervals in brackets; intervals crossing zero indicate no statistically distinguishable subgroup difference. "
        "See Sheet 2 ('Numeric (Full CIs)') for separated numeric means and CI bounds.",
        n_cols=len(headers),
        est_chars_per_line=150,
    )
    ws.row_dimensions[4].height = 6
    _style_header_row(ws, 5, headers, aligns)

    rows = []
    num_rows = []
    for (tr, mod), grp in cate_df.groupby(["treatment_label", "modifier"], sort=False):
        t1 = grp[grp["modifier_group"].str.startswith("Low")].iloc[0]
        t2 = grp[grp["modifier_group"].str.startswith("Medium")].iloc[0]
        t3 = grp[grp["modifier_group"].str.startswith("High")].iloc[0]
        tr_clean = _clean_treatment_label(str(tr))
        ml = MOD_LABELS.get(mod, mod)
        rows.append([
            tr_clean,
            ml,
            f"{t1['cate_mean']:+.2f} [{t1['cate_ci_low']:+.2f}, {t1['cate_ci_high']:+.2f}]",
            f"{t2['cate_mean']:+.2f} [{t2['cate_ci_low']:+.2f}, {t2['cate_ci_high']:+.2f}]",
            f"{t3['cate_mean']:+.2f} [{t3['cate_ci_low']:+.2f}, {t3['cate_ci_high']:+.2f}]",
        ])
        for grp_lbl, row_t in (("Low Third (T1)", t1), ("Middle Third (T2)", t2), ("High Third (T3)", t3)):
            num_rows.append([
                tr_clean,
                ml,
                grp_lbl,
                float(row_t["cate_mean"]),
                float(row_t["cate_ci_low"]),
                float(row_t["cate_ci_high"]),
            ])

    next_r = _write_table_rows(ws, 6, rows, aligns=aligns, bold_cols={1}, wrap_widths=widths)
    _finalize_sheet(ws, widths, header_row=5, last_data_row=next_r - 1, fit_one_page_tall=True)

    # Sheet 2: Live Numeric CATE Estimates & 95% CIs
    ws2 = wb.create_sheet(title="Numeric (Full CIs)")
    _configure_print_setup(ws2, landscape=True)
    h2 = ["Policy or Hazard Lever", "Structural Modifier", "Modifier Tertile", "Mean CATE (pp)", "95% CI Low (pp)", "95% CI High (pp)"]
    a2 = ["left", "left", "left", "right", "right", "right"]
    f2 = ["@", "@", "@", "+0.000;-0.000;0.000", "+0.000;-0.000;0.000", "+0.000;-0.000;0.000"]
    w2 = [42, 34, 18, 17, 17, 17]
    _apply_banner(ws2, title="Table A6.3 — Separated Live Numeric CausalForestDML Subgroup CATE Estimates & 95% CIs", subtitle=SUBTITLE_BASE, n_cols=len(h2))
    _style_header_row(ws2, 4, h2, a2)
    n2 = _write_table_rows(ws2, 5, num_rows, aligns=a2, num_formats=f2, bold_cols={1}, wrap_widths=w2)
    _finalize_sheet(ws2, w2, header_row=4, last_data_row=n2 - 1, enable_autofilter=True)

    wb.save(target)
    return target


# ---------------------------------------------------------------------------
# Public Orchestrator
# ---------------------------------------------------------------------------
def export_all_appendix_tables_xlsx(
    ctx: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Path]:
    """Export all 10 Technical Appendix tables as styled Excel (.xlsx) workbooks."""
    if ctx is None:
        from src.reporting.build_reports import compute_report_context

        ctx = compute_report_context()

    target_dir = out_dir or (PATHS.outputs_tables / "technical_appendix")
    target_dir.mkdir(parents=True, exist_ok=True)

    exporters = [
        ("appendix_table01_xlsx", _export_table01_registry),
        ("appendix_table02_xlsx", _export_table02_missingness),
        ("appendix_table03_xlsx", _export_table03_cv_accuracy),
        ("appendix_table04_xlsx", _export_table04_hyperparameters),
        ("appendix_table05_xlsx", _export_table05_domain_shap),
        ("appendix_table06_xlsx", _export_table06_top15_shap),
        ("appendix_table07_xlsx", _export_table07_shap_interactions),
        ("appendix_table08_xlsx", _export_table08_dml_vs_twfe),
        ("appendix_table09_xlsx", _export_table09_twfe_regressions),
        ("appendix_table10_xlsx", _export_table10_cate_heterogeneity),
    ]

    outputs: dict[str, Path] = {}
    for key, fn in exporters:
        p = fn(ctx, target_dir)
        outputs[key] = p
        logger.info("Exported %s: %s (%.1f KB)", key, p.name, p.stat().st_size / 1024.0)
    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = export_all_appendix_tables_xlsx()
    for k, p in out.items():
        print(f"{k}: {p} ({p.stat().st_size / 1024.0:.1f} KB)")
