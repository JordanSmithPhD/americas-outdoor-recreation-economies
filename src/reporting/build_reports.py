"""Automated assembly of the Executive Policy Report and Peer-Review Technical Appendix.

Strictly separates executive findings from statistical methodology:

1. ``outputs/report/policy_report.{md,tex,pdf}`` — Executive Policy Report titled
   *"What's Driving the Growth of the Outdoor Recreation Industry Across the U.S.?"*
   written in plain, authoritative Economist/HBR prose with zero statistical,
   econometric, or machine learning terminology, standardized three-part standalone
   figure captions, and all 8 jargon-free executive figures.
2. ``outputs/report/technical_appendix.{md,tex,pdf}`` — Peer-Review Technical Appendix
   housing the complete methodological architecture, Policy-to-Technical crosswalk,
   59-variable data dictionary, missingness/deflation audit, Tier 1 CV benchmarks
   (including ``fig_app01_ml_cv_benchmarks``), Optuna hyperparameters, TreeSHAP
   attribution/interaction matrices, and complete Tier 3 DoubleML vs. TWFE +
   CausalForestDML tables (including ``fig_app02_causal_dml_vs_twfe``).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PATHS, load_feature_registry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Escaping & formatting helpers
# ---------------------------------------------------------------------------
def tex_escape(text: Any) -> str:
    """Escape plain text cleanly for XeLaTeX body/table cells."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "---"
    s = str(text)
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("->", r"$\to$"),
        ("→", r"$\to$"),
        ("≤", r"$\le$"),
        ("≥", r"$\ge$"),
        ("±", r"$\pm$"),
        ("×", r"$\times$"),
        ("²", r"$^2$"),
        ("³", r"$^3$"),
        ("°", r"$^\circ$"),
        ("µ", r"$\mu$"),
        ("−", r"$-$"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def fmt_p(p: float) -> str:
    """Format p-value cleanly with '=' or '<' prefix and significance stars."""
    if pd.isna(p):
        return "---"
    if p < 0.001:
        return "p<0.001***"
    if p < 0.01:
        return f"p={p:.3f}**"
    if p < 0.05:
        return f"p={p:.3f}*"
    return f"p={p:.3f}"


def fmt_year_ranges(raw: Any) -> str:
    """Compress comma-separated missing years into clean human-readable ranges."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "---"
    s = str(raw).strip()
    if not s:
        return "---"
    try:
        yrs = sorted({int(x.strip()) for x in s.split(",") if x.strip().isdigit()})
    except Exception:
        return s[:30]
    if not yrs:
        return s[:30]
    ranges: list[str] = []
    start = prev = yrs[0]
    for y in yrs[1:]:
        if y == prev + 1:
            prev = y
        else:
            ranges.append(f"{start}" if start == prev else f"{start}--{prev}")
            start = prev = y
    ranges.append(f"{start}" if start == prev else f"{start}--{prev}")
    return ", ".join(ranges)


def fmt_sig_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Live statistical computation from processed artifacts
# ---------------------------------------------------------------------------
def compute_report_context() -> dict[str, Any]:
    """Load all verified empirical artifacts and compute headline metrics dynamically."""
    panel = pd.read_parquet(PATHS.data_processed / "panel.parquet")
    registry = load_feature_registry()
    miss_df = pd.read_csv(PATHS.data_processed / "missingness_audit.csv")
    cv_df = pd.read_csv(PATHS.outputs_tables / "cv_performance_summary.csv")
    dom_df = pd.read_csv(PATHS.outputs_tables / "shap_domain_importance.csv")
    glob_df = pd.read_csv(PATHS.outputs_tables / "shap_global_importance.csv")
    comp_df = pd.read_csv(PATHS.outputs_tables / "twfe_vs_dml_comparison.csv")
    twfe_df = pd.read_csv(PATHS.outputs_tables / "twfe_regression_results.csv")
    fit_df = pd.read_csv(PATHS.outputs_tables / "twfe_model_fit.csv")
    cate_df = pd.read_csv(PATHS.outputs_tables / "dml_cate_heterogeneity.csv")
    inter_nc = pd.read_csv(PATHS.outputs / "modeling" / "shap" / "shap_interactions_orsa_real_va_yoy_pct_nocovid.csv")
    inter_gdp = pd.read_csv(PATHS.outputs / "modeling" / "shap" / "shap_interactions_orsa_gdp_share_pct.csv")
    with open(PATHS.outputs / "modeling" / "tuned_hyperparameters.json", encoding="utf-8") as f:
        tuned = json.load(f)

    # National 50-state aggregates
    y12 = panel[panel["year"] == 2012].set_index("state_fips")
    y25 = panel[panel["year"] == 2025].set_index("state_fips")

    us_real_va_2012_b = float(y12["orsa_real_va"].sum()) / 1000.0
    us_real_va_2025_b = float(y25["orsa_real_va"].sum()) / 1000.0
    us_real_va_chg_b = us_real_va_2025_b - us_real_va_2012_b
    us_real_va_pct_chg = (us_real_va_2025_b / us_real_va_2012_b - 1.0) * 100.0
    us_nom_va_2025_b = float(y25["orsa_nominal_va"].sum()) / 1000.0

    us_emp_2012_m = float(y12["orsa_emp"].sum()) / 1e6
    us_emp_2025_m = float(y25["orsa_emp"].sum()) / 1e6
    us_emp_chg_k = (us_emp_2025_m - us_emp_2012_m) * 1000.0
    mean_comp_2012 = float(y12["orsa_real_comp_per_worker"].mean())
    mean_comp_2025 = float(y25["orsa_real_comp_per_worker"].mean())
    mean_comp_chg = mean_comp_2025 - mean_comp_2012

    # 2020 COVID structural divergence
    y20 = panel[panel["year"] == 2020]
    y21 = panel[panel["year"] == 2021]
    y22 = panel[panel["year"] == 2022]
    conv_2020 = float(y20["orsa_conv_real_va_yoy_pct"].mean())
    supp_2020 = float(y20["orsa_supp_real_va_yoy_pct"].mean())
    supp_2021 = float(y21["orsa_supp_real_va_yoy_pct"].mean())
    supp_2022 = float(y22["orsa_supp_real_va_yoy_pct"].mean())
    conv_sd = float(panel["orsa_conv_real_va_yoy_pct"].std())
    supp_sd = float(panel["orsa_supp_real_va_yoy_pct"].std())

    # State-level leaderboard (2012–2025)
    state_tbl = pd.DataFrame(
        {
            "state_abbr": y25["state_abbr"],
            "state_name": y25["state_name"],
            "bea_region": y25["bea_region"],
            "real_va_2012_b": y12["orsa_real_va"] / 1000.0,
            "real_va_2025_b": y25["orsa_real_va"] / 1000.0,
            "cagr_pct": (((y25["orsa_real_va"] / y12["orsa_real_va"]) ** (1.0 / 13.0)) - 1.0) * 100.0,
            "gdp_share_2012": y12["orsa_gdp_share_pct"],
            "gdp_share_2025": y25["orsa_gdp_share_pct"],
            "real_va_pc_2025": y25["orsa_real_va_pc"],
            "conv_share_2025": y25["orsa_conv_share_pct"],
            "has_oor_2025": y25["has_state_oor"].astype(int),
            "public_land_pct": y25["public_land_share_pct"],
        }
    ).reset_index()

    top5_cagr = state_tbl.nlargest(5, "cagr_pct").reset_index(drop=True)
    bot5_cagr = state_tbl.nsmallest(5, "cagr_pct").reset_index(drop=True)
    med_cagr = float(state_tbl["cagr_pct"].median())
    med_gdp_share = float(state_tbl["gdp_share_2025"].median())

    # Regional growth summary
    reg12 = panel[panel["year"] == 2012].groupby("bea_region")["orsa_real_va"].sum()
    reg25 = panel[panel["year"] == 2025].groupby("bea_region")["orsa_real_va"].sum()
    reg_growth = ((reg25 / reg12 - 1.0) * 100.0).sort_values(ascending=False)

    n_oor_2025 = int(y25["has_state_oor"].sum())
    dom_piv = dom_df.pivot(index="spec_key", columns="domain", values="domain_pct_share").fillna(0.0)

    def _get_dml(spec: str, tr: str) -> pd.Series:
        return comp_df[(comp_df["spec_key"] == spec) & (comp_df["treatment"] == tr)].iloc[0]

    return {
        "panel": panel,
        "registry": registry,
        "miss_df": miss_df,
        "cv_df": cv_df,
        "dom_df": dom_df,
        "dom_piv": dom_piv,
        "glob_df": glob_df,
        "comp_df": comp_df,
        "twfe_df": twfe_df,
        "fit_df": fit_df,
        "cate_df": cate_df,
        "inter_nc": inter_nc,
        "inter_gdp": inter_gdp,
        "tuned": tuned,
        "us_real_va_2012_b": us_real_va_2012_b,
        "us_real_va_2025_b": us_real_va_2025_b,
        "us_real_va_chg_b": us_real_va_chg_b,
        "us_real_va_pct_chg": us_real_va_pct_chg,
        "us_nom_va_2025_b": us_nom_va_2025_b,
        "us_emp_2012_m": us_emp_2012_m,
        "us_emp_2025_m": us_emp_2025_m,
        "us_emp_chg_k": us_emp_chg_k,
        "mean_comp_2012": mean_comp_2012,
        "mean_comp_2025": mean_comp_2025,
        "mean_comp_chg": mean_comp_chg,
        "conv_2020": conv_2020,
        "supp_2020": supp_2020,
        "supp_2021": supp_2021,
        "supp_2022": supp_2022,
        "conv_sd": conv_sd,
        "supp_sd": supp_sd,
        "state_tbl": state_tbl,
        "top5_cagr": top5_cagr,
        "bot5_cagr": bot5_cagr,
        "med_cagr": med_cagr,
        "med_gdp_share": med_gdp_share,
        "reg_growth": reg_growth,
        "n_oor_2025": n_oor_2025,
        "dml_parks_pc": _get_dml("log_orsa_real_va_pc", "parks_rec_exp_real_pc_lag1"),
        "dml_oor_pc": _get_dml("log_orsa_real_va_pc", "has_state_oor"),
        "dml_smoke_pc": _get_dml("log_orsa_real_va_pc", "poor_air_quality_days"),
        "dml_smoke_gdp": _get_dml("orsa_gdp_share_pct", "poor_air_quality_days"),
        "dml_fire_gdp": _get_dml("orsa_gdp_share_pct", "log1p_wildfire_acres_burned_per_1000sqmi"),
        "dml_fire_pc": _get_dml("log_orsa_real_va_pc", "log1p_wildfire_acres_burned_per_1000sqmi"),
    }


# ---------------------------------------------------------------------------
# Shared XeLaTeX editorial preamble (USU x Economist / HBR white theme)
# ---------------------------------------------------------------------------
def _usu_latex_preamble(doc_short_title: str, is_appendix: bool = False) -> str:
    margin = "0.78in" if not is_appendix else "0.70in"
    body_pt = "10pt" if not is_appendix else "9.5pt"
    return rf"""\documentclass[{body_pt},letterpaper]{{article}}

\usepackage[margin={margin}, top=0.88in, bottom=0.85in, headheight=16pt, headsep=14pt, footskip=24pt]{{geometry}}
\usepackage{{fontspec}}
\usepackage{{microtype}}
\usepackage[table]{{xcolor}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{tabularx}}
\usepackage{{array}}
\usepackage{{multirow}}
\usepackage{{float}}
\usepackage[section]{{placeins}}
\usepackage{{caption}}
\usepackage{{titlesec}}
\usepackage{{fancyhdr}}
\usepackage{{enumitem}}
\usepackage{{amsmath,amssymb}}
\usepackage{{tcolorbox}}
\tcbuselibrary{{skins,breakable}}
\usepackage[hidelinks,colorlinks=true,linkcolor=AggieBlue,urlcolor=SkyBlue,citecolor=AggieBlue]{{hyperref}}

\definecolor{{AggieBlue}}{{HTML}}{{0F2439}}
\definecolor{{SkyBlue}}{{HTML}}{{288DC2}}
\definecolor{{HunterGreen}}{{HTML}}{{124734}}
\definecolor{{SageGreen}}{{HTML}}{{6B9E85}}
\definecolor{{Tangerine}}{{HTML}}{{F58220}}
\definecolor{{Watermelon}}{{HTML}}{{F16278}}
\definecolor{{Sand}}{{HTML}}{{D1CBBD}}
\definecolor{{Pewter}}{{HTML}}{{A2AAAD}}
\definecolor{{Ink}}{{HTML}}{{1A1F24}}
\definecolor{{FooterGray}}{{HTML}}{{59626A}}
\definecolor{{LightPanel}}{{HTML}}{{F7F9FB}}
\definecolor{{LightGreen}}{{HTML}}{{F3F8F5}}
\definecolor{{LightAmber}}{{HTML}}{{FEF7F1}}
\definecolor{{LightBlue}}{{HTML}}{{F2F8FC}}
\definecolor{{RuleGray}}{{HTML}}{{D8DFE5}}

\pagecolor{{white}}
\color{{Ink}}

\setmainfont{{Georgia}}[
  Scale=0.96,
  Ligatures=TeX
]
\setsansfont{{Helvetica Neue}}[
  Scale=0.95,
  BoldFont={{Helvetica Neue Bold}},
  ItalicFont={{Helvetica Neue Italic}}
]
\setmonofont{{Menlo}}[Scale=0.82]

\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{6.5pt}}
\linespread{{1.16}}

\titleformat{{\section}}
  {{\sffamily\bfseries\Large\color{{AggieBlue}}}}
  {{\thesection.}}
  {{0.55em}}
  {{}}
  [\vspace{{-4pt}}\textcolor{{AggieBlue}}{{\rule{{\linewidth}}{{1.2pt}}}}]
\titlespacing*{{\section}}{{0pt}}{{15pt}}{{8pt}}

\titleformat{{\subsection}}
  {{\sffamily\bfseries\normalsize\color{{AggieBlue}}}}
  {{\thesubsection}}
  {{0.55em}}
  {{}}
\titlespacing*{{\subsection}}{{0pt}}{{11pt}}{{4pt}}

\titleformat{{\subsubsection}}
  {{\sffamily\bfseries\small\color{{HunterGreen}}}}
  {{\thesubsubsection}}
  {{0.5em}}
  {{}}
\titlespacing*{{\subsubsection}}{{0pt}}{{8pt}}{{3pt}}

\pagestyle{{fancy}}
\fancyhf{{}}
\renewcommand{{\headrulewidth}}{{0.5pt}}
\renewcommand{{\headrule}}{{\hbox to\headwidth{{\color{{RuleGray}}\leaders\hrule height \headrulewidth\hfill}}}}
\renewcommand{{\footrulewidth}}{{0.4pt}}
\renewcommand{{\footrule}}{{\hbox to\headwidth{{\color{{RuleGray}}\leaders\hrule height \footrulewidth\hfill}}}}
\fancyhead[L]{{\sffamily\scriptsize\color{{FooterGray}} INSTITUTE OF OUTDOOR RECREATION AND TOURISM \textbar\ UTAH STATE UNIVERSITY}}
\fancyhead[R]{{\sffamily\scriptsize\color{{FooterGray}} {tex_escape(doc_short_title)}}}
\fancyfoot[L]{{\sffamily\scriptsize\color{{FooterGray}} Drivers of U.S. Outdoor Recreation Industry Growth (2012--2025)}}
\fancyfoot[R]{{\sffamily\scriptsize\bfseries\color{{AggieBlue}} Page \thepage}}

\captionsetup{{
  font={{small,sf}},
  labelfont={{bf,color=AggieBlue}},
  textfont={{color=Ink}},
  justification=raggedright,
  singlelinecheck=false,
  skip=5pt
}}

\newtcolorbox{{execbox}}[1][]{{
  enhanced,
  breakable,
  colback=LightPanel,
  colbacktitle=LightPanel,
  colframe=AggieBlue,
  coltitle=AggieBlue,
  titlerule=0.6pt,
  boxrule=0pt,
  leftrule=3.5pt,
  arc=0pt,
  left=11pt,
  right=11pt,
  top=7pt,
  bottom=7pt,
  toptitle=6pt,
  bottomtitle=4pt,
  fonttitle=\sffamily\bfseries\normalsize\color{{AggieBlue}},
  title={{#1}}
}}

\newtcolorbox{{playbookbox}}[3][]{{
  enhanced,
  breakable,
  colback=#2,
  colbacktitle=#2,
  colframe=#3,
  coltitle=AggieBlue,
  titlerule=0.6pt,
  boxrule=0.6pt,
  leftrule=4pt,
  arc=1pt,
  left=9pt,
  right=9pt,
  top=4pt,
  bottom=5pt,
  toptitle=4pt,
  bottomtitle=3pt,
  fonttitle=\sffamily\bfseries\small\color{{AggieBlue}},
  fontupper=\small,
  title={{#1}}
}}

\newcolumntype{{L}}[1]{{>{{\raggedright\arraybackslash}}p{{#1}}}}
\newcolumntype{{R}}[1]{{>{{\raggedleft\arraybackslash}}p{{#1}}}}
\newcolumntype{{C}}[1]{{>{{\centering\arraybackslash}}p{{#1}}}}

\setlist[itemize]{{leftmargin=1.35em, itemsep=2.5pt, topsep=3pt}}
\setlist[enumerate]{{leftmargin=1.5em, itemsep=2.5pt, topsep=3pt}}

\emergencystretch=1.8em
\renewcommand{{\topfraction}}{{0.88}}
\renewcommand{{\bottomfraction}}{{0.80}}
\renewcommand{{\textfraction}}{{0.10}}
\renewcommand{{\floatpagefraction}}{{0.75}}
"""


# ---------------------------------------------------------------------------
# Deliverable 1: Executive Policy Report (100% Plain-English, Zero Technical Jargon)
# ---------------------------------------------------------------------------
def build_policy_report(ctx: dict[str, Any]) -> tuple[Path, Path]:
    """Generate executive-ready policy_report.md and policy_report.tex."""
    report_dir = PATHS.outputs_report
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = PATHS.outputs_figures

    dom_piv = ctx["dom_piv"]
    top5_cagr = ctx["top5_cagr"]
    bot5_cagr = ctx["bot5_cagr"]
    reg_growth = ctx["reg_growth"]

    va12 = f"{ctx['us_real_va_2012_b']:.1f}"
    va25 = f"{ctx['us_real_va_2025_b']:.1f}"
    va_chg = f"{ctx['us_real_va_chg_b']:.1f}"
    va_pct = f"{ctx['us_real_va_pct_chg']:.1f}"
    nom25 = f"{ctx['us_nom_va_2025_b']:.1f}"
    emp12 = f"{ctx['us_emp_2012_m']:.2f}"
    emp25 = f"{ctx['us_emp_2025_m']:.2f}"
    emp_chg_k = f"{ctx['us_emp_chg_k']:,.0f}"
    comp12 = f"{ctx['mean_comp_2012']:,.0f}"
    comp25 = f"{ctx['mean_comp_2025']:,.0f}"
    comp_chg = f"{ctx['mean_comp_chg']:,.0f}"
    med_cagr = f"{ctx['med_cagr']:.1f}"

    d_parks_pct = float(ctx["dml_parks_pc"]["dml_ate"]) * 100.0
    d_oor_pct = float(ctx["dml_oor_pc"]["dml_ate"]) * 100.0
    d_smoke_pct = float(ctx["dml_smoke_pc"]["dml_ate"]) * 100.0
    d_smoke_gdp = abs(float(ctx["dml_smoke_gdp"]["dml_ate"]))
    d_fire_pc = abs(float(ctx["dml_fire_pc"]["dml_ate"]) * 100.0)

    env_gdp = float(dom_piv.loc["orsa_gdp_share_pct", "environmental"])
    soc_gdp = float(dom_piv.loc["orsa_gdp_share_pct", "social"])
    env_soc_gdp = env_gdp + soc_gdp
    eco_supp = float(dom_piv.loc["orsa_supp_real_va_yoy_pct", "economic"])
    eco_nc = float(dom_piv.loc["orsa_real_va_yoy_pct_nocovid", "economic"])
    eco_conv = float(dom_piv.loc["orsa_conv_real_va_yoy_pct", "economic"])
    noneco_conv = 100.0 - eco_conv

    rm_growth = float(reg_growth["Rocky Mountain"])
    se_growth = float(reg_growth["Southeast"])
    me_growth = float(reg_growth["Mideast"])

    # Standardized three-part standalone figure captions (What | How to read / Takeaway | Source & Scope)
    cap_fig1 = (
        "State outdoor recreation share of GDP in 2025 (left) and average annual inflation-adjusted growth from 2012 to 2025 (right). "
        "Darker blue on the left signals states where outdoor recreation makes up a larger share of the overall economy; darker navy on the right highlights states growing faster than the national median (+2.7% per year), while orange indicates slower or shrinking output. "
        "Source: Analysis of U.S. Bureau of Economic Analysis (ORSA and State GDP) data across 50 states, 2012–2025."
    )
    cap_fig2 = (
        "Inflation-adjusted U.S. outdoor recreation output indexed to 2012 = 100 across industry segments (left) and major regions (right). "
        "Values above 100 represent percentage growth since 2012; notice how core recreation and gear expanded during the 2020 pandemic even as travel and tourism plunged, and how the Rocky Mountain region pulled far ahead of the rest of the country. "
        "Source: Analysis of U.S. Bureau of Economic Analysis (ORSA) data across 50 states, 2012–2025."
    )
    cap_fig3 = (
        "Relative share of influence (%) held by four major factor groups across annual outdoor recreation growth and long-term state industry size. "
        "Read each horizontal bar from left to right: broader economic and travel conditions dominate short-term tourism swings (80%), whereas nature, climate, public lands, and active communities jointly anchor long-term outdoor share of state GDP (71%). "
        "Source: Analysis of U.S. Bureau of Economic Analysis (ORSA), U.S. Census Bureau, BLS, USGS, and NOAA data across 50 states, 2012–2025."
    )
    cap_fig4 = (
        "The top ten state factors influencing typical-year outdoor recreation growth (left) compared with long-term outdoor share of state GDP (right). "
        "Longer bars denote stronger explanatory influence, and parenthetical signs show whether higher values lift (+) or reduce (−) outdoor recreation; tight job markets and growing air travel drive annual gains, while public lands and cooler, less congested settings underpin long-term reliance. "
        "Source: Analysis of BEA (ORSA), U.S. Census Bureau, BLS, FAA, USGS, EPA, and NOAA data across 50 states, 2012–2025."
    )
    cap_fig5 = (
        "Estimated annual growth advantage or drag (in percentage points per year relative to the typical-year U.S. average) for America's three fastest-growing outdoor economies (left) versus three slower-growing states (right). "
        "Navy bars extending right show factors lifting growth above the national average, while orange bars extending left show headwinds holding growth back; leaders stack broader economic momentum, lower tax burdens, and physically active residents. "
        "Source: Analysis of BEA (ORSA), U.S. Census Bureau, BLS, CDC, FAA, and USGS data across 50 states, 2012–2025."
    )
    cap_fig6 = (
        "How four key state conditions—remote work, housing rent costs, summer heat, and National Park and Forest acreage—affect outdoor recreation growth and GDP share across their full range. "
        "Solid lines trace the average estimated effect above or below the dashed national baseline, while dotted vertical lines pinpoint sharp tipping points where gains accelerate (above 6–8% remote work or 8–10% federal land) or stall (above housing index 120 or 1,000 summer heat units). "
        "Source: Analysis of BEA (ORSA), U.S. Census Bureau, USGS, and NOAA data across 50 states, 2012–2025."
    )
    cap_fig7 = (
        "Estimated percent impact of public parks spending, dedicated state outdoor offices, wildfire burn seasons, and wildfire smoke on inflation-adjusted outdoor economic output per resident. "
        "Bars extending right indicate economic gains and bars extending left indicate losses after isolating each factor from state income, population, public lands, and national trends; sustained parks funding delivers a reliable gain (+3.9%), whereas poor air quality inflicts steep losses (−13.9%). "
        "Source: Analysis of BEA (ORSA), U.S. Census Bureau, EPA, and NIFC data across 50 states, 2012–2025."
    )
    cap_fig8 = (
        "All 50 U.S. states plotted by their 2025 outdoor recreation share of state GDP (horizontal axis) against average annual inflation-adjusted growth from 2012 to 2025 (vertical axis). "
        "Dashed lines mark the 50-state medians (2.47% of GDP; +2.7% annual growth), dividing states into four strategic zones aligned with three distinct policy playbooks: High-Amenity Western Gateways, Emerging Sunbelt and Coastal Markets, and Manufacturing and Legacy Economies. "
        "Source: Analysis of U.S. Bureau of Economic Analysis (ORSA and State GDP) and USGS data across 50 states, 2012–2025."
    )

    def _state_rows_md(df: pd.DataFrame) -> str:
        lines = []
        for _, r in df.iterrows():
            oor = "Yes" if r["has_oor_2025"] == 1 else "No"
            lines.append(
                f"| {r['state_name']} ({r['state_abbr']}) | {r['bea_region']} | "
                f"\\${r['real_va_2025_b']:.2f}B | {r['cagr_pct']:+.2f}% | "
                f"{r['gdp_share_2025']:.2f}% | {r['conv_share_2025']:.1f}% | {oor} |"
            )
        return "\n".join(lines)

    def _state_rows_tex(df: pd.DataFrame) -> str:
        lines = []
        for _, r in df.iterrows():
            oor = "Yes" if r["has_oor_2025"] == 1 else "No"
            lines.append(
                f"{tex_escape(r['state_name'])} ({r['state_abbr']}) & {tex_escape(r['bea_region'])} & "
                f"\\${r['real_va_2025_b']:.2f}B & {r['cagr_pct']:+.2f}\\% & "
                f"{r['gdp_share_2025']:.2f}\\% & {r['conv_share_2025']:.1f}\\% & {oor} \\\\"
            )
        return "\n".join(lines)

    # Plain-English Executive Policy Impact Table (Table 2)
    pol_exec_rows = [
        (
            "State & Local Parks Spending (+$50 per resident/year)",
            f"+{d_parks_pct:.1f}%",
            "Adds roughly +$57 per resident in annual outdoor economic output (~$1.15 return per $1 invested) by expanding durable trails, boat ramps, and park capacity.",
            "Well-established long-term return",
        ),
        (
            "Dedicated State Office of Outdoor Recreation",
            f"+{d_oor_pct:.1f}%",
            "Points to higher output per resident in states with dedicated offices, though most launched in 2019–2024 and require capital backing to realize full gains.",
            "Promising early signal (maturing)",
        ),
        (
            "Major Wildfire Burn Season (High burned acreage)",
            f"−{d_fire_pc:.1f}%",
            "Creates a modest direct drag on state output and GDP share once emergency firefighting outlays and broad smoke plumes are separated.",
            "Modest direct footprint drag",
        ),
        (
            "Wildfire Smoke & Unhealthy Air (+10 poor-air days/year)",
            f"−{abs(d_smoke_pct):.1f}%",
            f"Inflicts the steepest environmental loss in the study, trimming outdoor recreation's share of state GDP by {d_smoke_gdp:.2f} percentage points.",
            "Well-established severe loss",
        ),
    ]
    pol_md_rows = [f"| {a} | **{b}** | {c} | {d} |" for a, b, c, d in pol_exec_rows]
    pol_tex_rows = [
        f"{tex_escape(a)} & \\textbf{{{tex_escape(b)}}} & {tex_escape(c)} & {tex_escape(d)} \\\\"
        for a, b, c, d in pol_exec_rows
    ]

    # -----------------------------------------------------------------------
    # Write Executive Policy Report Markdown (100% Jargon-Free)
    # -----------------------------------------------------------------------
    md_text = f"""# What’s Driving the Growth of the Outdoor Recreation Industry Across the U.S.?

**How Economic Vitality, Public Lands, Demographics, and State Policy Shape Outdoor Recreation Across All 50 States (2012–2025)**

*Institute of Outdoor Recreation and Tourism (IORT), Utah State University*
*Prepared for Dr. Jordan W. Smith, Director | Geographic Scope: All 50 U.S. States, 2012–2025*

---

## 1. Executive Summary

America's outdoor recreation economy is no longer a seasonal sideline—it is one of the fastest-growing engines of state economic output. Between 2012 and 2025, inflation-adjusted outdoor recreation output across the 50 states expanded by **+{va_pct}%**, rising from **\\${va12} billion** to **\\${va25} billion** in 2017 dollars (**\\${nom25} billion** in 2025 current dollars) and adding **{emp_chg_k},000 wage-and-salary jobs** (growing from {emp12} million to {emp25} million workers).

Yet this expansion has been strikingly uneven. **Idaho (+4.9%/yr)**, **Tennessee (+4.5%/yr)**, **Utah (+4.2%/yr)**, **Alaska (+4.2%/yr)**, and **Colorado (+3.8%/yr)** expanded far faster than the 50-state median pace (+{med_cagr}%/yr), while **Louisiana (−0.4%/yr)**, **West Virginia (+1.3%/yr)**, and **Connecticut (+1.7%/yr)** struggled to keep up. Tracking every state over 14 years across 43 economic, demographic, policy, and environmental indicators reveals exactly why some states surged ahead while others stalled.

### Four Headline Takeaways for Decision-Makers

1. **Economic vitality drives annual swings, but nature and lifestyle build lasting reliance.** Broader economic and air-travel conditions explain **{eco_supp:.0f}%** of year-to-year swings in outdoor travel and tourism and **{eco_nc:.0f}%** of typical-year overall growth. Long-term state reliance on outdoor recreation as a share of state GDP, however, is **71%** rooted in public lands, climate comfort, and physically active communities—while core gear and participation growth depends mostly (**{noneco_conv:.0f}%**) on non-economic fundamentals.
2. **Core outdoor recreation and travel-based tourism behave like two different industries.** During the 2020 pandemic, core outdoor recreation (boating, fishing, RVing, snow sports, hunting, and gear) surged **+{ctx['conv_2020']:.1f}%** even as travel and tourism services plunged **{ctx['supp_2020']:.1f}%** before snapping back **+{ctx['supp_2021']:.1f}%** in 2021. States with strong core participation and gear industries enjoy four times more year-to-year stability than tourism-dependent peers.
3. **Growth hits sharp tipping points in remote work, gateway housing, summer heat, and federal lands.** Annual outdoor growth accelerates noticeably once a state's remote-work share climbs past **6–8%**. Conversely, once local housing rent costs rise more than **20% above the U.S. average**, workforce affordability bottlenecks actively drag down core recreation growth, while extreme summer heat places a structural cap on how large outdoor recreation can grow within a state's economy.
4. **Sustained parks funding pays measurable returns, wildfire smoke inflicts steep losses, and state outdoor offices need time and capital to deliver.** Every additional **\\$50 per resident** in annual state and local parks funding is linked to **+{d_parks_pct:.1f}%** higher inflation-adjusted outdoor output per resident—roughly **+\\$57 in annual economic output per \\$50 invested**. By contrast, **10 additional wildfire smoke days per year** slashes outdoor output per resident by **{d_smoke_pct:.1f}%**. Dedicated State Offices of Outdoor Recreation show a promising **+{d_oor_pct:.1f}%** early gain, though most offices launched between 2019 and 2024 and are still maturing.

*For full data sources, variable definitions, and technical modeling and validation details, see the accompanying Technical Appendix.*

---

## 2. The State of America's Outdoor Recreation Economy (2012–2025)

**Outdoor recreation added \\${va_chg} billion in inflation-adjusted output since 2012, but long-term reliance and rapid growth follow two distinct national maps.** Across the 50 states, inflation-adjusted worker compensation in outdoor recreation climbed from **\\${comp12}** in 2012 to **\\${comp25}** in 2025 (+\\${comp_chg} per worker), signaling rising job quality alongside rapid industry expansion.

![Figure 1](file://{fig_dir / 'fig01_us_choropleth_orsa_2025.png'})
*Figure 1: {cap_fig1}*

As **Figure 1** illustrates, the states that depend most heavily on outdoor recreation are concentrated in the Mountain West, Northern New England, Alaska, and Hawaii: **Hawaii (6.1% of state GDP)**, **Alaska (5.3%)**, **Montana (4.9%)**, **Vermont (4.4%)**, and **Wyoming (4.4%)**. Rapid growth, however, rewards states pairing natural appeal with fast-growing broader economies, domestic in-migration, and competitive operating costs. The **Rocky Mountain** region led the country with **+{rm_growth:.0f}%** cumulative real growth since 2012, followed by the **Southeast (+{se_growth:.0f}%)**, while the **Mideast (+{me_growth:.0f}%)** grew most slowly.

| State | Region | 2025 Output (2017 \\$) | Avg. Annual Growth | 2025 Share of GDP | Core Rec Share | Outdoor Office (2025) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **Top 5 Fastest-Growing States** | | | | | | |
{_state_rows_md(top5_cagr)}
| **Bottom 5 Slower-Growing States** | | | | | | |
{_state_rows_md(bot5_cagr)}

![Figure 2](file://{fig_dir / 'fig02_national_and_regional_trajectories.png'})
*Figure 2: {cap_fig2}*

**Figure 2** exposes a critical divide inside the industry itself. When pandemic travel restrictions halted flights and hotel stays in 2020, travel and tourism services plunged **{ctx['supp_2020']:.1f}%**, yet Americans flooded into local trails, lakes, and campgrounds—lifting core recreation and gear by **+{ctx['conv_2020']:.1f}%**. Travel services rebounded sharply in 2021 (**+{ctx['supp_2021']:.1f}%**) and 2022 (**+{ctx['supp_2022']:.1f}%**), while core recreation settled on a permanently higher plateau more than 40% above 2012 levels.

---

## 3. What Actually Drives Growth?

**Short-term growth tracks broader job markets and air connectivity, whereas long-term outdoor specialization depends on public lands, climate, and active residents.** Separating annual booms and busts from enduring state reliance explains why policies that boost short-term visitor spending differ sharply from investments that build a lasting outdoor economy.

![Figure 3](file://{fig_dir / 'fig03_domain_drivers_comparison.png'})
*Figure 3: {cap_fig3}*

**Figure 3** shows how the balance of drivers shifts across industry segments and time horizons:
- **Travel and tourism growth (80% Economic):** Annual swings in lodging, flights, and visitor services move almost in lockstep with job markets, commercial air service, and broader state economic conditions.
- **Typical-year overall growth (56% Economic, 44% Nature, People & Policy):** Looking past the 2020–2021 pandemic disruption reveals a much broader engine, where public lands, weather, resident lifestyles, and fiscal policy together account for nearly half of state-by-state growth differences.
- **Core recreation and gear growth (54% Non-Economic):** Boating, fishing, RVing, hunting, snow sports, and gear production respond just as strongly to natural amenities (24%) and active demographics (22%) as to macroeconomic cycles (46%).
- **Long-term outdoor share of state GDP (71% Nature & People):** Why Montana or Vermont relies on outdoor recreation for nearly 5% of state GDP while industrial states hover below 2% comes down primarily to public protected lands, mild summers, lower crowding, and active communities.

![Figure 4](file://{fig_dir / 'fig04_top_drivers_growth_vs_level.png'})
*Figure 4: {cap_fig4}*

Zooming in on individual state factors (**Figure 4**), typical-year growth is led by **tightening state labor markets** (20.0% share of influence), **commercial air passenger growth** (11.5%), and **broader non-outdoor state GDP growth** (10.6%). Right behind those economic engines sit **household broadband access** (3.9%), **milder winter weather** (3.7%, extending three-season outdoor participation nationwide even as warm winters squeeze snow-dependent resorts), **competitive state and local tax burdens** (3.5%), **remote-work adoption** (3.1%), **physically active populations** (3.0%), and **clean air** (2.4%). Long-term GDP reliance, by contrast, is anchored by **smaller state populations** (11.9%), **public protected lands** (11.5%), **National Parks and National Forests** (9.3%), **lower urbanization** (7.9%), and **avoiding extreme summer heat** (5.5%).

![Figure 5](file://{fig_dir / 'fig05_state_growth_anatomy.png'})
*Figure 5: {cap_fig5}*

**Figure 5** shows how these advantages compound in practice. America's three fastest-growing outdoor economies—**Idaho (+4.9%/yr)**, **Tennessee (+4.5%/yr)**, and **Utah (+4.2%/yr)**—stacked reinforcing gains across booming broader economies (+0.45 percentage points/year above the U.S. average), competitive tax burdens (+0.27), active lifestyles (+0.12), abundant public lands (+0.09), and fast population inflows (+0.09). Lagging states—**Louisiana (−0.4%/yr)**, **West Virginia (+1.3%/yr)**, and **Wyoming (+1.6%/yr)**—faced compounding drags from sluggish broader economies (−0.28), softer job markets (−0.24), slower air travel growth (−0.12), higher sedentary and obesity rates (−0.21 combined), and weaker per-resident parks and natural resource funding (−0.20 combined).

---

## 4. Tipping Points and Emerging Headwinds

**Outdoor recreation growth does not move in straight lines—it accelerates after states cross key digital and public-land thresholds and stalls abruptly when housing costs or heat exceed breaking points.** Understanding these thresholds helps state leaders target bottlenecks before growth slows.

![Figure 6](file://{fig_dir / 'fig06_nonlinear_thresholds.png'})
*Figure 6: {cap_fig6}*

1. **The Remote-Work Tipping Point (6–8% Remote Workers, Panel A):** States with fewer than 5% remote workers see a modest growth drag, but crossing roughly **6–8% remote-work adoption** unlocks an estimated **+0.3 to +0.4 percentage point** annual growth boost that climbs through 20%. States pairing high remote-work adoption with strong household broadband access also weather job-market shifts far better, converting mobile knowledge workers into year-round outdoor consumers.
2. **The Gateway Housing Ceiling (Housing Rent Index Above 120, Panel B):** Affordable housing markets (below index 80) provide a clear tailwind for core outdoor recreation. Once state housing rents exceed **20% above the U.S. average (index 120)**, however, core outdoor recreation growth drops sharply—each 10-point jump in state housing rents shaves roughly **0.75 percentage points** off annual core growth. When guides, trail crews, bike mechanics, and retail staff are priced out of mountain and coastal gateway towns, labor shortages throttle industry expansion.
3. **The Summer Heat Ceiling (Above 1,000 Annual Cooling Heat Units, Panel C):** Outdoor reliance peaks in cool-summer states and drops steeply as summer heat rises, flattening into a permanent ceiling across high-heat Sunbelt states. As summers grow hotter, warm-climate states must lean into water access, shaded greenways, and fall-to-spring outdoor events rather than peak-summer land activities.
4. **The National Parks & Forests Step-Change (8–10% of State Land Area, Panel D):** Moving from minimal federal lands to roughly **8–10% National Park and National Forest coverage** creates an immediate **+0.5 percentage point** step-up in outdoor recreation's share of state GDP. Beyond 20–25%, raw federal acreage stops delivering extra economic share on its own—showing that gateway towns, trail maintenance, and air access matter just as much as total acres.

---

## 5. Do State Policies Matter?

**Public investments in parks and clean air deliver large, measurable economic returns, whereas newly formed outdoor recreation offices show encouraging early progress that depends on funding and time to mature.** Because states that spend heavily on parks or create outdoor offices often already enjoy dramatic scenery and strong tourism, separating policy effects from geography, income, population, and national economic cycles is essential.

![Figure 7](file://{fig_dir / 'fig07_policy_and_hazard_impacts.png'})
*Figure 7: {cap_fig7}*

| State Lever or Environmental Shock | Estimated Effect on Output per Resident | Practical Economic Meaning | Evidence Maturity |
| :--- | :---: | :--- | :--- |
{chr(10).join(pol_md_rows)}

### Sustained Parks Funding Builds Lasting Economic Capacity
States that invest consistently in state and local parks, trailheads, and recreation areas see clear economic dividends. Adding **\\$50 per resident** in annual inflation-adjusted parks and recreation spending lifts outdoor recreation output per resident by an estimated **+{d_parks_pct:.1f}%**—worth roughly **+\\$57 per resident in annual economic value added**, or about **\\$1.15 in annual direct economic output for every \\$1.00 invested**, before counting health or property-value benefits. Because parks, trails, and boat ramps are durable assets, they raise a state's long-term economic baseline over several years rather than causing a fleeting one-year spike.

### State Offices of Outdoor Recreation Are Promising Catalysts, Not Standalone Silver Bullets
By 2025, **{ctx['n_oor_2025']} states** operated a formal Office of Outdoor Recreation (growing to 26 states in 2026 with Iowa and Kentucky). States with an outdoor office average an estimated **+{d_oor_pct:.1f}%** higher inflation-adjusted outdoor output per resident than comparable states without one. Because more than half of these offices opened between 2019 and 2024 amid pandemic turbulence, it is still too early to measure their full long-term dividend with complete certainty. What is already clear across states is that outdoor offices deliver the greatest impact when empowered to align federal conservation and trail grants, guide state park investments, and tackle gateway workforce housing—not when left underfunded as purely promotional desks.

### Clean Air and Wildfire Resilience Are Frontline Economic Policy
Wildfire smoke represents the single sharpest environmental threat to state outdoor economies. Every **10 additional unhealthy air-quality days per year** reduces inflation-adjusted outdoor output per resident by an estimated **{d_smoke_pct:.1f}%** and cuts outdoor recreation's share of state GDP by **{d_smoke_gdp:.2f} percentage points**. Once smoke plumes, dry summer weather, and temporary emergency firefighting spending are separated, major wildfire burn seasons also leave a modest **−{d_fire_pc:.1f}%** direct footprint drag—underscoring that forest fuels reduction, prescribed fire capacity, and smoke-ready tourism planning directly protect state GDP.

---

## 6. Three Actionable Playbooks for State Leaders

**Because America's outdoor recreation economies face distinct structural bottlenecks across regions, state leaders should match investments to one of three clear strategic playbooks.** **Figure 8** maps all 50 states by their 2025 reliance on outdoor recreation and 2012–2025 growth pace, separating three distinct strategic profiles.

![Figure 8](file://{fig_dir / 'fig08_state_policy_archetypes.png'})
*Figure 8: {cap_fig8}*

### Playbook 1: High-Amenity Western Gateways
*Key States: Idaho, Utah, Colorado, Montana, Wyoming, Alaska, Nevada, Oregon, Washington*

- **Solve gateway workforce housing before capacity bottlenecks lock in:** Pair state housing trust funds, public-land workforce housing leases, and faster local approval for apartments and accessory dwellings in gateway counties to counter the sharp drag when rents climb past 20% above the U.S. average.
- **Fund forest fuels management as core economic infrastructure:** With 10 additional smoke days erasing roughly 14% of outdoor output per resident, expand cross-boundary hazardous fuels reduction, prescribed-fire capacity, and spring/fall visitor campaigns to safeguard peak-season revenue.
- **Reinvest visitor growth into deferred parks and trailhead maintenance:** Sustain per-resident parks and natural resource budgets (+3.9% output gain per \\$50 invested) and federal–state trailhead co-management so crowding never erodes iconic public-land appeal.

### Playbook 2: Emerging Sunbelt & Coastal Growth Markets
*Key States: Tennessee, Florida, North Carolina, South Carolina, Georgia, Arkansas, Texas, Virginia*

- **Secure public land and water access ahead of rapid urban expansion:** Pair state park bonds with federal Land and Water Conservation Fund and Recreational Trails Program matching dollars to buy river corridors, greenways, and coastal access before rapid migration drives up land prices.
- **Build around the summer heat ceiling:** Focus capital on water-oriented infrastructure (marinas, paddle trails, reservoirs, coastal access), shaded urban trails, and fall, winter, and spring outdoor sporting events that thrive outside extreme summer heat.
- **Pair public health and transportation funding with local trail networks:** Physically active residents drive stronger, steadier outdoor growth; weaving multi-use trails into state transportation and wellness budgets builds durable local participation alongside out-of-state visitors.

### Playbook 3: Manufacturing-Heavy & Diversified Legacy Economies
*Key States: Indiana, Michigan, Wisconsin, Ohio, Vermont, Maine, Pennsylvania, Connecticut, West Virginia*

- **Modernize core outdoor gear, RV, and marine manufacturing clusters:** Core recreation industries exhibit four times lower year-to-year volatility than travel-based tourism. Target technical apprenticeships, supply-chain upgrades, and marine/RV electrification incentives toward established manufacturing hubs.
- **Target rural broadband toward scenic, affordable counties:** High-speed internet and remote work reinforce local labor resilience—aligning rural broadband expansion with scenic legacy counties in Appalachia, Northern New England, and the Upper Great Lakes lets affordable communities capture remote-working outdoor households.
- **Give state outdoor offices capital grant authority:** Equip Offices of Outdoor Recreation to coordinate federal trail grants, brownfield-to-trail conversions, and regional airport connectivity, turning existing waterways and public lands into year-round economic engines.

---

*For full data sources, variable definitions, and technical modeling and validation details, see the accompanying Technical Appendix (`outputs/report/technical_appendix.pdf`).*
"""

    md_path = report_dir / "policy_report.md"
    md_path.write_text(md_text, encoding="utf-8")

    # -----------------------------------------------------------------------
    # Write Executive Policy Report XeLaTeX (100% Jargon-Free)
    # -----------------------------------------------------------------------
    tex_text = _usu_latex_preamble("Executive Policy Report", is_appendix=False) + rf"""
\begin{{document}}

\thispagestyle{{empty}}
\noindent\textcolor{{AggieBlue}}{{\rule{{1.2in}}{{4.8pt}}}}\\[-6.5pt]
\noindent\textcolor{{AggieBlue}}{{\rule{{\linewidth}}{{1.5pt}}}}\\[9pt]

{{\raggedright\sffamily\footnotesize\bfseries\color{{SkyBlue}} INSTITUTE OF OUTDOOR RECREATION AND TOURISM \quad\textbar\quad UTAH STATE UNIVERSITY \quad\textbar\quad EXECUTIVE POLICY REPORT\par}}\vspace{{4pt}}
{{\raggedright\sffamily\bfseries\fontsize{{20}}{{24}}\selectfont\color{{AggieBlue}} What's Driving the Growth of the Outdoor Recreation Industry Across the U.S.?\par}}\vspace{{5pt}}
{{\raggedright\sffamily\large\color{{FooterGray}} How Economic Vitality, Public Lands, Demographics, and State Policy Shape Outdoor Recreation Across All 50 States (2012--2025)\par}}\vspace{{8pt}}

{{\sffamily\footnotesize\color{{Ink}}
\textbf{{Prepared for:}} Dr.\ Jordan W.\ Smith, Director, Institute of Outdoor Recreation and Tourism (IORT), Utah State University \\
\textbf{{Scope:}} U.S.\ Bureau of Economic Analysis Outdoor Recreation Satellite Account paired with federal economic, demographic, policy, and environmental data across all 50 states, 2012--2025
}}

\vspace{{7pt}}

% 4-Tile Executive KPI Strip
\noindent
\begin{{tabularx}}{{\linewidth}}{{@{{}}X@{{\hspace{{7pt}}}}X@{{\hspace{{7pt}}}}X@{{\hspace{{7pt}}}}X@{{}}}}
\cellcolor{{LightPanel}}\vspace{{5pt}}\centering
{{\sffamily\bfseries\Large\color{{AggieBlue}} +\${va_chg}B}}\\[2pt]
{{\sffamily\scriptsize\bfseries\color{{HunterGreen}} +{va_pct}\% REAL GROWTH}}\\[1pt]
{{\sffamily\scriptsize\color{{FooterGray}} 50-state outdoor output\\(\${va12}B to \${va25}B, 2017 \$)}}
\vspace{{5pt}}
&
\cellcolor{{LightPanel}}\vspace{{5pt}}\centering
{{\sffamily\bfseries\Large\color{{AggieBlue}} {emp25}M}}\\[2pt]
{{\sffamily\scriptsize\bfseries\color{{SkyBlue}} +{emp_chg_k}K NEW JOBS}}\\[1pt]
{{\sffamily\scriptsize\color{{FooterGray}} 2025 industry employment\\(\${nom25}B current output)}}
\vspace{{5pt}}
&
\cellcolor{{LightPanel}}\vspace{{5pt}}\centering
{{\sffamily\bfseries\Large\color{{HunterGreen}} {env_soc_gdp:.0f}\%}}\\[2pt]
{{\sffamily\scriptsize\bfseries\color{{AggieBlue}} NATURE + LIFESTYLE}}\\[1pt]
{{\sffamily\scriptsize\color{{FooterGray}} Share of state reliance\\driven by land \& people}}
\vspace{{5pt}}
&
\cellcolor{{LightPanel}}\vspace{{5pt}}\centering
{{\sffamily\bfseries\Large\color{{Tangerine}} +{d_parks_pct:.1f}\% / $-${abs(d_smoke_pct):.1f}\%}}\\[2pt]
{{\sffamily\scriptsize\bfseries\color{{AggieBlue}} POLICY \& SMOKE IMPACT}}\\[1pt]
{{\sffamily\scriptsize\color{{FooterGray}} +\$50/res.\ parks gain vs.\\+10 smoke-day loss}}
\vspace{{5pt}}
\end{{tabularx}}

\vspace{{3pt}}

% -------------------------------------------------------------------------
% Section 1: Executive Summary
% -------------------------------------------------------------------------
\section{{Executive Summary}}

America's outdoor recreation economy is no longer a seasonal sideline---it is one of the fastest-growing engines of state economic output. Between 2012 and 2025, inflation-adjusted outdoor recreation output across the 50 states expanded by \textbf{{+{va_pct}\%}}, rising from \textbf{{\${va12} billion}} to \textbf{{\${va25} billion}} in 2017 dollars (\textbf{{\${nom25} billion}} in 2025 current dollars) and adding \textbf{{{emp_chg_k},000 wage-and-salary jobs}} (growing from {emp12} million to {emp25} million workers).

Yet this expansion has been strikingly uneven across state borders. \textbf{{Idaho (+4.9\%/yr)}}, \textbf{{Tennessee (+4.5\%/yr)}}, \textbf{{Utah (+4.2\%/yr)}}, \textbf{{Alaska (+4.2\%/yr)}}, and \textbf{{Colorado (+3.8\%/yr)}} grew far faster than the 50-state median pace (+{med_cagr}\%/yr), while \textbf{{Louisiana ($-$0.4\%/yr)}}, \textbf{{West Virginia (+1.3\%/yr)}}, and \textbf{{Connecticut (+1.7\%/yr)}} struggled to keep pace. Tracking all 50 states across 14 years and 43 economic, demographic, policy, and environmental indicators reveals what truly separates fast-growing outdoor economies from those falling behind.

\begin{{execbox}}[Four Headline Takeaways for Decision-Makers]
\begin{{enumerate}}
\item \textbf{{Economic vitality drives annual swings, but nature and lifestyle build lasting reliance.}} Broader economic and air-travel conditions explain \textbf{{{eco_supp:.0f}\%}} of year-to-year swings in outdoor travel and tourism and \textbf{{{eco_nc:.0f}\%}} of typical-year overall growth. Long-term state reliance on outdoor recreation as a share of state GDP, however, is \textbf{{71\%}} rooted in public lands, climate comfort, and physically active communities---while core gear and participation growth depends mostly (\textbf{{{noneco_conv:.0f}\%}}) on non-economic fundamentals.
\item \textbf{{Core outdoor recreation and travel-based tourism behave like two different industries.}} During the 2020 pandemic, core outdoor recreation (boating, fishing, RVing, snow sports, hunting, and gear) surged \textbf{{+{ctx['conv_2020']:.1f}\%}} even as travel and tourism services plunged \textbf{{{ctx['supp_2020']:.1f}\%}} before snapping back \textbf{{+{ctx['supp_2021']:.1f}\%}} in 2021. States with strong core participation and gear industries enjoy four times more year-to-year stability than tourism-dependent peers.
\item \textbf{{Growth hits sharp tipping points in remote work, gateway housing, summer heat, and federal lands.}} Annual outdoor growth accelerates noticeably once a state's remote-work share climbs past \textbf{{6--8\%}}. Conversely, once local housing rent costs rise more than \textbf{{20\% above the U.S.\ average}}, workforce affordability bottlenecks actively drag down core recreation growth, while extreme summer heat puts a structural cap on outdoor reliance.
\item \textbf{{Sustained parks funding pays measurable returns, wildfire smoke inflicts steep losses, and state outdoor offices need time and capital to deliver.}} Every additional \textbf{{+\$50 per resident}} in annual state and local parks funding is linked to \textbf{{+{d_parks_pct:.1f}\%}} higher inflation-adjusted outdoor output per resident---roughly \textbf{{+\$57 in annual economic output per \$50 invested}}. By contrast, \textbf{{10 additional wildfire smoke days per year}} slashes outdoor output per resident by \textbf{{$-${abs(d_smoke_pct):.1f}\%}}. Dedicated State Offices of Outdoor Recreation show a promising \textbf{{+{d_oor_pct:.1f}\%}} early gain, though most offices launched between 2019 and 2024 and are still maturing.
\end{{enumerate}}
\end{{execbox}}

{{\sffamily\footnotesize\itshape\color{{FooterGray}} For full data sources, variable definitions, and technical modeling and validation details, see the accompanying Technical Appendix.}}

% -------------------------------------------------------------------------
% Section 2: The State of America's Outdoor Recreation Economy
% -------------------------------------------------------------------------
\section{{The State of America's Outdoor Recreation Economy (2012--2025)}}

\textbf{{Outdoor recreation added \${va_chg} billion in inflation-adjusted output since 2012, yet long-term reliance and rapid growth follow two distinct national maps.}} Across all 50 states, inflation-adjusted worker compensation in outdoor recreation climbed from \textbf{{\${comp12}}} in 2012 to \textbf{{\${comp25}}} in 2025 (+\${comp_chg} per worker), signaling rising job quality alongside rapid industry expansion.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{{(fig_dir / 'fig01_us_choropleth_orsa_2025.pdf').as_posix()}}}
\caption{{{tex_escape(cap_fig1)}}}
\label{{fig:choropleth}}
\end{{figure}}

As Figure~\ref{{fig:choropleth}} illustrates, the states that depend most heavily on outdoor recreation are concentrated in the Mountain West, Northern New England, Alaska, and Hawaii: \textbf{{Hawaii (6.1\% of state GDP)}}, \textbf{{Alaska (5.3\%)}}, \textbf{{Montana (4.9\%)}}, \textbf{{Vermont (4.4\%)}}, and \textbf{{Wyoming (4.4\%)}}. Rapid growth, however, rewards states pairing natural appeal with fast-growing broader economies, domestic in-migration, and competitive operating costs. The \textbf{{Rocky Mountain}} region led the country with \textbf{{+{rm_growth:.0f}\%}} cumulative inflation-adjusted growth since 2012, followed by the \textbf{{Southeast (+{se_growth:.0f}\%)}}, while the \textbf{{Mideast (+{me_growth:.0f}\%)}} grew most slowly.

\begin{{table}}[htbp]
\centering
\sffamily\footnotesize
\caption{{Fastest-Growing and Slower-Growing State Outdoor Recreation Economies, 2012--2025.}}
\label{{tab:state_leaders}}
\begin{{tabular}}{{@{{}}L{{2.8cm}}L{{2.2cm}}R{{1.8cm}}R{{1.65cm}}R{{1.55cm}}R{{1.45cm}}C{{1.35cm}}@{{}}}}
\toprule
\textbf{{State}} & \textbf{{Region}} & \textbf{{2025 Output (2017 \$)}} & \textbf{{Avg.\ Annual Growth}} & \textbf{{2025 Share of GDP}} & \textbf{{Core Rec Share}} & \textbf{{Outdoor Office}} \\
\midrule
\multicolumn{{7}}{{@{{}}l}}{{\textbf{{\color{{HunterGreen}}Top 5 Fastest-Growing States}}}} \\
{_state_rows_tex(top5_cagr)}
\midrule
\multicolumn{{7}}{{@{{}}l}}{{\textbf{{\color{{Tangerine}}Bottom 5 Slower-Growing States}}}} \\
{_state_rows_tex(bot5_cagr)}
\bottomrule
\end{{tabular}}
\vspace{{3pt}}
\begin{{minipage}}{{\linewidth}}\scriptsize\color{{FooterGray}}
\textit{{Note:}} Economic output expressed in inflation-adjusted 2017 billions. Core Rec Share denotes core outdoor recreation activities and gear as a percentage of each state's total outdoor economy in 2025. Outdoor Office indicates whether a state operated a formal Office of Outdoor Recreation by 2025 ({ctx['n_oor_2025']} states; 26 states including Iowa and Kentucky in 2026). Source: Analysis of U.S.\ Bureau of Economic Analysis (ORSA) data.
\end{{minipage}}
\end{{table}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{{(fig_dir / 'fig02_national_and_regional_trajectories.pdf').as_posix()}}}
\caption{{{tex_escape(cap_fig2)}}}
\label{{fig:trajectories}}
\end{{figure}}

Table~\ref{{tab:state_leaders}} and Figure~\ref{{fig:trajectories}} expose a fundamental divide inside the industry. When pandemic travel restrictions halted flights and hotel stays in 2020, travel and tourism services plunged \textbf{{{ctx['supp_2020']:.1f}\%}}, yet Americans poured into local trails, lakes, and campgrounds---lifting core recreation and gear by \textbf{{+{ctx['conv_2020']:.1f}\%}}. Travel services rebounded sharply in 2021 (\textbf{{+{ctx['supp_2021']:.1f}\%}}) and 2022 (\textbf{{+{ctx['supp_2022']:.1f}\%}}), while core recreation settled on a permanently higher plateau more than 40\% above 2012 levels.

% -------------------------------------------------------------------------
% Section 3: What Actually Drives Growth?
% -------------------------------------------------------------------------
\section{{What Actually Drives Growth?}}

\textbf{{Short-term growth tracks broader job markets and air connectivity, whereas long-term outdoor specialization depends on public lands, climate, and active residents.}} Separating annual booms and busts from enduring state reliance explains why policies that boost short-term visitor spending differ sharply from investments that build a lasting outdoor economy.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.96\linewidth]{{{(fig_dir / 'fig03_domain_drivers_comparison.pdf').as_posix()}}}
\caption{{{tex_escape(cap_fig3)}}}
\label{{fig:domain_drivers}}
\end{{figure}}

Figure~\ref{{fig:domain_drivers}} reveals how the balance of drivers shifts across industry segments and time horizons:

\begin{{itemize}}
\item \textbf{{Travel and tourism growth (80\% Economic):}} Annual swings in lodging, flights, and visitor services move almost in lockstep with job markets, commercial air service, and broader state economic conditions.
\item \textbf{{Typical-year overall growth (56\% Economic, 44\% Nature, People \& Policy):}} Looking past the 2020--2021 pandemic disruption exposes a far broader engine, where public lands, weather, resident lifestyles, and fiscal policy together account for nearly half of state growth differences.
\item \textbf{{Core recreation and gear growth (54\% Non-Economic):}} Boating, fishing, RVing, hunting, snow sports, and gear production respond just as strongly to natural amenities (24\%) and active demographics (22\%) as to broader economic cycles (46\%).
\item \textbf{{Long-term outdoor share of state GDP (71\% Nature \& People):}} Why Montana or Vermont relies on outdoor recreation for nearly 5\% of state GDP while industrial states hover below 2\% comes down primarily to public protected lands, mild summers, lower crowding, and active communities.
\end{{itemize}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{{(fig_dir / 'fig04_top_drivers_growth_vs_level.pdf').as_posix()}}}
\caption{{{tex_escape(cap_fig4)}}}
\label{{fig:top_drivers}}
\end{{figure}}

Zooming in on individual state factors (Figure~\ref{{fig:top_drivers}}), typical-year growth is led by \textbf{{tightening state labor markets}} (20.0\% share of influence), \textbf{{commercial air passenger growth}} (11.5\%), and \textbf{{broader non-outdoor state GDP growth}} (10.6\%). Right behind those economic engines sit \textbf{{household broadband access}} (3.9\%), \textbf{{milder winter weather}} (3.7\%, extending three-season outdoor participation nationwide even as warm winters squeeze snow-dependent resorts), \textbf{{competitive state and local tax burdens}} (3.5\%), \textbf{{remote-work adoption}} (3.1\%), \textbf{{physically active populations}} (3.0\%), and \textbf{{clean air}} (2.4\%). Long-term GDP reliance, by contrast, is anchored by \textbf{{smaller state populations}} (11.9\%), \textbf{{public protected lands}} (11.5\%), \textbf{{National Parks and National Forests}} (9.3\%), \textbf{{lower urbanization}} (7.9\%), and \textbf{{avoiding extreme summer heat}} (5.5\%).

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{{(fig_dir / 'fig05_state_growth_anatomy.pdf').as_posix()}}}
\caption{{{tex_escape(cap_fig5)}}}
\label{{fig:state_anatomy}}
\end{{figure}}

Figure~\ref{{fig:state_anatomy}} shows how these advantages compound in practice. America's three fastest-growing outdoor economies---\textbf{{Idaho (+4.9\%/yr)}}, \textbf{{Tennessee (+4.5\%/yr)}}, and \textbf{{Utah (+4.2\%/yr)}}---stacked reinforcing gains across booming broader economies (+0.45 percentage points/year above the U.S.\ average), competitive tax burdens (+0.27), active lifestyles (+0.12), abundant public lands (+0.09), and rapid population inflows (+0.09). Lagging states---\textbf{{Louisiana ($-$0.4\%/yr)}}, \textbf{{West Virginia (+1.3\%/yr)}}, and \textbf{{Wyoming (+1.6\%/yr)}}---faced compounding drags from sluggish broader economies ($-$0.28), softer job markets ($-$0.24), slower air travel growth ($-$0.12), higher sedentary and obesity rates ($-$0.21 combined), and weaker per-resident parks and natural resource funding ($-$0.20 combined).

% -------------------------------------------------------------------------
% Section 4: Tipping Points and Emerging Headwinds
% -------------------------------------------------------------------------
\section{{Tipping Points and Emerging Headwinds}}

\textbf{{Outdoor recreation growth does not move in straight lines---it accelerates after states cross key digital and public-land thresholds and stalls abruptly when housing costs or heat exceed breaking points.}} Understanding these thresholds helps state leaders target bottlenecks before growth slows.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.98\linewidth]{{{(fig_dir / 'fig06_nonlinear_thresholds.pdf').as_posix()}}}
\caption{{{tex_escape(cap_fig6)}}}
\label{{fig:thresholds}}
\end{{figure}}

\begin{{enumerate}}
\item \textbf{{The Remote-Work Tipping Point (6--8\% Remote Workers, Panel A):}} States with fewer than 5\% remote workers see a modest growth drag, but crossing roughly \textbf{{6--8\% remote-work adoption}} unlocks an estimated \textbf{{+0.3 to +0.4 percentage point}} annual growth boost that climbs through 20\%. States pairing high remote-work adoption with strong household broadband access also weather job-market shifts far better, converting mobile knowledge workers into year-round outdoor consumers.
\item \textbf{{The Gateway Housing Ceiling (Housing Rent Index Above 120, Panel B):}} Affordable housing markets (below index 80) provide a clear tailwind for core outdoor recreation. Once state housing rents exceed \textbf{{20\% above the U.S.\ average (index 120)}}, however, core outdoor recreation growth drops sharply---each 10-point jump in state housing rents shaves roughly \textbf{{0.75 percentage points}} off annual core growth. When guides, trail crews, bike mechanics, and retail staff are priced out of mountain and coastal gateway towns, labor shortages throttle industry expansion.
\item \textbf{{The Summer Heat Ceiling (Above 1,000 Annual Cooling Heat Units, Panel C):}} Outdoor reliance peaks in cool-summer states and drops steeply as summer heat rises, flattening into a permanent ceiling across high-heat Sunbelt states. As summers grow hotter, warm-climate states must lean into water access, shaded greenways, and fall-to-spring outdoor events rather than peak-summer land activities.
\item \textbf{{The National Parks \& Forests Step-Change (8--10\% of State Land Area, Panel D):}} Moving from minimal federal lands to roughly \textbf{{8--10\% National Park and National Forest coverage}} creates an immediate \textbf{{+0.5 percentage point}} step-up in outdoor recreation's share of state GDP. Beyond 20--25\%, raw federal acreage stops delivering extra economic share on its own---showing that gateway towns, trail maintenance, and air access matter just as much as total acres.
\end{{enumerate}}

% -------------------------------------------------------------------------
% Section 5: Do State Policies Matter?
% -------------------------------------------------------------------------
\section{{Do State Policies Matter?}}

\textbf{{Public investments in parks and clean air deliver large, measurable economic returns, whereas newly formed outdoor recreation offices show encouraging early progress that depends on funding and time to mature.}} Because states that spend heavily on parks or create outdoor offices often already enjoy dramatic scenery and strong tourism, separating policy effects from geography, income, population, and national economic cycles is essential.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{{(fig_dir / 'fig07_policy_and_hazard_impacts.pdf').as_posix()}}}
\caption{{{tex_escape(cap_fig7)}}}
\label{{fig:policy_impacts}}
\end{{figure}}

\begin{{table}}[htbp]
\centering
\sffamily\footnotesize
\caption{{Estimated Impact of State Policy Levers and Wildfire Shocks on Outdoor Output per Resident (2013--2025).}}
\label{{tab:policy_summary}}
\begin{{tabular}}{{@{{}}L{{3.7cm}}C{{1.55cm}}L{{7.3cm}}L{{2.75cm}}@{{}}}}
\toprule
\textbf{{State Lever or Shock}} & \textbf{{Output Impact}} & \textbf{{Practical Economic Meaning}} & \textbf{{Evidence Maturity}} \\
\midrule
{chr(10).join(pol_tex_rows)}
\bottomrule
\end{{tabular}}
\vspace{{3pt}}
\begin{{minipage}}{{\linewidth}}\scriptsize\color{{FooterGray}}
\textit{{Note:}} Estimates isolate each factor from differences in state income, population, public lands, climate, and national trends across all 50 states (2013--2025). For technical estimation details and full sensitivity results, see the accompanying Technical Appendix.
\end{{minipage}}
\end{{table}}

\subsection{{Sustained Parks Funding Builds Lasting Economic Capacity}}
States that invest consistently in state and local parks, trailheads, and recreation areas see clear economic dividends. Adding \textbf{{\$50 per resident}} in annual inflation-adjusted parks and recreation spending lifts outdoor recreation output per resident by an estimated \textbf{{+{d_parks_pct:.1f}\%}}---worth roughly \textbf{{+\$57 per resident in annual economic value added}}, or about \textbf{{\$1.15 in annual direct economic output for every \$1.00 invested}}, before counting health or property-value benefits. Because parks, trails, and boat ramps are durable assets, they raise a state's long-term economic baseline over several years rather than causing a fleeting one-year spike.

\subsection{{State Offices of Outdoor Recreation Are Promising Catalysts, Not Standalone Silver Bullets}}
By 2025, \textbf{{{ctx['n_oor_2025']} states}} operated a formal Office of Outdoor Recreation (growing to 26 states in 2026 with Iowa and Kentucky). States with an outdoor office average an estimated \textbf{{+{d_oor_pct:.1f}\%}} higher inflation-adjusted outdoor output per resident than comparable states without one. Because more than half of these offices opened between 2019 and 2024 amid pandemic turbulence, it is still too early to measure their full long-term dividend with complete certainty. What is already clear across states is that outdoor offices deliver the greatest impact when empowered to align federal conservation and trail grants, guide state park investments, and tackle gateway workforce housing---not when left underfunded as purely promotional desks.

\subsection{{Clean Air and Wildfire Resilience Are Frontline Economic Policy}}
Wildfire smoke represents the single sharpest environmental threat to state outdoor economies. Every \textbf{{10 additional unhealthy air-quality days per year}} reduces inflation-adjusted outdoor output per resident by an estimated \textbf{{$-${abs(d_smoke_pct):.1f}\%}} and cuts outdoor recreation's share of state GDP by \textbf{{{d_smoke_gdp:.2f} percentage points}}. Once smoke plumes, dry summer weather, and temporary emergency firefighting spending are separated, major wildfire burn seasons also leave a modest \textbf{{$-${d_fire_pc:.1f}\%}} direct footprint drag---underscoring that forest fuels reduction, prescribed fire capacity, and smoke-ready tourism planning directly protect state GDP.

% -------------------------------------------------------------------------
% Section 6: Actionable Policy Playbooks
% -------------------------------------------------------------------------
\section{{Three Actionable Playbooks for State Leaders}}

\textbf{{Because America's outdoor recreation economies face distinct structural bottlenecks across regions, state leaders should match investments to one of three clear strategic playbooks.}} Figure~\ref{{fig:archetypes}} maps all 50 states by their 2025 reliance on outdoor recreation and 2012--2025 growth pace, separating three distinct strategic profiles.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{{(fig_dir / 'fig08_state_policy_archetypes.pdf').as_posix()}}}
\caption{{{tex_escape(cap_fig8)}}}
\label{{fig:archetypes}}
\end{{figure}}

\begin{{playbookbox}}[Playbook 1: High-Amenity Western Gateways (ID, UT, CO, MT, WY, AK, NV, OR, WA)]{{LightGreen}}{{HunterGreen}}
\textbf{{Core Strategic Challenge:}} Turn world-class federal lands and remote-work appeal into durable growth without letting housing costs or wildfire smoke choke local capacity.
\begin{{itemize}}
\item \textbf{{Solve gateway workforce housing before capacity bottlenecks lock in:}} Pair state housing trust funds, public-land workforce housing leases, and faster local approval for apartments and accessory dwellings in gateway counties to counter the sharp drag when rents climb past 20\% above the U.S.\ average.
\item \textbf{{Fund forest fuels management as core economic infrastructure:}} With 10 additional smoke days erasing roughly 14\% of outdoor output per resident, expand cross-boundary hazardous fuels reduction, prescribed-fire capacity, and spring/fall visitor campaigns to safeguard peak-season revenue.
\item \textbf{{Reinvest visitor growth into deferred parks and trailhead maintenance:}} Sustain per-resident parks and natural resource budgets (+3.9\% output gain per \$50 invested) and federal--state trailhead co-management so crowding never erodes iconic public-land appeal.
\end{{itemize}}
\end{{playbookbox}}

\vspace{{3pt}}

\begin{{playbookbox}}[Playbook 2: Emerging Sunbelt \& Coastal Growth Markets (TN, FL, NC, SC, GA, AR, TX, VA)]{{LightBlue}}{{SkyBlue}}
\textbf{{Core Strategic Challenge:}} Convert fast population inflows, expanding regional airports, and competitive tax climates into permanent outdoor assets while designing around extreme summer heat.
\begin{{itemize}}
\item \textbf{{Secure public land and water access ahead of rapid urban expansion:}} Pair state park bonds with federal Land and Water Conservation Fund and Recreational Trails Program matching dollars to buy river corridors, greenways, and coastal access before rapid migration drives up land prices.
\item \textbf{{Build around the summer heat ceiling:}} Focus capital on water-oriented infrastructure (marinas, paddle trails, reservoirs, coastal access), shaded urban trails, and fall, winter, and spring outdoor sporting events that thrive outside extreme summer heat.
\item \textbf{{Pair public health and transportation funding with local trail networks:}} Physically active residents drive stronger, steadier outdoor growth; weaving multi-use trails into state transportation and wellness budgets builds durable local participation alongside out-of-state visitors.
\end{{itemize}}
\end{{playbookbox}}

\vspace{{3pt}}

\begin{{playbookbox}}[Playbook 3: Manufacturing-Heavy \& Diversified Legacy Economies (IN, MI, WI, OH, VT, ME, PA, CT, WV)]{{LightAmber}}{{Tangerine}}
\textbf{{Core Strategic Challenge:}} Leverage resilient outdoor gear, RV, and marine manufacturing bases and affordable scenic communities to break out of sluggish aggregate growth.
\begin{{itemize}}
\item \textbf{{Modernize core outdoor gear, RV, and marine manufacturing clusters:}} Core recreation industries exhibit four times lower year-to-year volatility than travel-based tourism. Target technical apprenticeships, supply-chain upgrades, and marine/RV electrification incentives toward established manufacturing hubs.
\item \textbf{{Target rural broadband toward scenic, affordable counties:}} High-speed internet and remote work reinforce local labor resilience---aligning rural broadband expansion with scenic legacy counties in Appalachia, Northern New England, and the Upper Great Lakes lets affordable communities capture remote-working outdoor households.
\item \textbf{{Give state outdoor offices capital grant authority:}} Equip Offices of Outdoor Recreation to coordinate federal trail grants, brownfield-to-trail conversions, and regional airport connectivity, turning existing waterways and public lands into year-round economic engines.
\end{{itemize}}
\end{{playbookbox}}

\vspace{{4pt}}
\noindent\textcolor{{RuleGray}}{{\rule{{\linewidth}}{{0.6pt}}}}\\[3pt]
{{\sffamily\footnotesize\color{{FooterGray}}
\textbf{{Data \& Analytical Methods:}} For full data sources, variable definitions, and technical modeling and validation details, see the accompanying \textit{{Technical Appendix}} (\texttt{{outputs/report/technical\_appendix.pdf}}).
}}

\end{{document}}
"""

    tex_path = report_dir / "policy_report.tex"
    tex_path.write_text(tex_text, encoding="utf-8")
    return md_path, tex_path


# ---------------------------------------------------------------------------
# Deliverable 2: Peer-Review Technical Appendix (Complete Rigor + Relocated Diagnostic Charts)
# ---------------------------------------------------------------------------
def build_technical_appendix(ctx: dict[str, Any]) -> tuple[Path, Path]:
    """Delegate Technical Appendix assembly to src.reporting.technical_appendix."""
    from src.reporting.technical_appendix import build_technical_appendix as _build_app

    return _build_app(
        ctx,
        tex_escape=tex_escape,
        fmt_p=fmt_p,
        fmt_year_ranges=fmt_year_ranges,
        fmt_sig_stars=fmt_sig_stars,
        latex_preamble_fn=_usu_latex_preamble,
    )


# ---------------------------------------------------------------------------
# XeLaTeX compilation helper (3 passes for TOC + longtable + cross-references)
# ---------------------------------------------------------------------------
def compile_xelatex(tex_path: Path) -> Path:
    """Compile a .tex document three times with XeLaTeX into a clean PDF and tidy aux files."""
    xelatex = shutil.which("xelatex") or "/Library/TeX/texbin/xelatex"
    cmd = [
        xelatex,
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-output-directory={tex_path.parent}",
        str(tex_path),
    ]
    for pass_idx in (1, 2, 3):
        logger.info("Compiling %s (XeLaTeX pass %d/3)...", tex_path.name, pass_idx)
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            tail = "\n".join((res.stdout or "").splitlines()[-45:])
            raise RuntimeError(f"XeLaTeX failed on {tex_path.name} (pass {pass_idx}):\n{tail}")

    pdf_path = tex_path.with_suffix(".pdf")
    if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
        raise RuntimeError(f"Expected non-empty PDF not produced at {pdf_path}")

    for ext in (".aux", ".log", ".out", ".toc"):
        aux = tex_path.with_suffix(ext)
        if aux.exists():
            aux.unlink()
    return pdf_path


def export_plain_text(md_path: Path, columns: int = 100) -> Path:
    """Export a clean, readable UTF-8 .txt version of a Markdown report via pandoc."""
    pandoc = shutil.which("pandoc") or "/opt/homebrew/bin/pandoc"
    txt_path = md_path.with_suffix(".txt")
    cmd = [pandoc, str(md_path), "-f", "markdown", "-t", "plain", f"--columns={columns}", "-o", str(txt_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Pandoc plain-text export failed on {md_path.name}: {res.stderr}")
    return txt_path


def build_all_reports(compile_pdfs: bool = True) -> dict[str, Path]:
    """Build Markdown, plain-text (.txt), Word (.docx), Excel (.xlsx), XeLaTeX, and PDF deliverables."""
    from src.reporting.docx_export import export_styled_docx
    from src.reporting.export_appendix_tables_xlsx import export_all_appendix_tables_xlsx
    from src.reporting.export_policy_tables_xlsx import export_all_policy_tables_xlsx

    ctx = compute_report_context()
    pol_md, pol_tex = build_policy_report(ctx)
    app_md, app_tex = build_technical_appendix(ctx)

    outputs: dict[str, Path] = {
        "policy_report_md": pol_md,
        "policy_report_txt": export_plain_text(pol_md),
        "policy_report_tex": pol_tex,
        **export_all_policy_tables_xlsx(ctx),
        **export_all_appendix_tables_xlsx(ctx),
        "technical_appendix_md": app_md,
        "technical_appendix_txt": export_plain_text(app_md),
        "technical_appendix_docx": export_styled_docx(
            app_md,
            resource_dirs=[PATHS.outputs_report, PATHS.outputs_figures],
        ),
        "technical_appendix_tex": app_tex,
    }
    if compile_pdfs:
        outputs["policy_report_pdf"] = compile_xelatex(pol_tex)
        outputs["technical_appendix_pdf"] = compile_xelatex(app_tex)
    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    produced = build_all_reports(compile_pdfs=True)
    for k, p in produced.items():
        size_kb = p.stat().st_size / 1024.0
        print(f"{k}: {p} ({size_kb:.1f} KB)")
