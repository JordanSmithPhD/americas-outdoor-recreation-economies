"""Peer-Review Technical Appendix generator (Markdown, plain text, and XeLaTeX -> PDF).

Designed for applied economists, agency analysts, legislative research staff, and peer
reviewers. Pairs full statistical rigor with plain-language readability:

- Standardized three-part framing (*Why this method was used*, *What question it
  addresses*, and *What the findings indicate*) for every modeling tier.
- Technical terms defined in plain English on first use.
- Clean, human-readable variable labels matching the data dictionary across all 10 tables
  (zero raw Python snake_case identifiers in analytical tables).
- Explicit 1–2 sentence "How to read this table" guides preceding every table.
- Transparent documentation of data cleaning, deflation, sensitivity tests, and
  candid methodological limitations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PATHS

# ---------------------------------------------------------------------------
# Human-readable label & unit maps (zero raw snake_case in tables)
# ---------------------------------------------------------------------------
UNIT_LABELS: dict[str, str] = {
    "string_2digit": "2-digit FIPS code",
    "string_2char": "2-letter postal code",
    "string": "State name",
    "categorical_8": "8 BEA regions",
    "integer_year": "Calendar year",
    "millions_2017_usd": "Millions (2017 $)",
    "2017_usd_per_capita": "2017 $ per resident",
    "2017_usd_per_job": "2017 $ per worker",
    "pct_change_yoy": "Annual % change",
    "percent": "Percent (%)",
    "percentage_points": "Percentage points",
    "persons": "Persons",
    "rate_per_1000_pop": "Per 1,000 residents",
    "years": "Years",
    "binary": "Binary (0 or 1)",
    "standardized_zscore": "Standardized index",
    "index_us_100": "Index (U.S. = 100)",
    "enplanements_per_capita": "Boardings per resident",
    "miles_per_capita": "Miles per resident",
    "degrees_f": "Degrees (°F)",
    "degrees_f_anomaly": "Departure from norm (°F)",
    "degree_days_f": "Degree days (°F)",
    "percent_anomaly": "% departure from norm",
    "pdsi_index": "Drought index (PDSI)",
    "percent_area_annual_mean": "% of state area",
    "acres_per_1000_sqmi": "Acres per 1,000 sq mi",
    "days_per_year": "Days per year",
    "ug_per_m3": "µg/m³",
}

DERIVED_VAR_LABELS: dict[str, tuple[str, str]] = {
    "fhwa_vmt_pc_yoy_pct": ("Highway Vehicle Miles Traveled per Capita (YoY %)", "No 2012 prior year; 2025 FHWA table pending"),
    "faa_enplanements_pc_yoy_pct": ("Commercial Air Enplanements per Capita (YoY %)", "No 2012 prior year; Delaware zero-service years"),
    "broadband_adoption_pct": ("Household Broadband Adoption Share (%)", "ACS broadband table launched in 2013"),
    "fhwa_vmt_pc": ("Highway Vehicle Miles Traveled per Capita", "FHWA Table VM-2 publishes on a 1-year lag"),
    "log1p_natural_res_exp_real_pc": ("Log State & Local Natural Resource Spending per Capita", "Census Gov. Finances publishes on a 1-year lag"),
    "log1p_parks_rec_exp_real_pc": ("Log State & Local Parks & Rec Spending per Capita", "Census Gov. Finances publishes on a 1-year lag"),
    "natural_res_exp_real_pc": ("State & Local Natural Resource Spending per Capita", "Census Gov. Finances publishes on a 1-year lag"),
    "parks_rec_exp_real_pc": ("State & Local Parks & Rec Spending per Capita", "Census Gov. Finances publishes on a 1-year lag"),
    "non_orsa_real_gdp_yoy_pct": ("Non-ORSA Real State GDP Growth (YoY %)", "First panel year (2012) has no prior-year growth"),
    "orsa_conv_real_va_yoy_pct": ("Conventional ORSA Activities Real Growth (YoY %)", "First panel year (2012) has no prior-year growth"),
    "orsa_emp_yoy_pct": ("ORSA Wage-and-Salary Employment Growth (YoY %)", "First panel year (2012) has no prior-year growth"),
    "orsa_gdp_share_chg_pp": ("Annual Change in ORSA Share of State GDP (pp)", "First panel year (2012) has no prior-year change"),
    "orsa_other_real_va_yoy_pct": ("Other Core ORSA Activities Real Growth (YoY %)", "First panel year (2012) has no prior-year growth"),
    "orsa_real_comp_per_worker_yoy_pct": ("Real ORSA Compensation per Worker Growth (YoY %)", "First panel year (2012) has no prior-year growth"),
    "orsa_real_va_yoy_pct": ("Real ORSA Value Added Growth (YoY %)", "First panel year (2012) has no prior-year growth"),
    "orsa_supp_real_va_yoy_pct": ("Supporting ORSA Activities Real Growth (YoY %)", "First panel year (2012) has no prior-year growth"),
    "real_pc_personal_income_yoy_pct": ("Real Per-Capita Personal Income Growth (YoY %)", "First panel year (2012) has no prior-year growth"),
    "rpp_all_items": ("Regional Price Parity: Overall Cost of Living", "BEA Regional Price Parities publish on a 1-year lag"),
    "rpp_housing": ("Regional Price Parity: Housing Rents", "BEA Regional Price Parities publish on a 1-year lag"),
    "state_local_tax_burden_pct": ("State & Local Tax Burden (% of Personal Income)", "Census Gov. Finances publishes on a 1-year lag"),
    "unemployment_rate_pct_chg_pp": ("Annual Unemployment Rate Change (pp)", "First panel year (2012) has no prior-year change"),
    "wfh_share_pct_chg_pp": ("Annual Remote Work Share Change (pp)", "First panel year (2012) has no prior-year change"),
    "drought_pdsi_mean": ("Palmer Drought Severity Index (PDSI)", "Alaska & Hawaii excluded from NOAA nClimDiv PDSI"),
    "obesity_prevalence_pct": ("Adult Obesity Prevalence (%)", "Isolated state BRFSS reporting gaps (e.g., NJ/FL)"),
    "physical_inactivity_pct": ("Adult Physical Inactivity Rate (%)", "Isolated state BRFSS reporting gaps (e.g., NJ/FL)"),
    "pm25_annual_mean": ("Annual Mean Fine Particulate Matter (PM2.5)", "Five early state-years lacked qualifying EPA monitors"),
}

CLEAN_FEATURE_LABELS: dict[str, str] = {
    "unemployment_rate_pct_chg_pp": "Annual Change in Unemployment Rate (pp)",
    "unemployment_rate_pct": "State Unemployment Rate (%)",
    "faa_enplanements_pc_yoy_pct": "Commercial Air Enplanements Growth (YoY %)",
    "faa_enplanements_pc_lag1": "Prior-Year Air Enplanements per Capita",
    "non_orsa_real_gdp_yoy_pct": "Non-ORSA Real State GDP Growth (YoY %)",
    "broadband_adoption_pct_lag1": "Prior-Year Household Broadband Share (%)",
    "winter_temp_anomaly_f": "Winter Temperature Anomaly (°F)",
    "state_local_tax_burden_pct_lag1": "Prior-Year State & Local Tax Burden (%)",
    "wfh_share_pct_lag1": "Prior-Year Remote Work / WFH Share (%)",
    "physical_inactivity_pct_lag1": "Prior-Year Physical Inactivity Rate (%)",
    "poor_air_quality_days": "Poor Air Quality / Smoke Days (AQI > 100)",
    "fhfa_hpi_yoy_pct_lag1": "Prior-Year House Price Growth (YoY %)",
    "log1p_population": "Log State Population",
    "public_land_share_pct": "Public Protected Land Share (%)",
    "nps_usfs_land_share_pct": "NPS & USFS Federal Land Share (%)",
    "urbanization_rate_pct": "Urban Population Share (%)",
    "cdd_annual": "Annual Cooling Degree Days (Summer Heat)",
    "temp_mean_f": "Annual Mean Temperature (°F)",
    "hdd_annual": "Annual Heating Degree Days (Cool Climate)",
    "land_use_reg_index": "Land-Use Regulatory Index (Wharton WRLURI)",
    "pop_growth_yoy_pct_lag1": "Prior-Year Population Growth (%)",
    "median_age_lag1": "Prior-Year Median Age (Years)",
    "log1p_wildfire_acres_burned_per_1000sqmi": "Log Wildfire Acres Burned per 1,000 sq mi",
    "rpp_all_items_lag1": "Prior-Year Regional Price Parity: All Items",
    "rpp_housing_lag1": "Prior-Year Regional Price Parity: Housing Rents",
    "parks_rec_exp_real_pc_lag1": "Prior-Year Parks & Rec Spending (2017 $/cap)",
    "natural_res_exp_real_pc_lag1": "Prior-Year Natural Resource Spending (2017 $/cap)",
    "obesity_prevalence_pct_lag1": "Prior-Year Adult Obesity Prevalence (%)",
    "net_domestic_migration_rate_lag1": "Prior-Year Net Domestic Migration (per 1,000)",
    "real_pc_personal_income_lag1": "Prior-Year Real Per-Capita Personal Income",
    "pct_bachelors_plus_lag1": "Prior-Year Bachelor's Degree+ Share (%)",
    "lwcf_apportionment_real_pc_lag1": "Prior-Year Federal LWCF Grants (2017 $/cap)",
    "rtp_apportionment_real_pc_lag1": "Prior-Year Federal Trail Grants (2017 $/cap)",
    "fhwa_vmt_pc_lag1": "Prior-Year Highway VMT per Capita",
    "water_area_share_pct": "Inland & Coastal Water Area Share (%)",
    "has_ocean_or_great_lakes_coast": "Ocean or Great Lakes Coastline (0/1)",
    "has_state_oor": "Active State Office of Outdoor Recreation (0/1)",
    "oor_years_since_est": "Years Since State Outdoor Office Established",
    "temp_anomaly_f": "Annual Mean Temperature Anomaly (°F)",
    "precip_anomaly_pct": "Annual Precipitation Anomaly (%)",
    "drought_pdsi_mean": "Palmer Drought Severity Index (PDSI)",
    "usdm_severe_drought_pct": "Severe Drought Area Share (USDM D2–D4, %)",
    "pm25_annual_mean": "Annual Mean Fine Particulate Matter (PM2.5)",
}

DOMAIN_TITLE_MAP: dict[str, str] = {
    "economic": "Economic",
    "environmental": "Environmental",
    "social": "Social",
    "political": "Political",
    "target": "Dependent Variable",
    "derived": "Derived Indicator",
    "identifier": "Identifier",
}


def _clean_treatment_label(raw: str) -> str:
    """Convert CSV treatment descriptions into clean human-readable labels."""
    mapping = {
        "State Office of Outdoor Recreation (Active)": "Active State Outdoor Office (0 to 1)",
        "State Office of Outdoor Recreation (Lagged 1 Yr)": "State Outdoor Office (1-Year Lag, 0 to 1)",
        "Parks & Rec Spending (t-1, +$50/capita)": "Prior-Year Parks & Rec Spending (+$50/cap)",
        "Wildfire Acres Burned (+1 log unit /1k sq mi)": "Wildfire Acres Burned (+1 log unit / 1k sq mi)",
        "Poor Air Quality / Smoke Days (+10 days AQI>100)": "Poor Air Quality / Smoke (+10 days AQI > 100)",
    }
    return mapping.get(raw, raw)


def build_technical_appendix(
    ctx: dict[str, Any],
    *,
    tex_escape: Any,
    fmt_p: Any,
    fmt_year_ranges: Any,
    fmt_sig_stars: Any,
    latex_preamble_fn: Any,
) -> tuple[Path, Path]:
    """Generate outputs/report/technical_appendix.md and outputs/report/technical_appendix.tex."""
    report_dir = PATHS.outputs_report
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = PATHS.outputs_figures

    registry = ctx["registry"]
    miss_df = ctx["miss_df"]
    cv_df = ctx["cv_df"]
    dom_piv = ctx["dom_piv"]
    glob_df = ctx["glob_df"]
    comp_df = ctx["comp_df"]
    twfe_df = ctx["twfe_df"]
    fit_df = ctx["fit_df"]
    cate_df = ctx["cate_df"]
    inter_nc = ctx["inter_nc"]
    inter_gdp = ctx["inter_gdp"]
    tuned = ctx["tuned"]

    # ---- A1: Complete 59-Variable Data Dictionary (Human-Readable Labels & Units) ----
    reg_rows_md = []
    reg_rows_tex = []
    role_map = {
        ("identifier", "identifier"): "Identifier",
        ("target_primary", "target"): "Primary Target",
        ("target_secondary", "target"): "Secondary Target",
    }
    domain_map = {
        "social": "Social",
        "political": "Political",
        "economic": "Economic",
        "environmental": "Environmental",
    }
    sign_map = {
        "+": "Positive (+)",
        "-": "Negative (−)",
        "+/-": "Ambiguous (±)",
        "na": "N/A",
    }
    variables_list = registry.get("variables", [])
    var_count = len(variables_list)
    reg_label_by_name: dict[str, str] = {}
    for meta in variables_list:
        vname = meta.get("name", "---")
        vlabel = meta.get("label", vname)
        reg_label_by_name[vname] = vlabel
        role = meta.get("role", "")
        dom = meta.get("domain", "")
        sec_lbl = role_map.get((role, dom), domain_map.get(dom, dom.title() or "---"))
        unit_raw = meta.get("units", "---")
        unit_clean = UNIT_LABELS.get(unit_raw, unit_raw.replace("_", " "))
        sign_raw = meta.get("expected_sign", "na")
        sign_clean = sign_map.get(sign_raw, sign_raw)
        src = meta.get("source", "---")
        short_src = src.split("(")[0].strip()
        reg_rows_md.append(f"| {vlabel} | {sec_lbl} | {unit_clean} | {sign_clean} | {src} |")
        reg_rows_tex.append(
            f"{tex_escape(vlabel)} & {tex_escape(sec_lbl)} & {tex_escape(unit_clean)} & "
            f"{tex_escape(sign_clean)} & {tex_escape(short_src)} \\\\"
        )

    # ---- A2: Missingness Audit (Human-Readable Names + Reason Column) ----
    nz_miss = miss_df[miss_df["n_missing"] > 0].sort_values(["missing_pct", "variable"], ascending=[False, True])
    nz_core = nz_miss[~nz_miss["variable"].str.endswith("_lag1")].copy()
    miss_rows_md = []
    miss_rows_tex = []
    for _, r in nz_core.iterrows():
        raw_v = str(r["variable"])
        clean_v, reason = DERIVED_VAR_LABELS.get(
            raw_v, (reg_label_by_name.get(raw_v, raw_v.replace("_", " ").title()), "Source reporting gap")
        )
        dom_clean = DOMAIN_TITLE_MAP.get(str(r["domain"]), str(r["domain"]).title())
        myrs = fmt_year_ranges(r["missing_years"])
        miss_rows_md.append(
            f"| {clean_v} | {dom_clean} | {int(r['n_obs'])} | {int(r['n_missing'])} ({r['missing_pct']:.1f}%) | {myrs} | {reason} |"
        )
        miss_rows_tex.append(
            f"{tex_escape(clean_v)} & {tex_escape(dom_clean)} & {int(r['n_obs'])} & "
            f"{int(r['n_missing'])} ({r['missing_pct']:.1f}\\%) & {tex_escape(myrs)} & {tex_escape(reason)} \\\\"
        )

    # ---- A3: Complete Tier 1 CV Performance Table ----
    spec_short = {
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
    model_short = {
        "elastic_net_fe": "Elastic Net FE",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "lightgbm": "LightGBM",
        "catboost": "CatBoost",
    }
    cv_rows_md = []
    cv_rows_tex = []
    for sk, slbl in spec_short.items():
        if sk == "log_orsa_real_va_pc":
            continue
        sub_s = cv_df[cv_df["spec_key"] == sk]
        for mk, mlbl in model_short.items():
            sub_m = sub_s[sub_s["model"] == mk].set_index("cv_scheme")
            if sub_m.empty:
                continue

            def _cell(scheme: str, df_m: pd.DataFrame = sub_m) -> str:
                if scheme not in df_m.index:
                    return "---"
                row = df_m.loc[scheme]
                return f"{row['rmse']:.2f} ({row['r2']:.3f})"

            ew = _cell("expanding_window")
            ew22 = _cell("expanding_window_2022_2025")
            sb = _cell("spatial_block_bea")
            lo = _cell("loso_state")
            cv_rows_md.append(f"| {slbl} | {mlbl} | {ew} | {ew22} | {sb} | {lo} |")
            cv_rows_tex.append(
                f"{tex_escape(slbl)} & {tex_escape(mlbl)} & {tex_escape(ew)} & {tex_escape(ew22)} & "
                f"{tex_escape(sb)} & {tex_escape(lo)} \\\\"
            )

    # ---- A4: Human-Readable Optuna Hyperparameter Table ----
    hp_specs = [
        "orsa_real_va_yoy_pct",
        "orsa_real_va_yoy_pct_nocovid",
        "orsa_gdp_share_pct",
        "orsa_conv_real_va_yoy_pct",
        "orsa_supp_real_va_yoy_pct",
    ]
    hp_rows_md = []
    hp_rows_tex = []
    for sk in hp_specs:
        best_m = tuned["best_tree_by_spec"][sk]
        p = tuned["params"][sk][best_m]
        depth = p.get("max_depth", p.get("depth", "---"))
        n_trees = p.get("n_estimators", p.get("iterations", "---"))
        lr = p.get("learning_rate", 0.0)
        subsample = p.get("subsample", 1.0)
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
        hp_rows_md.append(
            f"| {spec_short[sk]} | {model_short[best_m]} | {depth} | {n_trees} trees (rate {lr:.3f}) | {reg_desc} |"
        )
        hp_rows_tex.append(
            f"{tex_escape(spec_short[sk])} & {tex_escape(model_short[best_m])} & {depth} & "
            f"{n_trees} ({lr:.3f}) & {tex_escape(reg_desc)} \\\\"
        )

    # ---- A5: TreeSHAP Tables (Clean Labels, Zero Code Abbreviations) ----
    dom_rows_md = []
    dom_rows_tex = []
    for sk in [
        "orsa_supp_real_va_yoy_pct",
        "orsa_real_va_yoy_pct",
        "orsa_real_va_yoy_pct_nocovid",
        "orsa_conv_real_va_yoy_pct",
        "orsa_emp_yoy_pct",
        "orsa_real_va_pc",
        "orsa_gdp_share_pct",
    ]:
        if sk not in dom_piv.index:
            continue
        r = dom_piv.loc[sk]
        best_m = model_short.get(tuned["best_tree_by_spec"].get(sk, ""), "")
        dom_rows_md.append(
            f"| {spec_short.get(sk, sk)} | {best_m} | {r['economic']:.1f}% | {r['environmental']:.1f}% | "
            f"{r['social']:.1f}% | {r['political']:.1f}% |"
        )
        dom_rows_tex.append(
            f"{tex_escape(spec_short.get(sk, sk))} & {tex_escape(best_m)} & {r['economic']:.1f}\\% & "
            f"{r['environmental']:.1f}\\% & {r['social']:.1f}\\% & {r['political']:.1f}\\% \\\\"
        )

    g_nc = glob_df[glob_df["spec_key"] == "orsa_real_va_yoy_pct_nocovid"].head(15).reset_index(drop=True)
    g_gdp = glob_df[glob_df["spec_key"] == "orsa_gdp_share_pct"].head(15).reset_index(drop=True)
    top15_md = []
    top15_tex = []
    for i in range(15):
        r1 = g_nc.iloc[i]
        r2 = g_gdp.iloc[i]
        l1 = CLEAN_FEATURE_LABELS.get(r1["feature"], r1["feature_label"])
        l2 = CLEAN_FEATURE_LABELS.get(r2["feature"], r2["feature_label"])
        d1 = DOMAIN_TITLE_MAP.get(r1["domain"], r1["domain"].title())
        d2 = DOMAIN_TITLE_MAP.get(r2["domain"], r2["domain"].title())
        top15_md.append(
            f"| {i+1} | {l1} ({d1}) | {r1['pct_share']:.1f}% ({r1['spearman_direction']:+.2f}) | "
            f"{l2} ({d2}) | {r2['pct_share']:.1f}% ({r2['spearman_direction']:+.2f}) |"
        )
        top15_tex.append(
            f"{i+1} & {tex_escape(l1)} & {r1['pct_share']:.1f}\\% ({r1['spearman_direction']:+.2f}) & "
            f"{tex_escape(l2)} & {r2['pct_share']:.1f}\\% ({r2['spearman_direction']:+.2f}) \\\\"
        )

    inter_rows_md = []
    inter_rows_tex = []
    for i in range(10):
        r1 = inter_nc.iloc[i]
        r2 = inter_gdp.iloc[i]
        p1 = (
            f"{CLEAN_FEATURE_LABELS.get(r1['feature_1'], r1['label_1'])} × "
            f"{CLEAN_FEATURE_LABELS.get(r1['feature_2'], r1['label_2'])}"
        )
        p2 = (
            f"{CLEAN_FEATURE_LABELS.get(r2['feature_1'], r2['label_1'])} × "
            f"{CLEAN_FEATURE_LABELS.get(r2['feature_2'], r2['label_2'])}"
        )
        inter_rows_md.append(
            f"| {i+1} | {p1} | {r1['mean_abs_interaction']:.3f} | {p2} | {r2['mean_abs_interaction']:.3f} |"
        )
        inter_rows_tex.append(
            f"{i+1} & {tex_escape(p1)} & {r1['mean_abs_interaction']:.3f} & "
            f"{tex_escape(p2)} & {r2['mean_abs_interaction']:.3f} \\\\"
        )

    # ---- A6.1: Full LinearDML vs TWFE Comparison (Clean Labels) ----
    comp_rows_md = []
    comp_rows_tex = []
    for _, r in comp_df.iterrows():
        sk_lbl = spec_short.get(r["spec_key"], r["spec_key"])
        tr_clean = _clean_treatment_label(str(r["treatment_label"]))
        dml_s = f"{r['dml_ate']:+.3f} ({r['dml_se']:.3f}, {fmt_p(r['dml_pval'])})"
        if pd.notna(r["twfe_coef"]):
            twfe_s = f"{r['twfe_coef']:+.3f} ({r['twfe_se_dk']:.3f}, {fmt_p(r['twfe_pval_dk'])})"
        else:
            twfe_s = "---"
        comp_rows_md.append(f"| {sk_lbl} | {tr_clean} | {dml_s} | {twfe_s} |")
        comp_rows_tex.append(
            f"{tex_escape(sk_lbl)} & {tex_escape(tr_clean)} & "
            f"{tex_escape(dml_s)} & {tex_escape(twfe_s)} \\\\"
        )

    # ---- A6.2: Full TWFE Regression Table (Human-Readable Predictor Labels) ----
    twfe_specs = [
        ("orsa_real_va_yoy_pct", "All-Year Growth"),
        ("orsa_real_va_yoy_pct_nocovid", "Excl. COVID"),
        ("orsa_conv_real_va_yoy_pct", "Conventional"),
        ("orsa_supp_real_va_yoy_pct", "Supporting"),
        ("orsa_gdp_share_pct", "GDP Share"),
        ("log_orsa_real_va_pc", "Log VA/Cap"),
    ]
    twfe_vars = list(twfe_df[twfe_df["spec_key"] == "orsa_real_va_yoy_pct"]["variable"])
    twfe_var_labels = {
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

    twfe_rows_md = []
    twfe_rows_tex = []
    for v in twfe_vars:
        vlbl = twfe_var_labels.get(v, v)
        cells_md = []
        cells_tex = []
        for sk, _ in twfe_specs:
            sub = twfe_df[(twfe_df["spec_key"] == sk) & (twfe_df["variable"] == v)]
            if sub.empty:
                cells_md.append("---")
                cells_tex.append("---")
            else:
                r = sub.iloc[0]
                st = fmt_sig_stars(r["pval_driscoll_kraay"])
                dec = 3 if sk in ("log_orsa_real_va_pc", "orsa_gdp_share_pct") else 2
                cells_md.append(f"{r['coef']:+.{dec}f}{st} ({r['se_driscoll_kraay']:.{dec}f})")
                cells_tex.append(f"{r['coef']:+.{dec}f}{tex_escape(st)} ({r['se_driscoll_kraay']:.{dec}f})")
        twfe_rows_md.append(f"| {vlbl} | " + " | ".join(cells_md) + " |")
        twfe_rows_tex.append(f"{tex_escape(vlbl)} & " + " & ".join(cells_tex) + r" \\")

    fit_idx = fit_df.set_index("spec_key")
    n_cells = [f"{int(fit_idx.loc[sk, 'n_obs'])}" for sk, _ in twfe_specs]
    r2_cells = [f"{fit_idx.loc[sk, 'r2_inclusive']:.3f}" for sk, _ in twfe_specs]
    f_cells = [f"{fit_idx.loc[sk, 'f_stat']:.2f}" for sk, _ in twfe_specs]

    # ---- A6.3: CausalForestDML Heterogeneity Table (Clean Labels) ----
    mod_labels = {
        "public_land_share_pct": "Public Protected Land Share (%)",
        "wfh_share_pct_lag1": "Prior-Year Remote Work Share (%)",
        "net_domestic_migration_rate_lag1": "Prior-Year Net Domestic Migration",
        "real_pc_personal_income_lag1": "Prior-Year Real Income per Capita",
    }
    cate_rows_md = []
    cate_rows_tex = []
    for (tr, mod), grp in cate_df.groupby(["treatment_label", "modifier"], sort=False):
        t1 = grp[grp["modifier_group"].str.startswith("Low")].iloc[0]
        t2 = grp[grp["modifier_group"].str.startswith("Medium")].iloc[0]
        t3 = grp[grp["modifier_group"].str.startswith("High")].iloc[0]
        tr_clean = _clean_treatment_label(str(tr))
        ml = mod_labels.get(mod, mod)
        s1 = f"{t1['cate_mean']:+.2f} [{t1['cate_ci_low']:+.2f}, {t1['cate_ci_high']:+.2f}]"
        s2 = f"{t2['cate_mean']:+.2f} [{t2['cate_ci_low']:+.2f}, {t2['cate_ci_high']:+.2f}]"
        s3 = f"{t3['cate_mean']:+.2f} [{t3['cate_ci_low']:+.2f}, {t3['cate_ci_high']:+.2f}]"
        cate_rows_md.append(f"| {tr_clean} | {ml} | {s1} | {s2} | {s3} |")
        cate_rows_tex.append(
            f"{tex_escape(tr_clean)} & {tex_escape(ml)} & {tex_escape(s1)} & {tex_escape(s2)} & {tex_escape(s3)} \\\\"
        )

    # -----------------------------------------------------------------------
    # Write Technical Appendix Markdown (Plain-Language Rigor & Full Transparency)
    # -----------------------------------------------------------------------
    md_text = f"""# Peer-Review Technical Appendix

**Methodological Companion to: "What’s Driving the Growth of the Outdoor Recreation Industry Across the U.S.?"**

*Institute of Outdoor Recreation and Tourism (IORT), Utah State University | Balanced 50-State Panel (2012–2025; Deterministic Seed = 42)*

---

## Reader's Guide & Analytical Architecture

To keep the main Executive Policy Report focused on clear takeaways for legislators, Governors' Offices, and industry leaders, this Technical Appendix documents every data source, modeling decision, diagnostic test, and limitation behind those findings. We designed this companion for applied economists, agency analysts, legislative research staff, and academic peer reviewers.

Our research pipeline answers three distinct empirical questions using three complementary modeling tiers—each framed below around **why it was used**, **what question it addresses**, and **what the findings indicate**:

1. **Tier 1 — Panel-Aware Predictive Modeling (Sections A3–A4 & Figure A1):** Compares a disciplined linear panel benchmark (**Elastic Net** with state and year fixed effects) against four regularized decision-tree ensembles (**Random Forest**, **XGBoost**, **LightGBM**, and **CatBoost**) under strict temporal and geographic holdout tests.
2. **Tier 2 — Exact TreeSHAP Feature Attribution (Section A5):** Translates the best-performing predictive models into exact, additive factor shares, nonlinear threshold curves, and state-level growth decompositions powering Policy Report Figures 3–6.
3. **Tier 3 — Causal Policy Estimation & Econometric Benchmarking (Section A6 & Figure A2):** Pairs **Double/Debiased Machine Learning (DoubleML)** with **Two-Way Fixed Effects (TWFE)** panel regressions to isolate the economic effects of state parks funding, State Offices of Outdoor Recreation (OORs), wildfire burns, and wildfire smoke—backing Policy Report Figure 7 and Table 2.

---

## A1. Complete Variable Registry & Data Provenance ({var_count} Variables)

We built a balanced **state-year panel**—a dataset tracking the exact same 50 U.S. states every calendar year from 2012 through 2025 (700 state-year observations total, and 650 observations for annual growth rates from 2013 through 2025). The District of Columbia and U.S. territories are excluded so every observation represents a sovereign U.S. state with comparable governance and public-land structures.

**How to read Table A1:** Each row lists one of the {var_count} canonical variables organized by analytical role (panel identifiers, dependent variables, and four predictor domains), its measurement unit, its expected directional relationship based on regional economics literature (`+` higher values lift outdoor recreation; `−` higher values reduce it; `±` competing theoretical forces), and its official public agency source.

| Variable | Role / Domain | Measurement Unit | Expected Direction | Primary Public Source |
| :--- | :--- | :--- | :---: | :--- |
{chr(10).join(reg_rows_md)}

---

## A2. Data Pipeline, Deflation, Missingness & Leakage Safeguards

Every empirical finding depends on clean, inflation-adjusted measurements that avoid circular correlations and look-ahead bias. Below we document the exact researcher decisions made during panel assembly.

### Inflation Adjustments & Avoiding Circularity

1. **Activity-Specific Inflation Adjustment (Deflation):** Raw dollar totals from the BEA Outdoor Recreation Satellite Account (Nov. 6, 2026 release) mix real industry growth with rising prices. We deflate nominal state value added for each recreation category into constant **chained 2017 dollars** using BEA's official national activity-specific **chain-type price indexes** (price trackers weighted specifically for boating, RVing, lodging, and other recreation subsectors, indexed to `2017 = 100`). Worker compensation per job is deflated into 2017 dollars using the Federal Reserve's Personal Consumption Expenditures Price Index (`PCEPI`), and all 50 state 2025 totals were verified directly against BEA's published state release.
2. **Eliminating Mechanical Endogeneity in State GDP Growth:** Including total state GDP growth as a predictor of outdoor recreation growth introduces **mechanical endogeneity**—an artificial built-in correlation caused by outdoor recreation literally being counted inside total state GDP. We eliminate this overlap by subtracting real outdoor recreation value added from total real state GDP before calculating annual **Non-ORSA Real State GDP Growth**.
3. **Preventing Reverse Causality with 1-Year Lags:** For slow-moving demographic, fiscal, housing, and public-investment indicators (such as parks spending, remote-work share, and housing costs), we align prior-year (`t-1`) levels to predict current-year (`t`) outdoor recreation outcomes. This ensures policy spending and demographic shifts strictly precede the economic growth they are used to explain.

### Series Harmonization, Outlier Guards & Fold-Local Imputation

- **2020 Census ACS Pandemic Gap:** Because COVID-19 disrupted survey collection, the U.S. Census Bureau did not publish standard 1-year American Community Survey (ACS) tables for 2020. We linearly interpolated 2020 values within each state between 2019 and 2021 and preserved a dedicated transparency flag marking every interpolated cell.
- **2013–2015 Broadband Re-Indexing:** In 2016, the Census Bureau renumbered its household internet table (`B28002`), causing an artificial structural jump if left raw (2013–2015 cell `004E` measured DSL alone rather than all broadband). We harmonized 2013–2015 using `(All Internet − Dial-Up Only) / Total Households`, verified smooth and continuous across 2013–2025 (every state strictly within 55%–99%).
- **2025 ACS Education Cell Update:** Following Census table renumbering in 2025, state bachelor's degree attainment for 2025 was pulled directly from the official ACS Subject Table (`S1501`) to ensure an uninterrupted 2012–2025 series.
- **Delaware Airport Winsorization:** Delaware had zero commercial airline boardings during 2012 and 2016–2020 and jumped +2,525% when limited service resumed in 2023. We apply **winsorization**—capping extreme ratio outliers to `[-95%, +200%]` (the next highest authentic state observation is Maine's +119.4% post-COVID rebound in 2021)—so one tiny-base reopening cannot skew 50-state estimates.
- **Zero Data Leakage in Missing-Value Imputation and Scaling:** **Data leakage** occurs when information from test states or future years accidentally informs preprocessing steps like median imputation or feature scaling, artificially inflating reported accuracy. All missing-value imputation (using training-fold medians) and standardization fit strictly inside each cross-validation training fold, verified by automated unit tests.

### Missingness Audit (Base Variables with Any Missing Observations)

**How to read Table A2:** Out of 700 possible state-year cells (50 states × 14 years), this table lists every base variable with any missing entries, the number and share of missing cells, the affected years, and the concrete reason for the gap. Notice that almost all missingness stems cleanly from either the first panel year (2012, which has no prior year for growth rates) or standard 1-year federal reporting lags for 2025.

| Variable | Domain | Valid Obs. | Missing Obs. (%) | Affected Years | Reason for Missingness |
| :--- | :--- | ---: | ---: | :--- | :--- |
{chr(10).join(miss_rows_md)}

---

## A3. Tier 1 — Panel-Aware Cross-Validation & Predictive Benchmarks

### A3.1 Panel-Aware Cross-Validation Design

- **Why this method was used:** Standard machine learning pipelines randomly shuffle rows into training and test sets. On state-year panel data, random shuffling fails because a model can easily peek at Utah in 2018 and 2020 to guess Utah in 2019, or use Colorado's 2020 pandemic crash to guess neighboring Utah's crash—creating wildly overstated accuracy. To test honest generalization, we enforce three strict **panel-aware cross-validation (CV)** schemes:
  1. **Expanding-Window Temporal CV:** Trains exclusively on past years and predicts the next unseen future year, rolling forward year by year from 2020 through 2025 (and separately evaluating the post-pandemic 2022–2025 window).
  2. **8-Region Spatial-Block CV:** Holds out an entire multi-state BEA economic region (such as all Rocky Mountain or all Southeast states) at once so shared regional weather or migration shocks cannot leak from neighboring states.
  3. **50-State Leave-One-State-Out (LOSO) CV:** Holds out all 13 years of one entire state, trains on the remaining 49 states, and repeats across all 50 states to measure out-of-state generalization.
- **What question it addresses:** *"How accurately can our models predict outdoor recreation growth and industry size for states, geographic regions, and future years they have never seen during training?"*
- **What the findings indicate:** Models generalize remarkably well across unseen states and regions (**LOSO $R^2 = 0.831$** and **Spatial-Block $R^2 = 0.816$** on annual growth, with typical prediction errors of roughly 4.2 to 4.5 percentage points). As expected, forecasting the unprecedented 2020 pandemic collapse in real time is difficult for every model—yet once the pandemic shock passes (2022–2025), **XGBoost achieves the lowest forecasting error** (`RMSE = 4.65` percentage points, beating every linear and tree alternative).

### A3.2 Comparing Linear Models vs. Regularized Tree Ensembles

- **Why these methods were used:** We intentionally pit two distinct modeling families against each other. **Elastic Net with State and Year Fixed Effects**—a linear model that combines L1 variable selection and L2 coefficient shrinkage to prevent overfitting—provides a transparent straight-line benchmark. Four **decision-tree ensembles** (**Random Forest**, **XGBoost**, **LightGBM**, and **CatBoost**) build layered "if-then" branching rules capable of uncovering sharp tipping points (such as housing rent cliffs) and multi-factor interactions that straight lines miss.
- **What question they address:** *"Do nonlinear thresholds and cross-domain interactions meaningfully improve out-of-sample predictions beyond what a well-regularized linear model already captures?"*
- **What the findings indicate:** The comparison yields a clear, practical division of labor. When forecasting an unprecedented shock outside historical experience (the −56% 2020 pandemic collapse), linear Elastic Net outperforms trees (`RMSE 11.42` vs. `13.88–14.06 pp`) because trees cannot extrapolate linearly beyond historical extremes. Conversely, in normal post-COVID forecasting (`2022–2025`) and especially on structural industry size—**Real ORSA Output per Capita** (`RMSE $180–$193` vs. `$305` for Elastic Net) and **ORSA Share of State GDP** (`R² 0.89–0.93` vs. `0.72`)—boosted trees decisively outperform linear models, confirming that long-run outdoor specialization operates through strong nonlinear thresholds.

![Appendix Figure A1: Tier 1 Panel-Aware Cross-Validation Benchmarks](../figures/fig_app01_ml_cv_benchmarks.png)

**How to read Table A3:** Each cell shows **Out-of-Sample RMSE** (Root Mean Squared Error, representing the model's typical prediction error in the outcome's native units—lower is better) followed in parentheses by **Out-of-Sample $R^2$** (the share of unseen variation explained—higher is better; a negative $R^2$ indicates that a model forecasting through a major structural break like COVID-19 performed worse than predicting the historical average). Columns compare all four holdout tests across all 9 target outcomes and 5 model families.

| Target Outcome | Model Family | Temporal CV (2020–25) | Temporal CV (2022–25) | Spatial-Block CV (8 Regions) | LOSO CV (50 States) |
| :--- | :--- | ---: | ---: | ---: | ---: |
{chr(10).join(cv_rows_md)}

---

## A4. Preventing Small-Sample Overfitting: Hyperparameter Regularization

- **Why this method was used:** With 650 annual growth observations across 50 states, unconstrained machine learning models can easily memorize random state-year noise rather than genuine economic relationships. We tune every model using **Optuna** (an automated Bayesian search algorithm running 25 trials per model under fixed seed `42`, scored strictly on inner 8-Region Spatial-Block CV error) while enforcing strict **regularization caps**—deliberate guardrails limiting every tree to **at most 2 to 4 branching levels** (`max_depth ≤ 4`), requiring substantial observations per leaf, and imposing strong L1/L2 shrinkage penalties.
- **What question it addresses:** *"How do we capture genuine two- to four-way interactions and thresholds without letting flexible tree models overfit a modest 50-state panel?"*
- **What the findings indicate:** Tight regularization kept out-of-sample Spatial-Block and LOSO accuracy virtually identical across every headline model (`RMSE 4.22–4.49 pp`), demonstrating that our chosen ensembles capture repeatable multi-state structure rather than memorizing state-specific quirks.

**How to read Table A4:** For each core outcome, the table identifies the best-performing tree ensemble selected by Spatial-Block CV alongside its tuned structural complexity: **Max Depth** caps how many variables can interact in a single branch, **Trees & Learning Rate** balance gradual step-by-step learning against complexity, and **Regularization & Sampling Guards** show the exact leaf-size minimums, shrinkage penalties, and subsampling ratios preventing overfitting.

| Target Outcome | Selected Tree Model | Max Depth | Trees & Learning Rate | Regularization & Sampling Guards |
| :--- | :--- | :---: | :--- | :--- |
{chr(10).join(hp_rows_md)}

---

## A5. Tier 2 — Exact TreeSHAP Attribution & Pairwise Interactions

- **Why this method was used:** Decision-tree ensembles excel at capturing curved relationships, but they do not produce a single linear slope coefficient. We apply **TreeSHAP** (*Shapley Additive Explanations*—a game-theoretic accounting method that fairly allocates each prediction across every input factor so all individual contributions sum exactly to the model's prediction). We verify exact mathematical additivity across every state-year observation (maximum discrepancy `< 10⁻¹²`), turning tree ensembles into transparent, auditable economic decompositions.
- **What question it addresses:** *"Which broad domain—Economic, Environmental, Social, or Political—and which individual state factors explain the largest share of variation in short-term annual growth versus long-term industry specialization, and which factors reinforce one another?"*
- **What the findings indicate:** TreeSHAP uncovers a striking structural divide that anchors the main Executive Policy Report. Short-term **Supporting Activities (travel and tourism)** swings are **79.7% economic**, whereas removing the 2020–2021 pandemic shock reveals a much more balanced normal-year growth engine (**56.3% economic**, **43.7% environmental, social, and political**). Meanwhile, **Conventional core recreation growth** is majority non-economic (**53.9%**), and long-run **ORSA Share of State GDP** is **71.2% environmental and social** (40.4% public lands/climate + 30.8% demographics/lifestyle). Pairwise interaction diagnostics further reveal that **Remote Work × Unemployment Change** (`0.150` pp) and **Household Broadband × Unemployment Change** (`0.119` pp) are the top two cross-factor synergies in typical-year growth.

### Four-Domain TreeSHAP Attribution Matrix

**How to read Table A5.1:** Each row sums to 100% across the four theoretical domains, showing what share of the selected model's total explanatory influence (`mean |TreeSHAP|`) comes from each domain. Comparing rows from top (short-term tourism swings) to bottom (long-term GDP specialization) highlights the shift from macroeconomic drivers to natural and demographic endowments.

| Target Outcome | Selected Ensemble | Economic | Environmental | Social | Political |
| :--- | :--- | ---: | ---: | ---: | ---: |
{chr(10).join(dom_rows_md)}

### Top 15 Ranked Predictors: Typical-Year Growth vs. Long-Term GDP Share

**How to read Table A5.2:** Predictors are ranked 1–15 by their percentage share of total explanatory influence (`mean |TreeSHAP|`). Numbers in parentheses report the **Spearman rank correlation ($\\rho$)** between the predictor and its TreeSHAP effect—a directional indicator ranging from `−1.0` to `+1.0` where positive values mean higher levels generally boost the outcome, negative values mean higher levels generally reduce it, and values near zero indicate curved (non-monotonic) peaks.

| Rank | Typical-Year Growth Driver (Excl. COVID) | Share ($\\rho$) | Long-Term ORSA Share of State GDP Driver | Share ($\\rho$) |
| :---: | :--- | ---: | :--- | ---: |
{chr(10).join(top15_md)}

### Top 10 Pairwise Interaction Strengths

**How to read Table A5.3:** Values report each variable pair's average absolute pairwise interaction (`mean |SHAP interaction|`) in the outcome's units (percentage points of annual growth on the left; percentage points of state GDP share on the right). Higher values indicate pairs whose joint effect differs most strongly from simply adding their individual effects separately.

| Rank | Typical-Year Growth Interaction Pair | Avg. Magnitude (pp) | ORSA GDP Share Interaction Pair | Avg. Magnitude (pp) |
| :---: | :--- | ---: | :--- | ---: |
{chr(10).join(inter_rows_md)}

---

## A6. Tier 3 — Causal Policy Estimation: DoubleML vs. Two-Way Fixed Effects

Predictive importance tells us *what tracks growth*, not *what happens if a state changes policy*. States that spend generously on parks or launch an Office of Outdoor Recreation already differ in terrain, income, and visitor appeal. To separate genuine policy and hazard impacts from background confounding, we deploy two distinct causal frameworks side by side and explicitly compare where they agree and diverge.

### A6.1 Double/Debiased Machine Learning (`LinearDML`)

- **Why this method was used:** Linear regressions struggle when confounding variables (like climate, public lands, and housing costs) affect both policy adoption and outdoor GDP in curved ways. **Double/Debiased Machine Learning (DoubleML)** solves this through **orthogonalization**—a two-stage procedure that uses flexible ML models to predict *both* the economic outcome and the policy variable from all 30+ background factors, then estimates the policy's isolated **Average Treatment Effect (ATE)** purely from the remaining unexplained residuals. To prevent overfitting bias, we run **state-grouped 5-fold cross-fitting**, ensuring nuisance models are always trained on separate groups of states before evaluating each policy lever.
- **What question it addresses:** *"After flexibly removing nonlinear confounding from state income, population, public lands, climate, and macroeconomic cycles, what is the isolated effect of investing in parks, establishing a State Office of Outdoor Recreation, experiencing severe wildfire burns, or enduring wildfire smoke?"*
- **What the findings indicate:** DoubleML identifies two large, highly precise structural effects in per-capita real output (`ln(Real ORSA VA per Capita)`): an additional **+\\$50 per capita** in lagged state and local parks spending raises output by **+3.86%** (`SE = 0.70%, p < 0.001`), while **+10 poor air quality days (AQI > 100)** cuts output by **−13.94%** (`SE = 2.01%, p < 0.001`) and reduces ORSA GDP share by **−0.544 percentage points** (`p < 0.001`). Establishing a **State Office of Outdoor Recreation** yields an encouraging **+3.37%** per-capita level point estimate (`SE = 2.46%, p = 0.171`) that does not yet cross conventional 95% significance because over half of active offices launched between 2019 and 2024.

![Appendix Figure A2: Causal DoubleML vs. TWFE Comparison](../figures/fig_app02_causal_dml_vs_twfe.png)

**How to read Table A6.1:** Each row compares our orthogonalized **LinearDML** estimate against a standard **Two-Way Fixed Effects (TWFE)** estimate for the same outcome and policy or hazard lever. Cells report the estimated effect followed in parentheses by its standard error and $p$-value (`*** p < 0.001`, `** p < 0.01`, `* p < 0.05`). For *Log Real ORSA VA per Capita*, multiply the coefficient by 100 to read the approximate percentage change (e.g., `+0.039` equals `+3.9%`).

| Target Outcome | Policy or Environmental Lever | DoubleML (`LinearDML`) ATE (SE, $p$) | TWFE (`PanelOLS`) Coef. (DK SE, $p$) |
| :--- | :--- | :--- | :--- |
{chr(10).join(comp_rows_md)}

### A6.2 Two-Way Fixed Effects (`PanelOLS`) Benchmark & Method Synthesis

- **Why this method was used:** **Two-Way Fixed Effects (TWFE)** is the standard econometric benchmark for state panel studies. It absorbs every unchanging feature of each state (mountains, coastlines, historic brand) via state fixed effects and every nationwide annual shock (recessions, COVID-19, federal stimulus) via year fixed effects, relying strictly on within-state changes over time. Because economic and weather shocks ripple across neighboring states and persist across consecutive years, we compute **Driscoll–Kraay standard errors** (uncertainty estimates specifically valid under cross-state spatial correlation and multi-year persistence), cross-checked against **state-clustered standard errors** (accounting for within-state serial correlation).
- **What question it addresses:** *"When each state is compared strictly against its own historical average after removing national year shocks, which year-to-year changes in economic, demographic, fiscal, and environmental conditions move outdoor recreation output?"*
- **What the findings indicate — Where DoubleML and TWFE Agree vs. Diverge:**
  - **Strong Agreement on Annual Growth & Macro Drivers:** Both DoubleML and TWFE agree that single-year percentage changes in outdoor recreation output are driven primarily by labor-market tightening (`−2.05 pp` per `+1 pp` unemployment rise, `p < 0.001`) and broader non-ORSA GDP expansion (`+0.35 pp` ex-COVID, `p = 0.033`; `+0.39 pp` in Conventional activities, `p < 0.001`), while higher prior-year housing rents measurably drag Conventional recreation growth (`−0.075 pp` per RPP point, `p = 0.023`). Both methods also agree that neither parks funding nor opening a State OOR produces an instantaneous one-year growth spike—capital assets and institutions take years to compound.
  - **Informative Divergence on Wildfire Acres Burned (Confounding Resolved):** In naive linear TWFE, wildfire acres burned produces a counterintuitive *positive* short-run growth slope (`+0.20 pp, p < 0.001`), driven by warm/dry summer confounding and emergency federal fire-suppression spending flowing into local lodging and aviation receipts. Once DoubleML nonlinearly strips out temperature, drought, and macro conditions, that spurious bump disappears (ex-COVID annual growth `−0.017 pp, p = 0.805`) and true structural erosion emerges (`−0.059 pp` GDP share, `p = 0.005`; `−1.03%` per-capita output, `p = 0.061`).
  - **Informative Divergence on Slow-Moving Capital Levels:** Because TWFE state fixed effects remove all persistent cross-state differences in parks funding and chronic air quality—leaving only narrow year-to-year budget noise—TWFE level slopes attenuate toward zero (`+0.002` for parks; `−0.010` for smoke). DoubleML retains cross-state variation while nonlinearly orthogonalizing 30+ observed confounders, capturing the durable structural return to sustained parks spending (`+3.86%, p < 0.001`) and chronic smoke exposure (`−13.94%, p < 0.001`).

**How to read Table A6.2:** Each column represents a separate Two-Way Fixed Effects regression absorbing both State and Year Fixed Effects. Cells show the linear slope coefficient followed in parentheses by its Driscoll–Kraay standard error (`*** p < 0.001`, `** p < 0.01`, `* p < 0.05`). For the first four columns, coefficients represent percentage-point changes in annual growth; for *GDP Share*, percentage-point changes in ORSA share of state GDP; for *Log VA/Cap*, approximate proportional changes (multiply by 100 for %).

| Predictor | All-Year Growth | Excl. COVID | Conventional | Supporting | GDP Share | Log VA/Cap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(twfe_rows_md)}
| **Observations ($N$)** | {" | ".join(n_cells)} |
| **Inclusive $R^2$** | {" | ".join(r2_cells)} |
| **Model $F$-Statistic** | {" | ".join(f_cells)} |

### A6.3 Exploratory Treatment Effect Heterogeneity (`CausalForestDML`)

- **Why this method was used:** Policies rarely affect every state identically. **Causal Forests (`CausalForestDML`)** extend DoubleML by allowing estimated treatment effects to vary smoothly across state characteristics—producing **Conditional Average Treatment Effects (CATEs)** that test whether policy payoffs differ in high-public-land, high-remote-work, high-migration, or high-income states.
- **What question it addresses:** *"Does the short-run annual growth impact of State OORs, parks funding, wildfires, or smoke vary systematically across different types of states?"*
- **What the findings indicate:** Point estimates hint at plausible patterns—for instance, wildfire smoke appears more damaging in high-remote-work and higher-income states (`−0.43 pp` and `−0.36 pp` in the top tertile vs. near zero in the bottom tertile)—but every 95% confidence interval spans zero comfortably. This confirms that with 650 state-year observations, subgroup CATEs on noisy single-year growth lack statistical power and should be read as exploratory diagnostics rather than definitive subgroup forecasts.

**How to read Table A6.3:** Each row splits the 50 states into three equal groups—Low (bottom third, T1), Medium (middle third, T2), and High (top third, T3)—along a structural modifier. Cells report the estimated average effect on annual real ORSA growth (`Mean CATE`) followed in brackets by its 95% confidence interval; intervals spanning zero indicate no statistically distinguishable subgroup difference.

| Policy or Hazard Lever | Structural Modifier | Low Third (T1) | Middle Third (T2) | High Third (T3) |
| :--- | :--- | ---: | ---: | ---: |
{chr(10).join(cate_rows_md)}

---

## A7. Sensitivity Checks, Honest Limitations & Reproducibility

### A7.1 Sensitivity & Robustness Checks

To verify that headline findings are not artifacts of a single historical shock or modeling choice, we conducted four structured robustness checks:

1. **Excluding the 2020–2021 COVID-19 Shock:** *Why tested:* Pandemic lockdowns triggered an unprecedented `-56%` collapse in tourism-heavy states followed by a `+50%` snapback, risking macroeconomic shocks drowning out structural drivers. *Result:* Excluding 2020–2021 improves 50-state LOSO prediction accuracy from `4.22 pp` to `3.12–3.39 pp` and increases the non-economic TreeSHAP share from `30.3%` to `43.7%`, strengthening our main conclusion that normal-year growth relies heavily on lifestyle, climatic, and institutional factors alongside broader macro conditions.
2. **Conventional vs. Supporting Activity Decomposition:** *Why tested:* Core outdoor gear/activities and travel/hospitality services face fundamentally different demand dynamics. *Result:* Supporting activities show fourfold higher volatility (`SD 18.40%` vs. `4.58%`) and `79.7%` economic attribution versus `46.1%` for Conventional activities, confirming that policy guidance must distinguish tourism-dependent destinations from core gear and recreation states.
3. **Contemporaneous vs. 1-Year Lagged State OOR Timing:** *Why tested:* Newly created state outdoor offices may take at least a year to staff up and launch grant programs. *Result:* Across all 8 specifications (Table A6.1), active and 1-year-lagged OOR estimates match closely (e.g., `+3.4%` vs. `+3.2%` on `ln(Real VA/Capita)`), confirming findings are insensitive to 1-year timing shifts.
4. **Output Levels vs. Single-Year Growth Rates:** *Why tested:* Durable capital outlays (parks, trails) and persistent hazards (chronic smoke) shift long-run productive capacity more visibly than noisy single-year percentage changes. *Result:* Both parks funding (`+3.86%, p < 0.001`) and poor air quality (`−13.94%, p < 0.001`) register cleanly in per-capita output levels while remaining noisy in 1-year growth rates, underscoring why policymakers must evaluate outdoor infrastructure on multi-year horizons.

### A7.2 Honest Methodological Limitations

Transparent research states clearly what the data and models *cannot* prove:

1. **State-Level Aggregation Masks Local Gateway-Community Realities:** BEA ORSA accounts are published at the state level. Averaging booming gateway counties (such as Summit County, UT or Gallatin County, MT) with large non-gateway metro areas dilutes hyper-local housing bottlenecks, trail congestion, and localized wildfire closures—meaning real economic pressures inside gateway towns are almost certainly sharper than statewide averages reveal.
2. **Observational Policy Adoption Is Not a Randomized Experiment:** Even after DoubleML removes 30+ nonlinear observed confounders and TWFE absorbs time-invariant state characteristics, unmeasured political momentum, private industry investments, or coordinated tourism marketing campaigns could still coincide with parks budget increases or State OOR launches. Accordingly, causal estimates should be interpreted as rigorous observational evidence under standard conditional-ignorability assumptions rather than randomized-trial proof.
3. **Short Post-Launch Window for State Offices of Outdoor Recreation:** Over half of the 24 active state OORs during 2012–2025 opened between 2019 and 2024 amid pandemic disruption. Because institutional coordination compounds over multi-year budget cycles, the positive `+3.37%` per-capita point estimate (`p = 0.171`) lacks sufficient mature post-launch data to settle definitively until additional post-2025 panel years accumulate.
4. **Modest Panel Sample Size Limits Fine-Grained Subgroup Inference:** With 50 states over 13 annual growth periods ($N \\times T = 650$), global domain shares and average treatment effects are well-identified, but high-dimensional subgroup estimates (such as `CausalForestDML` CATEs across modifier tertiles) carry wide uncertainty intervals.
5. **Federal Reporting Lags and Cultural Proxies:** Several authoritative federal series (Census Government Finances, BEA Regional Price Parities, and FHWA highway travel) publish on a 1-year lag, leaving 2025 contemporaneous cells missing (though prior-year lagged predictors remain 100% populated through 2025). Additionally, 2020 ACS demographics required linear interpolation, and CDC physical inactivity serves as an imperfect state-level proxy for active outdoor recreation culture.

### A7.3 Reproducibility & Quality Assurance

Every dataset, ingestion script, panel-alignment check, zero-leakage cross-validation test, exact TreeSHAP additivity verification, executive jargon audit, and PDF build runs deterministically under Python 3.12 (`SEED = 42`) and is continuously verified via an automated `pytest` suite (`tests/`).
"""

    md_path = report_dir / "technical_appendix.md"
    md_path.write_text(md_text, encoding="utf-8")

    # -----------------------------------------------------------------------
    # Write Technical Appendix XeLaTeX (Matching Plain-Language Rigor & Layout)
    # -----------------------------------------------------------------------
    tex_text = latex_preamble_fn("Peer-Review Technical Appendix", is_appendix=True) + rf"""
\begin{{document}}

\thispagestyle{{empty}}
\noindent\textcolor{{HunterGreen}}{{\rule{{1.2in}}{{4.8pt}}}}\\[-6.5pt]
\noindent\textcolor{{AggieBlue}}{{\rule{{\linewidth}}{{1.5pt}}}}\\[9pt]

{{\raggedright\sffamily\footnotesize\bfseries\color{{HunterGreen}} INSTITUTE OF OUTDOOR RECREATION AND TOURISM \quad\textbar\quad UTAH STATE UNIVERSITY \quad\textbar\quad TECHNICAL APPENDIX\par}}\vspace{{4pt}}
{{\raggedright\sffamily\bfseries\fontsize{{17}}{{21}}\selectfont\color{{AggieBlue}} Peer-Review Technical Appendix: Data Architecture, Analytical Methods, Validation, and Limitations\par}}\vspace{{5pt}}
{{\raggedright\sffamily\normalsize\color{{FooterGray}} Methodological Companion to \textit{{``What's Driving the Growth of the Outdoor Recreation Industry Across the U.S.?''}} (50 U.S.\ States, 2012--2025; Deterministic Seed = 42)\par}}\vspace{{8pt}}

\begin{{execbox}}[Reader's Guide \& Three-Tier Analytical Architecture]
To keep the Executive Policy Report crisp and accessible for legislators and executives, this Technical Appendix documents every data source, researcher decision, statistical benchmark, and limitation behind those findings. Each analytical method below is structured around \textbf{{why it was used}}, \textbf{{what question it addresses}}, and \textbf{{what the findings indicate}}:
\begin{{enumerate}}
\item \textbf{{Tier 1 --- Panel-Aware Predictive Modeling (Sections~3--4 \& Figure~1):}} Compares a linear benchmark (Elastic Net with state and year fixed effects) against four regularized decision-tree ensembles (Random Forest, XGBoost, LightGBM, CatBoost) under strict temporal and geographic holdouts.
\item \textbf{{Tier 2 --- Exact TreeSHAP Feature Attribution (Section~5):}} Decomposes predictive ensembles into exact additive domain shares, predictor rankings, threshold curves, and state-level growth anatomies powering Policy Report Figures~3--6.
\item \textbf{{Tier 3 --- Causal Policy Estimation \& Econometric Benchmarking (Section~6 \& Figure~2):}} Pairs Double/Debiased Machine Learning (DoubleML) with Two-Way Fixed Effects (TWFE) regressions to isolate policy and wildfire impacts backing Policy Report Figure~7 and Table~2.
\end{{enumerate}}
\end{{execbox}}

\tableofcontents
\vspace{{4pt}}
\noindent\textcolor{{RuleGray}}{{\rule{{\linewidth}}{{0.6pt}}}}

% -------------------------------------------------------------------------
% Section A1: Variable Registry
% -------------------------------------------------------------------------
\section{{Complete Variable Registry and Data Provenance}}

We constructed a balanced \textbf{{state-year panel}}---a dataset tracking the exact same 50 U.S.\ states every calendar year from 2012 through 2025 (700 state-year observations total, and 650 observations for annual growth models spanning 2013--2025). The District of Columbia and U.S.\ territories are excluded so every unit represents a sovereign U.S.\ state with comparable fiscal and public-land structures.

{{\sffamily\scriptsize
\begin{{longtable}}{{@{{}}L{{4.85cm}}L{{2.05cm}}L{{2.45cm}}C{{1.55cm}}L{{4.6cm}}@{{}}}}
\caption{{Complete Registry of All {var_count} Panel Variables, Measurement Units, Expected Directions, and Public Sources.}} \label{{tab:registry}} \\
\multicolumn{{5}}{{@{{}}L{{16.6cm}}@{{}}}}{{\footnotesize\rmfamily\color{{Ink}}\textbf{{How to read Table~\ref{{tab:registry}}:}} Each row lists one of the {var_count} canonical panel variables using its human-readable label, its analytical domain, its measurement unit, its expected directional sign from regional economics literature (Positive $+$, Negative $-$, or Ambiguous $\pm$), and its official federal or institutional data source.}} \\[4pt]
\toprule
\textbf{{Variable}} & \textbf{{Role / Domain}} & \textbf{{Unit}} & \textbf{{Expected}} & \textbf{{Primary Source}} \\
\midrule
\endfirsthead
\multicolumn{{5}}{{@{{}}l}}{{\scriptsize\color{{FooterGray}}Table~\ref{{tab:registry}} (continued)}} \\
\toprule
\textbf{{Variable}} & \textbf{{Role / Domain}} & \textbf{{Unit}} & \textbf{{Expected}} & \textbf{{Primary Source}} \\
\midrule
\endhead
\midrule
\multicolumn{{5}}{{r}}{{\scriptsize\color{{FooterGray}}Continued on next page}} \\
\endfoot
\bottomrule
\endlastfoot
{chr(10).join(reg_rows_tex)}
\end{{longtable}}
}}

% -------------------------------------------------------------------------
% Section A2: Data Pipeline & Missingness Audit
% -------------------------------------------------------------------------
\section{{Data Pipeline, Deflation, Missingness, and Leakage Safeguards}}

\subsection{{Inflation Adjustments and Avoiding Circularity}}
\begin{{enumerate}}
\item \textbf{{Activity-Specific Inflation Adjustment (Deflation):}} Raw dollar values from the BEA Outdoor Recreation Satellite Account (Nov.\ 6, 2026 release) blend genuine industry growth with general price inflation. We deflate nominal state value added for each recreation subsector into constant \textbf{{chained 2017 dollars}} using BEA's official national activity-specific \textbf{{chain-type price indexes}} (price trackers tailored to boating, RVing, lodging, and other recreation segments, indexed to $2017 = 100$). Worker compensation per job is deflated via the FRED Personal Consumption Expenditures Price Index (\texttt{{PCEPI}}), and all 50 state 2025 totals were cross-checked directly against BEA's published state release.
\item \textbf{{Eliminating Mechanical Endogeneity in State GDP Growth:}} Using total state GDP growth to explain outdoor recreation growth introduces \textbf{{mechanical endogeneity}}---an artificial built-in correlation arising because outdoor GDP is literally counted inside total state GDP. We eliminate this overlap by subtracting real outdoor value added from total real state GDP prior to computing annual \textbf{{Non-ORSA Real State GDP Growth}}.
\item \textbf{{Preventing Reverse Causality with 1-Year Lags:}} Slow-moving demographic, fiscal, housing, and public-spending predictors are lagged by one year ($t-1$) relative to current-year ($t$) outdoor recreation outcomes so policy investments and demographic shifts strictly precede the economic growth they predict.
\end{{enumerate}}

\subsection{{Series Harmonization, Outlier Guards, and Zero-Leakage Preprocessing}}
\begin{{itemize}}
\item \textbf{{2020 Census ACS Pandemic Gap:}} Because COVID-19 disrupted survey collection, the Census Bureau did not release standard 1-year ACS estimates for 2020. We linearly interpolated 2020 values within each state between 2019 and 2021 and preserved an audit flag marking every interpolated entry.
\item \textbf{{2013--2015 Broadband Harmonization:}} In 2016, the Census Bureau renumbered its broadband table (\texttt{{B28002}}), causing an artificial jump if left uncorrected (2013--2015 cell \texttt{{004E}} measured DSL alone rather than all broadband). We harmonized 2013--2015 via $(\text{{All Internet}} - \text{{Dial-Up Only}}) / \text{{Total Households}}$, verified continuous across 2013--2025 (all states strictly within 55\%--99\%).
\item \textbf{{Delaware Airport Winsorization:}} Delaware recorded zero commercial boardings in 2012 and 2016--2020 before jumping +2,525\% upon tiny-base reopening in 2023. We apply \textbf{{winsorization}}---capping extreme annual ratio outliers to $[-95\%, +200\%]$ (the next highest authentic state value is Maine's +119.4\% rebound in 2021)---so one small-base reopening cannot distort 50-state estimates.
\item \textbf{{Zero Data Leakage in Fold-Local Preprocessing:}} \textbf{{Data leakage}} occurs when information from held-out test states or future years informs preprocessing steps like averages or scaling, artificially inflating reported accuracy. All median imputation and standardization fit exclusively inside each cross-validation training fold, verified by automated unit tests.
\end{{itemize}}

{{\sffamily\scriptsize
\begin{{longtable}}{{@{{}}L{{4.6cm}}L{{1.85cm}}R{{0.95cm}}R{{1.65cm}}L{{2.15cm}}L{{4.2cm}}@{{}}}}
\caption{{Missingness Audit for All Base Panel Variables with Non-Zero Missing Observations (700 State-Years).}} \label{{tab:missingness}} \\
\multicolumn{{6}}{{@{{}}L{{16.6cm}}@{{}}}}{{\footnotesize\rmfamily\color{{Ink}}\textbf{{How to read Table~\ref{{tab:missingness}}:}} Out of 700 possible state-year observations (50 states $\times$ 14 years), this audit lists every base variable with any missing values, the count and share missing, the affected years, and the specific cause. Nearly all missingness reflects either the initial 2012 panel year (no prior year for growth rates) or standard 1-year federal publishing lags for 2025.}} \\[4pt]
\toprule
\textbf{{Variable}} & \textbf{{Domain}} & \textbf{{Valid}} & \textbf{{Missing (\%)}} & \textbf{{Years}} & \textbf{{Reason for Gap}} \\
\midrule
\endfirsthead
\multicolumn{{6}}{{@{{}}l}}{{\scriptsize\color{{FooterGray}}Table~\ref{{tab:missingness}} (continued)}} \\
\toprule
\textbf{{Variable}} & \textbf{{Domain}} & \textbf{{Valid}} & \textbf{{Missing (\%)}} & \textbf{{Years}} & \textbf{{Reason for Gap}} \\
\midrule
\endhead
\bottomrule
\endlastfoot
{chr(10).join(miss_rows_tex)}
\end{{longtable}}
}}

% -------------------------------------------------------------------------
% Section A3: Tier 1 Predictive Modeling & Panel-Aware CV
% -------------------------------------------------------------------------
\newpage
\section{{Tier 1: Panel-Aware Cross-Validation and Predictive Benchmarks}}

\subsection{{Panel-Aware Cross-Validation Design}}
\begin{{itemize}}
\item \textbf{{Why this method was used:}} Naive random train-test splits fail on state-year panels because models can peek at adjacent years of the same state or shared regional shocks, creating inflated accuracy. We enforce three strict \textbf{{panel-aware cross-validation (CV)}} protocols: \textbf{{Expanding-Window Temporal CV}} (training only on past years to forecast each unseen future year from 2020 through 2025, plus a post-pandemic 2022--2025 window), \textbf{{8-Region Spatial-Block CV}} (holding out entire BEA regions at once so neighboring states cannot leak regional shocks), and \textbf{{50-State Leave-One-State-Out (LOSO) CV}} (holding out all 13 years of one entire state at a time).
\item \textbf{{What question it addresses:}} \textit{{``How accurately can our models predict outdoor recreation growth and industry size for states, regions, and future years they have never seen during training?''}}
\item \textbf{{What the findings indicate:}} Models generalize cleanly across unseen states and regions (LOSO $R^2 = 0.831$; Spatial-Block $R^2 = 0.816$; typical prediction errors of 4.2 to 4.5 percentage points). Forecasting the unprecedented 2020 pandemic crash in real time is difficult for every model, yet in post-COVID forecasting (2022--2025) \textbf{{XGBoost achieves the lowest prediction error}} (RMSE 4.65 percentage points).
\end{{itemize}}

\subsection{{Regularized Linear Models vs.\ Decision-Tree Ensembles}}
\begin{{itemize}}
\item \textbf{{Why these methods were used:}} We benchmark a transparent linear panel model---\textbf{{Elastic Net with State and Year Fixed Effects}} (combining L1 variable selection and L2 coefficient shrinkage)---against four \textbf{{decision-tree ensembles}} (\textbf{{Random Forest}}, \textbf{{XGBoost}}, \textbf{{LightGBM}}, and \textbf{{CatBoost}}) capable of detecting sharp thresholds and multi-factor interactions that straight lines miss.
\item \textbf{{What question they address:}} \textit{{``Do nonlinear tipping points and cross-domain interactions meaningfully improve out-of-sample predictions beyond a disciplined linear model?''}}
\item \textbf{{What the findings indicate:}} Linear Elastic Net handles the extreme 2020 pandemic collapse better (RMSE 11.42 vs.\ 13.88--14.06 pp) because decision trees cannot extrapolate linearly outside their historical range. However, in post-COVID forecasting (2022--2025) and on structural industry size---\textbf{{Real ORSA Output per Capita}} (RMSE \$180--\$193 vs.\ \$305) and \textbf{{ORSA Share of State GDP}} ($R^2$ 0.89--0.93 vs.\ 0.72)---boosted trees decisively beat the linear baseline, proving that long-run specialization is strongly nonlinear.
\end{{itemize}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{{(fig_dir / 'fig_app01_ml_cv_benchmarks.pdf').as_posix()}}}
\caption{{Tier 1 panel-aware cross-validation RMSE benchmarks comparing XGBoost, LightGBM, CatBoost, Elastic Net FE, and Random Forest across headline holdout schemes (Panel A) and sensitivity/subsector Spatial-Block CV (Panel B).}}
\label{{fig:app_cv}}
\end{{figure}}

{{\sffamily\scriptsize
\begin{{longtable}}{{@{{}}L{{4.25cm}}L{{2.15cm}}R{{2.2cm}}R{{2.2cm}}R{{2.35cm}}R{{2.35cm}}@{{}}}}
\caption{{Complete Tier 1 Panel-Aware Cross-Validation Accuracy: RMSE ($R^2$) Across All 9 Target Outcomes.}} \label{{tab:cv_full}} \\
\multicolumn{{6}}{{@{{}}L{{16.6cm}}@{{}}}}{{\footnotesize\rmfamily\color{{Ink}}\textbf{{How to read Table~\ref{{tab:cv_full}}:}} Each cell reports \textbf{{Out-of-Sample RMSE}} (typical prediction error in the outcome's native units---lower is better) followed in parentheses by \textbf{{Out-of-Sample $R^2$}} (share of unseen variance explained---higher is better; negative values indicate forecasting through an unprecedented shock performed worse than predicting the historical average).}} \\[4pt]
\toprule
\textbf{{Target Outcome}} & \textbf{{Model Family}} & \textbf{{Temp.\ 20--25}} & \textbf{{Temp.\ 22--25}} & \textbf{{Spatial-Block}} & \textbf{{LOSO (50 St.)}} \\
\midrule
\endfirsthead
\multicolumn{{6}}{{@{{}}l}}{{\scriptsize\color{{FooterGray}}Table~\ref{{tab:cv_full}} (continued)}} \\
\toprule
\textbf{{Target Outcome}} & \textbf{{Model Family}} & \textbf{{Temp.\ 20--25}} & \textbf{{Temp.\ 22--25}} & \textbf{{Spatial-Block}} & \textbf{{LOSO (50 St.)}} \\
\midrule
\endhead
\bottomrule
\endlastfoot
{chr(10).join(cv_rows_tex)}
\end{{longtable}}
}}

% -------------------------------------------------------------------------
% Section A4: Hyperparameter Regularization
% -------------------------------------------------------------------------
\section{{Preventing Small-Sample Overfitting: Hyperparameter Regularization}}

\begin{{itemize}}
\item \textbf{{Why this method was used:}} On a modest 50-state panel ($N \times T \le 650$), unconstrained tree models easily memorize random state-year noise. We tune every ensemble using \textbf{{Optuna}} (a Bayesian hyperparameter optimizer running 25 trials per model under deterministic seed 42, scored strictly on inner 8-Region Spatial-Block CV RMSE) while enforcing tight \textbf{{regularization caps}}: every tree is capped at 2 to 4 branching levels ($\text{{max\_depth}} \le 4$) alongside strict leaf-size minimums and L1/L2 shrinkage penalties.
\item \textbf{{What question it addresses:}} \textit{{``How do we uncover authentic nonlinear tipping points and interactions without overfitting a 50-state panel?''}}
\item \textbf{{What the findings indicate:}} Strict regularization kept Spatial-Block and LOSO errors tightly aligned across every core model (RMSE 4.22--4.49 pp), confirming that selected ensembles capture repeatable cross-state patterns rather than memorizing state noise.
\end{{itemize}}

\begin{{table}}[htbp]
\centering
\sffamily\scriptsize
\caption{{Selected Best Regularized Tree Ensembles and Optuna-Tuned Complexity Guardrails.}}
\label{{tab:hyperparams}}
\begin{{minipage}}{{\linewidth}}\footnotesize\rmfamily\color{{Ink}}
\textbf{{How to read Table~\ref{{tab:hyperparams}}:}} For each major outcome, the table shows the top-performing tree ensemble, its maximum branching depth (how many variables may interact along one rule), the number of trees and learning step size, and the plain-English regularization guardrails preventing overfitting.
\end{{minipage}}
\vspace{{4pt}}
\begin{{tabular}}{{@{{}}L{{3.75cm}}L{{1.75cm}}C{{1.1cm}}L{{2.35cm}}L{{6.55cm}}@{{}}}}
\toprule
\textbf{{Target Outcome}} & \textbf{{Best Model}} & \textbf{{Depth}} & \textbf{{Trees (Rate)}} & \textbf{{Regularization \& Sampling Guards}} \\
\midrule
{chr(10).join(hp_rows_tex)}
\bottomrule
\end{{tabular}}
\end{{table}}

% -------------------------------------------------------------------------
% Section A5: Tier 2 TreeSHAP Attribution
% -------------------------------------------------------------------------
\section{{Tier 2: Exact TreeSHAP Attribution and Pairwise Interactions}}

\begin{{itemize}}
\item \textbf{{Why this method was used:}} Decision-tree ensembles capture curved relationships accurately but lack simple linear slope coefficients. \textbf{{TreeSHAP}} (\textit{{Shapley Additive Explanations}}---a game-theoretic accounting tool that splits each prediction into fair, additive factor contributions guaranteed to sum exactly to the model's forecast) eliminates black-box opacity. We verify exact additivity across every state-year observation (maximum discrepancy $< 10^{{-12}}$).
\item \textbf{{What question it addresses:}} \textit{{``Which broad factor groups and individual state indicators explain the largest share of out-of-sample variation in short-run growth versus long-run specialization, and which factors reinforce each other?''}}
\item \textbf{{What the findings indicate:}} Annual travel and tourism swings are \textbf{{79.7\% economic}}, whereas normal-year growth excluding COVID-19 blends macroeconomics (\textbf{{56.3\%}}) with environmental, social, and political forces (\textbf{{43.7\%}}). Core Conventional activities are majority non-economic (\textbf{{53.9\%}}), and long-run ORSA share of state GDP is \textbf{{71.2\% environmental and social}}. Pairwise synergies are led by \textbf{{Remote Work $\times$ Unemployment Change}} (0.150 pp) and \textbf{{Broadband Share $\times$ Unemployment Change}} (0.119 pp).
\end{{itemize}}

\begin{{table}}[htbp]
\centering
\sffamily\scriptsize
\caption{{Four-Domain TreeSHAP Attribution Share (\% of Total Mean $|\text{{SHAP}}|$) Across All Decomposed Outcomes.}}
\label{{tab:domain_shap}}
\begin{{minipage}}{{\linewidth}}\footnotesize\rmfamily\color{{Ink}}
\textbf{{How to read Table~\ref{{tab:domain_shap}}:}} Each row sums to 100\%, reporting what percentage of the selected model's total explanatory influence (mean $|\text{{TreeSHAP}}|$) originates from each theoretical domain.
\end{{minipage}}
\vspace{{4pt}}
\begin{{tabular}}{{@{{}}L{{4.8cm}}L{{2.1cm}}R{{1.9cm}}R{{2.2cm}}R{{1.8cm}}R{{1.8cm}}@{{}}}}
\toprule
\textbf{{Target Outcome}} & \textbf{{Ensemble}} & \textbf{{Economic}} & \textbf{{Environmental}} & \textbf{{Social}} & \textbf{{Political}} \\
\midrule
{chr(10).join(dom_rows_tex)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\sffamily\scriptsize
\caption{{Top 15 Ranked TreeSHAP Predictors: Typical-Year Growth (Excl.\ COVID) vs.\ ORSA Share of State GDP.}}
\label{{tab:top15_shap}}
\begin{{minipage}}{{\linewidth}}\footnotesize\rmfamily\color{{Ink}}
\textbf{{How to read Table~\ref{{tab:top15_shap}}:}} Factors are ranked 1--15 by share of total explanatory influence. Parentheses report the \textbf{{Spearman rank correlation ($\rho$)}} between each factor and its TreeSHAP effect (from $-1$ to $+1$), showing whether higher values generally lift ($+$) or lower ($-$) the outcome, or peak in intermediate ranges (near $0$).
\end{{minipage}}
\vspace{{4pt}}
\begin{{tabular}}{{@{{}}C{{0.55cm}}L{{4.95cm}}R{{2.15cm}}L{{4.95cm}}R{{2.15cm}}@{{}}}}
\toprule
\textbf{{Rk}} & \textbf{{Typical-Year Growth (Excl.\ COVID)}} & \textbf{{Share ($\rho$)}} & \textbf{{ORSA Share of State GDP (\%)}} & \textbf{{Share ($\rho$)}} \\
\midrule
{chr(10).join(top15_tex)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\sffamily\scriptsize
\caption{{Top 10 Pairwise TreeSHAP Interaction Strengths (Average Absolute Interaction Magnitude).}}
\label{{tab:shap_interactions}}
\begin{{minipage}}{{\linewidth}}\footnotesize\rmfamily\color{{Ink}}
\textbf{{How to read Table~\ref{{tab:shap_interactions}}:}} Each value reports the pair's average absolute joint interaction (in percentage points of annual growth on the left and percentage points of state GDP share on the right). Larger values indicate pairs that amplify or dampen one another beyond their separate main effects.
\end{{minipage}}
\vspace{{4pt}}
\begin{{tabular}}{{@{{}}C{{0.55cm}}L{{6.25cm}}R{{1.1cm}}L{{6.25cm}}R{{1.1cm}}@{{}}}}
\toprule
\textbf{{Rk}} & \textbf{{Typical-Year Growth Interaction Pair}} & \textbf{{Mag.}} & \textbf{{ORSA GDP Share Interaction Pair}} & \textbf{{Mag.}} \\
\midrule
{chr(10).join(inter_rows_tex)}
\bottomrule
\end{{tabular}}
\end{{table}}

% -------------------------------------------------------------------------
% Section A6: Tier 3 Causal Policy Estimation
% -------------------------------------------------------------------------
\section{{Tier 3: Causal Policy Estimation --- DoubleML vs.\ Two-Way Fixed Effects}}

Predictive attribution reveals \textit{{what tracks growth}}, not \textit{{what happens when states change policy}}. Because states that fund parks generously or launch outdoor offices already differ in scenery, wealth, and demographics, we pair two distinct causal frameworks and compare where they agree and diverge.

\subsection{{Double/Debiased Machine Learning (\texttt{{LinearDML}})}}
\begin{{itemize}}
\item \textbf{{Why this method was used:}} \textbf{{Double/Debiased Machine Learning (DoubleML)}} isolates policy effects through \textbf{{orthogonalization}}---using flexible ML nuisance models fitted via \textbf{{state-grouped 5-fold cross-fitting}} (always training nuisance models on separate groups of states) to strip shared nonlinear confounding out of \textit{{both}} the policy lever and the economic outcome before estimating the policy's isolated \textbf{{Average Treatment Effect (ATE)}}.
\item \textbf{{What question it addresses:}} \textit{{``After flexibly removing nonlinear confounding from income, population, public lands, climate, and macro trends, what is the isolated effect of parks funding, State OORs, wildfire burns, and smoke?''}}
\item \textbf{{What the findings indicate:}} In per-capita real output levels (\textit{{Log Real ORSA VA per Capita}}), an incremental +\$50/capita in prior-year parks spending lifts output by \textbf{{+3.86\%}} ($\text{{SE}} = 0.70\%, p < 0.001$), while +10 poor air quality days cuts output by \textbf{{$-$13.94\%}} ($\text{{SE}} = 2.01\%, p < 0.001$) and trims GDP share by \textbf{{$-$0.544 pp}} ($p < 0.001$). Active State OORs show a positive \textbf{{+3.37\%}} point estimate ($\text{{SE}} = 2.46\%, p = 0.171$) that has not yet reached 95\% precision because over half opened in 2019--2024.
\end{{itemize}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\linewidth]{{{(fig_dir / 'fig_app02_causal_dml_vs_twfe.pdf').as_posix()}}}
\caption{{Causal \texttt{{EconML LinearDML}} versus \texttt{{PanelOLS}} TWFE (Driscoll--Kraay 95\% confidence intervals) estimates across policy investments and wildfire/smoke shocks in per-capita real output levels (Panel A) and ex-COVID annual growth (Panel B).}}
\label{{fig:app_dml}}
\end{{figure}}

{{\sffamily\scriptsize
\begin{{longtable}}{{@{{}}L{{3.55cm}}L{{4.45cm}}L{{3.7cm}}L{{3.7cm}}@{{}}}}
\caption{{Complete Tier 3 Causal Comparison: \texttt{{LinearDML}} vs.\ \texttt{{PanelOLS}} TWFE (Driscoll--Kraay SE).}} \label{{tab:dml_vs_twfe}} \\
\multicolumn{{4}}{{@{{}}L{{16.5cm}}@{{}}}}{{\footnotesize\rmfamily\color{{Ink}}\textbf{{How to read Table~\ref{{tab:dml_vs_twfe}}:}} Each row compares our orthogonalized DoubleML ATE against a linear TWFE benchmark for the same outcome and policy or hazard lever. Cells display the point estimate followed in parentheses by its standard error and $p$-value ($^{{***}}p<0.001$, $^{{**}}p<0.01$, $^{{*}}p<0.05$). Multiply \textit{{Log Real ORSA VA per Capita}} estimates by 100 for approximate percentage effects.}} \\[4pt]
\toprule
\textbf{{Target Outcome}} & \textbf{{Policy or Hazard Lever}} & \textbf{{DoubleML ATE (SE, $p$)}} & \textbf{{TWFE Coef.\ (DK SE, $p$)}} \\
\midrule
\endfirsthead
\multicolumn{{4}}{{@{{}}l}}{{\scriptsize\color{{FooterGray}}Table~\ref{{tab:dml_vs_twfe}} (continued)}} \\
\toprule
\textbf{{Target Outcome}} & \textbf{{Policy or Hazard Lever}} & \textbf{{DoubleML ATE (SE, $p$)}} & \textbf{{TWFE Coef.\ (DK SE, $p$)}} \\
\midrule
\endhead
\bottomrule
\endlastfoot
{chr(10).join(comp_rows_tex)}
\end{{longtable}}
}}

\subsection{{Two-Way Fixed Effects (\texttt{{PanelOLS}}) Benchmark and Method Synthesis}}
\begin{{itemize}}
\item \textbf{{Why this method was used:}} \textbf{{Two-Way Fixed Effects (TWFE)}} absorbs every time-invariant trait of each state (geography, coastline, historic infrastructure) and every nationwide annual shock (recessions, COVID-19), identifying relationships solely from within-state changes over time. We report \textbf{{Driscoll--Kraay standard errors}}---uncertainty bounds valid even when economic or weather shocks spill across neighboring states and persist across consecutive years---cross-checked against \textbf{{state-clustered standard errors}}.
\item \textbf{{What question it addresses:}} \textit{{``Comparing each state strictly against its own historical baseline after removing national year shocks, which time-varying drivers move outdoor recreation output?''}}
\item \textbf{{Where Methods Agree and Diverge:}} Both DoubleML and TWFE \textbf{{agree}} that annual growth tracks labor tightening ($-2.05$ pp per $+1$ pp unemployment rise, $p < 0.001$) and non-ORSA GDP growth ($+0.35$ pp ex-COVID, $p = 0.033$), that high housing rents drag Conventional recreation ($-0.075$ pp/pt, $p = 0.023$), and that parks funding and new OORs do not cause instant 1-year growth spikes. They \textbf{{diverge}} informatively in two places: (1)~naive linear TWFE yields a spurious \textit{{positive}} annual growth slope for wildfire acres burned ($+0.20$ pp, $p < 0.001$) due to dry-summer confounding and federal suppression outlays, which nonlinear DoubleML removes (GDP share $-0.059$ pp, $p = 0.005$); and (2)~TWFE state fixed effects absorb slow-moving capital differences in parks spending and chronic smoke that DoubleML captures cleanly in per-capita output levels.
\end{{itemize}}

{{\sffamily\fontsize{{7.2}}{{8.8}}\selectfont
\begin{{longtable}}{{@{{}}L{{4.65cm}}R{{1.8cm}}R{{1.8cm}}R{{1.8cm}}R{{1.8cm}}R{{1.8cm}}R{{1.8cm}}@{{}}}}
\caption{{Complete Two-Way Fixed Effects (\texttt{{PanelOLS}}) Estimates Across Six Specifications (State + Year FE, Driscoll--Kraay SE).}} \label{{tab:twfe_full}} \\
\multicolumn{{7}}{{@{{}}L{{16.6cm}}@{{}}}}{{\footnotesize\rmfamily\color{{Ink}}\textbf{{How to read Table~\ref{{tab:twfe_full}}:}} Each column shows a separate TWFE regression absorbing both State and Year Fixed Effects, reporting slope coefficients and Driscoll--Kraay standard errors in parentheses ($^{{***}}p<0.001$, $^{{**}}p<0.01$, $^{{*}}p<0.05$). The first four columns measure percentage-point changes in annual growth; \textit{{GDP Share}} measures percentage points of state GDP; \textit{{Log VA/Cap}} measures approximate proportional changes (multiply by 100 for \%).}} \\[4pt]
\toprule
\textbf{{Predictor}} & \textbf{{All-Year}} & \textbf{{Excl.\ COVID}} & \textbf{{Conv.}} & \textbf{{Supp.}} & \textbf{{GDP Share}} & \textbf{{Log VA/Cap}} \\
\midrule
\endfirsthead
\multicolumn{{7}}{{@{{}}l}}{{\scriptsize\color{{FooterGray}}Table~\ref{{tab:twfe_full}} (continued)}} \\
\toprule
\textbf{{Predictor}} & \textbf{{All-Year}} & \textbf{{Excl.\ COVID}} & \textbf{{Conv.}} & \textbf{{Supp.}} & \textbf{{GDP Share}} & \textbf{{Log VA/Cap}} \\
\midrule
\endhead
\midrule
\textbf{{Observations ($N$)}} & {" & ".join(n_cells)} \\
\textbf{{Inclusive $R^2$}} & {" & ".join(r2_cells)} \\
\textbf{{Model $F$-Statistic}} & {" & ".join(f_cells)} \\
\bottomrule
\endlastfoot
{chr(10).join(twfe_rows_tex)}
\end{{longtable}}
}}

\subsection{{Exploratory Subgroup Heterogeneity (\texttt{{CausalForestDML}})}}
\begin{{itemize}}
\item \textbf{{Why this method was used:}} \textbf{{Causal Forests (\texttt{{CausalForestDML}})}} extend DoubleML to estimate \textbf{{Conditional Average Treatment Effects (CATEs)}}---testing whether policy or hazard effects differ across subgroups such as high-public-land or high-remote-work states.
\item \textbf{{What question it addresses:}} \textit{{``Do short-run annual growth impacts from State OORs, parks funding, wildfires, or smoke vary systematically across state types?''}}
\item \textbf{{What the findings indicate:}} While point estimates suggest plausible gradients (such as steeper smoke losses in higher-remote-work and higher-income states), every 95\% confidence interval crosses zero. With 650 state-year observations, subgroup CATEs on single-year growth serve strictly as exploratory diagnostics rather than definitive subgroup forecasts.
\end{{itemize}}

{{\sffamily\scriptsize
\begin{{longtable}}{{@{{}}L{{4.25cm}}L{{3.15cm}}R{{2.7cm}}R{{2.7cm}}R{{2.7cm}}@{{}}}}
\caption{{\texttt{{CausalForestDML}} Conditional Average Treatment Effects (Mean CATE [95\% CI]) on Annual Real ORSA Growth.}} \label{{tab:cate}} \\
\multicolumn{{5}}{{@{{}}L{{16.6cm}}@{{}}}}{{\footnotesize\rmfamily\color{{Ink}}\textbf{{How to read Table~\ref{{tab:cate}}:}} States are split into Low (bottom third, T1), Middle (T2), and High (top third, T3) groups along each modifier. Cells show estimated mean annual growth effects (in percentage points) with 95\% confidence intervals in brackets; intervals crossing zero indicate no statistically distinguishable subgroup difference.}} \\[4pt]
\toprule
\textbf{{Policy or Hazard Lever}} & \textbf{{Structural Modifier}} & \textbf{{Low (T1)}} & \textbf{{Middle (T2)}} & \textbf{{High (T3)}} \\
\midrule
\endfirsthead
\multicolumn{{5}}{{@{{}}l}}{{\scriptsize\color{{FooterGray}}Table~\ref{{tab:cate}} (continued)}} \\
\toprule
\textbf{{Policy or Hazard Lever}} & \textbf{{Structural Modifier}} & \textbf{{Low (T1)}} & \textbf{{Middle (T2)}} & \textbf{{High (T3)}} \\
\midrule
\endhead
\bottomrule
\endlastfoot
{chr(10).join(cate_rows_tex)}
\end{{longtable}}
}}

% -------------------------------------------------------------------------
% Section A7: Sensitivity Checks, Honest Limitations & Reproducibility
% -------------------------------------------------------------------------
\section{{Sensitivity Checks, Honest Limitations, and Reproducibility}}

\subsection{{Sensitivity and Robustness Checks}}
\begin{{enumerate}}
\item \textbf{{Excluding the 2020--2021 COVID-19 Shock:}} Tested because pandemic travel bans caused extreme swings ($-56\%$ to $+50\%$) that could mask routine growth drivers. Removing 2020--2021 improves 50-state LOSO accuracy (RMSE 4.22 to 3.12--3.39 pp) and lifts non-economic TreeSHAP share from 30.3\% to 43.7\%, reinforcing our conclusion that normal-year growth rests heavily on demographic, climatic, and institutional fundamentals.
\item \textbf{{Conventional vs.\ Supporting Subsector Split:}} Tested because gear/core recreation and travel hospitality face different demand cycles. Supporting activities exhibit 4$\times$ greater volatility (SD 18.40\% vs.\ 4.58\%) and 79.7\% economic attribution versus 46.1\% for Conventional activities, confirming that state policy playbooks must distinguish tourism-led from core-recreation-led states.
\item \textbf{{Contemporaneous vs.\ 1-Year Lagged State OOR Timing:}} Tested to verify whether newly founded outdoor offices exhibit an immediate 1-year ramp-up delay. Active and 1-year-lagged OOR estimates match closely across all specifications (e.g., $+3.4\%$ vs.\ $+3.2\%$ on per-capita real output).
\item \textbf{{Output Levels vs.\ Annual First-Differences:}} Tested because capital assets (parks, trails) and chronic smoke reshape multi-year capacity rather than 1-year noise. Parks funding ($+3.86\%, p < 0.001$) and poor air quality ($-13.94\%, p < 0.001$) emerge strongly in per-capita output levels while remaining noisy in 1-year percentage changes.
\end{{enumerate}}

\subsection{{Honest Methodological Limitations}}
Peer-review transparency requires stating candidly what this analysis \textit{{cannot}} prove:
\begin{{enumerate}}
\item \textbf{{State-Level Aggregation Masks Local Gateway-Community Pressures:}} BEA ORSA accounts are measured statewide. Averaging high-pressure gateway counties (such as Summit County, UT or Gallatin County, MT) with non-gateway metros dilutes localized housing shortages, trail crowding, and county-level fire closures---meaning on-the-ground pressures in gateway communities are likely even stronger than statewide figures show.
\item \textbf{{Observational Policy Adoption Is Not a Randomized Experiment:}} Although DoubleML removes 30+ nonlinear observed confounders and TWFE absorbs time-invariant state traits, unmeasured political momentum or private-sector marketing waves could still coincide with parks appropriations or OOR launches. Policy estimates represent rigorous observational evidence under standard conditional-ignorability assumptions rather than randomized-trial proof.
\item \textbf{{Short Post-Establishment Window for Recent State OORs:}} More than half of the 24 active state OORs during 2012--2025 launched between 2019 and 2024 amidst pandemic turbulence, limiting statistical power to verify long-run institutional maturation ($+3.37\%, p = 0.171$) until additional post-2025 panel years accumulate.
\item \textbf{{Modest Panel Sample Size Limits Subgroup Precision:}} With 50 states over 13 annual growth periods ($N \times T = 650$), global attribution and average effects are well-identified, whereas fine-grained subgroup estimates (\texttt{{CausalForestDML}} CATEs) carry wide uncertainty intervals.
\item \textbf{{Federal Reporting Lags and Lifestyle Proxies:}} Census Government Finances, BEA Regional Price Parities, and FHWA highway travel publish on a 1-year lag (leaving 2025 contemporaneous cells missing, though prior-year lagged predictors remain 100\% populated); 2020 ACS values required linear interpolation; and CDC physical inactivity serves as an imperfect proxy for active outdoor recreation culture.
\end{{enumerate}}

\subsection{{Reproducibility and Automated Verification}}
All data ingestion pipelines, panel balance checks, zero-leakage cross-validation guards, exact TreeSHAP additivity checks, executive jargon audits, figure exports, and PDF builds execute deterministically under Python~3.12 (\texttt{{SEED = 42}}) and are verified end-to-end by an automated \texttt{{pytest}} verification suite.

\end{{document}}
"""

    tex_path = report_dir / "technical_appendix.tex"
    tex_path.write_text(tex_text, encoding="utf-8")
    return md_path, tex_path
