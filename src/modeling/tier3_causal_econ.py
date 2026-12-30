"""Tier 3: Causal Machine Learning (DoubleML) & Two-Way Fixed Effects (TWFE) Benchmarks.

Implements two complementary causal/econometric identification pillars:
1. Double / Debiased Machine Learning (EconML `LinearDML` & `CausalForestDML`):
   - State-grouped 5-fold cross-fitting (`GroupKFold` by `state_fips`) to preserve
     within-state serial correlation during orthogonalization.
   - Flexibly partials out State FE + Year FE + high-dimensional panel confounders (W)
     using strictly regularized tree ensembles (`max_depth <= 4`).
   - Estimates Average Treatment Effects (ATE, 95% CI, p-value) and Conditional Average
     Treatment Effects (CATE heterogeneity across Public Land Share, Remote Work, Net
     Migration, and Real Per-Capita Income) for four policy-actionable levers:
       * State Office of Outdoor Recreation (`has_state_oor` & `has_state_oor_lag1`)
       * Lagged Real Per-Capita Parks & Rec Expenditures (`parks_rec_exp_real_pc_lag1`)
       * Wildfire Acres Burned Shock (`log1p_wildfire_acres_burned_per_1000sqmi`)
       * Wildfire Smoke / Poor Air Quality Days (`poor_air_quality_days`)
2. Two-Way Fixed Effects Panel Regression (`linearmodels.panel.PanelOLS`):
   - Entity (State) + Time (Year) Fixed Effects with both Driscoll–Kraay standard errors
     (`cov_type='kernel'`, Bartlett) and State-Clustered standard errors (`cluster_entity=True`).
   - Produces peer-review-ready TWFE vs. DML comparison tables across all primary outcomes,
     Conventional vs. Supporting decomposition, and non-COVID sensitivity (`excl. 2020–2021`).
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML, LinearDML
from linearmodels.panel import PanelOLS
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold

from src.config import PATHS, SEED, set_global_seed
from src.modeling.panel_cv import MODEL_FEATURES, prepare_modeling_frame
from src.processing.build_panel import PanelFoldPreprocessor

logger = logging.getLogger(__name__)

# Policy-actionable treatment specifications:
# (treatment_col, label, is_discrete, policy_scale_step, scale_unit, excluded_collinear_cols)
DML_TREATMENTS: tuple[tuple[str, str, bool, float, str, tuple[str, ...]], ...] = (
    (
        "has_state_oor",
        "State Office of Outdoor Recreation (Active)",
        True,
        1.0,
        "0 -> 1",
        ("has_state_oor", "has_state_oor_lag1", "oor_years_since_est"),
    ),
    (
        "has_state_oor_lag1",
        "State Office of Outdoor Recreation (Lagged 1 Yr)",
        True,
        1.0,
        "0 -> 1 (t-1)",
        ("has_state_oor", "has_state_oor_lag1", "oor_years_since_est"),
    ),
    (
        "parks_rec_exp_real_pc_lag1",
        "Parks & Rec Spending (t-1, +$50/capita)",
        False,
        50.0,
        "+$50 real/cap",
        ("parks_rec_exp_real_pc_lag1", "parks_rec_exp_real_pc", "log1p_parks_rec_exp_real_pc"),
    ),
    (
        "log1p_wildfire_acres_burned_per_1000sqmi",
        "Wildfire Acres Burned (+1 log unit /1k sq mi)",
        False,
        1.0,
        "+1 log unit",
        (
            "log1p_wildfire_acres_burned_per_1000sqmi",
            "wildfire_acres_burned_per_1000sqmi",
            "wildfire_acres_burned_per_1000sqmi_lag1",
        ),
    ),
    (
        "poor_air_quality_days",
        "Poor Air Quality / Smoke Days (+10 days AQI>100)",
        False,
        10.0,
        "+10 days/yr",
        ("poor_air_quality_days", "poor_air_quality_days_lag1", "log1p_poor_air_quality_days", "pm25_annual_mean"),
    ),
)

DML_OUTCOMES: tuple[tuple[str, str, bool], ...] = (
    ("orsa_real_va_yoy_pct", "orsa_real_va_yoy_pct", False),
    ("orsa_real_va_yoy_pct_nocovid", "orsa_real_va_yoy_pct", True),
    ("orsa_gdp_share_chg_pp", "orsa_gdp_share_chg_pp", False),
    ("orsa_gdp_share_pct", "orsa_gdp_share_pct", False),
    ("log_orsa_real_va_pc", "log_orsa_real_va_pc", False),
    ("orsa_emp_yoy_pct", "orsa_emp_yoy_pct", False),
    ("orsa_conv_real_va_yoy_pct", "orsa_conv_real_va_yoy_pct", False),
    ("orsa_supp_real_va_yoy_pct", "orsa_supp_real_va_yoy_pct", False),
)

EFFECT_MODIFIERS: list[str] = [
    "public_land_share_pct",
    "wfh_share_pct_lag1",
    "net_domestic_migration_rate_lag1",
    "real_pc_personal_income_lag1",
]

# Parsimonious non-collinear time-varying TWFE regressors spanning all 4 domains
# (Time-invariant natural endowments are absorbed by State FE; we also include a time-varying
# OOR x Public Land interaction in the extended TWFE model.)
TWFE_REGRESSORS: list[str] = [
    "has_state_oor",
    "parks_rec_exp_real_pc_lag1",
    "natural_res_exp_real_pc_lag1",
    "lwcf_apportionment_real_pc_lag1",
    "state_local_tax_burden_pct_lag1",
    "net_domestic_migration_rate_lag1",
    "wfh_share_pct_lag1",
    "pct_bachelors_plus_lag1",
    "physical_inactivity_pct_lag1",
    "real_pc_personal_income_lag1",
    "non_orsa_real_gdp_yoy_pct",
    "unemployment_rate_pct_chg_pp",
    "fhfa_hpi_yoy_pct_lag1",
    "rpp_housing_lag1",
    "faa_enplanements_pc_yoy_pct",
    "broadband_adoption_pct_lag1",
    "temp_anomaly_f",
    "winter_temp_anomaly_f",
    "precip_anomaly_pct",
    "usdm_severe_drought_pct",
    "log1p_wildfire_acres_burned_per_1000sqmi",
    "poor_air_quality_days",
]


def _build_confounder_matrix_with_fe(df: pd.DataFrame, conf_cols: list[str]) -> np.ndarray:
    """Build standardized confounder matrix W including State FE + Year FE indicators."""
    prep = PanelFoldPreprocessor(feature_cols=conf_cols, add_missing_indicators=False, scale=True)
    w_num = prep.fit_transform(df)

    st_dummies = pd.get_dummies(df["state_fips"], prefix="st", drop_first=True, dtype=float)
    yr_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)
    w_full = pd.concat([w_num.reset_index(drop=True), st_dummies.reset_index(drop=True), yr_dummies.reset_index(drop=True)], axis=1)
    return w_full.to_numpy(dtype=float)


def _fit_linear_dml_single(
    df: pd.DataFrame,
    outcome_col: str,
    treatment_col: str,
    is_discrete: bool,
    scale_step: float,
    excluded_cols: tuple[str, ...],
) -> dict[str, float]:
    """Estimate ATE, SE, 95% CI, and p-value via EconML LinearDML with state-grouped cross-fitting."""
    work = df.dropna(subset=[outcome_col, treatment_col]).reset_index(drop=True)
    conf_cols = [c for c in MODEL_FEATURES if c not in excluded_cols]

    y = work[outcome_col].to_numpy(dtype=float)
    t_raw = work[treatment_col].to_numpy(dtype=float)
    t = t_raw.astype(int) if is_discrete else (t_raw / scale_step)
    w = _build_confounder_matrix_with_fe(work, conf_cols)

    gkf = GroupKFold(n_splits=5)
    cv_splits = list(gkf.split(w, y, groups=work["state_fips"].to_numpy()))

    model_y = RandomForestRegressor(
        n_estimators=200, max_depth=4, min_samples_leaf=8, random_state=SEED, n_jobs=-1
    )
    if is_discrete:
        model_t: Any = RandomForestClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=8, random_state=SEED, n_jobs=-1
        )
    else:
        model_t = RandomForestRegressor(
            n_estimators=200, max_depth=4, min_samples_leaf=8, random_state=SEED, n_jobs=-1
        )

    dml = LinearDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=is_discrete,
        cv=cv_splits,
        mc_iters=3,
        random_state=SEED,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dml.fit(Y=y, T=t, X=None, W=w)
        inf = dml.ate_inference()

    ate = float(np.asarray(inf.mean_point).reshape(-1)[0])
    se = float(np.asarray(inf.stderr_mean).reshape(-1)[0])
    ci_low, ci_high = inf.conf_int_mean(alpha=0.05)
    ci_l = float(np.asarray(ci_low).reshape(-1)[0])
    ci_h = float(np.asarray(ci_high).reshape(-1)[0])
    pval = float(np.asarray(inf.pvalue()).reshape(-1)[0])
    return {
        "n_obs": int(len(work)),
        "dml_ate": ate,
        "dml_se": se,
        "dml_ci_low": ci_l,
        "dml_ci_high": ci_h,
        "dml_pvalue": pval,
    }


def _fit_causal_forest_cates(
    df: pd.DataFrame,
    outcome_col: str,
    treatment_col: str,
    treatment_label: str,
    is_discrete: bool,
    scale_step: float,
    excluded_cols: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate heterogeneous CATEs via EconML CausalForestDML across the 4 effect modifiers."""
    work = df.dropna(subset=[outcome_col, treatment_col]).reset_index(drop=True)
    conf_cols = [c for c in MODEL_FEATURES if c not in excluded_cols and c not in EFFECT_MODIFIERS]

    y = work[outcome_col].to_numpy(dtype=float)
    t_raw = work[treatment_col].to_numpy(dtype=float)
    t = t_raw.astype(int) if is_discrete else (t_raw / scale_step)

    prep_x = PanelFoldPreprocessor(feature_cols=EFFECT_MODIFIERS, add_missing_indicators=False, scale=False)
    x_mod_df = prep_x.fit_transform(work)
    x_mod = x_mod_df.to_numpy(dtype=float)
    w = _build_confounder_matrix_with_fe(work, conf_cols)

    gkf = GroupKFold(n_splits=5)
    cv_splits = list(gkf.split(w, y, groups=work["state_fips"].to_numpy()))

    model_y = RandomForestRegressor(
        n_estimators=200, max_depth=4, min_samples_leaf=8, random_state=SEED, n_jobs=-1
    )
    model_t: Any = (
        RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=8, random_state=SEED, n_jobs=-1)
        if is_discrete
        else RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=8, random_state=SEED, n_jobs=-1)
    )

    cf = CausalForestDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=is_discrete,
        n_estimators=400,
        max_depth=4,
        min_samples_leaf=15,
        cv=cv_splits,
        random_state=SEED,
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cf.fit(Y=y, T=t, X=x_mod, W=w)
        cates = np.asarray(cf.effect(x_mod)).reshape(-1)
        ci_low, ci_high = cf.effect_interval(x_mod, alpha=0.05)
        ci_l = np.asarray(ci_low).reshape(-1)
        ci_h = np.asarray(ci_high).reshape(-1)

    obs_cates = work[["state_fips", "state_abbr", "state_name", "bea_region", "year"]].copy()
    for mod in EFFECT_MODIFIERS:
        obs_cates[mod] = x_mod_df[mod].to_numpy()
    obs_cates["treatment"] = treatment_col
    obs_cates["treatment_label"] = treatment_label
    obs_cates["outcome"] = outcome_col
    obs_cates["cate"] = cates
    obs_cates["cate_ci_low"] = ci_l
    obs_cates["cate_ci_high"] = ci_h

    # Aggregate state-level average CATE and modifier-tertile heterogeneity profiles
    state_cates = (
        obs_cates.groupby(["state_fips", "state_abbr", "state_name", "bea_region", "treatment", "treatment_label", "outcome"], as_index=False)
        .agg(
            cate_mean=("cate", "mean"),
            cate_ci_low=("cate_ci_low", "mean"),
            cate_ci_high=("cate_ci_high", "mean"),
            public_land_share_pct=("public_land_share_pct", "mean"),
            wfh_share_pct_lag1=("wfh_share_pct_lag1", "mean"),
        )
    )

    het_rows: list[dict[str, Any]] = []
    for mod in EFFECT_MODIFIERS:
        tertiles = pd.qcut(obs_cates[mod], q=3, labels=["Low (T1)", "Medium (T2)", "High (T3)"], duplicates="drop")
        for grp_lbl, sub in obs_cates.groupby(tertiles, observed=True):
            het_rows.append(
                {
                    "treatment": treatment_col,
                    "treatment_label": treatment_label,
                    "outcome": outcome_col,
                    "modifier": mod,
                    "modifier_group": str(grp_lbl),
                    "modifier_mean": float(sub[mod].mean()),
                    "cate_mean": float(sub["cate"].mean()),
                    "cate_std": float(sub["cate"].std()),
                    "cate_ci_low": float(sub["cate_ci_low"].mean()),
                    "cate_ci_high": float(sub["cate_ci_high"].mean()),
                    "n_obs": int(len(sub)),
                }
            )
    return state_cates, pd.DataFrame(het_rows)


def _fit_twfe_suite(panel_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Two-Way Fixed Effects (State + Year FE) PanelOLS with Driscoll–Kraay and state-clustered SEs."""
    twfe_outcomes: list[tuple[str, str, bool]] = [
        ("orsa_real_va_yoy_pct", "orsa_real_va_yoy_pct", False),
        ("orsa_real_va_yoy_pct_nocovid", "orsa_real_va_yoy_pct", True),
        ("orsa_gdp_share_chg_pp", "orsa_gdp_share_chg_pp", False),
        ("orsa_gdp_share_pct", "orsa_gdp_share_pct", False),
        ("log_orsa_real_va_pc", "log_orsa_real_va_pc", False),
        ("orsa_emp_yoy_pct", "orsa_emp_yoy_pct", False),
        ("orsa_real_comp_per_worker_yoy_pct", "orsa_real_comp_per_worker_yoy_pct", False),
        ("orsa_conv_real_va_yoy_pct", "orsa_conv_real_va_yoy_pct", False),
        ("orsa_supp_real_va_yoy_pct", "orsa_supp_real_va_yoy_pct", False),
    ]

    # Scale policy regressors cleanly to match DML comparison units where applicable
    scale_map = {
        "parks_rec_exp_real_pc_lag1": 50.0,  # per +$50/capita
        "natural_res_exp_real_pc_lag1": 50.0,
        "real_pc_personal_income_lag1": 10_000.0,  # per +$10k/capita
        "poor_air_quality_days": 10.0,  # per +10 poor AQI days
    }

    coef_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []

    for spec_key, outcome_col, excl_covid in twfe_outcomes:
        df_t = prepare_modeling_frame(panel_df, outcome_col, exclude_covid=excl_covid, min_year=2013)
        # Impute tiny (<1.5%) interior gaps (e.g., BRFSS 8 rows) with sample median strictly for panel completeness
        work = df_t[["state_fips", "year", outcome_col] + TWFE_REGRESSORS + ["public_land_share_pct"]].copy()
        for col in TWFE_REGRESSORS:
            if work[col].isna().any():
                work[col] = work[col].fillna(work[col].median())
            if col in scale_map:
                work[col] = work[col] / scale_map[col]

        # Add time-varying policy x natural-capital interaction (State OOR x Public Land Share centered at 25%)
        work["oor_x_public_land_10pp"] = work["has_state_oor"] * ((work["public_land_share_pct"] - 25.0) / 10.0)
        reg_cols = TWFE_REGRESSORS + ["oor_x_public_land_10pp"]

        work = work.set_index(["state_fips", "year"])
        mod = PanelOLS(
            dependent=work[outcome_col],
            exog=work[reg_cols],
            entity_effects=True,
            time_effects=True,
            drop_absorbed=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_dk = mod.fit(cov_type="kernel", kernel="bartlett")
            res_cl = mod.fit(cov_type="clustered", cluster_entity=True)

        fit_rows.append(
            {
                "spec_key": spec_key,
                "outcome": outcome_col,
                "exclude_covid": excl_covid,
                "n_obs": int(res_dk.nobs),
                "n_entities": int(res_dk.entity_info.total),
                "r2_within": float(res_dk.rsquared_within),
                "r2_inclusive": float(res_dk.rsquared_inclusive),
                "f_stat": float(res_dk.f_statistic.stat),
                "f_pval": float(res_dk.f_statistic.pval),
            }
        )

        for var in res_dk.params.index:
            coef_rows.append(
                {
                    "spec_key": spec_key,
                    "outcome": outcome_col,
                    "exclude_covid": excl_covid,
                    "variable": var,
                    "scale_divisor": scale_map.get(var, 1.0),
                    "coef": float(res_dk.params[var]),
                    "se_driscoll_kraay": float(res_dk.std_errors[var]),
                    "pval_driscoll_kraay": float(res_dk.pvalues[var]),
                    "se_state_clustered": float(res_cl.std_errors[var]),
                    "pval_state_clustered": float(res_cl.pvalues[var]),
                }
            )

    return pd.DataFrame(coef_rows), pd.DataFrame(fit_rows)


def run_tier3_causal_and_twfe(panel_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Run complete Tier 3 DoubleML (LinearDML + CausalForestDML) and TWFE panel benchmark suite."""
    set_global_seed(SEED)
    if panel_df is None:
        panel_df = pd.read_parquet(PATHS.data_processed / "panel.parquet")

    out_dir = PATHS.outputs / "modeling"
    out_dir.mkdir(parents=True, exist_ok=True)
    PATHS.outputs_tables.mkdir(parents=True, exist_ok=True)

    # 1. LinearDML ATE across policy treatments & outcomes
    dml_rows: list[dict[str, Any]] = []
    for spec_key, outcome_col, excl_covid in DML_OUTCOMES:
        df_t = prepare_modeling_frame(panel_df, outcome_col, exclude_covid=excl_covid, min_year=2013)
        for tr_col, tr_label, is_disc, scale_step, unit_lbl, excl_cols in DML_TREATMENTS:
            logger.info("LinearDML: outcome=%s | treatment=%s", spec_key, tr_col)
            est = _fit_linear_dml_single(df_t, outcome_col, tr_col, is_disc, scale_step, excl_cols)
            dml_rows.append(
                {
                    "spec_key": spec_key,
                    "outcome": outcome_col,
                    "exclude_covid": excl_covid,
                    "treatment": tr_col,
                    "treatment_label": tr_label,
                    "treatment_type": "discrete" if is_disc else "continuous",
                    "policy_unit": unit_lbl,
                    **est,
                }
            )
    dml_ate_df = pd.DataFrame(dml_rows)
    dml_ate_df.to_csv(PATHS.outputs_tables / "dml_ate_results.csv", index=False)

    # 2. CausalForestDML Heterogeneous Treatment Effects (CATE) on headline growth
    df_headline = prepare_modeling_frame(panel_df, "orsa_real_va_yoy_pct", exclude_covid=False, min_year=2013)
    state_cate_parts: list[pd.DataFrame] = []
    het_parts: list[pd.DataFrame] = []
    for tr_col, tr_label, is_disc, scale_step, _, excl_cols in DML_TREATMENTS:
        if tr_col == "has_state_oor_lag1":
            continue  # Run CausalForestDML on the 4 core distinct policy/shock levers
        logger.info("CausalForestDML CATE: outcome=orsa_real_va_yoy_pct | treatment=%s", tr_col)
        st_c, het_c = _fit_causal_forest_cates(
            df_headline, "orsa_real_va_yoy_pct", tr_col, tr_label, is_disc, scale_step, excl_cols
        )
        state_cate_parts.append(st_c)
        het_parts.append(het_c)

    state_cates_df = pd.concat(state_cate_parts, ignore_index=True)
    het_df = pd.concat(het_parts, ignore_index=True)
    state_cates_df.to_csv(out_dir / "dml_state_cates.csv", index=False)
    het_df.to_csv(PATHS.outputs_tables / "dml_cate_heterogeneity.csv", index=False)

    # 3. TWFE PanelOLS benchmarks (Driscoll–Kraay & State-Clustered SEs)
    twfe_coef_df, twfe_fit_df = _fit_twfe_suite(panel_df)
    twfe_coef_df.to_csv(PATHS.outputs_tables / "twfe_regression_results.csv", index=False)
    twfe_fit_df.to_csv(PATHS.outputs_tables / "twfe_model_fit.csv", index=False)

    # 4. Side-by-side TWFE vs. LinearDML comparison table for peer review
    comp_rows: list[dict[str, Any]] = []
    for _, dr in dml_ate_df.iterrows():
        tw_match = twfe_coef_df[
            (twfe_coef_df["spec_key"] == dr["spec_key"]) & (twfe_coef_df["variable"] == dr["treatment"])
        ]
        tw_coef = float(tw_match["coef"].iloc[0]) if not tw_match.empty else np.nan
        tw_se_dk = float(tw_match["se_driscoll_kraay"].iloc[0]) if not tw_match.empty else np.nan
        tw_p_dk = float(tw_match["pval_driscoll_kraay"].iloc[0]) if not tw_match.empty else np.nan
        tw_se_cl = float(tw_match["se_state_clustered"].iloc[0]) if not tw_match.empty else np.nan
        tw_p_cl = float(tw_match["pval_state_clustered"].iloc[0]) if not tw_match.empty else np.nan
        comp_rows.append(
            {
                "spec_key": dr["spec_key"],
                "treatment": dr["treatment"],
                "treatment_label": dr["treatment_label"],
                "policy_unit": dr["policy_unit"],
                "dml_ate": dr["dml_ate"],
                "dml_se": dr["dml_se"],
                "dml_pval": dr["dml_pvalue"],
                "twfe_coef": tw_coef,
                "twfe_se_dk": tw_se_dk,
                "twfe_pval_dk": tw_p_dk,
                "twfe_se_clustered": tw_se_cl,
                "twfe_pval_clustered": tw_p_cl,
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(PATHS.outputs_tables / "twfe_vs_dml_comparison.csv", index=False)

    # Export clean Markdown & LaTeX comparison table for headline, level/share, and structural targets
    sub_md = comp_df[
        comp_df["spec_key"].isin(
            [
                "orsa_real_va_yoy_pct",
                "orsa_real_va_yoy_pct_nocovid",
                "log_orsa_real_va_pc",
                "orsa_gdp_share_pct",
                "orsa_conv_real_va_yoy_pct",
                "orsa_supp_real_va_yoy_pct",
            ]
        )
    ]
    md_lines = [
        "# Tier 3 Causal & Econometric Comparison: DoubleML vs. TWFE PanelOLS",
        "",
        "| Outcome Spec | Policy / Shock Lever | Unit | LinearDML ATE (SE, p) | TWFE Coef (Driscoll–Kraay SE, p) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for _, r in sub_md.iterrows():
        dml_str = f"{r['dml_ate']:+.3f} ({r['dml_se']:.3f}, p={r['dml_pval']:.3f})"
        tw_str = (
            f"{r['twfe_coef']:+.3f} ({r['twfe_se_dk']:.3f}, p={r['twfe_pval_dk']:.3f})"
            if pd.notna(r["twfe_coef"])
            else "—"
        )
        md_lines.append(f"| `{r['spec_key']}` | {r['treatment_label']} | {r['policy_unit']} | {dml_str} | {tw_str} |")
    (PATHS.outputs_tables / "twfe_vs_dml_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex = sub_md[["spec_key", "treatment_label", "dml_ate", "dml_se", "dml_pval", "twfe_coef", "twfe_se_dk", "twfe_pval_dk"]].to_latex(
        index=False,
        float_format="%.3f",
        caption="Comparison of Double/Debiased Machine Learning (LinearDML) and Two-Way Fixed Effects (Driscoll--Kraay SE) estimates.",
        label="tab:twfe_vs_dml",
    )
    (PATHS.outputs_tables / "twfe_vs_dml_comparison.tex").write_text(tex, encoding="utf-8")

    return {
        "dml_ate_df": dml_ate_df,
        "state_cates_df": state_cates_df,
        "het_df": het_df,
        "twfe_coef_df": twfe_coef_df,
        "twfe_fit_df": twfe_fit_df,
        "comp_df": comp_df,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    res = run_tier3_causal_and_twfe()
    print("\n=== TWFE vs. LinearDML COMPARISON (Headline & Non-COVID) ===")
    sub = res["comp_df"].query("spec_key in ['orsa_real_va_yoy_pct', 'orsa_real_va_yoy_pct_nocovid']")
    print(sub[["spec_key", "treatment", "dml_ate", "dml_se", "dml_pval", "twfe_coef", "twfe_se_dk", "twfe_pval_dk"]].round(3).to_string(index=False))
    print("\n=== TWFE MODEL FIT SUMMARY ===")
    print(res["twfe_fit_df"].round(3).to_string(index=False))
