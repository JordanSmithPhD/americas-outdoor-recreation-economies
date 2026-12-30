"""Panel-aware cross-validation splitters, canonical modeling features, and leak-free transformers.

Avoids naive random splits on the 50-state x 14-year panel by enforcing three complementary
structured validation schemes:
1. Expanding-Window Temporal CV (train <= y-1, validate y for y in 2020..2025).
2. Spatial-Block CV (8-fold GroupKFold grouped by official BEA Economic Region).
3. Leave-One-State-Out (LOSO) CV (50-fold LeaveOneGroupOut grouped by state_fips).

All imputation, scaling, and fixed-effect encoding are fit strictly inside each training fold.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from src.config import load_feature_registry, load_settings
from src.processing.build_panel import PanelFoldPreprocessor

# Canonical 43-predictor modeling specification: one non-redundant feature per registered
# predictor, using strictly predetermined t-1 lags for policy/spending/demographic/cost
# covariates (preventing reverse causality and eliminating 2025 publication-lag nulls) and
# contemporaneous realizations for exogenous climate/hazard shocks and macro/mobility controls.
MODEL_FEATURE_MAP: dict[str, str] = {
    # --- Domain A: Social & Demographic (11) ---
    "log1p_population": "population",
    "pop_growth_yoy_pct_lag1": "pop_growth_yoy_pct",
    "net_domestic_migration_rate_lag1": "net_domestic_migration_rate",
    "median_age_lag1": "median_age",
    "share_age_25_44_pct_lag1": "share_age_25_44_pct",
    "share_age_65_plus_pct_lag1": "share_age_65_plus_pct",
    "pct_bachelors_plus_lag1": "pct_bachelors_plus",
    "urbanization_rate_pct": "urbanization_rate_pct",
    "wfh_share_pct_lag1": "wfh_share_pct",
    "physical_inactivity_pct_lag1": "physical_inactivity_pct",
    "obesity_prevalence_pct_lag1": "obesity_prevalence_pct",
    # --- Domain B: Political & Institutional (8) ---
    "has_state_oor": "has_state_oor",
    "oor_years_since_est": "oor_years_since_est",
    "parks_rec_exp_real_pc_lag1": "parks_rec_exp_real_pc",
    "natural_res_exp_real_pc_lag1": "natural_res_exp_real_pc",
    "lwcf_apportionment_real_pc_lag1": "lwcf_apportionment_real_pc",
    "rtp_apportionment_real_pc_lag1": "rtp_apportionment_real_pc",
    "state_local_tax_burden_pct_lag1": "state_local_tax_burden_pct",
    "land_use_reg_index": "land_use_reg_index",
    # --- Domain C: Economic & Infrastructure (9 base + 2 shock-change dynamics) ---
    "real_pc_personal_income_lag1": "real_pc_personal_income",
    "non_orsa_real_gdp_yoy_pct": "non_orsa_real_gdp_yoy_pct",
    "unemployment_rate_pct": "unemployment_rate_pct",
    "unemployment_rate_pct_chg_pp": "unemployment_rate_pct",
    "fhfa_hpi_yoy_pct_lag1": "fhfa_hpi_yoy_pct",
    "rpp_all_items_lag1": "rpp_all_items",
    "rpp_housing_lag1": "rpp_housing",
    "faa_enplanements_pc_lag1": "faa_enplanements_pc",
    "faa_enplanements_pc_yoy_pct": "faa_enplanements_pc",
    "fhwa_vmt_pc_lag1": "fhwa_vmt_pc",
    "broadband_adoption_pct_lag1": "broadband_adoption_pct",
    # --- Domain D: Environmental & Amenity (15) ---
    "public_land_share_pct": "public_land_share_pct",
    "nps_usfs_land_share_pct": "nps_usfs_land_share_pct",
    "water_area_share_pct": "water_area_share_pct",
    "has_ocean_or_great_lakes_coast": "has_ocean_or_great_lakes_coast",
    "temp_mean_f": "temp_mean_f",
    "temp_anomaly_f": "temp_anomaly_f",
    "winter_temp_anomaly_f": "winter_temp_anomaly_f",
    "hdd_annual": "hdd_annual",
    "cdd_annual": "cdd_annual",
    "precip_anomaly_pct": "precip_anomaly_pct",
    "drought_pdsi_mean": "drought_pdsi_mean",
    "usdm_severe_drought_pct": "usdm_severe_drought_pct",
    "log1p_wildfire_acres_burned_per_1000sqmi": "wildfire_acres_burned_per_1000sqmi",
    "poor_air_quality_days": "poor_air_quality_days",
    "pm25_annual_mean": "pm25_annual_mean",
}

MODEL_FEATURES: list[str] = list(MODEL_FEATURE_MAP.keys())

# Clean human-readable labels for SHAP plots and regression tables
FEATURE_LABELS: dict[str, str] = {
    "log1p_population": "State Population (log)",
    "pop_growth_yoy_pct_lag1": "Population Growth (t-1, %)",
    "net_domestic_migration_rate_lag1": "Net Domestic Migration (t-1, /1k)",
    "median_age_lag1": "Median Age (t-1)",
    "share_age_25_44_pct_lag1": "Age 25–44 Share (t-1, %)",
    "share_age_65_plus_pct_lag1": "Age 65+ Share (t-1, %)",
    "pct_bachelors_plus_lag1": "Bachelor's Degree+ (t-1, %)",
    "urbanization_rate_pct": "Urban Population Share (%)",
    "wfh_share_pct_lag1": "Remote Work / WFH Share (t-1, %)",
    "physical_inactivity_pct_lag1": "Physical Inactivity Rate (t-1, %)",
    "obesity_prevalence_pct_lag1": "Adult Obesity Rate (t-1, %)",
    "has_state_oor": "State Office of Outdoor Rec (OOR)",
    "oor_years_since_est": "Years Since State OOR Est.",
    "parks_rec_exp_real_pc_lag1": "Parks & Rec Spending (t-1, real $/pc)",
    "natural_res_exp_real_pc_lag1": "Natural Res. Spending (t-1, real $/pc)",
    "lwcf_apportionment_real_pc_lag1": "LWCF Grants (t-1, real $/pc)",
    "rtp_apportionment_real_pc_lag1": "RTP Trail Grants (t-1, real $/pc)",
    "state_local_tax_burden_pct_lag1": "State & Local Tax Burden (t-1, %)",
    "land_use_reg_index": "Land-Use Regulatory Index (WRLURI)",
    "real_pc_personal_income_lag1": "Real Per-Capita Income (t-1, $)",
    "non_orsa_real_gdp_yoy_pct": "Non-ORSA Real GDP Growth (%)",
    "unemployment_rate_pct": "Unemployment Rate (%)",
    "unemployment_rate_pct_chg_pp": "Unemployment Rate Change (pp)",
    "fhfa_hpi_yoy_pct_lag1": "FHFA House Price Growth (t-1, %)",
    "rpp_all_items_lag1": "Regional Price Parity: All Items (t-1)",
    "rpp_housing_lag1": "Regional Price Parity: Housing (t-1)",
    "faa_enplanements_pc_lag1": "FAA Air Enplanements/Capita (t-1)",
    "faa_enplanements_pc_yoy_pct": "FAA Air Enplanements Growth (%)",
    "fhwa_vmt_pc_lag1": "Highway VMT/Capita (t-1)",
    "broadband_adoption_pct_lag1": "Household Broadband Share (t-1, %)",
    "public_land_share_pct": "Public Protected Land Share (%)",
    "nps_usfs_land_share_pct": "NPS & USFS Land Share (%)",
    "water_area_share_pct": "Water Area Share (%)",
    "has_ocean_or_great_lakes_coast": "Ocean / Great Lakes Coast",
    "temp_mean_f": "Annual Mean Temp (°F)",
    "temp_anomaly_f": "Annual Temp Anomaly (°F)",
    "winter_temp_anomaly_f": "Winter Temp Anomaly (°F)",
    "hdd_annual": "Heating Degree Days (HDD)",
    "cdd_annual": "Cooling Degree Days (CDD)",
    "precip_anomaly_pct": "Precipitation Anomaly (%)",
    "drought_pdsi_mean": "Palmer Drought Severity Index (PDSI)",
    "usdm_severe_drought_pct": "Severe Drought Area (USDM D2–D4, %)",
    "log1p_wildfire_acres_burned_per_1000sqmi": "Wildfire Acres Burned/1k sq mi (log)",
    "poor_air_quality_days": "Poor Air Quality / Smoke Days (AQI>100)",
    "pm25_annual_mean": "Annual Mean PM2.5 (µg/m³)",
}


def get_feature_domain_map() -> dict[str, str]:
    """Map every canonical model feature to its theoretical domain from feature_registry.yaml."""
    reg = load_feature_registry()
    base_domain = {v["name"]: v["domain"] for v in reg["variables"]}
    return {feat: base_domain[base_var] for feat, base_var in MODEL_FEATURE_MAP.items()}


def prepare_modeling_frame(
    df: pd.DataFrame,
    target: str,
    *,
    exclude_covid: bool = False,
    min_year: int = 2013,
) -> pd.DataFrame:
    """Filter panel to valid non-null target rows (`year >= min_year`) sorted canonically."""
    sub = df[df["year"] >= min_year].copy()
    if exclude_covid:
        covid_years = set(int(y) for y in load_settings()["panel"]["covid_years"])
        sub = sub[~sub["year"].isin(covid_years)].copy()
    sub = sub.dropna(subset=[target]).sort_values(["state_fips", "year"], ignore_index=True)
    return sub


@dataclass(frozen=True)
class FoldSplit:
    """Single train/validation index split with human-readable fold label."""

    fold_id: str
    train_idx: np.ndarray
    val_idx: np.ndarray


def iter_expanding_window_splits(
    df: pd.DataFrame,
    val_years: list[int] | None = None,
) -> Iterator[FoldSplit]:
    """Expanding-window temporal CV: train on all years < y, validate on year y."""
    if val_years is None:
        val_years = [int(y) for y in load_settings()["modeling"]["validation"]["expanding_window"]["val_years"]]
    present_years = set(int(y) for y in df["year"].unique())
    for y in val_years:
        if y not in present_years:
            continue
        tr = np.flatnonzero(df["year"].to_numpy() < y)
        va = np.flatnonzero(df["year"].to_numpy() == y)
        if len(tr) >= 100 and len(va) > 0:
            yield FoldSplit(fold_id=f"year_{y}", train_idx=tr, val_idx=va)


def iter_spatial_block_splits(df: pd.DataFrame) -> Iterator[FoldSplit]:
    """8-fold Spatial-Block CV grouped strictly by BEA Economic Region."""
    regions = sorted(df["bea_region"].unique())
    for reg in regions:
        tr = np.flatnonzero(df["bea_region"].to_numpy() != reg)
        va = np.flatnonzero(df["bea_region"].to_numpy() == reg)
        yield FoldSplit(fold_id=f"region_{reg}", train_idx=tr, val_idx=va)


def iter_loso_splits(df: pd.DataFrame) -> Iterator[FoldSplit]:
    """50-fold Leave-One-State-Out (LOSO) CV grouped strictly by state_fips."""
    logo = LeaveOneGroupOut()
    groups = df["state_fips"].to_numpy()
    for tr, va in logo.split(df, groups=groups):
        st_fips = str(groups[va[0]])
        yield FoldSplit(fold_id=f"state_{st_fips}", train_idx=tr, val_idx=va)


def iter_inner_group_splits(df: pd.DataFrame, n_splits: int = 5) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """5-fold GroupKFold by state_fips for leak-free inner hyperparameter tuning."""
    n_groups = int(df["state_fips"].nunique())
    k = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=k)
    yield from gkf.split(df, groups=df["state_fips"].to_numpy())


def build_fe_design_matrices(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    include_state_fe: bool = True,
    include_year_fe: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Leak-free fold preprocessor + state/year fixed-effect one-hot design matrix for Elastic Net."""
    prep = PanelFoldPreprocessor(feature_cols=feature_cols, add_missing_indicators=True, scale=True)
    x_tr = prep.fit_transform(train_df)
    x_va = prep.transform(val_df)

    extra_tr: list[pd.DataFrame] = [x_tr]
    extra_va: list[pd.DataFrame] = [x_va]

    if include_state_fe:
        tr_states = sorted(train_df["state_fips"].unique())
        # Reference-drop first state to avoid multicollinearity
        fe_states = tr_states[1:]
        tr_s = pd.DataFrame(
            {f"fe_st_{s}": (train_df["state_fips"].to_numpy() == s).astype(float) for s in fe_states},
            index=train_df.index,
        )
        va_s = pd.DataFrame(
            {f"fe_st_{s}": (val_df["state_fips"].to_numpy() == s).astype(float) for s in fe_states},
            index=val_df.index,
        )
        extra_tr.append(tr_s)
        extra_va.append(va_s)

    if include_year_fe:
        tr_years = sorted(int(y) for y in train_df["year"].unique())
        fe_years = tr_years[1:]
        tr_y = pd.DataFrame(
            {f"fe_yr_{y}": (train_df["year"].to_numpy() == y).astype(float) for y in fe_years},
            index=train_df.index,
        )
        va_y = pd.DataFrame(
            {f"fe_yr_{y}": (val_df["year"].to_numpy() == y).astype(float) for y in fe_years},
            index=val_df.index,
        )
        extra_tr.append(tr_y)
        extra_va.append(va_y)

    x_tr_full = pd.concat(extra_tr, axis=1)
    x_va_full = pd.concat(extra_va, axis=1)
    return x_tr_full.to_numpy(dtype=float), x_va_full.to_numpy(dtype=float), list(x_tr_full.columns)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return canonical RMSE, MAE, and out-of-sample R^2."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
