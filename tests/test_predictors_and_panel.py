"""Comprehensive data-integrity, panel-alignment, and leakage pytest suite for Step 3."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PATHS, load_feature_registry, load_settings
from src.constants import VALID_STATE_FIPS
from src.processing.build_panel import LAG1_VARIABLES, PanelFoldPreprocessor
from tests.test_panel_integrity import (
    assert_no_scaling_or_imputation_leakage,
    assert_valid_state_year_panel,
)

PANEL_PARQUET = PATHS.data_processed / "panel.parquet"
PANEL_CSV = PATHS.data_processed / "panel.csv"
AUDIT_CSV = PATHS.data_processed / "missingness_audit.csv"
DICT_MD = PATHS.data_processed / "data_dictionary.md"


def test_processed_outputs_exist() -> None:
    for path in (PANEL_PARQUET, PANEL_CSV, AUDIT_CSV, DICT_MD):
        assert path.is_file() and path.stat().st_size > 0, f"Missing processed output: {path}"


def test_merged_panel_balance_keys_and_registry_completeness() -> None:
    df = pd.read_parquet(PANEL_PARQUET)
    registry = load_feature_registry()

    assert_valid_state_year_panel(df, start_year=2012, end_year=2025, require_balanced=True)
    assert df["state_fips"].nunique() == 50
    assert df["year"].nunique() == 14
    assert len(df) == 700
    assert set(df["state_fips"].unique()) == VALID_STATE_FIPS

    # Every single variable in config/feature_registry.yaml must be present in panel.parquet
    reg_names = {v["name"] for v in registry["variables"]}
    missing = reg_names - set(df.columns)
    assert not missing, f"Registered variables missing from panel.parquet: {sorted(missing)}"

    # Confirm CSV and Parquet agree on shape and keys
    df_csv = pd.read_csv(PANEL_CSV, dtype={"state_fips": str})
    assert df_csv.shape == df.shape
    assert (df_csv["state_fips"] == df["state_fips"]).all()

    # Zero infinite values across all numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns
    inf_cols = [c for c in num_cols if np.isinf(df[c]).any()]
    assert not inf_cols, f"Non-finite (±inf) values detected in columns: {inf_cols}"


def test_all_43_predictors_have_non_trivial_variance_and_bounded_missingness() -> None:
    df = pd.read_parquet(PANEL_PARQUET)
    registry = load_feature_registry()
    settings = load_settings()
    max_miss_frac = float(settings["processing"]["imputation"]["max_missing_fraction_drop"])

    predictors = [v["name"] for v in registry["variables"] if v["role"] == "predictor"]
    assert len(predictors) == 43

    for col in predictors:
        miss_frac = float(df[col].isna().mean())
        assert miss_frac <= max_miss_frac, (
            f"Predictor {col} missing fraction {miss_frac:.2%} exceeds threshold {max_miss_frac:.0%}"
        )
        std = float(df[col].dropna().std())
        assert std > 0.0, f"Predictor {col} has zero variance!"


def test_domain_economic_and_physical_plausibility() -> None:
    df = pd.read_parquet(PANEL_PARQUET)

    # Social
    assert (df["population"] > 500_000).all()
    assert df["median_age"].between(25.0, 50.0).all()
    assert df["pct_bachelors_plus"].between(15.0, 60.0).all()
    assert df["wfh_share_pct"].between(1.0, 35.0).all()
    assert df["urbanization_rate_pct"].between(25.0, 100.0).all()
    assert df["physical_inactivity_pct"].dropna().between(10.0, 45.0).all()
    assert df["obesity_prevalence_pct"].dropna().between(15.0, 50.0).all()

    # Political
    assert set(df["has_state_oor"].unique()) == {0, 1}
    assert df["parks_rec_exp_real_pc"].dropna().between(15.0, 800.0).all()
    assert df["state_local_tax_burden_pct"].dropna().between(4.0, 35.0).all()
    assert (df["lwcf_apportionment_real_pc"] >= 0.0).all()
    assert (df["rtp_apportionment_real_pc"] >= 0.0).all()

    # Economic
    assert df["real_pc_personal_income"].between(30_000.0, 100_000.0).all()
    assert df["unemployment_rate_pct"].between(1.5, 16.0).all()
    assert df["rpp_all_items"].dropna().between(80.0, 125.0).all()
    assert df["rpp_housing"].dropna().between(50.0, 190.0).all()
    assert df["broadband_adoption_pct"].dropna().between(55.0, 99.0).all()
    assert (df["faa_enplanements_pc"] >= 0.0).all()
    assert df["fhwa_vmt_pc"].dropna().between(4_000.0, 22_000.0).all()

    # Environmental
    assert df["public_land_share_pct"].between(0.0, 100.0).all()
    assert df["nps_usfs_land_share_pct"].between(0.0, 60.0).all()
    assert df["temp_mean_f"].between(20.0, 80.0).all()
    assert df["usdm_severe_drought_pct"].between(0.0, 100.0).all()
    assert (df["wildfire_acres_burned_per_1000sqmi"] >= 0.0).all()
    assert (df["poor_air_quality_days"].dropna() >= 0.0).all()
    assert df["pm25_annual_mean"].dropna().between(2.0, 25.0).all()


def test_lag1_features_are_strictly_causal_within_state() -> None:
    """Verify every `*_lag1` feature equals exact t-1 value within state and is NaN in 2012."""
    df = pd.read_parquet(PANEL_PARQUET).sort_values(["state_fips", "year"], ignore_index=True)

    for col in LAG1_VARIABLES:
        lag_col = f"{col}_lag1"
        assert lag_col in df.columns, f"Missing lagged column {lag_col}"
        assert df.loc[df["year"] == 2012, lag_col].isna().all(), f"{lag_col} must be NaN in 2012"

        # Spot-check exact within-state t-1 alignment for Utah ('49') and California ('06')
        for fips in ("49", "06"):
            st = df[df["state_fips"] == fips].reset_index(drop=True)
            expected = st[col].iloc[:-1].to_numpy(dtype=float)
            actual = st[lag_col].iloc[1:].to_numpy(dtype=float)
            assert np.allclose(expected, actual, equal_nan=True), (
                f"Lag alignment failed for {lag_col} in state {fips}"
            )


def test_panel_fold_preprocessor_has_zero_leakage_on_real_panel() -> None:
    """Verify PanelFoldPreprocessor passes strict temporal & spatial perturbation leakage tests."""
    df = pd.read_parquet(PANEL_PARQUET)
    registry = load_feature_registry()
    pred_cols = [v["name"] for v in registry["variables"] if v["role"] == "predictor"]

    def _run_preprocessor(
        tr: pd.DataFrame, va: pd.DataFrame, cols: list[str]
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        prep = PanelFoldPreprocessor(feature_cols=cols, add_missing_indicators=True, scale=True)
        return prep.fit_transform(tr), prep.transform(va)

    # 1. Expanding-Window Temporal Split (Train 2013-2019, Val 2020)
    tr_temp = df[(df["year"] >= 2013) & (df["year"] <= 2019)]
    va_temp = df[df["year"] == 2020]
    assert_no_scaling_or_imputation_leakage(tr_temp, va_temp, pred_cols, preprocessor=_run_preprocessor)

    # 2. Spatial-Block Split (Hold out Rocky Mountain BEA region)
    tr_spat = df[df["bea_region"] != "Rocky Mountain"]
    va_spat = df[df["bea_region"] == "Rocky Mountain"]
    assert_no_scaling_or_imputation_leakage(tr_spat, va_spat, pred_cols, preprocessor=_run_preprocessor)
