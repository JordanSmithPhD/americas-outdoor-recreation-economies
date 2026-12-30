"""Pytest verification suite for the BEA ORSA state-year target panel (2012–2025)."""

from __future__ import annotations

import json

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.config import PATHS
from src.constants import NAME_TO_FIPS, VALID_STATE_FIPS
from tests.test_panel_integrity import assert_valid_state_year_panel

TARGET_PARQUET = PATHS.data_interim / "orsa_targets.parquet"
RAW_DIR = PATHS.data_raw / "bea_orsa"

requires_raw_bea = pytest.mark.skipif(
    not (RAW_DIR / "manifest.json").is_file(),
    reason="Optional raw BEA download directory (data/raw/bea_orsa/) not present; run `make ingest` to populate.",
)
requires_interim_orsa = pytest.mark.skipif(
    not TARGET_PARQUET.is_file(),
    reason="Optional interim ORSA target table (data/interim/orsa_targets.parquet) not present; run `make ingest` to populate.",
)

LEVEL_COLUMNS = [
    "state_fips",
    "state_abbr",
    "state_name",
    "bea_region",
    "year",
    "orsa_real_va",
    "orsa_real_va_pc",
    "orsa_gdp_share_pct",
    "orsa_emp",
    "orsa_real_comp_per_worker",
    "orsa_conv_real_va",
    "orsa_other_real_va",
    "orsa_supp_real_va",
    "orsa_conv_share_pct",
    "orsa_supp_share_pct",
    "orsa_nominal_va",
    "orsa_core_nominal_va",
    "orsa_conv_nominal_va",
    "orsa_other_nominal_va",
    "orsa_supp_nominal_va",
    "orsa_comp_nominal",
    "state_nominal_gdp",
    "state_real_gdp",
    "bea_population",
    "orsa_price_idx_total",
    "orsa_price_idx_conv",
    "orsa_price_idx_other",
    "orsa_price_idx_supp",
    "pcepi_2017_base",
]

YOY_DIFF_COLUMNS = [
    "orsa_real_va_yoy_pct",
    "orsa_gdp_share_chg_pp",
    "orsa_emp_yoy_pct",
    "orsa_real_comp_per_worker_yoy_pct",
    "orsa_conv_real_va_yoy_pct",
    "orsa_other_real_va_yoy_pct",
    "orsa_supp_real_va_yoy_pct",
]


@requires_raw_bea
def test_raw_bea_orsa_artifacts_and_manifest_exist() -> None:
    manifest_path = RAW_DIR / "manifest.json"
    assert manifest_path.is_file(), f"Missing raw provenance manifest: {manifest_path}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["panel_years"] == [2012, 2025]
    assert manifest["real_base_year"] == 2017

    expected_files = {
        "SAOR.zip",
        "ores1126-VA-Activity.xlsx",
        "ores1126-state.xlsx",
        "SAGDP.zip",
        "SAINC.zip",
        "fred_pcepi_2012_2025.json",
    }
    recorded = {entry["filename"]: entry for entry in manifest["files"]}
    assert expected_files.issubset(recorded.keys())

    for fname in expected_files:
        fpath = RAW_DIR / fname
        assert fpath.is_file() and fpath.stat().st_size > 0
        assert len(recorded[fname]["sha256"]) == 64


@requires_interim_orsa
def test_orsa_targets_dimensions_keys_and_fips() -> None:
    assert TARGET_PARQUET.is_file(), f"Missing target panel: {TARGET_PARQUET}"
    df = pd.read_parquet(TARGET_PARQUET)

    # Canonical 50-state x 14-year (2012-2025) balance, zero duplicates, valid FIPS
    assert_valid_state_year_panel(df, start_year=2012, end_year=2025, require_balanced=True)
    assert df["state_fips"].nunique() == 50
    assert df["year"].nunique() == 14
    assert len(df) == 700
    assert set(df["state_fips"].unique()) == VALID_STATE_FIPS
    assert "11" not in set(df["state_fips"].unique())


@requires_interim_orsa
def test_orsa_targets_missingness_rules() -> None:
    df = pd.read_parquet(TARGET_PARQUET)

    # Zero missing values in all level/share/deflator columns
    missing_levels = df[LEVEL_COLUMNS].isna().sum()
    bad_levels = missing_levels[missing_levels > 0]
    assert bad_levels.empty, f"Unexpected missing values in level columns: {bad_levels.to_dict()}"

    # YoY growth & annual change columns: NaN strictly in 2012, zero NaN in 2013-2025
    df_2012 = df[df["year"] == 2012]
    df_post = df[df["year"] >= 2013]
    for col in YOY_DIFF_COLUMNS:
        assert df_2012[col].isna().all(), f"Expected {col} to be NaN in initial year 2012"
        assert not df_post[col].isna().any(), f"Unexpected NaNs in {col} for years 2013-2025"


@requires_interim_orsa
def test_orsa_accounting_identities_and_economic_bounds() -> None:
    df = pd.read_parquet(TARGET_PARQUET)

    # Exact structural accounting identities (within floating/rounding tolerance)
    core_rel_err = (
        (df["orsa_conv_nominal_va"] + df["orsa_other_nominal_va"] - df["orsa_core_nominal_va"]).abs()
        / df["orsa_core_nominal_va"]
    ).max()
    total_rel_err = (
        (df["orsa_core_nominal_va"] + df["orsa_supp_nominal_va"] - df["orsa_nominal_va"]).abs()
        / df["orsa_nominal_va"]
    ).max()
    assert core_rel_err < 5e-4, f"Core VA identity error too large: {core_rel_err}"
    assert total_rel_err < 5e-4, f"Total VA identity error too large: {total_rel_err}"

    # Base year 2017 real == nominal exact identity
    df_2017 = df[df["year"] == 2017]
    assert np.allclose(df_2017["orsa_real_va"], df_2017["orsa_nominal_va"], rtol=1e-6)
    assert np.allclose(df_2017["orsa_conv_real_va"], df_2017["orsa_conv_nominal_va"], rtol=1e-6)
    assert np.allclose(df_2017["orsa_supp_real_va"], df_2017["orsa_supp_nominal_va"], rtol=1e-6)
    assert np.allclose(
        df_2017["orsa_real_comp_per_worker"], df_2017["orsa_nominal_comp_per_worker"], rtol=1e-6
    )

    # Plausible economic ranges across all 700 state-years
    assert (df["orsa_real_va"] > 0).all()
    assert (df["orsa_real_va_pc"] > 300).all() and (df["orsa_real_va_pc"] < 15_000).all()
    assert (df["orsa_gdp_share_pct"] > 0.5).all() and (df["orsa_gdp_share_pct"] < 12.0).all()
    assert (df["orsa_emp"] > 1_000).all()
    assert (df["orsa_real_comp_per_worker"] > 20_000).all()
    assert (df["orsa_real_comp_per_worker"] < 120_000).all()
    assert (df["orsa_conv_share_pct"] > 5.0).all() and (df["orsa_conv_share_pct"] < 80.0).all()


@requires_raw_bea
@requires_interim_orsa
def test_orsa_2025_matches_bea_published_summary_table() -> None:
    """Cross-validate 2025 nominal VA, employment, and GDP share against BEA ores1126-state.xlsx Table 1."""
    df_2025 = pd.read_parquet(TARGET_PARQUET).query("year == 2025").set_index("state_fips")
    wb = openpyxl.load_workbook(RAW_DIR / "ores1126-state.xlsx", read_only=True, data_only=True)
    ws = wb["Table 1"]

    matched_states = 0
    for row in ws.iter_rows(values_only=True):
        if not row or row[0] is None:
            continue
        state_label = str(row[0]).strip()
        if state_label not in NAME_TO_FIPS:
            continue
        fips = NAME_TO_FIPS[state_label]
        pub_va_millions = float(row[1]) / 1_000.0
        pub_gdp_share_pct = float(row[2])
        pub_emp = float(row[3])

        got = df_2025.loc[fips]
        assert np.isclose(got["orsa_nominal_va"], pub_va_millions, rtol=1e-5), (
            f"2025 nominal VA mismatch for {state_label}: {got['orsa_nominal_va']} vs {pub_va_millions}"
        )
        assert np.isclose(got["orsa_emp"], pub_emp, atol=1.0), (
            f"2025 employment mismatch for {state_label}: {got['orsa_emp']} vs {pub_emp}"
        )
        assert abs(got["orsa_gdp_share_pct"] - pub_gdp_share_pct) <= 0.15, (
            f"2025 GDP share mismatch for {state_label}: {got['orsa_gdp_share_pct']:.2f}% vs {pub_gdp_share_pct:.1f}%"
        )
        matched_states += 1

    wb.close()
    assert matched_states == 50, f"Expected to cross-check 50 states in Table 1, checked {matched_states}"
