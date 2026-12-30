"""Panel data integrity, FIPS alignment, and zero-leakage verification tests.

Provides reusable assertion helpers that validate both synthetic fixtures (Step 1)
and the real processed state-year panel once built in Steps 2-3.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from src.config import PATHS, SEED
from src.constants import VALID_STATE_FIPS

FoldPreprocessor = Callable[
    [pd.DataFrame, pd.DataFrame, list[str]],
    tuple[pd.DataFrame, pd.DataFrame],
]


def assert_valid_state_year_panel(
    df: pd.DataFrame,
    start_year: int = 2012,
    end_year: int = 2025,
    require_balanced: bool = True,
) -> None:
    """Assert canonical 50-state FIPS alignment and uniqueness of (state_fips, year) keys."""
    assert {"state_fips", "year"}.issubset(df.columns), "Panel must contain state_fips and year"

    # Exact FIPS alignment: 2-digit zero-padded strings matching the 50 U.S. states
    fips_series = df["state_fips"].astype(str)
    invalid_fips = set(fips_series.unique()) - VALID_STATE_FIPS
    assert not invalid_fips, f"Unexpected non-50-state FIPS codes found: {sorted(invalid_fips)}"

    # Zero duplicate (state_fips, year) keys
    dupes = df.duplicated(subset=["state_fips", "year"], keep=False)
    assert not dupes.any(), f"Found {int(dupes.sum())} duplicate (state_fips, year) rows"

    # Year bounds
    assert df["year"].min() >= start_year
    assert df["year"].max() <= end_year

    if require_balanced:
        expected_years = end_year - start_year + 1
        assert set(fips_series.unique()) == VALID_STATE_FIPS, "Panel missing one or more states"
        assert len(df) == 50 * expected_years, (
            f"Expected balanced 50 x {expected_years} = {50 * expected_years} rows, got {len(df)}"
        )


def fit_transform_fold_strict(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reference zero-leakage fold preprocessor (median imputation + z-scoring fit on train only)."""
    medians = train_df[feature_cols].median()
    train_imp = train_df[feature_cols].fillna(medians)
    val_imp = val_df[feature_cols].fillna(medians)

    means = train_imp.mean()
    stds = train_imp.std(ddof=0).replace(0, 1.0)
    return (train_imp - means) / stds, (val_imp - means) / stds


def assert_no_scaling_or_imputation_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    preprocessor: FoldPreprocessor = fit_transform_fold_strict,
) -> None:
    """Mutation test verifying fold imputation/scaling has zero leakage from validation data.

    Perturbs validation-fold values dramatically and re-runs `preprocessor`. If any
    imputation statistic or scaling parameter depends on `val_df`, the transformed
    training output will change and this assertion fails.
    """
    # Confirm panel split separation (no overlap in both time and entity)
    if "year" in train_df.columns and "year" in val_df.columns:
        temporal_disjoint = train_df["year"].max() < val_df["year"].min()
        entity_disjoint = set(train_df.get("state_fips", [])).isdisjoint(
            set(val_df.get("state_fips", []))
        )
        assert temporal_disjoint or entity_disjoint, (
            "Train and validation folds overlap in both time and state entity"
        )

    val_perturbed = val_df.copy()
    val_perturbed[feature_cols] = val_perturbed[feature_cols].fillna(0.0) * 1e6 + 99_999.0

    x_train_orig, x_val_orig = preprocessor(train_df, val_df, feature_cols)
    x_train_pert, _ = preprocessor(train_df, val_perturbed, feature_cols)

    assert not x_train_orig.isna().any().any(), "Transformed training features contain NaN"
    assert not x_val_orig.isna().any().any(), "Transformed validation features contain NaN"
    assert np.allclose(x_train_orig.to_numpy(), x_train_pert.to_numpy(), equal_nan=False), (
        "Data leakage detected: validation fold perturbation altered training fold transformation!"
    )


def test_synthetic_balanced_panel_passes_integrity_checks() -> None:
    rng = np.random.default_rng(SEED)
    rows = [
        {
            "state_fips": fips,
            "year": year,
            "x_income": float(rng.normal(50_000, 8_000)),
            "x_temp": float(rng.normal(52.0, 10.0)),
        }
        for fips in sorted(VALID_STATE_FIPS)
        for year in range(2012, 2026)
    ]
    df = pd.DataFrame(rows)
    df.loc[df.index[:5], "x_income"] = np.nan

    assert_valid_state_year_panel(df, 2012, 2025, require_balanced=True)

    train_df = df[df["year"] <= 2019]
    val_df = df[df["year"] == 2020]
    assert_no_scaling_or_imputation_leakage(train_df, val_df, ["x_income", "x_temp"])


def test_leakage_detector_catches_full_panel_scaling() -> None:
    """Negative test confirming the leakage guard rejects full-panel preprocessing."""
    rng = np.random.default_rng(SEED)
    train_df = pd.DataFrame(
        {"state_fips": ["49", "08", "30"], "year": [2018, 2018, 2019], "x": rng.normal(0, 1, 3)}
    )
    val_df = pd.DataFrame(
        {"state_fips": ["49", "08"], "year": [2020, 2020], "x": rng.normal(0, 1, 2)}
    )

    def leaky_preprocessor(
        tr: pd.DataFrame, va: pd.DataFrame, cols: list[str]
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        combined = pd.concat([tr[cols], va[cols]], ignore_index=True)
        mean = combined.mean()
        std = combined.std(ddof=0).replace(0, 1.0)
        return (tr[cols] - mean) / std, (va[cols] - mean) / std

    with pytest.raises(AssertionError, match="Data leakage detected"):
        assert_no_scaling_or_imputation_leakage(
            train_df, val_df, ["x"], preprocessor=leaky_preprocessor
        )


def test_duplicate_key_and_bad_fips_are_rejected() -> None:
    bad_fips_df = pd.DataFrame({"state_fips": ["11", "49"], "year": [2020, 2020]})
    with pytest.raises(AssertionError, match="Unexpected non-50-state FIPS"):
        assert_valid_state_year_panel(bad_fips_df, 2012, 2025, require_balanced=False)

    dup_df = pd.DataFrame({"state_fips": ["49", "49"], "year": [2020, 2020]})
    with pytest.raises(AssertionError, match="duplicate"):
        assert_valid_state_year_panel(dup_df, 2012, 2025, require_balanced=False)


def test_processed_panel_if_present() -> None:
    """Automatically validates the real processed panel once Step 3 generates it."""
    panel_path = PATHS.data_processed / "panel.parquet"
    if not panel_path.exists():
        pytest.skip("Processed panel not yet generated (completed in Step 3).")
    df = pd.read_parquet(panel_path)
    assert_valid_state_year_panel(df, 2012, 2025, require_balanced=True)
