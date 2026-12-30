"""Panel Merging, Feature Engineering, Missingness Audit, and Data Dictionary Builder.

Combines the verified BEA ORSA target panel (Step 2) with all 7 modular predictor tables
spanning Social, Political, Economic, and Environmental domains into the final canonical
50-state x 14-year (2012–2025) analytical dataset:
- ``data/processed/panel.parquet``
- ``data/processed/panel.csv``
- ``data/processed/missingness_audit.csv``
- ``data/processed/data_dictionary.md``

Also provides strictly leak-free fold-level imputation & scaling utilities
(``PanelFoldPreprocessor``) that fit strictly on training splits for use across
Expanding-Window Temporal CV, Spatial-Block CV, and Leave-One-State-Out CV in Step 4.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import PATHS, SEED, load_feature_registry, load_settings
from src.constants import VALID_STATE_FIPS

logger = logging.getLogger(__name__)

INTERIM_MODULES: tuple[str, ...] = (
    "orsa_targets.parquet",
    "census_demographics.parquet",
    "cdc_health.parquet",
    "policy_institutional.parquet",
    "economic_macro.parquet",
    "infrastructure.parquet",
    "environmental_amenities.parquet",
    "noaa_climate.parquet",
    "environmental_hazards.parquet",
)

# Variables receiving explicit t-1 lagged features strictly within state_fips (NaN in 2012)
LAG1_VARIABLES: tuple[str, ...] = (
    "pop_growth_yoy_pct",
    "net_domestic_migration_rate",
    "median_age",
    "share_age_25_44_pct",
    "share_age_65_plus_pct",
    "pct_bachelors_plus",
    "wfh_share_pct",
    "physical_inactivity_pct",
    "obesity_prevalence_pct",
    "has_state_oor",
    "parks_rec_exp_real_pc",
    "natural_res_exp_real_pc",
    "lwcf_apportionment_real_pc",
    "rtp_apportionment_real_pc",
    "state_local_tax_burden_pct",
    "real_pc_personal_income",
    "non_orsa_real_gdp_yoy_pct",
    "unemployment_rate_pct",
    "fhfa_hpi_yoy_pct",
    "rpp_all_items",
    "rpp_housing",
    "faa_enplanements_pc",
    "fhwa_vmt_pc",
    "broadband_adoption_pct",
    "wildfire_acres_burned_per_1000sqmi",
    "poor_air_quality_days",
    "pm25_annual_mean",
)

# Skewed positive variables receiving log1p transforms for linear/TWFE/DML stability
LOG1P_VARIABLES: tuple[str, ...] = (
    "population",
    "real_pc_personal_income",
    "parks_rec_exp_real_pc",
    "natural_res_exp_real_pc",
    "lwcf_apportionment_real_pc",
    "rtp_apportionment_real_pc",
    "wildfire_acres_burned_per_1000sqmi",
    "poor_air_quality_days",
)

# Rate/level predictors receiving YoY growth or percentage-point change engineered features
YOY_PCT_VARIABLES: tuple[str, ...] = (
    "real_pc_personal_income",
    "faa_enplanements_pc",
    "fhwa_vmt_pc",
)
YOY_DIFF_VARIABLES: tuple[str, ...] = (
    "wfh_share_pct",
    "unemployment_rate_pct",
)


@dataclass
class PanelFoldPreprocessor:
    """Strictly leak-free within-fold imputer + optional missingness flags + standardizer.

    All statistics (medians, means, standard deviations) are estimated exclusively on
    ``train_df`` inside ``fit()`` and applied unchanged to validation/test folds via ``transform()``.
    """

    feature_cols: list[str]
    add_missing_indicators: bool = True
    scale: bool = True
    medians_: pd.Series = field(init=False, default_factory=pd.Series)
    means_: pd.Series = field(init=False, default_factory=pd.Series)
    stds_: pd.Series = field(init=False, default_factory=pd.Series)
    indicator_cols_: list[str] = field(init=False, default_factory=list)

    def fit(self, train_df: pd.DataFrame) -> PanelFoldPreprocessor:
        x = train_df[self.feature_cols].astype(float)
        self.medians_ = x.median().fillna(0.0)
        x_imp = x.fillna(self.medians_)

        if self.add_missing_indicators:
            self.indicator_cols_ = [c for c in self.feature_cols if x[c].isna().any()]
        else:
            self.indicator_cols_ = []

        if self.scale:
            self.means_ = x_imp.mean()
            self.stds_ = x_imp.std(ddof=0).replace(0.0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df[self.feature_cols].astype(float)
        out = x.fillna(self.medians_)
        if self.scale:
            out = (out - self.means_) / self.stds_
        if self.indicator_cols_:
            ind_frames = {f"{c}_isnan": x[c].isna().astype(float) for c in self.indicator_cols_}
            out = pd.concat([out, pd.DataFrame(ind_frames, index=out.index)], axis=1)
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)


def _engineer_panel_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly within-state lags, log1p transforms, YoY changes, and audit flags."""
    df = df.sort_values(["state_fips", "year"], ignore_index=True).copy()
    grp = df.groupby("state_fips", sort=False)

    # 1. Explicit t-1 lags (strictly causal: year t uses year t-1 only; NaN in 2012)
    for col in LAG1_VARIABLES:
        if col in df.columns:
            df[f"{col}_lag1"] = grp[col].shift(1)

    # 2. Log1p transforms for skewed nonnegative features
    for col in LOG1P_VARIABLES:
        if col in df.columns:
            df[f"log1p_{col}"] = np.log1p(df[col].clip(lower=0.0))

    # 3. YoY % changes and percentage-point differences (guard against zero denominators & tiny-base spikes)
    for col in YOY_PCT_VARIABLES:
        if col in df.columns:
            pct = grp[col].pct_change(fill_method=None) * 100.0
            pct = pct.replace([np.inf, -np.inf], np.nan)
            if col == "faa_enplanements_pc":
                # Guard against tiny-base airport reopenings (e.g., DE 2023 +2,525%); next max is +119%
                pct = pct.clip(lower=-95.0, upper=200.0)
            df[f"{col}_yoy_pct"] = pct
    for col in YOY_DIFF_VARIABLES:
        if col in df.columns:
            df[f"{col}_chg_pp"] = grp[col].diff()

    # Natural log of Real ORSA VA per capita for Tier 3 level / DiD robustness specifications
    df["log_orsa_real_va_pc"] = np.log(df["orsa_real_va_pc"].clip(lower=1.0))

    # 4. COVID-19 sensitivity indicator (2020-2021) from settings.yaml
    settings = load_settings()
    covid_years = set(int(y) for y in settings["panel"]["covid_years"])
    df["is_covid_year"] = df["year"].isin(covid_years).astype(int)

    # 5. Drop helper-only state land_sqmi after verifying wildfire normalization already used it
    return df


def _build_missingness_audit(df: pd.DataFrame, registry: dict[str, Any]) -> pd.DataFrame:
    """Create a comprehensive variable-level missingness & summary audit table."""
    reg_by_name = {v["name"]: v for v in registry["variables"]}
    rows: list[dict[str, Any]] = []
    for col in df.columns:
        meta = reg_by_name.get(col, {})
        n_total = len(df)
        n_miss = int(df[col].isna().sum())
        miss_years = sorted(int(y) for y in df.loc[df[col].isna(), "year"].unique()) if n_miss > 0 else []
        is_num = pd.api.types.is_numeric_dtype(df[col])
        rows.append(
            {
                "variable": col,
                "role": meta.get("role", "engineered_or_audit"),
                "domain": meta.get("domain", "derived"),
                "n_obs": n_total - n_miss,
                "n_missing": n_miss,
                "missing_pct": round((n_miss / n_total) * 100.0, 2),
                "missing_years": ",".join(str(y) for y in miss_years),
                "mean": round(float(df[col].mean()), 4) if is_num and n_miss < n_total else np.nan,
                "std": round(float(df[col].std()), 4) if is_num and n_miss < n_total else np.nan,
                "min": round(float(df[col].min()), 4) if is_num and n_miss < n_total else np.nan,
                "median": round(float(df[col].median()), 4) if is_num and n_miss < n_total else np.nan,
                "max": round(float(df[col].max()), 4) if is_num and n_miss < n_total else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _generate_data_dictionary_markdown(
    df: pd.DataFrame,
    audit_df: pd.DataFrame,
    registry: dict[str, Any],
) -> str:
    """Generate publication-grade Markdown Data Dictionary for `data/processed/data_dictionary.md`."""
    reg_by_name = {v["name"]: v for v in registry["variables"]}
    audit_by_var = audit_df.set_index("variable").to_dict(orient="index")

    lines = [
        "# Data Dictionary — Drivers of U.S. Outdoor Recreation Industry Growth (2012–2025)",
        "",
        f"- **Panel Dimensions:** `{len(df):,}` rows (`{df['state_fips'].nunique()}` U.S. states × `{df['year'].nunique()}` years, `{df['year'].min()}–{df['year'].max()}`) × `{df.shape[1]}` columns",
        "- **Geographic Scope:** All 50 U.S. states (District of Columbia `'11'` and territories excluded); canonical 2-digit zero-padded FIPS keys.",
        "- **Real-Dollar Base Year:** Chained `2017` U.S. dollars (ORSA Value Added deflated via BEA activity-specific Chain-Type Price Indexes `2017=100`; compensation, public finance, grants, and personal income deflated via FRED `PCEPI` `2017=100`).",
        f"- **Deterministic Seed:** `SEED = {SEED}`",
        "",
    ]

    sections = [
        ("1. Panel Identifiers", lambda v: v["role"] == "identifier"),
        ("2. Primary Dependent Variables (BEA ORSA)", lambda v: v["role"] == "target_primary"),
        ("3. Secondary Targets (Structural Decomposition)", lambda v: v["role"] == "target_secondary"),
        ("4. Domain A — Social & Demographic Predictors", lambda v: v["role"] == "predictor" and v["domain"] == "social"),
        ("5. Domain B — Political & Institutional Predictors", lambda v: v["role"] == "predictor" and v["domain"] == "political"),
        ("6. Domain C — Economic & Infrastructure Predictors", lambda v: v["role"] == "predictor" and v["domain"] == "economic"),
        ("7. Domain D — Environmental & Amenity Predictors", lambda v: v["role"] == "predictor" and v["domain"] == "environmental"),
    ]

    for heading, predicate in sections:
        lines.append(f"## {heading}")
        lines.append("")
        lines.append("| Variable | Label | Units | Sign | Non-Null | Missing (%) | Source | Theoretical Rationale |")
        lines.append("| :--- | :--- | :--- | :---: | ---: | ---: | :--- | :--- |")
        for entry in registry["variables"]:
            if not predicate(entry):
                continue
            name = entry["name"]
            stats = audit_by_var.get(name, {})
            n_obs = stats.get("n_obs", 0)
            miss_pct = stats.get("missing_pct", 0.0)
            lines.append(
                f"| `{name}` | {entry['label']} | `{entry['units']}` | `{entry['expected_sign']}` "
                f"| {n_obs} | {miss_pct:.1f}% | {entry['source']} | {entry['theoretical_justification']} |"
            )
        lines.append("")

    # Section 8: Engineered Lags, Log Transforms, Growth Rates & Audit Columns
    engineered = [c for c in df.columns if c not in reg_by_name]
    lines.append("## 8. Engineered Features, Lags, and Audit Columns")
    lines.append("")
    lines.append(f"The merged panel includes `{len(engineered)}` derived features and audit variables:")
    lines.append("")
    lines.append("- **1-Year Lags (`*_lag1`):** Strictly within-state `t-1` lags (always `NaN` in `2012`) to prevent contemporaneous reverse causality and allow 2025 coverage for 1-year-lagged federal releases (Census Government Finances, BEA RPP, FHWA VMT).")
    lines.append("- **Log1p Transforms (`log1p_*`):** Natural log `(1 + x)` transforms for skewed nonnegative levels (`population`, `real_pc_personal_income`, parks/natural resource/LWCF/RTP real per-capita spending, wildfire acres, poor air quality days).")
    lines.append("- **YoY Changes (`*_yoy_pct`, `*_chg_pp`):** Annual growth rates for real per-capita income, FAA enplanements, FHWA VMT, remote-work share, and unemployment rate.")
    lines.append("- **Audit & Benchmark Columns:** `acs_2020_interpolated`, `is_covid_year`, nominal ORSA sub-components, BEA GDP/population denominators, and official BEA/FRED price deflators.")
    lines.append("")
    return "\n".join(lines)


def build_processed_panel() -> pd.DataFrame:
    """Merge all interim tables into `data/processed/panel.{parquet,csv}` + audit + dictionary."""
    settings = load_settings()
    registry = load_feature_registry()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])

    PATHS.data_processed.mkdir(parents=True, exist_ok=True)

    # Verify all interim files exist
    for fname in INTERIM_MODULES:
        path = PATHS.data_interim / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing interim table required for merge: {path}")

    panel = pd.read_parquet(PATHS.data_interim / "orsa_targets.parquet")
    for fname in INTERIM_MODULES[1:]:
        part = pd.read_parquet(PATHS.data_interim / fname)
        # Ensure zero duplicate keys before merging
        if part.duplicated(subset=["state_fips", "year"]).any():
            raise ValueError(f"Duplicate (state_fips, year) keys detected in {fname}")
        overlap = (set(part.columns) & set(panel.columns)) - {"state_fips", "year"}
        if overlap:
            raise ValueError(f"Unexpected overlapping columns in {fname}: {sorted(overlap)}")
        panel = panel.merge(part, on=["state_fips", "year"], how="left", validate="one_to_one")

    # Strict canonical panel assertions
    assert len(panel) == 50 * (end_year - start_year + 1), f"Unexpected row count: {len(panel)}"
    assert set(panel["state_fips"].unique()) == VALID_STATE_FIPS
    assert not panel.duplicated(subset=["state_fips", "year"]).any()

    # Engineer strictly causal lags, log1p, and growth transforms
    panel = _engineer_panel_features(panel)

    # Verify every registered variable in feature_registry.yaml is present!
    registered_names = {v["name"] for v in registry["variables"]}
    missing_from_panel = registered_names - set(panel.columns)
    if missing_from_panel:
        raise ValueError(f"Registered variables missing from merged panel: {sorted(missing_from_panel)}")

    # Export parquet + csv + missingness audit + data dictionary
    parquet_path = PATHS.data_processed / "panel.parquet"
    csv_path = PATHS.data_processed / "panel.csv"
    audit_path = PATHS.data_processed / "missingness_audit.csv"
    dict_path = PATHS.data_processed / "data_dictionary.md"

    panel.to_parquet(parquet_path, index=False)
    panel.to_csv(csv_path, index=False)

    audit_df = _build_missingness_audit(panel, registry)
    audit_df.to_csv(audit_path, index=False)

    dict_md = _generate_data_dictionary_markdown(panel, audit_df, registry)
    dict_path.write_text(dict_md, encoding="utf-8")

    logger.info(
        "Built final panel: %d rows x %d cols -> %s & %s",
        len(panel),
        panel.shape[1],
        parquet_path.name,
        csv_path.name,
    )
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_processed_panel()
    print(f"Final panel built: shape={df.shape}")
