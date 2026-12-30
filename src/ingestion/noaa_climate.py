"""NOAA Climate Anomalies & U.S. Drought Monitor (USDM) Ingestion Pipeline (2012–2025).

Ingests state-year climate & drought predictors across all 50 U.S. states:
1. NOAA NCEI nClimDiv Statewide Bulk Archives (48 CONUS + Alaska, 1991–2025) &
   NOAA Climate at a Glance Statewide CSV (Hawaii code 51, 1991–2025):
   - ``temp_mean_f``: Annual mean temperature (°F)
   - ``temp_anomaly_f``: Annual mean temperature anomaly vs. 1991–2020 normal (°F)
   - ``winter_temp_anomaly_f``: Winter (Dec[t-1]–Feb[t]) temperature anomaly vs. 1991–2020 normal (°F)
   - ``hdd_annual``: Annual Heating Degree Days (base 65°F)
   - ``cdd_annual``: Annual Cooling Degree Days (base 65°F)
   - ``precip_anomaly_pct``: Annual total precipitation % anomaly vs. 1991–2020 normal
   - ``drought_pdsi_mean``: Annual mean monthly Palmer Drought Severity Index (48 CONUS; AK/HI lack nClimDiv PDSI)
2. U.S. Drought Monitor (UNL/NDMC/NOAA/USDA) Open API (all 50 states, 2012–2025):
   - ``usdm_severe_drought_pct``: Annual mean weekly % of state area in D2–D4 (Severe to Exceptional Drought).

Outputs:
- Raw immutable downloads + SHA-256 manifest in ``data/raw/noaa_climate/``
- Cleaned 50-state x 14-year panel at ``data/interim/noaa_climate.parquet``
"""

from __future__ import annotations

import calendar
import io
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PATHS, load_settings
from src.constants import STATES_50, get_states_dataframe
from src.ingestion.http_utils import build_http_session, download_cached, write_manifest

logger = logging.getLogger(__name__)

CLIMDIV_DIR_URL = "https://www.ncei.noaa.gov/pub/data/cirs/climdiv/"
USDM_API_URL = "https://usdmdataservices.unl.edu/api/StateStatistics/GetDroughtSeverityStatisticsByAreaPercent"
NOAA_CAG_MONTHLY_TEMPLATE = (
    "https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/"
    "statewide/time-series/{code}/{param}/1/0/1991-{end_year}.csv"
)

NOAA_CODE_TO_FIPS: dict[str, str] = {
    s.noaa_state_code: s.state_fips for s in STATES_50 if s.noaa_state_code is not None
}

# NOAA nClimDiv fixed-width / whitespace monthly state file prefixes
CLIMDIV_PREFIXES: dict[str, str] = {
    "tmpcst": "tavg",
    "pcpnst": "pcp",
    "hddcst": "hdd",
    "cddcst": "cdd",
    "pdsist": "pdsi",
}


def _discover_climdiv_filenames(session: Any) -> dict[str, str]:
    """Discover the latest dated `climdiv-*st-v1.0.0-YYYYMMDD` filenames on NOAA NCEI."""
    resp = session.get(CLIMDIV_DIR_URL, timeout=30)
    resp.raise_for_status()
    found: dict[str, str] = {}
    for prefix, key in CLIMDIV_PREFIXES.items():
        matches = sorted(set(re.findall(rf"climdiv-{prefix}-v[0-9.]+-[0-9]+", resp.text)))
        if not matches:
            raise FileNotFoundError(f"Could not locate NOAA climdiv file for prefix {prefix}")
        found[key] = matches[-1]
    return found


def _parse_climdiv_monthly(path: Path, metric_name: str, min_year: int = 1990, max_year: int = 2025) -> pd.DataFrame:
    """Parse NOAA nClimDiv statewide ASCII file (SSSD EE YYYY + 12 monthly values).

    Note: In NOAA `climdiv-*st` files, columns 0..2 are the 3-digit state/region code
    ('001'..'048' for CONUS states, '050' for Alaska, '101'..'110' for multi-state regions).
    We match strictly on 3-digit codes starting with '0' so regional aggregates are excluded.
    """
    rows: list[dict[str, Any]] = []
    valid_3digit = {f"0{code}": fips for code, fips in NOAA_CODE_TO_FIPS.items()}
    # NOAA missing-value sentinel values: -99.90 (temp/pdsi), -9.99 (pcp), -9999 (hdd/cdd)
    for line in path.read_text(encoding="latin1").splitlines():
        parts = line.split()
        if len(parts) < 13:
            continue
        code_str = parts[0].zfill(10)
        state_3 = code_str[0:3]
        if state_3 not in valid_3digit:
            continue
        year = int(code_str[6:10])
        if not (min_year <= year <= max_year):
            continue
        fips = valid_3digit[state_3]
        for month_idx in range(1, 13):
            raw_val = float(parts[month_idx])
            if (
                raw_val <= -90.0
                or (metric_name == "pcp" and raw_val < 0.0)
                or (metric_name in ("hdd", "cdd") and (raw_val < 0.0 or raw_val >= 9999.0))
            ):
                val = np.nan
            else:
                val = raw_val
            rows.append({"state_fips": fips, "year": year, "month": month_idx, metric_name: val})
    return pd.DataFrame(rows)


def _fetch_hawaii_cag_monthly(
    session: Any,
    raw_dir: Path,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fetch Hawaii (NOAA code 51, FIPS 15) monthly tavg & pcp from NOAA Climate at a Glance."""
    manifest_entries: list[dict[str, Any]] = []
    hi_frames: list[pd.DataFrame] = []

    for param in ("tavg", "pcp"):
        url = NOAA_CAG_MONTHLY_TEMPLATE.format(code="51", param=param, end_year=end_year)
        dest = raw_dir / f"noaa_cag_hi_{param}_1991_{end_year}.csv"
        manifest_entries.append(download_cached(session, url, dest, timeout=45, force=force))

        # Skip comment lines starting with '#'
        lines = [ln for ln in dest.read_text(encoding="utf-8", errors="ignore").splitlines() if not ln.startswith("#")]
        df_p = pd.read_csv(io.StringIO("\n".join(lines)))
        date_col = df_p.columns[0]
        val_col = df_p.columns[1]
        df_p["date_str"] = df_p[date_col].astype(str).str.strip()
        df_p = df_p[df_p["date_str"].str.fullmatch(r"\d{6}")].copy()
        df_p["state_fips"] = "15"
        df_p["year"] = df_p["date_str"].str.slice(0, 4).astype(int)
        df_p["month"] = df_p["date_str"].str.slice(4, 6).astype(int)
        df_p[param] = pd.to_numeric(df_p[val_col], errors="coerce")
        hi_frames.append(df_p[["state_fips", "year", "month", param]])

    hi = hi_frames[0].merge(hi_frames[1], on=["state_fips", "year", "month"], how="outer")
    # Standard meteorological degree-day approximation for Hawaii (tropical: ~0 HDD, high CDD)
    days_in_mo = hi.apply(lambda r: calendar.monthrange(int(r["year"]), int(r["month"]))[1], axis=1)
    hi["hdd"] = np.maximum(0.0, 65.0 - hi["tavg"]) * days_in_mo
    hi["cdd"] = np.maximum(0.0, hi["tavg"] - 65.0) * days_in_mo
    hi["pdsi"] = np.nan  # NOAA does not publish nClimDiv PDSI for Hawaii
    return hi, manifest_entries


def _fetch_usdm_drought(
    session: Any,
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fetch weekly U.S. Drought Monitor D2–D4 severe drought area % for all 50 states (2012–2025)."""
    manifest_entries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for state in STATES_50:
        dest = raw_dir / f"usdm_{state.state_abbr}_{start_year}_{end_year}.csv"
        params = {
            "aoi": state.state_fips,
            "startdate": f"1/1/{start_year}",
            "enddate": f"12/31/{end_year}",
            "statisticsType": "1",  # Cumulative area %: D2 column = total area in D2 + D3 + D4
        }
        meta = download_cached(
            session,
            USDM_API_URL,
            dest,
            params=params,
            redacted_url=f"{USDM_API_URL}?aoi={state.state_fips}&startdate=1/1/{start_year}&enddate=12/31/{end_year}&statisticsType=1",
            timeout=60,
            force=force,
        )
        manifest_entries.append(meta)

        df_s = pd.read_csv(dest)
        if df_s.empty or "D2" not in df_s.columns:
            continue
        df_s["year"] = df_s["MapDate"].astype(str).str.slice(0, 4).astype(int)
        df_s["d2_plus"] = pd.to_numeric(df_s["D2"], errors="coerce")
        ann = df_s.groupby("year")["d2_plus"].mean()
        for yr, val in ann.items():
            if start_year <= int(yr) <= end_year:
                rows.append({"state_fips": state.state_fips, "year": int(yr), "usdm_severe_drought_pct": float(val)})

    return pd.DataFrame(rows), manifest_entries


def build_noaa_climate_panel(force_download: bool = False) -> pd.DataFrame:
    """Run full NOAA Climate + USDM Drought ingestion pipeline (2012–2025)."""
    settings = load_settings()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])
    norm_start, norm_end = [int(x) for x in settings["apis"]["noaa"]["normal_period"]]

    raw_dir = PATHS.data_raw / "noaa_climate"
    raw_dir.mkdir(parents=True, exist_ok=True)
    PATHS.data_interim.mkdir(parents=True, exist_ok=True)

    session = build_http_session()
    manifest_files: list[dict[str, Any]] = []

    # 1. Discover & download 5 NOAA nClimDiv bulk state files (48 CONUS + Alaska)
    climdiv_names = _discover_climdiv_filenames(session)
    monthly_parts: list[pd.DataFrame] = []
    for metric, fname in climdiv_names.items():
        dest = raw_dir / fname
        manifest_files.append(download_cached(session, f"{CLIMDIV_DIR_URL}{fname}", dest, force=force_download))
        monthly_parts.append(_parse_climdiv_monthly(dest, metric, min_year=norm_start - 1, max_year=end_year))

    monthly = monthly_parts[0]
    for part in monthly_parts[1:]:
        monthly = monthly.merge(part, on=["state_fips", "year", "month"], how="outer")

    # 2. Fetch Hawaii monthly climate series from NOAA Climate at a Glance
    hi_monthly, hi_meta = _fetch_hawaii_cag_monthly(session, raw_dir, end_year, force=force_download)
    manifest_files.extend(hi_meta)
    monthly = pd.concat([monthly, hi_monthly], ignore_index=True).sort_values(
        ["state_fips", "year", "month"], ignore_index=True
    )

    # 3. Compute annual climate metrics & exact 1991–2020 normals
    ann = (
        monthly.groupby(["state_fips", "year"], as_index=False)
        .agg(
            temp_mean_f=("tavg", "mean"),
            precip_annual_in=("pcp", "sum"),
            hdd_annual=("hdd", "sum"),
            cdd_annual=("cdd", "sum"),
            drought_pdsi_mean=("pdsi", "mean"),
            n_hdd=("hdd", "count"),
            n_cdd=("cdd", "count"),
        )
    )
    # Preserve NaN when all 12 months are missing (e.g. Alaska HDD/CDD if absent)
    ann.loc[ann["n_hdd"] == 0, "hdd_annual"] = np.nan
    ann.loc[ann["n_cdd"] == 0, "cdd_annual"] = np.nan
    ann = ann.drop(columns=["n_hdd", "n_cdd"])

    # Fill any state lacking nClimDiv HDD/CDD (e.g., Alaska) via standard 65F monthly degree-day formula
    missing_dd_states = set(ann.loc[ann["hdd_annual"].isna(), "state_fips"].unique())
    if missing_dd_states:
        sub_m = monthly[monthly["state_fips"].isin(missing_dd_states)].copy()
        days_m = sub_m.apply(lambda r: calendar.monthrange(int(r["year"]), int(r["month"]))[1], axis=1)
        sub_m["hdd_est"] = np.maximum(0.0, 65.0 - sub_m["tavg"]) * days_m
        sub_m["cdd_est"] = np.maximum(0.0, sub_m["tavg"] - 65.0) * days_m
        est_ann = sub_m.groupby(["state_fips", "year"], as_index=False)[["hdd_est", "cdd_est"]].sum()
        ann = ann.merge(est_ann, on=["state_fips", "year"], how="left")
        ann["hdd_annual"] = ann["hdd_annual"].fillna(ann["hdd_est"])
        ann["cdd_annual"] = ann["cdd_annual"].fillna(ann["cdd_est"])
        ann = ann.drop(columns=["hdd_est", "cdd_est"])

    normals = (
        ann[(ann["year"] >= norm_start) & (ann["year"] <= norm_end)]
        .groupby("state_fips", as_index=False)
        .agg(temp_normal_f=("temp_mean_f", "mean"), precip_normal_in=("precip_annual_in", "mean"))
    )
    ann = ann.merge(normals, on="state_fips", how="left")
    ann["temp_anomaly_f"] = ann["temp_mean_f"] - ann["temp_normal_f"]
    ann["precip_anomaly_pct"] = ((ann["precip_annual_in"] - ann["precip_normal_in"]) / ann["precip_normal_in"]) * 100.0

    # 4. Winter (Dec[t-1], Jan[t], Feb[t]) temperature anomaly vs. 1991–2020 DJF normal
    winter = monthly[monthly["month"].isin([12, 1, 2])].copy()
    winter["winter_year"] = np.where(winter["month"] == 12, winter["year"] + 1, winter["year"])
    djf = (
        winter.groupby(["state_fips", "winter_year"], as_index=False)["tavg"]
        .mean()
        .rename(columns={"winter_year": "year", "tavg": "winter_temp_f"})
    )
    djf_norm = (
        djf[(djf["year"] >= norm_start) & (djf["year"] <= norm_end)]
        .groupby("state_fips", as_index=False)["winter_temp_f"]
        .mean()
        .rename(columns={"winter_temp_f": "winter_temp_normal_f"})
    )
    djf = djf.merge(djf_norm, on="state_fips", how="left")
    djf["winter_temp_anomaly_f"] = djf["winter_temp_f"] - djf["winter_temp_normal_f"]

    # 5. U.S. Drought Monitor (USDM) severe drought area % (D2-D4) across all 50 states
    usdm_df, usdm_meta = _fetch_usdm_drought(session, raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(usdm_meta)

    write_manifest(
        raw_dir,
        "src/ingestion/noaa_climate.py",
        manifest_files,
        panel_years=[start_year, end_year],
        normal_period=[norm_start, norm_end],
    )

    spine = get_states_dataframe()[["state_fips"]].merge(
        pd.DataFrame({"year": list(range(start_year, end_year + 1))}), how="cross"
    )
    panel = (
        spine.merge(
            ann[
                [
                    "state_fips",
                    "year",
                    "temp_mean_f",
                    "temp_anomaly_f",
                    "hdd_annual",
                    "cdd_annual",
                    "precip_anomaly_pct",
                    "drought_pdsi_mean",
                ]
            ],
            on=["state_fips", "year"],
            how="left",
            validate="one_to_one",
        )
        .merge(djf[["state_fips", "year", "winter_temp_anomaly_f"]], on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(usdm_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .sort_values(["state_fips", "year"], ignore_index=True)
    )

    ordered = [
        "state_fips",
        "year",
        "temp_mean_f",
        "temp_anomaly_f",
        "winter_temp_anomaly_f",
        "hdd_annual",
        "cdd_annual",
        "precip_anomaly_pct",
        "drought_pdsi_mean",
        "usdm_severe_drought_pct",
    ]
    panel = panel[ordered]

    out_path = PATHS.data_interim / "noaa_climate.parquet"
    panel.to_parquet(out_path, index=False)
    logger.info("Saved noaa_climate.parquet (%d rows x %d cols)", len(panel), panel.shape[1])
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_noaa_climate_panel()
    print(f"noaa_climate: shape={df.shape}, nulls=\n{df.isna().sum()}")
    print("\nSummary means:\n", df.drop(columns=["state_fips", "year"]).mean().round(2))
