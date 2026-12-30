"""Economic & Cost-of-Living Drivers Ingestion Pipeline (2012–2025).

Ingests state-year economic predictors for all 50 U.S. states:
1. BEA Regional Accounts (via activated ``BEA_API_KEY`` with cached bulk-ZIP backup):
   - ``real_pc_personal_income``: BEA ``SAINC1`` Line 3 deflated to chained 2017 USD via FRED PCEPI.
   - ``non_orsa_real_gdp_yoy_pct``: YoY % growth of ``(state_real_gdp - orsa_real_va)``
     (explicitly excluding ORSA to eliminate mechanical accounting endogeneity).
   - ``rpp_all_items``: BEA Regional Price Parities (``SARPP`` — All items, U.S. = 100).
   - ``rpp_housing``: BEA Regional Price Parities (``SARPP`` — Housing / Rents, U.S. = 100).
2. Bureau of Labor Statistics (BLS) LAUS API v2 (via validated ``BLS_API_KEY``):
   - ``unemployment_rate_pct``: Annual average of monthly seasonally adjusted state unemployment rate
     (series ``LASST{fips}0000000000003``).
3. Federal Housing Finance Agency (FHFA) All-Transactions State HPI (``hpi_master.csv``):
   - ``fhfa_hpi_yoy_pct``: YoY % change in annual-average state Housing Price Index (2012–2025).

Outputs:
- Raw immutable downloads + SHA-256 manifest in ``data/raw/economic_macro/``
- Cleaned 50-state x 14-year panel at ``data/interim/economic_macro.parquet``
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PATHS, get_api_key, load_settings
from src.constants import ABBR_TO_FIPS, VALID_STATE_FIPS, get_states_dataframe, normalize_state_fips
from src.ingestion.http_utils import (
    build_http_session,
    download_cached,
    sha256_file,
    write_manifest,
)

logger = logging.getLogger(__name__)

BEA_API_URL = "https://apps.bea.gov/api/data"
BLS_API_URL = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
FHFA_HPI_URL = "https://www.fhfa.gov/hpi/download/monthly/hpi_master.csv"


def _fetch_bea_table_api(
    session: Any,
    raw_dir: Path,
    table_name: str,
    line_code: str,
    years: list[int],
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Query BEA Regional REST API using activated `BEA_API_KEY` and cache raw JSON."""
    dest = raw_dir / f"bea_{table_name}_line{line_code}.json"
    year_str = ",".join(str(y) for y in years)
    redacted = f"{BEA_API_URL}?method=GetData&DataSetName=Regional&TableName={table_name}&LineCode={line_code}&GeoFips=STATE&Year={year_str}"

    if force or not dest.exists():
        bea_key = get_api_key("BEA_API_KEY", required=True)
        logger.info("Fetching BEA API %s LineCode=%s", table_name, line_code)
        resp = session.get(
            BEA_API_URL,
            params={
                "UserID": bea_key,
                "method": "GetData",
                "DataSetName": "Regional",
                "TableName": table_name,
                "LineCode": line_code,
                "GeoFips": "STATE",
                "Year": year_str,
                "ResultFormat": "JSON",
            },
            timeout=90,
        )
        resp.raise_for_status()
        payload = resp.json()
        # Strip UserID echo before saving to disk so API key is never written into data/raw!
        req_params = payload.get("BEAAPI", {}).get("Request", {}).get("RequestParam", [])
        for p in req_params:
            if str(p.get("ParameterName", "")).upper() == "USERID":
                p["ParameterValue"] = "REDACTED"
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload = json.loads(dest.read_text(encoding="utf-8"))
    results = payload.get("BEAAPI", {}).get("Results", {})
    if "Error" in results:
        raise RuntimeError(f"BEA API error for {table_name}: {results['Error']}")

    data_rows = results.get("Data", [])
    df = pd.DataFrame(data_rows)
    if df.empty:
        raise ValueError(f"Empty BEA API response for {table_name} LineCode={line_code}")

    df["state_fips"] = df["GeoFips"].astype(str).map(normalize_state_fips)
    df = df[df["state_fips"].isin(VALID_STATE_FIPS)].copy()
    df["year"] = pd.to_numeric(df["TimePeriod"], errors="coerce").astype("Int64")
    df["value"] = pd.to_numeric(df["DataValue"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)

    meta = {
        "filename": dest.name,
        "source_url": redacted,
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }
    return df[["state_fips", "year", "Code", "value"]], meta


def _fetch_bea_sarpp_lines(
    session: Any,
    raw_dir: Path,
    years: list[int],
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fetch BEA SARPP (All items + Housing/Rents) via BEA API after inspecting line descriptions."""
    meta_list: list[dict[str, Any]] = []
    # Check LineCode catalog for SARPP so housing/rents code is discovered dynamically
    line_meta_dest = raw_dir / "bea_SARPP_linecodes.json"
    if force or not line_meta_dest.exists():
        bea_key = get_api_key("BEA_API_KEY", required=True)
        resp = session.get(
            BEA_API_URL,
            params={
                "UserID": bea_key,
                "method": "GetParameterValuesFiltered",
                "DataSetName": "Regional",
                "TargetParameter": "LineCode",
                "TableName": "SARPP",
                "ResultFormat": "JSON",
            },
            timeout=60,
        )
        resp.raise_for_status()
        payload = resp.json()
        for p in payload.get("BEAAPI", {}).get("Request", {}).get("RequestParam", []):
            if str(p.get("ParameterName", "")).upper() == "USERID":
                p["ParameterValue"] = "REDACTED"
        line_meta_dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    line_payload = json.loads(line_meta_dest.read_text(encoding="utf-8"))
    param_vals = line_payload.get("BEAAPI", {}).get("Results", {}).get("ParamValue", [])
    all_items_code = "1"
    housing_code = "3"
    for item in param_vals:
        desc = str(item.get("Desc", "")).lower()
        key = str(item.get("Key", "")).strip()
        if "all items" in desc:
            all_items_code = key
        elif "housing" in desc or "rents" in desc:
            housing_code = key

    df_all, m_all = _fetch_bea_table_api(session, raw_dir, "SARPP", all_items_code, years, force=force)
    df_hous, m_hous = _fetch_bea_table_api(session, raw_dir, "SARPP", housing_code, years, force=force)
    meta_list.extend([m_all, m_hous])

    df_all = df_all.rename(columns={"value": "rpp_all_items"})[["state_fips", "year", "rpp_all_items"]]
    df_hous = df_hous.rename(columns={"value": "rpp_housing"})[["state_fips", "year", "rpp_housing"]]
    merged = df_all.merge(df_hous, on=["state_fips", "year"], how="outer", validate="one_to_one")
    return merged, meta_list


def _fetch_bls_laus_unemployment(
    session: Any,
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch 50-state monthly LAUS unemployment rates (2012–2025) via BLS API v2."""
    dest = raw_dir / f"bls_laus_{start_year}_{end_year}.json"
    series_ids = [f"LASST{fips}0000000000003" for fips in sorted(VALID_STATE_FIPS)]

    if force or not dest.exists():
        bls_key = get_api_key("BLS_API_KEY", required=True)
        logger.info("Fetching BLS LAUS API v2 (50 states, %d-%d)", start_year, end_year)
        resp = session.post(
            BLS_API_URL,
            json={
                "seriesid": series_ids,
                "startyear": str(start_year),
                "endyear": str(end_year),
                "registrationkey": bls_key,
            },
            timeout=90,
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("status") != "REQUEST_SUCCEEDED":
            raise RuntimeError(f"BLS API v2 error: {payload.get('status')} - {payload.get('message')}")
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload = json.loads(dest.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for series in payload.get("Results", {}).get("series", []):
        sid = series["seriesID"]
        fips = sid[5:7]
        if fips not in VALID_STATE_FIPS:
            continue
        for obs in series.get("data", []):
            period = str(obs.get("period", ""))
            if period.startswith("M") and period != "M13":
                val = pd.to_numeric(obs.get("value"), errors="coerce")
                if pd.notna(val):
                    rows.append({"state_fips": fips, "year": int(obs["year"]), "ur": float(val)})

    df = (
        pd.DataFrame(rows)
        .groupby(["state_fips", "year"], as_index=False)["ur"]
        .mean()
        .rename(columns={"ur": "unemployment_rate_pct"})
    )
    meta = {
        "filename": dest.name,
        "source_url": f"{BLS_API_URL}#LASST{{fips}}0000000000003_{start_year}_{end_year}",
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }
    return df, meta


def _fetch_fhfa_hpi(
    session: Any,
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download FHFA HPI master CSV and compute state annual-average All-Transactions HPI YoY %."""
    dest = raw_dir / "fhfa_hpi_master.csv"
    meta = download_cached(session, FHFA_HPI_URL, dest, timeout=120, force=force)

    raw = pd.read_csv(dest, low_memory=False)
    sub = raw[
        (raw["hpi_type"] == "traditional")
        & (raw["hpi_flavor"] == "all-transactions")
        & (raw["level"] == "State")
        & (raw["frequency"] == "quarterly")
    ].copy()
    sub["state_fips"] = sub["place_id"].astype(str).str.strip().str.upper().map(ABBR_TO_FIPS)
    sub = sub[sub["state_fips"].isin(VALID_STATE_FIPS)].copy()
    sub["year"] = pd.to_numeric(sub["yr"], errors="coerce").astype(int)
    sub["index_nsa"] = pd.to_numeric(sub["index_nsa"], errors="coerce")
    sub = sub[(sub["year"] >= start_year - 1) & (sub["year"] <= end_year)]

    ann = (
        sub.groupby(["state_fips", "year"], as_index=False)["index_nsa"]
        .mean()
        .sort_values(["state_fips", "year"], ignore_index=True)
    )
    ann["fhfa_hpi_yoy_pct"] = ann.groupby("state_fips", sort=False)["index_nsa"].pct_change() * 100.0
    ann = ann[(ann["year"] >= start_year) & (ann["year"] <= end_year)][["state_fips", "year", "fhfa_hpi_yoy_pct"]]
    return ann.reset_index(drop=True), meta


def build_economic_macro_panel(force_download: bool = False) -> pd.DataFrame:
    """Run full Economic & Cost-of-Living drivers ingestion pipeline (2012–2025)."""
    settings = load_settings()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])
    years = list(range(start_year, end_year + 1))

    raw_dir = PATHS.data_raw / "economic_macro"
    raw_dir.mkdir(parents=True, exist_ok=True)
    PATHS.data_interim.mkdir(parents=True, exist_ok=True)

    session = build_http_session()
    manifest_files: list[dict[str, Any]] = []

    # 1. BEA SAINC1 Line 3 (Nominal Per-Capita Personal Income) via activated BEA API
    pcpi_df, pcpi_meta = _fetch_bea_table_api(session, raw_dir, "SAINC1", "3", years, force=force_download)
    pcpi_df = pcpi_df.rename(columns={"value": "nominal_pc_personal_income"})[
        ["state_fips", "year", "nominal_pc_personal_income"]
    ]
    manifest_files.append(pcpi_meta)

    # 2. BEA SARPP (All items + Housing/Rents) via activated BEA API
    rpp_df, rpp_meta = _fetch_bea_sarpp_lines(session, raw_dir, years, force=force_download)
    manifest_files.extend(rpp_meta)

    # 3. BLS LAUS State Unemployment Rate via validated BLS API v2
    ur_df, ur_meta = _fetch_bls_laus_unemployment(session, raw_dir, start_year, end_year, force=force_download)
    manifest_files.append(ur_meta)

    # 4. FHFA HPI State All-Transactions YoY %
    hpi_df, hpi_meta = _fetch_fhfa_hpi(session, raw_dir, start_year, end_year, force=force_download)
    manifest_files.append(hpi_meta)

    write_manifest(
        raw_dir,
        "src/ingestion/economic_macro.py",
        manifest_files,
        panel_years=[start_year, end_year],
    )

    # 5. Non-ORSA Real GDP YoY Growth & PCEPI Deflator from verified Step 2 target panel
    orsa_ref = pd.read_parquet(
        PATHS.data_interim / "orsa_targets.parquet",
        columns=["state_fips", "year", "state_real_gdp", "orsa_real_va", "pcepi_2017_base"],
    ).sort_values(["state_fips", "year"], ignore_index=True)
    orsa_ref["non_orsa_real_gdp"] = orsa_ref["state_real_gdp"] - orsa_ref["orsa_real_va"]
    orsa_ref["non_orsa_real_gdp_yoy_pct"] = (
        orsa_ref.groupby("state_fips", sort=False)["non_orsa_real_gdp"].pct_change() * 100.0
    )

    spine = get_states_dataframe()[["state_fips"]].merge(pd.DataFrame({"year": years}), how="cross")
    panel = (
        spine.merge(orsa_ref[["state_fips", "year", "non_orsa_real_gdp_yoy_pct", "pcepi_2017_base"]], on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(pcpi_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(rpp_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(ur_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(hpi_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .sort_values(["state_fips", "year"], ignore_index=True)
    )

    panel["real_pc_personal_income"] = panel["nominal_pc_personal_income"] / (panel["pcepi_2017_base"] / 100.0)

    keep_cols = [
        "state_fips",
        "year",
        "real_pc_personal_income",
        "non_orsa_real_gdp_yoy_pct",
        "unemployment_rate_pct",
        "fhfa_hpi_yoy_pct",
        "rpp_all_items",
        "rpp_housing",
    ]
    panel = panel[keep_cols]

    out_path = PATHS.data_interim / "economic_macro.parquet"
    panel.to_parquet(out_path, index=False)
    logger.info("Saved economic_macro.parquet (%d rows x %d cols)", len(panel), panel.shape[1])
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_economic_macro_panel()
    print(f"economic_macro: shape={df.shape}, nulls=\n{df.isna().sum()}")
    print("\nSummary means:\n", df.drop(columns=["state_fips", "year"]).mean().round(3))
