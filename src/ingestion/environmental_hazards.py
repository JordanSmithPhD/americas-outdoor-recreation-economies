"""Environmental Hazards Ingestion Pipeline: NIFC Wildfire & EPA AQS Air Quality (2012–2025).

Ingests state-year environmental shock & hazard predictors across all 50 U.S. states:
1. National Interagency Fire Center (NIFC) Official ``InFORM_FireOccurrence_Public`` ArcGIS
   FeatureServer (2012–2025, ``IncidentTypeCategory = 'WF'``):
   - Aggregates total wildfire acres burned (``CalculatedAcres``) by Point-of-Origin state
     (``POOState``) and ``CalendarYear``, normalized by Census state land area (sq. miles / 1,000)
     -> ``wildfire_acres_burned_per_1000sqmi``.
2. U.S. EPA Air Quality System (AQS) Pre-Generated Annual Bulk Archives (2012–2025):
   - ``annual_aqi_by_county_{year}.zip``: Computes state-level monitoring-days-weighted mean
     of county Poor Air Quality Days (AQI > 100: Unhealthy for Sensitive Groups + Unhealthy +
     Very Unhealthy + Hazardous days) -> ``poor_air_quality_days``.
   - ``annual_conc_by_monitor_{year}.zip``: Filters PM2.5 FRM/FEM Mass (Parameter Code ``88101``)
     and computes state annual mean concentration (µg/m³) -> ``pm25_annual_mean``.

Outputs:
- Raw immutable downloads + SHA-256 manifest in ``data/raw/environmental_hazards/``
- Cleaned 50-state x 14-year panel at ``data/interim/environmental_hazards.parquet``
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PATHS, load_settings
from src.constants import (
    ABBR_TO_FIPS,
    NAME_TO_FIPS,
    VALID_STATE_FIPS,
    get_states_dataframe,
    normalize_state_fips,
)
from src.ingestion.http_utils import (
    build_http_session,
    download_cached,
    write_manifest,
)

logger = logging.getLogger(__name__)

NIFC_INFORM_QUERY_URL = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
    "InFORM_FireOccurrence_Public/FeatureServer/0/query"
)
EPA_AQI_COUNTY_TEMPLATE = "https://aqs.epa.gov/aqsweb/airdata/annual_aqi_by_county_{year}.zip"
EPA_CONC_MONITOR_TEMPLATE = "https://aqs.epa.gov/aqsweb/airdata/annual_conc_by_monitor_{year}.zip"


def _fetch_nifc_wildfire_acres(
    session: Any,
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Query NIFC InFORM_FireOccurrence_Public for annual wildfire acres burned by state."""
    manifest_entries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    out_stats = json.dumps(
        [
            {"statisticType": "sum", "onStatisticField": "CalculatedAcres", "outStatisticFieldName": "calc_acres"},
            {"statisticType": "sum", "onStatisticField": "IncidentSize", "outStatisticFieldName": "inc_acres"},
            {"statisticType": "count", "onStatisticField": "OBJECTID", "outStatisticFieldName": "n_fires"},
        ]
    )

    for yr in range(start_year, end_year + 1):
        dest = raw_dir / f"nifc_inform_wf_{yr}.json"
        params = {
            "where": f"CalendarYear = {yr} AND IncidentTypeCategory = 'WF'",
            "groupByFieldsForStatistics": "POOState",
            "outStatistics": out_stats,
            "f": "json",
        }
        meta = download_cached(
            session,
            NIFC_INFORM_QUERY_URL,
            dest,
            params=params,
            redacted_url=f"{NIFC_INFORM_QUERY_URL}?where=CalendarYear={yr}+AND+WF&groupBy=POOState",
            timeout=90,
            force=force,
        )
        manifest_entries.append(meta)

        payload = json.loads(dest.read_text(encoding="utf-8"))
        acres_by_fips = {fips: 0.0 for fips in VALID_STATE_FIPS}
        for feat in payload.get("features", []):
            attrs = feat.get("attributes", {})
            raw_st = str(attrs.get("POOState") or "").strip().upper()
            # POOState uses ISO-3166-2 format like 'US-UT' or 'US-CA'
            abbr = raw_st.replace("US-", "")
            if abbr in ABBR_TO_FIPS:
                calc = attrs.get("calc_acres")
                inc = attrs.get("inc_acres")
                val = float(calc) if calc is not None else (float(inc) if inc is not None else 0.0)
                acres_by_fips[ABBR_TO_FIPS[abbr]] += max(0.0, val)

        for fips, acres in acres_by_fips.items():
            rows.append({"state_fips": fips, "year": yr, "wildfire_acres_burned": acres})

    return pd.DataFrame(rows), manifest_entries


def _fetch_epa_aqi_and_pm25(
    session: Any,
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Download EPA AQS annual county AQI & annual monitor PM2.5 ZIPs across 2012–2025."""
    manifest_entries: list[dict[str, Any]] = []
    aqi_rows: list[dict[str, Any]] = []
    pm_rows: list[dict[str, Any]] = []

    for yr in range(start_year, end_year + 1):
        # 1. Annual AQI by County -> Poor Air Quality Days (AQI > 100)
        aqi_url = EPA_AQI_COUNTY_TEMPLATE.format(year=yr)
        aqi_zip = raw_dir / f"annual_aqi_by_county_{yr}.zip"
        manifest_entries.append(download_cached(session, aqi_url, aqi_zip, timeout=90, force=force))

        with zipfile.ZipFile(aqi_zip, "r") as zf:
            csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            df_aqi = pd.read_csv(io.BytesIO(zf.read(csv_name)), low_memory=False)

        df_aqi["state_fips"] = df_aqi["State"].astype(str).str.strip().map(NAME_TO_FIPS)
        df_aqi = df_aqi[df_aqi["state_fips"].isin(VALID_STATE_FIPS)].copy()

        poor_cols = [
            "Unhealthy for Sensitive Groups Days",
            "Unhealthy Days",
            "Very Unhealthy Days",
            "Hazardous Days",
        ]
        for col in poor_cols + ["Days with AQI"]:
            df_aqi[col] = pd.to_numeric(df_aqi[col], errors="coerce").fillna(0.0)

        df_aqi["poor_days"] = df_aqi[poor_cols].sum(axis=1)
        # Annualize partial-year county monitors cleanly by weighting by Days with AQI (min 60 days)
        valid_c = df_aqi[df_aqi["Days with AQI"] >= 60].copy()
        if valid_c.empty:
            valid_c = df_aqi.copy()
        valid_c["poor_days_ann"] = valid_c["poor_days"] * (365.0 / valid_c["Days with AQI"].clip(lower=1.0))

        for fips, grp in valid_c.groupby("state_fips"):
            w = grp["Days with AQI"].to_numpy()
            val = float(np.average(grp["poor_days_ann"].to_numpy(), weights=w)) if w.sum() > 0 else float(grp["poor_days_ann"].mean())
            aqi_rows.append({"state_fips": str(fips), "year": yr, "poor_air_quality_days": val})

        # 2. Annual Concentration by Monitor -> PM2.5 FRM/FEM Mass (Parameter Code 88101)
        conc_url = EPA_CONC_MONITOR_TEMPLATE.format(year=yr)
        conc_zip = raw_dir / f"annual_conc_by_monitor_{yr}.zip"
        manifest_entries.append(download_cached(session, conc_url, conc_zip, timeout=120, force=force))

        with zipfile.ZipFile(conc_zip, "r") as zf:
            csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            use_cols = {
                "State Code",
                "County Code",
                "Site Num",
                "Parameter Code",
                "Pollutant Standard",
                "Event Type",
                "Arithmetic Mean",
                "Observation Percent",
            }
            df_c = pd.read_csv(
                io.BytesIO(zf.read(csv_name)),
                usecols=lambda c, cols=use_cols: c in cols,
                low_memory=False,
            )

        df_c["Parameter Code"] = pd.to_numeric(df_c["Parameter Code"], errors="coerce")
        pm = df_c[df_c["Parameter Code"] == 88101].copy()
        pm["state_fips"] = pm["State Code"].astype(str).map(normalize_state_fips)
        pm = pm[pm["state_fips"].isin(VALID_STATE_FIPS)].copy()
        # Keep rows including wildfire smoke events ('No Events' or 'Events Included', excluding 'Events Excluded')
        if "Event Type" in pm.columns:
            pm = pm[pm["Event Type"].astype(str).str.strip().isin(["No Events", "Events Included"])].copy()
        pm["Arithmetic Mean"] = pd.to_numeric(pm["Arithmetic Mean"], errors="coerce")
        pm["Observation Percent"] = pd.to_numeric(pm["Observation Percent"], errors="coerce").fillna(0.0)
        pm = pm.dropna(subset=["Arithmetic Mean"])
        pm = pm[pm["Observation Percent"] >= 50.0]

        # Deduplicate to one annual reading per unique monitor site (average across overlapping EPA standards)
        site_means = (
            pm.groupby(["state_fips", "County Code", "Site Num"], as_index=False)["Arithmetic Mean"]
            .mean()
        )
        state_pm = site_means.groupby("state_fips")["Arithmetic Mean"].mean()
        for fips, val in state_pm.items():
            pm_rows.append({"state_fips": str(fips), "year": yr, "pm25_annual_mean": float(val)})

    df_aqi_out = pd.DataFrame(aqi_rows)
    df_pm_out = pd.DataFrame(pm_rows)
    merged = df_aqi_out.merge(df_pm_out, on=["state_fips", "year"], how="outer", validate="one_to_one")
    return merged, manifest_entries


def build_environmental_hazards_panel(force_download: bool = False) -> pd.DataFrame:
    """Run full Environmental Hazards (NIFC Wildfire + EPA AQS) ingestion pipeline (2012–2025)."""
    settings = load_settings()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])

    raw_dir = PATHS.data_raw / "environmental_hazards"
    raw_dir.mkdir(parents=True, exist_ok=True)
    PATHS.data_interim.mkdir(parents=True, exist_ok=True)

    # Requires state land_sqmi from environmental_amenities.parquet (run environmental_amenities first!)
    amen_path = PATHS.data_interim / "environmental_amenities.parquet"
    if not amen_path.is_file():
        raise FileNotFoundError(
            f"Missing {amen_path}; run `src.ingestion.environmental_amenities` first for state land_sqmi."
        )
    land_area = (
        pd.read_parquet(amen_path, columns=["state_fips", "land_sqmi"])
        .drop_duplicates(subset=["state_fips"])
    )

    session = build_http_session()
    manifest_files: list[dict[str, Any]] = []

    wf_df, wf_meta = _fetch_nifc_wildfire_acres(session, raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(wf_meta)

    epa_df, epa_meta = _fetch_epa_aqi_and_pm25(session, raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(epa_meta)

    write_manifest(
        raw_dir,
        "src/ingestion/environmental_hazards.py",
        manifest_files,
        panel_years=[start_year, end_year],
    )

    spine = get_states_dataframe()[["state_fips"]].merge(
        pd.DataFrame({"year": list(range(start_year, end_year + 1))}), how="cross"
    )
    panel = (
        spine.merge(wf_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(epa_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(land_area, on="state_fips", how="left", validate="many_to_one")
        .sort_values(["state_fips", "year"], ignore_index=True)
    )

    panel["wildfire_acres_burned_per_1000sqmi"] = panel["wildfire_acres_burned"] / (panel["land_sqmi"] / 1_000.0)

    keep_cols = [
        "state_fips",
        "year",
        "wildfire_acres_burned_per_1000sqmi",
        "poor_air_quality_days",
        "pm25_annual_mean",
    ]
    panel = panel[keep_cols]

    out_path = PATHS.data_interim / "environmental_hazards.parquet"
    panel.to_parquet(out_path, index=False)
    logger.info("Saved environmental_hazards.parquet (%d rows x %d cols)", len(panel), panel.shape[1])
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_environmental_hazards_panel()
    print(f"environmental_hazards: shape={df.shape}, nulls=\n{df.isna().sum()}")
    print("\nSummary means:\n", df.drop(columns=["state_fips", "year"]).mean().round(2))
