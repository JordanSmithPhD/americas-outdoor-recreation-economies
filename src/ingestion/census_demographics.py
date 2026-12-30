"""U.S. Census Bureau Social, Demographic, and Broadband Ingestion Pipeline (2012–2025).

Ingests state-year predictors for all 50 U.S. states from three authoritative Census sources:
1. Population Estimates Program (PEP) bulk CSVs (2010–2020 & 2020–2025 vintages):
   - ``population`` (July 1 total resident population)
   - ``pop_growth_yoy_pct`` (annual % growth)
   - ``net_domestic_migration_rate`` (net domestic migration per 1,000 midyear residents)
2. American Community Survey (ACS) 1-Year Estimates API (2012–2019, 2021–2025):
   - ``median_age`` (B01002_001E)
   - ``share_age_25_44_pct`` (computed from B01001 sex-by-age cells 25–44 / B01001_001E)
   - ``share_age_65_plus_pct`` (computed from B01001 sex-by-age cells 65+ / B01001_001E)
   - ``pct_bachelors_plus`` (B15003 bachelor's + master's + professional + doctorate / B15003_001E)
   - ``wfh_share_pct`` (B08301_021E / B08301_001E * 100)
   - ``broadband_adoption_pct`` (B28002_004E / B28002_001E * 100; available 2013–2025)
   Note: Standard ACS 1-Year tables were not released for 2020 due to COVID-19 response
   disruptions. Per ``config/settings.yaml``, 2020 values are linearly interpolated between
   2019 and 2021 with an explicit ``acs_2020_interpolated`` audit flag.
3. Decennial Census Urban–Rural Classification (2010 XLS + 2020 DHC API P2_002N/P2_001N):
   - ``urbanization_rate_pct`` (linearly interpolated 2010–2020 and gently extrapolated through 2025,
     bounded to [0, 100]).

Outputs:
- Raw immutable downloads + SHA-256 manifest in ``data/raw/census_demographics/``
- Cleaned 50-state x 14-year panel at ``data/interim/census_demographics.parquet``
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PATHS, get_api_key, load_settings
from src.constants import VALID_STATE_FIPS, get_states_dataframe, normalize_state_fips
from src.ingestion.http_utils import build_http_session, download_cached, write_manifest

logger = logging.getLogger(__name__)

PEP_2010_2020_URL = (
    "https://www2.census.gov/programs-surveys/popest/datasets/2010-2020/national/totals/nst-est2020-alldata.csv"
)
PEP_2020_2025_URL = (
    "https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/state/totals/NST-EST2025-ALLDATA.csv"
)
URBAN_2010_XLS_URL = "https://www2.census.gov/geo/docs/reference/ua/PctUrbanRural_State.xls"

# ACS 1-Year detailed table variables consistent across 2012–2025
AGE_25_44_VARS = [
    "B01001_011E", "B01001_012E", "B01001_013E", "B01001_014E",  # Male 25-44
    "B01001_035E", "B01001_036E", "B01001_037E", "B01001_038E",  # Female 25-44
]
AGE_65_PLUS_VARS = [
    "B01001_020E", "B01001_021E", "B01001_022E", "B01001_023E", "B01001_024E", "B01001_025E",  # Male 65+
    "B01001_044E", "B01001_045E", "B01001_046E", "B01001_047E", "B01001_048E", "B01001_049E",  # Female 65+
]
EDU_BACH_PLUS_VARS = [
    "B15003_022E", "B15003_023E", "B15003_024E", "B15003_025E",
]
CORE_ACS_VARS = (
    ["B01002_001E", "B01001_001E", "B15003_001E", "B08301_001E", "B08301_021E"]
    + AGE_25_44_VARS
    + AGE_65_PLUS_VARS
    + EDU_BACH_PLUS_VARS
)
BROADBAND_ACS_VARS_2013_2015 = ["B28002_001E", "B28002_002E", "B28002_003E"]  # Internet sub minus dial-up alone
BROADBAND_ACS_VARS_2016_PLUS = ["B28002_001E", "B28002_004E"]  # Broadband of any type (re-indexed in 2016)


def _parse_pep_bulk(
    pep_2010_path: Path,
    pep_2020_path: Path,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    """Combine Census PEP 2010–2020 (2011–2019) and 2020–2025 (2020–2025) vintage files."""
    df_10 = pd.read_csv(pep_2010_path, dtype={"STATE": str})
    df_20 = pd.read_csv(pep_2020_path, dtype={"STATE": str})

    rows: list[dict[str, Any]] = []

    def _extract_years(df: pd.DataFrame, years: range) -> None:
        sub = df.copy()
        sub["state_fips"] = sub["STATE"].map(normalize_state_fips)
        sub = sub[sub["state_fips"].isin(VALID_STATE_FIPS)]
        for _, rec in sub.iterrows():
            fips = rec["state_fips"]
            for yr in years:
                pop_col = f"POPESTIMATE{yr}"
                mig_rate_col = f"RDOMESTICMIG{yr}"
                dom_mig_col = f"DOMESTICMIG{yr}"
                if pop_col not in sub.columns:
                    continue
                pop = float(rec[pop_col])
                if mig_rate_col in sub.columns and pd.notna(rec[mig_rate_col]):
                    mig_rate = float(rec[mig_rate_col])
                elif dom_mig_col in sub.columns and pd.notna(rec[dom_mig_col]):
                    mig_rate = (float(rec[dom_mig_col]) / pop) * 1_000.0
                else:
                    mig_rate = np.nan
                rows.append(
                    {
                        "state_fips": fips,
                        "year": yr,
                        "population": pop,
                        "net_domestic_migration_rate": mig_rate,
                    }
                )

    # Pull 2011–2019 from 2010–2020 vintage (include 2011 so 2012 YoY pop growth is exact)
    _extract_years(df_10, range(max(2011, start_year - 1), 2020))
    # Pull 2020–end_year from 2020–2025 vintage
    _extract_years(df_20, range(2020, end_year + 1))

    pep = pd.DataFrame(rows).sort_values(["state_fips", "year"], ignore_index=True)
    # Note: In NST-EST2025, RDOMESTICMIG2020 is the 3-month April-July 2020 figure; replace
    # 2020 net domestic migration rate with full-year 2020 from 2010-2020 vintage for continuity!
    df_10_sub = df_10.copy()
    df_10_sub["state_fips"] = df_10_sub["STATE"].map(normalize_state_fips)
    df_10_sub = df_10_sub[df_10_sub["state_fips"].isin(VALID_STATE_FIPS)]
    if "RDOMESTICMIG2020" in df_10_sub.columns:
        mig_2020_map = df_10_sub.set_index("state_fips")["RDOMESTICMIG2020"].astype(float).to_dict()
        mask_2020 = pep["year"] == 2020
        pep.loc[mask_2020, "net_domestic_migration_rate"] = pep.loc[mask_2020, "state_fips"].map(mig_2020_map)

    pep["pop_growth_yoy_pct"] = pep.groupby("state_fips", sort=False)["population"].pct_change() * 100.0
    return pep[(pep["year"] >= start_year) & (pep["year"] <= end_year)].reset_index(drop=True)


def _fetch_acs1_all_years(
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fetch ACS 1-Year demographic, commuting (WFH), and broadband variables (2012–2025)."""
    session = build_http_session()
    census_key = get_api_key("CENSUS_API_KEY", required=True)
    manifest_entries: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []

    for yr in range(start_year, end_year + 1):
        if yr == 2020:
            # Standard 2020 ACS 1-Year tables were not released; handled cleanly via interpolation below.
            continue

        if yr >= 2025:
            # In ACS 2025, B15003 cell numbering shifted; pull % Bachelor's+ directly from S1501 subject table
            vars_for_year = [v for v in CORE_ACS_VARS if not v.startswith("B15003_")] + BROADBAND_ACS_VARS_2016_PLUS
        elif yr >= 2016:
            vars_for_year = list(CORE_ACS_VARS) + BROADBAND_ACS_VARS_2016_PLUS
        elif yr >= 2013:
            vars_for_year = list(CORE_ACS_VARS) + BROADBAND_ACS_VARS_2013_2015
        else:
            vars_for_year = list(CORE_ACS_VARS)
        url = f"https://api.census.gov/data/{yr}/acs/acs1"
        dest = raw_dir / f"acs1_{yr}.json"

        meta = download_cached(
            session,
            url,
            dest,
            params={"get": ",".join(vars_for_year), "for": "state:*", "key": census_key},
            redacted_url=f"{url}?get={','.join(vars_for_year[:4])},...&for=state:*",
            force=force,
        )
        manifest_entries.append(meta)

        payload = json.loads(dest.read_text(encoding="utf-8"))
        header, body = payload[0], payload[1:]
        df_y = pd.DataFrame(body, columns=header)
        df_y["state_fips"] = df_y["state"].map(normalize_state_fips)
        df_y = df_y[df_y["state_fips"].isin(VALID_STATE_FIPS)].copy()

        for col in vars_for_year:
            df_y[col] = pd.to_numeric(df_y[col], errors="coerce")

        pop_tot = df_y["B01001_001E"]
        age_25_44 = df_y[AGE_25_44_VARS].sum(axis=1)
        age_65_plus = df_y[AGE_65_PLUS_VARS].sum(axis=1)

        if yr >= 2025:
            subj_url = f"https://api.census.gov/data/{yr}/acs/acs1/subject"
            subj_dest = raw_dir / f"acs1_subject_{yr}.json"
            manifest_entries.append(
                download_cached(
                    session,
                    subj_url,
                    subj_dest,
                    params={"get": "S1501_C02_015E", "for": "state:*", "key": census_key},
                    redacted_url=f"{subj_url}?get=S1501_C02_015E&for=state:*",
                    force=force,
                )
            )
            sp = json.loads(subj_dest.read_text(encoding="utf-8"))
            sdf = pd.DataFrame(sp[1:], columns=sp[0])
            sdf["state_fips"] = sdf["state"].map(normalize_state_fips)
            edu_map = sdf.set_index("state_fips")["S1501_C02_015E"].astype(float).to_dict()
            pct_bach = df_y["state_fips"].map(edu_map)
        else:
            edu_bach = df_y[EDU_BACH_PLUS_VARS].sum(axis=1)
            pct_bach = (edu_bach / df_y["B15003_001E"]) * 100.0

        if yr >= 2016:
            broadband_pct = (df_y["B28002_004E"] / df_y["B28002_001E"]) * 100.0
        elif yr >= 2013:
            broadband_pct = ((df_y["B28002_002E"] - df_y["B28002_003E"]) / df_y["B28002_001E"]) * 100.0
        else:
            broadband_pct = np.nan

        out_y = pd.DataFrame(
            {
                "state_fips": df_y["state_fips"],
                "year": yr,
                "median_age": df_y["B01002_001E"],
                "share_age_25_44_pct": (age_25_44 / pop_tot) * 100.0,
                "share_age_65_plus_pct": (age_65_plus / pop_tot) * 100.0,
                "pct_bachelors_plus": pct_bach,
                "wfh_share_pct": (df_y["B08301_021E"] / df_y["B08301_001E"]) * 100.0,
                "broadband_adoption_pct": broadband_pct,
                "acs_2020_interpolated": 0,
            }
        )
        frames.append(out_y)

    acs = pd.concat(frames, ignore_index=True)

    # Create full 50 x year grid and linearly interpolate 2020 (between 2019 and 2021)
    spine = pd.DataFrame({"state_fips": sorted(VALID_STATE_FIPS)}).merge(
        pd.DataFrame({"year": list(range(start_year, end_year + 1))}), how="cross"
    )
    acs = spine.merge(acs, on=["state_fips", "year"], how="left").sort_values(
        ["state_fips", "year"], ignore_index=True
    )
    acs["acs_2020_interpolated"] = (acs["year"] == 2020).astype(int)

    acs_cols = [
        "median_age",
        "share_age_25_44_pct",
        "share_age_65_plus_pct",
        "pct_bachelors_plus",
        "wfh_share_pct",
        "broadband_adoption_pct",
    ]
    for col in acs_cols:
        # Interpolate interior missing 2020 strictly within each state; do NOT backfill 2012 broadband
        # (leave 2012 broadband_adoption_pct explicitly missing for transparent missingness audit!)
        interp = acs.groupby("state_fips", sort=False)[col].transform(
            lambda s: s.interpolate(method="linear", limit_area="inside")
        )
        acs[col] = interp

    return acs, manifest_entries


def _fetch_urbanization_panel(
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Combine 2010 & 2020 Decennial Census urban population shares and interpolate annually."""
    session = build_http_session()
    census_key = get_api_key("CENSUS_API_KEY", required=True)
    manifest_entries: list[dict[str, Any]] = []

    # 2010 Decennial Urban-Rural XLS (or fallback to 2010 SF1 API P002002/P002001 if xlrd absent)
    u2010_json = raw_dir / "decennial_2010_urban.json"
    u2010_url = "https://api.census.gov/data/2010/dec/sf1"
    manifest_entries.append(
        download_cached(
            session,
            u2010_url,
            u2010_json,
            params={"get": "NAME,P002001,P002002", "for": "state:*", "key": census_key},
            redacted_url=f"{u2010_url}?get=NAME,P002001,P002002&for=state:*",
            force=force,
        )
    )
    p10 = json.loads(u2010_json.read_text(encoding="utf-8"))
    df10 = pd.DataFrame(p10[1:], columns=p10[0])
    df10["state_fips"] = df10["state"].map(normalize_state_fips)
    df10 = df10[df10["state_fips"].isin(VALID_STATE_FIPS)]
    urb_2010 = (
        df10.set_index("state_fips")
        .apply(lambda r: (float(r["P002002"]) / float(r["P002001"])) * 100.0, axis=1)
        .to_dict()
    )

    # 2020 Decennial DHC API (P2_002N = Urban population, P2_001N = Total population)
    u2020_json = raw_dir / "decennial_2020_urban.json"
    u2020_url = "https://api.census.gov/data/2020/dec/dhc"
    manifest_entries.append(
        download_cached(
            session,
            u2020_url,
            u2020_json,
            params={"get": "NAME,P2_001N,P2_002N", "for": "state:*", "key": census_key},
            redacted_url=f"{u2020_url}?get=NAME,P2_001N,P2_002N&for=state:*",
            force=force,
        )
    )
    p20 = json.loads(u2020_json.read_text(encoding="utf-8"))
    df20 = pd.DataFrame(p20[1:], columns=p20[0])
    df20["state_fips"] = df20["state"].map(normalize_state_fips)
    df20 = df20[df20["state_fips"].isin(VALID_STATE_FIPS)]
    urb_2020 = (
        df20.set_index("state_fips")
        .apply(lambda r: (float(r["P2_002N"]) / float(r["P2_001N"])) * 100.0, axis=1)
        .to_dict()
    )

    rows: list[dict[str, Any]] = []
    for fips in sorted(VALID_STATE_FIPS):
        u10 = urb_2010[fips]
        u20 = urb_2020[fips]
        annual_slope = (u20 - u10) / 10.0
        for yr in range(start_year, end_year + 1):
            # Linear interpolation 2010-2020, dampened linear extrapolation post-2020 (bounded 0-100)
            if yr <= 2020:
                val = u10 + annual_slope * (yr - 2010)
            else:
                val = u20 + (0.5 * annual_slope) * (yr - 2020)
            rows.append(
                {
                    "state_fips": fips,
                    "year": yr,
                    "urbanization_rate_pct": float(np.clip(val, 0.0, 100.0)),
                }
            )
    return pd.DataFrame(rows), manifest_entries


def build_census_demographics_panel(force_download: bool = False) -> pd.DataFrame:
    """Run complete Census PEP + ACS 1-Year + Decennial Urbanization ingestion."""
    settings = load_settings()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])

    raw_dir = PATHS.data_raw / "census_demographics"
    raw_dir.mkdir(parents=True, exist_ok=True)
    PATHS.data_interim.mkdir(parents=True, exist_ok=True)

    session = build_http_session()
    manifest_files: list[dict[str, Any]] = []

    # 1. Census PEP bulk CSVs
    pep_10_csv = raw_dir / "nst-est2020-alldata.csv"
    pep_20_csv = raw_dir / "NST-EST2025-ALLDATA.csv"
    manifest_files.append(download_cached(session, PEP_2010_2020_URL, pep_10_csv, force=force_download))
    manifest_files.append(download_cached(session, PEP_2020_2025_URL, pep_20_csv, force=force_download))
    pep_df = _parse_pep_bulk(pep_10_csv, pep_20_csv, start_year, end_year)

    # 2. Census ACS 1-Year (2012–2025)
    acs_df, acs_manifest = _fetch_acs1_all_years(raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(acs_manifest)

    # 3. Decennial Urbanization (2010 SF1 + 2020 DHC)
    urb_df, urb_manifest = _fetch_urbanization_panel(raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(urb_manifest)

    write_manifest(
        raw_dir,
        "src/ingestion/census_demographics.py",
        manifest_files,
        panel_years=[start_year, end_year],
    )

    # Merge onto canonical 50-state x year spine
    spine = get_states_dataframe()[["state_fips"]].merge(
        pd.DataFrame({"year": list(range(start_year, end_year + 1))}), how="cross"
    )
    panel = (
        spine.merge(pep_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(acs_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(urb_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .sort_values(["state_fips", "year"], ignore_index=True)
    )

    out_path = PATHS.data_interim / "census_demographics.parquet"
    panel.to_parquet(out_path, index=False)
    logger.info("Saved census_demographics.parquet (%d rows x %d cols)", len(panel), panel.shape[1])
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_census_demographics_panel()
    print(f"census_demographics: shape={df.shape}, nulls=\n{df.isna().sum()}")
