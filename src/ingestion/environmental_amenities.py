"""Environmental & Natural Amenity Endowment Ingestion Pipeline (Time-Invariant Baseline).

Ingests natural capital & public land endowment predictors across all 50 U.S. states:
1. USGS Protected Areas Database of the U.S. (PAD-US Vector Analysis Summary Statistics,
   ScienceBase item ``6196b9ffd34eb622f691aca7``):
   - ``public_land_share_pct``: % of state land area managed by Federal, State, Local, Regional,
     or Joint public agencies (capped at [0, 100]).
   - ``nps_usfs_land_share_pct``: % of state land area managed specifically by the National Park
     Service (NPS) and U.S. Forest Service (USFS).
2. U.S. Census Bureau Official State Area Measurements (``state-area.html``):
   - ``total_sqmi``, ``land_sqmi``, ``water_sqmi`` (land_sqmi also used by wildfire normalization).
   - ``water_area_share_pct``: (inland + coastal + Great Lakes + territorial water area / total area) * 100.
3. NOAA Office for Coastal Management:
   - ``has_ocean_or_great_lakes_coast``: Binary indicator for the 30 official U.S. ocean and
     Great Lakes coastal states.

Outputs:
- Raw immutable downloads + SHA-256 manifest in ``data/raw/environmental_amenities/``
- Cleaned 50-state x 14-year panel at ``data/interim/environmental_amenities.parquet``
"""

from __future__ import annotations

import io
import logging
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from src.config import PATHS, load_settings
from src.constants import ABBR_TO_FIPS, NAME_TO_FIPS, VALID_STATE_FIPS, get_states_dataframe
from src.ingestion.http_utils import build_http_session, download_cached, write_manifest

logger = logging.getLogger(__name__)

PADUS_STATS_ZIP_URL = (
    "https://www.sciencebase.gov/catalog/file/get/6196b9ffd34eb622f691aca7"
    "?f=__disk__68%2F05%2F4d%2F68054dda18ccf4e1cfea0b43e5d9fcf06e40ed69"
)
CENSUS_STATE_AREA_URL = "https://www.census.gov/geographies/reference-files/2010/geo/state-area.html"

# Official 30 NOAA Coastal Zone States (23 ocean coastal + 7 additional Great Lakes states; NY/PA have both)
COASTAL_OR_GREAT_LAKES_ABBRS: frozenset[str] = frozenset(
    {
        "AL", "AK", "CA", "CT", "DE", "FL", "GA", "HI", "IL", "IN",
        "LA", "ME", "MD", "MA", "MI", "MN", "MS", "NH", "NJ", "NY",
        "NC", "OH", "OR", "PA", "RI", "SC", "TX", "VA", "WA", "WI",
    }
)

PUBLIC_MANAGER_TYPES: frozenset[str] = frozenset(
    {
        "Federal",
        "State",
        "Local Government",
        "Regional Agency Special District",
        "Joint",
    }
)


def _parse_census_state_area(html_path: Path) -> pd.DataFrame:
    """Parse exact state Total, Land, and Water area (sq. miles) from Census state-area.html."""
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        if len(cells) < 5:
            continue
        st_name = re.sub(r"\s*\d+$", "", cells[0]).strip()
        if st_name not in NAME_TO_FIPS:
            continue
        fips = NAME_TO_FIPS[st_name]
        if fips in seen:
            continue

        # Census table columns: State | Total (sq mi) | Total (sq km) | Land (sq mi) | Land (sq km) | Water (sq mi) | ...
        nums = []
        for c in cells[1:]:
            cleaned = c.replace(",", "").strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
                nums.append(float(cleaned))
        if len(nums) >= 5:
            total_sqmi = nums[0]
            land_sqmi = nums[2]
            water_sqmi = nums[4]
            rows.append(
                {
                    "state_fips": fips,
                    "total_sqmi": total_sqmi,
                    "land_sqmi": land_sqmi,
                    "water_sqmi": water_sqmi,
                    "water_area_share_pct": (water_sqmi / total_sqmi) * 100.0,
                }
            )
            seen.add(fips)

    df = pd.DataFrame(rows)
    if len(df) != 50:
        raise ValueError(f"Expected 50 states from Census state-area.html, parsed {len(df)}")
    return df


def _parse_padus_state_stats(zip_path: Path, area_df: pd.DataFrame) -> pd.DataFrame:
    """Compute state-level public protected land share & NPS+USFS share from USGS PAD-US CSV."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = next(
            n for n in zf.namelist() if "State_Clip_CENSUS2020.csv" in n and n.lower().endswith(".csv")
        )
        raw = pd.read_csv(io.BytesIO(zf.read(csv_name)), low_memory=False)

    raw["state_fips"] = raw["ST_Name"].astype(str).str.strip().map(NAME_TO_FIPS)
    df = raw[raw["state_fips"].isin(VALID_STATE_FIPS)].copy()
    df["acres"] = pd.to_numeric(df["GIS_AcrsDb"], errors="coerce").fillna(0.0)

    pub_acres = (
        df[df["MngTp_Desc"].isin(PUBLIC_MANAGER_TYPES)]
        .groupby("state_fips")["acres"]
        .sum()
    )
    nps_usfs_acres = (
        df[df["MngNm_Desc"].isin({"National Park Service", "Forest Service"})]
        .groupby("state_fips")["acres"]
        .sum()
    )

    out = area_df[["state_fips", "land_sqmi"]].copy()
    out["land_acres"] = out["land_sqmi"] * 640.0
    out["public_acres"] = out["state_fips"].map(pub_acres).fillna(0.0)
    out["nps_usfs_acres"] = out["state_fips"].map(nps_usfs_acres).fillna(0.0)

    out["public_land_share_pct"] = np.clip((out["public_acres"] / out["land_acres"]) * 100.0, 0.0, 100.0)
    out["nps_usfs_land_share_pct"] = np.clip((out["nps_usfs_acres"] / out["land_acres"]) * 100.0, 0.0, 100.0)
    return out[["state_fips", "public_land_share_pct", "nps_usfs_land_share_pct"]]


def build_environmental_amenities_panel(force_download: bool = False) -> pd.DataFrame:
    """Run full Natural Amenity & Public Land Endowment ingestion pipeline."""
    settings = load_settings()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])

    raw_dir = PATHS.data_raw / "environmental_amenities"
    raw_dir.mkdir(parents=True, exist_ok=True)
    PATHS.data_interim.mkdir(parents=True, exist_ok=True)

    session = build_http_session(use_browser_ua=True)
    manifest_files: list[dict[str, Any]] = []

    padus_zip = raw_dir / "PADUS3_0_SummaryStatistics_TabularData_CSV.zip"
    area_html = raw_dir / "census_state_area.html"

    manifest_files.append(download_cached(session, PADUS_STATS_ZIP_URL, padus_zip, timeout=120, force=force_download))
    manifest_files.append(download_cached(session, CENSUS_STATE_AREA_URL, area_html, timeout=60, force=force_download))

    write_manifest(
        raw_dir,
        "src/ingestion/environmental_amenities.py",
        manifest_files,
        panel_years=[start_year, end_year],
    )

    area_df = _parse_census_state_area(area_html)
    padus_df = _parse_padus_state_stats(padus_zip, area_df)

    coastal_fips = {ABBR_TO_FIPS[a] for a in COASTAL_OR_GREAT_LAKES_ABBRS}
    static = (
        get_states_dataframe()[["state_fips"]]
        .merge(padus_df, on="state_fips", how="left", validate="one_to_one")
        .merge(area_df[["state_fips", "land_sqmi", "water_area_share_pct"]], on="state_fips", how="left", validate="one_to_one")
    )
    static["has_ocean_or_great_lakes_coast"] = static["state_fips"].isin(coastal_fips).astype(int)

    # Expand time-invariant natural endowments across the 2012-2025 state-year panel
    panel = static.merge(
        pd.DataFrame({"year": list(range(start_year, end_year + 1))}), how="cross"
    ).sort_values(["state_fips", "year"], ignore_index=True)

    keep_cols = [
        "state_fips",
        "year",
        "public_land_share_pct",
        "nps_usfs_land_share_pct",
        "water_area_share_pct",
        "has_ocean_or_great_lakes_coast",
        "land_sqmi",
    ]
    panel = panel[keep_cols]

    out_path = PATHS.data_interim / "environmental_amenities.parquet"
    panel.to_parquet(out_path, index=False)
    logger.info("Saved environmental_amenities.parquet (%d rows x %d cols)", len(panel), panel.shape[1])
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_environmental_amenities_panel()
    print(f"environmental_amenities: shape={df.shape}, nulls=\n{df.isna().sum()}")
    print("\nTop 5 Public Land Share (%):")
    top5 = df[df["year"] == 2025].nlargest(5, "public_land_share_pct")[
        ["state_fips", "public_land_share_pct", "nps_usfs_land_share_pct", "water_area_share_pct"]
    ]
    print(top5.round(2).to_string(index=False))
