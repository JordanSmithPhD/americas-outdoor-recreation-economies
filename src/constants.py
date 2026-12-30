"""Canonical geographic crosswalks and institutional registries for the 50-state panel.

Provides:
- ``STATES_50``: Exact 50-state FIPS, USPS abbreviation, official name, BEA Economic
  Region (8 regions for Spatial-Block CV), and NOAA nClimDiv state codes.
- ``STATE_OOR_REGISTRY``: Verified registry of U.S. State Offices of Outdoor Recreation
  (Confluence of States & Outdoor Recreation Roundtable tracking through 2026).
- Helpers for strict FIPS normalization and building the annual State OOR panel.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class StateInfo:
    """Canonical metadata for a single U.S. state."""

    state_fips: str
    state_abbr: str
    state_name: str
    bea_region: str
    noaa_state_code: str | None  # nClimDiv 01-48 (CONUS), 50 (AK), None (HI uses GHCN/PRISM)


# Official 50 U.S. states (District of Columbia "11" and territories explicitly excluded)
STATES_50: tuple[StateInfo, ...] = (
    StateInfo("01", "AL", "Alabama", "Southeast", "01"),
    StateInfo("02", "AK", "Alaska", "Far West", "50"),
    StateInfo("04", "AZ", "Arizona", "Southwest", "02"),
    StateInfo("05", "AR", "Arkansas", "Southeast", "03"),
    StateInfo("06", "CA", "California", "Far West", "04"),
    StateInfo("08", "CO", "Colorado", "Rocky Mountain", "05"),
    StateInfo("09", "CT", "Connecticut", "New England", "06"),
    StateInfo("10", "DE", "Delaware", "Mideast", "07"),
    StateInfo("12", "FL", "Florida", "Southeast", "08"),
    StateInfo("13", "GA", "Georgia", "Southeast", "09"),
    StateInfo("15", "HI", "Hawaii", "Far West", "51"),
    StateInfo("16", "ID", "Idaho", "Rocky Mountain", "10"),
    StateInfo("17", "IL", "Illinois", "Great Lakes", "11"),
    StateInfo("18", "IN", "Indiana", "Great Lakes", "12"),
    StateInfo("19", "IA", "Iowa", "Plains", "13"),
    StateInfo("20", "KS", "Kansas", "Plains", "14"),
    StateInfo("21", "KY", "Kentucky", "Southeast", "15"),
    StateInfo("22", "LA", "Louisiana", "Southeast", "16"),
    StateInfo("23", "ME", "Maine", "New England", "17"),
    StateInfo("24", "MD", "Maryland", "Mideast", "18"),
    StateInfo("25", "MA", "Massachusetts", "New England", "19"),
    StateInfo("26", "MI", "Michigan", "Great Lakes", "20"),
    StateInfo("27", "MN", "Minnesota", "Plains", "21"),
    StateInfo("28", "MS", "Mississippi", "Southeast", "22"),
    StateInfo("29", "MO", "Missouri", "Plains", "23"),
    StateInfo("30", "MT", "Montana", "Rocky Mountain", "24"),
    StateInfo("31", "NE", "Nebraska", "Plains", "25"),
    StateInfo("32", "NV", "Nevada", "Far West", "26"),
    StateInfo("33", "NH", "New Hampshire", "New England", "27"),
    StateInfo("34", "NJ", "New Jersey", "Mideast", "28"),
    StateInfo("35", "NM", "New Mexico", "Southwest", "29"),
    StateInfo("36", "NY", "New York", "Mideast", "30"),
    StateInfo("37", "NC", "North Carolina", "Southeast", "31"),
    StateInfo("38", "ND", "North Dakota", "Plains", "32"),
    StateInfo("39", "OH", "Ohio", "Great Lakes", "33"),
    StateInfo("40", "OK", "Oklahoma", "Southwest", "34"),
    StateInfo("41", "OR", "Oregon", "Far West", "35"),
    StateInfo("42", "PA", "Pennsylvania", "Mideast", "36"),
    StateInfo("44", "RI", "Rhode Island", "New England", "37"),
    StateInfo("45", "SC", "South Carolina", "Southeast", "38"),
    StateInfo("46", "SD", "South Dakota", "Plains", "39"),
    StateInfo("47", "TN", "Tennessee", "Southeast", "40"),
    StateInfo("48", "TX", "Texas", "Southwest", "41"),
    StateInfo("49", "UT", "Utah", "Rocky Mountain", "42"),
    StateInfo("50", "VT", "Vermont", "New England", "43"),
    StateInfo("51", "VA", "Virginia", "Southeast", "44"),
    StateInfo("53", "WA", "Washington", "Far West", "45"),
    StateInfo("54", "WV", "West Virginia", "Southeast", "46"),
    StateInfo("55", "WI", "Wisconsin", "Great Lakes", "47"),
    StateInfo("56", "WY", "Wyoming", "Rocky Mountain", "48"),
)

BEA_REGIONS: tuple[str, ...] = (
    "New England",
    "Mideast",
    "Great Lakes",
    "Plains",
    "Southeast",
    "Southwest",
    "Rocky Mountain",
    "Far West",
)

VALID_STATE_FIPS: frozenset[str] = frozenset(s.state_fips for s in STATES_50)
FIPS_TO_ABBR: dict[str, str] = {s.state_fips: s.state_abbr for s in STATES_50}
ABBR_TO_FIPS: dict[str, str] = {s.state_abbr: s.state_fips for s in STATES_50}
NAME_TO_FIPS: dict[str, str] = {s.state_name: s.state_fips for s in STATES_50}
FIPS_TO_NAME: dict[str, str] = {s.state_fips: s.state_name for s in STATES_50}
FIPS_TO_BEA_REGION: dict[str, str] = {s.state_fips: s.bea_region for s in STATES_50}


def normalize_state_fips(value: str | int) -> str:
    """Normalize a state FIPS input (2-digit, integer, or 5-digit BEA GeoFips like '49000')."""
    raw = str(value).strip()
    if raw.endswith(".0"):
        raw = raw[:-2]
    if len(raw) == 5 and raw.endswith("000"):
        raw = raw[:2]
    return raw.zfill(2)


def get_states_dataframe() -> pd.DataFrame:
    """Return canonical 50-state crosswalk as a DataFrame sorted by ``state_fips``."""
    return pd.DataFrame(
        [
            {
                "state_fips": s.state_fips,
                "state_abbr": s.state_abbr,
                "state_name": s.state_name,
                "bea_region": s.bea_region,
                "noaa_state_code": s.noaa_state_code,
            }
            for s in STATES_50
        ]
    ).sort_values("state_fips", ignore_index=True)


@dataclass(frozen=True)
class StateOORRecord:
    """Metadata for a formal State Office of Outdoor Recreation (OOR)."""

    state_abbr: str
    established_year: int
    office_name: str
    notes: str = ""


# Verified State Offices of Outdoor Recreation (Confluence of States & ORR through Nov 2026).
# 24 offices active within the 2012-2025 ORSA panel window; IA (June 2026) and KY (Nov 2026)
# are included with established_year=2026 for completeness and forward extensibility.
STATE_OOR_REGISTRY: tuple[StateOORRecord, ...] = (
    StateOORRecord("UT", 2013, "Utah Division of Outdoor Recreation", "First state OOR in U.S."),
    StateOORRecord("CO", 2015, "Colorado Outdoor Recreation Industry Office"),
    StateOORRecord("WA", 2015, "Washington Governor's Office of Outdoor Recreation"),
    StateOORRecord("MT", 2017, "Montana Office of Outdoor Recreation"),
    StateOORRecord("NC", 2017, "North Carolina Outdoor Recreation Industry Office"),
    StateOORRecord("OR", 2017, "Oregon Office of Outdoor Recreation", "Authorized via HB 3350"),
    StateOORRecord("VT", 2017, "Vermont Outdoor Recreation Economic Collaborative (VOREC)"),
    StateOORRecord("ME", 2018, "Maine Office of Outdoor Recreation", "Created 2018; permanent 2019"),
    StateOORRecord("WY", 2018, "Wyoming Office of Outdoor Recreation"),
    StateOORRecord("MI", 2019, "Michigan Office of Outdoor Recreation Industry"),
    StateOORRecord("NH", 2019, "New Hampshire Office of Outdoor Recreation Industry Development"),
    StateOORRecord("NV", 2019, "Nevada Division of Outdoor Recreation"),
    StateOORRecord("NM", 2019, "New Mexico Outdoor Recreation Division"),
    StateOORRecord("VA", 2019, "Virginia Office of Outdoor Recreation"),
    StateOORRecord("WI", 2019, "Wisconsin Office of Outdoor Recreation"),
    StateOORRecord("AR", 2021, "Arkansas Office of Outdoor Recreation"),
    StateOORRecord("MD", 2022, "Maryland Office of Outdoor Recreation"),
    StateOORRecord("MA", 2022, "Massachusetts Office of Outdoor Recreation"),
    StateOORRecord("MN", 2023, "Minnesota Outdoor Recreation Industry Partnership"),
    StateOORRecord("PA", 2023, "Pennsylvania Office of Outdoor Recreation"),
    StateOORRecord("AZ", 2024, "Arizona Office of Outdoor Recreation"),
    StateOORRecord("CT", 2024, "Connecticut Office of Outdoor Industry and Experiences"),
    StateOORRecord("ND", 2024, "North Dakota Office of Outdoor Recreation"),
    StateOORRecord("TN", 2024, "Tennessee Office of Outdoor Recreation"),
    StateOORRecord("IA", 2026, "Iowa Office of Outdoor Recreation", "25th state (June 2026)"),
    StateOORRecord("KY", 2026, "Kentucky Office of Outdoor Recreation", "26th state (Nov 2026)"),
)

OOR_ESTABLISHED_BY_FIPS: dict[str, int] = {
    ABBR_TO_FIPS[rec.state_abbr]: rec.established_year for rec in STATE_OOR_REGISTRY
}


def build_oor_panel(start_year: int = 2012, end_year: int = 2025) -> pd.DataFrame:
    """Build a balanced 50-state annual panel of State OOR indicators and tenure."""
    rows: list[dict[str, int | str]] = []
    for state in STATES_50:
        est_year = OOR_ESTABLISHED_BY_FIPS.get(state.state_fips)
        for year in range(start_year, end_year + 1):
            active = int(est_year is not None and year >= est_year)
            years_since = int(year - est_year) if active and est_year is not None else 0
            rows.append(
                {
                    "state_fips": state.state_fips,
                    "year": year,
                    "has_state_oor": active,
                    "oor_years_since_est": years_since,
                }
            )
    return pd.DataFrame(rows).sort_values(["state_fips", "year"], ignore_index=True)
