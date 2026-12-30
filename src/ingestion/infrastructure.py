"""Transportation & Connectivity Infrastructure Ingestion Pipeline (2012–2025).

Ingests state-year physical mobility predictors across all 50 U.S. states:
1. FAA Commercial Service Airport Enplanements (ACAIS CY 2012–2025):
   - Programmatically discovers and downloads official FAA Commercial Service Enplanements
     Excel workbooks from FAA's current and historical passenger boarding portals.
   - Aggregates total commercial enplanements across all airports per state and normalizes
     by BEA state population -> ``faa_enplanements_pc``.
2. FHWA Highway Statistics Table VM-2 (Vehicle Miles Traveled by State, 2012–2024):
   - Downloads official FHWA annual ``vm2.cfm`` state tables directly from ``fhwa.dot.gov``.
   - Extracts total highway VMT (millions of vehicle-miles) per state and normalizes by
     BEA state population -> ``fhwa_vmt_pc``.

Outputs:
- Raw immutable downloads + SHA-256 manifest in ``data/raw/infrastructure/``
- Cleaned 50-state x 14-year panel at ``data/interim/infrastructure.parquet``
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import numpy as np
import openpyxl
import pandas as pd
from bs4 import BeautifulSoup

from src.config import PATHS, load_settings
from src.constants import ABBR_TO_FIPS, NAME_TO_FIPS, VALID_STATE_FIPS, get_states_dataframe
from src.ingestion.http_utils import build_http_session, download_cached, write_manifest

logger = logging.getLogger(__name__)

FAA_CURRENT_URL = "https://www.faa.gov/airports/planning_capacity/passenger_allcargo_stats/passenger"
FAA_PREV_URL = "https://www.faa.gov/airports/planning_capacity/passenger_allcargo_stats/passenger/previous_years"

# Known FAA commercial-service enplanements workbooks (2021-2025) if not all listed on previous_years
FAA_FALLBACK_URLS: dict[int, list[str]] = {
    2025: [
        "https://www.faa.gov/airports/planning_capacity/passenger_allcargo_stats/passenger/arp-cy2025-commercial-service-enplanements.xlsx",
    ],
    2024: [
        "https://www.faa.gov/sites/faa.gov/files/2025-09/arp-cy2024-commercial-service-enplanements.xlsx",
        "https://www.faa.gov/sites/faa.gov/files/2025-09/cy24-commercial-service-enplanements.xlsx",
    ],
    2023: [
        "https://www.faa.gov/sites/faa.gov/files/2024-10/cy23-commercial-service-enplanements.xlsx",
    ],
    2022: [
        "https://www.faa.gov/sites/faa.gov/files/2023-09/cy22-commercial-service-enplanements.xlsx",
        "https://www.faa.gov/sites/faa.gov/files/2023-09/CY22-Commercial-Service-Enplanements.xlsx",
    ],
    2021: [
        "https://www.faa.gov/sites/faa.gov/files/2022-09/cy21-commercial-service-enplanements.xlsx",
        "https://www.faa.gov/sites/faa.gov/files/2022-08/cy21-commercial-service-enplanements.xlsx",
    ],
}


def _discover_faa_urls(session: Any) -> dict[int, str]:
    """Discover FAA commercial-service enplanements XLSX links from current & previous portals."""
    discovered: dict[int, str] = {}
    for page_url in (FAA_CURRENT_URL, FAA_PREV_URL):
        resp = session.get(page_url, timeout=30)
        if not resp.ok:
            continue
        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            hl = href.lower()
            if not (hl.endswith(".xlsx") or hl.endswith(".xls")):
                continue
            if "commercial" not in hl or "enplanement" not in hl:
                continue
            m = re.search(r"cy(?:20)?(\d{2})", hl)
            if m:
                yr = 2000 + int(m.group(1))
                discovered[yr] = urljoin("https://www.faa.gov", href)
    return discovered


def _parse_faa_enplanements_xlsx(xlsx_path: Path, primary_year: int) -> dict[int, dict[str, float]]:
    """Extract state-total enplanements for `primary_year` (and `primary_year - 1` if present)."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]

    st_col: int | None = None
    year_cols: dict[int, int] = {}
    totals_by_year: dict[int, dict[str, float]] = {}

    for row in ws.iter_rows(values_only=True):
        if st_col is None:
            for idx, cell in enumerate(row):
                if cell is None:
                    continue
                txt = " ".join(str(cell).strip().lower().split())
                if txt in ("st", "state"):
                    st_col = idx
                # Match columns like 'CY 25 Enplanements', 'CY 2025 Enplanements', 'CY24', '2024 Enplanements'
                m_cy = re.search(r"\b(?:cy\s*)?(?:20)?(\d{2})\b", txt)
                if m_cy and ("enplan" in txt or "board" in txt or txt.startswith("cy")) and "change" not in txt and "%" not in txt:
                    cand_yr = 2000 + int(m_cy.group(1))
                    if abs(cand_yr - primary_year) <= 1 and cand_yr not in year_cols:
                        year_cols[cand_yr] = idx
            if st_col is not None and year_cols:
                for y in year_cols:
                    totals_by_year[y] = {}
            else:
                st_col = None
                year_cols = {}
            continue

        if st_col >= len(row) or row[st_col] is None:
            continue
        abbr = str(row[st_col]).strip().upper()
        if abbr not in ABBR_TO_FIPS:
            continue
        fips = ABBR_TO_FIPS[abbr]
        for yr, cidx in year_cols.items():
            if cidx < len(row):
                val = pd.to_numeric(row[cidx], errors="coerce")
                if pd.notna(val) and float(val) > 0:
                    totals_by_year[yr][fips] = totals_by_year[yr].get(fips, 0.0) + float(val)

    wb.close()
    return totals_by_year


def _fetch_faa_enplanements(
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fetch and aggregate FAA commercial service airport enplanements across 2012–2025."""
    session = build_http_session(use_browser_ua=True)
    discovered = _discover_faa_urls(session)
    manifest_entries: list[dict[str, Any]] = []

    # Collect parsed enplanements per year; primary-year workbook overrides prior-year backup column
    enpl_primary: dict[int, dict[str, float]] = {}
    enpl_backup: dict[int, dict[str, float]] = {}

    for yr in range(start_year, end_year + 1):
        candidates = []
        if yr in discovered:
            candidates.append(discovered[yr])
        candidates.extend(FAA_FALLBACK_URLS.get(yr, []))

        dest = raw_dir / f"faa_cy{yr}_commercial_enplanements.xlsx"
        downloaded_meta = None
        if dest.exists() and not force:
            downloaded_meta = {
                "filename": dest.name,
                "source_url": candidates[0] if candidates else f"cached://{dest.name}",
                "bytes": dest.stat().st_size,
            }
        else:
            for url in candidates:
                try:
                    downloaded_meta = download_cached(session, url, dest, timeout=60, force=force)
                    break
                except Exception as exc:
                    logger.warning("FAA candidate failed for %d (%s): %s", yr, url, exc)

        if downloaded_meta is not None and dest.exists():
            manifest_entries.append(downloaded_meta)
            parsed = _parse_faa_enplanements_xlsx(dest, primary_year=yr)
            for p_yr, fips_map in parsed.items():
                if len(fips_map) >= 45:
                    if p_yr == yr:
                        enpl_primary[p_yr] = fips_map
                    else:
                        enpl_backup.setdefault(p_yr, fips_map)

    rows: list[dict[str, Any]] = []
    for yr in range(start_year, end_year + 1):
        fips_map = enpl_primary.get(yr) or enpl_backup.get(yr)
        if not fips_map:
            logger.warning("FAA enplanements unavailable for year %d", yr)
            continue
        # If >= 49 states parsed, a missing state (e.g., DE in 2012, 2016-2020) had zero
        # qualifying commercial-service airports (<10,000 boardings) -> 0.0 enplanements.
        default_val = 0.0 if len(fips_map) >= 49 else np.nan
        for fips in sorted(VALID_STATE_FIPS):
            rows.append(
                {
                    "state_fips": fips,
                    "year": yr,
                    "faa_enplanements": fips_map.get(fips, default_val),
                }
            )
    return pd.DataFrame(rows), manifest_entries


def _parse_fhwa_vm2_html(html_text: str, year: int) -> pd.DataFrame:
    """Parse state-level Total Highway VMT (millions of vehicle-miles) from FHWA vm2.cfm HTML."""
    soup = BeautifulSoup(html_text, "html.parser")
    rows_out: list[dict[str, Any]] = []
    seen_fips: set[str] = set()

    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        if len(cells) < 5:
            continue
        # Normalize state name (strip footnotes like '1/', '(2)', '( 2 )', or trailing asterisks)
        raw_name = re.sub(r"\s*\(\s*\d+\s*\).*$", "", cells[0]).strip()
        raw_name = re.sub(r"\s*\d+/.*$", "", raw_name).strip()
        raw_name = re.sub(r"\s*\*+$", "", raw_name).strip()
        if raw_name not in NAME_TO_FIPS:
            continue
        fips = NAME_TO_FIPS[raw_name]
        if fips in seen_fips:
            continue

        # In FHWA Table VM-2, the rightmost numeric column is 'Total' (Rural + Urban VMT in millions)
        nums = []
        for c in cells[1:]:
            cleaned = c.replace(",", "").strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
                nums.append(float(cleaned))
        if nums:
            total_vmt_millions = nums[-1]
            rows_out.append({"state_fips": fips, "year": year, "fhwa_vmt_millions": total_vmt_millions})
            seen_fips.add(fips)

    return pd.DataFrame(rows_out)


def _fetch_fhwa_vmt(
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Download and parse FHWA Highway Statistics Table VM-2 across 2012–2025."""
    session = build_http_session(use_browser_ua=True)
    manifest_entries: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []

    for yr in range(start_year, end_year + 1):
        url = f"https://www.fhwa.dot.gov/policyinformation/statistics/{yr}/vm2.cfm"
        dest = raw_dir / f"fhwa_vm2_{yr}.html"
        try:
            meta = download_cached(session, url, dest, timeout=45, force=force)
            manifest_entries.append(meta)
            df_y = _parse_fhwa_vm2_html(dest.read_text(encoding="utf-8", errors="ignore"), yr)
            if len(df_y) == 50:
                frames.append(df_y)
            else:
                logger.warning("FHWA VM-2 %d parsed only %d states (skipping partial).", yr, len(df_y))
        except Exception as exc:
            logger.info("FHWA VM-2 %d not available (%s)", yr, exc)

    vmt_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["state_fips", "year", "fhwa_vmt_millions"])
    return vmt_df, manifest_entries


def build_infrastructure_panel(force_download: bool = False) -> pd.DataFrame:
    """Run full Transportation Infrastructure ingestion pipeline (FAA + FHWA, 2012–2025)."""
    settings = load_settings()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])

    raw_dir = PATHS.data_raw / "infrastructure"
    raw_dir.mkdir(parents=True, exist_ok=True)
    PATHS.data_interim.mkdir(parents=True, exist_ok=True)

    manifest_files: list[dict[str, Any]] = []

    faa_df, faa_meta = _fetch_faa_enplanements(raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(faa_meta)

    vmt_df, vmt_meta = _fetch_fhwa_vmt(raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(vmt_meta)

    write_manifest(
        raw_dir,
        "src/ingestion/infrastructure.py",
        manifest_files,
        panel_years=[start_year, end_year],
    )

    orsa_pop = pd.read_parquet(
        PATHS.data_interim / "orsa_targets.parquet",
        columns=["state_fips", "year", "bea_population"],
    )
    spine = get_states_dataframe()[["state_fips"]].merge(
        pd.DataFrame({"year": list(range(start_year, end_year + 1))}), how="cross"
    )
    panel = (
        spine.merge(faa_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(vmt_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(orsa_pop, on=["state_fips", "year"], how="left", validate="one_to_one")
        .sort_values(["state_fips", "year"], ignore_index=True)
    )

    panel["faa_enplanements_pc"] = panel["faa_enplanements"] / panel["bea_population"]
    panel["fhwa_vmt_pc"] = (panel["fhwa_vmt_millions"] * 1_000_000.0) / panel["bea_population"]

    keep_cols = ["state_fips", "year", "faa_enplanements_pc", "fhwa_vmt_pc"]
    panel = panel[keep_cols]

    out_path = PATHS.data_interim / "infrastructure.parquet"
    panel.to_parquet(out_path, index=False)
    logger.info("Saved infrastructure.parquet (%d rows x %d cols)", len(panel), panel.shape[1])
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_infrastructure_panel()
    print(f"infrastructure: shape={df.shape}, nulls=\n{df.isna().sum()}")
    print("\nMissing by year:\n", df.groupby("year").apply(lambda g: g.isna().sum())[["faa_enplanements_pc", "fhwa_vmt_pc"]])
