"""Political & Institutional Drivers Ingestion Pipeline (2012–2025).

Ingests state-year predictors across all 50 U.S. states:
1. State Offices of Outdoor Recreation (Confluence of States / ORR verified registry):
   - ``has_state_oor`` (binary)
   - ``oor_years_since_est`` (years active)
2. U.S. Census Annual Survey of State & Local Government Finances (2012–2024):
   - 2012–2016: Official Census summary workbooks (``{yy}slsstab1a.xlsx`` & ``{yy}slsstab1b.xlsx``)
   - 2017–2024: Census ``govslocalfin`` API (``GOVTYPE=001``, ``LF0008``, ``LF0165``, ``LF0168``)
   - Produces:
     * ``parks_rec_exp_real_pc`` (2017 USD per capita via FRED PCEPI)
     * ``natural_res_exp_real_pc`` (2017 USD per capita via FRED PCEPI)
     * ``state_local_tax_burden_pct`` (Total State & Local Taxes / BEA State Personal Income * 100)
3. Federal Outdoor Recreation & Conservation Grants (USAspending.gov Official API, FY 2012–2025):
   - ``lwcf_apportionment_real_pc`` (ALN ``15.916`` — NPS Land and Water Conservation Fund State-Side)
   - ``rtp_apportionment_real_pc`` (ALN ``20.219`` — FHWA Recreational Trails Program)
4. Land-Use Regulatory Stringency (Wharton WRLURI 2006 & 2018, Gyourko, Hartley, & Krimmel 2021):
   - ``land_use_reg_index`` (state-level standardized mean regulatory stringency index;
     interpolated 2006–2018 for 2012–2018 and held at 2018 wave for 2019–2025, with NZLUD
     fallback if any state lacks Wharton municipal observations).

Outputs:
- Raw immutable downloads + SHA-256 manifest in ``data/raw/policy_institutional/``
- Cleaned 50-state x 14-year panel at ``data/interim/policy_institutional.parquet``
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd

from src.config import PATHS, get_api_key, load_settings
from src.constants import (
    ABBR_TO_FIPS,
    NAME_TO_FIPS,
    VALID_STATE_FIPS,
    build_oor_panel,
    get_states_dataframe,
    normalize_state_fips,
)
from src.ingestion.http_utils import (
    build_http_session,
    download_cached,
    sha256_file,
    write_manifest,
)

logger = logging.getLogger(__name__)

USASPENDING_GEO_URL = "https://api.usaspending.gov/api/v2/search/spending_by_geography/"
WRLURI_2018_URL = (
    "https://raw.githubusercontent.com/mtmleczko/nzlud/main/other_data/raw/WRLURI_01_15_2020.dta"
)
WRLURI_2006_URL = (
    "https://raw.githubusercontent.com/mtmleczko/nzlud/main/other_data/raw/"
    "WHARTON%20LAND%20REGULATION%20DATA_1_24_2008.dta"
)
NZLUD_MUNI_URL = "https://raw.githubusercontent.com/mtmleczko/nzlud/main/nzlud_muni.csv"


def _parse_govfin_excel_pair(path_a: Path, path_b: Path, year: int) -> pd.DataFrame:
    """Parse Census 2012–2016 `{yy}slsstab1a.xlsx` & `1b.xlsx` state & local finance tables."""
    target_lines = {
        8: "total_taxes_k",
        97: "natural_res_exp_k",
        99: "parks_rec_exp_k",
    }
    records: dict[str, dict[str, float]] = {}

    for path in (path_a, path_b):
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb[wb.sheetnames[0]]
        state_col_map: dict[int, str] = {}

        for row in ws.iter_rows(values_only=True):
            # Locate the header row containing state names (e.g., Alabama, Alaska, ...)
            if not state_col_map:
                found: dict[int, str] = {}
                for col_idx, cell in enumerate(row):
                    if cell is None:
                        continue
                    label = str(cell).strip()
                    if label in NAME_TO_FIPS:
                        found[col_idx] = NAME_TO_FIPS[label]
                if len(found) >= 15:
                    state_col_map = found
                continue

            if not row or row[0] is None:
                continue
            try:
                line_num = int(float(str(row[0]).strip()))
            except ValueError:
                continue

            if line_num in target_lines:
                metric = target_lines[line_num]
                for col_idx, fips in state_col_map.items():
                    if col_idx < len(row):
                        val = pd.to_numeric(row[col_idx], errors="coerce")
                        if pd.notna(val):
                            records.setdefault(fips, {})[metric] = float(val)
        wb.close()

    rows = [
        {"state_fips": fips, "year": year, **vals}
        for fips, vals in records.items()
        if fips in VALID_STATE_FIPS
    ]
    return pd.DataFrame(rows)


def _fetch_census_govfin(
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fetch Census State & Local Government Finances for 2012–2024 (Excel 2012–2016 + API 2017–2024)."""
    session = build_http_session()
    census_key = get_api_key("CENSUS_API_KEY", required=True)
    manifest_entries: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []

    # 1. 2012–2016 via official Census summary Excel workbooks
    for yr in range(start_year, min(2017, end_year + 1)):
        yy = str(yr)[2:]
        path_a = raw_dir / f"{yy}slsstab1a.xlsx"
        path_b = raw_dir / f"{yy}slsstab1b.xlsx"
        url_a = f"https://www2.census.gov/programs-surveys/gov-finances/tables/{yr}/summary-tables/{yy}slsstab1a.xlsx"
        url_b = f"https://www2.census.gov/programs-surveys/gov-finances/tables/{yr}/summary-tables/{yy}slsstab1b.xlsx"
        manifest_entries.append(download_cached(session, url_a, path_a, force=force))
        manifest_entries.append(download_cached(session, url_b, path_b, force=force))
        frames.append(_parse_govfin_excel_pair(path_a, path_b, yr))

    # 2. 2017–2025 via Census govslocalfin API (gracefully skip years not yet released, e.g., 2025)
    agg_map = {
        "LF0008": "total_taxes_k",
        "LF0165": "natural_res_exp_k",
        "LF0168": "parks_rec_exp_k",
    }
    api_url = "https://api.census.gov/data/timeseries/govslocalfin"
    for yr in range(max(2017, start_year), end_year + 1):
        dest = raw_dir / f"govslocalfin_{yr}.json"
        if force or not dest.exists():
            resp = session.get(
                api_url,
                params={
                    "get": "AGG_DESC,GOVTYPE,AMOUNT",
                    "for": "state:*",
                    "time": str(yr),
                    "key": census_key,
                },
                timeout=60,
            )
            if resp.status_code == 204 or not resp.text.strip():
                logger.info("Census govslocalfin year %d not yet published (HTTP %d); skipping.", yr, resp.status_code)
                continue
            resp.raise_for_status()
            dest.write_bytes(resp.content)

        manifest_entries.append(
            {
                "filename": dest.name,
                "source_url": f"{api_url}?get=AGG_DESC,GOVTYPE,AMOUNT&for=state:*&time={yr}",
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }
        )
        payload = json.loads(dest.read_text(encoding="utf-8"))
        df_y = pd.DataFrame(payload[1:], columns=payload[0])
        df_y["state_fips"] = df_y["state"].map(normalize_state_fips)
        df_y = df_y[
            (df_y["GOVTYPE"].astype(str).str.zfill(3) == "001")
            & (df_y["AGG_DESC"].isin(agg_map.keys()))
            & (df_y["state_fips"].isin(VALID_STATE_FIPS))
        ].copy()
        df_y["metric"] = df_y["AGG_DESC"].map(agg_map)
        df_y["value"] = pd.to_numeric(df_y["AMOUNT"], errors="coerce")
        df_y["year"] = yr
        piv = (
            df_y.pivot_table(index=["state_fips", "year"], columns="metric", values="value", aggfunc="first")
            .reset_index()
        )
        piv.columns.name = None
        frames.append(piv)

    govfin = pd.concat(frames, ignore_index=True)
    return govfin, manifest_entries


def _fetch_usaspending_grants(
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fetch FY state obligations for LWCF (15.916) and FHWA RTP (20.219) from USAspending.gov."""
    session = build_http_session()
    manifest_entries: list[dict[str, Any]] = []
    programs = [("15.916", "lwcf_nominal_usd"), ("20.219", "rtp_nominal_usd")]
    all_rows: list[dict[str, Any]] = []

    for aln, col_name in programs:
        for fy in range(start_year, end_year + 1):
            dest = raw_dir / f"usaspending_{aln.replace('.', '_')}_fy{fy}.json"
            if force or not dest.exists():
                logger.info("Querying USAspending ALN %s FY %d", aln, fy)
                resp = session.post(
                    USASPENDING_GEO_URL,
                    json={
                        "scope": "place_of_performance",
                        "geo_layer": "state",
                        "filters": {
                            "program_numbers": [aln],
                            "time_period": [
                                {"start_date": f"{fy - 1}-10-01", "end_date": f"{fy}-09-30"}
                            ],
                        },
                    },
                    timeout=60,
                )
                resp.raise_for_status()
                dest.write_text(json.dumps(resp.json(), indent=2), encoding="utf-8")

            manifest_entries.append(
                {
                    "filename": dest.name,
                    "source_url": f"{USASPENDING_GEO_URL}#ALN={aln}&FY={fy}",
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                }
            )
            payload = json.loads(dest.read_text(encoding="utf-8"))
            state_totals = {fips: 0.0 for fips in VALID_STATE_FIPS}
            for item in payload.get("results", []):
                abbr = str(item.get("shape_code", "")).strip().upper()
                if abbr in ABBR_TO_FIPS:
                    amt = float(item.get("aggregated_amount") or 0.0)
                    # Floor negative de-obligations at 0 for real per-capita funding availability
                    state_totals[ABBR_TO_FIPS[abbr]] = max(0.0, amt)
            for fips, amt in state_totals.items():
                all_rows.append({"state_fips": fips, "year": fy, "metric": col_name, "value": amt})

    df = pd.DataFrame(all_rows)
    piv = df.pivot_table(index=["state_fips", "year"], columns="metric", values="value", aggfunc="first").reset_index()
    piv.columns.name = None
    return piv, manifest_entries


def _extract_state_wrluri_series(df: pd.DataFrame, value_candidates: list[str]) -> dict[str, float]:
    """Compute state-level mean WRLURI from a municipal Wharton Stata dataframe."""
    val_col = next((c for c in value_candidates if c in df.columns), None)
    if val_col is None:
        val_col = next((c for c in df.columns if "wrluri" in c.lower()), None)
    if val_col is None:
        raise ValueError(f"Could not find WRLURI score column in columns={list(df.columns)[:20]}")

    # Identify state code or abbreviation column
    state_fips_series: pd.Series | None = None
    for cand in ("state", "statename", "statecode", "st", "state_abbr", "statefips", "stfips"):
        matches = [c for c in df.columns if c.lower() == cand]
        if matches:
            col = matches[0]
            s = df[col].astype(str).str.strip()
            sample_upper = s.str.upper()
            if sample_upper.isin(ABBR_TO_FIPS.keys()).mean() > 0.5:
                state_fips_series = sample_upper.map(ABBR_TO_FIPS)
                break
            mapped_fips = s.map(normalize_state_fips)
            if mapped_fips.isin(VALID_STATE_FIPS).mean() > 0.5:
                state_fips_series = mapped_fips
                break
            if s.isin(NAME_TO_FIPS.keys()).mean() > 0.5:
                state_fips_series = s.map(NAME_TO_FIPS)
                break

    if state_fips_series is None:
        raise ValueError(f"Could not identify state column in WRLURI file: {list(df.columns)[:25]}")

    work = pd.DataFrame(
        {
            "state_fips": state_fips_series,
            "score": pd.to_numeric(df[val_col], errors="coerce"),
        }
    ).dropna()
    work = work[work["state_fips"].isin(VALID_STATE_FIPS)]
    return work.groupby("state_fips")["score"].mean().to_dict()


def _fetch_land_use_reg_index(
    raw_dir: Path,
    start_year: int,
    end_year: int,
    force: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Build state-level standardized land-use regulatory stringency panel from Wharton WRLURI 2006/2018."""
    session = build_http_session()
    manifest_entries: list[dict[str, Any]] = []

    p18 = raw_dir / "WRLURI_01_15_2020.dta"
    p06 = raw_dir / "WHARTON_LAND_REGULATION_DATA_2008.dta"
    p_nzlud = raw_dir / "nzlud_muni.csv"

    manifest_entries.append(download_cached(session, WRLURI_2018_URL, p18, force=force))
    manifest_entries.append(download_cached(session, WRLURI_2006_URL, p06, force=force))
    manifest_entries.append(download_cached(session, NZLUD_MUNI_URL, p_nzlud, force=force))

    df18 = pd.read_stata(p18, convert_categoricals=False)
    df06 = pd.read_stata(p06, convert_categoricals=False)

    w18_raw = _extract_state_wrluri_series(df18, ["WRLURI18", "wrluri18", "WRLURI"])
    w06_raw = _extract_state_wrluri_series(df06, ["WRLURI", "wrluri", "WRLURI06"])

    # Fallback from NZLUD zri for any state missing in a Wharton wave
    nzlud_df = pd.read_csv(p_nzlud, encoding="latin1", low_memory=False)
    nzlud_state_col = next((c for c in nzlud_df.columns if c.lower() in ("statename", "state", "st", "state_abbr")), None)
    nzlud_zri_col = next((c for c in nzlud_df.columns if c.lower() in ("zri", "zri_up")), None)
    nzlud_map: dict[str, float] = {}
    if nzlud_state_col and nzlud_zri_col:
        s = nzlud_df[nzlud_state_col].astype(str).str.strip()
        fips_s = s.str.upper().map(ABBR_TO_FIPS).fillna(s.map(NAME_TO_FIPS)).fillna(s.map(normalize_state_fips))
        tmp = pd.DataFrame({"state_fips": fips_s, "zri": pd.to_numeric(nzlud_df[nzlud_zri_col], errors="coerce")}).dropna()
        tmp = tmp[tmp["state_fips"].isin(VALID_STATE_FIPS)]
        if not tmp.empty:
            st_means = tmp.groupby("state_fips")["zri"].mean()
            st_z = (st_means - st_means.mean()) / st_means.std(ddof=0)
            nzlud_map = st_z.to_dict()

    # Standardize each wave cross-sectionally (z-score) so 2006 & 2018 are on identical scales
    def _standardize_map(raw_map: dict[str, float]) -> dict[str, float]:
        s = pd.Series(raw_map, dtype=float)
        z = (s - s.mean()) / s.std(ddof=0)
        return z.to_dict()

    z18 = _standardize_map(w18_raw)
    z06 = _standardize_map(w06_raw)

    rows: list[dict[str, Any]] = []
    for fips in sorted(VALID_STATE_FIPS):
        v18 = z18.get(fips, nzlud_map.get(fips, 0.0))
        v06 = z06.get(fips, v18)
        for yr in range(start_year, end_year + 1):
            if yr <= 2018:
                weight = (yr - 2006) / 12.0
                val = v06 + weight * (v18 - v06)
            else:
                val = v18
            rows.append({"state_fips": fips, "year": yr, "land_use_reg_index": float(val)})

    return pd.DataFrame(rows), manifest_entries


def _load_bea_nominal_personal_income(start_year: int, end_year: int) -> pd.DataFrame:
    """Read BEA SAINC1 Line 1 (Personal Income, millions of nominal USD) from cached raw SAINC.zip."""
    sainc_zip = PATHS.data_raw / "bea_orsa" / "SAINC.zip"
    if not sainc_zip.is_file():
        raise FileNotFoundError(f"Expected cached BEA SAINC.zip from Step 2 at {sainc_zip}")
    year_cols = [str(y) for y in range(start_year, end_year + 1)]
    with zipfile.ZipFile(sainc_zip, "r") as zf:
        csv_name = sorted(n for n in zf.namelist() if n.startswith("SAINC1_") and "ALL_AREAS" in n)[-1]
        raw = pd.read_csv(io.BytesIO(zf.read(csv_name)), encoding="latin1", low_memory=False)
    raw["LineCode"] = pd.to_numeric(raw["LineCode"], errors="coerce")
    df = raw[raw["LineCode"] == 1].copy()
    df["state_fips"] = (
        df["GeoFIPS"].astype(str).str.replace('"', "", regex=False).str.strip().map(normalize_state_fips)
    )
    df = df[df["state_fips"].isin(VALID_STATE_FIPS)]
    long_df = df.melt(id_vars=["state_fips"], value_vars=year_cols, var_name="year", value_name="personal_income_m")
    long_df["year"] = long_df["year"].astype(int)
    long_df["personal_income_m"] = pd.to_numeric(long_df["personal_income_m"], errors="coerce")
    return long_df


def build_policy_institutional_panel(force_download: bool = False) -> pd.DataFrame:
    """Run full Political & Institutional drivers ingestion pipeline (2012–2025)."""
    settings = load_settings()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])

    raw_dir = PATHS.data_raw / "policy_institutional"
    raw_dir.mkdir(parents=True, exist_ok=True)
    PATHS.data_interim.mkdir(parents=True, exist_ok=True)

    manifest_files: list[dict[str, Any]] = []

    # 1. State OOR indicators (verified registry)
    oor_df = build_oor_panel(start_year, end_year)

    # 2. Census State & Local Government Finances (2012–2024)
    govfin_df, govfin_meta = _fetch_census_govfin(raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(govfin_meta)

    # 3. USAspending LWCF & RTP federal grants (FY 2012–2025)
    grants_df, grants_meta = _fetch_usaspending_grants(raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(grants_meta)

    # 4. Wharton WRLURI 2006 & 2018 land-use regulatory stringency
    wrluri_df, wrluri_meta = _fetch_land_use_reg_index(raw_dir, start_year, end_year, force=force_download)
    manifest_files.extend(wrluri_meta)

    write_manifest(
        raw_dir,
        "src/ingestion/policy_institutional.py",
        manifest_files,
        panel_years=[start_year, end_year],
    )

    # Load BEA population, PCEPI deflator (from Step 2 orsa_targets.parquet), and nominal personal income
    orsa_ref = pd.read_parquet(
        PATHS.data_interim / "orsa_targets.parquet",
        columns=["state_fips", "year", "bea_population", "pcepi_2017_base"],
    )
    inc_df = _load_bea_nominal_personal_income(start_year, end_year)

    spine = get_states_dataframe()[["state_fips"]].merge(
        pd.DataFrame({"year": list(range(start_year, end_year + 1))}), how="cross"
    )
    panel = (
        spine.merge(oor_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(govfin_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(grants_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(wrluri_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(orsa_ref, on=["state_fips", "year"], how="left", validate="one_to_one")
        .merge(inc_df, on=["state_fips", "year"], how="left", validate="one_to_one")
        .sort_values(["state_fips", "year"], ignore_index=True)
    )

    deflator = panel["pcepi_2017_base"] / 100.0
    pop = panel["bea_population"]

    # Convert thousands of nominal USD -> real 2017 USD per capita
    panel["parks_rec_exp_real_pc"] = (panel["parks_rec_exp_k"] * 1_000.0) / (pop * deflator)
    panel["natural_res_exp_real_pc"] = (panel["natural_res_exp_k"] * 1_000.0) / (pop * deflator)
    # Total taxes (thousands USD) / Personal income (millions USD -> *1000 = thousands USD) * 100
    panel["state_local_tax_burden_pct"] = (panel["total_taxes_k"] / (panel["personal_income_m"] * 1_000.0)) * 100.0

    # LWCF & RTP (nominal USD) -> real 2017 USD per capita
    panel["lwcf_apportionment_real_pc"] = panel["lwcf_nominal_usd"] / (pop * deflator)
    panel["rtp_apportionment_real_pc"] = panel["rtp_nominal_usd"] / (pop * deflator)

    keep_cols = [
        "state_fips",
        "year",
        "has_state_oor",
        "oor_years_since_est",
        "parks_rec_exp_real_pc",
        "natural_res_exp_real_pc",
        "lwcf_apportionment_real_pc",
        "rtp_apportionment_real_pc",
        "state_local_tax_burden_pct",
        "land_use_reg_index",
    ]
    panel = panel[keep_cols]

    out_path = PATHS.data_interim / "policy_institutional.parquet"
    panel.to_parquet(out_path, index=False)
    logger.info("Saved policy_institutional.parquet (%d rows x %d cols)", len(panel), panel.shape[1])
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_policy_institutional_panel()
    print(f"policy_institutional: shape={df.shape}, nulls=\n{df.isna().sum()}")
    print("\nSummary means:\n", df.drop(columns=["state_fips", "year"]).mean().round(3))
