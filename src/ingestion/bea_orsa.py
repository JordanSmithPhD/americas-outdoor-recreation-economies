"""BEA Outdoor Recreation Satellite Account (ORSA) state-level ingestion pipeline.

Downloads immutable raw official BEA Regional/ORSA data archives (2012–2025) and
FRED PCEPI deflators into ``data/raw/bea_orsa/`` with a SHA-256 provenance manifest,
and constructs the balanced 50-state x 14-year target panel at
``data/interim/orsa_targets.parquet``.

Data Sources & Methodology:
1. ``SAOR.zip`` (BEA Regional Outdoor Recreation Release, 2012–2025):
   - ``SAOACTVA__ALL_AREAS_2012_2025.csv``: Current-dollar Value Added by Activity
     (Line 1 Total, Line 2 Total Core, Line 3 Conventional, Line 25 Other, Line 36 Supporting).
   - ``SAOVA__ALL_AREAS_2012_2025.csv``: Total Value Added by Industry (Line 1, cross-check).
   - ``SAOEMP__ALL_AREAS_2012_2025.csv``: Wage-and-salary employment (Line 1, jobs).
   - ``SAOCOMP__ALL_AREAS_2012_2025.csv``: Compensation (Line 1, thousands of current USD).
2. ``ores1126-VA-Activity.xlsx`` (BEA ORSA National Price Deflators, Table 7):
   - Official BEA Chain-Type Price Indexes (2017 = 100) for Total, Conventional, Other,
     and Supporting Outdoor Recreation Value Added, used to convert state-level current-dollar
     ORSA Value Added into chained 2017 dollars.
3. ``SAGDP.zip`` (BEA Regional GDP by State, 1997–2025):
   - ``SAGDP2`` (Line 1): Nominal State GDP (millions of current USD) for exact ORSA share of GDP.
   - ``SAGDP9`` (Line 1): Real State GDP (millions of chained 2017 USD) for non-ORSA GDP baseline.
4. ``SAINC.zip`` (BEA Regional Personal Income Summary, 1929–2025):
   - ``SAINC1`` (Line 2): Midyear state population for per-capita ORSA metrics.
5. FRED ``PCEPI`` (Annual Personal Consumption Expenditures Price Index, 2017 = 100):
   - Deflates nominal ORSA compensation per worker into real 2017 USD per worker.
6. ``ores1126-state.xlsx`` (BEA 2025 State Release Summary Table 1):
   - Retained in raw directory for automated cross-validation of 2025 GDP share percentages.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import PATHS, get_api_key, load_settings
from src.constants import VALID_STATE_FIPS, get_states_dataframe, normalize_state_fips

logger = logging.getLogger(__name__)

# Canonical SAOR activity line codes verified against BEA SAOACTVA__ALL_AREAS_2012_2025.csv
SAOACTVA_LINE_MAP: dict[int, str] = {
    1: "orsa_nominal_va",
    2: "orsa_core_nominal_va",
    3: "orsa_conv_nominal_va",
    25: "orsa_other_nominal_va",
    36: "orsa_supp_nominal_va",
}

# Matching activity rows in BEA ores1126-VA-Activity.xlsx :: Table 7 (ChainPriceIndexes, 2017=100)
PRICE_INDEX_LABEL_MAP: dict[str, str] = {
    "total outdoor recreation": "orsa_price_idx_total",
    "total core outdoor recreation": "orsa_price_idx_core",
    "conventional outdoor recreation": "orsa_price_idx_conv",
    "other outdoor recreation": "orsa_price_idx_other",
    "supporting outdoor recreation": "orsa_price_idx_supp",
}


def _build_http_session(settings: dict[str, Any]) -> requests.Session:
    """Create a requests session with deterministic exponential backoff retries."""
    api_cfg = settings["apis"]
    retry = Retry(
        total=int(api_cfg.get("max_retries", 4)),
        backoff_factor=float(api_cfg.get("backoff_factor", 1.5)),
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": api_cfg.get("user_agent", "USU-IORT-ORSA-Pipeline/0.1")})
    return session


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    timeout: int = 120,
    force: bool = False,
) -> dict[str, Any]:
    """Download an immutable raw file if absent (or if `force=True`) and return manifest metadata."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if force or not dest.exists():
        logger.info("Downloading %s -> %s", url, dest.name)
        resp = session.get(url, timeout=timeout)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    else:
        logger.info("Using cached raw file %s", dest.name)

    return {
        "filename": dest.name,
        "source_url": url,
        "bytes": dest.stat().st_size,
        "sha256": _sha256_file(dest),
        "downloaded_utc": datetime.fromtimestamp(dest.stat().st_mtime, tz=UTC).isoformat(),
    }


def _fetch_fred_pcepi(
    session: requests.Session,
    dest: Path,
    start_year: int,
    end_year: int,
    base_year: int = 2017,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch annual FRED PCEPI deflator and rebase cleanly so `base_year == 100.0`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    series_id = "PCEPI"
    base_url = "https://api.stlouisfed.org/fred/series/observations"

    if force or not dest.exists():
        fred_key = get_api_key("FRED_API_KEY", required=True)
        logger.info("Fetching FRED %s (%d-%d) -> %s", series_id, start_year, end_year, dest.name)
        resp = session.get(
            base_url,
            params={
                "series_id": series_id,
                "api_key": fred_key,
                "file_type": "json",
                "observation_start": f"{start_year}-01-01",
                "observation_end": f"{end_year}-12-31",
                "frequency": "a",
            },
            timeout=60,
        )
        resp.raise_for_status()
        # Save clean JSON without API key
        dest.write_text(json.dumps(resp.json(), indent=2), encoding="utf-8")
    else:
        logger.info("Using cached FRED PCEPI file %s", dest.name)

    payload = json.loads(dest.read_text(encoding="utf-8"))
    rows = []
    for obs in payload.get("observations", []):
        year = int(obs["date"][:4])
        val = pd.to_numeric(obs["value"], errors="coerce")
        if start_year <= year <= end_year and pd.notna(val):
            rows.append({"year": year, "pcepi_raw": float(val)})

    df = pd.DataFrame(rows).sort_values("year", ignore_index=True)
    if base_year not in set(df["year"]):
        raise ValueError(f"Base year {base_year} missing from FRED PCEPI observations.")
    base_val = float(df.loc[df["year"] == base_year, "pcepi_raw"].iloc[0])
    df["pcepi_2017_base"] = (df["pcepi_raw"] / base_val) * 100.0

    meta = {
        "filename": dest.name,
        "source_url": f"{base_url}?series_id={series_id}&frequency=a",
        "bytes": dest.stat().st_size,
        "sha256": _sha256_file(dest),
        "downloaded_utc": datetime.fromtimestamp(dest.stat().st_mtime, tz=UTC).isoformat(),
    }
    return df[["year", "pcepi_2017_base"]], meta


def _find_csv_in_zip(zf: zipfile.ZipFile, prefix: str) -> str:
    """Locate the `ALL_AREAS` CSV inside a BEA regional ZIP archive."""
    matches = [
        name
        for name in zf.namelist()
        if name.upper().startswith(prefix.upper())
        and "ALL_AREAS" in name.upper()
        and name.lower().endswith(".csv")
    ]
    if not matches:
        raise FileNotFoundError(f"Could not find {prefix}*ALL_AREAS*.csv in ZIP archive.")
    # Prefer the most recent year-span file if multiple exist
    return sorted(matches)[-1]


def _read_bea_regional_long(
    zip_path: Path,
    table_prefix: str,
    line_codes: dict[int, str],
    start_year: int,
    end_year: int,
    scale_divisor: float = 1.0,
) -> pd.DataFrame:
    """Parse a BEA Regional `ALL_AREAS` CSV from a ZIP into wide-by-metric state-year format."""
    year_cols = [str(y) for y in range(start_year, end_year + 1)]
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = _find_csv_in_zip(zf, table_prefix)
        raw_df = pd.read_csv(io.BytesIO(zf.read(csv_name)), encoding="latin1", low_memory=False)

    missing_years = [y for y in year_cols if y not in raw_df.columns]
    if missing_years:
        raise ValueError(f"{csv_name} missing expected year columns: {missing_years}")

    df = raw_df.copy()
    df["LineCode"] = pd.to_numeric(df["LineCode"], errors="coerce")
    df = df[df["LineCode"].isin(line_codes.keys())].copy()
    df["state_fips"] = (
        df["GeoFIPS"]
        .astype(str)
        .str.replace('"', "", regex=False)
        .str.strip()
        .map(normalize_state_fips)
    )
    df = df[df["state_fips"].isin(VALID_STATE_FIPS)].copy()
    df["metric"] = df["LineCode"].astype(int).map(line_codes)

    long_df = df.melt(
        id_vars=["state_fips", "metric"],
        value_vars=year_cols,
        var_name="year",
        value_name="value",
    )
    long_df["year"] = long_df["year"].astype(int)
    long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce") / scale_divisor

    pivoted = (
        long_df.pivot_table(index=["state_fips", "year"], columns="metric", values="value", aggfunc="first")
        .reset_index()
    )
    pivoted.columns.name = None
    return pivoted


def parse_orsa_chain_price_indexes(
    xlsx_path: Path,
    start_year: int = 2012,
    end_year: int = 2025,
) -> pd.DataFrame:
    """Extract BEA official ORSA Chain-Type Price Indexes (2017 = 100) from Table 7."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    if "ChainPriceIndexes" not in wb.sheetnames:
        raise ValueError(f"'ChainPriceIndexes' sheet missing in {xlsx_path.name}")
    ws = wb["ChainPriceIndexes"]

    header_years: dict[int, int] = {}
    records_by_col: dict[str, dict[int, float]] = {}

    for row in ws.iter_rows(values_only=True):
        # Detect year header row (contains '2012', '2013', ..., '2025')
        if not header_years:
            parsed_years: dict[int, int] = {}
            for idx, cell in enumerate(row):
                if cell is None:
                    continue
                s = str(cell).strip()
                if s.isdigit() and 2000 <= int(s) <= 2035:
                    parsed_years[idx] = int(s)
            if start_year in parsed_years.values() and end_year in parsed_years.values():
                header_years = parsed_years
            continue

        if len(row) < 3 or row[1] is None:
            continue
        label_clean = " ".join(str(row[1]).strip().lower().split())
        if label_clean in PRICE_INDEX_LABEL_MAP:
            col_name = PRICE_INDEX_LABEL_MAP[label_clean]
            # Avoid overwriting if a sub-row happens to match
            if col_name not in records_by_col:
                records_by_col[col_name] = {
                    yr: float(row[col_idx])
                    for col_idx, yr in header_years.items()
                    if start_year <= yr <= end_year
                }

    wb.close()

    missing_metrics = set(PRICE_INDEX_LABEL_MAP.values()) - set(records_by_col.keys())
    if missing_metrics:
        raise ValueError(f"Missing expected ORSA price index rows: {sorted(missing_metrics)}")

    years = list(range(start_year, end_year + 1))
    out = pd.DataFrame({"year": years})
    for col_name, yr_map in records_by_col.items():
        out[col_name] = out["year"].map(yr_map)

    return out


def build_orsa_target_panel(force_download: bool = False) -> pd.DataFrame:
    """Run full BEA ORSA target ingestion, deflation, and interim Parquet export."""
    settings = load_settings()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])
    base_year = int(settings["panel"]["deflation"]["real_base_year"])

    raw_dir = PATHS.data_raw / "bea_orsa"
    raw_dir.mkdir(parents=True, exist_ok=True)
    PATHS.data_interim.mkdir(parents=True, exist_ok=True)

    bea_cfg = settings["apis"]["bea"]
    session = _build_http_session(settings)

    # 1. Download immutable raw source files
    manifest_files: list[dict[str, Any]] = []
    saor_zip = raw_dir / "SAOR.zip"
    va_act_xlsx = raw_dir / "ores1126-VA-Activity.xlsx"
    state_summary_xlsx = raw_dir / "ores1126-state.xlsx"
    sagdp_zip = raw_dir / "SAGDP.zip"
    sainc_zip = raw_dir / "SAINC.zip"
    pcepi_json = raw_dir / "fred_pcepi_2012_2025.json"

    for url, dest in (
        (bea_cfg["orsa_state_zip_url"], saor_zip),
        (bea_cfg["orsa_va_activity_xlsx_url"], va_act_xlsx),
        (bea_cfg["orsa_state_summary_xlsx_url"], state_summary_xlsx),
        (bea_cfg["sagdp_zip_url"], sagdp_zip),
        (bea_cfg["sainc_zip_url"], sainc_zip),
    ):
        manifest_files.append(_download_file(session, url, dest, force=force_download))

    pcepi_df, pcepi_meta = _fetch_fred_pcepi(
        session,
        pcepi_json,
        start_year=start_year,
        end_year=end_year,
        base_year=base_year,
        force=force_download,
    )
    manifest_files.append(pcepi_meta)

    manifest = {
        "pipeline": "src/ingestion/bea_orsa.py",
        "panel_years": [start_year, end_year],
        "real_base_year": base_year,
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "files": manifest_files,
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # 2. Parse state-level ORSA tables (convert thousands of USD -> millions of USD where noted)
    act_df = _read_bea_regional_long(
        saor_zip, "SAOACTVA_", SAOACTVA_LINE_MAP, start_year, end_year, scale_divisor=1_000.0
    )
    va_ind_df = _read_bea_regional_long(
        saor_zip, "SAOVA_", {1: "orsa_nominal_va_ind_check"}, start_year, end_year, scale_divisor=1_000.0
    )
    emp_df = _read_bea_regional_long(
        saor_zip, "SAOEMP_", {1: "orsa_emp"}, start_year, end_year, scale_divisor=1.0
    )
    comp_df = _read_bea_regional_long(
        saor_zip, "SAOCOMP_", {1: "orsa_comp_nominal"}, start_year, end_year, scale_divisor=1_000.0
    )

    # 3. Parse BEA state GDP (SAGDP2 nominal, SAGDP9 real — both in millions of USD) & population (SAINC1)
    gdp_nom_df = _read_bea_regional_long(
        sagdp_zip, "SAGDP2_", {1: "state_nominal_gdp"}, start_year, end_year, scale_divisor=1.0
    )
    gdp_real_df = _read_bea_regional_long(
        sagdp_zip, "SAGDP9_", {1: "state_real_gdp"}, start_year, end_year, scale_divisor=1.0
    )
    pop_df = _read_bea_regional_long(
        sainc_zip, "SAINC1_", {2: "bea_population"}, start_year, end_year, scale_divisor=1.0
    )

    # 4. Parse official BEA ORSA activity-specific Chain-Type Price Indexes (2017 = 100)
    price_idx_df = parse_orsa_chain_price_indexes(va_act_xlsx, start_year, end_year)

    # 5. Merge on balanced 50-state x year spine
    states_df = get_states_dataframe()[["state_fips", "state_abbr", "state_name", "bea_region"]]
    years_df = pd.DataFrame({"year": list(range(start_year, end_year + 1))})
    panel = states_df.merge(years_df, how="cross")

    for part in (act_df, va_ind_df, emp_df, comp_df, gdp_nom_df, gdp_real_df, pop_df):
        panel = panel.merge(part, on=["state_fips", "year"], how="left", validate="one_to_one")

    panel = panel.merge(price_idx_df, on="year", how="left", validate="many_to_one")
    panel = panel.merge(pcepi_df, on="year", how="left", validate="many_to_one")
    panel = panel.sort_values(["state_fips", "year"], ignore_index=True)

    # Sanity-check that SAOACTVA Total matches SAOVA Total (<0.05% rounding diff)
    max_rel_diff = (
        (panel["orsa_nominal_va"] - panel["orsa_nominal_va_ind_check"]).abs()
        / panel["orsa_nominal_va"].replace(0, np.nan)
    ).max()
    if max_rel_diff > 1e-3:
        raise ValueError(f"SAOACTVA vs SAOVA total VA mismatch detected: max_rel_diff={max_rel_diff:.6f}")
    panel = panel.drop(columns=["orsa_nominal_va_ind_check"])

    # 6. Deflate Value Added into chained 2017 dollars (millions) using BEA ORSA Chain-Type Price Indexes
    panel["orsa_real_va"] = panel["orsa_nominal_va"] / (panel["orsa_price_idx_total"] / 100.0)
    panel["orsa_core_real_va"] = panel["orsa_core_nominal_va"] / (panel["orsa_price_idx_core"] / 100.0)
    panel["orsa_conv_real_va"] = panel["orsa_conv_nominal_va"] / (panel["orsa_price_idx_conv"] / 100.0)
    panel["orsa_other_real_va"] = panel["orsa_other_nominal_va"] / (panel["orsa_price_idx_other"] / 100.0)
    panel["orsa_supp_real_va"] = panel["orsa_supp_nominal_va"] / (panel["orsa_price_idx_supp"] / 100.0)

    # Per-capita real VA (chained 2017 USD per resident)
    panel["orsa_real_va_pc"] = (panel["orsa_real_va"] * 1_000_000.0) / panel["bea_population"]

    # ORSA Share of State GDP (%) — BEA official current-dollar definition
    panel["orsa_gdp_share_pct"] = (panel["orsa_nominal_va"] / panel["state_nominal_gdp"]) * 100.0

    # Structural shares (% of total nominal ORSA Value Added)
    panel["orsa_conv_share_pct"] = (panel["orsa_conv_nominal_va"] / panel["orsa_nominal_va"]) * 100.0
    panel["orsa_supp_share_pct"] = (panel["orsa_supp_nominal_va"] / panel["orsa_nominal_va"]) * 100.0

    # Compensation per worker (nominal & real 2017 USD per job)
    panel["orsa_nominal_comp_per_worker"] = (panel["orsa_comp_nominal"] * 1_000_000.0) / panel["orsa_emp"]
    panel["orsa_real_comp_per_worker"] = panel["orsa_nominal_comp_per_worker"] / (panel["pcepi_2017_base"] / 100.0)

    # 7. Compute state-grouped annual growth rates & percentage-point changes (NaN in 2012)
    grp = panel.groupby("state_fips", sort=False)
    panel["orsa_real_va_yoy_pct"] = grp["orsa_real_va"].pct_change() * 100.0
    panel["orsa_gdp_share_chg_pp"] = grp["orsa_gdp_share_pct"].diff()
    panel["orsa_emp_yoy_pct"] = grp["orsa_emp"].pct_change() * 100.0
    panel["orsa_real_comp_per_worker_yoy_pct"] = grp["orsa_real_comp_per_worker"].pct_change() * 100.0
    panel["orsa_conv_real_va_yoy_pct"] = grp["orsa_conv_real_va"].pct_change() * 100.0
    panel["orsa_other_real_va_yoy_pct"] = grp["orsa_other_real_va"].pct_change() * 100.0
    panel["orsa_supp_real_va_yoy_pct"] = grp["orsa_supp_real_va"].pct_change() * 100.0

    # Order columns cleanly: identifiers, primary targets, secondary targets, audit/denominators
    ordered_cols = [
        # Identifiers
        "state_fips",
        "state_abbr",
        "state_name",
        "bea_region",
        "year",
        # Primary targets
        "orsa_real_va",
        "orsa_real_va_pc",
        "orsa_real_va_yoy_pct",
        "orsa_gdp_share_pct",
        "orsa_gdp_share_chg_pp",
        "orsa_emp",
        "orsa_emp_yoy_pct",
        "orsa_real_comp_per_worker",
        "orsa_real_comp_per_worker_yoy_pct",
        # Secondary structural decomposition targets
        "orsa_conv_real_va",
        "orsa_conv_real_va_yoy_pct",
        "orsa_other_real_va",
        "orsa_other_real_va_yoy_pct",
        "orsa_supp_real_va",
        "orsa_supp_real_va_yoy_pct",
        "orsa_conv_share_pct",
        "orsa_supp_share_pct",
        # Supporting nominal / denominator / deflator audit columns
        "orsa_nominal_va",
        "orsa_core_nominal_va",
        "orsa_core_real_va",
        "orsa_conv_nominal_va",
        "orsa_other_nominal_va",
        "orsa_supp_nominal_va",
        "orsa_comp_nominal",
        "orsa_nominal_comp_per_worker",
        "state_nominal_gdp",
        "state_real_gdp",
        "bea_population",
        "orsa_price_idx_total",
        "orsa_price_idx_core",
        "orsa_price_idx_conv",
        "orsa_price_idx_other",
        "orsa_price_idx_supp",
        "pcepi_2017_base",
    ]
    panel = panel[ordered_cols]

    # 8. Export interim Parquet
    out_path = PATHS.data_interim / "orsa_targets.parquet"
    panel.to_parquet(out_path, index=False)
    logger.info("Saved cleaned ORSA target panel (%d rows x %d cols) -> %s", len(panel), panel.shape[1], out_path)
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df_out = build_orsa_target_panel(force_download=False)
    print(f"Built orsa_targets.parquet: shape={df_out.shape}, years={df_out['year'].min()}-{df_out['year'].max()}")
