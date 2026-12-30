"""CDC BRFSS / DNPAO Active-Lifestyle & Health Proxy Ingestion Pipeline (2012–2025).

Pulls official state-level Behavioral Risk Factor Surveillance System (BRFSS) prevalence
estimates from the CDC Division of Nutrition, Physical Activity, and Obesity (DNPAO)
open Socrata API (dataset ``hn4x-zwk7``, overall adult stratification ``OVR``):
- ``physical_inactivity_pct`` (QuestionID ``Q047``): % adults reporting no leisure-time physical activity.
- ``obesity_prevalence_pct`` (QuestionID ``Q036``): % adults aged 18+ with obesity (BMI >= 30).

Outputs:
- Raw JSON + SHA-256 manifest in ``data/raw/cdc_health/``
- Cleaned 50-state x 14-year panel at ``data/interim/cdc_health.parquet``
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from src.config import PATHS, load_settings
from src.constants import ABBR_TO_FIPS, get_states_dataframe
from src.ingestion.http_utils import build_http_session, download_cached, write_manifest

logger = logging.getLogger(__name__)

CDC_DNPAO_URL = "https://data.cdc.gov/resource/hn4x-zwk7.json"
QUESTION_MAP = {
    "Q047": "physical_inactivity_pct",
    "Q036": "obesity_prevalence_pct",
}


def build_cdc_health_panel(force_download: bool = False) -> pd.DataFrame:
    """Download and clean CDC BRFSS physical inactivity & obesity state panel (2012–2025)."""
    settings = load_settings()
    start_year = int(settings["panel"]["start_year"])
    end_year = int(settings["panel"]["end_year"])

    raw_dir = PATHS.data_raw / "cdc_health"
    raw_dir.mkdir(parents=True, exist_ok=True)
    PATHS.data_interim.mkdir(parents=True, exist_ok=True)

    session = build_http_session()
    dest = raw_dir / "cdc_dnpao_brfss_q047_q036.json"
    params = {
        "$select": "yearstart,locationabbr,questionid,data_value",
        "$where": (
            f"stratificationcategoryid1='OVR' AND questionid in('Q047','Q036') "
            f"AND yearstart>='{start_year}' AND yearstart<='{end_year}'"
        ),
        "$limit": 5000,
    }
    meta = download_cached(
        session,
        CDC_DNPAO_URL,
        dest,
        params=params,
        redacted_url=f"{CDC_DNPAO_URL}?questionid in (Q047,Q036)&stratification=OVR",
        force=force_download,
    )
    write_manifest(raw_dir, "src/ingestion/cdc_health.py", [meta], panel_years=[start_year, end_year])

    records = json.loads(dest.read_text(encoding="utf-8"))
    raw_df = pd.DataFrame(records)
    raw_df["state_fips"] = raw_df["locationabbr"].map(ABBR_TO_FIPS)
    raw_df = raw_df.dropna(subset=["state_fips"]).copy()
    raw_df["year"] = raw_df["yearstart"].astype(int)
    raw_df["metric"] = raw_df["questionid"].map(QUESTION_MAP)
    raw_df["value"] = pd.to_numeric(raw_df["data_value"], errors="coerce")

    pivoted = (
        raw_df.pivot_table(index=["state_fips", "year"], columns="metric", values="value", aggfunc="mean")
        .reset_index()
    )
    pivoted.columns.name = None

    spine = get_states_dataframe()[["state_fips"]].merge(
        pd.DataFrame({"year": list(range(start_year, end_year + 1))}), how="cross"
    )
    panel = spine.merge(pivoted, on=["state_fips", "year"], how="left", validate="one_to_one").sort_values(
        ["state_fips", "year"], ignore_index=True
    )

    out_path = PATHS.data_interim / "cdc_health.parquet"
    panel.to_parquet(out_path, index=False)
    logger.info("Saved cdc_health.parquet (%d rows x %d cols)", len(panel), panel.shape[1])
    return panel


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = build_cdc_health_panel()
    print(f"cdc_health: shape={df.shape}, nulls=\n{df.isna().sum()}")
