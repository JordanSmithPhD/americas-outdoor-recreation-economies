"""Optional full raw-data ingestion and panel assembly runner (``make ingest``).

Re-fetches all public federal APIs and statistical releases into ``data/raw/``,
builds modular interim tables in ``data/interim/``, and assembles the canonical
50-state x 14-year panel in ``data/processed/``.

Requires free API keys set in ``.env`` (see ``.env.example``):
- ``BEA_API_KEY``
- ``CENSUS_API_KEY``
- ``FRED_API_KEY``
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys

from dotenv import load_dotenv

from src.config import PATHS

logger = logging.getLogger(__name__)

INGESTION_MODULES: tuple[str, ...] = (
    "src.ingestion.bea_orsa",
    "src.ingestion.census_demographics",
    "src.ingestion.cdc_health",
    "src.ingestion.policy_institutional",
    "src.ingestion.economic_macro",
    "src.ingestion.infrastructure",
    "src.ingestion.environmental_amenities",
    "src.ingestion.noaa_climate",
    "src.ingestion.environmental_hazards",
    "src.processing.build_panel",
)

REQUIRED_ENV_VARS: tuple[str, ...] = ("BEA_API_KEY", "CENSUS_API_KEY", "FRED_API_KEY")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    load_dotenv(PATHS.root / ".env")
    missing = [var for var in REQUIRED_ENV_VARS if not os.getenv(var)]
    if missing:
        raise RuntimeError(
            "Missing required API keys in environment or .env: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and supply free API keys before running `make ingest`."
        )

    for module in INGESTION_MODULES:
        logger.info("Running %s ...", module)
        subprocess.run([sys.executable, "-m", module], cwd=PATHS.root, check=True)

    logger.info("Full raw ingestion and panel assembly completed.")


if __name__ == "__main__":
    main()
