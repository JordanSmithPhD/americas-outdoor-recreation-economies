"""End-to-end deterministic Step 4 modeling orchestrator (Tier 1 ML + Tier 2 SHAP + Tier 3 DML & TWFE)."""

from __future__ import annotations

import logging

import pandas as pd

from src.config import PATHS, SEED, set_global_seed
from src.modeling.tier1_ml import run_tier1_suite
from src.modeling.tier2_shap import run_tier2_shap_suite
from src.modeling.tier3_causal_econ import run_tier3_causal_and_twfe

logger = logging.getLogger(__name__)


def run_all_modeling(
    n_trials_primary: int = 25,
    n_trials_secondary: int = 15,
    *,
    reuse_tuned_params: bool = False,
) -> None:
    set_global_seed(SEED)
    panel_df = pd.read_parquet(PATHS.data_processed / "panel.parquet")

    logger.info("Starting Tier 1 ML Suite (SEED=%d, reuse_tuned_params=%s)...", SEED, reuse_tuned_params)
    run_tier1_suite(
        panel_df,
        n_trials_primary=n_trials_primary,
        n_trials_secondary=n_trials_secondary,
        reuse_tuned_params=reuse_tuned_params,
    )

    logger.info("Starting Tier 2 TreeSHAP Suite...")
    run_tier2_shap_suite(panel_df)

    logger.info("Starting Tier 3 DoubleML + TWFE Suite...")
    run_tier3_causal_and_twfe(panel_df)

    logger.info("Step 4 modeling pipeline completed successfully.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_all_modeling()
