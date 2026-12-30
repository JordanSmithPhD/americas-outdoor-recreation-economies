"""One-command offline reproduction pipeline for *The Forces Driving America's Outdoor Recreation Economies*.

Validates the committed 50-state x 14-year panel (``data/processed/panel.{csv,parquet}``),
runs Tier 1–3 modeling (panel-aware ML benchmarks, exact TreeSHAP attribution, DoubleML & TWFE),
runs Supervised TreeSHAP State Archetype Clustering (k = 2..6 validation and k = 3 profiles),
regenerates all nine manuscript and Supplementary Information vector PDFs into
``outputs/figures/manuscript/``, and prints a benchmark verification summary.

Usage:
    uv run python -m src.reproduce                # Offline reproduction using locked Optuna hyperparameters
    uv run python -m src.reproduce --retune       # Full Optuna TPE hyperparameter re-search from scratch
    uv run python -m src.reproduce --skip-modeling  # Re-run clustering and manuscript figures only
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from src.config import PATHS, SEED, set_global_seed
from src.constants import VALID_STATE_FIPS
from src.modeling.archetype_clustering import run_archetype_clustering
from src.modeling.run_all import run_all_modeling
from src.visualization.generate_manuscript_figures import (
    DEFAULT_MANUSCRIPT_FIG_DIR,
    MANUSCRIPT_FIGURE_FILES,
    generate_all_manuscript_figures,
)

logger = logging.getLogger(__name__)


def _validate_processed_panel() -> pd.DataFrame:
    panel_path = PATHS.data_processed / "panel.parquet"
    if not panel_path.is_file():
        raise FileNotFoundError(f"Processed panel missing: {panel_path}")
    df = pd.read_parquet(panel_path)
    assert len(df) == 700, f"Expected 700 balanced state-year rows, got {len(df)}"
    assert set(df["state_fips"].astype(str).str.zfill(2).unique()) == VALID_STATE_FIPS
    assert int(df["year"].min()) == 2012 and int(df["year"].max()) == 2025
    return df


def _print_verification_summary(panel_df: pd.DataFrame, cluster_bundle: dict) -> None:
    d12 = panel_df[panel_df["year"] == 2012]
    d25 = panel_df[panel_df["year"] == 2025]
    real_va_12 = float(d12["orsa_real_va"].sum()) / 1e3
    real_va_25 = float(d25["orsa_real_va"].sum()) / 1e3
    nom_va_25 = float(d25["orsa_nominal_va"].sum()) / 1e3
    real_growth_pct = ((real_va_25 / real_va_12) - 1.0) * 100.0
    jobs_added = int(round(float(d25["orsa_emp"].sum() - d12["orsa_emp"].sum())))

    dom_df = pd.read_csv(PATHS.outputs_tables / "shap_domain_importance.csv")
    piv = dom_df.pivot(index="spec_key", columns="domain", values="domain_pct_share")
    econ_all = float(piv.loc["orsa_real_va_yoy_pct", "economic"])
    econ_nc = float(piv.loc["orsa_real_va_yoy_pct_nocovid", "economic"])
    env_soc_gdp = float(piv.loc["orsa_gdp_share_pct", "environmental"] + piv.loc["orsa_gdp_share_pct", "social"])

    shap_main = pd.read_parquet(PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_real_va_yoy_pct.parquet")
    shap_cols = [c for c in shap_main.columns if c.startswith("shap__")]
    max_add_err = float(
        np.max(np.abs((shap_main["base_value"].to_numpy() + shap_main[shap_cols].sum(axis=1).to_numpy()) - shap_main["y_pred"].to_numpy()))
    )

    dml_df = pd.read_csv(PATHS.outputs_tables / "dml_ate_results.csv")
    dml_lvl = dml_df[dml_df["spec_key"] == "log_orsa_real_va_pc"].set_index("treatment")
    parks_pct = (np.exp(float(dml_lvl.loc["parks_rec_exp_real_pc_lag1", "dml_ate"])) - 1.0) * 100.0
    smoke_pct = (np.exp(float(dml_lvl.loc["poor_air_quality_days", "dml_ate"])) - 1.0) * 100.0
    oor_pct = (np.exp(float(dml_lvl.loc["has_state_oor", "dml_ate"])) - 1.0) * 100.0

    val_k3 = cluster_bundle["validation_df"].set_index("k").loc[3]

    print("\n" + "=" * 72)
    print("REPRODUCTION VERIFICATION SUMMARY (SEED = 42)")
    print("=" * 72)
    print(f"Panel coverage:               50 states x 14 years (2012-2025, N = {len(panel_df)})")
    print(f"National real ORSA VA:        ${real_va_12:.1f}B -> ${real_va_25:.1f}B (2017$), +{real_growth_pct:.1f}% (${nom_va_25:.1f}B nominal 2025)")
    print(f"Wage & salary jobs added:     +{jobs_added:,}")
    print(f"TreeSHAP all-year Economic:   {econ_all:.1f}%  | Ex-COVID Economic: {econ_nc:.1f}%")
    print(f"TreeSHAP GDP share Env+Soc:   {env_soc_gdp:.1f}%  | Max additivity err: {max_add_err:.2e}")
    print(f"DoubleML parks (+$50/cap):    {parks_pct:+.2f}%  (p = {float(dml_lvl.loc['parks_rec_exp_real_pc_lag1', 'dml_pvalue']):.2e})")
    print(f"DoubleML smoke (+10 AQI>100): {smoke_pct:+.2f}% (p = {float(dml_lvl.loc['poor_air_quality_days', 'dml_pvalue']):.2e})")
    print(f"DoubleML active OOR:          {oor_pct:+.2f}%  (p = {float(dml_lvl.loc['has_state_oor', 'dml_pvalue']):.3f})")
    print(
        f"TreeSHAP clustering (k = 3):  CH = {val_k3['calinski_harabasz']:.2f}, "
        f"Ward-KM ARI = {val_k3['ward_kmeans_ari']:.3f} ({int(val_k3['ward_kmeans_match_n'])}/50), "
        f"50-seed ARI = {val_k3['seed50_mean_ari']:.3f}, sizes = {val_k3['cluster_sizes']}"
    )
    print(f"Manuscript & SI PDFs:         {len(MANUSCRIPT_FIGURE_FILES)} verified in {DEFAULT_MANUSCRIPT_FIG_DIR.relative_to(PATHS.root)}/")
    print("=" * 72 + "\n")


def reproduce(*, retune: bool = False, skip_modeling: bool = False) -> None:
    set_global_seed(SEED)
    panel_df = _validate_processed_panel()
    logger.info("Validated processed panel (%d rows x %d columns).", len(panel_df), panel_df.shape[1])

    if not skip_modeling:
        run_all_modeling(
            n_trials_primary=25,
            n_trials_secondary=15,
            reuse_tuned_params=not retune,
        )

    cluster_bundle = run_archetype_clustering(panel_df=panel_df, write_tables=True)
    generate_all_manuscript_figures(out_dir=DEFAULT_MANUSCRIPT_FIG_DIR, cluster_bundle=cluster_bundle)
    _print_verification_summary(panel_df, cluster_bundle)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce all empirical tables, clustering outputs, and manuscript figures offline."
    )
    parser.add_argument(
        "--retune",
        action="store_true",
        help="Re-run Optuna TPE hyperparameter search from scratch instead of using outputs/modeling/tuned_hyperparameters.json.",
    )
    parser.add_argument(
        "--skip-modeling",
        action="store_true",
        help="Skip Tier 1-3 refitting and regenerate archetype clustering tables and manuscript figures only.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    reproduce(retune=args.retune, skip_modeling=args.skip_modeling)


if __name__ == "__main__":
    main()
