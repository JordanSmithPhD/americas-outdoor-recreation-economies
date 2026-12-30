"""Core verification tests for published benchmarks, TreeSHAP clustering, offline map data, and manuscript figures."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PATHS
from src.constants import VALID_STATE_FIPS
from src.visualization.generate_manuscript_figures import (
    DEFAULT_MANUSCRIPT_FIG_DIR,
    MANUSCRIPT_FIGURE_FILES,
)
from src.visualization.generate_policy_figures import _load_us_states_gdf
from src.visualization.usu_economist_viz import COLORS, set_theme


def test_vendored_style_and_offline_shapefile_load() -> None:
    applied = set_theme(mode="print")
    assert applied["mode"] == "print"
    assert COLORS["aggie_blue"] == "#0F2439"

    shp_zip = PATHS.data_processed / "cb_2023_us_state_20m.zip"
    assert shp_zip.is_file() and shp_zip.stat().st_size > 100_000
    gdf = _load_us_states_gdf()
    assert len(gdf) == 50
    assert set(gdf["state_fips"].unique()) == VALID_STATE_FIPS


def test_headline_orsa_national_and_accounting_benchmarks() -> None:
    df = pd.read_parquet(PATHS.data_processed / "panel.parquet")
    d12 = df[df["year"] == 2012]
    d25 = df[df["year"] == 2025]

    real_va_12 = float(d12["orsa_real_va"].sum()) / 1e3
    real_va_25 = float(d25["orsa_real_va"].sum()) / 1e3
    nom_va_25 = float(d25["orsa_nominal_va"].sum()) / 1e3
    real_growth_pct = ((real_va_25 / real_va_12) - 1.0) * 100.0
    jobs_added = float(d25["orsa_emp"].sum() - d12["orsa_emp"].sum())

    assert abs(real_va_12 - 379.7) < 0.1
    assert abs(real_va_25 - 538.2) < 0.1
    assert abs(nom_va_25 - 702.4) < 0.1
    assert abs(real_growth_pct - 41.8) < 0.1
    assert abs(jobs_added - 813_812) < 10.0

    # Base-year 2017 real == nominal identity
    d17 = df[df["year"] == 2017]
    assert np.allclose(d17["orsa_real_va"], d17["orsa_nominal_va"], rtol=1e-6)

    # Supporting vs. conventional volatility ratio across 2013-2025 (n = 650)
    post = df[df["year"] >= 2013]
    ratio = float(post["orsa_supp_real_va_yoy_pct"].std(ddof=1) / post["orsa_conv_real_va_yoy_pct"].std(ddof=1))
    assert abs(ratio - 4.01) < 0.03


def test_headline_treeshap_and_doubleml_benchmarks() -> None:
    dom_df = pd.read_csv(PATHS.outputs_tables / "shap_domain_importance.csv")
    piv = dom_df.pivot(index="spec_key", columns="domain", values="domain_pct_share")
    assert abs(float(piv.loc["orsa_real_va_yoy_pct", "economic"]) - 69.7) < 0.2
    assert abs(float(piv.loc["orsa_real_va_yoy_pct_nocovid", "economic"]) - 56.3) < 0.2
    assert abs(float(piv.loc["orsa_gdp_share_pct", "environmental"] + piv.loc["orsa_gdp_share_pct", "social"]) - 71.2) < 0.2

    dml_df = pd.read_csv(PATHS.outputs_tables / "dml_ate_results.csv")
    lvl = dml_df[dml_df["spec_key"] == "log_orsa_real_va_pc"].set_index("treatment")
    parks_pct = (np.exp(float(lvl.loc["parks_rec_exp_real_pc_lag1", "dml_ate"])) - 1.0) * 100.0
    smoke_pct = (np.exp(float(lvl.loc["poor_air_quality_days", "dml_ate"])) - 1.0) * 100.0
    oor_pct = (np.exp(float(lvl.loc["has_state_oor", "dml_ate"])) - 1.0) * 100.0

    assert abs(parks_pct - 3.93) < 0.05
    assert float(lvl.loc["parks_rec_exp_real_pc_lag1", "dml_pvalue"]) < 1e-6
    assert abs(smoke_pct - (-13.02)) < 0.05
    assert float(lvl.loc["poor_air_quality_days", "dml_pvalue"]) < 1e-9
    assert abs(oor_pct - 3.43) < 0.05


def test_supervised_treeshap_archetype_clustering_outputs() -> None:
    val_path = PATHS.outputs_tables / "treeshap_archetype_validation.csv"
    cl_path = PATHS.outputs_tables / "treeshap_archetype_clusters.csv"
    pr_path = PATHS.outputs_tables / "treeshap_archetype_profiles.csv"

    for p in (val_path, cl_path, pr_path):
        assert p.is_file() and p.stat().st_size > 100, f"Missing clustering table: {p}"

    val = pd.read_csv(val_path).set_index("k")
    assert list(val.index) == [2, 3, 4, 5, 6]
    assert abs(float(val.loc[3, "calinski_harabasz"]) - 12.53) < 0.05
    assert abs(float(val.loc[3, "ward_kmeans_ari"]) - 0.759) < 0.01
    assert int(val.loc[3, "ward_kmeans_match_n"]) == 46
    assert abs(float(val.loc[3, "seed50_mean_ari"]) - 0.940) < 0.02
    assert val.loc[3, "cluster_sizes"] == "[9, 15, 26]"

    cl = pd.read_csv(cl_path, dtype={"state_fips": str})
    assert len(cl) == 50
    assert set(cl["state_fips"].str.zfill(2).unique()) == VALID_STATE_FIPS
    assert sorted(cl["archetype"].value_counts().tolist()) == [9, 15, 26]

    pr = pd.read_csv(pr_path)
    assert len(pr) == 3
    assert int(pr["n_states"].sum()) == 50


def test_manuscript_and_si_vector_figures_exist_and_valid() -> None:
    for fname in MANUSCRIPT_FIGURE_FILES:
        fpath = DEFAULT_MANUSCRIPT_FIG_DIR / fname
        assert fpath.is_file(), f"Missing manuscript/SI figure: {fpath}"
        assert fpath.stat().st_size > 15_000, f"Suspiciously small PDF figure: {fpath}"
        assert fpath.read_bytes()[:5] == b"%PDF-", f"Invalid PDF header in {fpath}"
