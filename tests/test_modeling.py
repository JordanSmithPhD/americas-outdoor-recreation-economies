"""Pytest suite verifying Step 4 panel CV invariants, regularization, TreeSHAP, DML, and TWFE."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import PATHS
from src.modeling.panel_cv import (
    MODEL_FEATURES,
    get_feature_domain_map,
    iter_expanding_window_splits,
    iter_loso_splits,
    iter_spatial_block_splits,
    prepare_modeling_frame,
)


def test_panel_cv_splits_enforce_strict_temporal_and_group_separation() -> None:
    panel = pd.read_parquet(PATHS.data_processed / "panel.parquet")
    df = prepare_modeling_frame(panel, "orsa_real_va_yoy_pct", exclude_covid=False, min_year=2013)

    # 1. Expanding-Window Temporal CV: max(train year) < min(val year) on every fold
    exp_splits = list(iter_expanding_window_splits(df))
    assert len(exp_splits) == 6  # 2020..2025
    for sp in exp_splits:
        assert df.iloc[sp.train_idx]["year"].max() < df.iloc[sp.val_idx]["year"].min()
        assert len(sp.val_idx) == 50

    # 2. Spatial-Block CV: 8 disjoint BEA Economic Regions covering all rows once
    spat_splits = list(iter_spatial_block_splits(df))
    assert len(spat_splits) == 8
    seen_val = []
    for sp in spat_splits:
        tr_reg = set(df.iloc[sp.train_idx]["bea_region"].unique())
        va_reg = set(df.iloc[sp.val_idx]["bea_region"].unique())
        assert tr_reg.isdisjoint(va_reg)
        seen_val.extend(sp.val_idx.tolist())
    assert sorted(seen_val) == list(range(len(df)))

    # 3. LOSO CV: 50 disjoint states covering all rows once
    loso_splits = list(iter_loso_splits(df))
    assert len(loso_splits) == 50
    for sp in loso_splits:
        tr_st = set(df.iloc[sp.train_idx]["state_fips"].unique())
        va_st = set(df.iloc[sp.val_idx]["state_fips"].unique())
        assert len(va_st) == 1 and tr_st.isdisjoint(va_st)


def test_feature_domain_map_covers_all_four_domains() -> None:
    dom_map = get_feature_domain_map()
    assert set(dom_map.keys()) == set(MODEL_FEATURES)
    assert set(dom_map.values()) == {"social", "political", "economic", "environmental"}


def test_tier1_outputs_and_strict_regularization() -> None:
    cv_path = PATHS.outputs_tables / "cv_performance_summary.csv"
    hp_path = PATHS.outputs / "modeling" / "tuned_hyperparameters.json"
    assert cv_path.is_file() and hp_path.is_file()

    cv_df = pd.read_csv(cv_path)
    assert {"expanding_window", "spatial_block_bea", "loso_state"}.issubset(set(cv_df["cv_scheme"].unique()))
    assert {"elastic_net_fe", "random_forest", "xgboost", "lightgbm", "catboost"} == set(cv_df["model"].unique())
    assert np.isfinite(cv_df["rmse"]).all()
    assert np.isfinite(cv_df["mae"]).all()

    hp = json.loads(hp_path.read_text(encoding="utf-8"))
    for spec_key, model_dict in hp["params"].items():
        for mname, params in model_dict.items():
            if "max_depth" in params:
                assert params["max_depth"] <= 4, f"Regularization violation: {spec_key}/{mname} max_depth > 4"
            if "depth" in params:
                assert params["depth"] <= 4, f"Regularization violation: {spec_key}/{mname} depth > 4"


def test_tier2_shap_additivity_and_domain_shares() -> None:
    dom_path = PATHS.outputs_tables / "shap_domain_importance.csv"
    glob_path = PATHS.outputs_tables / "shap_global_importance.csv"
    shap_main = PATHS.outputs / "modeling" / "shap" / "shap_values_orsa_real_va_yoy_pct.parquet"
    inter_main = PATHS.outputs / "modeling" / "shap" / "shap_interactions_orsa_real_va_yoy_pct.csv"
    wf_main = PATHS.outputs / "modeling" / "shap" / "state_waterfalls_orsa_real_va_yoy_pct.csv"

    for p in (dom_path, glob_path, shap_main, inter_main, wf_main):
        assert p.is_file(), f"Missing Tier 2 SHAP artifact: {p}"

    # Verify domain shares sum to 100% per target spec
    dom_df = pd.read_csv(dom_path)
    sums = dom_df.groupby("spec_key")["domain_pct_share"].sum()
    assert np.allclose(sums.to_numpy(), 100.0, atol=0.1)

    # Verify exact TreeSHAP additivity on headline target: base_value + sum(shap_i) == y_pred
    s_df = pd.read_parquet(shap_main)
    shap_cols = [c for c in s_df.columns if c.startswith("shap__")]
    recon = s_df["base_value"].to_numpy() + s_df[shap_cols].sum(axis=1).to_numpy()
    max_err = float(np.max(np.abs(recon - s_df["y_pred"].to_numpy())))
    assert max_err < 1e-2, f"TreeSHAP additivity residual too large: {max_err}"


def test_tier3_dml_and_twfe_outputs_valid_and_finite() -> None:
    dml_path = PATHS.outputs_tables / "dml_ate_results.csv"
    het_path = PATHS.outputs_tables / "dml_cate_heterogeneity.csv"
    twfe_path = PATHS.outputs_tables / "twfe_regression_results.csv"
    comp_path = PATHS.outputs_tables / "twfe_vs_dml_comparison.csv"
    st_cate_path = PATHS.outputs / "modeling" / "dml_state_cates.csv"

    for p in (dml_path, het_path, twfe_path, comp_path, st_cate_path):
        assert p.is_file(), f"Missing Tier 3 artifact: {p}"

    dml_df = pd.read_csv(dml_path)
    assert len(dml_df) >= 20
    assert np.isfinite(dml_df["dml_ate"]).all()
    assert (dml_df["dml_se"] > 0).all()
    assert dml_df["dml_pvalue"].between(0.0, 1.0).all()

    twfe_df = pd.read_csv(twfe_path)
    assert np.isfinite(twfe_df["coef"]).all()
    assert (twfe_df["se_driscoll_kraay"] > 0).all()
    assert (twfe_df["se_state_clustered"] > 0).all()
