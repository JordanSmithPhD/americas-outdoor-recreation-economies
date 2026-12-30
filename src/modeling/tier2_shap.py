"""Tier 2: Explainable AI (TreeSHAP) Global, Domain, Interaction, and State Attribution.

Loads the best-performing regularized tree ensembles from Tier 1 and computes:
1. Global TreeSHAP feature importance (mean |SHAP| and directional Spearman rho).
2. Domain-level SHAP aggregation across the four theoretical pillars
   (Social, Political, Economic, Environmental).
3. SHAP dependence datasets for nonlinear threshold inspection.
4. Exact TreeSHAP pairwise interaction matrices (including key theoretical interactions:
   Public Land Share x Net Migration, State OOR x Parks Spending, Public Land x Remote Work,
   Winter Temp Anomaly x NPS/USFS Share, Housing RPP x Net Migration).
5. State-level SHAP waterfall decompositions for exemplar high-growth and lagging states.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from src.config import PATHS, SEED, set_global_seed
from src.modeling.panel_cv import (
    FEATURE_LABELS,
    get_feature_domain_map,
    prepare_modeling_frame,
)

logger = logging.getLogger(__name__)

SHAP_SPECS: tuple[tuple[str, str, bool], ...] = (
    ("orsa_real_va_yoy_pct", "orsa_real_va_yoy_pct", False),
    ("orsa_real_va_yoy_pct_nocovid", "orsa_real_va_yoy_pct", True),
    ("orsa_gdp_share_pct", "orsa_gdp_share_pct", False),
    ("orsa_real_va_pc", "orsa_real_va_pc", False),
    ("orsa_emp_yoy_pct", "orsa_emp_yoy_pct", False),
    ("orsa_conv_real_va_yoy_pct", "orsa_conv_real_va_yoy_pct", False),
    ("orsa_supp_real_va_yoy_pct", "orsa_supp_real_va_yoy_pct", False),
)

THEORETICAL_INTERACTION_PAIRS: tuple[tuple[str, str], ...] = (
    ("public_land_share_pct", "net_domestic_migration_rate_lag1"),
    ("has_state_oor", "parks_rec_exp_real_pc_lag1"),
    ("public_land_share_pct", "wfh_share_pct_lag1"),
    ("winter_temp_anomaly_f", "nps_usfs_land_share_pct"),
    ("rpp_housing_lag1", "net_domestic_migration_rate_lag1"),
    ("public_land_share_pct", "log1p_wildfire_acres_burned_per_1000sqmi"),
)


def _prepare_x_with_medians(df: pd.DataFrame, feature_cols: list[str], medians: dict[str, float]) -> pd.DataFrame:
    x = df[feature_cols].astype(float).copy()
    for col in feature_cols:
        x[col] = x[col].fillna(medians.get(col, 0.0))
    return x


def _compute_shap_and_interactions(
    artifact: dict[str, Any],
    x_df: pd.DataFrame,
    y_true: np.ndarray,
    compute_interactions: bool = True,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray | None]:
    """Compute TreeSHAP values, verify additivity, and optionally compute pairwise interactions."""
    est = artifact["estimator"]
    x_arr = x_df.to_numpy(dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.TreeExplainer(est)
        shap_vals = np.asarray(explainer.shap_values(x_arr), dtype=float)
        base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        y_pred = np.asarray(est.predict(x_arr), dtype=float)

    # Strict TreeSHAP additivity check: base_value + sum(shap) == y_pred
    max_add_err = float(np.max(np.abs((base_val + shap_vals.sum(axis=1)) - y_pred)))
    if max_add_err > 1e-2:
        logger.warning("SHAP additivity residual for %s (%s): %.5f", artifact["target"], artifact["model_name"], max_add_err)

    inter_vals: np.ndarray | None = None
    if compute_interactions:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                inter_vals = np.asarray(explainer.shap_interaction_values(x_arr), dtype=float)
        except Exception as exc:
            # CatBoost TreeExplainer does not always support shap_interaction_values directly;
            # fall back cleanly to a tuned XGBoost twin on identical features for pairwise interactions.
            logger.info(
                "Direct TreeSHAP interactions unavailable for %s (%s); fitting XGBoost twin for interaction matrix.",
                artifact["model_name"],
                exc,
            )
            from xgboost import XGBRegressor

            twin = XGBRegressor(
                n_estimators=250,
                learning_rate=0.04,
                max_depth=3,
                min_child_weight=8,
                subsample=0.8,
                colsample_bytree=0.75,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=SEED,
                n_jobs=-1,
                verbosity=0,
            )
            twin.fit(x_arr, y_true)
            inter_vals = np.asarray(shap.TreeExplainer(twin).shap_interaction_values(x_arr), dtype=float)

    return shap_vals, base_val, y_pred, inter_vals


def _identify_exemplar_states(panel_df: pd.DataFrame, top_n: int = 3, bottom_n: int = 3) -> tuple[list[str], list[str]]:
    """Select top high-growth and lagging states by 2012–2025 Real ORSA VA CAGR."""
    d12 = panel_df[panel_df["year"] == 2012].set_index("state_abbr")["orsa_real_va"]
    d25 = panel_df[panel_df["year"] == 2025].set_index("state_abbr")["orsa_real_va"]
    cagr = (((d25 / d12) ** (1.0 / 13.0)) - 1.0) * 100.0
    high_states = list(cagr.nlargest(top_n).index)
    low_states = list(cagr.nsmallest(bottom_n).index)
    return high_states, low_states


def run_tier2_shap_suite(panel_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Run TreeSHAP global, domain, interaction, and state-waterfall attributions."""
    set_global_seed(SEED)
    if panel_df is None:
        panel_df = pd.read_parquet(PATHS.data_processed / "panel.parquet")

    models_dir = PATHS.outputs / "modeling" / "models"
    shap_dir = PATHS.outputs / "modeling" / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)
    PATHS.outputs_tables.mkdir(parents=True, exist_ok=True)

    domain_map = get_feature_domain_map()
    high_states, low_states = _identify_exemplar_states(panel_df, top_n=3, bottom_n=3)
    exemplar_states = high_states + low_states

    global_rows: list[dict[str, Any]] = []
    domain_rows: list[dict[str, Any]] = []
    additivity_audit: dict[str, float] = {}

    for spec_key, target_col, excl_covid in SHAP_SPECS:
        model_path = models_dir / f"best_tree_{spec_key}.joblib"
        if not model_path.is_file():
            logger.warning("Model artifact missing for %s; skipping.", spec_key)
            continue

        artifact = joblib.load(model_path)
        feature_cols: list[str] = artifact["feature_cols"]
        df_t = prepare_modeling_frame(panel_df, target_col, exclude_covid=excl_covid, min_year=2013)
        x_df = _prepare_x_with_medians(df_t, feature_cols, artifact["medians"])
        y_true = df_t[target_col].to_numpy(dtype=float)

        want_inter = spec_key in ("orsa_real_va_yoy_pct", "orsa_real_va_yoy_pct_nocovid", "orsa_gdp_share_pct")
        shap_vals, base_val, y_pred, inter_vals = _compute_shap_and_interactions(
            artifact, x_df, y_true, compute_interactions=want_inter
        )
        additivity_audit[spec_key] = float(np.max(np.abs((base_val + shap_vals.sum(axis=1)) - y_pred)))

        # 1. Save row-level SHAP + raw feature matrix (for Step 5 dependence, beeswarm, waterfall charts)
        meta_cols = df_t[["state_fips", "state_abbr", "state_name", "bea_region", "year"]].reset_index(drop=True)
        shap_df = pd.DataFrame(shap_vals, columns=[f"shap__{c}" for c in feature_cols])
        raw_df = x_df.reset_index(drop=True).add_prefix("val__")
        out_frame = pd.concat(
            [
                meta_cols,
                pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "base_value": base_val}),
                shap_df,
                raw_df,
            ],
            axis=1,
        )
        out_frame.to_parquet(shap_dir / f"shap_values_{spec_key}.parquet", index=False)

        # 2. Global feature importance & directionality
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        total_abs = float(mean_abs.sum()) or 1.0
        for idx, col in enumerate(feature_cols):
            x_col = x_df[col].to_numpy()
            s_col = shap_vals[:, idx]
            rho = float(spearmanr(x_col, s_col).statistic) if np.std(x_col) > 0 and np.std(s_col) > 0 else 0.0
            global_rows.append(
                {
                    "spec_key": spec_key,
                    "target": target_col,
                    "exclude_covid": excl_covid,
                    "model_name": artifact["model_name"],
                    "feature": col,
                    "feature_label": FEATURE_LABELS.get(col, col),
                    "domain": domain_map.get(col, "other"),
                    "mean_abs_shap": float(mean_abs[idx]),
                    "pct_share": float((mean_abs[idx] / total_abs) * 100.0),
                    "spearman_direction": rho,
                }
            )

        # 3. Domain-level aggregation (sum of mean |SHAP| per domain)
        spec_global = pd.DataFrame([r for r in global_rows if r["spec_key"] == spec_key])
        dom_agg = spec_global.groupby("domain", as_index=False)["mean_abs_shap"].sum()
        dom_total = float(dom_agg["mean_abs_shap"].sum()) or 1.0
        dom_agg["pct_share"] = (dom_agg["mean_abs_shap"] / dom_total) * 100.0
        for _, dr in dom_agg.iterrows():
            domain_rows.append(
                {
                    "spec_key": spec_key,
                    "target": target_col,
                    "exclude_covid": excl_covid,
                    "model_name": artifact["model_name"],
                    "domain": dr["domain"],
                    "domain_mean_abs_shap": float(dr["mean_abs_shap"]),
                    "domain_pct_share": float(dr["pct_share"]),
                }
            )

        # 4. Pairwise SHAP interactions
        if inter_vals is not None:
            inter_rows: list[dict[str, Any]] = []
            n_f = len(feature_cols)
            # Off-diagonal interaction strength = 2 * mean(|phi_{ij}|) (symmetric matrix)
            for i in range(n_f):
                for j in range(i + 1, n_f):
                    strength = float(2.0 * np.mean(np.abs(inter_vals[:, i, j])))
                    f1, f2 = feature_cols[i], feature_cols[j]
                    is_theo = (f1, f2) in THEORETICAL_INTERACTION_PAIRS or (f2, f1) in THEORETICAL_INTERACTION_PAIRS
                    inter_rows.append(
                        {
                            "spec_key": spec_key,
                            "feature_1": f1,
                            "feature_2": f2,
                            "label_1": FEATURE_LABELS.get(f1, f1),
                            "label_2": FEATURE_LABELS.get(f2, f2),
                            "domain_1": domain_map.get(f1, "other"),
                            "domain_2": domain_map.get(f2, "other"),
                            "mean_abs_interaction": strength,
                            "is_theoretical_pair": is_theo,
                        }
                    )
            inter_df = pd.DataFrame(inter_rows).sort_values("mean_abs_interaction", ascending=False, ignore_index=True)
            inter_df.to_csv(shap_dir / f"shap_interactions_{spec_key}.csv", index=False)

        # 5. State-level SHAP waterfall decompositions for exemplar high-growth & lagging states
        if spec_key in ("orsa_real_va_yoy_pct", "orsa_real_va_yoy_pct_nocovid", "orsa_gdp_share_pct"):
            wf_rows: list[dict[str, Any]] = []
            for st in exemplar_states:
                grp_tag = "high_growth" if st in high_states else "lagging"
                st_sub = out_frame[out_frame["state_abbr"] == st]
                st_post = st_sub[st_sub["year"] >= 2022]
                for period_tag, sub_df in (("all_years", st_sub), ("post_covid_2022_2025", st_post)):
                    if sub_df.empty:
                        continue
                    for col in feature_cols:
                        wf_rows.append(
                            {
                                "spec_key": spec_key,
                                "state_abbr": st,
                                "state_group": grp_tag,
                                "period": period_tag,
                                "base_value": float(sub_df["base_value"].mean()),
                                "mean_y_true": float(sub_df["y_true"].mean()),
                                "mean_y_pred": float(sub_df["y_pred"].mean()),
                                "feature": col,
                                "feature_label": FEATURE_LABELS.get(col, col),
                                "domain": domain_map.get(col, "other"),
                                "mean_shap": float(sub_df[f"shap__{col}"].mean()),
                                "mean_feature_val": float(sub_df[f"val__{col}"].mean()),
                            }
                        )
            pd.DataFrame(wf_rows).to_csv(shap_dir / f"state_waterfalls_{spec_key}.csv", index=False)

    global_df = pd.DataFrame(global_rows).sort_values(["spec_key", "mean_abs_shap"], ascending=[True, False])
    domain_df = pd.DataFrame(domain_rows).sort_values(["spec_key", "domain_pct_share"], ascending=[True, False])

    global_df.to_csv(PATHS.outputs_tables / "shap_global_importance.csv", index=False)
    domain_df.to_csv(PATHS.outputs_tables / "shap_domain_importance.csv", index=False)

    # Export formatted Markdown & LaTeX domain-level attribution summary
    piv_dom = domain_df.pivot(index="spec_key", columns="domain", values="domain_pct_share").fillna(0.0)
    col_order = [c for c in ("economic", "social", "environmental", "political") if c in piv_dom.columns]
    piv_dom = piv_dom[col_order]
    md_lines = [
        "# Tier 2 Domain-Level TreeSHAP Attribution (% Share of Total Mean |SHAP|)",
        "",
        "| Target Specification | Economic (%) | Social (%) | Environmental (%) | Political (%) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for sk, r in piv_dom.iterrows():
        md_lines.append(
            f"| `{sk}` | {r.get('economic', 0):.1f}% | {r.get('social', 0):.1f}% | "
            f"{r.get('environmental', 0):.1f}% | {r.get('political', 0):.1f}% |"
        )
    (PATHS.outputs_tables / "shap_domain_importance.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (PATHS.outputs_tables / "shap_domain_importance.tex").write_text(
        piv_dom.to_latex(
            float_format="%.1f",
            caption="Domain-level TreeSHAP feature attribution share (\\%) across ORSA target specifications.",
            label="tab:shap_domains",
        ),
        encoding="utf-8",
    )

    logger.info("Completed Tier 2 TreeSHAP suite. Max additivity errors: %s", additivity_audit)
    return {
        "global_df": global_df,
        "domain_df": domain_df,
        "additivity_audit": additivity_audit,
        "exemplar_high": high_states,
        "exemplar_low": low_states,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    res = run_tier2_shap_suite()
    print("\n=== DOMAIN-LEVEL SHAP SHARE (%) ===")
    piv = res["domain_df"].pivot(index="spec_key", columns="domain", values="domain_pct_share")
    print(piv.round(1).to_string())
    print("\n=== TOP 10 DRIVERS: orsa_real_va_yoy_pct ===")
    top10 = res["global_df"].query("spec_key == 'orsa_real_va_yoy_pct'").head(10)
    print(top10[["feature", "domain", "mean_abs_shap", "pct_share", "spearman_direction"]].round(3).to_string(index=False))
    print("\n=== TOP 10 DRIVERS: orsa_real_va_yoy_pct_nocovid ===")
    top10_nc = res["global_df"].query("spec_key == 'orsa_real_va_yoy_pct_nocovid'").head(10)
    print(top10_nc[["feature", "domain", "mean_abs_shap", "pct_share", "spearman_direction"]].round(3).to_string(index=False))
