"""Tier 1: Predictive Machine Learning Benchmarks & Panel-Aware Cross-Validation.

Trains, tunes (via deterministic Optuna with strict regularization `max_depth <= 4`),
and compares five model families:
1. Elastic Net (with State + Year Fixed Effects) — regularized linear benchmark
2. Random Forest
3. XGBoost
4. LightGBM
5. CatBoost

Evaluates across three complementary panel validation schemes:
- Expanding-Window Temporal CV (train 2013..y-1, validate y for y = 2020..2025; plus excl. COVID 2022–2025)
- Spatial-Block CV (8 BEA Economic Regions)
- Leave-One-State-Out (LOSO) CV (50 U.S. states)

Covers all primary targets, structural decomposition targets (Conventional vs. Supporting),
and a non-COVID sensitivity run (excluding 2020–2021).
"""

from __future__ import annotations

import json
import logging
import warnings
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from xgboost import XGBRegressor

from src.config import PATHS, SEED, load_settings, set_global_seed
from src.modeling.panel_cv import (
    MODEL_FEATURES,
    FoldSplit,
    build_fe_design_matrices,
    compute_regression_metrics,
    iter_expanding_window_splits,
    iter_inner_group_splits,
    iter_loso_splits,
    iter_spatial_block_splits,
    prepare_modeling_frame,
)
from src.processing.build_panel import PanelFoldPreprocessor

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_NAMES: tuple[str, ...] = (
    "elastic_net_fe",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "elastic_net_fe": "Elastic Net (State + Year FE)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}


def _instantiate_estimator(model_name: str, params: dict[str, Any], seed: int = SEED) -> Any:
    """Instantiate a regularized estimator with deterministic seed enforcement."""
    if model_name == "elastic_net_fe":
        return ElasticNet(
            alpha=float(params["alpha"]),
            l1_ratio=float(params["l1_ratio"]),
            max_iter=5000,
            random_state=seed,
        )
    if model_name == "random_forest":
        depth = min(int(params["max_depth"]), 4)
        return RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=depth,
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=float(params["max_features"]),
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "xgboost":
        depth = min(int(params["max_depth"]), 4)
        return XGBRegressor(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=depth,
            min_child_weight=float(params["min_child_weight"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params["colsample_bytree"]),
            reg_alpha=float(params["reg_alpha"]),
            reg_lambda=float(params["reg_lambda"]),
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    if model_name == "lightgbm":
        depth = min(int(params["max_depth"]), 4)
        num_leaves = min(int(params["num_leaves"]), 2**depth)
        return LGBMRegressor(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=depth,
            num_leaves=max(2, num_leaves),
            min_child_samples=int(params["min_child_samples"]),
            subsample=float(params["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(params["colsample_bytree"]),
            reg_alpha=float(params["reg_alpha"]),
            reg_lambda=float(params["reg_lambda"]),
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    if model_name == "catboost":
        depth = min(int(params["depth"]), 4)
        return CatBoostRegressor(
            iterations=int(params["iterations"]),
            learning_rate=float(params["learning_rate"]),
            depth=depth,
            l2_leaf_reg=float(params["l2_leaf_reg"]),
            subsample=float(params["subsample"]),
            bootstrap_type="Bernoulli",
            random_seed=seed,
            thread_count=2,
            verbose=0,
            allow_writing_files=False,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def _suggest_params(trial: optuna.Trial, model_name: str, hp_cfg: dict[str, Any]) -> dict[str, Any]:
    """Sample strictly regularized hyperparameters respecting config/settings.yaml bounds."""
    if model_name == "elastic_net_fe":
        cfg = hp_cfg["elastic_net"]
        return {
            "alpha": trial.suggest_float("alpha", cfg["alpha"][0], cfg["alpha"][1], log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", cfg["l1_ratio"][0], cfg["l1_ratio"][1]),
        }
    if model_name == "random_forest":
        cfg = hp_cfg["random_forest"]
        return {
            "n_estimators": trial.suggest_int("n_estimators", cfg["n_estimators"][0], min(400, cfg["n_estimators"][1]), step=50),
            "max_depth": trial.suggest_int("max_depth", cfg["max_depth"][0], min(4, cfg["max_depth"][1])),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", cfg["min_samples_leaf"][0], cfg["min_samples_leaf"][1]),
            "max_features": trial.suggest_float("max_features", cfg["max_features"][0], cfg["max_features"][1]),
        }
    if model_name == "xgboost":
        cfg = hp_cfg["xgboost"]
        return {
            "n_estimators": trial.suggest_int("n_estimators", cfg["n_estimators"][0], cfg["n_estimators"][1], step=50),
            "learning_rate": trial.suggest_float("learning_rate", cfg["learning_rate"][0], cfg["learning_rate"][1], log=True),
            "max_depth": trial.suggest_int("max_depth", cfg["max_depth"][0], min(4, cfg["max_depth"][1])),
            "min_child_weight": trial.suggest_float("min_child_weight", cfg["min_child_weight"][0], cfg["min_child_weight"][1]),
            "subsample": trial.suggest_float("subsample", cfg["subsample"][0], cfg["subsample"][1]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", cfg["colsample_bytree"][0], cfg["colsample_bytree"][1]),
            "reg_alpha": trial.suggest_float("reg_alpha", cfg["reg_alpha"][0], cfg["reg_alpha"][1], log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", cfg["reg_lambda"][0], cfg["reg_lambda"][1], log=True),
        }
    if model_name == "lightgbm":
        cfg = hp_cfg["lightgbm"]
        max_d = trial.suggest_int("max_depth", cfg["max_depth"][0], min(4, cfg["max_depth"][1]))
        return {
            "n_estimators": trial.suggest_int("n_estimators", cfg["n_estimators"][0], cfg["n_estimators"][1], step=50),
            "learning_rate": trial.suggest_float("learning_rate", cfg["learning_rate"][0], cfg["learning_rate"][1], log=True),
            "max_depth": max_d,
            "num_leaves": trial.suggest_int("num_leaves", cfg["num_leaves"][0], cfg["num_leaves"][1]),
            "min_child_samples": trial.suggest_int("min_child_samples", cfg["min_child_samples"][0], cfg["min_child_samples"][1]),
            "subsample": trial.suggest_float("subsample", cfg["subsample"][0], cfg["subsample"][1]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", cfg["colsample_bytree"][0], cfg["colsample_bytree"][1]),
            "reg_alpha": trial.suggest_float("reg_alpha", cfg["reg_alpha"][0], cfg["reg_alpha"][1], log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", cfg["reg_lambda"][0], cfg["reg_lambda"][1], log=True),
        }
    if model_name == "catboost":
        cfg = hp_cfg["catboost"]
        return {
            "iterations": trial.suggest_int("iterations", cfg["iterations"][0], cfg["iterations"][1], step=50),
            "learning_rate": trial.suggest_float("learning_rate", cfg["learning_rate"][0], cfg["learning_rate"][1], log=True),
            "depth": trial.suggest_int("depth", cfg["depth"][0], min(4, cfg["depth"][1])),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", cfg["l2_leaf_reg"][0], cfg["l2_leaf_reg"][1], log=True),
            "subsample": trial.suggest_float("subsample", cfg["subsample"][0], cfg["subsample"][1]),
        }
    raise ValueError(f"Unknown model_name: {model_name}")


def _fit_predict_fold(
    model_name: str,
    params: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target: str,
    feature_cols: list[str],
    seed: int = SEED,
) -> np.ndarray:
    """Strictly leak-free within-fold fit and validation prediction."""
    y_tr = train_df[target].to_numpy(dtype=float)

    if model_name == "elastic_net_fe":
        x_tr, x_va, _ = build_fe_design_matrices(
            train_df, val_df, feature_cols, include_state_fe=True, include_year_fe=True
        )
    else:
        prep = PanelFoldPreprocessor(feature_cols=feature_cols, add_missing_indicators=False, scale=False)
        x_tr = prep.fit_transform(train_df).to_numpy(dtype=float)
        x_va = prep.transform(val_df).to_numpy(dtype=float)

    est = _instantiate_estimator(model_name, params, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(x_tr, y_tr)
        preds = est.predict(x_va)
    return np.asarray(preds, dtype=float)


def tune_model_optuna(
    df: pd.DataFrame,
    target: str,
    model_name: str,
    feature_cols: list[str],
    *,
    n_trials: int = 30,
    seed: int = SEED,
) -> dict[str, Any]:
    """Tune hyperparameters using deterministic Optuna TPE over 5-fold state-grouped CV."""
    hp_cfg = load_settings()["modeling"]["hyperparameters"]
    inner_splits = list(iter_inner_group_splits(df, n_splits=5))

    # Pre-materialize preprocessed inner folds once for speed (zero leakage: each fold fit on tr only)
    prepared_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in inner_splits:
        tr_df = df.iloc[tr_idx]
        va_df = df.iloc[va_idx]
        y_tr = tr_df[target].to_numpy(dtype=float)
        y_va = va_df[target].to_numpy(dtype=float)
        if model_name == "elastic_net_fe":
            x_tr, x_va, _ = build_fe_design_matrices(
                tr_df, va_df, feature_cols, include_state_fe=True, include_year_fe=True
            )
        else:
            prep = PanelFoldPreprocessor(feature_cols=feature_cols, add_missing_indicators=False, scale=False)
            x_tr = prep.fit_transform(tr_df).to_numpy(dtype=float)
            x_va = prep.transform(va_df).to_numpy(dtype=float)
        prepared_folds.append((x_tr, y_tr, x_va, y_va))

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name, hp_cfg)
        y_true_all: list[np.ndarray] = []
        y_pred_all: list[np.ndarray] = []
        for x_tr, y_tr, x_va, y_va in prepared_folds:
            est = _instantiate_estimator(model_name, params, seed=seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(x_tr, y_tr)
                preds = est.predict(x_va)
            y_true_all.append(y_va)
            y_pred_all.append(np.asarray(preds, dtype=float))
        metrics = compute_regression_metrics(np.concatenate(y_true_all), np.concatenate(y_pred_all))
        return metrics["rmse"]

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


def evaluate_cv_scheme(
    df: pd.DataFrame,
    target: str,
    model_name: str,
    params: dict[str, Any],
    splits: list[FoldSplit],
    feature_cols: list[str],
    seed: int = SEED,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate a tuned estimator across a list of FoldSplits, returning metrics and OOF predictions."""
    oof_rows: list[pd.DataFrame] = []
    fold_rmses: list[float] = []

    for split in splits:
        tr_df = df.iloc[split.train_idx]
        va_df = df.iloc[split.val_idx]
        preds = _fit_predict_fold(model_name, params, tr_df, va_df, target, feature_cols, seed=seed)
        y_va = va_df[target].to_numpy(dtype=float)
        fold_rmses.append(compute_regression_metrics(y_va, preds)["rmse"])

        oof_part = va_df[["state_fips", "state_abbr", "bea_region", "year"]].copy()
        oof_part["fold_id"] = split.fold_id
        oof_part["y_true"] = y_va
        oof_part["y_pred"] = preds
        oof_rows.append(oof_part)

    oof_df = pd.concat(oof_rows, ignore_index=True)
    pooled = compute_regression_metrics(oof_df["y_true"].to_numpy(), oof_df["y_pred"].to_numpy())
    pooled["fold_rmse_mean"] = float(np.mean(fold_rmses))
    pooled["fold_rmse_std"] = float(np.std(fold_rmses))
    pooled["n_oof"] = int(len(oof_df))
    return pooled, oof_df


def fit_full_model_artifact(
    df: pd.DataFrame,
    target: str,
    model_name: str,
    params: dict[str, Any],
    feature_cols: list[str],
    seed: int = SEED,
) -> dict[str, Any]:
    """Fit a tuned tree ensemble on the full analytical dataset for downstream TreeSHAP."""
    prep = PanelFoldPreprocessor(feature_cols=feature_cols, add_missing_indicators=False, scale=False)
    x_full = prep.fit_transform(df)
    y_full = df[target].to_numpy(dtype=float)
    est = _instantiate_estimator(model_name, params, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(x_full.to_numpy(dtype=float), y_full)
    return {
        "model_name": model_name,
        "target": target,
        "params": params,
        "feature_cols": feature_cols,
        "medians": prep.medians_.to_dict(),
        "estimator": est,
    }


def run_tier1_suite(
    panel_df: pd.DataFrame | None = None,
    *,
    n_trials_primary: int = 25,
    n_trials_secondary: int = 15,
    reuse_tuned_params: bool = False,
) -> dict[str, Any]:
    """Run full Tier 1 ML benchmark across targets, CV schemes, and non-COVID sensitivity.

    Parameters
    ----------
    panel_df : pd.DataFrame, optional
        Processed 50-state x 14-year panel. Loaded from ``data/processed/panel.parquet`` if omitted.
    n_trials_primary : int
        Optuna TPE trial budget for primary targets when tuning from scratch.
    n_trials_secondary : int
        Optuna TPE trial budget for secondary targets when tuning from scratch.
    reuse_tuned_params : bool
        If True and ``outputs/modeling/tuned_hyperparameters.json`` exists, load the locked
        Optuna hyperparameters instead of re-running hyperparameter search while still executing
        all out-of-sample CV evaluations and full-sample tree refits.
    """
    set_global_seed(SEED)
    if panel_df is None:
        panel_df = pd.read_parquet(PATHS.data_processed / "panel.parquet")

    out_dir = PATHS.outputs / "modeling"
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    PATHS.outputs_tables.mkdir(parents=True, exist_ok=True)

    preloaded_params: dict[str, dict[str, Any]] = {}
    tuned_path = out_dir / "tuned_hyperparameters.json"
    if reuse_tuned_params and tuned_path.is_file():
        preloaded_params = json.loads(tuned_path.read_text(encoding="utf-8")).get("params", {})
        logger.info("Loaded locked hyperparameters from %s (skipping Optuna re-search).", tuned_path)

    # Target specifications: (spec_key, target_col, exclude_covid, run_loso, n_trials)
    # Run ALL 3 CV schemes (Expanding-Window, Spatial-Block, LOSO) on headline & structural targets!
    target_specs: list[tuple[str, str, bool, bool, int]] = [
        ("orsa_real_va_yoy_pct", "orsa_real_va_yoy_pct", False, True, n_trials_primary),
        ("orsa_real_va_yoy_pct_nocovid", "orsa_real_va_yoy_pct", True, True, n_trials_secondary),
        ("orsa_gdp_share_chg_pp", "orsa_gdp_share_chg_pp", False, True, n_trials_secondary),
        ("orsa_emp_yoy_pct", "orsa_emp_yoy_pct", False, True, n_trials_secondary),
        ("orsa_real_comp_per_worker_yoy_pct", "orsa_real_comp_per_worker_yoy_pct", False, False, n_trials_secondary),
        ("orsa_real_va_pc", "orsa_real_va_pc", False, True, n_trials_secondary),
        ("orsa_gdp_share_pct", "orsa_gdp_share_pct", False, True, n_trials_secondary),
        ("orsa_conv_real_va_yoy_pct", "orsa_conv_real_va_yoy_pct", False, True, n_trials_primary),
        ("orsa_supp_real_va_yoy_pct", "orsa_supp_real_va_yoy_pct", False, True, n_trials_primary),
    ]

    summary_rows: list[dict[str, Any]] = []
    tuned_params_all: dict[str, dict[str, Any]] = {}
    oof_records: list[pd.DataFrame] = []
    best_tree_by_spec: dict[str, str] = {}

    for spec_key, target_col, excl_covid, run_loso, n_trials in target_specs:
        logger.info("=== Tier 1 ML Benchmark: %s (exclude_covid=%s) ===", spec_key, excl_covid)
        df_t = prepare_modeling_frame(panel_df, target_col, exclude_covid=excl_covid, min_year=2013)

        exp_splits = list(iter_expanding_window_splits(df_t))
        spat_splits = list(iter_spatial_block_splits(df_t))
        loso_splits = list(iter_loso_splits(df_t)) if run_loso else []

        tuned_params_all[spec_key] = {}
        best_tree_rmse = float("inf")
        best_tree_name = "xgboost"

        for model_name in MODEL_NAMES:
            if spec_key in preloaded_params and model_name in preloaded_params[spec_key]:
                params = dict(preloaded_params[spec_key][model_name])
                logger.info("  [%s] using locked params for %s", spec_key, model_name)
            else:
                params = tune_model_optuna(df_t, target_col, model_name, MODEL_FEATURES, n_trials=n_trials, seed=SEED)
                logger.info("  [%s] tuned %s", spec_key, model_name)
            tuned_params_all[spec_key][model_name] = params

            scheme_map: list[tuple[str, list[FoldSplit]]] = [
                ("expanding_window", exp_splits),
                ("spatial_block_bea", spat_splits),
            ]
            if run_loso:
                scheme_map.append(("loso_state", loso_splits))

            for cv_name, splits in scheme_map:
                if not splits:
                    continue
                metrics, oof_df = evaluate_cv_scheme(
                    df_t, target_col, model_name, params, splits, MODEL_FEATURES, seed=SEED
                )
                row = {
                    "spec_key": spec_key,
                    "target": target_col,
                    "exclude_covid": excl_covid,
                    "model": model_name,
                    "model_label": MODEL_DISPLAY_NAMES[model_name],
                    "cv_scheme": cv_name,
                    **metrics,
                }
                summary_rows.append(row)

                # Also compute post-COVID expanding-window subset (2022–2025) when full sample includes 2020–2021
                if cv_name == "expanding_window" and not excl_covid:
                    sub_post = oof_df[oof_df["year"] >= 2022]
                    if len(sub_post) >= 50:
                        post_m = compute_regression_metrics(
                            sub_post["y_true"].to_numpy(), sub_post["y_pred"].to_numpy()
                        )
                        summary_rows.append(
                            {
                                "spec_key": spec_key,
                                "target": target_col,
                                "exclude_covid": False,
                                "model": model_name,
                                "model_label": MODEL_DISPLAY_NAMES[model_name],
                                "cv_scheme": "expanding_window_2022_2025",
                                "fold_rmse_mean": np.nan,
                                "fold_rmse_std": np.nan,
                                "n_oof": int(len(sub_post)),
                                **post_m,
                            }
                        )

                # Track best tree ensemble via Spatial-Block RMSE (primary cross-state generalization criterion)
                if cv_name == "spatial_block_bea" and model_name != "elastic_net_fe" and metrics["rmse"] < best_tree_rmse:
                    best_tree_rmse = metrics["rmse"]
                    best_tree_name = model_name

                if spec_key in (
                    "orsa_real_va_yoy_pct",
                    "orsa_conv_real_va_yoy_pct",
                    "orsa_supp_real_va_yoy_pct",
                    "orsa_gdp_share_pct",
                ) and cv_name in ("expanding_window", "spatial_block_bea"):
                    oof_df["spec_key"] = spec_key
                    oof_df["model"] = model_name
                    oof_df["cv_scheme"] = cv_name
                    oof_records.append(oof_df)

        best_tree_by_spec[spec_key] = best_tree_name
        logger.info("Best tree ensemble for %s (Spatial-Block RMSE=%.3f): %s", spec_key, best_tree_rmse, best_tree_name)

        # Fit & save best tree ensemble artifact for TreeSHAP (Step 4 Tier 2)
        if spec_key in (
            "orsa_real_va_yoy_pct",
            "orsa_real_va_yoy_pct_nocovid",
            "orsa_gdp_share_pct",
            "orsa_real_va_pc",
            "orsa_emp_yoy_pct",
            "orsa_conv_real_va_yoy_pct",
            "orsa_supp_real_va_yoy_pct",
        ):
            artifact = fit_full_model_artifact(
                df_t,
                target_col,
                best_tree_name,
                tuned_params_all[spec_key][best_tree_name],
                MODEL_FEATURES,
                seed=SEED,
            )
            artifact["exclude_covid"] = excl_covid
            artifact["best_spatial_rmse"] = best_tree_rmse
            joblib.dump(artifact, models_dir / f"best_tree_{spec_key}.joblib")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(PATHS.outputs_tables / "cv_performance_summary.csv", index=False)
    (out_dir / "tuned_hyperparameters.json").write_text(
        json.dumps({"best_tree_by_spec": best_tree_by_spec, "params": tuned_params_all}, indent=2),
        encoding="utf-8",
    )
    if oof_records:
        pd.concat(oof_records, ignore_index=True).to_parquet(out_dir / "oof_predictions.parquet", index=False)

    # Export clean Markdown & LaTeX summary tables for the headline target
    _export_cv_tables(summary_df)
    return {
        "summary_df": summary_df,
        "best_tree_by_spec": best_tree_by_spec,
        "tuned_params": tuned_params_all,
    }


def _export_cv_tables(summary_df: pd.DataFrame) -> None:
    """Export publication-formatted Markdown and LaTeX CV performance tables."""
    headline = summary_df[
        (summary_df["spec_key"] == "orsa_real_va_yoy_pct")
        & (summary_df["cv_scheme"].isin(["expanding_window", "expanding_window_2022_2025", "spatial_block_bea", "loso_state"]))
    ][["cv_scheme", "model_label", "rmse", "mae", "r2", "n_oof"]].sort_values(["cv_scheme", "rmse"])

    md_lines = [
        "# Tier 1 Model Performance — Real ORSA Value Added YoY Growth (%)",
        "",
        "| Validation Scheme | Model | RMSE | MAE | Out-of-Sample $R^2$ | N (OOF) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in headline.iterrows():
        md_lines.append(
            f"| `{r['cv_scheme']}` | {r['model_label']} | {r['rmse']:.3f} | {r['mae']:.3f} | {r['r2']:.3f} | {int(r['n_oof'])} |"
        )
    (PATHS.outputs_tables / "cv_performance_headline.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex = headline.to_latex(
        index=False,
        float_format="%.3f",
        caption="Out-of-sample predictive performance across panel-aware CV schemes (Real ORSA VA YoY Growth, \\%).",
        label="tab:cv_performance",
    )
    (PATHS.outputs_tables / "cv_performance_headline.tex").write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    res = run_tier1_suite()
    s = res["summary_df"]
    print("\n=== HEADLINE TARGET (orsa_real_va_yoy_pct) CV PERFORMANCE ===")
    sub = s[s["spec_key"] == "orsa_real_va_yoy_pct"][["cv_scheme", "model", "rmse", "mae", "r2"]].sort_values(["cv_scheme", "rmse"])
    print(sub.round(3).to_string(index=False))
    print("\nBest tree ensemble per spec:", res["best_tree_by_spec"])
