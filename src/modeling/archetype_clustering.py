"""Supervised TreeSHAP State Archetype Clustering (k = 2..6 validation & k = 3 profiles).

Implements Lundberg et al. (2020) supervised clustering on the 90-feature joint
importance-weighted state-mean TreeSHAP representation combining:
- Typical-year ex-COVID annual real ORSA growth (`shap_values_orsa_real_va_yoy_pct_nocovid.parquet`)
- Long-term outdoor recreation GDP share (`shap_values_orsa_gdp_share_pct.parquet`)

Each 45-feature block is divided by its block root-mean-square (RMS) magnitude so both
outcomes carry equal weight while preserving relative within-target TreeSHAP importance.
Outputs deterministic k = 2..6 internal/stability diagnostics, 50-state cluster assignments,
and signed four-domain TreeSHAP cluster profiles to ``outputs/tables/``.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.config import PATHS, SEED, set_global_seed

logger = logging.getLogger(__name__)

DOM_ORDER: tuple[str, ...] = ("economic", "environmental", "social", "political")


def _optimal_match_count(labels_a: np.ndarray, labels_b: np.ndarray) -> int:
    """Return maximum number of agreeing states across label permutations via Hungarian matching."""
    ua = np.unique(labels_a)
    ub = np.unique(labels_b)
    cost = np.zeros((len(ua), len(ub)), dtype=int)
    for i, a in enumerate(ua):
        for j, b in enumerate(ub):
            cost[i, j] = -int(np.sum((labels_a == a) & (labels_b == b)))
    r_ind, c_ind = linear_sum_assignment(cost)
    return int(-cost[r_ind, c_ind].sum())


def run_archetype_clustering(
    panel_df: pd.DataFrame | None = None,
    *,
    write_tables: bool = True,
) -> dict[str, Any]:
    """Run deterministic Supervised TreeSHAP Clustering and export validation/profile CSVs."""
    set_global_seed(SEED)
    if panel_df is None:
        panel_df = pd.read_parquet(PATHS.data_processed / "panel.parquet")

    panel = panel_df.copy()
    panel["state_fips"] = panel["state_fips"].astype(str).str.zfill(2)
    d12 = panel[panel["year"] == 2012].set_index("state_fips")
    d25 = panel[panel["year"] == 2025].set_index("state_fips")

    shap_dir = PATHS.outputs / "modeling" / "shap"
    shap_g = pd.read_parquet(shap_dir / "shap_values_orsa_real_va_yoy_pct_nocovid.parquet")
    shap_s = pd.read_parquet(shap_dir / "shap_values_orsa_gdp_share_pct.parquet")
    for df in (shap_g, shap_s):
        df["state_fips"] = df["state_fips"].astype(str).str.zfill(2)

    shap_cols = [c for c in shap_g.columns if c.startswith("shap__")]
    sg = shap_g.groupby("state_fips")[shap_cols].mean().sort_index()
    ss = shap_s.groupby("state_fips")[shap_cols].mean().sort_index()
    fips_order = sg.index

    # Importance-weighted TreeSHAP space with equalized block RMS across Growth & GDP Share
    xg = sg.to_numpy(dtype=float) / np.sqrt(np.mean(sg.to_numpy(dtype=float) ** 2))
    xs = ss.to_numpy(dtype=float) / np.sqrt(np.mean(ss.to_numpy(dtype=float) ** 2))
    x_joint = np.hstack([xg, xs])

    # 1. k = 2..6 internal validity, Ward hierarchical agreement, and 50-seed K-Means stability
    val_rows: list[dict[str, Any]] = []
    km_labels_by_k: dict[int, np.ndarray] = {}
    for k in range(2, 7):
        km_ref = KMeans(n_clusters=k, n_init=100, random_state=SEED).fit_predict(x_joint)
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x_joint)
        km_labels_by_k[k] = km_ref

        seed_aris = [
            float(
                adjusted_rand_score(
                    km_ref,
                    KMeans(n_clusters=k, n_init=20, random_state=s).fit_predict(x_joint),
                )
            )
            for s in range(50)
        ]
        counts = sorted(int(c) for c in np.bincount(km_ref))
        val_rows.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(x_joint, km_ref)),
                "calinski_harabasz": float(calinski_harabasz_score(x_joint, km_ref)),
                "davies_bouldin": float(davies_bouldin_score(x_joint, km_ref)),
                "ward_silhouette": float(silhouette_score(x_joint, ward)),
                "ward_kmeans_ari": float(adjusted_rand_score(km_ref, ward)),
                "ward_kmeans_match_n": _optimal_match_count(km_ref, ward),
                "seed50_mean_ari": float(np.mean(seed_aris)),
                "seed50_min_ari": float(np.min(seed_aris)),
                "cluster_sizes": str(counts),
            }
        )
    validation_df = pd.DataFrame(val_rows)

    # 2. Canonical k = 3 solution mapped deterministically by empirical centroid signature
    raw_k3 = km_labels_by_k[3]
    st = pd.DataFrame(index=fips_order)
    st["state_abbr"] = d25.loc[fips_order, "state_abbr"]
    st["state_name"] = d25.loc[fips_order, "state_name"]
    st["bea_region"] = d25.loc[fips_order, "bea_region"]
    st["gdp_share_2025"] = d25.loc[fips_order, "orsa_gdp_share_pct"]
    st["cagr_2012_2025_pct"] = (
        ((d25.loc[fips_order, "orsa_real_va"] / d12.loc[fips_order, "orsa_real_va"]) ** (1.0 / 13.0)) - 1.0
    ) * 100.0
    st["raw_cluster"] = raw_k3

    c_med_gdp = st.groupby("raw_cluster")["gdp_share_2025"].median()
    c_med_cagr = st.groupby("raw_cluster")["cagr_2012_2025_pct"].median()
    id_specialists = int(c_med_gdp.idxmax())
    rem = [c for c in (0, 1, 2) if c != id_specialists]
    id_engines = int(c_med_cagr.loc[rem].idxmax())
    id_legacy = next(c for c in rem if c != id_engines)

    arch_names = {
        id_specialists: "Highly Specialized Amenity States",
        id_engines: "High-Growth Migration & Amenity Engines",
        id_legacy: "Diversified & Legacy Core Economies",
    }
    arch_order = (
        arch_names[id_specialists],
        arch_names[id_engines],
        arch_names[id_legacy],
    )
    st["archetype"] = st["raw_cluster"].map(arch_names)

    # 3. Signed four-domain TreeSHAP totals per state & per archetype
    glob = pd.read_csv(PATHS.outputs_tables / "shap_global_importance.csv")
    feat_to_dom = dict(zip(glob["feature"], glob["domain"], strict=False))

    for dom in DOM_ORDER:
        cols = [c for c in shap_cols if feat_to_dom.get(c.replace("shap__", "")) == dom]
        st[f"shap_growth_{dom}"] = sg[cols].sum(axis=1)
        st[f"shap_gdp_share_{dom}"] = ss[cols].sum(axis=1)

    profile_rows: list[dict[str, Any]] = []
    dom_means_growth: dict[str, dict[str, float]] = {}
    dom_means_share: dict[str, dict[str, float]] = {}

    for arch in arch_order:
        sub = st[st["archetype"] == arch]
        dom_means_growth[arch] = {dom: float(sub[f"shap_growth_{dom}"].mean()) for dom in DOM_ORDER}
        dom_means_share[arch] = {dom: float(sub[f"shap_gdp_share_{dom}"].mean()) for dom in DOM_ORDER}
        profile_rows.append(
            {
                "archetype": arch,
                "n_states": int(len(sub)),
                "median_gdp_share_2025_pct": float(sub["gdp_share_2025"].median()),
                "mean_gdp_share_2025_pct": float(sub["gdp_share_2025"].mean()),
                "median_cagr_2012_2025_pct": float(sub["cagr_2012_2025_pct"].median()),
                "mean_cagr_2012_2025_pct": float(sub["cagr_2012_2025_pct"].mean()),
                **{f"mean_shap_growth_{d}": dom_means_growth[arch][d] for d in DOM_ORDER},
                **{f"mean_shap_gdp_share_{d}": dom_means_share[arch][d] for d in DOM_ORDER},
                "states": ", ".join(sorted(sub["state_abbr"].tolist())),
            }
        )
    profiles_df = pd.DataFrame(profile_rows)
    clusters_df = st.reset_index().drop(columns=["raw_cluster"])

    if write_tables:
        PATHS.outputs_tables.mkdir(parents=True, exist_ok=True)
        validation_df.to_csv(PATHS.outputs_tables / "treeshap_archetype_validation.csv", index=False)
        clusters_df.to_csv(PATHS.outputs_tables / "treeshap_archetype_clusters.csv", index=False)
        profiles_df.to_csv(PATHS.outputs_tables / "treeshap_archetype_profiles.csv", index=False)
        logger.info("Exported supervised TreeSHAP clustering tables to %s", PATHS.outputs_tables)

    return {
        "validation_df": validation_df,
        "clusters_df": clusters_df,
        "profiles_df": profiles_df,
        "arch_order": arch_order,
        "dom_means_growth": dom_means_growth,
        "dom_means_share": dom_means_share,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    res = run_archetype_clustering()
    print("\n=== SUPERVISED TREESHAP CLUSTERING VALIDATION (k = 2..6) ===")
    print(res["validation_df"].round(3).to_string(index=False))
    print("\n=== CANONICAL k = 3 ARCHETYPE PROFILES ===")
    print(
        res["profiles_df"][
            ["archetype", "n_states", "median_gdp_share_2025_pct", "median_cagr_2012_2025_pct", "states"]
        ]
        .round(2)
        .to_string(index=False)
    )
