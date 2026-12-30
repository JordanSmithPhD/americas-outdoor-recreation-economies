<p align="center">
  <img src="assets/readme-banner-watercolor.png" alt="The Forces Driving America's Outdoor Recreation Economies" width="100%">
</p>

# The Forces Driving America's Outdoor Recreation Economies

This repository contains the data, analysis pipeline, and figure-generation code for a 50-state study of what drives annual growth and long-term economic specialization in the U.S. outdoor recreation economy from 2012 to 2025. Using Bureau of Economic Analysis Outdoor Recreation Satellite Account (ORSA) data paired with 43 social, political, economic, and environmental indicators, the pipeline combines panel-aware machine learning (Elastic Net with state and year fixed effects, Random Forest, XGBoost, LightGBM, and CatBoost), exact TreeSHAP attribution, Double/Debiased Machine Learning (`LinearDML` and `CausalForestDML`), two-way fixed effects regressions (`PanelOLS`), and supervised TreeSHAP clustering.

A companion policy report summarizing the state-level findings for decision-makers is published by Utah State University's Institute of Outdoor Recreation and Tourism: [What's Driving the Growth of the Outdoor Recreation Industry Across the United States?](https://extension.usu.edu/iort/research/drivers-of-americas-outdoor-recreation-economy)

## Reproduce the analysis

You only need Python 3.12, [`uv`](https://docs.astral.sh/uv/), and `make`. No API keys or internet access are required because the cleaned 50-state panel (`data/processed/panel.parquet`) and U.S. state map boundaries (`data/processed/cb_2023_us_state_20m.zip`) are included in the repository.

```bash
git clone https://github.com/JordanSmithPhD/americas-outdoor-recreation-economies.git
cd americas-outdoor-recreation-economies
make reproduce
```

`make reproduce` installs the pinned environment from `uv.lock`, validates the processed panel (`N = 700` state-years), runs all three analytical tiers (`SEED = 42`, reusing the locked Optuna hyperparameters in `outputs/modeling/tuned_hyperparameters.json`), runs supervised TreeSHAP clustering (`k = 2..6` diagnostics and `k = 3` profiles), and regenerates all nine vector manuscript and Supplementary Information figures in `outputs/figures/manuscript/` (~12 minutes on a standard laptop).

When `make reproduce` completes, its verification summary should match these headline numbers:

| Metric | Verified value |
| :--- | :--- |
| National real ORSA value added (2012–2025, 2017$) | `$379.7B` → `$538.2B` (`+41.8%`; `$702.4B` nominal 2025) |
| Wage and salary jobs added (2012–2025) | `+813,812` (`4.51M` → `5.32M`) |
| TreeSHAP Economic domain share (all-year / ex-COVID growth) | `69.7%` / `56.3%` |
| TreeSHAP Environmental + Social share (ORSA share of state GDP) | `71.2%` (`40.4%` + `30.8%`) |
| TreeSHAP max additivity residual | `< 1e-12` |
| DoubleML parks & recreation spending (`+$50`/resident, `t−1`) | `+3.93%` per-capita real VA (`p = 4.2e-8`) |
| DoubleML wildfire smoke (`+10` days `AQI > 100`) | `-13.02%` per-capita real VA (`p = 4.5e-12`) |
| DoubleML State Office of Outdoor Recreation (active) | `+3.43%` per-capita real VA (`p = 0.171`) |
| Supervised TreeSHAP clustering (`k = 3`, 90-feature joint space) | `CH = 12.53`, Ward–*k*-means `ARI = 0.759` (`46/50`), 50-seed `ARI = 0.940`, sizes `[9, 15, 26]` |

Additional targets:

- `make figures` — Regenerates the supervised TreeSHAP clustering tables and all nine PDF figures in `outputs/figures/manuscript/` from the saved modeling outputs (takes ~15 seconds).
- `make reproduce-retune` — Re-runs deterministic Optuna TPE hyperparameter tuning (`max_depth <= 4`, `SEED = 42`) from scratch before running Tiers 1–3, clustering, and figures.

## Optional: Re-ingest raw federal data

To re-download the raw federal datasets (BEA, Census, FRED, BLS, CDC, FHFA, FAA, FHWA, USGS, NOAA, NIFC, EPA) and rebuild `data/processed/panel.{parquet,csv}` from scratch:

```bash
cp .env.example .env
# Add free keys for BEA_API_KEY, CENSUS_API_KEY, and FRED_API_KEY in .env
make ingest
```

See [`data/README.md`](data/README.md) for the full list of upstream public agencies and file checksums in [`data/manifest.csv`](data/manifest.csv).

## Data availability

All empirical inputs are public U.S. federal or academic datasets. The assembled 50-state × 14-year panel (`2012–2025`), variable dictionary, missingness audit, and Census cartographic state boundaries are committed in `data/processed/` and checksummed in [`data/manifest.csv`](data/manifest.csv). Variable definitions and source URLs are registered in [`config/feature_registry.yaml`](config/feature_registry.yaml).

## Repository contents

```text
.
├── assets/                   # README watercolor banner artwork
├── config/                   # Model hyperparameters (settings.yaml) and 43-predictor registry
├── data/
│   ├── README.md             # Upstream data provenance and optional ingestion guide
│   ├── manifest.csv          # SHA-256 checksums for committed processed datasets
│   └── processed/            # Balanced 50-state panel (CSV/Parquet), dictionary, shapefile
├── outputs/
│   ├── figures/manuscript/   # Nine reproducible vector PDFs (Fig. 1–5 and Fig. S1–S3)
│   ├── modeling/             # Locked Optuna hyperparameters, TreeSHAP matrices, state CATEs
│   └── tables/               # CV, TreeSHAP, DoubleML, TWFE, and clustering CSV tables
├── src/
│   ├── ingestion/            # Nine public-API and bulk-release download modules
│   ├── processing/           # Panel assembly, lag engineering, and zero-leakage preprocessor
│   ├── modeling/             # Tier 1 ML CV, Tier 2 TreeSHAP, Tier 3 DoubleML/TWFE, clustering
│   ├── visualization/        # Vendored editorial theme and manuscript/SI figure builders
│   ├── reproduce.py          # Single-command offline reproduction entrypoint
│   └── ingest_all.py         # Optional full raw-data ingestion runner
├── tests/                    # Panel integrity, zero-leakage, modeling, and benchmark tests
├── CITATION.cff              # Machine-readable citation metadata
├── LICENSE                   # MIT license
├── Makefile                  # Short commands for reproduce, figures, test, lint, ingest
├── pyproject.toml            # Package metadata and Python dependencies
└── uv.lock                   # Pinned dependency lockfile
```

## Verify the code

```bash
make test
```

Runs the full `pytest` suite (panel balance, FIPS alignment, zero-leakage fold perturbation tests, TreeSHAP additivity, headline numerical benchmarks, clustering validation, and figure checks) followed by `ruff check src tests`. To run linting alone, use `make lint`.

## Citation and license

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). Code and processed datasets are released under the MIT License ([`LICENSE`](LICENSE)).
