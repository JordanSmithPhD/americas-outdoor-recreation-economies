# Data Provenance and Availability

This repository commits the complete, analysis-ready 50-state × 14-year panel (`2012–2025`, `N = 700` state-years) and supporting reference boundaries in `data/processed/` so the modeling, clustering, and figure pipelines reproduce offline without API keys or external downloads.

Every file in `data/processed/` is checksummed in [`manifest.csv`](manifest.csv).

## Committed processed files (`data/processed/`)

| File | Description | Dimensions / Format |
| :--- | :--- | :--- |
| `panel.parquet` | Canonical balanced state-year dataset (primary modeling input) | 700 rows × 126 columns (Parquet) |
| `panel.csv` | Plain-text CSV mirror of `panel.parquet` (`state_fips` zero-padded) | 700 rows × 126 columns (CSV) |
| `data_dictionary.md` | Full variable definitions, units, signs, and theoretical rationales | Markdown |
| `missingness_audit.csv` | Per-variable missingness counts and percentages across 2012–2025 | CSV |
| `cb_2023_us_state_20m.zip` | U.S. Census Bureau 2023 1:20M state cartographic boundaries (for offline maps) | Zipped Shapefile |

Raw downloads (`data/raw/`) and intermediate module tables (`data/interim/`) are excluded from version control to keep the repository lightweight. All upstream sources are public U.S. government or academic releases and can be re-downloaded with `make ingest`.

## Upstream public data sources

| Domain | Agency / Source | Key Indicators | Access |
| :--- | :--- | :--- | :--- |
| Outcomes | U.S. Bureau of Economic Analysis (BEA ORSA, SAGDP, SAINC) | Real and nominal ORSA value added (total, conventional, supporting), employment, compensation, state GDP | Public bulk ZIP/XLSX + free `BEA_API_KEY` |
| Deflators | Federal Reserve Bank of St. Louis (FRED `PCEPI`) | Personal Consumption Expenditures Price Index (`2017 = 100`) | Free `FRED_API_KEY` |
| Social | U.S. Census Bureau (PEP, ACS 1-year, Decennial) | Population, net domestic migration, age structure, education, remote work, broadband, urbanization | Free `CENSUS_API_KEY` |
| Social | CDC Behavioral Risk Factor Surveillance System (BRFSS) | Adult physical inactivity and obesity prevalence | Public API |
| Political | U.S. Census Bureau Annual Survey of State & Local Government Finances | State and local parks/recreation and natural resource spending | Public bulk files |
| Political | NPS / FHWA / Confluence of States / Wharton | LWCF and RTP federal grants, State Office of Outdoor Recreation registry, WRLURI land-use regulation | Public releases |
| Economic | BEA / BLS / FHFA / FAA / FHWA | Non-ORSA GDP, unemployment, Regional Price Parities (all items and housing), HPI, air enplanements, VMT | Public APIs & bulk files |
| Environmental | USGS PAD-US / NOAA nClimDiv / USDM / NIFC / EPA AQS | Protected public land share, NPS/USFS share, mean/anomaly temperatures, CDD/HDD, drought, wildfire acres burned, AQI > 100 days, PM2.5 | Public bulk files & APIs |

Exact variable definitions, source URLs, and lag/transformation rules are documented in [`config/feature_registry.yaml`](../config/feature_registry.yaml) and [`data/processed/data_dictionary.md`](processed/data_dictionary.md).

## Optional: Re-ingesting raw data

1. Copy `.env.example` to `.env` in the repository root and add free keys for `BEA_API_KEY`, `CENSUS_API_KEY`, and `FRED_API_KEY`.
2. Run:

```bash
make ingest
```

This runs all nine ingestion modules in `src/ingestion/` and rebuilds `data/processed/panel.{parquet,csv}`, `missingness_audit.csv`, and `data_dictionary.md` via `src/processing/build_panel.py`.
