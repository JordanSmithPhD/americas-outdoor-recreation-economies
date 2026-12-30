# Tier 1 Model Performance — Real ORSA Value Added YoY Growth (%)

| Validation Scheme | Model | RMSE | MAE | Out-of-Sample $R^2$ | N (OOF) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `expanding_window` | Elastic Net (State + Year FE) | 11.424 | 7.978 | 0.392 | 300 |
| `expanding_window` | CatBoost | 13.875 | 9.709 | 0.103 | 300 |
| `expanding_window` | XGBoost | 13.964 | 9.488 | 0.091 | 300 |
| `expanding_window` | LightGBM | 13.977 | 9.733 | 0.090 | 300 |
| `expanding_window` | Random Forest | 14.063 | 9.952 | 0.078 | 300 |
| `expanding_window_2022_2025` | XGBoost | 4.647 | 3.229 | 0.162 | 200 |
| `expanding_window_2022_2025` | Elastic Net (State + Year FE) | 4.837 | 3.325 | 0.092 | 200 |
| `expanding_window_2022_2025` | CatBoost | 5.170 | 3.720 | -0.037 | 200 |
| `expanding_window_2022_2025` | LightGBM | 5.304 | 3.718 | -0.092 | 200 |
| `expanding_window_2022_2025` | Random Forest | 5.409 | 3.950 | -0.135 | 200 |
| `loso_state` | XGBoost | 4.219 | 2.819 | 0.831 | 650 |
| `loso_state` | LightGBM | 4.223 | 2.776 | 0.831 | 650 |
| `loso_state` | Elastic Net (State + Year FE) | 4.234 | 2.871 | 0.830 | 650 |
| `loso_state` | CatBoost | 4.426 | 2.896 | 0.814 | 650 |
| `loso_state` | Random Forest | 4.493 | 2.958 | 0.808 | 650 |
| `spatial_block_bea` | Elastic Net (State + Year FE) | 4.398 | 2.981 | 0.816 | 650 |
| `spatial_block_bea` | CatBoost | 4.463 | 2.990 | 0.811 | 650 |
| `spatial_block_bea` | XGBoost | 4.487 | 3.012 | 0.809 | 650 |
| `spatial_block_bea` | LightGBM | 4.505 | 2.971 | 0.807 | 650 |
| `spatial_block_bea` | Random Forest | 4.673 | 3.067 | 0.793 | 650 |
