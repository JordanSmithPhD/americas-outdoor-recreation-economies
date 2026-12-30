# Tier 3 Causal & Econometric Comparison: DoubleML vs. TWFE PanelOLS

| Outcome Spec | Policy / Shock Lever | Unit | LinearDML ATE (SE, p) | TWFE Coef (Driscoll–Kraay SE, p) |
| :--- | :--- | :--- | :--- | :--- |
| `orsa_real_va_yoy_pct` | State Office of Outdoor Recreation (Active) | 0 -> 1 | -0.488 (0.487, p=0.315) | +0.108 (0.590, p=0.855) |
| `orsa_real_va_yoy_pct` | State Office of Outdoor Recreation (Lagged 1 Yr) | 0 -> 1 (t-1) | -0.830 (0.516, p=0.108) | — |
| `orsa_real_va_yoy_pct` | Parks & Rec Spending (t-1, +$50/capita) | +$50 real/cap | -0.272 (0.153, p=0.076) | -0.284 (0.488, p=0.562) |
| `orsa_real_va_yoy_pct` | Wildfire Acres Burned (+1 log unit /1k sq mi) | +1 log unit | +0.045 (0.104, p=0.665) | +0.199 (0.055, p=0.000) |
| `orsa_real_va_yoy_pct` | Poor Air Quality / Smoke Days (+10 days AQI>100) | +10 days/yr | -0.095 (0.389, p=0.807) | +0.186 (0.349, p=0.594) |
| `orsa_real_va_yoy_pct_nocovid` | State Office of Outdoor Recreation (Active) | 0 -> 1 | -0.261 (0.407, p=0.521) | +0.416 (0.430, p=0.334) |
| `orsa_real_va_yoy_pct_nocovid` | State Office of Outdoor Recreation (Lagged 1 Yr) | 0 -> 1 (t-1) | -0.802 (0.438, p=0.067) | — |
| `orsa_real_va_yoy_pct_nocovid` | Parks & Rec Spending (t-1, +$50/capita) | +$50 real/cap | -0.191 (0.153, p=0.212) | +0.377 (0.526, p=0.474) |
| `orsa_real_va_yoy_pct_nocovid` | Wildfire Acres Burned (+1 log unit /1k sq mi) | +1 log unit | -0.017 (0.071, p=0.805) | +0.237 (0.040, p=0.000) |
| `orsa_real_va_yoy_pct_nocovid` | Poor Air Quality / Smoke Days (+10 days AQI>100) | +10 days/yr | -0.242 (0.331, p=0.465) | -0.195 (0.479, p=0.685) |
| `orsa_gdp_share_pct` | State Office of Outdoor Recreation (Active) | 0 -> 1 | -0.062 (0.089, p=0.487) | +0.004 (0.021, p=0.856) |
| `orsa_gdp_share_pct` | State Office of Outdoor Recreation (Lagged 1 Yr) | 0 -> 1 (t-1) | -0.068 (0.093, p=0.467) | — |
| `orsa_gdp_share_pct` | Parks & Rec Spending (t-1, +$50/capita) | +$50 real/cap | -0.016 (0.024, p=0.515) | +0.004 (0.010, p=0.689) |
| `orsa_gdp_share_pct` | Wildfire Acres Burned (+1 log unit /1k sq mi) | +1 log unit | -0.059 (0.021, p=0.005) | -0.000 (0.006, p=0.987) |
| `orsa_gdp_share_pct` | Poor Air Quality / Smoke Days (+10 days AQI>100) | +10 days/yr | -0.544 (0.081, p=0.000) | -0.041 (0.033, p=0.221) |
| `log_orsa_real_va_pc` | State Office of Outdoor Recreation (Active) | 0 -> 1 | +0.034 (0.025, p=0.171) | -0.003 (0.004, p=0.525) |
| `log_orsa_real_va_pc` | State Office of Outdoor Recreation (Lagged 1 Yr) | 0 -> 1 (t-1) | +0.032 (0.026, p=0.212) | — |
| `log_orsa_real_va_pc` | Parks & Rec Spending (t-1, +$50/capita) | +$50 real/cap | +0.039 (0.007, p=0.000) | +0.002 (0.005, p=0.739) |
| `log_orsa_real_va_pc` | Wildfire Acres Burned (+1 log unit /1k sq mi) | +1 log unit | -0.010 (0.005, p=0.061) | +0.001 (0.001, p=0.120) |
| `log_orsa_real_va_pc` | Poor Air Quality / Smoke Days (+10 days AQI>100) | +10 days/yr | -0.139 (0.020, p=0.000) | -0.010 (0.008, p=0.212) |
| `orsa_conv_real_va_yoy_pct` | State Office of Outdoor Recreation (Active) | 0 -> 1 | +0.352 (0.397, p=0.376) | +0.229 (0.507, p=0.652) |
| `orsa_conv_real_va_yoy_pct` | State Office of Outdoor Recreation (Lagged 1 Yr) | 0 -> 1 (t-1) | +0.210 (0.421, p=0.619) | — |
| `orsa_conv_real_va_yoy_pct` | Parks & Rec Spending (t-1, +$50/capita) | +$50 real/cap | -0.225 (0.130, p=0.084) | -0.250 (0.300, p=0.406) |
| `orsa_conv_real_va_yoy_pct` | Wildfire Acres Burned (+1 log unit /1k sq mi) | +1 log unit | +0.081 (0.076, p=0.284) | +0.068 (0.096, p=0.475) |
| `orsa_conv_real_va_yoy_pct` | Poor Air Quality / Smoke Days (+10 days AQI>100) | +10 days/yr | +0.103 (0.294, p=0.725) | +0.569 (0.337, p=0.092) |
| `orsa_supp_real_va_yoy_pct` | State Office of Outdoor Recreation (Active) | 0 -> 1 | +0.073 (0.605, p=0.903) | +0.070 (0.711, p=0.921) |
| `orsa_supp_real_va_yoy_pct` | State Office of Outdoor Recreation (Lagged 1 Yr) | 0 -> 1 (t-1) | -0.299 (0.639, p=0.640) | — |
| `orsa_supp_real_va_yoy_pct` | Parks & Rec Spending (t-1, +$50/capita) | +$50 real/cap | -0.324 (0.207, p=0.119) | -0.086 (0.469, p=0.854) |
| `orsa_supp_real_va_yoy_pct` | Wildfire Acres Burned (+1 log unit /1k sq mi) | +1 log unit | -0.014 (0.113, p=0.901) | +0.265 (0.088, p=0.003) |
| `orsa_supp_real_va_yoy_pct` | Poor Air Quality / Smoke Days (+10 days AQI>100) | +10 days/yr | +0.023 (0.448, p=0.959) | +0.022 (0.700, p=0.975) |
