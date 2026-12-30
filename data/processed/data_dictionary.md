# Data Dictionary — Drivers of U.S. Outdoor Recreation Industry Growth (2012–2025)

- **Panel Dimensions:** `700` rows (`50` U.S. states × `14` years, `2012–2025`) × `126` columns
- **Geographic Scope:** All 50 U.S. states (District of Columbia `'11'` and territories excluded); canonical 2-digit zero-padded FIPS keys.
- **Real-Dollar Base Year:** Chained `2017` U.S. dollars (ORSA Value Added deflated via BEA activity-specific Chain-Type Price Indexes `2017=100`; compensation, public finance, grants, and personal income deflated via FRED `PCEPI` `2017=100`).
- **Deterministic Seed:** `SEED = 42`

## 1. Panel Identifiers

| Variable | Label | Units | Sign | Non-Null | Missing (%) | Source | Theoretical Rationale |
| :--- | :--- | :--- | :---: | ---: | ---: | :--- | :--- |
| `state_fips` | State FIPS Code | `string_2digit` | `na` | 700 | 0.0% | U.S. Census Bureau / ANSI INCITS 38:2009 | Canonical 2-digit zero-padded state FIPS key for 50-state panel alignment. |
| `state_abbr` | State Postal Abbreviation | `string_2char` | `na` | 700 | 0.0% | U.S. Postal Service / Census Bureau | Human-readable two-letter state identifier for figures and reporting. |
| `state_name` | State Name | `string` | `na` | 700 | 0.0% | U.S. Census Bureau | Official state name. |
| `bea_region` | BEA Economic Region | `categorical_8` | `na` | 700 | 0.0% | U.S. Bureau of Economic Analysis (BEA) | Official 8-region macroeconomic grouping used for spatial-block cross-validation and regional trajectory analysis. |
| `year` | Calendar Year | `integer_year` | `na` | 700 | 0.0% | Panel Time Index | Annual time dimension (T=14, 2012-2025) matching BEA ORSA state release span. |

## 2. Primary Dependent Variables (BEA ORSA)

| Variable | Label | Units | Sign | Non-Null | Missing (%) | Source | Theoretical Rationale |
| :--- | :--- | :--- | :---: | ---: | ---: | :--- | :--- |
| `orsa_real_va` | Real Outdoor Recreation Value Added | `millions_2017_usd` | `na` | 700 | 0.0% | BEA Outdoor Recreation Satellite Account (ORSA) | Inflation-adjusted total economic contribution (chained 2017 dollars) of outdoor recreation goods and services to state GDP. |
| `orsa_real_va_pc` | Real ORSA Value Added per Capita | `2017_usd_per_capita` | `na` | 700 | 0.0% | BEA ORSA / U.S. Census PEP | Scale-normalized real outdoor recreation economic output per resident, enabling cross-state comparisons independent of state size. |
| `orsa_real_va_yoy_pct` | Real ORSA Value Added YoY Growth (%) | `pct_change_yoy` | `na` | 650 | 7.1% | BEA Outdoor Recreation Satellite Account (ORSA) | Primary growth metric capturing annual real expansion or contraction of a state's outdoor recreation sector. |
| `orsa_gdp_share_pct` | ORSA Share of State GDP (%) | `percent` | `na` | 700 | 0.0% | BEA ORSA & Regional GDP Accounts | Measures structural economic dependence and specialization in outdoor recreation relative to the broader state economy. |
| `orsa_gdp_share_chg_pp` | Annual Change in ORSA Share of State GDP (pp) | `percentage_points` | `na` | 650 | 7.1% | BEA ORSA & Regional GDP Accounts | Captures whether outdoor recreation is outpacing or lagging the rest of the state economy in structural importance. |
| `orsa_emp_yoy_pct` | ORSA Employment YoY Growth (%) | `pct_change_yoy` | `na` | 650 | 7.1% | BEA Outdoor Recreation Satellite Account (ORSA) | Annual percentage change in wage-and-salary jobs supported by outdoor recreation; measures labor-market expansion. |
| `orsa_real_comp_per_worker` | Real ORSA Compensation per Worker | `2017_usd_per_job` | `na` | 700 | 0.0% | BEA ORSA (deflated via PCEPI) | Tracks job quality and real wage levels across outdoor recreation manufacturing, retail, guiding, and tourism roles. |
| `orsa_real_comp_per_worker_yoy_pct` | Real ORSA Compensation per Worker YoY Growth (%) | `pct_change_yoy` | `na` | 650 | 7.1% | BEA ORSA (deflated via PCEPI) | Annual percentage growth in real earnings per outdoor recreation worker, capturing productivity and labor tightness. |

## 3. Secondary Targets (Structural Decomposition)

| Variable | Label | Units | Sign | Non-Null | Missing (%) | Source | Theoretical Rationale |
| :--- | :--- | :--- | :---: | ---: | ---: | :--- | :--- |
| `orsa_conv_real_va_yoy_pct` | Conventional ORSA Activities Real VA YoY Growth (%) | `pct_change_yoy` | `na` | 650 | 7.1% | BEA ORSA (Core + Other Conventional Activities) | Isolates growth in core recreation production & equipment (boating/fishing, RVing, snow sports, hunting/shooting, biking, camping) from general tourism. |
| `orsa_supp_real_va_yoy_pct` | Supporting ORSA Activities Real VA YoY Growth (%) | `pct_change_yoy` | `na` | 650 | 7.1% | BEA ORSA (Supporting Activities: Travel/Tourism, Local Trips, Construction) | Isolates tourism-adjacent services (lodging, air/auto travel, food services, recreation construction) to test driver divergence vs. conventional activities. |
| `orsa_conv_share_pct` | Conventional Share of Total ORSA Value Added (%) | `percent` | `na` | 700 | 0.0% | BEA Outdoor Recreation Satellite Account (ORSA) | Distinguishes manufacturing/equipment-intensive recreation states (e.g., IN, MI) from destination-tourism states (e.g., HI, MT, FL). |

## 4. Domain A — Social & Demographic Predictors

| Variable | Label | Units | Sign | Non-Null | Missing (%) | Source | Theoretical Rationale |
| :--- | :--- | :--- | :---: | ---: | ---: | :--- | :--- |
| `population` | Total State Population | `persons` | `+` | 700 | 0.0% | U.S. Census Bureau Population Estimates Program (PEP) | Baseline domestic market size for local outdoor recreation trips, retail demand, and labor supply; also serves as per-capita denominator. |
| `pop_growth_yoy_pct` | Annual Population Growth Rate (%) | `pct_change_yoy` | `+` | 700 | 0.0% | U.S. Census Bureau Population Estimates Program (PEP) | Rapid demographic expansion drives both local recreation spending and outdoor-oriented residential construction. |
| `net_domestic_migration_rate` | Net Domestic Migration Rate (per 1,000) | `rate_per_1000_pop` | `+` | 700 | 0.0% | U.S. Census Bureau PEP Components of Change | Captures natural-amenity migration (Roback/McGranahan framework): households relocating to high-amenity states disproportionately consume outdoor recreation goods and services. |
| `median_age` | Median Age of State Population | `years` | `+/-` | 700 | 0.0% | U.S. Census Bureau ACS 1-Year Estimates | Ambiguous lifecycle effect: younger states exhibit higher high-intensity adventure participation, while older affluent cohorts spend heavily on RVing, boating, and resort travel. |
| `share_age_25_44_pct` | Population Share Aged 25–44 (%) | `percent` | `+` | 700 | 0.0% | U.S. Census Bureau ACS 1-Year Estimates | Prime working-age and family-formation cohort with peak participation rates across hiking, skiing, cycling, paddling, and camping. |
| `share_age_65_plus_pct` | Population Share Aged 65+ (%) | `percent` | `+/-` | 700 | 0.0% | U.S. Census Bureau ACS 1-Year Estimates | Retiree-heavy Sunbelt/amenity states boost leisure travel, RVing, golf, and boating expenditures, though physical participation narrows in extreme-adventure segments. |
| `pct_bachelors_plus` | Bachelor's Degree or Higher (%) | `percent` | `+` | 700 | 0.0% | U.S. Census Bureau ACS 1-Year Estimates | Consistent empirical predictor of outdoor participation intensity, willingness-to-pay for specialty outdoor gear, and nature-based tourism demand. |
| `urbanization_rate_pct` | Urban Population Share (%) | `percent` | `+/-` | 700 | 0.0% | U.S. Census Bureau Decennial Census Urban-Rural Classification | Urbanized states concentrate gear retail and outbound demand (urban escape hypothesis), whereas rural amenity states often exhibit higher ORSA GDP shares. |
| `wfh_share_pct` | Remote Work / Work-From-Home Share (%) | `percent` | `+` | 700 | 0.0% | U.S. Census Bureau ACS 1-Year Commuting Characteristics (Table B08301) | Decoupling workplace from residence enables 'Zoom-town' amenity migration, flexible weekday trail/ski access, and higher discretionary recreation time. |
| `physical_inactivity_pct` | Adult Physical Inactivity Rate (%) | `percent` | `-` | 692 | 1.1% | CDC BRFSS / PLACES | Inverse proxy for state-level active-lifestyle culture; higher leisure-time physical inactivity implies weaker resident outdoor recreation demand. |
| `obesity_prevalence_pct` | Adult Obesity Prevalence (%) | `percent` | `-` | 692 | 1.1% | CDC BRFSS / PLACES | Complementary population health/lifestyle proxy correlated with lower active outdoor recreation participation across U.S. states. |

## 5. Domain B — Political & Institutional Predictors

| Variable | Label | Units | Sign | Non-Null | Missing (%) | Source | Theoretical Rationale |
| :--- | :--- | :--- | :---: | ---: | ---: | :--- | :--- |
| `has_state_oor` | State Office of Outdoor Recreation (Indicator) | `binary` | `+` | 700 | 0.0% | Confluence of States & Outdoor Recreation Roundtable (ORR) Registry | Dedicated executive-branch OORs coordinate infrastructure grants, business recruitment, workforce pipelines, and interagency land stewardship to accelerate sector growth. |
| `oor_years_since_est` | Years Since State OOR Establishment | `years` | `+` | 700 | 0.0% | Confluence of States & Outdoor Recreation Roundtable (ORR) Registry | Captures institutional maturation and dynamic policy lag: grant programs, trail networks, and industry clusters typically compound several years post-establishment. |
| `parks_rec_exp_real_pc` | State & Local Parks/Rec Spending per Capita (Real) | `2017_usd_per_capita` | `+` | 650 | 7.1% | U.S. Census Annual Survey of State & Local Government Finances | Direct public capital and operating investment in parks, trails, boat ramps, and recreation facilities crowds in private visitor spending and equipment sales. |
| `natural_res_exp_real_pc` | State & Local Natural Resource Spending per Capita (Real) | `2017_usd_per_capita` | `+` | 650 | 7.1% | U.S. Census Annual Survey of State & Local Government Finances | Sustains fish/wildlife management, forestry, water quality, and land stewardship essential to maintaining environmental quality of recreation assets. |
| `lwcf_apportionment_real_pc` | LWCF State Apportionment per Capita (Real) | `2017_usd_per_capita` | `+` | 700 | 0.0% | National Park Service — Land and Water Conservation Fund (LWCF) | Federal matching grants (permanently funded post-2020 Great American Outdoors Act) expand state/local land acquisition and recreation infrastructure. |
| `rtp_apportionment_real_pc` | Recreational Trails Program Apportionment per Capita (Real) | `2017_usd_per_capita` | `+` | 700 | 0.0% | FHWA Recreational Trails Program (RTP) | Dedicated federal trail-building/maintenance transfers supporting motorized and non-motorized trail networks across states. |
| `state_local_tax_burden_pct` | State & Local Tax Revenue (% of Personal Income) | `percent` | `+/-` | 650 | 7.1% | U.S. Census Gov Finances & BEA Personal Income | Fiscal climate trade-off: lower tax burdens may attract outdoor gear manufacturers and retirees, while higher revenue capacity funds public lands and infrastructure. |
| `land_use_reg_index` | State Residential Land-Use Regulatory Stringency Index | `standardized_zscore` | `-` | 700 | 0.0% | Wharton Residential Land Use Regulatory Index (WRLURI 2006/2018 state aggregate) & State STR Governance | Tighter land-use/short-term rental restrictions constrain housing and lodging supply in gateway communities, raising hospitality labor costs and capping tourism capacity. |

## 6. Domain C — Economic & Infrastructure Predictors

| Variable | Label | Units | Sign | Non-Null | Missing (%) | Source | Theoretical Rationale |
| :--- | :--- | :--- | :---: | ---: | ---: | :--- | :--- |
| `real_pc_personal_income` | Real Per-Capita Personal Income | `2017_usd_per_capita` | `+` | 700 | 0.0% | BEA Regional Economic Accounts (SAINC1) / FRED | Outdoor recreation exhibits positive income elasticity (>1 for durable gear like boats/RVs and destination travel); higher disposable income stimulates demand. |
| `non_orsa_real_gdp_yoy_pct` | Non-ORSA Real State GDP YoY Growth (%) | `pct_change_yoy` | `+` | 650 | 7.1% | BEA Regional GDP (SAGDP9N) minus BEA ORSA Real Value Added | Controls for broader state macroeconomic momentum while explicitly netting out ORSA value added to prevent mechanical accounting endogeneity. |
| `unemployment_rate_pct` | Annual Average Unemployment Rate (%) | `percent` | `-` | 700 | 0.0% | Bureau of Labor Statistics (BLS) LAUS API v2 | Higher labor market slack lowers household discretionary recreation spending, though very tight labor markets may alternatively bottleneck seasonal hospitality hiring. |
| `fhfa_hpi_yoy_pct` | FHFA Housing Price Index YoY Growth (%) | `pct_change_yoy` | `+/-` | 700 | 0.0% | Federal Housing Finance Agency (FHFA) State HPI / FRED | Nonlinear threshold mechanism: moderate home equity gains generate wealth effects for big-ticket recreation purchases, whereas acute housing inflation squeezes gateway-community service workers. |
| `rpp_all_items` | BEA Regional Price Parity (All Items, U.S.=100) | `index_us_100` | `-` | 650 | 7.1% | BEA Regional Price Parities (SARPP) | Captures spatial cost-of-living differentials; excessive price levels erode destination price competitiveness and worker affordability in amenity gateways. |
| `rpp_housing` | BEA Regional Price Parity — Housing Rents (U.S.=100) | `index_us_100` | `-` | 650 | 7.1% | BEA Regional Price Parities (SARPP) | Directly measures housing affordability pressure constraining the hospitality, guiding, and seasonal recreation workforce. |
| `faa_enplanements_pc` | FAA Commercial Airport Enplanements per Capita | `enplanements_per_capita` | `+` | 700 | 0.0% | Federal Aviation Administration (FAA) ACAIS Enplanements | Air connectivity lowers travel-time costs for out-of-state visitors, especially vital for destination recreation economies (supporting activities). |
| `fhwa_vmt_pc` | Highway Vehicle Miles Traveled per Capita | `miles_per_capita` | `+` | 650 | 7.1% | Federal Highway Administration (FHWA) Highway Statistics Table VM-2 | Captures road-based mobility and drive-market accessibility underpinning RVing, boating/trailering, hunting, and regional weekend trips. |
| `broadband_adoption_pct` | Household Broadband Adoption Rate (%) | `percent` | `+` | 650 | 7.1% | U.S. Census Bureau ACS 1-Year Estimates (Table B28002) | Digital infrastructure enables remote work in rural/gateway communities, e-commerce gear sales, and digital booking/trip-planning platforms. |

## 7. Domain D — Environmental & Amenity Predictors

| Variable | Label | Units | Sign | Non-Null | Missing (%) | Source | Theoretical Rationale |
| :--- | :--- | :--- | :---: | ---: | ---: | :--- | :--- |
| `public_land_share_pct` | Public Protected Land Share (% of State Area) | `percent` | `+` | 700 | 0.0% | USGS Protected Areas Database of the U.S. (PAD-US v4.0) | Core natural capital endowment supplying open-access trail, backcountry, wildlife, and scenic recreation capacity; interacts strongly with migration and OOR capacity. |
| `nps_usfs_land_share_pct` | NPS & USFS Land Share (% of State Area) | `percent` | `+` | 700 | 0.0% | USGS PAD-US / Congressional Research Service Federal Land Ownership | National Parks and National Forests carry premier brand draw and high-value destination tourism multipliers compared to multiple-use rangelands. |
| `water_area_share_pct` | Inland & Coastal Water Share (% of State Area) | `percent` | `+` | 700 | 0.0% | U.S. Census Bureau State Area Measurements & NOAA Shoreline | Boating and fishing represent the single largest conventional ORSA category nationally; lake, river, and coastal access directly sustains marine recreation. |
| `has_ocean_or_great_lakes_coast` | Ocean or Great Lakes Coastline Indicator | `binary` | `+` | 700 | 0.0% | NOAA Office for Coastal Management | Distinguishes coastal/Great Lakes marine tourism and recreational boating markets from interior landlocked states. |
| `temp_mean_f` | Annual Mean Temperature (°F) | `degrees_f` | `+/-` | 700 | 0.0% | NOAA NCEI nClimDiv / Climate at a Glance | Nonlinear thermal comfort curve: mild temperatures lengthen shoulder seasons, whereas extreme heat suppresses mid-summer outdoor activity. |
| `temp_anomaly_f` | Annual Mean Temperature Anomaly vs. 1991–2020 (°F) | `degrees_f_anomaly` | `+/-` | 700 | 0.0% | NOAA NCEI nClimDiv / Climate at a Glance | Positive anomalies extend warm-weather recreation seasons in northern states but exacerbate extreme heat stress and snowpack loss. |
| `winter_temp_anomaly_f` | Winter (Dec–Feb) Temperature Anomaly (°F) | `degrees_f_anomaly` | `-` | 700 | 0.0% | NOAA NCEI nClimDiv / Climate at a Glance | Unusually warm winters reduce snowpack reliability and ski/snowmobile operating days in mountain and northern tier states (strong negative shock to snow activities). |
| `hdd_annual` | Annual Heating Degree Days (HDD) | `degree_days_f` | `+/-` | 700 | 0.0% | NOAA NCEI nClimDiv | Proxy for cold-season duration and winter recreation viability (snow sports, ice fishing) vs. warm-season outdoor accessibility. |
| `cdd_annual` | Annual Cooling Degree Days (CDD) | `degree_days_f` | `-` | 700 | 0.0% | NOAA NCEI nClimDiv | Measures cumulative heat exposure; excessive summer heat degrades outdoor thermal comfort and suppresses hiking, cycling, and camping visitation. |
| `precip_anomaly_pct` | Annual Precipitation Anomaly vs. 1991–2020 (%) | `percent_anomaly` | `+/-` | 700 | 0.0% | NOAA NCEI nClimDiv / Climate at a Glance | Nonlinear U-shaped hazard: severe deficits desiccate rivers/reservoirs and elevate fire risk, whereas extreme wet anomalies cancel outdoor trips and flood facilities. |
| `drought_pdsi_mean` | Annual Mean Palmer Drought Severity Index (PDSI) | `pdsi_index` | `+` | 672 | 4.0% | NOAA NCEI nClimDiv (PDSI) | More negative PDSI signals severe drought, lowering reservoir boat-ramp access, streamflows for angling/rafting, and forest health (positive sign = wetter/less drought). |
| `usdm_severe_drought_pct` | U.S. Drought Monitor Severe-to-Exceptional Area (D2–D4 %) | `percent_area_annual_mean` | `-` | 700 | 0.0% | U.S. Drought Monitor (UNL / NDMC / NOAA / USDA) | Directly quantifies weekly share of state land area under severe-to-exceptional drought (D2-D4), capturing hydrological constraints on water recreation and fire-restriction closures. |
| `wildfire_acres_burned_per_1000sqmi` | Wildfire Acres Burned per 1,000 Sq. Miles | `acres_per_1000_sqmi` | `-` | 700 | 0.0% | National Interagency Fire Center (NIFC) Annual Wildfire Statistics | Direct physical shock triggering forest/park closures, trail destruction, evacuation orders, and sharp declines in destination visitation. |
| `poor_air_quality_days` | Poor Air Quality Days (AQI > 100, Pop-Weighted County Mean) | `days_per_year` | `-` | 700 | 0.0% | U.S. EPA Air Quality System (AQS) Annual AQI by County | Wildfire smoke plumes cross state borders, creating acute disutility and health advisories that deter outdoor recreation even in states without local fires. |
| `pm25_annual_mean` | Annual Mean PM2.5 Concentration (µg/m³) | `ug_per_m3` | `-` | 695 | 0.7% | U.S. EPA Air Quality System (AQS) Annual Concentration Summary | Continuous particulate matter exposure metric capturing both acute smoke episodes and chronic air-quality drag on outdoor participation. |

## 8. Engineered Features, Lags, and Audit Columns

The merged panel includes `67` derived features and audit variables:

- **1-Year Lags (`*_lag1`):** Strictly within-state `t-1` lags (always `NaN` in `2012`) to prevent contemporaneous reverse causality and allow 2025 coverage for 1-year-lagged federal releases (Census Government Finances, BEA RPP, FHWA VMT).
- **Log1p Transforms (`log1p_*`):** Natural log `(1 + x)` transforms for skewed nonnegative levels (`population`, `real_pc_personal_income`, parks/natural resource/LWCF/RTP real per-capita spending, wildfire acres, poor air quality days).
- **YoY Changes (`*_yoy_pct`, `*_chg_pp`):** Annual growth rates for real per-capita income, FAA enplanements, FHWA VMT, remote-work share, and unemployment rate.
- **Audit & Benchmark Columns:** `acs_2020_interpolated`, `is_covid_year`, nominal ORSA sub-components, BEA GDP/population denominators, and official BEA/FRED price deflators.
