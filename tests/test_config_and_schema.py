"""Unit tests validating repository scaffolding, YAML configs, registry schema, and constants."""

from __future__ import annotations

import importlib.util

import pytest

from src.config import PATHS, SEED, set_global_seed
from src.constants import (
    ABBR_TO_FIPS,
    BEA_REGIONS,
    FIPS_TO_ABBR,
    OOR_ESTABLISHED_BY_FIPS,
    STATE_OOR_REGISTRY,
    STATES_50,
    VALID_STATE_FIPS,
    build_oor_panel,
    get_states_dataframe,
    normalize_state_fips,
)

HAS_YAML = importlib.util.find_spec("yaml") is not None


def test_repository_directories_exist() -> None:
    expected_dirs = [
        PATHS.config,
        PATHS.data_processed,
        PATHS.outputs_figures,
        PATHS.outputs_tables,
        PATHS.tests,
        PATHS.root / "src" / "ingestion",
        PATHS.root / "src" / "processing",
        PATHS.root / "src" / "modeling",
        PATHS.root / "src" / "visualization",
        PATHS.root / "src" / "reporting",
    ]
    for directory in expected_dirs:
        assert directory.is_dir(), f"Expected directory missing: {directory}"


def test_required_root_files_exist() -> None:
    for rel in (
        "pyproject.toml",
        ".env.example",
        ".gitignore",
        "README.md",
        "config/settings.yaml",
        "config/feature_registry.yaml",
    ):
        path = PATHS.root / rel
        assert path.is_file(), f"Required file missing: {path}"


def test_global_seed_determinism() -> None:
    import numpy as np

    set_global_seed(SEED)
    first = np.random.rand(5)
    set_global_seed(SEED)
    second = np.random.rand(5)
    assert SEED == 42
    assert np.array_equal(first, second)


def test_states_50_crosswalk_integrity() -> None:
    df = get_states_dataframe()
    assert len(STATES_50) == 50
    assert len(df) == 50
    assert df["state_fips"].nunique() == 50
    assert df["state_abbr"].nunique() == 50
    assert df["state_name"].nunique() == 50
    assert "11" not in VALID_STATE_FIPS  # DC excluded from 50-state core panel
    assert all(len(fips) == 2 and fips.isdigit() for fips in VALID_STATE_FIPS)
    assert set(df["bea_region"].unique()) == set(BEA_REGIONS)
    assert len(FIPS_TO_ABBR) == len(ABBR_TO_FIPS) == 50


def test_normalize_state_fips_handles_bea_and_ints() -> None:
    assert normalize_state_fips(4) == "04"
    assert normalize_state_fips("4") == "04"
    assert normalize_state_fips("49000") == "49"
    assert normalize_state_fips("06000") == "06"
    assert normalize_state_fips("49.0") == "49"


def test_state_oor_registry_and_panel() -> None:
    abbrs = [r.state_abbr for r in STATE_OOR_REGISTRY]
    assert len(abbrs) == len(set(abbrs)), "Duplicate states in STATE_OOR_REGISTRY"
    assert all(abbr in ABBR_TO_FIPS for abbr in abbrs)
    assert len(OOR_ESTABLISHED_BY_FIPS) == len(STATE_OOR_REGISTRY)

    panel = build_oor_panel(2012, 2025)
    assert len(panel) == 50 * 14
    assert not panel.duplicated(subset=["state_fips", "year"]).any()

    # Utah established 2013 -> 0 in 2012, 1 in 2013 with 0 years since est, 12 years in 2025
    ut_2012 = panel.query("state_fips == '49' and year == 2012").iloc[0]
    ut_2013 = panel.query("state_fips == '49' and year == 2013").iloc[0]
    ut_2025 = panel.query("state_fips == '49' and year == 2025").iloc[0]
    assert ut_2012["has_state_oor"] == 0 and ut_2012["oor_years_since_est"] == 0
    assert ut_2013["has_state_oor"] == 1 and ut_2013["oor_years_since_est"] == 0
    assert ut_2025["has_state_oor"] == 1 and ut_2025["oor_years_since_est"] == 12

    # 2026 entrants (IA, KY) must be 0 throughout 2012-2025
    assert panel.query("state_fips in ['19', '21']")["has_state_oor"].sum() == 0


@pytest.mark.skipif(not HAS_YAML, reason="PyYAML not yet installed in active Python environment")
def test_settings_yaml_schema() -> None:
    from src.config import load_settings

    cfg = load_settings()
    assert cfg["reproducibility"]["seed"] == 42
    assert cfg["panel"]["start_year"] == 2012
    assert cfg["panel"]["end_year"] == 2025
    assert cfg["panel"]["n_states"] == 50

    # Ensure no raw secret values leaked into settings.yaml (only *_env variable names)
    for api_name, api_cfg in cfg["apis"].items():
        if isinstance(api_cfg, dict) and "api_key_env" in api_cfg:
            assert api_cfg["api_key_env"].endswith("_API_KEY"), (
                f"API config `{api_name}` must reference an environment variable name"
            )


@pytest.mark.skipif(not HAS_YAML, reason="PyYAML not yet installed in active Python environment")
def test_feature_registry_schema_and_domain_coverage() -> None:
    from src.config import load_feature_registry

    reg = load_feature_registry()
    variables = reg["variables"]
    assert isinstance(variables, list) and len(variables) >= 40

    valid_roles = {"identifier", "target_primary", "target_secondary", "predictor"}
    valid_domains = {"identifier", "target", "social", "political", "economic", "environmental"}
    valid_signs = {"+", "-", "+/-", "na"}
    valid_dml_roles = {"outcome", "treatment_candidate", "confounder", "effect_modifier", "none"}

    seen_names: set[str] = set()
    predictor_domains: set[str] = set()

    for entry in variables:
        name = entry["name"]
        assert name not in seen_names, f"Duplicate variable in feature_registry.yaml: {name}"
        seen_names.add(name)

        assert entry["role"] in valid_roles, f"Invalid role for {name}"
        assert entry["domain"] in valid_domains, f"Invalid domain for {name}"
        assert entry["expected_sign"] in valid_signs, f"Invalid expected_sign for {name}"
        assert entry["dml_role"] in valid_dml_roles, f"Invalid dml_role for {name}"
        assert entry["source_url"].startswith("https://"), f"Non-HTTPS source_url for {name}"
        assert len(entry["theoretical_justification"].strip()) > 15

        if entry["role"] == "predictor":
            predictor_domains.add(entry["domain"])

    assert predictor_domains == {"social", "political", "economic", "environmental"}
    assert "orsa_real_va_yoy_pct" in seen_names
    assert "orsa_conv_real_va_yoy_pct" in seen_names
    assert "orsa_supp_real_va_yoy_pct" in seen_names
    assert "non_orsa_real_gdp_yoy_pct" in seen_names
