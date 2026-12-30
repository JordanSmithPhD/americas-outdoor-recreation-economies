"""Centralized configuration, pathlib directory registry, API key loading, and seeding.

Engineering rules enforced:
- Never hardcode file paths; resolve all project directories via ``pathlib``.
- Load API credentials exclusively from ``.env`` via ``python-dotenv``.
- Enforce deterministic global random seeding (``SEED = 42``) across splits and models.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

SEED: int = 42
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectPaths:
    """Canonical pathlib-based directory layout rooted at the repository root."""

    root: Path = PROJECT_ROOT
    config: Path = PROJECT_ROOT / "config"
    settings_yaml: Path = PROJECT_ROOT / "config" / "settings.yaml"
    feature_registry_yaml: Path = PROJECT_ROOT / "config" / "feature_registry.yaml"
    env_file: Path = PROJECT_ROOT / ".env"

    data: Path = PROJECT_ROOT / "data"
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_interim: Path = PROJECT_ROOT / "data" / "interim"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"

    notebooks: Path = PROJECT_ROOT / "notebooks"

    outputs: Path = PROJECT_ROOT / "outputs"
    outputs_figures: Path = PROJECT_ROOT / "outputs" / "figures"
    outputs_tables: Path = PROJECT_ROOT / "outputs" / "tables"
    outputs_report: Path = PROJECT_ROOT / "outputs" / "report"

    tests: Path = PROJECT_ROOT / "tests"

    def ensure_dirs(self) -> None:
        """Create standard data and output directories if they do not exist."""
        for directory in (
            self.data_raw,
            self.data_interim,
            self.data_processed,
            self.outputs_figures,
            self.outputs_tables,
            self.outputs_report,
        ):
            directory.mkdir(parents=True, exist_ok=True)


PATHS = ProjectPaths()


def set_global_seed(seed: int = SEED) -> int:
    """Set deterministic random seeds for Python stdlib and NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed


def load_env(env_path: Path | None = None, override: bool = False) -> bool:
    """Load environment variables from `.env` using python-dotenv."""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ImportError(
            "python-dotenv is required to load API keys. "
            "Install project dependencies with `uv pip install -e '.[dev]'`."
        ) from exc

    target = env_path or PATHS.env_file
    return bool(load_dotenv(dotenv_path=target, override=override))


def get_api_key(env_var: str, required: bool = True) -> str | None:
    """Retrieve an API key from environment variables without logging its value.

    Automatically loads `.env` if the requested variable is not yet populated.
    """
    value = os.getenv(env_var)
    if not value and PATHS.env_file.exists():
        load_env(override=False)
        value = os.getenv(env_var)

    if required and not value:
        raise OSError(
            f"Missing required API key environment variable `{env_var}`. "
            f"Add `{env_var}` to `{PATHS.env_file.name}` (see `.env.example`)."
        )
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    """Read and parse a YAML file using PyYAML's safe loader."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to read config/*.yaml. "
            "Install project dependencies with `uv pip install -e '.[dev]'`."
        ) from exc

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {path}")
    return data


@lru_cache(maxsize=1)
def load_settings() -> dict[str, Any]:
    """Load and cache `config/settings.yaml`."""
    return _load_yaml(PATHS.settings_yaml)


@lru_cache(maxsize=1)
def load_feature_registry() -> dict[str, Any]:
    """Load and cache `config/feature_registry.yaml`."""
    return _load_yaml(PATHS.feature_registry_yaml)
