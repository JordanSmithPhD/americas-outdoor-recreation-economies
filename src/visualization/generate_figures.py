"""Unified figure orchestrator for Policy Report and Technical Appendix figures.

Delegates executive, jargon-free policy figures to ``generate_policy_figures.py``
(``fig01``–``fig08``) and technical ML/econometric diagnostic figures to
``generate_appendix_figures.py`` (``fig_app01``–``fig_app02``), removing any
deprecated figure exports so ``outputs/figures/`` remains clean.
"""

from __future__ import annotations

import logging
from pathlib import Path

from src.config import PATHS
from src.visualization.generate_appendix_figures import generate_all_appendix_figures
from src.visualization.generate_policy_figures import generate_all_policy_figures

logger = logging.getLogger(__name__)

DEPRECATED_STEMS = [
    "fig03_domain_shap_comparison",
    "fig05_nonlinear_thresholds_and_headwinds",
    "fig06_state_shap_waterfalls",
    "fig07_causal_dml_vs_twfe_policy",
    "fig08_ml_cv_and_state_typology",
]


def _cleanup_deprecated_figures() -> None:
    """Remove deprecated figure exports superseded by the executive-ready suite."""
    for stem in DEPRECATED_STEMS:
        for ext in ("png", "pdf", "svg"):
            p = PATHS.outputs_figures / f"{stem}.{ext}"
            if p.exists():
                p.unlink()
                logger.info("Removed superseded figure export: %s", p.name)


def generate_all_clean_figures(out_dir: Path | None = None) -> list[Path]:
    """Generate all 10 alternative figures without titles, subtitles, or notes/sources."""
    target = out_dir or (PATHS.outputs_figures / "no_titles_notes")
    policy_figs = generate_all_policy_figures(clean=True, out_dir=target)
    appendix_figs = generate_all_appendix_figures(clean=True, out_dir=target)
    return policy_figs + appendix_figs


def generate_all_figures(*, include_clean: bool = True) -> list[Path]:
    """Generate all 8 executive policy figures and 2 technical appendix figures."""
    _cleanup_deprecated_figures()
    policy_figs = generate_all_policy_figures()
    appendix_figs = generate_all_appendix_figures()
    all_figs = policy_figs + appendix_figs
    if include_clean:
        all_figs.extend(generate_all_clean_figures())
    return all_figs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate Policy Report and Technical Appendix figures.")
    parser.add_argument(
        "--clean-only",
        action="store_true",
        help="Generate only the alternative title/subtitle/note-free figures in outputs/figures/no_titles_notes/.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    if args.clean_only:
        files = generate_all_clean_figures()
        print(f"Successfully generated {len(files)} title/note-free figures in outputs/figures/no_titles_notes/ (PNG + PDF + SVG).")
    else:
        files = generate_all_figures(include_clean=True)
        print(f"Successfully generated {len(files)} figure sets (full + clean; PNG + PDF + SVG).")
