"""Reusable USU editorial chart styling for Seaborn and Matplotlib.

Importing this package does not change plotting defaults. Call ``set_theme()``
before plotting, then use the axes/grid and figure-chrome helpers to finish the
editorial layout. See ``STYLE_GUIDE.md`` for recipes and accessibility limits.
"""

from .layout import (
    add_annotation,
    add_broken_yaxis,
    add_economist_chrome,
    add_figure_legend,
    add_recession_band,
    direct_label_lines,
    format_economist_axes,
    format_facet_grid,
    format_year_ticks,
    save_figure,
)
from .palette import (
    AGGIE_BLUE,
    BLACK,
    COLORS,
    ELECTRIC_BLUE,
    FIGHTING_WHITE,
    GRAY,
    HUNTER_GREEN,
    PALETTES,
    SAGE_GREEN,
    SAND,
    SKY_BLUE,
    SUNFLOWER,
    TANGERINE,
    WATERMELON,
    contrast_ratio,
    get_colormap,
    get_palette,
    register_colormaps,
    relative_luminance,
    simulate_cvd,
    validate_palette,
)
from .theme import (
    FONT_PRIORITY,
    SIZE_PRESETS,
    get_figsize,
    resolve_fonts,
    set_theme,
    set_usu_economist_theme,
)

__version__ = "1.0.0"

__all__ = [
    "AGGIE_BLUE", "BLACK", "COLORS", "ELECTRIC_BLUE", "FIGHTING_WHITE", "GRAY",
    "HUNTER_GREEN", "PALETTES", "SAGE_GREEN", "SAND", "SKY_BLUE", "SUNFLOWER",
    "TANGERINE", "WATERMELON", "contrast_ratio", "get_colormap", "get_palette",
    "register_colormaps", "relative_luminance", "simulate_cvd", "validate_palette",
    "FONT_PRIORITY", "SIZE_PRESETS", "get_figsize", "resolve_fonts", "set_theme",
    "set_usu_economist_theme", "add_broken_yaxis", "add_economist_chrome",
    "add_recession_band", "direct_label_lines", "format_economist_axes",
    "format_facet_grid", "save_figure", "add_annotation", "add_figure_legend",
    "format_year_ticks",
]
