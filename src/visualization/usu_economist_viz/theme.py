"""Theme initialization, installed-font selection and physical sizing presets."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import seaborn as sns
from matplotlib import font_manager
from matplotlib import style as mplstyle

from .palette import COLORS, get_palette, register_colormaps

SIZE_PRESETS: dict[str, tuple[float, float]] = {
    "single_col": (3.5, 4.2),
    "double_col": (7.2, 4.8),
    "wide_report": (8.0, 5.5),
    "slide_16_9": (12.8, 7.2),
}
FONT_PRIORITY: tuple[str, ...] = (
    "Gotham", "Roboto", "Roboto Condensed", "Helvetica Neue", "Arial", "DejaVu Sans",
)


def _restricted(name: str) -> bool:
    # A font cannot be made suitable by choosing a different face or weight.
    normalized = " ".join(name.casefold().replace("-", " ").split())
    return any(normalized.startswith(value) for value in
               ("univers", "trajan", "utah state bold"))


def _complete_families() -> dict[str, str]:
    available: dict[str, set[int]] = {}
    names: dict[str, str] = {}
    for entry in font_manager.fontManager.ttflist:
        if entry.style != "normal" or _restricted(entry.name) or not Path(entry.fname).is_file():
            continue
        weight = (font_manager.weight_dict.get(entry.weight, -1)
                  if isinstance(entry.weight, str) else entry.weight)
        key = entry.name.casefold()
        names[key] = entry.name
        available.setdefault(key, set()).add(int(weight))
    # Matplotlib can select a bold-only or italic-only family for regular text.
    # Exact normal/bold faces avoid synthetic styling and font-manager warnings.
    return {key: names[key] for key, weights in available.items() if {400, 700} <= weights}


def resolve_fonts(preferred: str | Sequence[str] | None = None) -> list[str]:
    """Build a complete-family font fallback stack in USU priority order.

    Parameters
    ----------
    preferred : str or sequence of str, optional
        Additional preferred families, placed before the standard stack if
        installed with upright regular and bold faces. Restricted logo fonts
        raise ``ValueError`` even if absent.

    Returns
    -------
    list of str
        Available complete families, ending in bundled DejaVu Sans. Families
        with only an italic or bold face are excluded, preventing substituted
        body weights and font-manager log warnings on headless servers.

    Notes
    -----
    Call ``font_manager.fontManager.addfont(path)`` before this function to use
    an appropriately licensed local font. No fonts are downloaded or bundled.
    """
    requested = [preferred] if isinstance(preferred, str) else list(preferred or [])
    if any(_restricted(name) for name in requested):
        raise ValueError("Requested font is restricted to official USU logos.")
    installed = _complete_families()
    if "dejavu sans" not in installed:
        # Keep the bundled fallback usable even with an incomplete/stale cache.
        font_dir = Path(mpl.get_data_path()) / "fonts" / "ttf"
        for filename in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"):
            font_manager.fontManager.addfont(font_dir / filename)
        installed = _complete_families()
    result: list[str] = []
    for family in [*requested, *FONT_PRIORITY]:
        resolved = installed.get(family.casefold())
        if resolved and resolved not in result:
            result.append(resolved)
    return result


def get_figsize(preset: str = "wide_report") -> tuple[float, float]:
    """Return physical figure dimensions in inches.

    Parameters
    ----------
    preset : {'single_col', 'double_col', 'wide_report', 'slide_16_9'}
        Output geometry. Type sizes remain physical points.

    Returns
    -------
    tuple of float
        Width and height in inches; export at final intended dimensions.
    """
    try:
        return SIZE_PRESETS[preset]
    except KeyError as exc:
        raise ValueError(f"Unknown size preset {preset!r}; choose {tuple(SIZE_PRESETS)}.") from exc


def set_theme(mode: str = "web", context: str = "notebook",
              palette: str = "categorical_primary", font: str | Sequence[str] | None = None,
              size: str = "wide_report") -> dict[str, Any]:
    """Apply a complete USU editorial theme to subsequent plots.

    Parameters
    ----------
    mode : {'web', 'print'}
        Output mode. Both modes use a Fighting White ``#FFFFFF`` canvas.
    context : {'paper', 'notebook', 'talk', 'poster'}
        Seaborn context. Notebook is the publication default; other contexts
        scale text and marks for their intended viewing distance.
    palette : str
        Named chart palette; change per chart with ``get_palette``.
    font : str or sequence of str, optional
        Installed preferred family or families, subject to brand restrictions.
    size : str
        Key in ``SIZE_PRESETS``; dimensions in inches.

    Returns
    -------
    dict
        Applied mode, background, font_family, font_stack, palette and figsize.

    Notes
    -----
    This function intentionally changes global rcParams. Use inside
    ``matplotlib.rc_context()`` for a temporary theme. Importing the package
    itself does not change global plotting state.
    """
    if mode not in {"web", "print"}:
        raise ValueError("mode must be 'web' or 'print'.")
    scales = {"paper": 0.9, "notebook": 1.0, "talk": 1.2, "poster": 1.45}
    if context not in scales:
        raise ValueError(f"Unknown context {context!r}; choose {tuple(scales)}.")
    fonts = resolve_fonts(font)
    colors = get_palette(palette)
    figsize = get_figsize(size)
    # Seaborn establishes its context using the public API; the stylesheet
    # then supplies the exact editorial defaults and installed-only fonts.
    sns.set_theme(context=context, style="whitegrid", palette=colors, font=fonts[0])
    mplstyle.use(str(Path(__file__).with_name("usu_economist.mplstyle")))
    background = COLORS["fighting_white"]
    scale = scales[context]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fonts,
        "font.size": 10 * scale, "axes.titlesize": 11 * scale,
        "axes.labelsize": 10 * scale, "xtick.labelsize": 9 * scale,
        "ytick.labelsize": 9 * scale, "legend.fontsize": 9 * scale,
        "legend.title_fontsize": 9 * scale, "lines.linewidth": 2.2 * scale,
        "lines.markersize": 5 * scale, "figure.facecolor": background,
        "axes.facecolor": background, "figure.figsize": figsize,
        "axes.prop_cycle": mpl.cycler(color=colors),
    })
    register_colormaps()
    mpl.rcParams["image.cmap"] = "usu_sequential_blue"
    return {"mode": mode, "background": background, "font_family": fonts[0],
            "font_stack": fonts, "palette": palette, "figsize": figsize,
            "context": context}


def set_usu_economist_theme(mode: str = "web", context: str = "notebook",
                           palette: str = "categorical_primary",
                           font: str | Sequence[str] | None = None,
                           size: str = "wide_report") -> dict[str, Any]:
    """Apply the theme using the descriptive public alias.

    Parameters
    ----------
    mode, context, palette, font, size
        See :func:`set_theme` for accepted values and behavior.

    Returns
    -------
    dict
        Applied theme configuration, as returned by :func:`set_theme`.
    """
    return set_theme(mode=mode, context=context, palette=palette, font=font, size=size)
