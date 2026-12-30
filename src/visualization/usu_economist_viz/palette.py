"""USU colors, chart-specific ordering, perceptual ramps and accessibility audits.

The fixed brand colors are deliberately not changed to manufacture an accessibility
pass. The audit distinguishes text contrast, graphical contrast, and a heuristic
color-distinguishability screen. Redundant labels, markers and patterns remain
necessary. Machado et al. (2009) severity-1 matrices operate on linear sRGB.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb, to_rgba
from numpy.typing import NDArray

AGGIE_BLUE = "#0F2439"
FIGHTING_WHITE = "#FFFFFF"
GRAY = "#A2AAAD"
BLACK = "#000000"
SKY_BLUE = "#288DC2"
ELECTRIC_BLUE = "#01ADD8"
HUNTER_GREEN = "#124734"
SAGE_GREEN = "#6B9E85"
TANGERINE = "#F58220"
WATERMELON = "#F16278"
SUNFLOWER = "#F6BD17"
SAND = "#D1CBBD"

COLORS: dict[str, str] = {
    "aggie_blue": AGGIE_BLUE, "fighting_white": FIGHTING_WHITE,
    "gray": GRAY, "black": BLACK, "sky_blue": SKY_BLUE,
    "electric_blue": ELECTRIC_BLUE, "hunter_green": HUNTER_GREEN,
    "sage_green": SAGE_GREEN, "tangerine": TANGERINE,
    "watermelon": WATERMELON, "sunflower": SUNFLOWER, "sand": SAND,
    "ink": "#1A1F24", "grid": "#D5D9DB", "footer": "#59626A",
    "light_neutral": "#F4F3EF",
    # Retain the canvas keys as aliases; every mode uses Fighting White.
    "print_background": FIGHTING_WHITE, "cool_background": FIGHTING_WHITE,
}

PALETTES: dict[str, tuple[str, ...]] = {
    "categorical_primary": (AGGIE_BLUE, SKY_BLUE, TANGERINE, SAGE_GREEN,
                            WATERMELON, HUNTER_GREEN, ELECTRIC_BLUE, SUNFLOWER),
    "line_default": (AGGIE_BLUE, SKY_BLUE, WATERMELON, HUNTER_GREEN,
                     TANGERINE, ELECTRIC_BLUE),
    "bar_grouped": (AGGIE_BLUE, TANGERINE, SKY_BLUE, SAGE_GREEN),
    "bar_stacked": (AGGIE_BLUE, SKY_BLUE, ELECTRIC_BLUE, SAND, GRAY),
    "highlight_focus": (AGGIE_BLUE, GRAY, SAND),
    "highlight_tangerine": (TANGERINE, GRAY, SAND),
    "binary": (AGGIE_BLUE, TANGERINE),
}

_RAMP_ANCHORS: dict[str, tuple[str, ...]] = {
    "sequential_blue": (FIGHTING_WHITE, SKY_BLUE, AGGIE_BLUE),
    "sequential_green": (FIGHTING_WHITE, SAGE_GREEN, HUNTER_GREEN),
    "diverging_usu": (AGGIE_BLUE, COLORS["light_neutral"], TANGERINE),
    "diverging_watermelon": (AGGIE_BLUE, COLORS["light_neutral"], WATERMELON),
}

# Machado, Oliveira & Fernandes, TVCG 15(6), 2009; severity = 1.0.
# Author's supplement: https://www.inf.ufrgs.br/~oliveira/pubs_files/
# CVD_Simulation/CVD_Simulation.html ; doi:10.1109/TVCG.2009.113
_CVD: dict[str, NDArray[np.float64]] = {
    "protanopia": np.array([[0.152286, 1.052583, -0.204868],
                            [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968],
                              [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779],
                            [-0.078411, 0.930809, 0.147602],
                            [0.004733, 0.691367, 0.303900]]),
}


def _linearize(rgb: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _encode(linear: NDArray[np.float64]) -> NDArray[np.float64]:
    linear = np.clip(linear, 0, 1)
    return np.where(linear <= 0.0031308, 12.92 * linear,
                    1.055 * np.power(linear, 1 / 2.4) - 0.055)


def _lab(rgb: NDArray[np.float64]) -> NDArray[np.float64]:
    xyz = _linearize(rgb) @ np.array([[0.4124564, 0.2126729, 0.0193339],
                                     [0.3575761, 0.7151522, 0.1191920],
                                     [0.1804375, 0.0721750, 0.9503041]])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    delta = 6 / 29
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4 / 29)
    return np.stack((116 * f[..., 1] - 16,
                     500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])), axis=-1)


def _lab_to_rgb(lab: NDArray[np.float64]) -> NDArray[np.float64]:
    fy = (lab[..., 0] + 16) / 116
    f = np.stack((fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200), axis=-1)
    delta = 6 / 29
    xyz = np.where(f > delta, f**3, 3 * delta**2 * (f - 4 / 29))
    xyz *= np.array([0.95047, 1.0, 1.08883])
    linear = xyz @ np.array([[3.2404542, -0.9692660, 0.0556434],
                             [-1.5371385, 1.8760108, -0.2040259],
                             [-0.4985314, 0.0415560, 1.0572252]])
    return _encode(linear)


def relative_luminance(color: str) -> float:
    """Calculate WCAG relative luminance for an opaque sRGB color.

    Parameters
    ----------
    color : str
        Any Matplotlib color string; alpha must be 1.

    Returns
    -------
    float
        Relative luminance from 0 (black) to 1 (white).

    Raises
    ------
    ValueError
        If color is translucent. Composite it explicitly before an audit.
    """
    rgba = to_rgba(color)
    if rgba[3] != 1:
        raise ValueError("Contrast requires opaque colors; composite alpha first.")
    return float(np.dot(_linearize(np.array(rgba[:3])), [0.2126, 0.7152, 0.0722]))


def contrast_ratio(foreground: str, background: str = FIGHTING_WHITE) -> float:
    """Calculate the WCAG contrast ratio between two opaque sRGB colors.

    Parameters
    ----------
    foreground, background : str
        Opaque Matplotlib colors. Ratios are symmetric.

    Returns
    -------
    float
        Ratio from 1 to 21; normal text requires 4.5, graphical marks 3.
    """
    l1, l2 = sorted((relative_luminance(foreground), relative_luminance(background)))
    return (l2 + 0.05) / (l1 + 0.05)


def simulate_cvd(colors: str | Sequence[str],
                 deficiency: str = "deuteranopia") -> str | list[str]:
    """Simulate complete color vision deficiency using Machado matrices.

    Parameters
    ----------
    colors : str or sequence of str
        One opaque sRGB color or a sequence of colors.
    deficiency : {'protanopia', 'deuteranopia', 'tritanopia'}
        Complete dichromacy model, applied to linear sRGB, then gamut clipped.

    Returns
    -------
    str or list of str
        Simulated hex colors, preserving scalar versus sequence input.

    Notes
    -----
    A simulation is a design screening aid, not a clinical prediction or a
    guarantee that a chart is accessible. Alpha is rejected rather than ignored.
    """
    if deficiency not in _CVD:
        raise ValueError(f"Unknown deficiency {deficiency!r}; choose {tuple(_CVD)}.")
    scalar = isinstance(colors, str)
    values = [colors] if scalar else list(colors)
    if not values:
        return []
    for value in values:
        if to_rgba(value)[3] != 1:
            raise ValueError("CVD simulation requires opaque colors.")
    rgb = np.array([to_rgb(value) for value in values])
    simulated = _encode(_linearize(rgb) @ _CVD[deficiency].T)
    result = [to_hex(value).upper() for value in simulated]
    return result[0] if scalar else result


def get_colormap(name: str = "sequential_blue") -> LinearSegmentedColormap:
    """Create a dense CIELAB-interpolated, brand-anchored colormap.

    Parameters
    ----------
    name : str
        ``sequential_blue``, ``sequential_green``, ``diverging_usu``, or
        ``diverging_watermelon``; append ``_r`` to reverse.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        257-node color map. Sequential ramps use arc-length parameterization
        in CIELAB; diverging ramps meet at the exact neutral at 0.5.

    Notes
    -----
    CIELAB interpolation improves uniformity over sRGB interpolation. Clipping
    to the sRGB gamut can alter local uniformity. The mandated diverging
    endpoints have unequal lightness, so the map is not lightness-symmetric.
    """
    reverse = name.endswith("_r")
    base = name[:-2] if reverse else name
    if base not in _RAMP_ANCHORS:
        raise ValueError(f"Unknown colormap {name!r}; choose {tuple(_RAMP_ANCHORS)}.")
    anchors = np.array([to_rgb(c) for c in _RAMP_ANCHORS[base]])
    labs = _lab(anchors)
    if base.startswith("diverging"):
        # Equal halves preserve the meaningful center; exact endpoints are kept.
        positions = np.array([0.0, 0.5, 1.0])
    else:
        distances = np.linalg.norm(np.diff(labs, axis=0), axis=1)
        positions = np.r_[0, np.cumsum(distances)] / distances.sum()
    t = np.linspace(0, 1, 257)
    interpolated = np.column_stack([np.interp(t, positions, labs[:, j]) for j in range(3)])
    rgb = _lab_to_rgb(interpolated)
    rgb[0], rgb[-1] = anchors[0], anchors[-1]
    if base.startswith("diverging"):
        rgb[128] = anchors[1]
    cmap = LinearSegmentedColormap.from_list("usu_" + base, rgb, N=257)
    return cmap.reversed(name="usu_" + name) if reverse else cmap


def register_colormaps() -> None:
    """Register USU continuous maps with Matplotlib, idempotently.

    Returns
    -------
    None
        Maps are available as ``usu_sequential_blue`` and corresponding names.

    Notes
    -----
    Seaborn has no public registry for arbitrary named categorical palettes.
    Pass ``get_palette(name)`` to its ``palette`` argument. This function uses
    Matplotlib's public colormap registry, which Seaborn also supports.
    """
    for name in _RAMP_ANCHORS:
        for suffix in ("", "_r"):
            cmap = get_colormap(name + suffix)
            if cmap.name not in mpl.colormaps:
                mpl.colormaps.register(cmap)


def get_palette(name: str = "categorical_primary", n_colors: int | None = None) -> list[str]:
    """Return a fresh chart-specific color sequence for Seaborn or Matplotlib.

    Parameters
    ----------
    name : str
        A key in ``PALETTES`` or a continuous colormap name.
    n_colors : int, optional
        Number of colors. Defaults to the entire discrete palette or eight
        evenly spaced samples for a continuous ramp.

    Returns
    -------
    list of str
        Hex colors, in the documented editorial ordering.

    Raises
    ------
    ValueError
        For unknown names, nonpositive lengths, or requests exceeding a
        discrete palette's length. Colors are never silently recycled.
    """
    if n_colors is not None and (isinstance(n_colors, bool) or
                                 not isinstance(n_colors, (int, np.integer)) or n_colors < 1):
        raise ValueError("n_colors must be a positive integer or None.")
    if name in PALETTES:
        palette = PALETTES[name]
        count = len(palette) if n_colors is None else n_colors
        if count > len(palette):
            raise ValueError(f"{name!r} has {len(palette)} distinct colors; requested {count}.")
        return list(palette[:count])
    cmap = get_colormap(name)
    count = 8 if n_colors is None else n_colors
    return [to_hex(cmap(float(t))).upper() for t in np.linspace(0, 1, count)]


def validate_palette(palette: str | Sequence[str] = "categorical_primary",
                     background: str = FIGHTING_WHITE,
                     min_distance: float = 10.0) -> dict[str, Any]:
    """Audit contrast and pairwise CIELAB distances without altering colors.

    Parameters
    ----------
    palette : str or sequence of str
        Registered palette name or explicit list of opaque colors.
    background : str
        Opaque chart background, including the actual web or print canvas.
    min_distance : float
        Screening cutoff for CIE76 distances in normal and simulated vision.
        Ten is a conservative design heuristic, not a WCAG requirement.

    Returns
    -------
    dict
        JSON-ready report with ``colors``, ``contrast`` records (``text_aa``
        and ``graphics_aa``), and ``simulations`` containing colors, pairwise
        distances and close pairs. ``all_text_aa`` / ``all_graphics_aa`` refer
        only to the background contrast test, never total WCAG conformance.
    """
    if not np.isfinite(min_distance) or min_distance <= 0:
        raise ValueError("min_distance must be finite and positive.")
    colors = get_palette(palette) if isinstance(palette, str) else list(palette)
    if not colors:
        raise ValueError("An audit requires at least one color.")
    ratios = [contrast_ratio(c, background) for c in colors]
    contrast = [{"color": c, "ratio": r, "text_aa": r >= 4.5,
                 "graphics_aa": r >= 3.0} for c, r in zip(colors, ratios, strict=False)]
    simulations: dict[str, Any] = {}
    for vision in ("normal", "protanopia", "deuteranopia", "tritanopia"):
        simulated = colors if vision == "normal" else simulate_cvd(colors, vision)
        lab = _lab(np.array([to_rgb(c) for c in simulated]))
        pairs = [{"indices": [i, j], "colors": [colors[i], colors[j]],
                  "distance": float(np.linalg.norm(lab[i] - lab[j]))}
                 for i, j in combinations(range(len(colors)), 2)]
        close = [p for p in pairs if p["distance"] < min_distance]
        simulations[vision] = {"colors": simulated, "pairwise_distances": pairs,
                               "close_pairs": close,
                               "minimum_distance": min((p["distance"] for p in pairs), default=None),
                               "passes_screen": not close}
    return {"palette": palette if isinstance(palette, str) else "custom",
            "background": to_hex(background).upper(), "colors": colors,
            "contrast": contrast, "all_text_aa": all(r >= 4.5 for r in ratios),
            "all_graphics_aa": all(r >= 3 for r in ratios),
            "distance_metric": "CIELAB Delta E 1976 (D65)",
            "distance_threshold": min_distance, "simulations": simulations,
            "caveat": "Screening only; use labels, markers or patterns. No full WCAG certification."}
