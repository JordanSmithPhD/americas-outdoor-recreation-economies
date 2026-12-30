"""Editorial composition beyond rcParams, for Axes and Seaborn grids.

Lengths in this module are typographic points, converted through the current
renderer. The layout artists run before the Axes on every draw, including vector
exports and resizes. Do not call tight_layout after adding editorial chrome.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox, ScaledTranslation, blended_transform_factory

from .palette import COLORS, contrast_ratio

ChartKind = Literal["line", "bar", "barh", "area", "scatter", "dumbbell", "hist"]


def _number(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) < .01:
        return f"{value:.3g}"
    if abs(value) >= 1000:
        return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"
    return f"{value:,.3f}".rstrip("0").rstrip(".")


def _baseline_limits(ax: Axes, horizontal: bool = False) -> None:
    get = ax.get_xlim if horizontal else ax.get_ylim
    set_ = ax.set_xlim if horizontal else ax.set_ylim
    a, b = get()
    lo, hi = sorted((a, b))
    if lo >= 0:
        lo = 0.0
    if hi <= 0:
        hi = 0.0
    set_((lo, hi) if a < b else (hi, lo))


def _bound_spine(ax: Axes, name: str, horizontal: bool) -> None:
    ticks = ax.get_xticks() if horizontal else ax.get_yticks()
    lo, hi = sorted(ax.get_xlim() if horizontal else ax.get_ylim())
    visible = np.asarray(ticks)[(ticks >= lo) & (ticks <= hi)]
    if len(visible) >= 2:
        ax.spines[name].set_bounds(float(visible.min()), float(visible.max()))


class _AxesGrammar(Artist):
    def __init__(self, ax: Axes, kind: str, above: bool) -> None:
        super().__init__()
        self.set_zorder(-100)
        self.ax, self.kind, self.above = ax, kind, above
        self.set_in_layout(False)

    def apply(self) -> None:
        ax = self.ax
        baseline = "left" if self.kind == "barh" else "bottom"
        _bound_spine(ax, baseline, horizontal=baseline == "bottom")
        numeric_y = self.kind not in {"barh", "dumbbell"}
        for tick in ax.yaxis.get_major_ticks():
            for label, method in ((tick.label1, ax.get_yaxis_text1_transform),
                                  (tick.label2, ax.get_yaxis_text2_transform)):
                transform, va, ha = method(6)
                if self.above and numeric_y:
                    transform += ScaledTranslation(0, 2 / 72, ax.figure.dpi_scale_trans)
                    va = "bottom"
                if self.kind == "barh" and label is tick.label1:
                    # Signed bars retain a true-zero spine, but category names
                    # stay outside the plotting region instead of at x = 0.
                    transform = blended_transform_factory(ax.transAxes, ax.transData)
                    transform += ScaledTranslation(-6 / 72, 0, ax.figure.dpi_scale_trans)
                    label.set_x(0)
                    ha = "right"
                label.set_transform(transform)
                label.set_verticalalignment(va)
                label.set_horizontalalignment(ha)
        if self.kind in {"bar", "hist"}:
            for tick in ax.xaxis.get_major_ticks():
                transform = blended_transform_factory(ax.transData, ax.transAxes)
                transform += ScaledTranslation(0, -9 / 72, ax.figure.dpi_scale_trans)
                tick.label1.set_transform(transform)
                tick.label1.set_y(0)
                tick.label1.set_verticalalignment("top")

    def draw(self, renderer: Any) -> None:
        self.apply()
        self.stale = False


def format_economist_axes(
    ax: Axes,
    kind: ChartKind = "line",
    *,
    y_axis: Literal["left", "right"] | None = None,
    grid: bool = True,
    tick_labels_above: bool = False,
    unit: str | None = None,
    unit_top_only: bool = False,
    date_format: bool = False,
) -> Axes:
    """Apply the chart-specific editorial grammar to an existing Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        A populated Axes, including one produced by an axes-level Seaborn call.
    kind : {'line', 'bar', 'barh', 'area', 'scatter', 'dumbbell', 'hist'}
        Determines the baseline, grid direction and categorical tick treatment.
        A horizontal dumbbell uses ``kind='dumbbell'``; a vertical thermometer
        uses ``kind='scatter'``.
    y_axis : {'left', 'right'}, optional
        Defaults to right for line/area; left for other kinds.
    grid : bool, default True
        Show major grids; scatter permits both directions.
    tick_labels_above : bool, default False
        Lift numeric y tick labels two points above their horizontal gridlines.
    unit : str, optional
        Prefix for '$' or a suffix for other unit strings.
    unit_top_only : bool, default False
        Print the unit on the highest visible y tick only.
    date_format : bool, default False
        Install Matplotlib's adaptive concise date locator/formatter. Use only
        for datetime data; use ``format_year_ticks`` for numeric years.

    Returns
    -------
    matplotlib.axes.Axes
        The same Axes. Bars/areas include zero, preserving negative values.

    Raises
    ------
    ValueError
        If kind/axis is unsupported or a zero-baseline chart uses a log scale.
    """
    allowed = {"line", "bar", "barh", "area", "scatter", "dumbbell", "hist"}
    if kind not in allowed:
        raise ValueError(f"Unsupported chart kind: {kind!r}; choose {sorted(allowed)}")
    if y_axis not in (None, "left", "right"):
        raise ValueError("y_axis must be 'left' or 'right'")
    if kind == "barh" and y_axis == "right":
        raise ValueError("Horizontal bars require left category labels")
    zero_chart = kind in {"bar", "barh", "area", "hist"}
    if zero_chart and (ax.get_xscale() if kind == "barh" else ax.get_yscale()) != "linear":
        raise ValueError("Zero-baseline bars, histograms and areas require a linear scale")
    ax._usu_kind = kind  # type: ignore[attr-defined]
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    baseline = "left" if kind == "barh" else "bottom"
    ax.spines[baseline].set_visible(True)
    ax.spines[baseline].set_position(("outward", 0))
    ax.spines[baseline].set_color(COLORS["aggie_blue"])
    ax.spines[baseline].set_linewidth(1.0)
    if zero_chart:
        _baseline_limits(ax, horizontal=kind == "barh")
        # Place the retained spine at the true zero, including signed data.
        ax.spines[baseline].set_position(("data", 0.0))
    ax.grid(False, which="both", axis="both")
    if grid:
        direction = "x" if kind in {"barh", "dumbbell"} else "both" if kind == "scatter" else "y"
        ax.grid(True, axis=direction, which="major", color="#D5D9DB", linewidth=0.7)
    ax.tick_params(axis="both", which="minor", length=0)
    ax.tick_params(axis="both", which="major", colors=COLORS["ink"], labelrotation=0)
    ax.tick_params(axis="y", which="both", length=0, pad=6)
    ax.tick_params(axis="x", which="major", length=0 if kind == "bar" else 3.8, direction="out", pad=5)
    side = y_axis or ("right" if kind in {"line", "area"} else "left")
    if side == "right":
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    else:
        ax.yaxis.tick_left()
        ax.yaxis.set_label_position("left")
    ax.set_ylabel("")
    if kind in {"bar", "barh", "dumbbell"}:
        ax.set_xlabel("")
    numeric_y = kind not in {"barh", "dumbbell"}
    if numeric_y and ax.get_yscale() == "linear":
        def formatter(value: float, position: int | None = None) -> str:
            text = _number(value)
            if unit:
                ticks = ax.get_yticks()
                lo, hi = sorted(ax.get_ylim())
                ticks = ticks[(ticks >= lo - 1e-9) & (ticks <= hi + 1e-9)]
                show = not unit_top_only or (len(ticks) > 0 and np.isclose(value, max(ticks)))
                if show:
                    return f"{unit}{text}" if unit in {"$", "£", "€"} else f"{text}{unit}"
            return text
        ax.yaxis.set_major_formatter(FuncFormatter(formatter))
    if kind == "barh":
        for tick in ax.get_yticklabels():
            tick.set_horizontalalignment("right")
    if date_format:
        locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for tick in ax.get_xticklabels():
        tick.set_rotation(0)
    if kind in {"bar", "barh", "hist"}:
        for patch in ax.patches:
            patch.set_edgecolor("none")
            patch.set_linewidth(0)
    finisher = getattr(ax, "_usu_axes_grammar", None)
    if finisher is None:
        finisher = _AxesGrammar(ax, kind, tick_labels_above)
        ax.add_artist(finisher)
        ax._usu_axes_grammar = finisher  # type: ignore[attr-defined]
    else:
        finisher.kind, finisher.above = kind, tick_labels_above
    finisher.apply()
    return ax


def format_year_ticks(ax: Axes, *, max_ticks: int = 6, abbreviated: bool = False) -> Axes:
    """Format numeric calendar years with horizontal integer labels.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes whose x values are numeric years, not datetime values.
    max_ticks : int, default 6
        Approximate maximum number of major intervals.
    abbreviated : bool, default False
        Show the first year and century transitions in full, then two digits.

    Returns
    -------
    matplotlib.axes.Axes
        The input Axes.
    """
    if max_ticks < 2:
        raise ValueError("max_ticks must be at least 2")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=max_ticks - 1, integer=True))
    def formatter(value: float, position: int | None = None) -> str:
        ticks = ax.get_xticks()
        lo, hi = sorted(ax.get_xlim())
        visible = ticks[(ticks >= lo) & (ticks <= hi)]
        year = int(round(value))
        full = not abbreviated or not len(visible) or np.isclose(value, visible[0]) or year % 100 == 0
        return str(year) if full else f"{year % 100:02d}"
    ax.xaxis.set_major_formatter(FuncFormatter(formatter))
    ax.tick_params(axis="x", labelrotation=0)
    return ax


def _wrap(raw: str, text: Text, width: float, renderer: Any) -> str:
    """Wrap by actual glyph widths, respecting explicit paragraph breaks."""
    fp = text.get_fontproperties()
    result: list[str] = []
    for paragraph in raw.split("\n"):
        line = ""
        words: list[str] = []
        for word in paragraph.split():
            # Dataset URLs and uninterrupted identifiers must also fit.
            while renderer.get_text_width_height_descent(word, fp, False)[0] > width and len(word) > 1:
                lo, hi = 1, len(word)
                while lo < hi:
                    middle = (lo + hi + 1) // 2
                    if renderer.get_text_width_height_descent(word[:middle], fp, False)[0] <= width:
                        lo = middle
                    else:
                        hi = middle - 1
                words.append(word[:lo])
                word = word[lo:]
            words.append(word)
        for word in words:
            candidate = f"{line} {word}".strip()
            measured = renderer.get_text_width_height_descent(candidate, fp, False)[0]
            if line and measured > width:
                result.append(line)
                line = word
            else:
                line = candidate
        result.append(line)
    return "\n".join(result)


class _ChromeLayout(Artist):
    """A draw-time layout pass, deliberately earlier than Axes drawing."""

    def __init__(self, fig: Figure, raw: dict[str, str], tag_color: str,
                 title_size: float, subtitle_size: float, footer_size: float) -> None:
        super().__init__()
        self.set_zorder(-1000)
        self.set_gid("usu-chrome-layout")
        self.fig = fig
        self.raw = raw
        self.original_axes = {ax: ax.get_position().frozen() for ax in fig.axes}
        self.axes_union = Bbox.union(list(self.original_axes.values())) if self.original_axes else Bbox.from_extents(.1, .15, .9, .8)
        self.artists: dict[str, Artist] = {}
        for role in ("title", "subtitle", "note", "source"):
            size = title_size if role == "title" else subtitle_size if role == "subtitle" else footer_size
            artist = fig.text(0, 0, raw.get(role, ""), fontsize=size,
                              fontweight="bold" if role == "title" else "normal",
                              color=COLORS["ink"] if role in {"title", "subtitle"} else COLORS["footer"],
                              ha="left", va="top" if role in {"title", "subtitle"} else "bottom",
                              linespacing=1.3, clip_on=False, parse_math=False)
            artist.set_gid(f"usu-chrome-{role}")
            self.artists[role] = artist
        rule = Line2D([0, 1], [0, 0], transform=fig.transFigure, color=tag_color,
                      linewidth=1.35, solid_capstyle="butt", clip_on=False)
        rule.set_gid("usu-chrome-rule")
        fig.add_artist(rule)
        self.artists["rule"] = rule
        tag = Rectangle((0, 0), .06, .01, transform=fig.transFigure, facecolor=tag_color,
                        edgecolor="none", clip_on=False)
        tag.set_gid("usu-chrome-tag")
        fig.add_artist(tag)
        self.artists["tag"] = tag
        self.handles: list[Artist] = []
        self.labels: list[str] = []
        self.legend: Legend | None = None
        self._legend_ncols = 0
        self._legend_wrapped: tuple[str, ...] = ()
        self._last_bounds: tuple[float, float, float, float] | None = None

    def _legend(self, renderer: Any, xleft: float, top: float, width_px: float) -> float:
        if not self.labels:
            return 0.0
        fp = self.artists["subtitle"].get_fontproperties().copy()  # type: ignore[attr-defined]
        fp.set_size(9)
        label_text = Text(fontproperties=fp)
        label_width = width_px - renderer.points_to_pixels(42)
        wrapped = tuple(_wrap(label, label_text, label_width, renderer) for label in self.labels)
        widths = [max(renderer.get_text_width_height_descent(line, fp, False)[0]
                      for line in label.split("\n")) + renderer.points_to_pixels(42)
                  for label in wrapped]
        ncols = max(1, len(self.labels))
        while ncols > 1:
            rows = int(np.ceil(len(widths) / ncols))
            total = sum(max(widths[j * rows:(j + 1) * rows], default=0) for j in range(ncols))
            if total <= width_px:
                break
            ncols -= 1
        if self.legend is None or ncols != self._legend_ncols or wrapped != self._legend_wrapped:
            self.legend = Legend(self.fig, self.handles, wrapped, loc="upper left",
                                 bbox_to_anchor=(xleft, top), bbox_transform=self.fig.transFigure,
                                 ncols=ncols, frameon=False, borderaxespad=0, borderpad=0,
                                 handlelength=1.8, handletextpad=.5, columnspacing=1.3,
                                 labelspacing=.65, prop=fp)
            self.legend.set_gid("usu-chrome-legend")
            self.artists["legend"] = self.legend
            self._legend_ncols = ncols
            self._legend_wrapped = wrapped
        self.legend.set_bbox_to_anchor((xleft, top), transform=self.fig.transFigure)
        return self.legend.get_window_extent(renderer).height

    def _reflow(self, renderer: Any) -> None:
        fig = self.fig
        fw, fh = fig.get_size_inches() * 72
        if fw < 180 or fh < 180:
            raise ValueError("Editorial figures must be at least 2.5 × 2.5 inches; use a sizing preset")
        point = renderer.points_to_pixels(1)
        width = fig.bbox.width
        height = fig.bbox.height
        gutter = max(12.0, min(20.0, fw * .035))
        xleft = gutter / fw
        xright = 1 - gutter / fw
        available = (xright - xleft) * width
        rule_y = 1 - 11 / fh
        rule = self.artists["rule"]
        rule.set_ydata([rule_y, rule_y])  # type: ignore[attr-defined]
        tag = self.artists["tag"]
        tag.set_bounds(xleft, rule_y, .06, 5 / fh)  # type: ignore[attr-defined]
        cursor = rule_y - 13 / fh
        for role in ("title", "subtitle"):
            text = self.artists[role]
            text.set_text(_wrap(self.raw[role], text, available, renderer))  # type: ignore[arg-type,attr-defined]
            text.set_position((xleft, cursor))  # type: ignore[attr-defined]
            if self.raw[role]:
                cursor -= text.get_window_extent(renderer).height / height  # type: ignore[attr-defined]
                cursor -= (5 if role == "title" else 8) / fh
        legend_height = self._legend(renderer, xleft, cursor, available)
        if legend_height:
            cursor -= legend_height / height + 10 / fh
        footer_cursor = 11 / fh
        for role in ("source", "note"):
            text = self.artists[role]
            text.set_text(_wrap(self.raw[role], text, available, renderer))  # type: ignore[arg-type,attr-defined]
            text.set_position((xleft, footer_cursor))  # type: ignore[attr-defined]
            if self.raw[role]:
                footer_cursor += text.get_window_extent(renderer).height / height + 4 / fh  # type: ignore[attr-defined]
        # Tight bboxes supply actual outside labels, panel headers and offset text.
        extra_left = extra_right = extra_bottom = extra_top = 0.0
        for ax in self.original_axes:
            if not ax.get_visible():
                continue
            bbox = ax.get_window_extent(renderer)
            tight = ax.get_tightbbox(renderer, for_layout_only=True)
            if tight is not None:
                extra_left = max(extra_left, bbox.x0 - tight.x0)
                extra_right = max(extra_right, tight.x1 - bbox.x1)
                extra_bottom = max(extra_bottom, bbox.y0 - tight.y0)
                extra_top = max(extra_top, tight.y1 - bbox.y1)
            direct = getattr(ax, "_usu_direct_labels", None)
            if direct is not None:
                extra_right = max(extra_right, direct.required_width(renderer))
        left = xleft + (max(0, extra_left) + 4 * point) / width
        right = xright - (max(0, extra_right) + 4 * point) / width
        bottom = footer_cursor + (max(0, extra_bottom) + 12 * point) / height
        top = cursor - (max(0, extra_top) + 10 * point) / height
        if (right - left) * fw < 90 or (top - bottom) * fh < 65:
            raise ValueError("Insufficient plot space: use a larger figure, shorter text or fewer legend entries")
        union = self.axes_union
        for ax, old in self.original_axes.items():
            px = left + (old.x0 - union.x0) / union.width * (right - left)
            py = bottom + (old.y0 - union.y0) / union.height * (top - bottom)
            pw = old.width / union.width * (right - left)
            ph = old.height / union.height * (top - bottom)
            ax.set_position([px, py, pw, ph])
        self._last_bounds = (left, bottom, right, top)

    def draw(self, renderer: Any) -> None:
        self._reflow(renderer)
        # This legend is owned by the layout artist, allowing safe rewrapping
        # without mutating the Figure's artist list during a draw.
        if self.legend is not None:
            self.legend.draw(renderer)
        self.stale = False

    def get_children(self) -> list[Artist]:
        return [self.legend] if self.legend is not None else []


def add_economist_chrome(
    fig: Figure,
    title: str,
    subtitle: str = "",
    source: str = "",
    note: str = "",
    *,
    tag_color: str = "#0F2439",
    legend: tuple[Sequence[Artist], Sequence[str]] | None = None,
    title_size: float = 15,
    subtitle_size: float = 11,
    footer_size: float = 8.25,
) -> dict[str, Artist]:
    """Compose a responsive title, rule, tag, legend and source block.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Populated figure. Apply this after plotting and Axes formatting.
    title, subtitle, source, note : str
        Editorial text. Units and time span belong in the subtitle. Source and
        note receive lead-ins automatically unless already present.
    tag_color : str, default '#0F2439'
        Structural accent; only Aggie Blue, Sky Blue or Tangerine are allowed.
    legend : tuple of (handles, labels), optional
        A frameless horizontal legend below the subtitle, wrapped as needed.
    title_size, subtitle_size, footer_size : float
        Font sizes in points. Titles/footers wrap using measured glyph widths.

    Returns
    -------
    dict of str to matplotlib.artist.Artist
        Managed artists keyed by title/subtitle/source/note/rule/tag/legend.

    Notes
    -----
    Disables automatic layout engines. Add all Axes first. Safe to call again:
    it updates the existing chrome without progressively shrinking the Axes.
    Layout updates before every draw, resize and export. Very small figures or
    excessive text raise an actionable ValueError rather than overlap.
    """
    allowed = {COLORS[k].lower() for k in ("aggie_blue", "sky_blue", "tangerine")}
    color = mpl.colors.to_hex(tag_color)
    if color.lower() not in allowed:
        raise ValueError("tag_color must be Aggie Blue, Sky Blue or Tangerine")
    if min(title_size, subtitle_size, footer_size) <= 0:
        raise ValueError("Text sizes must be positive")
    def prefix(value: str, label: str) -> str:
        return value if not value or value.lower().startswith(label.lower()) else f"{label} {value}"
    raw = {"title": title, "subtitle": subtitle, "source": prefix(source, "Source:"), "note": prefix(note, "Note:")}
    fig.set_layout_engine(None)
    existing = getattr(fig, "_usu_chrome", None)
    if existing is None:
        layout = _ChromeLayout(fig, raw, color, title_size, subtitle_size, footer_size)
        fig.add_artist(layout)
        fig._usu_chrome = layout  # type: ignore[attr-defined]
    else:
        layout = existing
        layout.raw = raw
        layout.artists["rule"].set_color(color)
        layout.artists["tag"].set_facecolor(color)
        for role, size in (("title", title_size), ("subtitle", subtitle_size), ("source", footer_size), ("note", footer_size)):
            layout.artists[role].set_fontsize(size)
    if legend is not None:
        add_figure_legend(fig, *legend)
    return layout.artists


def add_figure_legend(fig: Figure, handles: Sequence[Artist], labels: Sequence[str]) -> Legend:
    """Place an adaptive horizontal legend in the figure's editorial header.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure already passed to ``add_economist_chrome``.
    handles : sequence of matplotlib.artist.Artist
        Legend proxy artists or handles from ``ax.get_legend_handles_labels``.
    labels : sequence of str
        Labels corresponding one-to-one to handles.

    Returns
    -------
    matplotlib.legend.Legend
        Current legend. Reacquire from chrome after resizing if necessary.
    """
    layout = getattr(fig, "_usu_chrome", None)
    if layout is None:
        raise ValueError("Call add_economist_chrome before add_figure_legend")
    if len(handles) != len(labels) or not len(labels):
        raise ValueError("Provide equal nonzero numbers of handles and labels")
    layout.handles, layout.labels = list(handles), list(labels)
    layout.legend = None
    for ax in fig.axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    fig.canvas.draw()
    return layout.legend


class _DirectLabels(Artist):
    def __init__(self, ax: Axes, lines: Sequence[Line2D], names: Sequence[str],
                 pad: float, gap: float, fontsize: float, end_marker: bool, text_color: str) -> None:
        super().__init__()
        self.set_zorder(-900)
        self.ax = ax
        self.lines = list(lines)
        self.pad, self.gap = pad, gap
        self.texts: list[Text] = []
        self.leaders: list[Line2D] = []
        self.markers: list[Line2D] = []
        self.original_position = ax.get_position().frozen()
        for i, (line, name) in enumerate(zip(lines, names, strict=False)):
            color = line.get_color()
            label_color = (color if contrast_ratio(color, ax.get_facecolor()) >= 4.5 else COLORS["ink"]) if text_color == "auto" else color if text_color == "series" else text_color
            text = ax.text(1, .5, name, transform=ax.transAxes, fontsize=fontsize,
                           color=label_color, ha="left", va="center", clip_on=False)
            text.set_gid(f"usu-direct-label-{i}")
            text.set_in_layout(False)
            leader = Line2D([], [], transform=ax.transAxes, color=color, linewidth=.8, clip_on=False)
            leader.set_gid(f"usu-direct-leader-{i}")
            leader.set_in_layout(False)
            ax.add_line(leader)
            marker = Line2D([], [], transform=ax.transData, marker="o" if end_marker else "", markersize=4,
                            linestyle="none", color=color, clip_on=True)
            marker.set_gid(f"usu-direct-marker-{i}")
            ax.add_line(marker)
            self.texts.append(text)
            self.leaders.append(leader)
            self.markers.append(marker)

    def required_width(self, renderer: Any) -> float:
        return max(text.get_window_extent(renderer).width for text in self.texts) + self._label_offset(renderer) + renderer.points_to_pixels(5)

    def _label_offset(self, renderer: Any) -> float:
        # The right-hand numeric scale and series names need distinct gutters.
        bbox = self.ax.get_window_extent(renderer)
        outside = max((tick.get_window_extent(renderer).x1 - bbox.x1
                       for tick in self.ax.get_yticklabels()
                       if tick.get_visible()), default=0)
        return max(0, outside) + renderer.points_to_pixels(self.pad + 3)

    def draw(self, renderer: Any) -> None:
        ax = self.ax
        if getattr(ax.figure, "_usu_chrome", None) is None:
            old = self.original_position
            reserve = self.required_width(renderer) / ax.figure.bbox.width
            if (old.width - reserve) * ax.figure.get_figwidth() * 72 < 90:
                raise ValueError("Direct labels leave insufficient plot width; shorten names or enlarge the figure")
            ax.set_position([old.x0, old.y0, old.width - reserve, old.height])
        bbox = ax.get_window_extent(renderer)
        gap = max(renderer.points_to_pixels(self.gap), max(t.get_window_extent(renderer).height for t in self.texts) + renderer.points_to_pixels(3))
        half = max(t.get_window_extent(renderer).height for t in self.texts) / 2
        low, high = bbox.y0 + half + 2, bbox.y1 - half - 2
        if (len(self.texts) - 1) * gap > high - low:
            raise ValueError("Too many direct labels for plot height; increase height or use a legend")
        endpoints: list[tuple[float, float]] = []
        for line in self.lines:
            xy = np.asarray(line.get_xydata(), dtype=float)
            valid = np.isfinite(xy).all(axis=1)
            if not valid.any():
                endpoints.append((float("nan"), float("nan")))
            else:
                endpoints.append(tuple(xy[valid][-1]))
        valid_indices = [i for i, xy in enumerate(endpoints) if np.isfinite(xy).all()]
        desired = {i: float(ax.transData.transform(endpoints[i])[1]) for i in valid_indices}
        order = sorted(valid_indices, key=lambda i: desired[i])
        solved: dict[int, float] = {}
        previous = low - gap
        for i in order:
            solved[i] = max(low, desired[i], previous + gap)
            previous = solved[i]
        if order and solved[order[-1]] > high:
            solved[order[-1]] = high
            for j in range(len(order) - 2, -1, -1):
                solved[order[j]] = min(solved[order[j]], solved[order[j + 1]] - gap)
        pad_fraction = self._label_offset(renderer) / bbox.width
        for i, (text, leader, marker) in enumerate(zip(self.texts, self.leaders, self.markers, strict=False)):
            visible = i in solved
            for artist in (text, leader, marker):
                artist.set_visible(visible)
            if not visible:
                continue
            x, y = endpoints[i]
            endpoint = ax.transAxes.inverted().transform(ax.transData.transform((x, y)))
            yfrac = (solved[i] - bbox.y0) / bbox.height
            text.set_position((1 + pad_fraction, yfrac))
            scale_width = self._label_offset(renderer) - renderer.points_to_pixels(self.pad + 3)
            if scale_width > 0:
                # Do not draw leaders through the numeric scale. Preserve a
                # matching stub on either side of its reserved white gutter.
                stub_start = 1 + (scale_width + renderer.points_to_pixels(3)) / bbox.width
                stub_end = 1 + pad_fraction - renderer.points_to_pixels(2) / bbox.width
                leader.set_data([endpoint[0], 1, np.nan, stub_start, stub_end],
                                [endpoint[1], yfrac, np.nan, yfrac, yfrac])
            else:
                leader.set_data([endpoint[0], 1 + pad_fraction * .8], [endpoint[1], yfrac])
            marker.set_data([x], [y])
        self.stale = False


def direct_label_lines(
    ax: Axes,
    labels: Sequence[str] | None = None,
    *,
    pad: float = 6,
    min_gap: float = 13,
    fontsize: float = 9,
    end_marker: bool = True,
    text_color: str = "auto",
) -> list[Text]:
    """Label line endpoints with a bounded vertical collision solver.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Populated line chart. Call after adding editorial chrome.
    labels : sequence of str, optional
        Names in line order. Without this, public data-line labels are selected,
        or a simple one-entry-per-series Seaborn legend supplies the names.
        Complex hue/style legends require explicit names in data-line order.
    pad, min_gap, fontsize : float
        Right padding, minimum vertical separation and text size, in points.
    end_marker : bool, default True
        Mark the latest finite observation in each series.
    text_color : str, default 'auto'
        Use the series color if it meets 4.5:1 contrast, otherwise dark ink.
        ``'series'`` forces matching colors; another color fixes all text.

    Returns
    -------
    list of matplotlib.text.Text
        Labels, updated before every draw. Existing legend is removed.

    Notes
    -----
    Uses each line's last finite point. Sort time-series observations first.
    Works with numeric/datetime x values and transformed y axes. A label gutter
    is reserved without changing data limits. Insufficient height raises an
    error. Repeated calls replace previous labels.
    """
    if min(pad, min_gap, fontsize) <= 0:
        raise ValueError("pad, min_gap and fontsize must be positive")
    previous = getattr(ax, "_usu_direct_labels", None)
    previous_lines: list[Line2D] = []
    previous_names: list[str] = []
    if previous is not None:
        previous_lines = previous.lines
        previous_names = [text.get_text() for text in previous.texts]
        if getattr(ax.figure, "_usu_chrome", None) is None:
            ax.set_position(previous.original_position)
        for artist in previous.texts + previous.leaders + previous.markers:
            artist.remove()
        previous.remove()
    lines = [line for line in ax.lines if len(line.get_xdata()) > 0 and not str(line.get_gid() or "").startswith("usu-")]
    if labels is None:
        public = [line for line in lines if not line.get_label().startswith("_")]
        legend = ax.get_legend()
        if public:
            lines = public
            names = [line.get_label() for line in lines]
        elif len(previous_lines) == len(lines) and set(previous_lines) == set(lines):
            lines, names = previous_lines, previous_names
        elif legend is not None and len(legend.get_texts()) == len(lines):
            names = [text.get_text() for text in legend.get_texts()]
            proxies = legend.legend_handles
            if all(isinstance(proxy, Line2D) for proxy in proxies):
                # Standard Seaborn hue legends preserve semantic order. Match
                # proxies when a user has explicitly reordered the legend.
                unmatched = list(lines)
                ordered: list[Line2D] = []
                for proxy in proxies:
                    matches = [line for line in unmatched
                               if mpl.colors.to_rgba(line.get_color()) == mpl.colors.to_rgba(proxy.get_color())
                               and line.get_linestyle() == proxy.get_linestyle()]
                    chosen = matches[0] if matches else unmatched[0]
                    ordered.append(chosen)
                    unmatched.remove(chosen)
                lines = ordered
        else:
            names = []
    else:
        names = list(labels)
    if not lines or len(lines) != len(names):
        raise ValueError("Provide one label per data line, or give each line a public label")
    controller = _DirectLabels(ax, lines, names, pad, min_gap, fontsize, end_marker, text_color)
    ax.figure.add_artist(controller)
    ax._usu_direct_labels = controller  # type: ignore[attr-defined]
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    return controller.texts


def add_broken_yaxis(ax: Axes, *, side: Literal["left", "right"] | None = None,
                     size: float = 4, color: str = "#0F2439") -> list[Line2D]:
    """Disclose a truncated numeric y scale with two diagonal break strokes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Line, scatter or vertical thermometer Axes with zero outside its y range.
    side : {'left', 'right'}, optional
        Defaults to the side carrying y labels.
    size : float, default 4
        Stroke size in typographic points, not pixels.
    color : str, default '#0F2439'
        Break ink.

    Returns
    -------
    list of matplotlib.lines.Line2D
        Two diagonal strokes near the foot of the selected y scale.

    Raises
    ------
    ValueError
        If zero is visible or the chart is a bar, histogram or stacked area.
    """
    if getattr(ax, "_usu_kind", "") in {"bar", "barh", "area", "hist"}:
        raise ValueError("Never truncate the quantitative baseline of bars or areas")
    lo, hi = sorted(ax.get_ylim())
    if lo <= 0 <= hi:
        raise ValueError("A break requires an explicitly truncated y range excluding zero")
    if side not in (None, "left", "right") or size <= 0:
        raise ValueError("Invalid side or nonpositive size")
    side = side or ("right" if ax.yaxis.get_ticks_position() == "right" else "left")
    anchor = 1.0 if side == "right" else 0.0
    # Marker geometry is in points, so resizing and backend DPI do not distort it.
    strokes: list[Line2D] = []
    for i, y in enumerate((.025, .055)):
        line = Line2D([anchor], [y], transform=ax.transAxes, linestyle="none",
                      marker=[(-1, -.6), (1, .6)], markersize=size * 2,
                      markeredgewidth=1, color=color, clip_on=False)
        line.set_gid(f"usu-axis-break-{i}")
        ax.add_line(line)
        strokes.append(line)
    return strokes


def add_recession_band(ax: Axes, start: Any, end: Any, label: str | None = None,
                       *, color: str = "#D1CBBD", alpha: float = .28) -> Rectangle | Polygon:
    """Shade an event interval without obscuring plotted data.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Time-series Axes; datetime boundaries are accepted on date axes.
    start, end : scalar or datetime-like
        Left and right event boundaries in data coordinates.
    label : str, optional
        Small label inside the band's upper edge.
    color : str, default '#D1CBBD'
        Sand or Gray is recommended.
    alpha : float, default 0.28
        Opacity in the closed interval [0, 1].

    Returns
    -------
    matplotlib.patches.Rectangle or matplotlib.patches.Polygon
        The event band, behind all data artists.
    """
    if not 0 <= alpha <= 1 or end <= start:
        raise ValueError("Require start < end and 0 <= alpha <= 1")
    band = ax.axvspan(start, end, color=color, alpha=alpha, linewidth=0, zorder=.1)
    band.set_gid("usu-event-band")
    if label:
        start_value, end_value = ax.convert_xunits(start), ax.convert_xunits(end)
        ax.text((start_value + end_value) / 2, .98, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=COLORS["footer"])
    return band


def add_annotation(ax: Axes, text: str, xy: tuple[Any, float], xytext: tuple[Any, float],
                   *, bold: bool = False, color: str = "#1A1F24", **kwargs: Any) -> Annotation:
    """Add an editorial callout with a thin pointer and readable text.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target Axes.
    text : str
        Concise callout text; explicit newlines are supported.
    xy, xytext : tuple
        Target point and text position, in data coordinates by default.
    bold : bool, default False
        Use bold weight for a focal callout.
    color : str, default '#1A1F24'
        Text and pointer color.
    **kwargs
        Additional ``Axes.annotate`` arguments, including coordinate systems,
        alignment and fontsize. Custom arrowprops replace the default pointer.

    Returns
    -------
    matplotlib.text.Annotation
        The callout artist.
    """
    defaults: dict[str, Any] = {"fontsize": 9, "fontweight": "bold" if bold else "normal",
                                "color": color, "arrowprops": {"arrowstyle": "-", "linewidth": .8, "color": color},
                                "annotation_clip": False}
    defaults.update(kwargs)
    return ax.annotate(text, xy=xy, xytext=xytext, **defaults)


def format_facet_grid(
    grid: Any,
    kind: ChartKind = "line",
    *,
    title: str = "",
    subtitle: str = "",
    source: str = "",
    note: str = "",
    tag_color: str = "#0F2439",
    legend: tuple[Sequence[Artist], Sequence[str]] | None = None,
    **axes_kwargs: Any,
) -> Any:
    """Style FacetGrid/relplot/catplot with one coherent figure header.

    Parameters
    ----------
    grid : seaborn.FacetGrid
        A fully populated grid; relplot and catplot return this object.
    kind : str, default 'line'
        Chart kind passed to ``format_economist_axes`` for every panel.
    title, subtitle, source, note : str
        Shared editorial text, rather than per-panel repetition.
    tag_color : str, default '#0F2439'
        Shared structural accent.
    legend : tuple of (handles, labels), optional
        Explicit legend. Otherwise an existing Seaborn legend is moved into
        the header using its public text/handle properties.
    **axes_kwargs
        Keyword arguments for ``format_economist_axes``.

    Returns
    -------
    seaborn.FacetGrid
        The same grid. Panel headers are bold and flush-left. Shared scales
        appear on the appropriate outer panels to avoid repeating tick labels.
    """
    if not hasattr(grid, "axes") or not hasattr(grid, "figure"):
        raise TypeError("Expected a Seaborn FacetGrid, relplot or catplot result")
    fig = grid.figure
    old_legend = getattr(grid, "legend", None)
    if old_legend is not None:
        if legend is None:
            handles = list(old_legend.legend_handles)
            labels = [t.get_text() for t in old_legend.get_texts()]
            legend = (handles, labels) if handles and labels else None
        if old_legend in fig.legends:
            old_legend.remove()
    axes = [ax for ax in np.asarray(grid.axes).flat if ax is not None]
    side = axes_kwargs.get("y_axis") or ("right" if kind in {"line", "area"} else "left")
    for ax in axes:
        if ax is None:
            continue
        panel_title = ax.get_title(loc="left") or ax.get_title() or ax.get_title(loc="right")
        for location in ("left", "center", "right"):
            ax.set_title("", loc=location)
        ax.set_title(panel_title, loc="left", fontweight="bold", fontsize=10.5, pad=9)
        format_economist_axes(ax, kind=kind, **axes_kwargs)
        # Set outer scales explicitly: Seaborn's left-only sharing flags can
        # suppress every scale when the global style starts with right ticks.
        y_siblings = [other for other in axes if other in ax.get_shared_y_axes().get_siblings(ax)
                      and np.isclose(other.get_position().y0, ax.get_position().y0, atol=.01)]
        edge = max(y_siblings, key=lambda a: a.get_position().x1) if side == "right" else min(y_siblings, key=lambda a: a.get_position().x0)
        ax.tick_params(axis="y", labelleft=ax is edge and side == "left",
                       labelright=ax is edge and side == "right")
        x_siblings = [other for other in axes if other in ax.get_shared_x_axes().get_siblings(ax)
                      and np.isclose(other.get_position().x0, ax.get_position().x0, atol=.01)]
        bottom = min(x_siblings, key=lambda a: a.get_position().y0)
        ax.tick_params(axis="x", labelbottom=ax is bottom)
    add_economist_chrome(fig, title, subtitle, source, note, tag_color=tag_color, legend=legend)
    return grid


def save_figure(fig: Figure, path: str | Path, formats: Sequence[str] = ("png", "pdf", "svg"),
                dpi: int = 300) -> list[Path]:
    """Export the full publication canvas without clipping editorial chrome.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Composed figure. Draw-time layout is applied for each output backend.
    path : str or pathlib.Path
        Output stem, or filename with a supported suffix (suffix is replaced).
    formats : sequence of {'png', 'pdf', 'svg'}, default ('png', 'pdf', 'svg')
        Requested formats, in output order; parent directories are created.
    dpi : int, default 300
        Raster resolution. Text and geometry remain vector in SVG/PDF.

    Returns
    -------
    list of pathlib.Path
        The created output files. Preset physical dimensions are preserved.

    Notes
    -----
    Full-canvas export is intentional: ``bbox_inches='tight'`` can alter page
    dimensions and move the rule away from the page edge. The theme outlines
    SVG glyphs for portable, font-independent vector output.
    """
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    formats = tuple(str(fmt).lower().lstrip(".") for fmt in formats)
    if not formats or any(fmt not in {"png", "pdf", "svg"} for fmt in formats):
        raise ValueError("formats must be a nonempty sequence of png, pdf and/or svg")
    stem = Path(path)
    if stem.suffix.lower() in {".png", ".pdf", ".svg"}:
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    outputs = []
    with mpl.rc_context({"savefig.bbox": None}):
        for fmt in dict.fromkeys(formats):
            target = Path(f"{stem}.{fmt}")
            fig.savefig(target, format=fmt, dpi=dpi, bbox_inches=None,
                        facecolor=fig.get_facecolor(), edgecolor="none")
            outputs.append(target)
    return outputs
