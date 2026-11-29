# sp_viz.py
"""
Visualization for spectral fidelity analysis.

Label-agnostic plotting functions with compact sizing for inline display.
All functions return Figure objects when out_path is None.
"""
from __future__ import annotations

import contextlib
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import to_hex
from matplotlib.ticker import MaxNLocator
from scipy.stats import linregress

try:
    from . import sp_theme
except ImportError:  # flat sys.path usage (module dir on sys.path)
    import sp_theme

logger = logging.getLogger(__name__)

# ── Defaults ─────────────────────────────────────────────────────────────────
CATEGORY_CMAP: str = "tab10"
SERIES_CMAP: str = "tab20"
REFERENCE_COLOR: str = "#D62728"
NEUTRAL_INK: str = "#333333"
NEUTRAL_GRID: str = "#D0D0D0"
NEUTRAL_SPINE: str = "#666666"
SHADE_COLOR: str = "#E6A800"

METRIC_PREFIXES: Tuple[str, ...] = ("R_", "r_")
METRIC_STEM_FALLBACK: str = "metric"
BAR_GROUP_WIDTH: float = 0.78
SAVE_DPI: int = 150
MISSING_MARKER: str = "\u00d7"

# Compact sizing for inline display
STYLE_RC: Dict[str, object] = {
    "figure.dpi": 100,
    "savefig.dpi": SAVE_DPI,
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "legend.title_fontsize": 8,
    "legend.frameon": False,
    "axes.unicode_minus": False,
    # Explicit values matching the previous hard-coded styling, so themes
    # can override them through rc_context without changing the default look.
    "axes.edgecolor": NEUTRAL_SPINE,
    "axes.linewidth": 0.8,
    "xtick.color": NEUTRAL_INK,
    "ytick.color": NEUTRAL_INK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "grid.color": NEUTRAL_GRID,
    "grid.linewidth": 0.6,
}

# Active theme name while inside a `_themed()` context (used by _fs()).
_THEME: Dict[str, str] = {"name": "default"}


@contextlib.contextmanager
def _themed(theme: str):
    """Apply STYLE_RC + theme rc overrides for the duration of the block."""
    global _THEME
    prev = _THEME["name"]
    _THEME["name"] = theme
    rc = dict(STYLE_RC)
    rc.update(sp_theme.rc_overrides(theme))
    try:
        with plt.rc_context(rc):
            yield
    finally:
        _THEME["name"] = prev


def _fs(key: str) -> int:
    """Font size (pt) for a named text role under the active theme."""
    return sp_theme.font_size(_THEME["name"], key)


# ── Validation helpers ───────────────────────────────────────────────────────
def _finite_1d(values: np.ndarray, name: str) -> np.ndarray:
    """Validate and convert to 1-D finite float array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got {arr.ndim}-D.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return arr


# ── Metric resolution ────────────────────────────────────────────────────────
def infer_metric_columns(df: pd.DataFrame, prefixes: Sequence[str] = METRIC_PREFIXES) -> List[str]:
    """Find numeric columns matching metric prefixes."""
    return [
        str(c) for c in df.columns
        if str(c).startswith(tuple(prefixes)) and pd.api.types.is_any_real_numeric_dtype(df[c])
    ]


def _metric_label(name: str) -> str:
    """Convert column name to display label."""
    return name.replace("_", " ").strip()


def resolve_metrics(
    df: pd.DataFrame,
    metrics: Optional[Sequence[object]] = None,
    prefixes: Sequence[str] = METRIC_PREFIXES,
) -> Tuple[Tuple[str, str], ...]:
    """Resolve metric columns to (name, label) pairs."""
    if metrics is None:
        names = infer_metric_columns(df, prefixes)
        if not names:
            raise ValueError(f"No numeric metric columns with prefixes {tuple(prefixes)}.")
        return tuple((n, _metric_label(n)) for n in names)

    pairs = []
    for item in metrics:
        if isinstance(item, str):
            pairs.append((item, _metric_label(item)))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            pairs.append((str(item[0]), str(item[1])))
        else:
            raise ValueError(f"metrics entry must be name or (name, label), got {item!r}.")

    if not pairs:
        raise ValueError("metrics is empty.")
    absent = [n for n, _ in pairs if n not in df.columns]
    if absent:
        raise ValueError(f"Metric columns not in table: {absent}.")
    return tuple(pairs)


def category_labels(df: pd.DataFrame, column: str, requested: Optional[Sequence[object]] = None) -> List[str]:
    """Get unique category labels in specified or appearance order."""
    if requested is not None:
        if len(requested) == 0:
            raise ValueError(f"'{column}' list is empty.")
        return [str(v) for v in requested]
    if column not in df.columns:
        raise ValueError(f"Column '{column}' is missing.")
    labels = [str(v) for v in pd.unique(df[column].dropna())]
    if not labels:
        raise ValueError(f"Column '{column}' has no values.")
    return labels


def palette_colors(
    labels: Sequence[str],
    cmap: str = CATEGORY_CMAP,
    overrides: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Assign colors by position with optional overrides."""
    if not labels:
        raise ValueError("No labels to colour.")
    table = colormaps[cmap]

    if hasattr(table, "colors"):
        base_colors = table.colors
        n_slots = len(base_colors)
        colors = [to_hex(base_colors[i % n_slots]) for i in range(len(labels))]
    else:
        n_slots = max(2, len(labels))
        colors = [to_hex(table(i / (n_slots - 1))) for i in range(len(labels))]

    if overrides:
        for i, label in enumerate(labels):
            if label in overrides:
                colors[i] = overrides[label]
    return colors


# ── Drawing utilities ────────────────────────────────────────────────────────
def _make_grid(nrows: int, ncols: int, panel_size: Tuple[float, float], sharey: bool = False) -> Tuple[plt.Figure, np.ndarray]:
    """Create subplot grid with specified panel size."""
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        sharey=sharey,
        squeeze=False,
        constrained_layout=True,
    )
    return fig, axes


def _style_axis(ax: plt.Axes, zero_line: bool = True, grid_axis: str = "y") -> None:
    """Apply consistent axis styling (theme-aware via rcParams)."""
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    spine_c = plt.rcParams["axes.edgecolor"]
    spine_w = plt.rcParams["axes.linewidth"]
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(spine_c)
        ax.spines[spine].set_linewidth(spine_w)
    ax.tick_params(colors=plt.rcParams["xtick.color"],
                   labelsize=plt.rcParams["xtick.labelsize"])
    ax.grid(True, axis=grid_axis, color=plt.rcParams["grid.color"],
            linewidth=plt.rcParams["grid.linewidth"], alpha=0.8)
    ax.set_axisbelow(True)
    if zero_line:
        ax.axhline(0, color=NEUTRAL_INK, linewidth=0.9, alpha=0.9)


def _freq_ticks(lo: float, hi: float, preferred: Optional[Sequence[float]], max_ticks: int = 6) -> List[float]:
    """Generate frequency tick positions."""
    if preferred:
        ticks = [float(t) for t in preferred if lo <= t <= hi]
        if len(ticks) >= 2:
            return ticks
    locator = MaxNLocator(nbins=max_ticks, steps=[1, 2, 2.5, 5, 10])
    return [float(t) for t in locator.tick_values(lo, hi) if lo <= t <= hi]


def _finish_figure(fig: plt.Figure, out_path: Optional[Path], dpi: int, formats: Sequence[str]) -> Optional[plt.Figure]:
    """Save figure or return it."""
    if out_path is None:
        return fig
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        target = out_path.with_suffix(f".{fmt.lstrip('.')}")
        fig.savefig(target, bbox_inches="tight", dpi=dpi)
        logger.info("Saved %s", target)
    plt.close(fig)
    return None


# ── Data extraction ──────────────────────────────────────────────────────────
def _pick_value(df: pd.DataFrame, metric: str, selectors: Mapping[str, object], duplicate_policy: str) -> Optional[float]:
    """Extract single metric value for given selectors."""
    if metric not in df.columns:
        raise ValueError(f"Metric column '{metric}' is missing.")
    sub = df
    for column, value in selectors.items():
        if value is None:
            continue
        if column not in sub.columns:
            raise ValueError(f"Selector column '{column}' is missing.")
        mask = sub[column] == value
        if not mask.any():
            mask = sub[column].astype(str) == str(value)
        sub = sub[mask]

    values = pd.to_numeric(sub[metric], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    if values.size == 1:
        return float(values[0])
    if duplicate_policy == "mean":
        return float(np.mean(values))
    if duplicate_policy == "first":
        return float(values[0])
    varying = [c for c in sub.columns if sub[c].nunique(dropna=False) > 1 and c != metric]
    raise ValueError(
        f"{values.size} rows match {dict(selectors)} for '{metric}'. Still varying: {varying}."
    )


def _bar_matrix(
    df: pd.DataFrame, metric: str, row_by: str, row_value: str,
    categories: Sequence[str], series: Sequence[str],
    selectors: Mapping[str, object], category_column: str,
    series_column: str, duplicate_policy: str,
) -> np.ndarray:
    """Build matrix of metric values for bar chart."""
    matrix = np.full((len(series), len(categories)), np.nan, dtype=float)
    for j, s in enumerate(series):
        for i, cat in enumerate(categories):
            cell = dict(selectors)
            cell.update({row_by: row_value, series_column: s, category_column: cat})
            value = _pick_value(df, metric, cell, duplicate_policy)
            if value is not None:
                matrix[j, i] = value
    return matrix


def _draw_bars(
    ax: plt.Axes, matrix: np.ndarray, categories: Sequence[str],
    series: Sequence[str], colors: Sequence[str], show_values: bool,
) -> None:
    """Draw grouped bar chart on axis."""
    width = BAR_GROUP_WIDTH / len(series)
    x = np.arange(len(categories))
    label_fs = _fs("tiny")
    tick_fs = _fs("tick")
    drawn_labels: List[Tuple[float, float]] = []
    for j, s in enumerate(series):
        vals = matrix[j]
        offset = (j - (len(series) - 1) / 2) * width
        present = np.isfinite(vals)
        ax.bar(x[present] + offset, vals[present], width, label=s, color=colors[j],
               edgecolor="white", linewidth=0.7, zorder=3)
        if show_values:
            for xi, vi in zip(x[present] + offset, vals[present]):
                # skip value labels that would collide with a neighbour
                if any(abs(xi - px) < 0.55 * width and
                       (vi >= 0) == (py >= 0) for px, py in drawn_labels):
                    continue
                drawn_labels.append((xi, vi))
                ax.text(xi, vi + (0.03 if vi >= 0 else -0.03), f"{vi:.2f}",
                        ha="center", va="bottom" if vi >= 0 else "top",
                        fontsize=label_fs, color=NEUTRAL_INK, zorder=4)
        for xi in x[~present] + offset:
            ax.text(xi, 0.0, MISSING_MARKER, ha="center", va="center",
                    fontsize=tick_fs, color="#999999", zorder=4)


# ── Bar charts ───────────────────────────────────────────────────────────────
def plot_metric_bars(
    df: pd.DataFrame,
    out_path: Optional[Path] = None,
    *,
    category_column: str = "ROI",
    categories: Optional[Sequence[object]] = None,
    series_column: str = "Filter",
    series: Optional[Sequence[object]] = None,
    metrics: Optional[Sequence[object]] = None,
    metric_prefixes: Sequence[str] = METRIC_PREFIXES,
    row_by: str = "Condition",
    rows: Optional[Sequence[object]] = None,
    selectors: Optional[Mapping[str, object]] = None,
    series_colors: Optional[Mapping[str, str]] = None,
    series_cmap: str = SERIES_CMAP,
    row_cmap: str = CATEGORY_CMAP,
    show_values: bool = True,
    y_limits: Optional[Tuple[float, float]] = (-1.05, 1.05),
    sharey: bool = True,
    panel_size: Tuple[float, float] = (5.0, 3.5),
    duplicate_policy: str = "raise",
    legend_title: Optional[str] = None,
    grid_cols: Optional[int] = None,
    theme: str = "default",
    dpi: int = SAVE_DPI,
    formats: Sequence[str] = ("png",),
) -> Optional[plt.Figure]:
    """
    Grouped bar chart with one row per row_by value and one column per metric.
    
    Parameters
    ----------
    df : DataFrame
        Results table with metric columns.
    out_path : Path, optional
        Save path. If None, returns Figure.
    category_column : str
        Column for x-axis categories (default: "ROI").
    series_column : str
        Column for grouped bars (default: "Filter").
    metrics : sequence, optional
        Metric columns to plot. If None, infers from prefixes.
    row_by : str
        Column for subplot rows (default: "Condition").
    panel_size : tuple
        (width, height) per panel in inches (default: (5.0, 3.5)).
    
    Returns
    -------
    Figure or None
    """
    if df.empty:
        raise ValueError("Results table is empty.")
    if duplicate_policy not in ("raise", "mean", "first"):
        raise ValueError("duplicate_policy must be 'raise', 'mean' or 'first'.")

    metric_pairs = resolve_metrics(df, metrics, metric_prefixes)
    cats = category_labels(df, category_column, categories)
    ser = category_labels(df, series_column, series)
    row_list = category_labels(df, row_by, rows)
    colors = palette_colors(ser, series_cmap, series_colors)
    row_colors = palette_colors(row_list, row_cmap)
    base = dict(selectors or {})

    # y_limits="auto" -> symmetric range fitted to the metric data
    ylim = y_limits
    if isinstance(y_limits, str) and y_limits == "auto":
        mnames = [m for m, _ in metric_pairs]
        span = float(np.nanmax(np.abs(
            pd.to_numeric(df[mnames].stack(), errors="coerce").to_numpy())))
        if np.isfinite(span):
            ylim = (-float(np.ceil(span * 20) / 20),
                    float(np.ceil(span * 20) / 20))
        else:
            ylim = None

    with _themed(theme):
        total = len(row_list) * len(metric_pairs)
        if grid_cols:
            nrows_g = int(np.ceil(total / grid_cols))
            ncols_g = grid_cols
        else:
            nrows_g, ncols_g = len(row_list), len(metric_pairs)
        fig, axes = _make_grid(nrows_g, ncols_g, panel_size, sharey)
        axes_flat = np.atleast_1d(axes).ravel()
        for col_i, (metric, subtitle) in enumerate(metric_pairs):
            for row_i, row_value in enumerate(row_list):
                idx = row_i * len(metric_pairs) + col_i
                ax = axes_flat[idx] if grid_cols else axes[row_i, col_i]
                matrix = _bar_matrix(
                    df, metric, row_by, row_value, cats, ser, base,
                    category_column, series_column, duplicate_policy,
                )
                _draw_bars(ax, matrix, cats, ser, colors, show_values)
                ax.set_xticks(np.arange(len(cats)))
                ax.set_xticklabels(cats, fontsize=_fs("tick"))
                title_color = (sp_theme.NEUTRAL["pro"]["ink"]
                               if _THEME["name"] == "pro"
                               else row_colors[row_i])
                ax.set_title(f"{row_value} — {subtitle}", pad=8,
                             color=title_color)
                if col_i == 0:
                    ax.set_ylabel(metric.replace("_", " ").title())
                if ylim is not None:
                    ax.set_ylim(*ylim)
                _style_axis(ax)
        if grid_cols:
            for k in range(total, len(axes_flat)):
                axes_flat[k].set_visible(False)
        if len(ser) > 1:
            handles, labels = axes_flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, title=legend_title or series_column,
                       loc="outside upper right")
        return _finish_figure(fig, out_path, dpi, formats)


# ── Scatter plots ────────────────────────────────────────────────────────────
def _draw_fit(ax: plt.Axes, x: np.ndarray, y: np.ndarray, fit_color: str) -> Optional[float]:
    """Draw linear fit line and return r value."""
    try:
        result = linregress(x, y)
    except ValueError as exc:
        logger.warning("No fit line drawn: %s", exc)
        return None
    x_fit = np.linspace(float(np.min(x)), float(np.max(x)), 100)
    ax.plot(x_fit, result.slope * x_fit + result.intercept, color=fit_color, linewidth=1.5, zorder=4)
    return float(result.rvalue)


def plot_scatter(
    x_data: np.ndarray,
    y_data: np.ndarray,
    out_path: Optional[Path] = None,
    *,
    x_label: str = "x",
    y_label: str = "y",
    title: str = "",
    r_value: Optional[float] = None,
    point_color: str = "#1f77b4",
    fit_color: str = REFERENCE_COLOR,
    fit: bool = True,
    identity_line: bool = False,
    point_size: float = 16.0,
    figsize: Tuple[float, float] = (3.5, 3.5),
    annotation_template: str = "$r = {r:+.3f}$",
    theme: str = "default",
    dpi: int = SAVE_DPI,
    formats: Sequence[str] = ("png",),
) -> Optional[plt.Figure]:
    """
    Scatter plot with optional linear fit and correlation annotation.
    
    Parameters
    ----------
    x_data, y_data : array_like
        1-D arrays of equal length.
    out_path : Path, optional
        Save path. If None, returns Figure.
    point_size : float
        Marker size (default: 16.0, reduced from 24.0).
    figsize : tuple
        Figure size in inches (default: (3.5, 3.5), reduced from (5.0, 5.0)).
    fit : bool
        Draw linear regression line.
    identity_line : bool
        Draw y=x reference line.
    
    Returns
    -------
    Figure or None
    """
    x = _finite_1d(x_data, "x_data")
    y = _finite_1d(y_data, "y_data")
    if x.size != y.size:
        raise ValueError("x_data and y_data must have the same length.")
    if x.size < 2:
        raise ValueError("At least 2 points are required.")

    with _themed(theme):
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        ax.scatter(x, y, s=point_size, color=point_color, alpha=0.6,
                   edgecolors="white", linewidths=0.4, zorder=3)
        fitted_r = _draw_fit(ax, x, y, fit_color) if fit else None
        if identity_line:
            edges = [float(min(x.min(), y.min())), float(max(x.max(), y.max()))]
            ax.plot(edges, edges, color="#888888", linestyle="--", linewidth=1.0, zorder=2)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title, pad=8)
        _style_axis(ax, zero_line=False, grid_axis="both")
        shown = r_value if r_value is not None else fitted_r
        if shown is not None and np.isfinite(shown):
            ax.text(0.05, 0.95, annotation_template.format(r=float(shown)), transform=ax.transAxes,
                    fontsize=_fs("base"), fontweight="bold", color=NEUTRAL_INK, va="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="#cccccc", alpha=0.8))
        return _finish_figure(fig, out_path, dpi, formats)


# ── PSD shape panels ─────────────────────────────────────────────────────────
def _robust_log_fit(y: np.ndarray, log_x: np.ndarray, order: int, iters: int, keep_pct: float) -> np.ndarray:
    """Fit polynomial in log-log space with iterative outlier rejection."""
    mask = np.ones_like(y, dtype=bool)
    coeffs = np.zeros(order + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(iters):
            if mask.sum() > order:
                coeffs = np.polyfit(log_x[mask], y[mask], order)
            residuals = y - np.polyval(coeffs, log_x)
            mask = residuals <= np.percentile(residuals, keep_pct)
    return coeffs


def flatten_spectrum_in_band(
    db_spectrum: np.ndarray,
    freqs: np.ndarray,
    lo: float,
    hi: float,
    n_log: int = 64,
    flat_order: int = 2,
    flat_iters: int = 3,
    flat_keep_pct: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flatten spectrum within frequency band using in-band aperiodic fit."""
    db_spectrum = _finite_1d(db_spectrum, "db_spectrum")
    freqs = _finite_1d(freqs, "freqs")
    if db_spectrum.size != freqs.size:
        raise ValueError("db_spectrum and freqs must have the same length.")
    if not 0.0 < lo < hi:
        raise ValueError(f"Need 0 < lo < hi, got [{lo}, {hi}].")
    if flat_order < 0 or flat_iters < 1 or not 0.0 < flat_keep_pct <= 100.0:
        raise ValueError("Invalid flattening parameters.")

    mask = (freqs >= lo) & (freqs <= hi)
    sub_freqs, sub_db = freqs[mask], db_spectrum[mask]
    if sub_freqs.size < flat_order + 2:
        raise ValueError(f"Not enough frequency bins in [{lo}, {hi}].")
    if np.any(sub_freqs <= 0.0):
        raise ValueError("Frequencies must be positive for log-domain fit.")

    n_grid = max(flat_order + 2, min(n_log, int(sub_freqs.size)))
    grid = np.geomspace(sub_freqs[0], sub_freqs[-1], n_grid)
    coeffs = _robust_log_fit(np.interp(grid, sub_freqs, sub_db), np.log10(grid),
                             flat_order, flat_iters, flat_keep_pct)
    return sub_db - np.polyval(coeffs, np.log10(sub_freqs)), sub_freqs


def _key_labels(spectral_data: Mapping[Tuple[object, object, object], Mapping[str, np.ndarray]], position: int) -> List[str]:
    """Extract unique labels from spectral_data keys at given position."""
    seen: List[str] = []
    for key in spectral_data:
        label = str(key[position])
        if label not in seen:
            seen.append(label)
    return seen


def _psd_categories(
    spectral_data: Mapping[Tuple[object, object, object], Mapping[str, np.ndarray]],
    metrics_df: pd.DataFrame,
    categories: Optional[Sequence[object]],
    series: Optional[Sequence[object]],
    rows: Optional[Sequence[object]],
    row_column: str,
    category_column: str,
) -> Tuple[List[str], List[str], List[str]]:
    """Resolve series, categories, and rows for PSD plots."""
    ser = [str(v) for v in series] if series is not None else _key_labels(spectral_data, 1)
    cats = [str(v) for v in categories] if categories is not None else (
        category_labels(metrics_df, category_column, None)
        if category_column in metrics_df.columns else _key_labels(spectral_data, 2))
    row_list = [str(v) for v in rows] if rows is not None else (
        category_labels(metrics_df, row_column, None)
        if row_column in metrics_df.columns else _key_labels(spectral_data, 0))
    if not ser or not cats or not row_list:
        raise ValueError("No series, categories or rows to plot.")
    return ser, cats, row_list


def _panel_window(tag: str, bands: Mapping[str, Optional[Tuple[float, float]]], view_range: Tuple[float, float]) -> Tuple[float, float, str]:
    """Get frequency window and caption for a series tag."""
    band = bands.get(tag)
    lo, hi = view_range if band is None else (band[0], band[1])
    caption = "unfiltered" if band is None else f"{lo:g}\u2013{hi:g} Hz"
    return float(lo), float(hi), caption


def _panel_curves(
    panel: Mapping[str, np.ndarray],
    freqs: np.ndarray,
    lo: float,
    hi: float,
    reference_key: str,
    comparison_key: str,
    flatten: bool,
    center: bool,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Extract and optionally flatten curves for a panel."""
    if reference_key not in panel or comparison_key not in panel:
        logger.warning("Panel is missing '%s' or '%s'.", reference_key, comparison_key)
        return None
    try:
        if flatten:
            ref_y, ref_f = flatten_spectrum_in_band(panel[reference_key], freqs, lo, hi)
            cmp_y, cmp_f = flatten_spectrum_in_band(panel[comparison_key], freqs, lo, hi)
        else:
            mask = (freqs >= lo) & (freqs <= hi)
            if mask.sum() < 2:
                raise ValueError(f"Fewer than 2 bins in [{lo}, {hi}].")
            ref_f = cmp_f = freqs[mask]
            ref_y = _finite_1d(panel[reference_key], reference_key)[mask]
            cmp_y = _finite_1d(panel[comparison_key], comparison_key)[mask]
    except ValueError as exc:
        logger.warning("Skipping panel [%g, %g] Hz: %s", lo, hi, exc)
        return None
    if center:
        ref_y, cmp_y = ref_y - np.mean(ref_y), cmp_y - np.mean(cmp_y)
    return ref_f, ref_y, cmp_f, cmp_y


def _draw_psd_panel(
    ax: plt.Axes,
    curves: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    lo: float,
    hi: float,
    shade_band: Optional[Tuple[float, float]],
    comparison_color: str,
    ticks: Optional[Sequence[float]],
    title: str,
    labels: Tuple[str, str],
    y_label: str,
    show_xlabel: bool,
    show_legend: bool,
) -> None:
    """Draw PSD panel with two curves and optional shading."""
    ref_f, ref_y, cmp_f, cmp_y = curves
    ref_color = sp_theme.signal_color("lfp", _THEME["name"])
    if shade_band is not None and shade_band[1] > lo and shade_band[0] < hi:
        ax.axvspan(max(shade_band[0], lo), min(shade_band[1], hi),
                   color=SHADE_COLOR, alpha=0.10, lw=0, zorder=0)
    ax.plot(ref_f, ref_y, color=ref_color, lw=1.8, label=labels[0], zorder=4)
    ax.plot(cmp_f, cmp_y, color=comparison_color, lw=1.6, label=labels[1], zorder=3, alpha=0.95)
    if ref_f.size == cmp_f.size and np.allclose(ref_f, cmp_f):
        ax.fill_between(ref_f, ref_y, cmp_y, color=comparison_color, alpha=0.14, lw=0, zorder=2)
    ax.set_xlim(lo, hi)
    ax.set_xticks(_freq_ticks(lo, hi, ticks))
    ax.set_title(title, loc="left", fontsize=_fs("panel"), pad=4,
                 color=NEUTRAL_INK)
    if y_label:
        ax.set_ylabel(y_label, fontsize=_fs("panel"))
    if show_xlabel:
        ax.set_xlabel("Frequency (Hz)", fontsize=_fs("panel"))
    if show_legend:
        ax.legend(loc="upper right", fontsize=_fs("legend"))
    _style_axis(ax)


def _panel_metric(
    df: pd.DataFrame,
    metric: Optional[str],
    base: Mapping[str, object],
    row_column: str,
    row_value: str,
    series_column: str,
    series_value: str,
    category_column: str,
    category: str,
    duplicate_policy: str,
) -> Optional[float]:
    """Get metric value for panel title annotation."""
    if metric is None or df.empty or metric not in df.columns:
        return None
    cell = dict(base)
    cell.update({row_column: row_value, series_column: series_value, category_column: category})
    return _pick_value(df, metric, cell, duplicate_policy)


def plot_psd_shapes(
    spectral_data: Mapping[Tuple[object, object, object], Mapping[str, np.ndarray]],
    metrics_df: pd.DataFrame,
    freqs: np.ndarray,
    out_dir: Optional[Path] = None,
    *,
    categories: Optional[Sequence[object]] = None,
    series: Optional[Sequence[object]] = None,
    rows: Optional[Sequence[object]] = None,
    series_bands: Optional[Mapping[str, Optional[Tuple[float, float]]]] = None,
    row_column: str = "Condition",
    category_column: str = "ROI",
    series_column: str = "Filter",
    metric_col: Optional[str] = None,
    metric_prefixes: Sequence[str] = METRIC_PREFIXES,
    selectors: Optional[Mapping[str, object]] = None,
    reference_key: str = "lfp_db_mean",
    comparison_key: str = "src_db_mean",
    curve_labels: Tuple[str, str] = ("Reference", "Comparison"),
    view_range: Tuple[float, float] = (1.0, 40.0),
    shade_band: Optional[Tuple[float, float]] = None,
    center: bool = True,
    flatten: bool = True,
    freq_ticks: Optional[Sequence[float]] = None,
    y_label: str = "Centered flattened (dB)",
    category_cmap: str = CATEGORY_CMAP,
    panel_size: Tuple[float, float] = (3.8, 2.6),
    duplicate_policy: str = "raise",
    theme: str = "default",
    dpi: int = SAVE_DPI,
    formats: Sequence[str] = ("png",),
) -> List[plt.Figure]:
    """
    Faceted PSD shape plots with one figure per row value.
    
    Parameters
    ----------
    spectral_data : mapping
        Keys are (row, series, category) tuples, values are dicts with
        reference_key and comparison_key arrays.
    metrics_df : DataFrame
        Results table for metric annotations.
    freqs : array_like
        Frequency grid.
    out_dir : Path, optional
        Directory to save figures. If None, returns list of Figures.
    panel_size : tuple
        (width, height) per panel in inches (default: (3.8, 2.6), reduced from (4.6, 3.2)).
    
    Returns
    -------
    list of Figure
    """
    freqs = _finite_1d(freqs, "freqs")
    if not spectral_data:
        raise ValueError("spectral_data is empty.")

    names = infer_metric_columns(metrics_df, metric_prefixes)
    metric_name = metric_col if metric_col else (names[0] if names else None)
    if metric_col and metric_col not in metrics_df.columns:
        raise ValueError(f"Metric column '{metric_col}' is missing.")

    lookup = {tuple(str(part) for part in key): val for key, val in spectral_data.items()}
    ser, cats, row_list = _psd_categories(
        spectral_data, metrics_df, categories, series, rows, row_column, category_column
    )
    colors = palette_colors(cats, category_cmap)
    bands, base = series_bands or {}, dict(selectors or {})
    figures: List[plt.Figure] = []

    for row_value in row_list:
        with _themed(theme):
            fig, axes = _make_grid(len(ser), len(cats), panel_size)
            for s_i, tag in enumerate(ser):
                lo, hi, caption = _panel_window(tag, bands, view_range)
                for c_i, cat in enumerate(cats):
                    ax = axes[s_i, c_i]
                    panel = lookup.get((row_value, tag, cat)) or {}
                    curves = _panel_curves(panel, freqs, lo, hi, reference_key,
                                           comparison_key, flatten, center)
                    if curves is None:
                        ax.set_visible(False)
                        continue
                    r_val = _panel_metric(metrics_df, metric_name, base, row_column, row_value,
                                          series_column, tag, category_column, cat, duplicate_policy)
                    r_txt = "n/a" if r_val is None else f"{r_val:+.3f}"
                    _draw_psd_panel(ax, curves, lo, hi, shade_band, colors[c_i], freq_ticks,
                                    f"{tag} ({caption})  \u00b7  r={r_txt}", curve_labels,
                                    y_label if c_i == 0 else "",
                                    s_i == len(ser) - 1, s_i == 0 and c_i == 0)
            if out_dir is None:
                figures.append(fig)
            else:
                stem = metric_name or METRIC_STEM_FALLBACK
                _finish_figure(fig, out_dir / f"psd_shapes_{stem}_{row_value}.png", dpi, formats)
    return figures


# ── Heatmaps ─────────────────────────────────────────────────────────────────
def plot_metric_heatmap(
    df: pd.DataFrame,
    metric_col: str,
    row_column: str,
    col_column: str,
    out_path: Optional[Path] = None,
    *,
    title: str = "",
    cmap: Optional[str] = None,
    vmin: float = -0.5,
    vmax: float = 1.0,
    show_values: bool = True,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    row_order: Optional[Sequence[object]] = None,
    col_order: Optional[Sequence[object]] = None,
    auto_range: bool = False,
    cell_separators: bool = False,
    theme: str = "default",
    figsize: Tuple[float, float] = (8.0, 4.0),
    dpi: int = SAVE_DPI,
    formats: Sequence[str] = ("png",),
) -> Optional[plt.Figure]:
    """
    Heatmap of metric values with rows and columns from DataFrame.
    
    Parameters
    ----------
    df : DataFrame
        Results table.
    metric_col : str
        Column to display as heatmap values.
    row_column : str
        Column for heatmap rows (y-axis).
    col_column : str
        Column for heatmap columns (x-axis).
    out_path : Path, optional
        Save path. If None, returns Figure.
    cmap : str
        Colormap name (default: "RdYlGn").
    vmin, vmax : float
        Color scale limits.
    show_values : bool
        Annotate cells with values.
    
    Returns
    -------
    Figure or None
    """
    if metric_col not in df.columns:
        raise ValueError(f"Metric column '{metric_col}' is missing.")
    if row_column not in df.columns:
        raise ValueError(f"Row column '{row_column}' is missing.")
    if col_column not in df.columns:
        raise ValueError(f"Column column '{col_column}' is missing.")

    pivot = df.pivot(index=row_column, columns=col_column, values=metric_col)
    if row_order is not None:
        pivot = pivot.reindex(index=[r for r in row_order if r in pivot.index])
    if col_order is not None:
        pivot = pivot.reindex(columns=[c for c in col_order if c in pivot.columns])
    rows = pivot.index.tolist()
    cols = pivot.columns.tolist()

    with _themed(theme):
        if cmap is None:
            cmap = sp_theme.diverging_cmap(_THEME["name"])
        lo_v, hi_v = vmin, vmax
        if auto_range:
            vals = pivot.to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            if finite.size:
                m = float(np.max(np.abs(finite)))
                lo_v, hi_v = -m, m
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        im = ax.imshow(pivot.values, cmap=cmap, aspect="auto",
                       vmin=lo_v, vmax=hi_v)
        ax.set_xticks(np.arange(len(cols)))
        ax.set_xticklabels(cols, rotation=45, ha="right",
                           fontsize=_fs("tick"))
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels(rows, fontsize=_fs("tick"))
        ax.set_xlabel(x_label if x_label is not None else col_column)
        ax.set_ylabel(y_label if y_label is not None else row_column)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        if title:
            ax.set_title(title, pad=10)

        if show_values:
            cmap_obj = plt.get_cmap(cmap)
            norm = im.norm
            for i in range(len(rows)):
                for j in range(len(cols)):
                    val = pivot.values[i, j]
                    if np.isfinite(val):
                        rgba = cmap_obj(norm(val))
                        lum = (0.299 * rgba[0] + 0.587 * rgba[1]
                               + 0.114 * rgba[2])
                        color = "white" if lum < 0.45 else "black"
                        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                                color=color, fontsize=_fs("small"))

        if cell_separators:
            ax.set_xticks(np.arange(-0.5, len(cols) + 0.5), minor=True)
            ax.set_yticks(np.arange(-0.5, len(rows) + 0.5), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.6)
            ax.tick_params(which="minor", length=0)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=_fs("tick"))
        return _finish_figure(fig, out_path, dpi, formats)


# ── Line trends ──────────────────────────────────────────────────────────────
def plot_metric_trends(
    df: pd.DataFrame,
    metric_cols: Sequence[str],
    x_column: str,
    category_column: str,
    out_path: Optional[Path] = None,
    *,
    row_column: Optional[str] = None,
    title: str = "",
    y_label: str = "",
    y_limits: Optional[Tuple[float, float]] = None,
    figsize: Tuple[float, float] = (6.0, 4.0),
    theme: str = "default",
    dpi: int = SAVE_DPI,
    formats: Sequence[str] = ("png",),
) -> Optional[plt.Figure]:
    """
    Line plot showing metric trends across x_column values, grouped by category.
    
    Parameters
    ----------
    df : DataFrame
        Results table.
    metric_cols : sequence of str
        Columns to plot as lines.
    x_column : str
        Column for x-axis values.
    category_column : str
        Column for grouping lines (different colors).
    row_column : str, optional
        Column for subplot rows.
    y_limits : tuple, optional
        (ymin, ymax) for y-axis.
    
    Returns
    -------
    Figure or None
    """
    for col in metric_cols + [x_column, category_column]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' is missing.")

    categories = sorted(df[category_column].unique())
    colors = palette_colors(categories)
    x_values = sorted(df[x_column].unique())

    if row_column:
        if row_column not in df.columns:
            raise ValueError(f"Row column '{row_column}' is missing.")
        row_values = sorted(df[row_column].unique())
        nrows, ncols = len(row_values), 1
    else:
        row_values = [None]
        nrows, ncols = 1, 1

    with _themed(theme):
        fig, axes = _make_grid(nrows, ncols, (figsize[0], figsize[1] / nrows))
        for row_i, row_val in enumerate(row_values):
            ax = axes[row_i, 0]
            subset = df if row_val is None else df[df[row_column] == row_val]

            for cat_i, cat in enumerate(categories):
                cat_data = subset[subset[category_column] == cat]
                for metric in metric_cols:
                    means = []
                    for x_val in x_values:
                        x_subset = cat_data[cat_data[x_column] == x_val]
                        if not x_subset.empty:
                            means.append(x_subset[metric].mean())
                        else:
                            means.append(np.nan)
                    linestyle = "-" if metric == metric_cols[0] else "--"
                    ax.plot(x_values, means, color=colors[cat_i], linewidth=1.5,
                            linestyle=linestyle, marker="o", markersize=4, label=f"{cat} ({metric})")

            ax.set_xticks(x_values)
            ax.set_xlabel(x_column)
            if y_label:
                ax.set_ylabel(y_label)
            if row_val is not None:
                ax.set_title(f"{row_column}: {row_val}", pad=8)
            elif title:
                ax.set_title(title, pad=8)
            if y_limits:
                ax.set_ylim(*y_limits)
            _style_axis(ax, zero_line=True)
            if row_i == 0:
                ax.legend(loc="best", fontsize=_fs("legend"))

        return _finish_figure(fig, out_path, dpi, formats)


# ── Comparison plots ─────────────────────────────────────────────────────────
def plot_spectrum_comparison(
    freqs: np.ndarray,
    spectra: Mapping[str, np.ndarray],
    out_path: Optional[Path] = None,
    *,
    title: str = "",
    y_label: str = "Power (dB)",
    x_limits: Optional[Tuple[float, float]] = None,
    shade_bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    figsize: Tuple[float, float] = (5.0, 3.5),
    theme: str = "default",
    dpi: int = SAVE_DPI,
    formats: Sequence[str] = ("png",),
) -> Optional[plt.Figure]:
    """
    Plot multiple spectra on same axes for comparison.
    
    Parameters
    ----------
    freqs : array_like
        Frequency grid.
    spectra : mapping
        Label -> 1-D spectrum array.
    out_path : Path, optional
        Save path. If None, returns Figure.
    shade_bands : mapping, optional
        Band name -> (lo, hi) for shaded regions.
    
    Returns
    -------
    Figure or None
    """
    freqs = _finite_1d(freqs, "freqs")
    labels = list(spectra.keys())
    if not labels:
        raise ValueError("spectra is empty.")
    colors = palette_colors(labels)

    with _themed(theme):
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

        if shade_bands:
            band_colors = palette_colors(list(shade_bands.keys()), cmap="Pastel1")
            for (band_name, (lo, hi)), color in zip(shade_bands.items(), band_colors):
                ax.axvspan(lo, hi, alpha=0.15, color=color, label=f"{band_name} band")

        for label, color in zip(labels, colors):
            spec = _finite_1d(spectra[label], label)
            if spec.size != freqs.size:
                raise ValueError(f"Spectrum '{label}' has {spec.size} bins, freqs has {freqs.size}.")
            ax.plot(freqs, spec, color=color, linewidth=1.8, label=label, zorder=3)

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(y_label)
        if title:
            ax.set_title(title, pad=8)
        if x_limits:
            ax.set_xlim(*x_limits)
        _style_axis(ax, zero_line=False)
        ax.legend(loc="best")
        return _finish_figure(fig, out_path, dpi, formats)



