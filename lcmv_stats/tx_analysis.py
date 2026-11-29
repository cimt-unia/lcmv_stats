# tx_analysis.py

"""Tensor-side analysis: open source tensors, correlate spectra per band, report.

Companion to tx_eeg.py (sensor-space toxic-epoch features) and sp_*
(source-space spectral fidelity). This module handles the .npz tensors
produced AFTER source estimation:

    3D: (n_rois, n_epochs, n_times)     — single subject
    4D: (n_subjects, n_rois, n_epochs, n_times)

The analysis band is selectable — nothing is hard-coded to theta.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .tx_eeg import (
        FULL_FIT_FREQ_MIN_HZ,
        flatten_spectra,
        require_finite,
        safe_pearsonr,
    )
except ImportError:  # flat sys.path usage (module dir on sys.path)
    from tx_eeg import (
        FULL_FIT_FREQ_MIN_HZ,
        flatten_spectra,
        require_finite,
        safe_pearsonr,
    )

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Plotting theme (study-specific labels; applied on import like before)
# ---------------------------------------------------------------------------
FILTER_COLORS: dict[str, str] = {
    "Broadband": "#3B3B3B", "1-40Hz": "#4C72B0", "1-20Hz": "#55A868",
    "1-15Hz": "#DD8452", "1-8Hz": "#C44E52",
}
COND_COLORS: dict[str, str] = {
    "Gain": "#4C72B0", "Loss": "#C44E52",
    "gain": "#4C72B0", "loss": "#C44E52",
}
ROI_COLORS: dict[str, str] = {
    "R1": "#4C72B0", "R2": "#55A868", "L1": "#DD8452", "L2": "#C44E52",
}
METRIC_COLORS: dict[str, str] = {"R_mean": "#1F4E79", "R_epoch": "#D9822B"}
METRIC_LABELS: dict[str, str] = {
    "R_mean":  "R_mean (average band curve)",
    "R_epoch": "R_epoch (per-trial band curve)",
}
SHADE_BAND: tuple[float, float] = (4.0, 8.0)   # theta, for plot shading
FREQ_VIEW_TICKS_FULL: list[float] = [1, 4, 8, 13, 20, 30, 40]
ANATOMICAL_LABELS: dict[str, str] = {
    "R1": "R1: NAc (Shell)", "R2": "R2: OFC Area 47",
    "L1": "L1: Putamen (DA)", "L2": "L2: GP (Ant)",
}

for _font_path in (
    "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
):
    try:
        fm.fontManager.addfont(_font_path)
    except Exception:  # noqa: BLE001
        pass

plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Tensor I/O
# ---------------------------------------------------------------------------
def load_tensor(path: Path | str, roi: str) -> tuple[np.ndarray, float]:
    """Load a single ROI from a tensor .npz -> (n_epochs, n_times), sfreq."""
    tensor_path = Path(path)
    if not tensor_path.exists():
        raise FileNotFoundError(f"Tensor file not found: {tensor_path}")

    with np.load(tensor_path, allow_pickle=False) as npz:
        required = {"data", "sfreq", "roi_names"}
        if missing := required - set(npz.files):
            raise ValueError(f"{tensor_path.name} missing keys: {sorted(missing)}")

        data = np.asarray(npz["data"], dtype=float)
        sfreq = float(npz["sfreq"])
        roi_names = [str(r) for r in npz["roi_names"]]

    if data.ndim == 4:
        data = data[0]
    if data.ndim != 3:
        raise ValueError(f"{tensor_path.name}: expected 3D data, got {data.shape}")
    if roi not in roi_names:
        raise ValueError(
            f"ROI '{roi}' not in {tensor_path.name}. Available: {roi_names}"
        )

    epochs = data[roi_names.index(roi)]
    if not np.isfinite(epochs).all():
        logger.warning(
            "%s ROI '%s' contains NaN/Inf. NaNs will propagate.",
            tensor_path.name, roi,
        )

    logger.info(
        "Loaded %s ROI=%s shape=%s sfreq=%.1f",
        tensor_path.name, roi, epochs.shape, sfreq,
    )
    return epochs, sfreq

def load_tensor_batch(path: Path | str) -> tuple[np.ndarray, float, list[str]]:
    """Load all ROIs from a tensor .npz -> (n_rois, n_epochs, n_times)."""
    tensor_path = Path(path)
    if not tensor_path.exists():
        raise FileNotFoundError(f"Tensor file not found: {tensor_path}")

    with np.load(tensor_path, allow_pickle=False) as npz:
        required = {"data", "sfreq", "roi_names"}
        if missing := required - set(npz.files):
            raise ValueError(f"{tensor_path.name} missing keys: {sorted(missing)}")

        data = np.asarray(npz["data"], dtype=float)
        sfreq = float(npz["sfreq"])
        roi_names = [str(r) for r in npz["roi_names"]]

    if data.ndim == 4:
        data = data[0]
    if data.ndim != 3:
        raise ValueError(f"{tensor_path.name}: expected 3D data, got {data.shape}")

    require_finite(data, f"{tensor_path.name} batch data")

    logger.info(
        "Loaded batch %s shape=%s sfreq=%.1f rois=%s",
        tensor_path.name, data.shape, sfreq, roi_names,
    )
    return data, sfreq, roi_names


# ---------------------------------------------------------------------------
# Band-Selectable Spectrum Correlation
# ---------------------------------------------------------------------------
def band_correlation(
    lfp_flat: np.ndarray, src_flat: np.ndarray, freqs: np.ndarray,
    band: tuple[float, float],
) -> dict[str, float]:
    """
    Correlate flattened LFP vs source spectra within an arbitrary band.

    Args:
        lfp_flat, src_flat: (n_epochs, n_freqs) flattened dB spectra.
        freqs: (n_freqs,) frequency grid.
        band: (lo, hi) Hz — selectable, not restricted to theta.

    Returns:
        {"r_mean": r of epoch-averaged curves in band,
         "r_epoch": mean per-epoch r in band}
    """
    if lfp_flat.shape != src_flat.shape or lfp_flat.ndim != 2:
        raise ValueError("Inputs must be matching 2D arrays (n_epochs, n_freqs).")

    band_mask = (freqs >= band[0]) & (freqs <= band[1])
    if band_mask.sum() < 5:
        raise ValueError(f"band {band} has < 5 frequency points.")

    lfp_mean = np.nanmean(lfp_flat[:, band_mask], axis=0)
    src_mean = np.nanmean(src_flat[:, band_mask], axis=0)
    r_mean = safe_pearsonr(lfp_mean, src_mean)

    corrs = np.array([
        safe_pearsonr(lfp_flat[i, band_mask], src_flat[i, band_mask])
        for i in range(lfp_flat.shape[0])
    ])
    r_epoch = float(np.nanmean(corrs)) if np.isfinite(corrs).any() else float("nan")
    return {"r_mean": r_mean, "r_epoch": r_epoch}

def theta_correlation(
    lfp_flat: np.ndarray, src_flat: np.ndarray, freqs: np.ndarray,
    theta_band: tuple[float, float] = (4.0, 8.0),
) -> dict[str, float]:
    """Backward-compatible wrapper: band_correlation restricted to theta."""
    return band_correlation(lfp_flat, src_flat, freqs, theta_band)


# ---------------------------------------------------------------------------
# Plotting Utilities
# ---------------------------------------------------------------------------
def _style_axis(ax: plt.Axes, *, zero_line: bool = True, grid_axis: str = "y") -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#666666")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(colors="#333333", labelsize=9)
    ax.grid(True, axis=grid_axis, color="#D0D0D0", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    if zero_line:
        ax.axhline(0, color="#333333", linewidth=0.9, alpha=0.9)

def _ticks_for_view(tag: str, filter_bands: dict, broadband_max: float) -> list[float]:
    band = filter_bands[tag]
    hi = broadband_max if band is None else float(band[1])
    ticks = [t for t in FREQ_VIEW_TICKS_FULL if FULL_FIT_FREQ_MIN_HZ <= t <= hi]
    if hi not in ticks:
        ticks.append(hi)
    return sorted(set(ticks))

def _update_plot_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 120,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold",
        "axes.labelsize": 10, "legend.frameon": False,
    })

# ---------------------------------------------------------------------------
# Result Plots (metrics table driven)
# ---------------------------------------------------------------------------
def _plot_bar_subplot(
    ax: plt.Axes, df: pd.DataFrame, cond: str, metric: str, title: str,
    rois: list[str], display_cols: list[str], width: float,
    bar_colors: list[str], n_filters: int, col_i: int, row_i: int,
) -> None:
    sub = df[df["Condition"] == cond]
    x = np.arange(len(rois))
    for j, filt in enumerate(display_cols):
        vals = [
            sub[(sub["Filter"] == filt) & (sub["ROI"] == roi)][metric].iloc[0]
            if not sub[(sub["Filter"] == filt) & (sub["ROI"] == roi)].empty
            else np.nan
            for roi in rois
        ]
        offset = (j - (n_filters - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=filt,
               color=bar_colors[j], edgecolor="white", linewidth=0.7, zorder=3)
        for xi, vi in zip(x + offset, vals):
            if np.isfinite(vi):
                ax.text(xi, vi + (0.02 if vi >= 0 else -0.02), f"{vi:.2f}",
                        ha="center", va=("bottom" if vi >= 0 else "top"),
                        fontsize=6.5, color="#333333", zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(rois, fontsize=10)
    ax.set_title(f"{cond} — {title}", pad=10)
    if col_i == 0:
        ax.set_ylabel(metric.replace("_", " ").title())
    _style_axis(ax)
    ax.title.set_color(COND_COLORS.get(cond, "#333333"))
    if row_i == 0 and col_i == 1:
        ax.legend(title="Filter band", title_fontsize=9,
                  bbox_to_anchor=(1.02, 1.0), loc="upper left",
                  fontsize=8.5, handlelength=1.2, handletextpad=0.6)

def plot_grouped_bars(res_df: pd.DataFrame, display_cols: list[str], rois: list[str]) -> None:
    """Grouped bars: R_mean / R_epoch × Gain/Loss × ROI × filter band."""
    _update_plot_style()
    metrics = [
        ("R_mean", "Average band curve — Pearson r"),
        ("R_epoch", "Per-trial band curve — mean Pearson r"),
    ]
    n_filters = len(display_cols)
    width = 0.78 / n_filters
    bar_colors = [FILTER_COLORS.get(f, "#888888") for f in display_cols]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), sharey=True, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.12, hspace=0.22, wspace=0.04)

    for col_i, (metric, title) in enumerate(metrics):
        for row_i, cond in enumerate(["Gain", "Loss"]):
            _plot_bar_subplot(
                axes[row_i, col_i], res_df, cond, metric, title,
                rois, display_cols, width, bar_colors, n_filters, col_i, row_i,
            )
    plt.show()
    plt.close(fig)

def _plot_line_subplot(
    ax: plt.Axes, df: pd.DataFrame, cond: str, roi: str,
    display_cols: list[str], x_idx: np.ndarray, r_i: int, c_i: int,
) -> None:
    sub = df[(df["Condition"] == cond) & (df["ROI"] == roi)]
    r_mean_vals = np.array([
        sub[sub["Filter"] == filt]["R_mean"].iloc[0]
        if not sub[sub["Filter"] == filt].empty else np.nan
        for filt in display_cols
    ], dtype=float)
    r_epoch_vals = np.array([
        sub[sub["Filter"] == filt]["R_epoch"].iloc[0]
        if not sub[sub["Filter"] == filt].empty else np.nan
        for filt in display_cols
    ], dtype=float)

    finite = np.isfinite(r_mean_vals) & np.isfinite(r_epoch_vals)
    if finite.any():
        ax.fill_between(x_idx[finite], r_mean_vals[finite], r_epoch_vals[finite],
                        color="#9AA6B2", alpha=0.18, zorder=1, linewidth=0)

    ax.plot(x_idx, r_mean_vals, color=METRIC_COLORS["R_mean"], linewidth=2.0,
            marker="o", markersize=7, markeredgecolor="white",
            markeredgewidth=0.9, zorder=3, label=METRIC_LABELS["R_mean"])
    ax.plot(x_idx, r_epoch_vals, color=METRIC_COLORS["R_epoch"], linewidth=2.0,
            marker="D", markersize=6.5, markeredgecolor="white",
            markeredgewidth=0.9, zorder=3, label=METRIC_LABELS["R_epoch"])

    ax.set_xticks(x_idx)
    ax.set_xticklabels(display_cols, rotation=25, ha="right", fontsize=9)
    ax.set_title(f"{roi}  ·  {cond}",
                 color=COND_COLORS.get(cond, "#333333"), pad=14)
    if c_i == 0:
        ax.set_ylabel("Pearson r (band)")
    _style_axis(ax)
    ax.set_ylim(-0.15, 1.05)
    if r_i == 0 and c_i == 0:
        ax.legend(loc="lower left", fontsize=8.5, handlelength=1.6,
                  handletextpad=0.6)

def plot_roi_lines(res_df: pd.DataFrame, display_cols: list[str], rois: list[str]) -> None:
    """R_mean / R_epoch across filter bands per ROI × condition."""
    _update_plot_style()
    x_idx = np.arange(len(display_cols))
    fig, axes = plt.subplots(len(rois), 2, figsize=(12, 3.4 * len(rois)),
                             sharex=True, sharey=True, constrained_layout=True)
    axes = np.asarray(axes).reshape(len(rois), 2)
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.18, hspace=0.10, wspace=0.04)

    for r_i, roi in enumerate(rois):
        for c_i, cond in enumerate(["Gain", "Loss"]):
            _plot_line_subplot(
                axes[r_i, c_i], res_df, cond, roi, display_cols, x_idx, r_i, c_i,
            )

    plt.show()
    plt.close(fig)

# ---------------------------------------------------------------------------
# Spectrum Grid (LFP vs source, flattened, per band × ROI × condition)
# ---------------------------------------------------------------------------
def _plot_grid_subplot(
    ax: plt.Axes, cond: str, tag: str, roi: str, all_data: dict,
    res_df: pd.DataFrame, metric_col: str, display_tags: dict,
    filter_bands: dict, broadband_max: float, common_freqs: np.ndarray,
    filter_tags: list[str], rois: list[str], b_i: int, c_i: int,
) -> None:
    display = display_tags[tag]
    hi = broadband_max if filter_bands[tag] is None else float(filter_bands[tag][1])
    band_txt = "unfiltered" if filter_bands[tag] is None else \
        f"{filter_bands[tag][0]:g}–{hi:g} Hz"

    r_row = res_df[(res_df["Condition"] == cond.capitalize()) &
                   (res_df["Filter"] == display) & (res_df["ROI"] == roi)]
    r_val = r_row[metric_col].iloc[0] if not r_row.empty else np.nan

    key = (cond, tag, roi)
    if key not in all_data:
        ax.set_visible(False)
        return

    d = all_data[key]
    lfp_flat_band = flatten_spectra(
        d["lfp_db_mean"], common_freqs, (FULL_FIT_FREQ_MIN_HZ, hi)
    )
    src_flat_band = flatten_spectra(
        d["src_db_mean"], common_freqs, (FULL_FIT_FREQ_MIN_HZ, hi)
    )

    f_mask = (common_freqs >= FULL_FIT_FREQ_MIN_HZ) & (common_freqs <= hi)
    freqs = common_freqs[f_mask]
    lfp = lfp_flat_band[f_mask] - np.nanmean(lfp_flat_band[f_mask])
    src = src_flat_band[f_mask] - np.nanmean(src_flat_band[f_mask])

    if hi > SHADE_BAND[0]:
        ax.axvspan(SHADE_BAND[0], min(SHADE_BAND[1], hi),
                   color="#E6A800", alpha=0.10, lw=0, zorder=0)

    ax.plot(freqs, lfp, color="#D62728", lw=2.2, label="LFP", zorder=4)
    ax.plot(freqs, src, color=ROI_COLORS.get(roi, "#333333"), lw=2.0,
            label="Source", zorder=3, alpha=0.95)
    ax.fill_between(freqs, lfp, src, color=ROI_COLORS.get(roi, "#333333"),
                    alpha=0.14, lw=0, zorder=2)

    ax.set_xlim(FULL_FIT_FREQ_MIN_HZ, hi)
    ticks = _ticks_for_view(tag, filter_bands, broadband_max)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    _style_axis(ax)

    r_str = f"r={r_val:+.3f}" if np.isfinite(r_val) else "r=NaN"
    ax.set_title(f"{display} ({band_txt})  ·  {r_str}",
                 color=COND_COLORS.get(cond.capitalize(), "#333333"),
                 loc="left", fontsize=8, pad=6)

    if c_i == 0:
        ax.set_ylabel("Centered flattened (dB)", fontsize=8)
    if b_i == len(filter_tags) - 1:
        ax.set_xlabel("Frequency (Hz)", fontsize=8)
    if b_i == 0:
        ax.annotate(
            f"{roi}: {ANATOMICAL_LABELS.get(roi, '')}",
            xy=(0.5, 1.18), xycoords="axes fraction", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold",
            color=ROI_COLORS.get(roi, "#333"), annotation_clip=False,
        )
    if b_i == 0 and c_i == 0:
        ax.legend(loc="upper right", fontsize=7)

def plot_all_bands_grid(
    all_data: dict[tuple[str, str, str], dict], res_df: pd.DataFrame,
    metric_col: str, metric_name: str, filter_tags: list[str],
    display_tags: dict, filter_bands: dict, rois: list[str],
    common_freqs: np.ndarray, broadband_max: float,
) -> None:
    """Grid of flattened LFP-vs-source spectra: bands × ROIs × conditions."""
    n_bands = len(filter_tags)
    if n_bands == 0 or len(rois) == 0:
        return

    _update_plot_style()
    for cond in ["gain", "loss"]:
        fig, axes = plt.subplots(
            n_bands, len(rois),
            figsize=(4.6 * len(rois), 3.2 * n_bands), constrained_layout=True,
        )
        axes = np.asarray(axes).reshape(n_bands, len(rois))
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.28, hspace=0.14, wspace=0.06)

        for b_i, tag in enumerate(filter_tags):
            for c_i, roi in enumerate(rois):
                _plot_grid_subplot(
                    axes[b_i, c_i], cond, tag, roi, all_data, res_df,
                    metric_col, display_tags, filter_bands, broadband_max,
                    common_freqs, filter_tags, rois, b_i, c_i,
                )
        plt.show()
        plt.close(fig)

# ---------------------------------------------------------------------------
# Rejection Impact (before vs after toxic-epoch rejection)
# ---------------------------------------------------------------------------
def _add_bar_label(
    ax: plt.Axes, x_pos: float, height: float,
    color: str = "#555555", bold: bool = False,
) -> None:
    if not np.isfinite(height):
        return
    va = "bottom" if height >= 0 else "top"
    offset = 0.02 if height >= 0 else -0.04
    weight = "bold" if bold else "normal"
    ax.text(x_pos, height + offset, f"{height:.2f}",
            ha="center", va=va, fontsize=8, color=color, fontweight=weight)

def _plot_rejection_subplot(
    ax: plt.Axes, stats_df: pd.DataFrame, cond: str,
    before_col: str, after_col: str, title: str,
    is_first_metric: bool, is_last_col: bool,
) -> None:
    sub = stats_df[stats_df["Condition"] == cond]
    rois = sub["ROI"].tolist()
    x = np.arange(len(rois))
    width = 0.35

    before_vals = sub[before_col].to_numpy()
    after_vals = sub[after_col].to_numpy()

    ax.bar(x - width / 2, before_vals, width, label="Before Rejection",
           color="#A0A0A0", edgecolor="white", linewidth=0.8, zorder=3)
    ax.bar(x + width / 2, after_vals, width, label="After Rejection",
           color="#2CA02C", edgecolor="white", linewidth=0.8, zorder=3)

    for i, (b_val, a_val) in enumerate(zip(before_vals, after_vals)):
        _add_bar_label(ax, x[i] - width / 2, b_val, color="#555555")
        _add_bar_label(ax, x[i] + width / 2, a_val, color="#1E701E", bold=True)

    ax.set_xticks(x)
    ax.set_xticklabels(rois, fontsize=10)
    ax.set_title(f"{cond} — {title}",
                 color=COND_COLORS.get(cond, "#333333"), pad=10, fontweight="bold")
    ax.set_ylabel("Pearson r")
    ax.set_ylim(-0.2, 1.1)
    ax.axhline(0, color="#333333", linewidth=0.8, alpha=0.5, zorder=0)
    _style_axis(ax)

    if is_first_metric and is_last_col:
        ax.legend(loc="upper right", fontsize=9, frameon=True)

def plot_rejection_impact(
    stats_df: pd.DataFrame,
    out_path: Path | str | None = None,
) -> None:
    """Before vs after toxic-epoch rejection: R_spec and R_epoch per ROI."""
    metrics = [
        ("R_spec_before", "R_spec_after", "Spectral Curve Correlation (R_spec)"),
        ("R_epoch_before", "R_epoch_after", "Per-Epoch Correlation (R_epoch)"),
    ]
    conditions = ["Gain", "Loss"]
    _update_plot_style()

    fig, axes = plt.subplots(
        len(metrics), len(conditions), figsize=(12, 8), constrained_layout=True
    )

    for m_i, (before_col, after_col, title) in enumerate(metrics):
        for c_i, cond in enumerate(conditions):
            _plot_rejection_subplot(
                axes[m_i, c_i], stats_df, cond, before_col, after_col, title,
                is_first_metric=(m_i == 0), is_last_col=(c_i == 1),
            )

    if out_path is not None:
        fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
        logger.info("saved rejection impact plot to %s", out_path)

    plt.show()
    plt.close(fig)
