# lcmv_stats/cimt_viz.py

"""
Plotting for CIMT-atlas source-space tensor analysis.

Imports cimt_foundation primitives only. All functions produce figures
via matplotlib (plt.show() or save_path where supported).

Tensor layout (epoched, shared with sp_*):
    4D: (n_subjects, n_rois, n_epochs, n_times)
    3D: (n_rois, n_epochs, n_times)          — single subject

Contents:
  - plot_connectivity_matrix / validate helpers
  - plot_psd_rois / plot_psd_comparison / plot_spectrogram
  - plot_feature_distribution
  - plot_top_edges                      (WPLI group stats)
  - plot_and_test_group_spectrograms    (TFA + cluster permutation test)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter

try:
    from .cimt_foundation import (
        get_cimt_labels,
        get_roi_positions,
        positions_to_names,
        select_roi_positions,
    )
except ImportError:  # flat sys.path usage (module dir on sys.path)
    from cimt_foundation import (
        get_cimt_labels,
        get_roi_positions,
        positions_to_names,
        select_roi_positions,
    )

logger = logging.getLogger(__name__)

COLOR_INPHASE = '#2E8B57'
COLOR_OUTPHASE = '#DC143C'


# =============================================================================
# CONNECTIVITY MATRIX
# =============================================================================

def plot_connectivity_matrix(
    matrix: np.ndarray,
    roi_names: Optional[Sequence[str]] = None,
    band: str = "low_beta",
    condition: str = "A",
    title: str = "",
):
    """
    Heatmap of a symmetric connectivity matrix.

    Args:
        matrix: (n_rois, n_rois) connectivity matrix.
        roi_names: Axis labels (positions order). Generic indices if None.
        band, condition, title: Title components.
    """
    n_rois = matrix.shape[0]
    if roi_names is None:
        roi_names = [f"ROI_{i}" for i in range(n_rois)]

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(matrix, cmap='viridis', aspect='auto')

    ax.set_xticks(range(n_rois))
    ax.set_yticks(range(n_rois))
    ax.set_xticklabels(roi_names, rotation=90, fontsize=7)
    ax.set_yticklabels(roi_names, fontsize=7)

    prefix = f"{title} - " if title else ""
    ax.set_title(f"{prefix}{condition.title()} ({band.replace('_', ' ').title()})")
    plt.colorbar(im, ax=ax, label="WPLI Value")
    plt.tight_layout()
    plt.show()


# =============================================================================
# ROI PSD COMPARISON
# =============================================================================

def plot_psd_rois(
    epochs_a: np.ndarray,
    epochs_b: np.ndarray,
    sfreq: float,
    roi_names: Optional[Sequence[str]] = None,
    tensor_roi_names: Optional[Sequence[str]] = None,
    roi_positions: Optional[np.ndarray] = None,
    functional_systems: Optional[Sequence[str]] = None,
    sub_systems: Optional[Sequence[str]] = None,
    hemisphere: Optional[str] = None,
    freq_max: float = 100.0,
    title: str = "Grand-Average PSD",
    ymin: float = -5.5,
):
    """
    PSD for selected ROIs, Condition A vs B. Single subject.

    Args:
        epochs_a/b: (n_rois, n_epochs, n_times) — one subject each.
        sfreq: Sampling frequency in Hz.
        roi_names: Explicit CIMT ROI names (needs tensor_roi_names).
        tensor_roi_names: roi_names of the tensor.
        roi_positions: Pre-resolved positions (overrides other selectors).
        functional_systems / sub_systems / hemisphere: Atlas filters.
        freq_max: Max frequency displayed.
        title: Figure title.
        ymin: Min y-axis (log10 power).
    """
    if roi_positions is not None:
        positions = np.asarray(roi_positions, dtype=np.int64)
        display_names = (
            positions_to_names(tensor_roi_names, positions)
            if tensor_roi_names is not None
            else [f"ROI_{p}" for p in positions]
        )
    elif roi_names is not None:
        if tensor_roi_names is None:
            raise ValueError(
                "tensor_roi_names is required to resolve roi_names."
            )
        positions = get_roi_positions(tensor_roi_names, roi_names)
        display_names = [str(n) for n in roi_names][: len(positions)]
    elif tensor_roi_names is not None:
        positions = select_roi_positions(
            tensor_roi_names,
            functional_systems=functional_systems,
            sub_systems=sub_systems,
            hemisphere=hemisphere,
        )
        display_names = positions_to_names(tensor_roi_names, positions)
    else:
        raise ValueError(
            "Provide roi_positions, roi_names + tensor_roi_names, "
            "or tensor_roi_names for atlas-based selection."
        )

    if positions.size == 0:
        logger.warning("ROI selection returned 0 ROIs.")
        return

    # (n_rois, n_epochs, n_times) -> (n_epochs, n_rois, n_times)
    epochs_a_em = np.transpose(epochs_a, (1, 0, 2))
    epochs_b_em = np.transpose(epochs_b, (1, 0, 2))

    atlas_df = get_cimt_labels()
    name_to_full = dict(zip(atlas_df['roi_name'], atlas_df['region_full_name']))

    def compute_psd_vectorized(epochs, roi_indices):
        if epochs is None or epochs.size == 0:
            return None, None
        n_epochs, _, n_times = epochs.shape
        nperseg = max(8, min(500, n_times // 2))

        selected = epochs[:, roi_indices, :]           # (E, R_sel, T)
        flat = selected.reshape(-1, n_times)

        freqs, psd_flat = signal.welch(
            flat, fs=sfreq, nperseg=nperseg, window='hann'
        )
        psd_per_roi = psd_flat.reshape(n_epochs, len(roi_indices), -1).mean(axis=0)
        return freqs, np.log10(psd_per_roi + 1e-15)

    freqs, psd_a = compute_psd_vectorized(epochs_a_em, positions)
    _, psd_b = compute_psd_vectorized(epochs_b_em, positions)

    if psd_a is None and psd_b is None:
        logger.warning("No valid epochs provided for PSD calculation.")
        return

    all_vals = []
    if psd_a is not None:
        all_vals.extend(psd_a.flatten())
    if psd_b is not None:
        all_vals.extend(psd_b.flatten())
    ymax = np.percentile(all_vals, 99) if all_vals else 0

    n_rois = len(positions)
    ncols = 3
    nrows = int(np.ceil(n_rois / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes = axes.flatten() if nrows * ncols > 1 else [axes]

    for i, (ax, roi_name) in enumerate(zip(axes, display_names)):
        full_name = name_to_full.get(roi_name, roi_name)

        if psd_a is not None:
            ax.plot(freqs, psd_a[i], color=COLOR_INPHASE, label='Condition A', lw=2)
        if psd_b is not None:
            ax.plot(freqs, psd_b[i], color=COLOR_OUTPHASE, label='Condition B', lw=2)

        ax.set_xlim(1, freq_max)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel("log₁₀(Power)")
        ax.set_title(f"{roi_name}\n{full_name}", fontsize=10, pad=6)

        ax.axvspan(13, 30, color='lightblue', alpha=0.3)
        ax.axvspan(30, 60, color='lightcoral', alpha=0.3)

        ax.grid(True, linestyle='--', alpha=0.5)
        if i == 0:
            ax.legend(fontsize=8)

    for ax in axes[n_rois:]:
        ax.set_visible(False)

    fig.suptitle(f"{title}: Condition A vs Condition B", fontsize=14)
    fig.text(0.5, 0.02, "Frequency (Hz)", ha='center', fontsize=12)
    plt.tight_layout(rect=[0.02, 0.04, 0.98, 0.95])
    plt.show()


def plot_psd_comparison(
    signals: Dict[str, np.ndarray],
    fs: float,
    freq_bands: Optional[Dict[str, Tuple[float, float]]] = None,
    freq_max: float = 120.0,
    title: str = "Power Spectral Density Comparison",
):
    """Welch PSD for multiple conditions on a single semi-log plot."""
    plt.figure(figsize=(10, 6))

    colors = ['#2E8B57', '#DC143C', '#1E90FF', '#FF8C00']

    for idx, (label, sig) in enumerate(signals.items()):
        nperseg = int(fs * 2)
        noverlap = nperseg // 2
        freqs, psd = signal.welch(
            sig, fs, nperseg=nperseg, noverlap=noverlap, window='hann'
        )
        mask = freqs <= freq_max
        plt.semilogy(freqs[mask], psd[mask],
                     color=colors[idx % len(colors)], lw=2, label=label)

    if freq_bands:
        for band_name, (f_low, f_high) in freq_bands.items():
            if f_high <= freq_max:
                plt.axvspan(f_low, f_high, color='gray', alpha=0.1)

    plt.xlim(0, freq_max)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (σ²/Hz)")
    plt.title(title)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.show()


def plot_spectrogram(
    signal_data: np.ndarray,
    fs: float,
    title: str = "Spectrogram",
    freq_range: Tuple[float, float] = (12, 30),
    smooth_sigma: Tuple[float, float] = (1.0, 2.0),
    percentile_clip: Tuple[float, float] = (70, 99),
):
    """Smoothed time-frequency spectrogram in dB."""
    nperseg = int(fs * 1.0)
    noverlap = int(nperseg * 0.75)

    f, t, Sxx = signal.spectrogram(
        signal_data, fs, nperseg=nperseg, noverlap=noverlap, window='hann'
    )

    Sxx_smooth = gaussian_filter(Sxx, sigma=smooth_sigma)
    Sxx_db = 10 * np.log10(Sxx_smooth + 1e-12)

    vmin = np.percentile(Sxx_db, percentile_clip[0])
    vmax = np.percentile(Sxx_db, percentile_clip[1])

    plt.figure(figsize=(12, 6))
    mesh = plt.pcolormesh(t, f, Sxx_db, shading='gouraud',
                          cmap='rainbow', vmin=vmin, vmax=vmax)
    plt.ylim(freq_range)
    plt.ylabel('Frequency (Hz)')
    plt.xlabel('Time (sec)')
    plt.title(title)
    plt.colorbar(mesh, label='Power (dB)')
    plt.tight_layout()
    plt.show()


# =============================================================================
# ML FEATURE DISTRIBUTIONS
# =============================================================================

def plot_feature_distribution(
    features: np.ndarray,
    labels: np.ndarray,
    band_names: List[str],
    roi_names: Optional[Sequence[str]] = None,
    title: str = "Feature Distribution by Condition",
):
    """
    Boxplots of band-power features grouped by condition.

    Args:
        features: (n_samples, n_bands) or (n_samples, n_rois, n_bands)
                  (averaged across ROIs when 3D).
        labels: (n_samples,) integer labels.
        band_names: Band name strings.
        roi_names: Unused (kept for API compatibility).
        title: Plot title.
    """
    if features.ndim == 3:
        features = features.mean(axis=1)  # (n_samples, n_bands)

    n_bands = features.shape[1]
    unique_labels = np.unique(labels)

    fig, axes = plt.subplots(1, n_bands, figsize=(4 * n_bands, 5), sharey=False)
    if n_bands == 1:
        axes = [axes]

    for i, band in enumerate(band_names):
        ax = axes[i]
        data_to_plot = [features[labels == lbl, i] for lbl in unique_labels]

        bp = ax.boxplot(data_to_plot,
                        labels=[str(l) for l in unique_labels],
                        patch_artist=True)

        colors = ['#2E8B57', '#DC143C']
        for j, patch in enumerate(bp['boxes']):
            patch.set_facecolor(colors[j % len(colors)])
            patch.set_alpha(0.7)

        ax.set_title(band.replace('_', ' ').title())
        ax.set_ylabel("Log Power")
        ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()


# =============================================================================
# WPLI GROUP-STATS PLOTS
# =============================================================================

def plot_top_edges(
    stats_dict: Dict[str, np.ndarray],
    band: str,
    n_top: int = 5,
    save_path: Optional[str] = None,
):
    """
    Bar charts of the top-N edges by |Cohen's d|.
    Accepts the dict returned by run_edgewise_permutation.
    """
    abs_d = np.abs(stats_dict['cohens_d'])
    top_idx = np.argsort(abs_d)[::-1][:n_top]

    if len(top_idx) == 0:
        return

    n_edges = len(top_idx)
    fig, axes = plt.subplots(1, n_edges, figsize=(6 * n_edges, 5))
    if n_edges == 1:
        axes = [axes]

    roi_names = stats_dict['roi_names']

    for plot_i, edge_i in enumerate(top_idx):
        ax = axes[plot_i]
        phases = ['Condition A', 'Condition B']
        means = [stats_dict['mean_a'][edge_i], stats_dict['mean_b'][edge_i]]
        sds = [stats_dict['sd_a'][edge_i], stats_dict['sd_b'][edge_i]]
        n_subj = len(stats_dict['mean_a'])
        sems = [sds[0] / np.sqrt(n_subj), sds[1] / np.sqrt(n_subj)]

        ax.bar(phases, means, color=[COLOR_INPHASE, COLOR_OUTPHASE], alpha=0.85)
        ax.errorbar(range(2), means, yerr=sems, fmt='none',
                    ecolor='black', capsize=5)

        d = stats_dict['cohens_d'][edge_i]
        p = stats_dict['p_val'][edge_i]
        ax.text(0.95, 0.95, f"d = {d:.2f}\np = {p:.4f}",
                transform=ax.transAxes, ha='right', va='top')

        r1_idx, r2_idx = stats_dict['edge_indices'][edge_i]
        r1 = str(roi_names[r1_idx]).replace('_', ' ').title()
        r2 = str(roi_names[r2_idx]).replace('_', ' ').title()
        ax.set_title(f"{r1} ↔ {r2}", fontsize=10)
        ax.set_ylabel('WPLI Connectivity')

    fig.suptitle(
        f'Top {n_top} CIMT Connections: {band.replace("_", " ").title()} Band',
        fontweight='bold'
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


# =============================================================================
# GROUP SPECTROGRAM + CLUSTER PERMUTATION TEST
# =============================================================================

def plot_and_test_group_spectrograms(
    spectrograms_list: List[np.ndarray],
    f: np.ndarray,
    t: np.ndarray,
    roi_name: str,
    hemisphere: str,
    boundary_sec: float,
    n_permutations: int = 1000,
    alpha: float = 0.05,
    threshold_start: float = 0.5,
    threshold_step: float = 0.1,
    tail: int = 0,
    smooth_sigma: tuple = (1.0, 2.0),
    f_min: float = 12.0,
    f_max: float = 30.0,
    save_path: Optional[str] = None,
):
    """
    Group-average spectrogram with cluster-based permutation test
    (freq × time adjacency, one-sample t).

    spectrograms_list: output of compute_group_spectrograms_from_epochs.
    """
    if not spectrograms_list:
        logger.warning("No valid spectrograms to plot.")
        return

    X = np.stack(spectrograms_list, axis=0)  # (n_subj, n_freqs, n_times)

    if X.shape[2] != len(t):
        raise ValueError(
            f"Time axis mismatch! t has {len(t)} points "
            f"but spectrograms have {X.shape[2]} time points."
        )

    significant_clusters = []

    if X.shape[0] > 1:
        from mne.stats import (
            permutation_cluster_test, combine_adjacency, ttest_1samp_no_p,
        )
        nf, nt = X.shape[1], X.shape[2]
        adj_freq = np.eye(nf, k=1) + np.eye(nf, k=-1)
        adj_time = np.eye(nt, k=1) + np.eye(nt, k=-1)
        adjacency = combine_adjacency(adj_freq, adj_time)

        try:
            _, clusters, cluster_pv, _ = permutation_cluster_test(
                [X],
                n_permutations=n_permutations,
                threshold=dict(start=threshold_start, step=threshold_step),
                tail=tail,
                stat_fun=ttest_1samp_no_p,
                adjacency=adjacency,
                out_type='indices',
                n_jobs=-1,
                seed=42,
            )
            significant_clusters = [
                c for c, p in zip(clusters, cluster_pv) if p < alpha
            ]
            logger.info(
                f"Found {len(significant_clusters)} significant clusters "
                f"at p < {alpha}"
            )
        except Exception as e:
            logger.error(f"Cluster permutation test failed: {e}")
    else:
        logger.info("Skipping statistics: Only 1 subject provided.")

    avg_Sxx = np.mean(X, axis=0)
    smoothed = gaussian_filter(avg_Sxx, sigma=smooth_sigma)

    v = max(abs(np.percentile(smoothed, 2)), abs(np.percentile(smoothed, 98)))
    region = ("STN" if "STN" in roi_name.upper()
              else ("M1" if "M1" in roi_name.upper() else "ROI"))

    fig, ax = plt.subplots(figsize=(14, 8))
    mesh = ax.pcolormesh(t, f, smoothed, shading="gouraud",
                         cmap="RdBu", vmin=-v, vmax=v)

    if significant_clusters:
        sig_mask = np.zeros_like(avg_Sxx, dtype=bool)
        for cluster in significant_clusters:
            sig_mask[cluster] = True
        ax.contour(t, f, sig_mask.astype(int), levels=[0.5],
                   colors='white', linewidths=1.5)

    ax.axvline(x=boundary_sec, color='gray', linestyle=':', linewidth=2,
               label=f'Condition Boundary ({boundary_sec:.2f}s)')

    ax.set_ylabel("Frequency (Hz)", fontsize=13)
    ax.set_xlabel("Time (s)", fontsize=13)
    ax.set_xlim([t[0], t[-1]])
    ax.set_ylim([f_min, f_max])
    ax.set_title(
        f"Group Spectrogram (Epoch-Averaged, {hemisphere.upper()} {region})\n"
        f"ROI: {roi_name} (N={X.shape[0]}, α={alpha}, perms={n_permutations})"
    )
    ax.legend(loc='upper right')
    fig.colorbar(mesh, ax=ax, label="Mean Z-score")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved spectrogram to {save_path}")
    plt.show()
