# lcmv_stats/cimt_analysis.py

"""
Composed analyses for CIMT-atlas source-space tensors.

Builds on cimt_foundation primitives. All functions consume
already-epoched tensors:

    4D: (n_subjects, n_rois, n_epochs, n_times)
    3D: (n_rois, n_epochs, n_times)          — single subject

Epoching is performed by the caller BEFORE entering this module.

Contents:
  - compare_tensors / save_comparison_results   (WPLI group stats)
  - prepare_ml_dataset / flatten_for_sklearn    (band-power ML features)
  - average_condition_epochs / compute_spectrogram_for_subject /
    compute_group_spectrograms_from_epochs      (epoch-averaged TFA)
  - create_directed_effect_map                  (WPLI significance × GPDC flow)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.signal as signal

try:
    from .cimt_foundation import (
        align_subjects,
        cohens_d_paired,  # noqa: F401  (re-exported for convenience)
        extract_band_power_features,
        extract_wpli_features,
        get_connectivity_bands,
        get_ml_bands,
        load_tensor,
        positions_to_names,
        prepare_connectivity_for_stats,
        run_edgewise_permutation,
        select_roi_positions,
    )
except ImportError:  # flat sys.path usage (module dir on sys.path)
    from cimt_foundation import (
        align_subjects,
        cohens_d_paired,  # noqa: F401
        extract_band_power_features,
        extract_wpli_features,
        get_connectivity_bands,
        get_ml_bands,
        load_tensor,
        positions_to_names,
        prepare_connectivity_for_stats,
        run_edgewise_permutation,
        select_roi_positions,
    )

logger = logging.getLogger(__name__)


# =============================================================================
# 1. CONNECTIVITY GROUP COMPARISON
# =============================================================================

def compare_tensors(
    tensor_path_a: str | Path,
    tensor_path_b: str | Path,
    roi_names: Optional[Sequence[str]] = None,
    functional_systems: Optional[Sequence[str]] = None,
    sub_systems: Optional[Sequence[str]] = None,
    hemisphere: Optional[str] = None,
    band: str = "low_beta",
    n_permutations: int = 5000,
) -> Dict:
    """
    End-to-end comparison of two ALREADY-EPOCHED condition tensors.

    Both tensors must share the same roi_names and sampling rate.
    Subjects are matched by subject_ids when available, else paired
    POSITIONALLY; unmatched subjects are dropped with a warning.

    Args:
        tensor_path_a/b: Paths to epoched .npz tensors (S, R, E, T).
        roi_names: Explicit CIMT atlas ROI names.
        functional_systems / sub_systems / hemisphere: Atlas metadata
            filters. Defaults to the Motor-Basal-Executive-STN network.
        band: Key of get_connectivity_bands().
        n_permutations: Permutations per edge.

    Returns:
        Dict with 'per_subject', 'group_summary', 'metadata'.
    """
    tens_a = load_tensor(tensor_path_a)
    tens_b = load_tensor(tensor_path_b)

    roi_names_a = [str(n) for n in tens_a["roi_names"]]
    roi_names_b = [str(n) for n in tens_b["roi_names"]]
    if roi_names_a != roi_names_b:
        raise ValueError(
            "Tensor roi_names differ between conditions; "
            "ROI axes must be aligned."
        )
    if tens_a["sfreq"] != tens_b["sfreq"]:
        raise ValueError(
            f"Sampling rates differ: {tens_a['sfreq']} vs {tens_b['sfreq']} Hz."
        )

    data_a, data_b, subject_ids = align_subjects(tens_a, tens_b)
    n_subj = data_a.shape[0]
    if n_subj == 0:
        raise ValueError("No aligned subjects between tensors.")

    sfreq = tens_a["sfreq"]

    # Resolve ROI selection once, on tensor positions
    positions = select_roi_positions(
        roi_names_a,
        roi_names=roi_names,
        functional_systems=functional_systems,
        sub_systems=sub_systems,
        hemisphere=hemisphere,
    )
    if positions.size == 0:
        raise ValueError("ROI selection returned 0 ROIs.")
    selected_roi_names = positions_to_names(roi_names_a, positions)

    mats_a, mats_b = [], []
    valid_subs = []

    for i in range(n_subj):
        conn_a, conn_b, _ = extract_wpli_features(
            data_a[i], data_b[i],
            tensor_roi_names=roi_names_a,
            roi_positions=positions,
            band=band,
            sfreq=sfreq,
        )

        if conn_a is not None and conn_b is not None:
            mats_a.append(conn_a)
            mats_b.append(conn_b)
            valid_subs.append(str(subject_ids[i]))
        else:
            logger.warning(f"Skipping subject {subject_ids[i]}: no valid matrices.")

    if not mats_a:
        raise ValueError("No valid connectivity matrices extracted.")

    subj_a = prepare_connectivity_for_stats(mats_a)
    subj_b = prepare_connectivity_for_stats(mats_b)

    stats_dict = run_edgewise_permutation(
        subj_a, subj_b,
        roi_names=np.array(selected_roi_names, dtype=object),
        n_permutations=n_permutations,
    )

    return {
        "per_subject": {
            "data_a": subj_a,
            "data_b": subj_b,
            "subject_ids": np.array(valid_subs, dtype=object),
        },
        "group_summary": stats_dict,
        "metadata": {
            "band": band,
            "sfreq": sfreq,
            "n_subjects": len(mats_a),
            "n_rois": len(selected_roi_names),
        },
    }


def save_comparison_results(result: Dict, output_path: str | Path):
    """Save comparison results to a single .npz file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        per_subj_data_a=result['per_subject']['data_a'],
        per_subj_data_b=result['per_subject']['data_b'],
        subject_ids=result['per_subject']['subject_ids'],
        edge_indices=result['group_summary']['edge_indices'],
        t_stat=result['group_summary']['t_stat'],
        p_val=result['group_summary']['p_val'],
        cohens_d=result['group_summary']['cohens_d'],
        mean_a=result['group_summary']['mean_a'],
        mean_b=result['group_summary']['mean_b'],
        sd_a=result['group_summary']['sd_a'],
        sd_b=result['group_summary']['sd_b'],
        roi_names=result['group_summary']['roi_names'],
        metadata_band=result['metadata']['band'],
        metadata_sfreq=result['metadata']['sfreq'],
        metadata_n_subjects=result['metadata']['n_subjects'],
        metadata_n_rois=result['metadata']['n_rois'],
    )
    logger.info(f"Saved comparison results to {output_path}")


# =============================================================================
# 2. ML DATASET PREPARATION
# =============================================================================

def prepare_ml_dataset(
    tensor_path_a: str,
    tensor_path_b: str,
    roi_names: Optional[Sequence[str]] = None,
    functional_systems: Optional[Sequence[str]] = None,
    sub_systems: Optional[Sequence[str]] = None,
    hemisphere: Optional[str] = None,
    freq_bands: Optional[Dict[str, Tuple[float, float]]] = None,
    log_transform: bool = True,
) -> Dict:
    """
    End-to-end ML dataset from two ALREADY-EPOCHED tensors.

    Subjects matched by subject_ids when available, else POSITIONALLY.
    Both tensors must share roi_names and sfreq.

    Returns:
        Dict with 'features_a'/'features_b' (S, E, R_sel, B),
        'subject_ids', 'band_names', 'roi_names', 'roi_positions', 'sfreq'.
    """
    tens_a = load_tensor(tensor_path_a)
    tens_b = load_tensor(tensor_path_b)

    roi_names_tensor = [str(n) for n in tens_a["roi_names"]]
    if [str(n) for n in tens_b["roi_names"]] != roi_names_tensor:
        raise ValueError(
            "Tensor roi_names differ between conditions; "
            "ROI axes must be aligned."
        )
    if tens_a["sfreq"] != tens_b["sfreq"]:
        raise ValueError(
            f"Sampling rates differ: {tens_a['sfreq']} vs {tens_b['sfreq']} Hz."
        )

    data_a, data_b, subject_ids = align_subjects(tens_a, tens_b)
    n_subj = data_a.shape[0]
    if n_subj == 0:
        raise ValueError("No aligned subjects between tensors.")

    sfreq = tens_a["sfreq"]

    positions = select_roi_positions(
        roi_names_tensor,
        roi_names=roi_names,
        functional_systems=functional_systems,
        sub_systems=sub_systems,
        hemisphere=hemisphere,
    )
    if positions.size == 0:
        raise ValueError("ROI selection returned 0 ROIs.")
    selected_roi_names = positions_to_names(roi_names_tensor, positions)

    feat_a, band_names, pos_used = extract_band_power_features(
        data_a, sfreq, freq_bands,
        roi_positions=positions, log_transform=log_transform,
    )
    feat_b, _, _ = extract_band_power_features(
        data_b, sfreq, freq_bands,
        roi_positions=positions, log_transform=log_transform,
    )

    return {
        'features_a': feat_a,          # (n_subj, n_ep_a, n_roi, n_band)
        'features_b': feat_b,          # (n_subj, n_ep_b, n_roi, n_band)
        'subject_ids': np.asarray(subject_ids, dtype=object),
        'band_names': band_names,
        'roi_names': selected_roi_names,
        'roi_positions': pos_used,
        'sfreq': sfreq,
    }


def flatten_for_sklearn(dataset: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Flatten ML dataset into 2D feature matrix for sklearn classifiers.

    Row order: per subject, all Condition-A epochs then all Condition-B
    epochs. Labels and subject IDs are built in the SAME order.

    Returns:
        (X (n_samples, n_rois*n_bands), y (n_samples,), subj_ids_per_sample)
    """
    feat_a = dataset['features_a']
    feat_b = dataset['features_b']
    n_subj, n_ep_a = feat_a.shape[0], feat_a.shape[1]
    n_ep_b = feat_b.shape[1]
    n_roi, n_band = feat_a.shape[2], feat_a.shape[3]

    X = np.concatenate([
        np.concatenate(
            [feat_a[s].reshape(n_ep_a, n_roi * n_band),
             feat_b[s].reshape(n_ep_b, n_roi * n_band)],
            axis=0,
        )
        for s in range(n_subj)
    ], axis=0)

    y = np.tile(
        np.concatenate([np.zeros(n_ep_a, dtype=np.int8),
                        np.ones(n_ep_b, dtype=np.int8)]),
        n_subj,
    )

    subj_per_sample = np.repeat(
        dataset['subject_ids'], n_ep_a + n_ep_b
    )

    logger.info(f"Flattened ML dataset: X={X.shape}, y={y.shape}")
    return X, y, subj_per_sample


# =============================================================================
# 3. EPOCH-AVERAGED TIME-FREQUENCY ANALYSIS
# =============================================================================

def average_condition_epochs(
    epochs_a: np.ndarray,
    epochs_b: np.ndarray,
    roi_index: int,
) -> Tuple[np.ndarray, int]:
    """
    Average epochs from two conditions for one ROI -> [CondA_avg | CondB_avg].

    Args:
        epochs_a/b: (n_rois, n_epochs, n_times) — one subject each.
        roi_index: Position on the ROI axis (axis 0).

    Returns:
        (avg_signal (2*n_times,), n_samples_per_cond)
    """
    if epochs_a.ndim != 3 or epochs_b.ndim != 3:
        raise ValueError(
            "Inputs must be 3D single-subject tensors "
            "(n_rois, n_epochs, n_times)."
        )

    if epochs_a.shape[0] != epochs_b.shape[0] or \
       epochs_a.shape[2] != epochs_b.shape[2]:
        raise ValueError("Epoch arrays must have same n_rois and n_times.")

    if not 0 <= roi_index < epochs_a.shape[0]:
        raise ValueError(
            f"roi_index {roi_index} out of range for {epochs_a.shape[0]} ROIs."
        )

    avg_a = epochs_a[roi_index].mean(axis=0)  # (n_epochs, n_times) -> (n_times,)
    avg_b = epochs_b[roi_index].mean(axis=0)
    avg_signal = np.concatenate([avg_a, avg_b])

    return avg_signal, int(epochs_a.shape[2])


def compute_spectrogram_for_subject(
    sig: np.ndarray,
    sfreq: float,
    n_samples_per_cond: int,
    f_min: float = 12.0,
    f_max: float = 30.0,
    normalize_mode: str = "condition_a",
    nperseg_override: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Spectrogram for one subject's averaged [CondA | CondB] signal.

    normalize_mode:
        "none": Raw PSD.
        "condition_a": Z-score vs Condition-A baseline (window centers
        before the boundary).

    Returns:
        (f_filt, t, Sxx_out, boundary_sec); boundary_sec is the true
        condition-boundary time in seconds.
    """
    if nperseg_override is not None:
        nperseg = nperseg_override
    else:
        nperseg = min(len(sig), int(sfreq * 1.0))
    nperseg = max(4, nperseg)
    noverlap = int(nperseg * 0.75)

    try:
        f, t, Sxx = signal.spectrogram(
            sig, fs=sfreq, window="hann",
            nperseg=nperseg, noverlap=noverlap,
            scaling="density", mode="psd",
        )
    except Exception as e:
        logger.error(f"Spectrogram computation failed: {e}")
        return np.array([]), np.array([]), np.array([]), 0.0

    freq_mask = (f >= f_min) & (f <= f_max)
    f_filt = f[freq_mask]
    Sxx_filt = Sxx[freq_mask, :]

    boundary_sec = n_samples_per_cond / sfreq
    ref_mask = t < boundary_sec

    if normalize_mode == "condition_a":
        if np.any(ref_mask):
            ref_mean = Sxx_filt[:, ref_mask].mean(axis=1, keepdims=True)
            ref_std = Sxx_filt[:, ref_mask].std(axis=1, keepdims=True)
            floor_val = np.maximum(np.abs(ref_mean) * 0.01, 1e-30)
            ref_std = np.where(ref_std < floor_val, floor_val, ref_std)
            Sxx_out = (Sxx_filt - ref_mean) / ref_std
        else:
            logger.warning("No time points in Condition A baseline. Raw PSD.")
            Sxx_out = Sxx_filt
    else:
        Sxx_out = Sxx_filt

    return f_filt, t, Sxx_out, boundary_sec


def compute_group_spectrograms_from_epochs(
    epochs_a: np.ndarray,
    epochs_b: np.ndarray,
    roi_name: str,
    tensor_roi_names: Sequence[str],
    sfreq: float,
    f_min: float = 12.0,
    f_max: float = 30.0,
    normalize_mode: str = "condition_a",
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, float]:
    """
    Group spectrograms from epoched tensors, epoch-averaged per subject.

    Args:
        epochs_a: 4D (S, R, E_a, T) — Condition A.
        epochs_b: 4D (S, R, E_b, T) — Condition B (E may differ).
        roi_name: CIMT ROI name, resolved via tensor_roi_names.
        tensor_roi_names: roi_names of the tensor (axis 1).
        sfreq: Sampling frequency.
        f_min, f_max: Frequency range.
        normalize_mode: "none" | "condition_a".

    Returns:
        (spectrograms_list, f, t, boundary_sec)
    """
    if epochs_a.ndim != 4 or epochs_b.ndim != 4:
        raise ValueError(
            "Epoch arrays must be 4D (n_subjects, n_rois, n_epochs, n_times)."
        )

    if epochs_a.shape[0] != epochs_b.shape[0] or \
       epochs_a.shape[1] != epochs_b.shape[1] or \
       epochs_a.shape[3] != epochs_b.shape[3]:
        raise ValueError(
            "Epoch arrays must have same n_subjects, n_rois, and n_times."
        )

    n_subjects = epochs_a.shape[0]
    n_samples_per_cond = epochs_a.shape[3]

    tensor_names = [str(n) for n in tensor_roi_names]
    if roi_name not in tensor_names:
        raise ValueError(
            f"ROI '{roi_name}' not in tensor roi_names. "
            f"Available: {tensor_names}"
        )
    roi_idx = tensor_names.index(roi_name)

    spectrograms = []
    f_out, t_out = None, None
    boundary_sec = 0.0

    logger.info(
        f"Computing epoch-averaged spectrograms for {n_subjects} "
        f"subjects at ROI '{roi_name}'..."
    )

    for i in range(n_subjects):
        avg_sig, _ = average_condition_epochs(
            epochs_a[i], epochs_b[i], roi_index=roi_idx
        )
        f, t, sxx, subj_boundary = compute_spectrogram_for_subject(
            avg_sig, sfreq, n_samples_per_cond,
            f_min=f_min, f_max=f_max, normalize_mode=normalize_mode,
        )
        if sxx.size > 0:
            spectrograms.append(sxx)
            if f_out is None:
                f_out, t_out = f, t
                boundary_sec = subj_boundary

    return spectrograms, f_out, t_out, boundary_sec


# =============================================================================
# 4. DIRECTED EFFECT MAP (WPLI significance × GPDC direction)
# =============================================================================

def create_directed_effect_map(
    stats_dict: Dict[str, np.ndarray],
    gpdc_a: np.ndarray,
    gpdc_b: np.ndarray,
    gpdc_roi_names: np.ndarray,
    alpha: float = 0.05,
    condition_label: str = "A",
) -> Dict[str, np.ndarray]:
    """
    Combine undirected significance (WPLI p-val) with directed flow (GPDC).
    Returns pure numpy arrays.
    """
    sig_mask = stats_dict['p_val'] < alpha
    if not np.any(sig_mask) or gpdc_a is None:
        return {}

    sig_indices = np.where(sig_mask)[0]
    gpdc_name_to_idx = {name: i for i, name in enumerate(gpdc_roi_names)}
    full_roi_names = stats_dict['roi_names']

    directions = []
    strengths = []
    valid_sig_indices = []

    for edge_i in sig_indices:
        r1_idx, r2_idx = stats_dict['edge_indices'][edge_i]
        r1_name = str(full_roi_names[r1_idx])
        r2_name = str(full_roi_names[r2_idx])

        if r1_name not in gpdc_name_to_idx or r2_name not in gpdc_name_to_idx:
            continue

        gi1 = gpdc_name_to_idx[r1_name]
        gi2 = gpdc_name_to_idx[r2_name]
        gpdc_mat = gpdc_a if condition_label == "A" else gpdc_b

        flow_1to2 = gpdc_mat[gi1, gi2]
        flow_2to1 = gpdc_mat[gi2, gi1]

        if flow_1to2 > flow_2to1:
            directions.append(f"{r1_name} → {r2_name}")
            strengths.append(flow_1to2 - flow_2to1)
        else:
            directions.append(f"{r2_name} → {r1_name}")
            strengths.append(flow_2to1 - flow_1to2)

        valid_sig_indices.append(edge_i)

    if not valid_sig_indices:
        return {}

    valid_sig_indices = np.array(valid_sig_indices)

    return {
        'edge_pair_indices': stats_dict['edge_indices'][valid_sig_indices],
        'cohens_d': stats_dict['cohens_d'][valid_sig_indices],
        'p_val': stats_dict['p_val'][valid_sig_indices],
        'directional_strength': np.array(strengths),
        'dominant_direction': np.array(directions, dtype=object),
    }
