# lcmv_stats/cimt_foundation.py

"""
Foundation primitives for CIMT-atlas source-space tensor analysis.

Tensor contract (shared with sp_*):
    .npz with keys {"data", "sfreq", "roi_names"}
    4D: data.shape == (n_subjects, n_rois, n_epochs, n_times)
    3D: data.shape == (n_rois, n_epochs, n_times)   (single subject)

Epoching is performed by the caller BEFORE data enters this library.

Domain boundary:
  - cimt_*  -> CIMT ATLAS tensors (448 ROIs). roi_names are atlas
               roi_name strings; ROI selection uses atlas metadata
               (functional_systems / sub_systems / hemisphere) or
               explicit atlas ROI names.
  - sp_* / tx_* -> CUSTOM study tensors (e.g. OCD: 'R1', 'R2', 'L1',
               'L2', 'L_M1'). Those are handled by the sp_* pipeline.

The tensor ROI axis is always addressed by POSITION (0..n_rois-1);
atlas indices are only an intermediate for metadata filtering.

This module imports NOTHING internal to lcmv_stats.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.stats import permutation_t_test
from mne_connectivity import spectral_connectivity_epochs
from scipy import signal

logger = logging.getLogger(__name__)

# =============================================================================
# CIMT ATLAS ACCESS (448 ROIs, shipped inside lcmv_xtra)
# =============================================================================

_LCMV_XTRA_ROOT = Path(__import__("lcmv_xtra").__file__).parent
_CIMT_LABELS_PATH = _LCMV_XTRA_ROOT / "data" / "cimt_atlas" / "cimt_atlas_labels.csv"

# Default network: Motor-Basal-Executive-STN (used when no selection given)
DEFAULT_FUNCTIONAL_SYSTEMS = ["Motor", "BasalGanglia", "Frontoparietal"]
DEFAULT_SUB_SYSTEMS = [
    "Primary", "Premotor", "Supplementary", "Eye",
    "DLPFC", "IFJ", "IFS", "VLPFC", "Subthalamic",
]


@lru_cache(maxsize=1)
def get_cimt_labels() -> pd.DataFrame:
    """Load CIMT atlas labels (448 ROIs). Cached after first call."""
    if not _CIMT_LABELS_PATH.exists():
        raise FileNotFoundError(
            f"CIMT labels not found at {_CIMT_LABELS_PATH}. "
            "Ensure lcmv_xtra is correctly installed."
        )
    return pd.read_csv(_CIMT_LABELS_PATH)


@lru_cache(maxsize=1)
def _get_name_to_index_map() -> dict:
    """Cached O(1) name→atlas-index mapping."""
    df = get_cimt_labels()
    return dict(zip(df["roi_name"], df["index"].astype(int)))


def select_network(
    functional_systems: Optional[Sequence[str]] = None,
    sub_systems: Optional[Sequence[str]] = None,
    hemisphere: Optional[str] = None,
) -> np.ndarray:
    """
    Select ROI indices by metadata filtering on the CIMT atlas.

    All filters combine with AND logic. At least one filter must be given.
    Returns sorted int64 atlas indices (NOT tensor positions).
    """
    if functional_systems is None and sub_systems is None and hemisphere is None:
        raise ValueError("At least one filter must be provided.")

    df = get_cimt_labels()
    mask = pd.Series(True, index=df.index)

    if functional_systems is not None:
        mask &= df["functional_system"].isin(list(functional_systems))
    if sub_systems is not None:
        mask &= df["sub_system"].isin(list(sub_systems))
    if hemisphere is not None:
        mask &= df["hemisphere"] == hemisphere

    indices = df.loc[mask, "index"].values.astype(np.int64)
    indices.sort()

    if len(indices) == 0:
        logger.warning("select_network returned 0 ROIs. Check filter values.")
    return indices


def select_network_names(
    functional_systems: Optional[Sequence[str]] = None,
    sub_systems: Optional[Sequence[str]] = None,
    hemisphere: Optional[str] = None,
) -> List[str]:
    """ROI names selected by the same filters as select_network()."""
    indices = select_network(
        functional_systems=functional_systems,
        sub_systems=sub_systems,
        hemisphere=hemisphere,
    )
    df = get_cimt_labels()
    return sorted(df.loc[df["index"].isin(indices), "roi_name"].tolist())


def get_available_systems() -> dict:
    """All unique functional_system / sub_system values in the atlas."""
    df = get_cimt_labels()
    return {
        "functional_systems": sorted(df["functional_system"].unique().tolist()),
        "sub_systems": sorted(df["sub_system"].unique().tolist()),
    }


def get_roi_index(roi_name: str) -> int:
    """Atlas index for a single CIMT ROI name."""
    name_map = _get_name_to_index_map()
    if roi_name not in name_map:
        raise ValueError(f"ROI '{roi_name}' not found in CIMT atlas.")
    return name_map[roi_name]


# =============================================================================
# TENSOR I/O
# =============================================================================

def _load_tensor_file(file_path: Path) -> Tuple[np.ndarray, float, list]:
    """
    Low-level NPZ loader (self-contained; mirrors sp_load_tensor contract).

    Returns (data, sfreq, roi_names). Accepts 3D (R, E, T) or
    4D (S, R, E, T) 'data' with matching 'roi_names'.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Tensor file not found: {file_path}")

    with np.load(file_path, allow_pickle=False) as npz:
        data = npz["data"]
        sfreq = float(npz["sfreq"])
        roi_names = [str(r) for r in npz["roi_names"]]

    if data.ndim not in (3, 4):
        raise ValueError(
            f"Expected 3D or 4D data, got {data.ndim}D with shape {data.shape}"
        )

    expected_roi_count = data.shape[0] if data.ndim == 3 else data.shape[1]
    if len(roi_names) != expected_roi_count:
        raise ValueError(
            f"ROI count mismatch: {len(roi_names)} names vs "
            f"{expected_roi_count} ROIs (shape: {data.shape})"
        )

    return data, sfreq, roi_names


def load_tensor(
    tensor_path: str | Path,
    subject_idx: Optional[int] = None,
) -> dict:
    """
    Load an epoched tensor .npz.

    Args:
        tensor_path: Path to the .npz file.
        subject_idx: None -> all subjects (4D). Integer -> that subject (3D).

    Returns:
        dict with keys:
            'data':         (n_subjects, n_rois, n_epochs, n_times) or
                            (n_rois, n_epochs, n_times) if subject_idx given
            'sfreq':        float
            'roi_names':    list[str] aligned with the ROI axis
            'subject_ids':  np.ndarray of subject IDs if stored in the file,
                            else None
            'n_subjects':   int (1 when subject_idx is given)
    """
    tensor_path = Path(tensor_path)
    data, sfreq, roi_names = _load_tensor_file(tensor_path)

    if subject_idx is not None:
        if data.ndim != 4:
            raise ValueError(
                f"subject_idx requires 4D multi-subject data, "
                f"got {data.ndim}D with shape {data.shape}."
            )
        n_subjects = data.shape[0]
        resolved = subject_idx if subject_idx >= 0 else n_subjects + subject_idx
        if not 0 <= resolved < n_subjects:
            raise ValueError(
                f"subject_idx={subject_idx} out of range for "
                f"{n_subjects} subjects."
            )
        data = data[resolved]

    # 3D single-subject files are promoted to 4D for a uniform return
    # type — unless a single subject was explicitly requested (3D out).
    if subject_idx is None and data.ndim == 3:
        data = data[np.newaxis, ...]

    # subject_ids are optional and may require pickle (string arrays)
    subject_ids = None
    try:
        with np.load(tensor_path, allow_pickle=True) as npz:
            if "subject_ids" in npz.files:
                subject_ids = npz["subject_ids"]
    except Exception:
        pass

    return {
        "data": data,
        "sfreq": sfreq,
        "roi_names": roi_names,
        "subject_ids": subject_ids,
        "n_subjects": int(data.shape[0]) if data.ndim == 4 else 1,
    }


def align_subjects(tens_a: dict, tens_b: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Align two loaded tensors on the subject axis.

    If both tensors carry 'subject_ids', subjects are matched by ID
    (intersection). Otherwise subjects are paired POSITIONALLY.

    Returns:
        (data_a, data_b, subject_ids): aligned arrays and matched/generated IDs.
    """
    data_a, data_b = tens_a["data"], tens_b["data"]
    ids_a, ids_b = tens_a.get("subject_ids"), tens_b.get("subject_ids")

    if ids_a is not None and ids_b is not None \
            and len(ids_a) == data_a.shape[0] and len(ids_b) == data_b.shape[0]:
        common, idx_a, idx_b = np.intersect1d(
            np.asarray(ids_a), np.asarray(ids_b), return_indices=True
        )
        if len(common) == 0:
            raise ValueError(
                f"No common subjects between tensors. "
                f"A has {len(ids_a)}, B has {len(ids_b)}."
            )
        if len(common) < data_a.shape[0] or len(common) < data_b.shape[0]:
            logger.warning(
                "Subject mismatch: using %d common subjects "
                "(A had %d, B had %d).",
                len(common), data_a.shape[0], data_b.shape[0],
            )
        return data_a[idx_a], data_b[idx_b], np.asarray(common)

    # Positional fallback
    n = min(data_a.shape[0], data_b.shape[0])
    if data_a.shape[0] != data_b.shape[0]:
        logger.warning(
            "Subject count mismatch and no subject_ids: using %d paired "
            "subjects positionally (A had %d, B had %d).",
            n, data_a.shape[0], data_b.shape[0],
        )
    ids = (np.asarray(ids_a[:n]) if ids_a is not None
           else np.array([f"sub-{i:02d}" for i in range(n)]))
    return data_a[:n], data_b[:n], ids


# =============================================================================
# ROI POSITION RESOLUTION (tensor axis <-> names <-> atlas)
# =============================================================================

def get_roi_positions(
    tensor_roi_names: Sequence[str],
    roi_names: Sequence[str],
) -> np.ndarray:
    """
    Map explicit ROI names to positions on the tensor ROI axis.

    Works for BOTH custom names ('R1', 'L_M1', ...) and CIMT atlas names.
    Missing names are skipped with a warning.
    """
    name_to_pos = {str(n): i for i, n in enumerate(tensor_roi_names)}
    positions = []
    for name in roi_names:
        name = str(name)
        if name not in name_to_pos:
            logger.warning("ROI '%s' not found in tensor roi_names; skipping.", name)
            continue
        positions.append(name_to_pos[name])
    return np.array(positions, dtype=np.int64)


def select_roi_positions(
    tensor_roi_names: Sequence[str],
    roi_names: Optional[Sequence[str]] = None,
    functional_systems: Optional[Sequence[str]] = None,
    sub_systems: Optional[Sequence[str]] = None,
    hemisphere: Optional[str] = None,
) -> np.ndarray:
    """
    Resolve ROI selection criteria to positions on the tensor ROI axis.

    Selection priority:
        1. Explicit roi_names -> positions via tensor roi_names.
        2. Atlas filters -> network ROI names -> positions present in tensor.
           (Requires a CIMT-atlas tensor; non-atlas roi_names yield 0 ROIs.)
        3. No criteria -> default Motor-Basal-Executive-STN network.

    Returns:
        int64 array of tensor positions in tensor order. Empty if none match.
    """
    tensor_names = [str(n) for n in tensor_roi_names]

    if roi_names is not None:
        return get_roi_positions(tensor_names, roi_names)

    if functional_systems is None and sub_systems is None and hemisphere is None:
        functional_systems = DEFAULT_FUNCTIONAL_SYSTEMS
        sub_systems = DEFAULT_SUB_SYSTEMS

    network_names = set(
        select_network_names(
            functional_systems=list(functional_systems) if functional_systems else None,
            sub_systems=list(sub_systems) if sub_systems else None,
            hemisphere=hemisphere,
        )
    )

    positions = np.array(
        [i for i, n in enumerate(tensor_names) if n in network_names],
        dtype=np.int64,
    )

    if positions.size == 0:
        logger.warning(
            "select_roi_positions returned 0 ROIs for filters "
            "fs=%s ss=%s hemi=%s. Atlas filters require a CIMT-atlas "
            "tensor; check filter values via get_available_systems().",
            functional_systems, sub_systems, hemisphere,
        )
    elif positions.size < len(network_names):
        logger.info(
            "Tensor contains %d of %d selected network ROIs.",
            positions.size, len(network_names),
        )

    return positions


def positions_to_names(
    tensor_roi_names: Sequence[str],
    positions: np.ndarray,
) -> List[str]:
    """Map tensor positions back to ROI name strings."""
    names = [str(n) for n in tensor_roi_names]
    return [names[int(p)] for p in positions]


# =============================================================================
# EPOCHING (upstream utility — run BEFORE analysis functions)
# =============================================================================

def epoch_tensor(
    tensor_data: np.ndarray,
    sfreq: float,
    epoch_duration: float = 2.0,
    overlap: float = 0.5,
    do_zscore: bool = False,
) -> np.ndarray:
    """
    Convert a continuous 3D tensor into an epoched 4D tensor.

    Z-scoring is applied to continuous data BEFORE epoching.

    Args:
        tensor_data: (n_subjects, n_rois, n_times), continuous.
        sfreq: Sampling frequency in Hz.
        epoch_duration: Duration of each epoch in seconds.
        overlap: Overlap fraction (0.0 to 1.0).
        do_zscore: Z-score each subject×ROI continuous time course first.

    Returns:
        (n_subjects, n_rois, n_epochs, n_samples) — standard epoched layout.
        Empty (n_subj, n_rois, 0, ep_samp) if data is too short.
    """
    n_subj, n_rois, n_times = tensor_data.shape

    if do_zscore:
        mu = np.mean(tensor_data, axis=2, keepdims=True)
        sigma = np.std(tensor_data, axis=2, keepdims=True)
        sigma = np.where(sigma < 1e-12, 1.0, sigma)
        tensor_data = (tensor_data - mu) / sigma
        logger.debug("Applied Z-score normalization before epoching.")

    ep_samp = int(epoch_duration * sfreq)
    step = max(1, int(ep_samp * (1 - overlap)))

    if n_times < ep_samp:
        logger.warning(f"Time dimension ({n_times}) < epoch samples ({ep_samp}).")
        return np.empty((n_subj, n_rois, 0, ep_samp))

    n_ep = ((n_times - ep_samp) // step) + 1

    # sliding_window_view on axis=2 -> (S, R, n_windows, ep_samp),
    # already the standard (S, R, E, T) layout.
    epochs = np.lib.stride_tricks.sliding_window_view(
        tensor_data, window_shape=(ep_samp,), axis=2
    )[:, :, ::step, :][:, :, :n_ep, :].copy()

    logger.info(
        f"Epoched tensor: {n_subj} subjects × {n_rois} ROIs × "
        f"{epochs.shape[2]} epochs × {ep_samp} samples at {sfreq}Hz "
        f"(zscore={do_zscore})"
    )
    return epochs


# =============================================================================
# FREQUENCY BANDS (two regimes — connectivity vs ML feature extraction)
# =============================================================================

def get_connectivity_bands() -> Dict[str, Tuple[float, float]]:
    """Frequency bands for connectivity analysis (Hz)."""
    return {
        "theta": (4, 8),
        "alpha": (8, 12),
        "low_beta": (13, 20),
        "high_beta": (20, 30),
        "beta": (13, 30),
        "low_gamma": (30, 60),
        "high_gamma": (60, 120),
        "gamma": (30, 100),
    }


def get_ml_bands() -> Dict[str, Tuple[float, float]]:
    """Frequency bands for ML band-power features (Hz)."""
    return {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 12),
        "low_beta": (13, 20),
        "high_beta": (20, 30),
        "beta": (13, 30),
        "low_gamma": (30, 60),
        "high_gamma": (60, 100),
    }


# =============================================================================
# CONNECTIVITY PRIMITIVES
# =============================================================================

def compute_connectivity_matrix(
    data: np.ndarray,
    fmin: float,
    fmax: float,
    sfreq: float = 250.0,
    method: str = 'wpli2_debiased',
) -> np.ndarray:
    """
    Symmetric connectivity matrix via MNE multitaper.
    Pure computational engine. No atlas awareness.

    Args:
        data: (n_epochs, n_signals, n_times)
        fmin, fmax: Frequency bounds (Hz).
        sfreq: Sampling frequency (Hz).
        method: Connectivity metric (default: wpli2_debiased).

    Returns:
        Symmetric (n_signals, n_signals) array, zero diagonal.
    """
    con = spectral_connectivity_epochs(
        data=data,
        method=method,
        mode='multitaper',
        sfreq=sfreq,
        fmin=fmin,
        fmax=fmax,
        faverage=True,
        verbose=False,
    )
    matrix = con.get_data(output='dense').squeeze()
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix, 0)
    return matrix


def _subject_to_epoch_major(epochs: np.ndarray) -> np.ndarray:
    """
    (n_rois, n_epochs, n_times) -> (n_epochs, n_rois, n_times) for MNE.
    """
    if epochs.ndim != 3:
        raise ValueError(
            f"Expected single-subject 3D epochs (n_rois, n_epochs, n_times), "
            f"got shape {epochs.shape}"
        )
    return np.transpose(epochs, (1, 0, 2))


def extract_wpli_features(
    epochs_task_A: np.ndarray,
    epochs_task_B: np.ndarray,
    tensor_roi_names: Sequence[str],
    roi_positions: Optional[np.ndarray] = None,
    roi_names: Optional[Sequence[str]] = None,
    functional_systems: Optional[Sequence[str]] = None,
    sub_systems: Optional[Sequence[str]] = None,
    hemisphere: Optional[str] = None,
    band: str = "low_beta",
    sfreq: float = 250.0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """
    WPLI connectivity for an ROI subset on two conditions, single subject.

    Args:
        epochs_task_A/B: (n_rois, n_epochs, n_times) — one subject each.
        tensor_roi_names: roi_names of the tensor (position resolution).
        roi_positions: Pre-resolved positions (overrides other selectors).
        roi_names / functional_systems / sub_systems / hemisphere:
            Selection criteria (see select_roi_positions).
        band: Key of get_connectivity_bands().
        sfreq: Sampling frequency in Hz.

    Returns:
        (conn_A, conn_B, positions_used) or (None, None, empty) on failure.
    """
    if epochs_task_A.size == 0 or epochs_task_B.size == 0:
        logger.warning("Empty epochs provided for WPLI extraction.")
        return None, None, np.array([], dtype=np.int64)

    bands = get_connectivity_bands()
    if band not in bands:
        raise ValueError(f"Unknown band '{band}'. Available: {list(bands.keys())}")
    fmin, fmax = bands[band]

    try:
        if roi_positions is None:
            positions = select_roi_positions(
                tensor_roi_names,
                roi_names=roi_names,
                functional_systems=functional_systems,
                sub_systems=sub_systems,
                hemisphere=hemisphere,
            )
        else:
            positions = np.asarray(roi_positions, dtype=np.int64)

        if positions.size == 0:
            logger.warning("ROI selection returned 0 ROIs.")
            return None, None, positions

        data_a = _subject_to_epoch_major(epochs_task_A[:, positions, :])
        data_b = _subject_to_epoch_major(epochs_task_B[:, positions, :])

        conn_a = compute_connectivity_matrix(data_a, fmin, fmax, sfreq)
        conn_b = compute_connectivity_matrix(data_b, fmin, fmax, sfreq)
        return conn_a, conn_b, positions

    except Exception as e:
        logger.error(f"WPLI calculation failed: {e}")
        return None, None, np.array([], dtype=np.int64)


def extract_gpdc_features(
    epochs_task_A: np.ndarray,
    epochs_task_B: np.ndarray,
    sig_edge_indices: np.ndarray,
    roi_names: np.ndarray,
    roi_positions: np.ndarray,
    sfreq: float,
    band_range: Tuple[float, float],
    nw: int = 3,
    n_tapers: int = 5,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """
    GPDC only for ROIs involved in significant edges.

    Args:
        epochs_task_A/B: (n_rois_full, n_epochs, n_times) — one subject each.
        sig_edge_indices: (n_sig_edges, 2) indices INTO the selected ROI set.
        roi_names: Selected ROI names, aligned with roi_positions.
        roi_positions: Tensor positions of the selected ROIs.
        sfreq: Sampling frequency.
        band_range: (low_freq, high_freq) tuple.

    Returns:
        (gpdc_A, gpdc_B, valid_roi_names_array)
    """
    if sig_edge_indices.size == 0 or epochs_task_A.size == 0:
        return None, None, np.array([])

    n_selected = len(roi_names)
    unique_sel = np.unique(sig_edge_indices.flatten())
    valid_sel = unique_sel[unique_sel < n_selected]
    valid_positions = np.asarray(roi_positions, dtype=np.int64)[valid_sel]

    in_range = valid_positions < epochs_task_A.shape[0]
    valid_sel = valid_sel[in_range]
    valid_positions = valid_positions[in_range]
    valid_names = np.asarray(roi_names, dtype=object)[valid_sel]

    if len(valid_positions) == 0:
        logger.warning("No valid ROI indices found for GPDC subset.")
        return None, None, np.array([])

    in_subset = _subject_to_epoch_major(epochs_task_A[:, valid_positions, :])
    out_subset = _subject_to_epoch_major(epochs_task_B[:, valid_positions, :])

    try:
        from spectral_connectivity import Multitaper, Connectivity
    except ImportError:
        raise ImportError("spectral_connectivity is required for GPDC features.")

    def _compute_gpdc(epochs_sub):
        n_trials, n_rois, n_samples = epochs_sub.shape
        if n_trials == 0 or n_rois < 2:
            return None

        # spectral_connectivity.Multitaper expects (n_time_samples, n_trials, n_signals)
        data_reshaped = np.transpose(epochs_sub, (2, 0, 1))

        assert data_reshaped.shape == (n_samples, n_trials, n_rois), (
            f"GPDC input shape mismatch! Expected ({n_samples}, {n_trials}, {n_rois}), "
            f"got {data_reshaped.shape}. Check spectral_connectivity version."
        )

        data_reshaped = data_reshaped - np.mean(data_reshaped, axis=0, keepdims=True)

        m = Multitaper(
            time_series=data_reshaped,
            sampling_frequency=sfreq,
            time_halfbandwidth_product=nw,
            n_tapers=n_tapers,
            detrend_type='constant',
            is_low_bias=True,
        )

        c = Connectivity.from_multitaper(m)
        gpdc_full = c.generalized_partial_directed_coherence()

        if gpdc_full.ndim == 4:
            gpdc_full = gpdc_full[0, :, :, :]

        freqs = c.frequencies
        freq_idx = np.where((freqs >= band_range[0]) & (freqs <= band_range[1]))[0]

        if len(freq_idx) == 0:
            return None
        return np.mean(gpdc_full[freq_idx, :, :], axis=0)

    try:
        gpdc_a = _compute_gpdc(in_subset)
        gpdc_b = _compute_gpdc(out_subset)
        return gpdc_a, gpdc_b, valid_names
    except Exception as e:
        logger.error(f"GPDC calculation failed: {e}")
        return None, None, np.array([])


# =============================================================================
# STATISTICAL INFERENCE
# =============================================================================

def cohens_d_paired(group_a: np.ndarray, group_b: np.ndarray) -> np.ndarray:
    """Cohen's d for paired samples (vectorized)."""
    diff = group_a - group_b
    std_diff = diff.std(axis=0, ddof=1)
    std_diff = np.where(std_diff == 0, 1.0, std_diff)
    return diff.mean(axis=0) / std_diff


def prepare_connectivity_for_stats(
    connectivity_matrices: List[np.ndarray],
) -> np.ndarray:
    """List of (n_rois, n_rois) matrices -> (n_subjects, n_edges)."""
    if not connectivity_matrices:
        raise ValueError("No connectivity matrices provided.")
    n_rois = connectivity_matrices[0].shape[0]
    triu_idx = np.triu_indices(n_rois, k=1)
    vectors = [mat[triu_idx] for mat in connectivity_matrices]
    return np.stack(vectors)


def run_edgewise_permutation(
    data_a: np.ndarray,
    data_b: np.ndarray,
    roi_names: np.ndarray,
    n_permutations: int = 5000,
    alpha: float = 0.01,
) -> Dict[str, np.ndarray]:
    """
    Edge-wise non-parametric permutation tests (parallelized).

    Args:
        data_a/b: (n_subjects, n_edges)
        roi_names: Names of the ROIs the edges index into.
        n_permutations: Permutations per edge.
        alpha: Informational threshold (p-values are uncorrected).

    Returns:
        Dict of arrays: edge_indices (into roi_names), t_stat, p_val,
        cohens_d, mean_a/b, sd_a/b, roi_names.
    """
    if data_a.shape != data_b.shape or data_a.ndim != 2:
        raise ValueError("Input arrays must have same shape (n_subjects, n_edges)")

    n_subjects, n_edges = data_a.shape
    n_rois = len(roi_names)
    triu_ix = np.triu_indices(n_rois, k=1)

    means_a = np.mean(data_a, axis=0)
    means_b = np.mean(data_b, axis=0)
    sds_a = np.std(data_a, axis=0, ddof=1)
    sds_b = np.std(data_b, axis=0, ddof=1)
    ds = cohens_d_paired(data_a, data_b)
    diffs_all = data_a - data_b

    logger.info(
        f"Running permutation tests on {n_edges} edges across "
        f"{n_subjects} subjects (parallel)..."
    )

    def _test_single_edge(edge_idx):
        diffs = diffs_all[:, edge_idx].reshape(-1, 1)
        if len(diffs) < 3:
            return edge_idx, 0.0, 1.0
        try:
            t_obs, p_val, _ = permutation_t_test(
                X=diffs, n_permutations=n_permutations, tail=0
            )
            return edge_idx, t_obs[0], p_val[0]
        except Exception as e:
            logger.warning(f"Permutation test failed for edge {edge_idx}: {e}")
            return edge_idx, 0.0, 1.0

    results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_test_single_edge)(i) for i in range(n_edges)
    )

    t_stats = np.zeros(n_edges, dtype=np.float64)
    p_vals = np.ones(n_edges, dtype=np.float64)
    for edge_idx, t_val, p_val in results:
        t_stats[edge_idx] = t_val
        p_vals[edge_idx] = p_val

    edge_indices = np.column_stack(
        [triu_ix[0][:n_edges], triu_ix[1][:n_edges]]
    ).astype(np.uint32)

    return {
        'edge_indices': edge_indices,
        't_stat': t_stats,
        'p_val': p_vals,
        'cohens_d': ds,
        'mean_a': means_a,
        'mean_b': means_b,
        'sd_a': sds_a,
        'sd_b': sds_b,
        'roi_names': roi_names,
    }


# =============================================================================
# ML BAND-POWER FEATURES
# =============================================================================

def extract_band_power_features(
    epochs: np.ndarray,
    sfreq: float,
    freq_bands: Optional[Dict[str, Tuple[float, float]]] = None,
    roi_positions: Optional[np.ndarray] = None,
    log_transform: bool = True,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Band-power features from an epoched tensor (vectorized).

    Args:
        epochs: (n_subjects, n_rois, n_epochs, n_times) — already epoched.
        sfreq: Sampling frequency in Hz.
        freq_bands: Band definitions (default: get_ml_bands()).
        roi_positions: Optional subset of tensor ROI positions (axis 1).
        log_transform: Apply log10(power + eps).

    Returns:
        (features (S, E, R_sel, B), band_names, roi_positions_used)
    """
    if epochs.ndim != 4:
        raise ValueError(
            f"Expected 4D epochs (n_subj, n_roi, n_ep, n_times), "
            f"got shape {epochs.shape}"
        )

    if freq_bands is None:
        freq_bands = get_ml_bands()

    n_subj, n_rois, n_ep, n_samp = epochs.shape
    band_names = list(freq_bands.keys())
    n_bands = len(band_names)

    if roi_positions is not None:
        roi_positions = np.asarray(roi_positions, dtype=np.int64)
        epochs = epochs[:, roi_positions, :, :]
        n_rois = len(roi_positions)
    else:
        roi_positions = np.arange(n_rois, dtype=np.int64)

    # (S, E, R, T) -> rows of (subject, epoch, ROI) time series
    flat_data = np.transpose(epochs, (0, 2, 1, 3)).reshape(-1, n_samp)

    nperseg = min(n_samp, int(sfreq * 2))
    noverlap = nperseg // 2

    freqs, psd_flat = signal.welch(
        flat_data, fs=sfreq, nperseg=nperseg,
        noverlap=noverlap, window='hann', axis=1,
    )

    band_powers = np.zeros((flat_data.shape[0], n_bands), dtype=np.float64)
    for b_idx, (band_name, (f_low, f_high)) in enumerate(freq_bands.items()):
        mask = (freqs >= f_low) & (freqs <= f_high)
        if np.any(mask):
            band_powers[:, b_idx] = np.trapezoid(
                psd_flat[:, mask], freqs[mask], axis=1
            )
        else:
            logger.warning(
                f"No frequency bins found for band '{band_name}' "
                f"({f_low}-{f_high} Hz)"
            )

    if log_transform:
        band_powers = np.log10(band_powers + 1e-15)

    features = band_powers.reshape(n_subj, n_ep, n_rois, n_bands)

    logger.info(
        f"Extracted ML features: {features.shape} "
        f"({n_subj} subjects × {n_ep} epochs × {n_rois} ROIs × {n_bands} bands)"
    )

    return features, band_names, roi_positions


# =============================================================================
# MISC UTILITIES
# =============================================================================

def validate_matrix_quality(matrix_path: Path) -> dict:
    """Check if a saved connectivity matrix is valid (not all zeros, no NaNs)."""
    matrix_path = Path(matrix_path)
    if not matrix_path.exists():
        return {'exists': False}

    try:
        data = np.load(matrix_path)
        if isinstance(data, np.lib.npyio.NpzFile):
            data = data[list(data.keys())[0]]
        return {
            'exists': True,
            'all_zero': bool(np.all(data == 0)),
            'has_nan': bool(np.any(np.isnan(data))),
            'mean_val': float(np.nanmean(data)),
            'shape': data.shape,
        }
    except Exception as e:
        return {'exists': True, 'error': str(e)}
