"""
Tensor loading with explicit single-subject and multi-subject paths.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _load_tensor_file(file_path: Path) -> Tuple[np.ndarray, float, list[str]]:
    """
    Low-level NPZ loader. Returns raw data (3D or 4D), sfreq, roi_names.
    
    This is internal; use load_single_subject or load_multi_subject.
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
    
    # Determine which axis contains ROIs
    # 3D: (n_rois, n_epochs, n_samples) -> axis 0
    # 4D: (n_subjects, n_rois, n_epochs, n_samples) -> axis 1
    expected_roi_count = data.shape[0] if data.ndim == 3 else data.shape[1]
    
    if len(roi_names) != expected_roi_count:
        raise ValueError(
            f"ROI count mismatch: {len(roi_names)} names vs {expected_roi_count} ROIs "
            f"along axis {'0' if data.ndim == 3 else '1'} (shape: {data.shape})"
        )
    
    return data, sfreq, roi_names


def load_single_subject(
    file_path: Path,
    subject_idx: int
) -> Tuple[np.ndarray, float, list[str]]:
    """
    Load one subject's data from a multi-subject tensor.
    
    Parameters
    ----------
    file_path : Path
        Path to the .npz file.
    subject_idx : int
        Zero-based subject index. Use -1 for last subject.
    
    Returns
    -------
    data : ndarray, shape (n_rois, n_epochs, n_samples)
        Always 3D.
    sfreq : float
        Sampling frequency in Hz.
    roi_names : list[str]
        ROI labels.
    
    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If data is not 4D, or subject_idx is out of range.
    """
    data, sfreq, roi_names = _load_tensor_file(file_path)
    
    if data.ndim != 4:
        raise ValueError(
            f"load_single_subject expects 4D multi-subject data, "
            f"got {data.ndim}D with shape {data.shape}. "
            f"Use load_multi_subject for single-subject files."
        )
    
    n_subjects = data.shape[0]
    resolved = subject_idx if subject_idx >= 0 else n_subjects + subject_idx
    
    if not 0 <= resolved < n_subjects:
        raise ValueError(
            f"subject_idx={subject_idx} out of range for {n_subjects} subjects "
            f"(valid: 0..{n_subjects - 1} or {-n_subjects}..-1)"
        )
    
    logger.debug(
        "Loaded subject %d/%d from %s",
        resolved + 1, n_subjects, file_path
    )
    
    return data[resolved], sfreq, roi_names


def load_multi_subject(
    file_path: Path
) -> Tuple[np.ndarray, float, list[str]]:
    """
    Load all subjects' data. Promotes 3D files to 4D for uniform return type.
    
    Parameters
    ----------
    file_path : Path
        Path to the .npz file.
    
    Returns
    -------
    data : ndarray, shape (n_subjects, n_rois, n_epochs, n_samples)
        Always 4D. Single-subject files get n_subjects=1.
    sfreq : float
        Sampling frequency in Hz.
    roi_names : list[str]
        ROI labels.
    
    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If data is not 3D or 4D.
    """
    data, sfreq, roi_names = _load_tensor_file(file_path)
    
    if data.ndim == 3:
        logger.debug("Promoting 3D tensor to 4D (n_subjects=1)")
        data = data[np.newaxis, ...]
    
    logger.debug(
        "Loaded %d subjects from %s",
        data.shape[0], file_path
    )
    
    return data, sfreq, roi_names


def load_src_tensor(
    file_path: Path,
    subject_idx: int | None = None
) -> Tuple[np.ndarray, float, list[str]]:
    """
    Convenience wrapper. Routes to load_single_subject or load_multi_subject.
    
    Parameters
    ----------
    file_path : Path
        Path to the .npz file.
    subject_idx : int | None
        If None, load all subjects (always 4D).
        If an integer, load that subject (always 3D).
    
    Returns
    -------
    data : ndarray
        4D if subject_idx is None, else 3D.
    sfreq : float
        Sampling frequency in Hz.
    roi_names : list[str]
        ROI labels.
    """
    if subject_idx is None:
        return load_multi_subject(file_path)
    return load_single_subject(file_path, subject_idx)