# sp_helpers.py

"""
Data loading and preparation helpers for spectral fidelity analysis.

All dataset-specific configuration (paths, ROIs, source sets) is injected by
the caller. This module contains no implicit global state and no sibling-module
imports at module level.

Example usage:
    from pathlib import Path
    import numpy as np
    
    # Define your configuration in the notebook
    DATA_DIR = Path("/path/to/data")
    BAND_DEFS = {"Theta": (4.0, 8.0), "Alpha": (8.0, 12.0)}
    ROIS_REAL = ["R1", "R2", "L1", "L2"]
    SOURCE_SETS = {
        "Limbic": {"rois": ROIS_REAL, "prefix": "limbic_", "motor": False},
        "Motor": {"rois": ["M1", "M2"], "prefix": "motor_", "motor": True},
    }
    
    # Use the helpers
    lfp_path = get_lfp_path(DATA_DIR, "gain", "cue")
    data = prepare_data(
        DATA_DIR, "cue", "gain",
        rois_real=ROIS_REAL,
        source_sets=SOURCE_SETS,
        common_freqs=np.arange(1, 100, 0.25),
        load_tensor_fn=your_load_function,
        validate_fn=your_validate_function,
        compute_psd_fn=your_psd_function,
        to_db_fn=your_to_db_function,
        flatten_fn=your_flatten_function,
    )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

logger = logging.getLogger(__name__)


# ── Path helpers (flexible) ──────────────────────────────────────────────────
def get_lfp_path(
    data_dir: Path,
    cond: str,
    et: str,
    lfp_subdir: str = "lfp_{et}",
    lfp_pattern: str = "tensor_lfp_{cond}{sfx}.npz",
) -> Path:
    """
    Build path to an LFP tensor file.
    
    Args:
        data_dir: Root data directory
        cond: Condition name (e.g., "gain", "loss")
        et: Epoch type (e.g., "cue", "rest")
        lfp_subdir: Subdirectory pattern (default: "lfp_{et}")
        lfp_pattern: Filename pattern (default: "tensor_lfp_{cond}{sfx}.npz")
    
    Returns:
        Full path to the LFP file
    """
    sfx = "" if et == "cue" else "_rest"
    subdir = lfp_subdir.format(et=et)
    filename = lfp_pattern.format(cond=cond, sfx=sfx, et=et)
    return data_dir / subdir / filename


def get_tensor_path(
    data_dir: Path,
    ss: str,
    cond: str,
    tag: str,
    et: str,
    source_sets: Dict[str, Dict[str, Any]],
    tensor_subdir: str = "src_{et}_{motor}cumulative",
    tensor_pattern: str = "{prefix}{cond}_{tag}_custom_epochs_fem_native.npz",
) -> Path:
    """
    Build path to a source tensor file.
    
    Args:
        data_dir: Root data directory
        ss: Source set name (must exist in source_sets)
        cond: Condition name
        tag: Filter tag
        et: Epoch type
        source_sets: Configuration dict for each source set
        tensor_subdir: Subdirectory pattern (default: "src_{et}_{motor}cumulative")
        tensor_pattern: Filename pattern
    
    Returns:
        Full path to the tensor file
    
    Raises:
        ValueError: If source set not found in configuration
    """
    if ss not in source_sets:
        raise ValueError(
            f"Source set '{ss}' not found. Available: {list(source_sets.keys())}"
        )
    
    cfg = source_sets[ss]
    motor = "m1_" if cfg.get("motor", False) else ""
    prefix = cfg.get("prefix", "")
    
    subdir = tensor_subdir.format(et=et, motor=motor, ss=ss)
    filename = tensor_pattern.format(
        prefix=prefix, cond=cond, tag=tag.lower(), et=et, ss=ss
    )
    return data_dir / subdir / filename


# ── Band selection ───────────────────────────────────────────────────────────
def get_band(
    band_name: str,
    band_defs: Dict[str, Tuple[float, float]],
) -> Tuple[float, float]:
    """
    Resolve a band name to its (lo, hi) limits.
    
    Args:
        band_name: Name of the frequency band
        band_defs: Dictionary mapping band names to (lo, hi) tuples
    
    Returns:
        (lo, hi) frequency limits in Hz
    
    Raises:
        ValueError: If band name not found
    """
    if band_name not in band_defs:
        raise ValueError(
            f"Unknown band '{band_name}'. Available: {list(band_defs.keys())}"
        )
    return band_defs[band_name]


# ── Data preparation ─────────────────────────────────────────────────────────
def prepare_data(
    data_dir: Path,
    et: str,
    cond: str,
    rois_real: List[str],
    source_sets: Dict[str, Dict[str, Any]],
    common_freqs: Any,
    load_tensor_fn: Callable[[Path], Tuple[Any, float, List[str]]],
    validate_fn: Callable[[Any, str], Any],
    compute_psd_fn: Callable[[Any, float, Any], Any],
    to_db_fn: Callable[[Any], Any],
    flatten_fn: Callable[[Any, Any], Any],
    filter_tags: List[str] | None = None,
    lfp_subdir: str = "lfp_{et}",
    lfp_pattern: str = "tensor_lfp_{cond}{sfx}.npz",
    tensor_subdir: str = "src_{et}_{motor}cumulative",
    tensor_pattern: str = "{prefix}{cond}_{tag}_custom_epochs_fem_native.npz",
) -> Dict[str, Dict[str, Any]] | None:
    """
    Load and prepare LFP and source data for spectral analysis.
    
    All configuration and processing functions are injected by the caller.
    
    Args:
        data_dir: Root data directory
        et: Epoch type ("cue" or "rest")
        cond: Condition name ("gain" or "loss")
        rois_real: List of ROI names to extract from LFP data
        source_sets: Configuration for each source set
        common_freqs: Frequency grid for PSD computation
        load_tensor_fn: Function to load NPZ file → (data, sfreq, roi_names)
        validate_fn: Function to validate array → validated_array
        compute_psd_fn: Function to compute PSD → psd_array
        to_db_fn: Function to convert power to dB → db_array
        flatten_fn: Function to flatten spectrum → flattened_array
        filter_tags: List of filter tags (default: ["1_20Hz"])
        lfp_subdir: LFP subdirectory pattern
        lfp_pattern: LFP filename pattern
        tensor_subdir: Tensor subdirectory pattern
        tensor_pattern: Tensor filename pattern
    
    Returns:
        Dictionary with 'lfp_flat' and 'src_flat' keys, or None if LFP file missing
    """
    if filter_tags is None:
        filter_tags = ["1_20Hz"]
    
    # Load LFP data
    lfp_path = get_lfp_path(data_dir, cond, et, lfp_subdir, lfp_pattern)
    if not lfp_path.exists():
        logger.warning(f"LFP file not found: {lfp_path}")
        return None
    
    logger.info(f"Loading LFP data from {lfp_path}")
    lfp_data, lfp_sfreq, lfp_rois = load_tensor_fn(lfp_path)
    lfp_data = validate_fn(lfp_data, "lfp_data")
    
    # Extract requested ROIs
    lfp_flat = {}
    for roi in rois_real:
        if roi not in lfp_rois:
            logger.warning(f"ROI '{roi}' not found in LFP data, skipping")
            continue
        
        roi_idx = lfp_rois.index(roi)
        roi_data = lfp_data[roi_idx]
        
        # Compute PSD and flatten
        psd = compute_psd_fn(roi_data, lfp_sfreq, common_freqs)
        flat_epochs = []
        for epoch_idx in range(psd.shape[0]):
            db = to_db_fn(psd[epoch_idx])
            flat = flatten_fn(db, common_freqs)
            flat_epochs.append(flat)
        
        lfp_flat[roi] = flat_epochs
    
    # Load source data for each source set and filter tag
    src_flat = {}
    for ss, cfg in source_sets.items():
        for tag in filter_tags:
            tensor_path = get_tensor_path(
                data_dir, ss, cond, tag, et, source_sets,
                tensor_subdir, tensor_pattern
            )
            
            if not tensor_path.exists():
                logger.warning(f"Tensor file not found: {tensor_path}")
                continue
            
            logger.info(f"Loading source data from {tensor_path}")
            src_data, src_sfreq, src_rois = load_tensor_fn(tensor_path)
            src_data = validate_fn(src_data, "src_data")
            
            # Extract requested ROIs
            for roi in cfg.get("rois", []):
                if roi not in src_rois:
                    logger.warning(f"ROI '{roi}' not found in source data, skipping")
                    continue
                
                roi_idx = src_rois.index(roi)
                roi_data = src_data[roi_idx]
                
                # Compute PSD and flatten
                psd = compute_psd_fn(roi_data, src_sfreq, common_freqs)
                flat_epochs = []
                for epoch_idx in range(psd.shape[0]):
                    db = to_db_fn(psd[epoch_idx])
                    flat = flatten_fn(db, common_freqs)
                    flat_epochs.append(flat)
                
                key = (ss, tag, roi)
                src_flat[key] = flat_epochs
    
    return {
        "lfp_flat": lfp_flat,
        "src_flat": src_flat,
        "common_freqs": common_freqs,
    }