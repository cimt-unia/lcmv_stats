# sp_validate.py

"""
Standalone validation helpers for spectral fidelity analysis.
Use these in your pipeline to validate data BEFORE passing it to sp_correlation.
"""
from __future__ import annotations

import logging
from typing import Dict, Final, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
MIN_CORRELATION_SAMPLES: Final[int] = 3
CORRELATION_BOUND_TOLERANCE: Final[float] = 1e-12
NEAR_CONSTANT_THRESHOLD: Final[float] = 1e-13


# ── Array and scalar validation ──────────────────────────────────────────────
def as_finite_array(arr: object, name: str) -> np.ndarray:
    """Convert input to a real float array and reject NaN/Inf."""
    if np.iscomplexobj(arr):
        raise ValueError(f"{name} must be real-valued.")
    out = np.asarray(arr, dtype=float)
    if out.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return out


def require_1d_finite(arr: object, name: str) -> np.ndarray:
    """Validate that arr is a non-empty, finite, 1-D real array."""
    out = as_finite_array(arr, name)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array.")
    return out


def require_2d_finite(arr: object, name: str) -> np.ndarray:
    """Validate that arr is a non-empty, finite, 2-D real array."""
    out = as_finite_array(arr, name)
    if out.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array.")
    return out


def require_freq_grid(freqs: object, name: str) -> np.ndarray:
    """Validate a strictly increasing positive frequency grid."""
    freqs = require_1d_finite(freqs, name)
    if freqs.size < 2:
        raise ValueError(f"{name} must contain at least two frequencies.")
    if np.any(freqs <= 0.0):
        raise ValueError(f"{name} must contain only positive frequencies.")
    if np.any(np.diff(freqs) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing.")
    return freqs


# ── Correlation validation ───────────────────────────────────────────────────
def _vector_stats(values: np.ndarray) -> Dict[str, float]:
    """Dispersion statistics that decide whether a correlation is defined."""
    mean_abs = float(abs(np.mean(values)))
    std = float(np.std(values))
    span = float(np.max(values) - np.min(values))
    return {
        "n": float(values.size),
        "span": span,
        "std": std,
        "mean_abs": mean_abs,
        "rel_std": std / max(1.0, mean_abs),
    }


def validate_correlation_inputs(
    x: np.ndarray, y: np.ndarray, x_name: str = "x", y_name: str = "y"
) -> Tuple[np.ndarray, np.ndarray]:
    """Enforce correlation preconditions (length, variance, finiteness)."""
    x_arr = require_1d_finite(x, x_name)
    y_arr = require_1d_finite(y, y_name)

    if x_arr.size != y_arr.size:
        raise ValueError(f"{x_name} and {y_name} must have the same length.")
    if x_arr.size < MIN_CORRELATION_SAMPLES:
        raise ValueError(f"Correlation needs at least {MIN_CORRELATION_SAMPLES} samples.")

    for name, values in ((x_name, x_arr), (y_name, y_arr)):
        stats = _vector_stats(values)
        if stats["span"] <= 0.0:
            raise ValueError(f"{name} has zero variance.")
        if stats["rel_std"] < NEAR_CONSTANT_THRESHOLD:
            raise ValueError(f"{name} is near-constant.")

    return x_arr, y_arr