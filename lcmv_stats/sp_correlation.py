# sp_correlation.py
"""
Correlation analysis for spectral fidelity metrics.

Standalone module for computing Pearson and Spearman correlations between
neural signals. Can be used independently or composed with sp_spectral.py.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr

CORRELATION_METHODS: Tuple[str, ...] = ("pearson", "spearman")


# ── Low-level correlation functions ──────────────────────────────────────────
def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute Pearson correlation coefficient.

    Parameters
    ----------
    x, y : ndarray
        Input arrays. Must be pre-validated (finite, same length).

    Returns
    -------
    float
        Pearson r in [-1, 1].
    """
    r_value, _ = pearsonr(x, y)
    return float(r_value)


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute Spearman rank correlation coefficient.

    Parameters
    ----------
    x, y : ndarray
        Input arrays. Must be pre-validated (finite, same length).

    Returns
    -------
    float
        Spearman rho in [-1, 1].
    """
    rho_value, _ = spearmanr(x, y)
    return float(rho_value)


def correlate(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    """
    Dispatch to Pearson or Spearman correlation.

    Parameters
    ----------
    x, y : ndarray
        Input arrays.
    method : str
        "pearson" (default) or "spearman".

    Returns
    -------
    float
        Correlation coefficient.

    Raises
    ------
    ValueError
        If method is not recognized.
    """
    if method == "pearson":
        return pearson_r(x, y)
    if method == "spearman":
        return spearman_rho(x, y)
    raise ValueError(
        f"Unknown correlation method: {method!r}. "
        f"Use one of {CORRELATION_METHODS}."
    )


# ── High-level correlation wrappers ─────────────────────────────────────────
def compute_spectral_correlation(
    lfp_spectrum: np.ndarray,
    src_spectrum: np.ndarray,
    freqs: np.ndarray,
    step: float,
    lo: float,
    hi: float,
    method: str = "pearson",
) -> float:
    """
    Correlate two epoch-averaged spectra after resampling to fixed-width bins.

    This is a convenience wrapper that composes resampling (from sp_spectral)
    with correlation. For full control, use resample_spectrum + correlate separately.

    Parameters
    ----------
    lfp_spectrum, src_spectrum : ndarray, shape (n_freqs,)
        Epoch-averaged spectra.
    freqs : ndarray, shape (n_freqs,)
        Frequency grid.
    step : float
        Bin width for resampling.
    lo, hi : float
        Frequency range for correlation.
    method : str
        "pearson" or "spearman".

    Returns
    -------
    float
        Correlation coefficient between resampled spectra.

    Notes
    -----
    Requires sp_spectral.resample_spectrum (imported lazily).
    """
    # Import here to keep correlation module standalone
    try:
        from .sp_spectral import resample_spectrum
    except ImportError:  # flat sys.path usage
        from sp_spectral import resample_spectrum

    lfp_resampled = resample_spectrum(lfp_spectrum, freqs, step, lo, hi)
    src_resampled = resample_spectrum(src_spectrum, freqs, step, lo, hi)
    return correlate(lfp_resampled, src_resampled, method=method)


def compute_epoch_correlation(
    lfp_epoch_powers: np.ndarray,
    src_epoch_powers: np.ndarray,
    method: str = "pearson",
) -> float:
    """
    Correlate epoch-wise band power between two signals.

    Parameters
    ----------
    lfp_epoch_powers, src_epoch_powers : ndarray, shape (n_epochs,)
        Band power for each epoch.
    method : str
        "pearson" or "spearman".

    Returns
    -------
    float
        Correlation coefficient across epochs.
    """
    return correlate(lfp_epoch_powers, src_epoch_powers, method=method)