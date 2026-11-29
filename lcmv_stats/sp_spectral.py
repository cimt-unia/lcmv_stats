# sp_spectral.py
"""
Spectral signal processing for neural time series analysis.

Standalone module for computing power spectral density, flattening 1/f trends,
resampling spectra, and extracting band power. No dependencies on other modules
in this library.
"""
from __future__ import annotations

import warnings
from typing import Tuple

import numpy as np
from scipy import interpolate, signal

# ── Constants ────────────────────────────────────────────────────────────────
DB_FLOOR: float = float(np.finfo(float).tiny)
PSD_WINDOW_SEC: float = 1.0
PSD_OVERLAP: float = 0.5
PSD_ZERO_PAD: int = 4
PSD_DETREND: str = "linear"

N_LOG: int = 64
FLAT_ORDER: int = 2
FLAT_ITERS: int = 3
FLAT_KEEP_PCT: float = 50.0


# ── Power conversion ─────────────────────────────────────────────────────────
def to_db(power: np.ndarray) -> np.ndarray:
    """
    Convert power spectral density to decibels with floor protection.

    Parameters
    ----------
    power : ndarray
        Linear power values. Must be non-negative.

    Returns
    -------
    ndarray
        Power in dB (10 * log10(power)).
    """
    return 10.0 * np.log10(np.maximum(power, DB_FLOOR))


# ── PSD computation ───────────────────────────────────────────────────────────
def compute_epoch_psd(
    epochs: np.ndarray,
    sfreq: float,
    common_freqs: np.ndarray,
) -> np.ndarray:
    """
    Compute Welch PSD and interpolate to a common frequency grid.

    Parameters
    ----------
    epochs : ndarray, shape (n_epochs, n_samples)
        Time series data for each epoch.
    sfreq : float
        Sampling frequency in Hz.
    common_freqs : ndarray
        Target frequency grid for interpolation.

    Returns
    -------
    ndarray, shape (n_epochs, n_freqs)
        Power spectral density interpolated to common_freqs.
    """
    n_samples = epochs.shape[-1]
    nperseg = min(int(round(sfreq * PSD_WINDOW_SEC)), n_samples)
    noverlap = int(nperseg * PSD_OVERLAP) if nperseg < n_samples else 0
    nfft = int(nperseg * PSD_ZERO_PAD)

    f, p = signal.welch(
        epochs,
        fs=sfreq,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=PSD_DETREND,
        axis=-1,
    )
    return interpolate.interp1d(f, p, axis=-1, assume_sorted=True)(common_freqs)


# ── 1/f flattening ───────────────────────────────────────────────────────────
def flatten_spectrum(db_spectrum: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """
    Aperiodic component removal using iterative robust polynomial fitting in log-log space.

    This fits a polynomial to the log-log spectrum while iteratively excluding
    peaks (oscillatory components), leaving only the aperiodic background.

    Parameters
    ----------
    db_spectrum : ndarray, shape (n_freqs,)
        Power spectrum in decibels.
    freqs : ndarray, shape (n_freqs,)
        Frequency grid corresponding to db_spectrum.

    Returns
    -------
    ndarray, shape (n_freqs,)
        Flattened spectrum (original minus fitted aperiodic component).
    """
    log_grid = np.geomspace(freqs[0], freqs[-1], N_LOG)
    y = np.interp(log_grid, freqs, db_spectrum)
    lxg, lxf = np.log10(log_grid), np.log10(freqs)

    mask = np.ones_like(y, dtype=bool)
    coeffs = np.zeros(FLAT_ORDER + 1, dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(FLAT_ITERS):
            if mask.sum() > FLAT_ORDER:
                coeffs = np.polyfit(lxg[mask], y[mask], FLAT_ORDER)
            fit = np.polyval(coeffs, lxg)
            residuals = y - fit
            mask = residuals <= np.percentile(residuals, FLAT_KEEP_PCT)

    return db_spectrum - np.polyval(coeffs, lxf)


# ── Feature extraction ───────────────────────────────────────────────────────
def resample_spectrum(
    spec: np.ndarray,
    freqs: np.ndarray,
    step: float,
    lo: float,
    hi: float,
) -> np.ndarray:
    """
    Resample a spectrum to fixed-width bins within a frequency range.

    Parameters
    ----------
    spec : ndarray
        Spectrum values on the original frequency grid.
    freqs : ndarray
        Original frequency grid.
    step : float
        Bin width in Hz.
    lo, hi : float
        Lower and upper bounds of the frequency range.

    Returns
    -------
    ndarray
        Spectrum resampled to bins at lo, lo+step, lo+2*step, ...
    """
    target_freqs = np.arange(lo, hi + step * 0.5, step)
    target_freqs = target_freqs[target_freqs <= hi]
    return np.interp(target_freqs, freqs, spec)


def compute_band_power(
    flat_spectra: np.ndarray,
    freqs: np.ndarray,
    lo: float,
    hi: float,
) -> np.ndarray:
    """
    Compute mean power within a frequency band for each epoch.

    Parameters
    ----------
    flat_spectra : ndarray, shape (n_epochs, n_freqs)
        Flattened spectra for each epoch.
    freqs : ndarray, shape (n_freqs,)
        Frequency grid.
    lo, hi : float
        Lower and upper bounds of the band.

    Returns
    -------
    ndarray, shape (n_epochs,)
        Mean power within [lo, hi] for each epoch.
    """
    band_mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(band_mask):
        raise ValueError(f"No frequency bins found in range [{lo}, {hi}].")
    return np.mean(flat_spectra[:, band_mask], axis=1)


def average_matched_epoch_spectra(
    lfp_flat_epochs: np.ndarray,
    src_flat_epochs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Average flattened spectra across matched epochs.

    Truncates to the shorter epoch count if they differ.

    Parameters
    ----------
    lfp_flat_epochs : ndarray, shape (n_epochs_lfp, n_freqs)
    src_flat_epochs : ndarray, shape (n_epochs_src, n_freqs)

    Returns
    -------
    lfp_mean, src_mean : ndarray, shape (n_freqs,)
        Epoch-averaged spectra.
    """
    n_epochs = min(lfp_flat_epochs.shape[0], src_flat_epochs.shape[0])
    lfp_mean = np.mean(lfp_flat_epochs[:n_epochs], axis=0)
    src_mean = np.mean(src_flat_epochs[:n_epochs], axis=0)
    return lfp_mean, src_mean