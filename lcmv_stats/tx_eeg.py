# tx_eeg.py

"""Sensor-space EEG toolkit: epoch loading, spectral core, toxic-epoch features.

Runs BEFORE source estimation: scores MNE epochs for artifacts
(jumps, kurtosis, flatlines, low band SNR) so bad epochs can be
rejected prior to LCMV beamforming.

The band used for the SNR feature is selectable via `signal_band`
(default theta 4-8 Hz) — it is not hard-coded.

Tensor-side correlation and reporting plots live in tx_analysis.py;
spectral-fidelity statistics on source tensors live in sp_*.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import pandas as pd
from scipy import interpolate, signal
from scipy.interpolate import interp1d
from scipy.stats import kurtosis, pearsonr

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DB_FLOOR: Final[float] = float(np.finfo(float).tiny)
EPS: Final[float] = 1e-12
FLAT_ORDER: Final[int] = 2
FLAT_ITERS: Final[int] = 3
FLAT_KEEP_PCT: Final[float] = 50.0
MIN_CORR_POINTS: Final[int] = 5
MIN_N_TIMES: Final[int] = 5

FULL_FIT_FREQ_MIN_HZ: Final[float] = 1.0
FULL_FIT_FREQ_MAX_HZ: Final[float] = 100.0
FULL_FIT_N_LOG: Final[int] = 64
FULL_FIT_LOG_GRID: Final[np.ndarray] = np.geomspace(
    FULL_FIT_FREQ_MIN_HZ, FULL_FIT_FREQ_MAX_HZ, FULL_FIT_N_LOG
)

DEFAULT_SIGNAL_BAND: Final[tuple[float, float]] = (4.0, 8.0)  # theta

# ---------------------------------------------------------------------------
# NamedTuples
# ---------------------------------------------------------------------------
class PsdParams(NamedTuple):
    nperseg: int
    noverlap: int
    nfft: int

class BandSpec(NamedTuple):
    ref: tuple[float, float] = (14.0, 40.0)

# ---------------------------------------------------------------------------
# Core Math & Utilities
# ---------------------------------------------------------------------------
def to_db(power: np.ndarray) -> np.ndarray:
    """Convert power to dB with floor."""
    return 10.0 * np.log10(np.maximum(power, DB_FLOOR))

def require_finite(data: np.ndarray, name: str) -> None:
    """Fail-fast check: every sample of `data` must be finite."""
    x = np.asarray(data, dtype=float)
    if x.size == 0 or np.isfinite(x).all():
        return

    if x.ndim == 1:
        bad = np.flatnonzero(~np.isfinite(x))
        raise ValueError(
            f"{name} contains non-finite values at sample indices "
            f"{bad[:20].tolist()}{' ...' if bad.size > 20 else ''} "
            f"({bad.size} of {x.size}). Fix data to keep epoch alignment."
        )

    finite_rows = np.isfinite(x).all(axis=tuple(range(1, x.ndim)))
    bad_rows = np.flatnonzero(~finite_rows)
    raise ValueError(
        f"{name} contains non-finite values in {bad_rows.size} of "
        f"{finite_rows.size} rows; first bad: {bad_rows[:20].tolist()}. "
        f"Fix data to keep epoch alignment."
    )

def safe_pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation ignoring NaNs. NaN if insufficient data."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < MIN_CORR_POINTS:
        return float("nan")

    xc, yc = x[mask], y[mask]
    if np.ptp(xc) == 0 or np.ptp(yc) == 0:
        return float("nan")

    r, _ = pearsonr(xc, yc)
    return float(r)

def batch_correlation(a: np.ndarray, b: np.ndarray, axis: int = 0) -> np.ndarray:
    """safe_pearsonr along an axis for matching 2D arrays.

    axis=0 -> per-column, axis=1 -> per-row.
    """
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Inputs must be matching 2D arrays.")

    a_moved = np.moveaxis(a, axis, -1)
    b_moved = np.moveaxis(b, axis, -1)

    flat_a = a_moved.reshape(-1, a_moved.shape[-1])
    flat_b = b_moved.reshape(-1, b_moved.shape[-1])

    corrs = np.array([safe_pearsonr(x, y) for x, y in zip(flat_a, flat_b)])
    return corrs.reshape(a_moved.shape[:-1])

# ---------------------------------------------------------------------------
# Core Spectral Processing
# ---------------------------------------------------------------------------
def bandpass(epochs: np.ndarray, sfreq: float, band: tuple[float, float]) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter (fail-fast on non-finite input)."""
    lo, hi = band
    nyq = sfreq / 2.0
    if lo <= 0 or hi <= lo or hi >= nyq:
        raise ValueError(
            f"Invalid band ({lo}, {hi}) for sfreq={sfreq}. "
            f"Must satisfy 0 < lo < hi < {nyq}."
        )

    require_finite(epochs, "bandpass input")
    sos = signal.butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
    return signal.sosfiltfilt(sos, epochs, axis=-1)

def compute_psd(
    epochs: np.ndarray, sfreq: float, freq_grid: np.ndarray,
    *, nperseg: int, noverlap: int, nfft: int,
) -> np.ndarray:
    """Welch PSD interpolated onto a specified frequency grid."""
    if sfreq <= 0:
        raise ValueError(f"sfreq must be positive, got {sfreq}")

    x = np.asarray(epochs, dtype=float)
    if x.ndim < 1 or x.shape[-1] < 1:
        raise ValueError(f"epochs must have >= 1 sample; got shape {x.shape}")

    require_finite(x, "compute_psd input epochs")
    grid = np.asarray(freq_grid, dtype=float)

    if grid.ndim != 1 or grid.size < 1 or not np.isfinite(grid).all():
        raise ValueError(f"freq_grid must be a 1D finite array; got shape {grid.shape}")

    rows = x.reshape(-1, x.shape[-1])
    freqs, psd = signal.welch(
        rows, fs=sfreq, window="hann", nperseg=nperseg,
        noverlap=noverlap, nfft=nfft, detrend="linear", axis=-1,
    )

    if grid[0] < freqs[0] - 1e-9 or grid[-1] > freqs[-1] + 1e-9:
        raise ValueError(
            f"freq_grid spans [{grid[0]:g}, {grid[-1]:g}] Hz but Welch resolves "
            f"[{freqs[0]:g}, {freqs[-1]:g}] Hz. Widen nperseg/nfft or shrink grid."
        )

    interp_func = interpolate.interp1d(
        freqs, psd, axis=-1, assume_sorted=True,
        bounds_error=False, fill_value=np.nan,
    )
    return interp_func(grid).reshape(*x.shape[:-1], grid.size)

def _fit_polynomial_background(
    y: np.ndarray, log_x: np.ndarray, include: np.ndarray
) -> np.ndarray:
    """Iteratively fit and return robust polynomial coefficients."""
    coeffs = np.zeros(FLAT_ORDER + 1, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(FLAT_ITERS):
            if include.sum() < FLAT_ORDER + 1:
                break
            coeffs = np.polyfit(log_x[include], y[include], FLAT_ORDER)
            residual = y - np.polyval(coeffs, log_x)
            threshold = np.percentile(residual, FLAT_KEEP_PCT)
            include = residual <= threshold
    return coeffs

def flatten_spectra(db: np.ndarray, freqs: np.ndarray, fit_band: tuple[float, float]) -> np.ndarray:
    """Flatten dB spectra: robust quadratic aperiodic fit inside fit_band.

    Output is defined only on fit_band bins; other bins stay NaN.
    """
    lo, hi = fit_band
    fit_mask = (freqs >= lo) & (freqs <= hi)
    if fit_mask.sum() < FLAT_ORDER + 3:
        raise ValueError(f"fit_band ({lo}, {hi}) has < {FLAT_ORDER + 3} points.")

    n_grid = max(FLAT_ORDER + 3, min(FULL_FIT_N_LOG, int(fit_mask.sum())))
    band_log_grid = np.geomspace(lo, hi, n_grid)
    log_band_grid = np.log10(band_log_grid)
    log_freqs_in_band = np.log10(freqs[fit_mask])

    require_finite(db, "flatten_spectra input")
    original_shape = db.shape[:-1]
    db_flat = db.reshape(-1, db.shape[-1])
    out_flat = np.full_like(db_flat, np.nan, dtype=float)

    for i in range(db_flat.shape[0]):
        y = np.interp(band_log_grid, freqs, db_flat[i])
        coeffs = _fit_polynomial_background(y, log_band_grid, np.ones(y.size, dtype=bool))
        out_flat[i, fit_mask] = db_flat[i, fit_mask] - np.polyval(coeffs, log_freqs_in_band)

    return out_flat.reshape(*original_shape, db.shape[-1])

def flatten_spectra_fullgrid(db: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Flatten dB spectra on the fixed 1-100 Hz log grid (full spectrum)."""
    if freqs.min() > FULL_FIT_FREQ_MIN_HZ + 1e-9:
        raise ValueError(f"freqs must start <= {FULL_FIT_FREQ_MIN_HZ} Hz.")
    if freqs.max() < FULL_FIT_FREQ_MAX_HZ - 1e-9:
        raise ValueError(f"freqs must end >= {FULL_FIT_FREQ_MAX_HZ} Hz.")

    log_x_grid = np.log10(FULL_FIT_LOG_GRID)
    log_x_full = np.log10(freqs)
    require_finite(db, "flatten_spectra_fullgrid input")

    original_shape = db.shape[:-1]
    db_flat = db.reshape(-1, db.shape[-1])
    out_flat = np.full_like(db_flat, np.nan, dtype=float)

    for i in range(db_flat.shape[0]):
        y = np.interp(FULL_FIT_LOG_GRID, freqs, db_flat[i])
        coeffs = _fit_polynomial_background(y, log_x_grid, np.ones(y.size, dtype=bool))
        out_flat[i] = db_flat[i] - np.polyval(coeffs, log_x_full)

    return out_flat.reshape(*original_shape, db.shape[-1])

def _batched_flatten(
    db_all: np.ndarray, fit_mask: np.ndarray, log_f: np.ndarray,
    log_f_fit: np.ndarray,
) -> np.ndarray:
    """Robust quadratic aperiodic removal, batched over epochs (vectorized)."""
    Y = db_all[:, fit_mask]
    V = np.vander(log_f_fit, 3, increasing=True)
    keep = np.ones_like(Y, dtype=bool)
    coefs = np.zeros((Y.shape[0], 3))

    for _ in range(3):
        W = keep.astype(float)
        XtW = np.einsum("fi,rf->rfi", V, W)
        XtWX = np.einsum("rfi,fj->rij", XtW, V) + EPS * np.eye(3)
        XtWY = np.einsum("rfi,rf->ri", XtW, Y)
        coefs = np.linalg.solve(XtWX, XtWY[..., None])[..., 0]
        resid = Y - np.einsum("fi,ri->rf", V, coefs)
        keep = resid <= np.percentile(resid, 50, axis=1, keepdims=True)

    poly_full = (
        coefs[:, 0:1] + coefs[:, 1:2] * log_f[None, :]
        + coefs[:, 2:3] * log_f[None, :] ** 2
    )
    return db_all - poly_full

# ---------------------------------------------------------------------------
# EEG Epoch Loading & Quality Masking
# ---------------------------------------------------------------------------
def derive_psd_params(
    sfreq: float, n_times: int, window_sec: float = 1.0,
    overlap: float = 0.5, zero_pad: int = 4,
) -> PsdParams:
    """Derive Welch PSD parameters from sampling rate and epoch length."""
    if sfreq <= 0:
        raise ValueError(f"sfreq must be positive, got {sfreq}")
    if window_sec <= 0:
        raise ValueError(f"window_sec must be positive, got {window_sec}")
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if zero_pad < 1:
        raise ValueError(f"zero_pad must be >= 1, got {zero_pad}")
    if n_times < MIN_N_TIMES:
        raise ValueError(f"n_times must be >= {MIN_N_TIMES}, got {n_times}")

    nperseg = min(int(round(sfreq * window_sec)), int(n_times))
    if nperseg < 2:
        raise ValueError(f"derived nperseg={nperseg} is degenerate")
    noverlap = int(nperseg * overlap) if nperseg < n_times else 0
    nfft = int(nperseg * zero_pad)
    return PsdParams(nperseg=nperseg, noverlap=noverlap, nfft=nfft)

def _validate_band(band: tuple[float, float], name: str) -> None:
    if len(band) != 2:
        raise ValueError(f"{name} must be a (lo, hi) pair, got {band!r}")
    lo, hi = float(band[0]), float(band[1])
    if not 0.0 < lo < hi:
        raise ValueError(f"{name} must satisfy 0 < lo < hi, got ({lo}, {hi})")

def _validate_grid(freq_grid: np.ndarray) -> None:
    grid = np.asarray(freq_grid, dtype=float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError(f"freq_grid must be 1D with >= 2 points; got {grid.shape}")
    if not np.isfinite(grid).all():
        raise ValueError("freq_grid must be finite")
    if np.any(np.diff(grid) <= 0):
        raise ValueError("freq_grid must be strictly increasing")

def _validate_psd_params(psd_params: PsdParams, n_times: int) -> None:
    p = psd_params
    if not 2 <= p.nperseg <= n_times:
        raise ValueError(f"psd_params.nperseg must be in [2, {n_times}], got {p.nperseg}")
    if not 0 <= p.noverlap < p.nperseg:
        raise ValueError(f"psd_params.noverlap must be in [0, {p.nperseg}), got {p.noverlap}")
    if p.nfft < p.nperseg:
        raise ValueError(f"psd_params.nfft must be >= {p.nperseg}, got {p.nfft}")

def _load_epochs(eeg_path: Path) -> tuple[np.ndarray, float]:
    """Load MNE epochs -> (n_epochs, n_channels, n_times) volts + sfreq."""
    import mne  # Lazy import to avoid hard dependency at module load
    epochs = mne.read_epochs(str(eeg_path), preload=True, verbose="ERROR")
    return np.asarray(epochs.get_data(), dtype=float), float(epochs.info["sfreq"])

def _bad_epoch_mask(eeg_data: np.ndarray) -> np.ndarray:
    """Epochs with non-finite values or any flat channel."""
    bad = ~np.isfinite(eeg_data).all(axis=(1, 2))
    flat = (np.ptp(eeg_data, axis=-1) == 0).any(axis=-1)
    return bad | flat

# ---------------------------------------------------------------------------
# Toxic-Epoch Features (4 minimal essential features)
# ---------------------------------------------------------------------------
def _welch_batch(
    x: np.ndarray, sfreq: float, nperseg: int, noverlap: int, nfft: int
) -> tuple[np.ndarray, np.ndarray]:
    return signal.welch(
        x, fs=sfreq, nperseg=nperseg, noverlap=noverlap, nfft=nfft, axis=-1
    )

def _compute_temporal_features(eeg_data: np.ndarray) -> dict[str, np.ndarray]:
    """Temporal artifact metrics (amplitude-invariant)."""
    x = eeg_data - eeg_data.mean(axis=-1, keepdims=True)
    dx = np.diff(x, axis=-1)
    med_abs_dx = np.median(np.abs(dx), axis=-1) + EPS

    return {
        "eeg_jump_ratio_max": (np.abs(dx).max(axis=-1) / med_abs_dx).max(axis=1),
        "eeg_kurt_ch_max": kurtosis(x, axis=-1).max(axis=1),
        "eeg_flatline_frac": (
            (np.abs(dx) <= 1e-3 * med_abs_dx[:, :, None]).mean(axis=(1, 2))
        ),
    }

def _compute_snr_feature(
    db_mean: np.ndarray, fit_mask: np.ndarray, log_f: np.ndarray,
    log_f_fit: np.ndarray, signal_mask: np.ndarray, ref_mask: np.ndarray,
) -> np.ndarray:
    """Band SNR: max flattened signal-band power / reference-band std."""
    flat_mean = _batched_flatten(db_mean, fit_mask, log_f, log_f_fit)
    sig = flat_mean[:, signal_mask].max(axis=1)
    noise = flat_mean[:, ref_mask].std(axis=1) + EPS
    return sig / noise

def _compute_minimal_features(
    eeg_data: np.ndarray, sfreq: float, freq_grid: np.ndarray,
    fit_band: tuple[float, float], signal_band: tuple[float, float],
    ref_band: tuple[float, float], psd_params: PsdParams,
) -> dict[str, np.ndarray]:
    """Compute the 4 essential toxic-epoch features for all epochs."""
    f_welch, pxx_all = _welch_batch(
        eeg_data, sfreq, psd_params.nperseg, psd_params.noverlap, psd_params.nfft
    )
    psd_all = interp1d(f_welch, pxx_all, axis=-1, assume_sorted=True)(freq_grid)
    db_all = to_db(psd_all)
    db_mean = db_all.mean(axis=1)  # mean over channels -> (n_epochs, n_freqs)

    fit_mask = (freq_grid >= fit_band[0]) & (freq_grid <= fit_band[1])
    log_f = np.log10(np.maximum(freq_grid, 1e-12))
    log_f_fit = log_f[fit_mask]
    signal_mask = (freq_grid >= signal_band[0]) & (freq_grid <= signal_band[1])
    ref_mask = (freq_grid >= ref_band[0]) & (freq_grid <= ref_band[1])

    feats = _compute_temporal_features(eeg_data)
    feats["eeg_band_snr"] = _compute_snr_feature(
        db_mean, fit_mask, log_f, log_f_fit, signal_mask, ref_mask
    )
    return feats

def _validate_build_args(
    freq_grid: np.ndarray, fit_band: tuple[float, float],
    signal_band: tuple[float, float], bands: BandSpec,
) -> None:
    _validate_grid(freq_grid)
    _validate_band(fit_band, "fit_band")
    _validate_band(signal_band, "signal_band")
    _validate_band(bands.ref, "bands.ref")
    if signal_band[0] < fit_band[0] - 1e-9 or signal_band[1] > fit_band[1] + 1e-9:
        raise ValueError(
            f"signal_band {signal_band} must lie inside fit_band {fit_band}"
        )

def _filter_bad_epochs(eeg_data: np.ndarray) -> np.ndarray:
    """Filter bad epochs and log dropped indices."""
    bad = _bad_epoch_mask(eeg_data)
    kept_idx = np.flatnonzero(~bad)
    if bad.any():
        dropped = np.flatnonzero(bad)
        shown = dropped[:20]
        suffix = " ..." if dropped.size > shown.size else ""
        logger.warning(
            "Dropping %d of %d epochs: %s%s",
            dropped.size, eeg_data.shape[0], shown.tolist(), suffix,
        )
    if kept_idx.size == 0:
        raise ValueError("no usable epochs remain after quality filtering")
    return kept_idx

def _build_dataframe(
    feats: dict[str, np.ndarray], kept_idx: np.ndarray
) -> pd.DataFrame:
    """Assemble feature dict into a pandas DataFrame."""
    feature_cols = list(feats.keys())
    array = np.column_stack([feats[k] for k in feature_cols])
    assert array.shape[0] == len(kept_idx), \
        "Feature row count must match kept epochs"
    df = pd.DataFrame(array, columns=feature_cols)
    df["epoch_index"] = kept_idx
    logger.info(
        "Extracted %d features for %d epochs.", len(feature_cols), kept_idx.size
    )
    return df

def build_feature_dataframe(
    eeg_path: Path | str,
    freq_grid: np.ndarray,
    fit_band: tuple[float, float],
    signal_band: tuple[float, float] = DEFAULT_SIGNAL_BAND,
    psd_params: PsdParams | None = None,
    bands: BandSpec = BandSpec(),
) -> pd.DataFrame:
    """
    Load EEG epochs and extract the 4 toxic-epoch features.

    Args:
        eeg_path: MNE Epochs file (.fif).
        freq_grid: Frequency grid for PSD (strictly increasing, <= Nyquist).
        fit_band: (lo, hi) band for aperiodic flattening fit.
        signal_band: (lo, hi) band for the SNR feature
                     (default theta 4-8 Hz; must lie inside fit_band).
        psd_params: Welch parameters; derived via derive_psd_params if None.
        bands: BandSpec — 'ref' is the SNR noise-reference band.

    Returns:
        DataFrame with columns eeg_jump_ratio_max, eeg_kurt_ch_max,
        eeg_flatline_frac, eeg_band_snr, epoch_index.
    """
    _validate_build_args(freq_grid, fit_band, signal_band, bands)

    eeg_path = Path(eeg_path)
    logger.info("Loading EEG epochs: %s", eeg_path.name)
    eeg_data, eeg_sfreq = _load_epochs(eeg_path)

    if eeg_data.ndim != 3:
        raise ValueError(
            f"expected (n_epochs, n_channels, n_times); got {eeg_data.shape}"
        )

    if psd_params is None:
        psd_params = derive_psd_params(eeg_sfreq, eeg_data.shape[-1])
    _validate_psd_params(psd_params, eeg_data.shape[-1])

    if float(np.max(freq_grid)) > eeg_sfreq / 2.0 + 1e-9:
        raise ValueError("freq_grid reaches above Nyquist")

    kept_idx = _filter_bad_epochs(eeg_data)
    eeg_data = eeg_data[kept_idx]

    feats = _compute_minimal_features(
        eeg_data, eeg_sfreq, freq_grid, fit_band, signal_band,
        bands.ref, psd_params,
    )
    return _build_dataframe(feats, kept_idx)
