# 03_tx_analysis_spectral_correlation.py
#
# Tutorial 3 — tx_analysis: open tensors, correlate spectra per band.
#
# tx_analysis handles the .npz tensors produced AFTER source estimation:
#
#   load_tensor(path, roi)      -> (n_epochs, n_times) for one ROI
#   load_tensor_batch(path)     -> (n_rois, n_epochs, n_times) + sfreq + names
#   band_correlation(...)       -> {"r_mean", "r_epoch"} inside ANY band
#
# The analysis band is selectable — nothing is hard-coded to theta.
#
# Inputs to band_correlation are FLATTENED dB spectra of shape
# (n_epochs, n_freqs): the 1/f background is removed first so the
# correlation reflects oscillatory structure, not spectral tilt.

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lcmv_stats import tx_analysis, tx_eeg  # noqa: E402

OUT = Path(__file__).parent / "_demo_data"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(2)
SFREQ = 250.0
N_ROIS, N_EPOCHS, N_TIMES = 4, 30, 251
ROI_NAMES = ["R1", "R2", "L1", "L2"]
FREQ_GRID = np.linspace(1.0, 100.0, 397)      # must span the flatten fit range

# ---------------------------------------------------------------------------
# 1. Synthesize two condition tensors (Gain / Loss) with a shared rhythm
# ---------------------------------------------------------------------------
def synth_tensor(seed, shared_strength=0.0):
    """(R, E, T) tensor; ROIs share a common 10 Hz component when strength>0."""
    r = np.random.default_rng(seed)
    t = np.arange(N_TIMES) / SFREQ
    shared = np.sin(2 * np.pi * 10 * t)         # common alpha rhythm
    data = np.zeros((N_ROIS, N_EPOCHS, N_TIMES))
    for roi in range(N_ROIS):
        for ep in range(N_EPOCHS):
            noise = r.standard_normal(N_TIMES)
            kernel = np.exp(-t / 0.05)
            kernel /= kernel.sum()
            data[roi, ep] = np.convolve(noise, kernel, mode="same")
            data[roi, ep] += shared_strength * shared * (1 + 0.1 * r.standard_normal())
    return data.astype(np.float32)

gain_path = OUT / "demo_gain.npz"
loss_path = OUT / "demo_loss.npz"
for path, arr in [(gain_path, synth_tensor(10, 0.0)),
                  (loss_path, synth_tensor(11, 1.0))]:
    np.savez_compressed(path, data=arr, sfreq=SFREQ,
                        roi_names=np.array(ROI_NAMES))  # unicode dtype, NOT object
    print("wrote", path.name, arr.shape)

# ---------------------------------------------------------------------------
# 2. Tensor -> flattened spectra (the input band_correlation expects)
# ---------------------------------------------------------------------------
def roi_flat_spectra(path, roi_idx):
    """(E, T) epochs -> (E, n_freqs) flattened dB spectra."""
    data, sfreq, names = tx_analysis.load_tensor_batch(path)
    epochs = data[roi_idx]                                  # (E, T)
    p = tx_eeg.derive_psd_params(sfreq, epochs.shape[-1])
    psd = tx_eeg.compute_psd(epochs, sfreq, FREQ_GRID,
                             nperseg=p.nperseg, noverlap=p.noverlap,
                             nfft=p.nfft)                   # (E, F)
    db = tx_eeg.to_db(psd)
    flat = tx_eeg.flatten_spectra_fullgrid(db, FREQ_GRID)   # remove 1/f
    return flat

# ---------------------------------------------------------------------------
# 3. Correlate per band — pick ANY band, not just theta
# ---------------------------------------------------------------------------
BANDS = {
    "delta (1-4)":   (1.0, 4.0),
    "theta (4-8)":   (4.0, 8.0),
    "alpha (8-13)":  (8.0, 13.0),
    "beta  (13-30)": (13.0, 30.0),
    "broad (1-40)":  (1.0, 40.0),
}

for roi_name in ROI_NAMES[:2]:
    i = ROI_NAMES.index(roi_name)
    fg = roi_flat_spectra(gain_path, i)
    fl = roi_flat_spectra(loss_path, i)
    n = min(fg.shape[0], fl.shape[0])          # epoch counts must match
    fg, fl = fg[:n], fl[:n]

    print(f"\n{roi_name} — Gain vs Loss flattened-spectrum correlation:")
    for bname, band in BANDS.items():
        r = tx_analysis.band_correlation(fg, fl, FREQ_GRID, band)
        print(f"  {bname:15s}  r_mean={r['r_mean']:+.3f}   r_epoch={r['r_epoch']:+.3f}")

# r_mean  : correlation of the epoch-AVERAGED band curves
# r_epoch : mean per-epoch correlation inside the band
# theta_correlation() is the same thing pinned to (4, 8):
r_theta = tx_analysis.theta_correlation(fg, fl, FREQ_GRID)
print("\ntheta_correlation wrapper:", r_theta)

print("\nDone. Swap in real tensors; band is your choice.")
