# 04_sp_spectral_core.py
#
# Tutorial 4 — sp_*: spectral-fidelity pipeline for CUSTOM-ROI tensors.
#
# sp_* answers: "how well do source-reconstructed ROIs reproduce the
# ground-truth (LFP) spectrum?" It consumes the same tensor contract as
# tx_* (see 01_tensor_contract.py) but works on custom ROI names —
# no atlas required.
#
# Pipeline: load -> validate -> Welch PSD -> 1/f flatten -> band metrics
#           -> themed plots -> self-contained HTML report.
#
# This tutorial covers the DSP core; the full orchestrated pipeline is
# sp_helpers.prepare_data + sp_viz + sp_report (see their docstrings).

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lcmv_stats import sp_load_tensor, sp_spectral, sp_validate  # noqa: E402

OUT = Path(__file__).parent / "_demo_data"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(3)
SFREQ = 250.0
N_EPOCHS, N_TIMES = 40, 251
FREQS = np.linspace(1.0, 45.0, 176)

# ---------------------------------------------------------------------------
# 1. Synthesize two "signals" to compare: LFP ground truth vs source ROI
#    (in reality these come from two .npz tensors)
# ---------------------------------------------------------------------------
t = np.arange(N_TIMES) / SFREQ
kernel = np.exp(-t / 0.05)
kernel /= kernel.sum()

def pink_noise(n, seed):
    r = np.random.default_rng(seed)
    return np.array([np.convolve(r.standard_normal(n), kernel, mode="same")
                     for _ in range(N_EPOCHS)])

lfp_epochs = pink_noise(N_TIMES, 20)                     # (E, T)
# source = LFP + independent noise -> imperfect but correlated reconstruction
src_epochs = lfp_epochs + 0.5 * pink_noise(N_TIMES, 21)

# ---------------------------------------------------------------------------
# 2. Welch PSD on the common frequency grid
# ---------------------------------------------------------------------------
psd_params = dict()   # sp_spectral fixes its own Welch params internally
lfp_psd = sp_spectral.compute_epoch_psd(lfp_epochs, SFREQ, FREQS)
src_psd = sp_spectral.compute_epoch_psd(src_epochs, SFREQ, FREQS)
print("psd shape:", lfp_psd.shape)                      # (n_epochs, n_freqs)

lfp_db = sp_spectral.to_db(lfp_psd)
src_db = sp_spectral.to_db(src_psd)

# ---------------------------------------------------------------------------
# 3. Aperiodic (1/f) flattening — the scientifically important step
#
#    flatten_spectrum fits a robust quadratic in log-log space, masking
#    out spectral peaks, and subtracts it. What remains is oscillatory
#    power — the part you actually want to correlate across signals.
# ---------------------------------------------------------------------------
lfp_flat = np.array([sp_spectral.flatten_spectrum(row, FREQS) for row in lfp_db])
src_flat = np.array([sp_spectral.flatten_spectrum(row, FREQS) for row in src_db])

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(FREQS, lfp_db.mean(0), label="LFP dB", lw=1.2)
ax.plot(FREQS, src_db.mean(0), label="source dB", lw=1.2)
ax.plot(FREQS, lfp_flat.mean(0), label="LFP flattened", lw=1.4)
ax.plot(FREQS, src_flat.mean(0), label="source flattened", lw=1.4)
ax.set(xlabel="Hz", ylabel="power", title="Welch PSD -> dB -> 1/f flatten")
ax.legend(); plt.tight_layout()

# ---------------------------------------------------------------------------
# 4. Metrics on flattened spectra
# ---------------------------------------------------------------------------
from lcmv_stats import sp_correlation  # noqa: E402

for lo, hi, name in [(4, 8, "theta"), (8, 13, "alpha"), (13, 30, "beta")]:
    # band power per epoch, then correlate the epoch series
    bp_lfp = sp_spectral.compute_band_power(lfp_flat, FREQS, lo, hi)
    bp_src = sp_spectral.compute_band_power(src_flat, FREQS, lo, hi)
    r = sp_correlation.compute_epoch_correlation(bp_lfp, bp_src)
    print(f"{name:6s} [{lo:2d}-{hi:2d} Hz]  band-power r = {r:+.3f}")

# ---------------------------------------------------------------------------
# 5. Spectral-shape correlation: resample both spectra to fixed bins first
# ---------------------------------------------------------------------------
r_spec = sp_correlation.compute_spectral_correlation(
    lfp_flat.mean(0), src_flat.mean(0), FREQS,
    step=1.0, lo=1.0, hi=45.0,
)
print("\nspectral-shape correlation (flattened, resampled):", f"{r_spec:+.3f}")

print("\nDone. Real pipeline: sp_load_tensor -> sp_helpers.prepare_data")
print("-> metrics DataFrame -> sp_viz figures -> sp_report HTML.")
