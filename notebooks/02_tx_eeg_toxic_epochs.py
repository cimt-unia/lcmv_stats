# 02_tx_eeg_toxic_epochs.py
#
# Tutorial 2 — tx_eeg: toxic-epoch detection, BEFORE source estimation.
#
# Bad EEG epochs (spikes, flatlines, bursts) corrupt the data covariance
# used by the LCMV beamformer. tx_eeg scores every epoch on 4 features so
# you can reject toxic epochs before beamforming — not after.
#
# Input: an MNE Epochs file (.fif) -> (n_epochs, n_channels, n_times).
# Output: a DataFrame with one row per clean epoch.
#
# The analysis band is SELECTABLE via `signal_band` — theta (4-8 Hz) is
# only the default, not a hard-coded constant.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mne  # noqa: E402
from lcmv_stats import tx_eeg  # noqa: E402

OUT = Path(__file__).parent / "_demo_data"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(1)
SFREQ = 250.0
N_EPOCHS, N_CHANNELS, N_TIMES = 60, 8, 500        # 2 s epochs

# ---------------------------------------------------------------------------
# 1. Synthesize a toy EEG epochs file (real data: your own -epo.fif)
# ---------------------------------------------------------------------------
eeg = rng.standard_normal((N_EPOCHS, N_CHANNELS, N_TIMES)) * 20e-6  # ~20 µV

# inject artifacts into a few epochs so the detector has something to find
eeg[5, 0, 200:210] *= 50          # spike burst
eeg[11, :, 100:400] = 0           # flatline segment
eeg[23, 3, :] += 200e-6            # DC offset / drift

info = mne.create_info([f"EEG{i:03d}" for i in range(N_CHANNELS)], SFREQ, "eeg")
epochs = mne.EpochsArray(eeg, info)
fif_path = OUT / "demo_epochs-epo.fif"
epochs.save(fif_path, overwrite=True)
print("wrote", fif_path)

# ---------------------------------------------------------------------------
# 2. Score every epoch — build_feature_dataframe does load -> mask -> features
# ---------------------------------------------------------------------------
freq_grid = np.linspace(1.0, 45.0, 176)

feat_df = tx_eeg.build_feature_dataframe(
    fif_path,
    freq_grid=freq_grid,
    fit_band=(1.0, 45.0),          # band used for the 1/f flattening fit
    signal_band=(4.0, 8.0),        # <-- SELECTABLE: try (13, 30) for beta SNR
    # psd_params=None  -> derived automatically via derive_psd_params()
    # bands=tx_eeg.BandSpec(ref=(14, 40))  -> SNR noise-reference band
)

print("\nfeatures per epoch:")
print(feat_df.describe().T[["mean", "std", "min", "max"]])

# Columns:
#   eeg_jump_ratio_max  max |dx| / median |dx|  -> spike artifacts
#   eeg_kurt_ch_max     max kurtosis over channels -> transient bursts
#   eeg_flatline_frac   fraction of ~zero-derivative samples -> dead segments
#   eeg_band_snr        flattened signal-band peak / reference-band std
#   epoch_index         index into the ORIGINAL epochs file

# ---------------------------------------------------------------------------
# 3. Flag toxic epochs (thresholds are study-specific — tune on your data)
# ---------------------------------------------------------------------------
from scipy.stats import zscore  # noqa: E402

feat_df["z_jump"] = zscore(feat_df["eeg_jump_ratio_max"])
feat_df["z_kurt"] = zscore(feat_df["eeg_kurt_ch_max"])
feat_df["toxic"] = (
    (feat_df["z_jump"].abs() > 3)
    | (feat_df["z_kurt"].abs() > 3)
    | (feat_df["eeg_flatline_frac"] > 0.05)
)
print("\nflagged toxic epochs:", feat_df["toxic"].sum(), "of", len(feat_df))
print("epoch_index of flagged:", feat_df.loc[feat_df["toxic"], "epoch_index"].tolist())

# ---------------------------------------------------------------------------
# 4. Using a different signal band (e.g. beta instead of theta)
# ---------------------------------------------------------------------------
feat_beta = tx_eeg.build_feature_dataframe(
    fif_path, freq_grid=freq_grid, fit_band=(1.0, 45.0), signal_band=(13.0, 30.0)
)
print("\nbeta-band SNR differs from theta-band SNR:",
      not np.allclose(feat_beta["eeg_band_snr"], feat_df["eeg_band_snr"]))

print("\nDone. Reject flagged epochs BEFORE lcmv_xtra source estimation.")
