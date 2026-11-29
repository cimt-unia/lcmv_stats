# 01_tensor_contract.py
#
# Tutorial 1 — the tensor contract every lcmv_stats module agrees on.
#
# All analysis modules consume precomputed .npz tensors. Epoching and
# beamforming happen UPSTREAM (lcmv_xtra); this library only reads tensors.
#
#   4D: (n_subjects, n_rois, n_epochs, n_times)   — multi-subject
#   3D: (n_rois, n_epochs, n_times)               — single subject
#
#   required keys: data, sfreq, roi_names
#   optional keys: subject_ids, n_epochs, n_rois, forward_model, ...
#
# roi_names are POSITIONS on the ROI axis — select ROIs by name, never
# by atlas index.

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lcmv_stats import tx_analysis, sp_load_tensor  # noqa: E402

OUT = Path(__file__).parent / "_demo_data"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(0)
SFREQ = 250.0
N_ROIS, N_EPOCHS, N_TIMES = 4, 20, 251          # ~1 s epochs

# ---------------------------------------------------------------------------
# 1. Build a synthetic multi-subject tensor and save it
# ---------------------------------------------------------------------------
roi_names = ["R1", "R2", "L1", "L2"]
subject_ids = np.array(["sub-01", "sub-02", "sub-03"], dtype=object)

# smooth pink-ish noise: filtered white noise looks more EEG-like
t = np.arange(N_TIMES) / SFREQ
data = np.zeros((3, N_ROIS, N_EPOCHS, N_TIMES), dtype=np.float32)
for s in range(3):
    for r in range(N_ROIS):
        for e in range(N_EPOCHS):
            noise = rng.standard_normal(N_TIMES)
            # simple exponential smoothing -> 1/f-ish spectrum
            kernel = np.exp(-t / 0.05)
            kernel /= kernel.sum()
            data[s, r, e] = np.convolve(noise, kernel, mode="same")

tensor_path = OUT / "demo_tensor_gain.npz"
np.savez_compressed(
    tensor_path,
    data=data,
    sfreq=SFREQ,
    roi_names=np.array(roi_names),  # unicode dtype, NOT object
    subject_ids=subject_ids,
)
print("wrote", tensor_path)

# ---------------------------------------------------------------------------
# 2. Inspect it — the same keys you will see on real lcmv_xtra output
# ---------------------------------------------------------------------------
with np.load(tensor_path, allow_pickle=True) as z:
    for k in z.files:
        v = z[k]
        print(f"  {k:12s} shape={getattr(v, 'shape', v)}  dtype={v.dtype}")

# ---------------------------------------------------------------------------
# 3. Load it — two loaders, same contract
# ---------------------------------------------------------------------------
# tx_analysis: whole tensor at once -> (n_rois, n_epochs, n_times)
#              (takes subject 0 when the tensor is 4D)
data3d, sf, rois = tx_analysis.load_tensor_batch(tensor_path)
print("\ntx_analysis.load_tensor_batch:", data3d.shape, "sfreq", sf, "rois", rois)

# tx_analysis: single ROI -> (n_epochs, n_times)
epochs, _ = tx_analysis.load_tensor(tensor_path, "R1")
print("tx_analysis.load_tensor('R1'):", epochs.shape)

# sp_load_tensor: keeps subject axis -> (n_subjects, n_rois, n_epochs, n_times)
data4d, sf2, rois2 = sp_load_tensor.load_src_tensor(tensor_path)
print("sp_load_tensor.load_src_tensor:", data4d.shape, "sfreq", sf2)

# ---------------------------------------------------------------------------
# 4. Single-subject variant: a 3D tensor is just (R, E, T)
# ---------------------------------------------------------------------------
single_path = OUT / "demo_tensor_single.npz"
np.savez_compressed(
    single_path,
    data=data[0],                       # drop subject axis -> (R, E, T)
    sfreq=SFREQ,
    roi_names=np.array(roi_names),  # unicode dtype, NOT object
)
d3, sf3, r3 = tx_analysis.load_tensor_batch(single_path)
print("\n3D tensor loads identically:", d3.shape, "sfreq", sf3)

print("\nDone. Every lcmv_stats module consumes THIS format.")
