# 05_cimt_atlas_pipeline.py
#
# Tutorial 5 — cimt_*: CIMT-atlas analyses (448-ROI tensors ONLY).
#
# IMPORTANT: cimt_* is for tensors whose roi_names are CIMT ATLAS names
# (e.g. 'CAU-DA-lh', 'M1-lh', ...). Custom-ROI tensors like ['R1','L_M1']
# belong to sp_* / tx_* — atlas filters will match 0 ROIs on them.
#
# Modules:
#   cimt_foundation — primitives (atlas, tensor I/O, WPLI/GPDC, ML features)
#   cimt_analysis   — composed analyses (compare_tensors, ML datasets, TFA)
#   cimt_viz        — plotting
#
# Tensor contract is the same as everywhere else:
#   4D: (n_subjects, n_rois, n_epochs, n_times)
#   keys: data, sfreq, roi_names (+ optional subject_ids)
#
# This tutorial builds a SYNTHETIC atlas tensor so it runs anywhere.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lcmv_stats import cimt_analysis as ca          # noqa: E402
from lcmv_stats import cimt_foundation as cf        # noqa: E402
from lcmv_stats import cimt_viz                     # noqa: E402

OUT = Path(__file__).parent / "_demo_data"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Pick real CIMT atlas ROI names (requires lcmv_xtra installed)
# ---------------------------------------------------------------------------
labels = cf.get_cimt_labels()
print("atlas size:", labels.shape)
print(labels.columns.tolist())

# a small motor/prefrontal subset — atlas roi_names look like 'L_4_ROI'.
# On real data prefer select_network*() filters or your own roi_names= list.
ROI_NAMES = [
    "L_4_ROI", "R_4_ROI",                         # primary motor
    "L_6ma_ROI", "R_6ma_ROI",                     # premotor
    "L_FEF_ROI", "R_FEF_ROI",                     # frontal eye fields
]
# verify names exist in the atlas
idx = [cf.get_roi_index(n) for n in ROI_NAMES]
print("atlas indices:", idx)

# ---------------------------------------------------------------------------
# 2. Synthesize two condition tensors (S, R, E, T)
#    Two ROIs share an oscillation -> non-zero WPLI edge to detect.
# ---------------------------------------------------------------------------
SFREQ = 250.0
N_SUBJ, N_EPOCHS, N_TIMES = 8, 25, 501             # 2 s epochs
t = np.arange(N_TIMES) / SFREQ
kernel = np.exp(-t / 0.05)
kernel /= kernel.sum()

def smooth_noise(r, n):
    return np.convolve(r.standard_normal(n), kernel, mode="same")

def synth_condition(seed, coupling):
    """coupling>0 injects a shared 15 Hz rhythm into ROI pair (0,1)."""
    r = np.random.default_rng(seed)
    rhythm = np.sin(2 * np.pi * 15 * t)
    data = np.zeros((N_SUBJ, len(ROI_NAMES), N_EPOCHS, N_TIMES), np.float32)
    subj_ids = np.array([f"sub-{i:02d}" for i in range(N_SUBJ)], dtype=object)
    for s in range(N_SUBJ):
        for roi in range(len(ROI_NAMES)):
            for ep in range(N_EPOCHS):
                x = smooth_noise(r, N_TIMES)
                if coupling and roi in (0, 1):
                    x = x + coupling * rhythm * (1 + 0.2 * r.standard_normal())
                data[s, roi, ep] = x
    return data, subj_ids

gain_data, subj_ids = synth_condition(30, coupling=0.8)
loss_data, _ = synth_condition(31, coupling=0.0)

gain_path = OUT / "demo_cimt_gain.npz"
loss_path = OUT / "demo_cimt_loss.npz"
for path, arr in [(gain_path, gain_data), (loss_path, loss_data)]:
    np.savez_compressed(path, data=arr, sfreq=SFREQ,
                        roi_names=np.array(ROI_NAMES),  # unicode dtype, NOT object
                        subject_ids=subj_ids)
    print("wrote", path.name, arr.shape)

# ---------------------------------------------------------------------------
# 3. compare_tensors — the end-to-end WPLI pipeline
#    per-subject connectivity -> edge-wise paired permutation -> Cohen's d
# ---------------------------------------------------------------------------
result = ca.compare_tensors(
    gain_path, loss_path,
    roi_names=ROI_NAMES,               # explicit names -> tensor positions
    band="low_beta",                   # key of cf.get_connectivity_bands()
    n_permutations=200,                # raise to 5000+ for publication
)
print("\nmetadata:", result["metadata"])
gs = result["group_summary"]
print("group_summary keys:", sorted(gs.keys()))
print("edges tested:", len(gs["cohens_d"]))

ca.save_comparison_results(result, OUT / "demo_comparison.npz")

# ---------------------------------------------------------------------------
# 4. Visualize: top edges + a connectivity matrix
# ---------------------------------------------------------------------------
order = np.argsort(-np.abs(gs["cohens_d"]))
top = order[:5]
names = gs["roi_names"]
print("\ntop |d| edges:")
for i in top:
    a, b = gs["edge_indices"][i]
    print(f"  {names[a]} -> {names[b]}   d={gs['cohens_d'][i]:+.2f}   "
          f"p={gs['p_val'][i]:.3f}")

# mean connectivity matrix of condition A, subject 0
mats = result["per_subject"]["data_a"]          # (n_subj, n_edges)
n = len(ROI_NAMES)
mat = np.zeros((n, n))
mat[gs["edge_indices"][:, 0], gs["edge_indices"][:, 1]] = mats[0]
mat = mat + mat.T
cimt_viz.plot_connectivity_matrix(mat, ROI_NAMES, band="low_beta",
                                  condition="gain", title="demo")

# ---------------------------------------------------------------------------
# 5. ML features — band power -> sklearn-ready matrix
# ---------------------------------------------------------------------------
ds = ca.prepare_ml_dataset(gain_path, loss_path, roi_names=ROI_NAMES)
X, y, subj = ca.flatten_for_sklearn(ds)
print("\nML dataset: X", X.shape, " labels", np.bincount(y),
      " subjects", len(np.unique(subj)))
# X columns = roi x band; y aligned per-subject [A..., B...] — verified order

# ---------------------------------------------------------------------------
# 6. atlas helpers you'll actually use on full 448-ROI tensors
# ---------------------------------------------------------------------------
names = cf.select_network_names(
    functional_systems=["Motor", "BasalGanglia", "Frontoparietal"])
print("\nmotor network:", len(names), "ROIs")
print("available systems:", list(cf.get_available_systems())[:5], "...")

# on a tensor, resolve selection to POSITIONS (names -> axis indices)
pos = cf.select_roi_positions(
    [str(n) for n in np.load(gain_path)["roi_names"]],
    roi_names=ROI_NAMES,
)
print("positions of selected ROIs:", pos)

print("\nDone. On real CIMT tensors: roi_names come from the atlas CSV,")
print("use functional_systems=/sub_systems=/hemisphere= instead of roi_names=.")
