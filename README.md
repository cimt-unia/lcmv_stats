# lcmv_stats

**Tensor-native statistical analysis for LCMV source-reconstructed HD-EEG.**

`lcmv_stats` is the analytical companion to
**[lcmv_xtra](https://github.com/cimt-unia/lcmv_xtra)**. It does no beamforming
and no epoching — it consumes standardized `.npz` tensors produced *after*
source estimation and answers three questions:

| Family | Question it answers | Input tensors |
|---|---|---|
| `sp_*` | How well do source ROIs reproduce the LFP spectrum? | **custom-ROI** tensors |
| `cimt_*` | Which atlas connections differ between conditions? Which features classify groups? | **CIMT 448-ROI atlas** tensors |
| `tx_*` | Which EEG epochs are toxic (reject before beamforming)? How do spectra correlate per band? | MNE epochs + tensors |

## Tensor contract

All tensor-consuming modules agree on one format:

```
4D: (n_subjects, n_rois, n_epochs, n_times)   — multi-subject
3D: (n_rois, n_epochs, n_times)               — single subject

.npz keys: data, sfreq, roi_names   (+ optional subject_ids, n_epochs, ...)
```

`roi_names` are **positions** on the ROI axis — match them by name, never by
atlas index. Epoching happens outside the library; `cimt_foundation.epoch_tensor`
is provided for the one case where you need it (continuous → epoched).

## Module map

### `sp_*` — spectral fidelity (custom tensors)

LFP-vs-source comparison pipeline: Welch PSD → aperiodic (1/f) flattening →
band-power metrics → themed plots → self-contained HTML report.

| Module | Role |
|---|---|
| `sp_load_tensor` | `.npz` loaders (3D/4D dispatch, subject selection) |
| `sp_validate` | precondition checks (finite, grids, correlation inputs) |
| `sp_spectral` | `compute_epoch_psd`, `flatten_spectrum`, `resample_spectrum`, `compute_band_power` |
| `sp_correlation` | Pearson/Spearman wrappers, spectral & epoch correlation |
| `sp_helpers` | `prepare_data` orchestrator (paths → load → PSD → flatten) |
| `sp_theme` / `sp_viz` | themes + all figures (bars, PSD shapes, heatmaps, scatter) |
| `sp_report` | `Report` → single offline HTML file (WebP figures, dark mode, print CSS) |

### `cimt_*` — CIMT atlas analyses (448-ROI tensors)

| Module | Role |
|---|---|
| `cimt_foundation` | primitives: atlas access (`select_network`, `select_network_names`), tensor I/O (`load_tensor`, `align_subjects`), ROI position resolvers, `epoch_tensor`, connectivity (`compute_connectivity_matrix`, `extract_wpli_features`, `extract_gpdc_features`, `run_edgewise_permutation`), band-power features |
| `cimt_analysis` | composed analyses: `compare_tensors`, `prepare_ml_dataset`, `flatten_for_sklearn`, group spectrograms, `create_directed_effect_map` |
| `cimt_viz` | connectivity heatmaps, PSD comparisons, spectrograms, top-edge plots, cluster-test figures |

Atlas indices (0–447) live in the labels CSV shipped inside `lcmv_xtra`
(`data/cimt_atlas/cimt_atlas_labels.csv`). For **custom-ROI tensors** select ROIs
by explicit `roi_names`; atlas filters only match tensors whose `roi_names`
carry atlas names.

### `tx_*` — toxic epochs + tensor correlation

| Module | Role |
|---|---|
| `tx_eeg` | sensor-space, **before** source estimation: MNE epoch loading, bad-epoch masking, spectral core, and the 4 toxic-epoch features (`eeg_jump_ratio_max`, `eeg_kurt_ch_max`, `eeg_flatline_frac`, `eeg_band_snr` — band selectable via `signal_band`) |
| `tx_analysis` | tensor I/O (`load_tensor`, `load_tensor_batch`), `band_correlation` (arbitrary band, not just theta), and report plots incl. before/after rejection impact |

## Installation

```bash
pip install git+https://github.com/cimt-unia/lcmv_stats.git
```

Requires `lcmv_xtra` (pulled automatically) for the CIMT atlas labels.

For notebook use without installing, put the `lcmv_stats/` directory itself on
`sys.path` — every module also supports flat imports:

```python
import sys
sys.path.insert(0, "path/to/lcmv_stats")
import sp_viz          # flat style (legacy notebooks)
# or
import lcmv_stats.sp_viz   # package style
```

## Quick start

```python
from lcmv_stats import sp_helpers, sp_viz, sp_report, tx_analysis, cimt_analysis

# 1. EEG side (before beamforming): score epochs for toxic artifacts
df = tx_eeg.build_feature_dataframe("epochs-epo.fif", freq_grid, fit_band=(1, 45))

# 2. Tensor side (after source estimation)
data = sp_load_tensor.load_src_tensor("tensor_gain.npz")
res = sp_helpers.prepare_data(...)          # LFP vs source spectra
fig = sp_viz.plot_metric_bars(metrics_df)   # themed figures
sp_report.Report("results").save("report.html")

# 3. Band-selectable correlation on tensors
r = tx_analysis.band_correlation(lfp_flat, src_flat, freqs, band=(13, 30))
```

See `notebooks/` for runnable tutorials (all synthetic data, no dataset needed):

| Script | Covers |
|---|---|
| `01_tensor_contract.py` | tensor format, loaders, 3D vs 4D |
| `02_tx_eeg_toxic_epochs.py` | toxic-epoch features on a synthetic `.fif` |
| `03_tx_analysis_band_correlation.py` | `band_correlation` across selectable bands |
| `04_sp_spectral_core.py` | PSD → 1/f flatten → band metrics |
| `05_cimt_atlas_pipeline.py` | CIMT-atlas tensors: WPLI stats, ML dataset, viz |

## Repository layout

```
lcmv_stats-main/
├── pyproject.toml
├── README.md
├── lcmv_stats/          # the package (13 modules)
└── notebooks/           # 01–05 tutorial scripts (synthetic data)
```
