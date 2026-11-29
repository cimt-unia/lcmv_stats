"""
lcmv_stats: tensor-native statistical analysis for LCMV source-reconstructed EEG.

Companion library to lcmv_xtra. Consumes standardized .npz tensors
(epoched, roi_names, sfreq) — epoching and beamforming happen upstream.

Three module families:

  sp_*   Spectral-fidelity pipeline for custom-ROI tensors
         (LFP vs source comparison -> metrics -> themed plots -> HTML report)

  cimt_* CIMT-atlas analyses for 448-ROI atlas tensors
         cimt_foundation: primitives (atlas, tensor I/O, WPLI/GPDC, ML features)
         cimt_analysis:   composed analyses (compare_tensors, ML datasets, TFA)
         cimt_viz:        plotting

  tx_*   Toxic-epoch detection + tensor correlation
         tx_eeg:      sensor-space EEG features (pre-source-estimation)
         tx_analysis: tensor loading, band-selectable correlation, report plots

Tensor contract (sp_ / tx_ / cimt_ all agree):
    4D: (n_subjects, n_rois, n_epochs, n_times)
    3D: (n_rois, n_epochs, n_times)
    keys: data, sfreq, roi_names (+ optional subject_ids, n_epochs, ...)
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__version__ = "0.6.0"

_SUBMODULES = (
    # sp_* — spectral fidelity (custom tensors)
    "sp_load_tensor",
    "sp_validate",
    "sp_spectral",
    "sp_correlation",
    "sp_helpers",
    "sp_theme",
    "sp_viz",
    "sp_report",
    # cimt_* — CIMT atlas (448-ROI tensors)
    "cimt_foundation",
    "cimt_analysis",
    "cimt_viz",
    # tx_* — toxic epochs + tensor correlation
    "tx_eeg",
    "tx_analysis",
)

if TYPE_CHECKING:  # pragma: no cover
    from . import (  # noqa: F401
        cimt_analysis,
        cimt_foundation,
        cimt_viz,
        sp_correlation,
        sp_helpers,
        sp_load_tensor,
        sp_report,
        sp_spectral,
        sp_theme,
        sp_validate,
        sp_viz,
        tx_analysis,
        tx_eeg,
    )


def __getattr__(name: str):
    """Lazy submodule access: `lcmv_stats.sp_viz` imports on first use."""
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = ["__version__", *_SUBMODULES]
