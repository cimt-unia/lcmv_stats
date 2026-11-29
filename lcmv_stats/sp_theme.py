# sp_theme.py
"""
Style tokens for the spectral-fidelity plotting library.

Two themes:
  - "default" : reproduces the historical compact look (opt-out safe).
  - "pro"     : professional report theme — larger type, neutral ink,
                hairline grid, colorblind-safe palettes.

Public API
----------
rc_overrides(theme)      -> dict of matplotlib rcParams for plt.rc_context
font_size(theme, key)    -> pt size for named text roles
signal_color(name, theme)-> hex color for LFP / Limbic / Motor traces
band_color(name, theme)  -> hex color for analysis bands
DIVERGING_CMAP(theme)    -> colormap name for correlation heatmaps
"""
from __future__ import annotations

from typing import Dict

THEMES = ("default", "pro")

# ── Color tokens ─────────────────────────────────────────────────────────────
# Signal traces (LFP vs source reconstructions). "default" keeps the legacy
# REFERENCE_COLOR (#D62728); "pro" uses the report palette.
SIGNAL_COLORS: Dict[str, Dict[str, str]] = {
    "default": {
        "lfp": "#D62728",
        "limbic": "#3E7CB1",
        "motor": "#2CA02C",
    },
    "pro": {
        "lfp": "#D62728",
        "limbic": "#3E7CB1",
        "motor": "#2CA02C",
    },
}

# Analysis-band palette (Okabe-Ito derived; "pro" avoids red & steel blue so
# bands never read as signal colors).
BAND_COLORS: Dict[str, Dict[str, str]] = {
    "default": {
        "Delta": "#0072B2",
        "Theta": "#E69F00",
        "Alpha": "#009E73",
        "Beta": "#CC79A7",
        "Low Beta": "#CC79A7",
        "High Beta": "#8C6D1F",
    },
    "pro": {
        "Delta": "#31688e",
        "Theta": "#c8642b",
        "Alpha": "#48855a",
        "Beta": "#7b5ea7",
        "Low Beta": "#7b5ea7",
        "High Beta": "#4f6d7a",
    },
}

DIVERGING_CMAP: Dict[str, str] = {
    "default": "RdYlGn",
    "pro": "RdBu_r",   # colorblind-safe diverging, near-white center
}

# Neutral ink / hairlines
NEUTRAL = {
    "default": {"ink": "#333333", "hairline": "#D0D0D0", "spine": "#666666"},
    "pro":     {"ink": "#1F2329", "secondary": "#4A515A",
                "hairline": "#DDE0E5", "spine": "#8A929C"},
}

# Named font sizes (pt). "tiny" floor is 7 everywhere (legibility rule).
FONT_SIZES: Dict[str, Dict[str, int]] = {
    "default": {"base": 9, "tick": 8, "small": 7, "panel": 7,
                "legend": 7, "tiny": 7},
    "pro":     {"base": 10, "tick": 9, "small": 8, "panel": 8,
                "legend": 8, "tiny": 7},
}

# rcParam overrides layered on top of sp_viz.STYLE_RC.
RC_OVERRIDES: Dict[str, Dict[str, object]] = {
    "default": {},
    "pro": {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "legend.title_fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.color": "#1F2329",
        "axes.edgecolor": "#8A929C",
        "axes.linewidth": 0.8,
        "xtick.color": "#4A515A",
        "ytick.color": "#4A515A",
        "grid.color": "#DDE0E5",
        "grid.linewidth": 0.6,
    },
}


def _check(theme: str) -> str:
    if theme not in THEMES:
        raise ValueError(f"Unknown theme {theme!r}; choose from {THEMES}.")
    return theme


def rc_overrides(theme: str = "default") -> Dict[str, object]:
    """rcParams to merge into plt.rc_context for the given theme."""
    return dict(RC_OVERRIDES[_check(theme)])


def font_size(theme: str, key: str) -> int:
    """Point size for a named text role under a theme."""
    table = FONT_SIZES[_check(theme)]
    return int(table.get(key, table["tick"]))


def signal_color(name: str, theme: str = "default") -> str:
    """Trace color for 'lfp' | 'limbic' | 'motor'."""
    table = SIGNAL_COLORS[_check(theme)]
    return table.get(name.lower(), table["lfp"])


def band_color(name: str, theme: str = "default") -> str:
    """Color for an analysis band (Delta/Theta/Alpha/Beta)."""
    table = BAND_COLORS[_check(theme)]
    return table.get(name, table.get("Delta", "#0072B2"))


def diverging_cmap(theme: str = "default") -> str:
    """Colormap name for correlation heatmaps."""
    return DIVERGING_CMAP[_check(theme)]
