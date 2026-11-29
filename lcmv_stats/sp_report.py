# sp_report.py
"""
Flexible self-contained HTML report builder (v2).

Features
--------
- Sections -> top-level pill tabs; nested tab_group() -> level-2 tabs.
- Global condition segmented control: Report(combos=[...]) + s.combo(id)
  panes; one control switches combo content across ALL sections.
- s.pair_selector(bands, pairs): band chips + 4x4 pair grid of figures.
- s.chip_selector(chips, views): chip pills + view pills + figure viewer.
- Figures embedded as LOSSLESS WebP (Pillow) — ~25-40% of PNG size.
- Tables: numeric right-align, tabular figures, R-value diverging tint,
  bounded scroll, filename truncation, row flags.
- Lightbox: caption, natural-size zoom with scroll, arrow-key navigation.
- Dark mode via prefers-color-scheme (figure cards stay white).
- Offline single file: no external assets.

Example
-------
    report = Report(title="...", combos=["gain/cue", "gain/rest"])
    with report.section("R_mean", "desc") as s:
        for combo in report.combos:
            with s.combo(combo) as p:
                sel = p.pair_selector(bands=BANDS, pairs=PAIRS)
                sel.add("Delta", "R1–R1", fig=fig, caption="...")
    report.build("index_v2.html")
"""
from __future__ import annotations

import base64
import html
import io
import logging
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Stylesheet ────────────────────────────────────────────────────────────────
CSS = """
  :root {
    --ink: #1a1a1a; --muted: #595959; --faint: #6f6f6f;
    --accent: #1B3B6F; --line: #e2e2e2; --card: #ffffff;
    --bg: #fafafa; --chip: #f0f0f0; --chip-on: #1B3B6F;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --ink: #e8e8e8; --muted: #b0b0b0; --faint: #9a9a9a;
      --line: #3a3a3a; --card: #1e1e1e; --bg: #141414;
      --chip: #2c2c2c; --chip-on: #7ea4d8;
    }
  }
  * { box-sizing: border-box; }
  html { -webkit-text-size-adjust: 100%; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                 Helvetica, Arial, sans-serif;
    margin: 0; padding: 0 20px 64px; color: var(--ink); background: var(--bg);
    font-size: 16px; line-height: 1.55;
  }
  header { max-width: 1500px; margin: 0 auto; padding: 32px 0 20px;
           border-bottom: 1px solid var(--line); }
  header h1 { margin: 0 0 6px; font-size: 28px; letter-spacing: -0.5px; }
  header p.sub { margin: 4px 0; color: var(--muted); font-size: 15px; }
  header .plain { color: var(--muted); font-size: 14px; }

  /* meta key-value grid */
  dl.meta-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px,1fr));
    gap: 8px 24px; margin: 14px 0 0; font-size: 14px;
  }
  dl.meta-grid div { display: flex; gap: 8px; }
  dl.meta-grid dt { color: var(--muted); min-width: 110px; }
  dl.meta-grid dd { margin: 0; color: var(--ink); }

  main { max-width: 1500px; margin: 0 auto; }

  /* ── sticky top nav: combo control + section tabs ── */
  .topnav {
    position: sticky; top: 0; z-index: 50; background: var(--bg);
    border-bottom: 1px solid var(--line); padding: 10px 0 0;
  }
  .combo-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .combo-bar .lbl { font-size: 12px; color: var(--muted); align-self: center;
                    margin-right: 4px; text-transform: uppercase;
                    letter-spacing: 0.5px; }
  .combo-btn {
    border: 1px solid var(--line); background: var(--chip); color: var(--ink);
    padding: 5px 14px; border-radius: 999px; font-size: 14px; cursor: pointer;
    font-family: inherit;
  }
  .combo-btn.active { background: var(--chip-on); color: #fff; border-color: transparent; }
  .tab-bar {
    display: flex; flex-wrap: wrap; gap: 4px;
  }
  .tab-btn {
    border: 1px solid var(--line); border-bottom: none; border-radius: 10px 10px 0 0;
    background: var(--chip); color: var(--muted); padding: 8px 18px;
    font-size: 15px; cursor: pointer; font-family: inherit;
  }
  .tab-btn.active { background: var(--card); color: var(--ink);
                    font-weight: 600; border-color: var(--line);
                    position: relative; top: 1px; }
  .tab-btn:focus-visible, .combo-btn:focus-visible, .cell-btn:focus-visible {
    outline: 2px solid var(--accent); outline-offset: 2px;
  }

  .tab-panel { display: none; padding: 20px 0 8px; }
  .tab-panel.active { display: block; }
  .tabs { margin: 12px 0 20px; }
  .tab-panel .tabs .tab-bar { margin-top: 10px; }
  .tab-panel .tab-panel { padding-top: 12px; }
  section { scroll-margin-top: 90px; }
  section > h2 {
    font-size: 22px; margin: 8px 0 4px; padding-left: 12px;
    border-left: 5px solid var(--accent);
  }
  section > .description { color: var(--muted); font-size: 15px; margin: 0 0 20px; padding-left: 17px; }
  p.section-text { color: var(--ink); font-size: 15px; padding-left: 17px; }
  .combo-pane { display: none; }
  .combo-pane.active { display: block; }
  .combo-pane > h3 { font-size: 16px; margin: 18px 0 10px; color: var(--muted); }

  details.data-table { margin-top: 10px; }
  details.data-table > summary.tsum {
    cursor: pointer; color: var(--muted); font-size: 14px;
    padding: 8px 12px; background: var(--chip); border-radius: 8px;
    user-select: none; display: inline-block;
  }
  details.data-table > summary.tsum:hover { color: var(--ink); }

  /* ── figure cards ── */
  .fig-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(480px, 92vw), 1fr)); gap: 16px; }
  figure.plot {
    margin: 0; padding: 12px; background: #fff;
    border: 1px solid var(--line); border-radius: 10px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.05);
  }
  figure.plot img { max-width: 100%; height: auto; display: block;
                    margin: 0 auto; background: #fff; }
  figure.plot figcaption { margin-top: 8px; font-size: 13px; color: var(--muted);
                            text-align: center; }
  figure.plot img.zoomable { cursor: zoom-in; }

  /* ── pair selector (chips + 4x4 grid) ── */
  .sel-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 14px; }
  .chip {
    border: 1px solid var(--line); background: var(--chip); color: var(--ink);
    padding: 4px 13px; border-radius: 999px; font-size: 13.5px; cursor: pointer;
    font-family: inherit;
  }
  .chip.active { background: var(--chip-on); color: #fff; border-color: transparent; }
  .pair-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;
  }
  @media (max-width: 720px) {
    .pair-grid { grid-template-columns: repeat(2, 1fr); }
  }
  .cell-btn {
    position: relative; border: 1px solid var(--line); border-radius: 8px;
    background: var(--card); padding: 0; cursor: pointer; overflow: hidden;
    aspect-ratio: 1 / 1; display: flex; align-items: center; justify-content: center;
  }
  .cell-btn .cell-img { width: 100%; height: 100%; object-fit: contain; display: none; background: #fff; }
  .cell-btn .cell-img.band-active { display: block; }
  .cell-btn .cell-label {
    position: absolute; left: 6px; bottom: 4px; font-size: 11px;
    color: var(--muted); background: rgba(255,255,255,0.85);
    padding: 1px 6px; border-radius: 4px; pointer-events: none;
  }
  @media (prefers-color-scheme: dark) {
    .cell-btn .cell-label { background: rgba(30,30,30,0.85); color: #ccc; }
  }
  .cell-btn:empty::after { content: ""; }

  /* ── chip selector (single-figure viewer) ── */
  .viewer { margin-top: 10px; text-align: center; }
  .viewer img { max-width: 100%; height: auto; display: inline-block;
                background: #fff; }
  .viewer .cap { text-align: center; font-size: 13px; color: var(--muted); margin-top: 6px; }

  /* ── tables ── */
  .table-scroll { max-height: 480px; overflow: auto; border: 1px solid var(--line);
                  border-radius: 8px; background: var(--card); margin-top: 10px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { padding: 6px 10px; text-align: left; border-bottom: 1px solid var(--line);
           white-space: nowrap; }
  tbody tr:nth-child(even) { background: rgba(127,127,127,0.05); }
  th { background: var(--chip); position: sticky; top: 0; z-index: 2; font-weight: 600; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  td.trunc, th.trunc { max-width: 220px; overflow: hidden; text-overflow: ellipsis; }
  tr.flag td { background: rgba(220,60,60,0.10); }
  .table-note { font-size: 12.5px; color: var(--muted); margin: 4px 0 0; }

  footer { max-width: 1500px; margin: 64px auto 0; padding-top: 20px;
           border-top: 1px solid var(--line); font-size: 13px; color: var(--muted); }

  /* ── lightbox ── */
  .lightbox {
    display: none; position: fixed; inset: 0; z-index: 100;
    background: rgba(0,0,0,0.88); cursor: grab;
  }
  .lightbox.open { display: flex; }
  .lb-scroll { overflow: auto; width: 100%; height: 100%;
               display: flex; align-items: flex-start; justify-content: center; }
  .lb-scroll img { max-width: none; max-height: none; background: #fff;
                   box-shadow: 0 4px 30px rgba(0,0,0,0.5); cursor: grab; }
  .lb-cap {
    position: fixed; bottom: 14px; left: 50%; transform: translateX(-50%);
    color: #ddd; font-size: 14px; background: rgba(0,0,0,0.55);
    padding: 5px 14px; border-radius: 999px; pointer-events: none;
    max-width: 90vw; text-align: center;
  }
  .lb-close {
    position: fixed; top: 14px; right: 18px; color: #ddd; font-size: 15px;
    cursor: pointer; background: rgba(0,0,0,0.5); border: none;
    border-radius: 999px; padding: 6px 14px; font-family: inherit;
  }

  @media print {
    body { background: #fff; }
    figure.plot { box-shadow: none; page-break-inside: avoid; }
    .topnav, .lightbox, .combo-bar { display: none !important; }
    .combo-pane, .tab-panel { display: block !important; }
    .cell-btn .cell-img { display: block !important; }
    section { page-break-before: always; }
  }
"""


# ── Encoding helpers ──────────────────────────────────────────────────────────
def _webp_data_uri(png_bytes: bytes) -> str:
    """PNG bytes -> lossless WebP data URI (smaller, still lossless)."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(png_bytes))
        buf = io.BytesIO()
        im.save(buf, format="WEBP", lossless=True, method=6)
        return "data:image/webp;base64," + base64.b64encode(
            buf.getvalue()).decode("ascii")
    except Exception:
        return "data:image/png;base64," + base64.b64encode(
            png_bytes).decode("ascii")


def figure_to_data_uri(fig: plt.Figure, dpi: int = 300) -> Tuple[str, Tuple[int, int]]:
    """Render a matplotlib Figure to (data URI, (w_px, h_px))."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    from PIL import Image
    im = Image.open(io.BytesIO(buf.getvalue()))
    size = im.size
    return _webp_data_uri(buf.getvalue()), size


def _esc(value) -> str:
    return html.escape("" if value is None else str(value))


# ── R-value cell coloring (colorblind-safe diverging: blue-white-red) ─────────
def _r_color(val: float) -> str:
    """Inline background for an r value in [-1,1]; white center."""
    if not np.isfinite(val):
        return ""
    v = float(np.clip(val, -1.0, 1.0))
    a = abs(v)
    # ColorBrewer RdBu endpoints
    if v >= 0:
        r, g, b = 215, 25, 28      # red
    else:
        r, g, b = 33, 102, 172     # blue
    alpha = 0.06 + 0.34 * a       # keep text readable
    return (f"background:rgba({r},{g},{b},{alpha:.2f});"
            "font-weight:600;")


# ── Section ───────────────────────────────────────────────────────────────────
class Section:
    """Container for one report section (top-level tab or nested tab)."""

    def __init__(self, report: "Report", title: str,
                 description: Optional[str] = None,
                 container: Optional[list] = None):
        self._report = report
        self.title = title
        self.description = description
        self.items: List[Tuple[str, object]] = []
        self._container = container if container is not None else report.sections

    def __enter__(self) -> "Section":
        self._container.append(self)
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def tab_group(self) -> "TabGroup":
        return TabGroup(self)

    def combo(self, combo_id: str) -> "ComboPane":
        """A pane shown only when the global combo control = combo_id."""
        return ComboPane(self, combo_id)

    # ── content ──────────────────────────────────────────────────────────────
    def text(self, content: str) -> "Section":
        self.items.append(("text", content))
        return self

    def html(self, content: str) -> "Section":
        self.items.append(("html", content))
        return self

    def table(
        self,
        df: pd.DataFrame,
        columns: Optional[Sequence[str]] = None,
        caption: Optional[str] = None,
        max_rows: int = 500,
        float_format: Optional[str] = None,
        flag_col: Optional[str] = None,
    ) -> "Section":
        self.items.append(("table", {
            "df": df, "columns": list(columns) if columns else None,
            "caption": caption, "max_rows": max_rows,
            "float_format": float_format, "flag_col": flag_col,
        }))
        return self

    def figure(
        self,
        fig: Optional[plt.Figure] = None,
        path: Optional[Union[str, Path]] = None,
        caption: Optional[str] = None,
        dpi: int = 300,
    ) -> "Section":
        if fig is not None:
            uri, size = figure_to_data_uri(fig, dpi=dpi)
        elif path is not None:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"Figure not found: {p}")
            from PIL import Image
            im = Image.open(p)
            size = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            uri = _webp_data_uri(buf.getvalue())
        else:
            raise ValueError("figure() needs fig= or path=")
        self.items.append(("figure", {
            "uri": uri, "w": size[0], "h": size[1],
            "caption": caption, "zoomable": True}))
        return self

    def image(self, path: Union[str, Path], caption: Optional[str] = None) -> "Section":
        return self.figure(path=path, caption=caption)

    def pair_selector(
        self,
        bands: Sequence[str],
        pairs: Sequence[str],
        band_labels: Optional[Dict[str, str]] = None,
    ) -> "PairSelector":
        """Band chips + pair grid; add figures via .add(band, pair, fig)."""
        sel = PairSelector(self, list(bands), list(pairs), band_labels)
        self.items.append(("pair_selector", sel))
        return sel

    def chip_selector(
        self,
        chips: Sequence[str],
        views: Sequence[str],
    ) -> "ChipSelector":
        """Chip pills + view pills + single-figure viewer.
        Add via .add(chip, view, fig, caption)."""
        sel = ChipSelector(self, list(chips), list(views))
        self.items.append(("chip_selector", sel))
        return sel


# ── TabGroup (nested tabs) ────────────────────────────────────────────────────
class TabGroup:
    def __init__(self, parent: Section):
        self._parent = parent
        self._report = parent._report
        self._tabs: List[Section] = []

    def __enter__(self) -> "TabGroup":
        self._parent.items.append(("tabs", self))
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def tab(self, label: str, description: Optional[str] = None) -> Section:
        return Section(self._report, label, description, container=self._tabs)


# ── ComboPane (global condition selector) ─────────────────────────────────────
class ComboPane:
    """Content shown only when the global combo control matches combo_id."""

    def __init__(self, parent: Section, combo_id: str):
        self._parent = parent
        self._report = parent._report
        self.combo_id = combo_id
        self._inner = Section(self._report, combo_id,
                              container=parent.items)

    def __enter__(self) -> "Section":
        self._inner._combo_id = self.combo_id
        self._parent.items.append(("combo_pane", self._inner))
        return self._inner

    def __exit__(self, *exc) -> bool:
        return False


# ── PairSelector (band chips + 4x4 pair grid of figures) ─────────────────────
class PairSelector:
    def __init__(self, parent: Section, bands: List[str], pairs: List[str],
                 band_labels: Optional[Dict[str, str]] = None):
        self._parent = parent
        self._report = parent._report
        self.bands = bands
        self.pairs = pairs
        self.band_labels = band_labels or {b: b for b in bands}
        self.cells: Dict[Tuple[str, str], dict] = {}
        self._uid = uuid.uuid4().hex[:8]

    def add(self, band: str, pair: str, fig: Optional[plt.Figure] = None,
            path: Optional[Union[str, Path]] = None,
            caption: Optional[str] = None, dpi: int = 300) -> "PairSelector":
        if band not in self.bands:
            raise ValueError(f"Unknown band {band!r}")
        if pair not in self.pairs:
            raise ValueError(f"Unknown pair {pair!r}")
        if fig is not None:
            uri, size = figure_to_data_uri(fig, dpi=dpi)
        elif path is not None:
            from PIL import Image
            p = Path(path)
            im = Image.open(p)
            size = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            uri = _webp_data_uri(buf.getvalue())
        else:
            raise ValueError("add() needs fig= or path=")
        key = (band, pair)
        if key in self.cells:
            raise ValueError(f"Duplicate cell {key}")
        self.cells[key] = {"uri": uri, "w": size[0], "h": size[1],
                           "caption": caption or f"{band} · {pair}"}
        return self

    def _render(self) -> str:
        uid = self._uid
        # chips (only if >1 band)
        chips_html = ""
        if len(self.bands) > 1:
            chips = "".join(
                f'<button class="chip{" active" if i == 0 else ""}" '
                f'data-sel="{uid}" data-band="{_esc(b)}" '
                f'data-bandlabel="{_esc(self.band_labels[b])}">'
                f'{_esc(self.band_labels[b])}</button>'
                for i, b in enumerate(self.bands))
            chips_html = f'<div class="sel-chips" data-sel="{uid}">{chips}</div>'

        # pair grid: one button per pair, imgs per band inside
        cells_html = []
        for pair in self.pairs:
            imgs = []
            for bi, b in enumerate(self.bands):
                cell = self.cells.get((b, pair))
                if cell is None:
                    continue
                cap = html.escape(cell["caption"])
                imgs.append(
                    f'<img class="cell-img{" band-active" if bi == 0 else ""}" '
                    f'src="{cell["uri"]}" width="{cell["w"]}" '
                    f'height="{cell["h"]}" data-band="{_esc(b)}" '
                    f'data-caption="{cap}" alt="{cap}" loading="lazy">')
            cells_html.append(
                f'<button class="cell-btn" data-sel="{uid}" '
                f'data-pair="{_esc(pair)}" title="{_esc(pair)}">'
                + "".join(imgs)
                + f'<span class="cell-label">{_esc(pair)}</span></button>')

        return (f'<div class="pair-selector" data-sel="{uid}">'
                + chips_html
                + f'<div class="pair-grid">{"".join(cells_html)}</div></div>')


# ── ChipSelector (chip pills + view pills + figure viewer) ────────────────────
class ChipSelector:
    def __init__(self, parent: Section, chips: List[str], views: List[str]):
        self._parent = parent
        self._report = parent._report
        self.chips = chips
        self.views = views
        self.figures: Dict[Tuple[str, str], dict] = {}
        self._uid = uuid.uuid4().hex[:8]

    def add(self, chip: str, view: str, fig: Optional[plt.Figure] = None,
            path: Optional[Union[str, Path]] = None,
            caption: Optional[str] = None, dpi: int = 300) -> "ChipSelector":
        if chip not in self.chips:
            raise ValueError(f"Unknown chip {chip!r}")
        if view not in self.views:
            raise ValueError(f"Unknown view {view!r}")
        if fig is not None:
            uri, size = figure_to_data_uri(fig, dpi=dpi)
        elif path is not None:
            from PIL import Image
            p = Path(path)
            im = Image.open(p)
            size = im.size
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            uri = _webp_data_uri(buf.getvalue())
        else:
            raise ValueError("add() needs fig= or path=")
        key = (chip, view)
        if key in self.figures:
            raise ValueError(f"Duplicate figure {key}")
        self.figures[key] = {"uri": uri, "w": size[0], "h": size[1],
                             "caption": caption or f"{chip} · {view}"}
        return self

    def _render(self) -> str:
        uid = self._uid
        chip_btns = "".join(
            f'<button class="chip{" active" if i == 0 else ""}" '
            f'data-csel="{uid}" data-chip="{_esc(c)}">{_esc(c)}</button>'
            for i, c in enumerate(self.chips))
        view_btns = ""
        if len(self.views) > 1:
            view_btns = ('<div class="sel-chips view-chips">' + "".join(
                f'<button class="chip{" active" if i == 0 else ""}" '
                f'data-csel="{uid}" data-view="{_esc(v)}">{_esc(v)}</button>'
                for i, v in enumerate(self.views)) + "</div>")
        # hidden store of all figures
        store = []
        for (chip, view), f in self.figures.items():
            cap = html.escape(f["caption"])
            store.append(
                f'<img class="cfig" data-csel="{uid}" data-chip="{_esc(chip)}" '
                f'data-view="{_esc(view)}" src="{f["uri"]}" '
                f'data-caption="{cap}" alt="{cap}" loading="lazy" '
                f'style="display:none">')
        return (f'<div class="chip-selector" data-csel="{uid}" '
                f'data-view0="{_esc(self.views[0])}">'
                f'<div class="sel-chips">{chip_btns}</div>'
                + view_btns +
                f'<div class="viewer" data-csel="{uid}"></div>'
                f'<div class="cfig-store">{"".join(store)}</div></div>')


# ── TabGroup render helper is inside Report ───────────────────────────────────


# ── Report ────────────────────────────────────────────────────────────────────
class Report:
    def __init__(self, title: str, subtitle: Optional[str] = None,
                 meta: Optional[Dict[str, str]] = None,
                 footer: Optional[str] = None,
                 tabs: bool = True,
                 combos: Optional[Sequence[str]] = None):
        self.title = title
        self.subtitle = subtitle or ""
        self.meta = meta or {}
        self.footer = (footer if footer is not None
                       else "Generated with sp_report. Self-contained HTML.")
        self.tabs = tabs
        self.combos = list(combos) if combos else []
        self.sections: List[Section] = []
        self._selector_html: List[str] = []

    def section(self, title: str, description: Optional[str] = None) -> Section:
        return Section(self, title, description)

    # ── rendering ────────────────────────────────────────────────────────────
    def _is_num_col(self, df: pd.DataFrame, col) -> bool:
        if col not in df.columns:
            return False
        return pd.api.types.is_numeric_dtype(df[col])

    def _is_r_col(self, col) -> bool:
        return isinstance(col, str) and col.startswith("R") and col != "ROI"

    def _render_table(self, spec: dict) -> str:
        df = spec["df"]
        cols = spec["columns"] or list(df.columns)
        cols = [c for c in cols if c in df.columns]
        flag_col = spec.get("flag_col")
        if df.empty or not cols:
            return '<p class="table-note">(empty table)</p>'

        shown = df[cols]
        truncated = len(shown) > spec["max_rows"]
        if truncated:
            shown = shown.iloc[: spec["max_rows"]]

        num_cols = {c for c in cols if self._is_num_col(df, c)}
        r_cols = {c for c in cols if self._is_r_col(c)}
        file_cols = {c for c in cols
                     if isinstance(c, str) and ("file" in c.lower() or "path" in c.lower())}

        def cell_html(row, c):
            v = row[c]
            style = ""
            if c in r_cols and isinstance(v, (int, float)) and np.isfinite(v):
                style = _r_color(v)
            if isinstance(v, float):
                txt = format(v, spec.get("float_format") or ".4g")
            else:
                txt = _esc(v)
            cls = "num" if c in num_cols else ""
            if c in file_cols:
                cls = (cls + " trunc").strip()
                return (f'<td class="{cls}" style="{style}" title="{txt}">{txt}</td>')
            return f'<td class="{cls}" style="{style}">{txt}</td>'

        header = "".join(
            f'<th class="{"num" if c in num_cols else ""} '
            f'{"trunc" if c in file_cols else ""}">{_esc(c)}</th>'
            for c in cols)
        body_rows = []
        for _, row in shown.iterrows():
            flag = " flag" if (flag_col and flag_col in df.columns
                               and str(row.get(flag_col, "")).lower()
                               in ("no", "false", "mismatch", "⚠")) else ""
            cells = "".join(cell_html(row, c) for c in cols)
            body_rows.append(f"<tr{flag}>{cells}</tr>")
        body = "".join(body_rows)

        note = (f'<p class="table-note">showing {len(shown)} of {len(df)} rows</p>'
                if truncated else "")
        summary_text = spec["caption"] or "Show data"
        return (f'<details class="data-table">'
                f'<summary class="tsum">{_esc(summary_text)} ({len(df)} rows)</summary>'
                f'<div class="table-scroll"><table><thead><tr>{header}</tr></thead>'
                f'<tbody>{body}</tbody></table></div>{note}</details>')

    def _render_items(self, sec: Section) -> str:
        parts = []
        if sec.description:
            parts.append(f'<p class="description">{_esc(sec.description)}</p>')
        combo_id = getattr(sec, "_combo_id", None)
        inner = []
        for kind, payload in sec.items:
            if kind == "text":
                inner.append(f'<p class="section-text">{_esc(payload)}</p>')
            elif kind == "html":
                inner.append(str(payload))
            elif kind == "table":
                inner.append(self._render_table(payload))
            elif kind == "figure":
                cap = (f'<figcaption>{_esc(payload["caption"])}</figcaption>'
                       if payload["caption"] else "")
                zoom = ' zoomable' if payload.get("zoomable") else ''
                inner.append(
                    f'<figure class="plot"><img class="{zoom.strip()}" '
                    f'src="{payload["uri"]}" width="{payload["w"]}" '
                    f'height="{payload["h"]}" '
                    f'data-caption="{_esc(payload["caption"] or sec.title)}" '
                    f'alt="{_esc(payload["caption"] or sec.title)}">{cap}</figure>')
            elif kind == "tabs":
                inner.append(self._render_tab_group(payload))
            elif kind == "combo_pane":
                inner.append(self._render_items(payload))
            elif kind == "pair_selector":
                inner.append(payload._render())
            elif kind == "chip_selector":
                inner.append(payload._render())
        body = "\n".join(inner)
        if combo_id is not None:
            active = (" active" if self.combos
                      and combo_id == self.combos[0] else "")
            body = (f'<div class="combo-pane{active}" data-combo="{_esc(combo_id)}">'
                    f'<h3>{_esc(combo_id)}</h3>{body}</div>')
        parts.append(body)
        return "\n".join(parts)

    def _render_tab_group(self, group: TabGroup) -> str:
        uid = uuid.uuid4().hex[:10]
        buttons, panels = [], []
        for i, tab in enumerate(group._tabs):
            pid = f"{uid}-p{i}"
            active = " active" if i == 0 else ""
            buttons.append(
                f'<button class="tab-btn{active}" data-target="{pid}">'
                f'{_esc(tab.title)}</button>')
            panels.append(
                f'<div class="tab-panel{active}" id="{pid}">'
                + self._render_items(tab) + "</div>")
        return ('<div class="tabs"><div class="tab-bar">'
                + "".join(buttons) + '</div>'
                + "\n".join(panels) + "</div>")

    def _render_section(self, sec: Section, idx: int) -> str:
        return (f'<section id="sec-{idx}">'
                f"<h2>{_esc(sec.title)}</h2>"
                + self._render_items(sec) + "</section>")

    def _meta_html(self) -> str:
        if not self.meta:
            return ""
        items = "".join(
            f"<div><dt>{_esc(k)}</dt><dd>{_esc(v)}</dd></div>"
            for k, v in self.meta.items())
        return f'<dl class="meta-grid">{items}</dl>'

    def build(self, out_path: Union[str, Path]) -> Path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # ── top nav: combo control + section tabs ──
        combo_html = ""
        if self.combos:
            btns = "".join(
                f'<button class="combo-btn{" active" if i == 0 else ""}" '
                f'data-combo="{_esc(c)}">{_esc(c)}</button>'
                for i, c in enumerate(self.combos))
            combo_html = (f'<div class="combo-bar"><span class="lbl">'
                          f'Condition</span>{btns}</div>')

        if self.tabs and self.sections:
            buttons = "".join(
                f'<button class="tab-btn{" active" if i == 0 else ""}" '
                f'data-target="panel-{i}">{_esc(s.title)}</button>'
                for i, s in enumerate(self.sections))
            panels = "\n".join(
                f'<div class="tab-panel{" active" if i == 0 else ""}" '
                f'id="panel-{i}">\n'
                + self._render_section(s, i) + "\n</div>"
                for i, s in enumerate(self.sections))
            nav_html = ('<div class="tabs"><div class="tab-bar">'
                        + buttons + '</div>\n' + panels + "</div>")
        else:
            nav_html = "\n".join(
                self._render_section(s, i)
                for i, s in enumerate(self.sections))

        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(self.title)}</title>
<style>{CSS}</style>
</head>
<body>
<header>
  <h1>{_esc(self.title)}</h1>
  {'<p class="sub">' + _esc(self.subtitle) + '</p>' if self.subtitle else ''}
  {self._meta_html()}
</header>
<div class="topnav">
  {combo_html}
</div>
<main>
  {nav_html}
</main>
{'<footer>' + _esc(self.footer) + '</footer>' if self.footer else ''}
<div class="lightbox" id="lightbox">
  <div class="lb-scroll"><img id="lb-img" alt="zoomed figure"></div>
  <div class="lb-cap" id="lb-cap"></div>
  <button class="lb-close" id="lb-close">close ✕</button>
</div>
<script>
(function () {{
  /* ── top-level section tabs ── */
  document.addEventListener('click', function (e) {{
    var tbtn = e.target.closest ? e.target.closest('.tab-bar > .tab-btn') : null;
    if (tbtn) {{
      var tabs = tbtn.closest('.tabs');
      tabs.querySelectorAll(':scope > .tab-bar > .tab-btn').forEach(function (b) {{
        b.classList.toggle('active', b === tbtn);
      }});
      tabs.querySelectorAll(':scope > .tab-panel').forEach(function (p) {{
        p.classList.toggle('active', p.id === tbtn.dataset.target);
      }});
      return;
    }}
    /* ── global combo control ── */
    var cbtn = e.target.closest ? e.target.closest('.combo-btn') : null;
    if (cbtn) {{
      document.querySelectorAll('.combo-btn').forEach(function (b) {{
        b.classList.toggle('active', b === cbtn);
      }});
      document.querySelectorAll('.combo-pane').forEach(function (p) {{
        p.classList.toggle('active', p.dataset.combo === cbtn.dataset.combo);
      }});
      /* default every combo pane to hidden unless it matches; panes with no
         data-combo are always visible */
      return;
    }}
    /* ── pair selector band chips ── */
    var chip = e.target.closest ? e.target.closest('.chip[data-band]') : null;
    if (chip) {{
      var sel = chip.dataset.sel;
      var wrap = document.querySelector('.pair-selector[data-sel="' + sel + '"]');
      if (wrap) {{
        wrap.querySelectorAll('.chip[data-band]').forEach(function (c) {{
          c.classList.toggle('active', c === chip);
        }});
        wrap.querySelectorAll('.cell-img').forEach(function (img) {{
          img.classList.toggle('band-active', img.dataset.band === chip.dataset.band);
        }});
      }}
      return;
    }}
    /* ── cell click -> lightbox ── */
    var cell = e.target.closest ? e.target.closest('.cell-btn') : null;
    if (cell) {{
      var activeImg = cell.querySelector('.cell-img.band-active');
      if (activeImg) openLightbox(activeImg);
      return;
    }}
    /* ── chip selector (chips + views) ── */
    var cchip = e.target.closest ? e.target.closest('.chip[data-csel]') : null;
    if (cchip) {{
      var uid = cchip.dataset.csel;
      var csel = document.querySelector('.chip-selector[data-csel="' + uid + '"]');
      if (!csel) return;
      if (cchip.dataset.chip !== undefined) {{
        csel._chip = cchip.dataset.chip;
        csel.querySelectorAll('.chip[data-chip]').forEach(function (c) {{
          c.classList.toggle('active', c === cchip);
        }});
      }}
      if (cchip.dataset.view !== undefined) {{
        csel._view = cchip.dataset.view;
        csel.querySelectorAll('.chip[data-view]').forEach(function (c) {{
          c.classList.toggle('active', c === cchip);
        }});
      }}
      /* chips and views share the .chip class; a chip without data-chip or
         data-view is impossible, but guard anyway */
      updateChipViewer(csel);
      return;
    }}
    /* ── zoomable figure / selector viewer -> lightbox ── */
    var fig = e.target.closest ? e.target.closest(
      'figure.plot img.zoomable, .viewer img.zoomable') : null;
    if (fig) {{ openLightbox(fig); return; }}
    /* ── lightbox close on backdrop ── */
    if (e.target.id === 'lightbox' || e.target.id === 'lb-close' ||
        e.target.classList.contains('lb-scroll')) {{
      closeLightbox();
    }}
  }});

  /* chip selector state + viewer */
  function updateChipViewer(csel) {{
    var uid = csel.dataset.csel;
    var chip = csel._chip, view = csel._view;
    if (chip === undefined) {{
      var firstChip = csel.querySelector('.chip[data-chip]');
      chip = firstChip ? firstChip.dataset.chip : null;
    }}
    if (view === undefined) {{
      var firstView = csel.querySelector('.chip[data-view]');
      view = firstView ? firstView.dataset.view : csel.dataset.view0;
    }}
    var viewer = csel.querySelector('.viewer');
    viewer.innerHTML = '';
    var found = null;
    csel.querySelectorAll('.cfig').forEach(function (img) {{
      if (img.dataset.chip === chip && img.dataset.view === view && !found) {{
        found = img;
      }}
    }});
    if (found) {{
      var clone = found.cloneNode();
      clone.style.display = 'block';
      clone.classList.add('zoomable');
      clone.removeAttribute('loading');
      viewer.appendChild(clone);
      var cap = document.createElement('div');
      cap.className = 'cap';
      cap.textContent = found.dataset.caption || '';
      viewer.appendChild(cap);
    }}
  }}
  document.querySelectorAll('.chip-selector').forEach(function (csel) {{
    var fc = csel.querySelector('.chip[data-chip]');
    var fv = csel.querySelector('.chip[data-view]');
    csel._chip = fc ? fc.dataset.chip : null;
    csel._view = fv ? fv.dataset.view : csel.dataset.view0;
    updateChipViewer(csel);
  }});

  /* ── lightbox ── */
  var lb = document.getElementById('lightbox');
  var lbImg = document.getElementById('lb-img');
  var lbCap = document.getElementById('lb-cap');
  var lbImages = [];
  function refreshLbImages() {{
    lbImages = Array.prototype.slice.call(document.querySelectorAll(
      '.cell-img.band-active, figure.plot img.zoomable, .viewer img.zoomable'));
  }}
  function openLightbox(img) {{
    refreshLbImages();
    lbImg.src = img.src;
    lbImg.dataset.src = img.src;
    lbCap.textContent = img.dataset.caption || '';
    lb.classList.add('open');
    document.body.style.overflow = 'hidden';
  }}
  function closeLightbox() {{
    lb.classList.remove('open');
    document.body.style.overflow = '';
  }}
  document.addEventListener('keydown', function (e) {{
    if (!lb.classList.contains('open')) return;
    if (e.key === 'Escape') closeLightbox();
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {{
      var idx = lbImages.findIndex(function (i) {{ return i.src === lbImg.src; }});
      if (idx === -1) return;
      idx = (idx + (e.key === 'ArrowRight' ? 1 : -1) + lbImages.length) % lbImages.length;
      var nxt = lbImages[idx];
      lbImg.src = nxt.src;
      lbCap.textContent = nxt.dataset.caption || '';
    }}
  }});
  /* drag to pan inside lightbox */
  (function () {{
    var down = false, sx = 0, sy = 0, sl = 0, st = 0;
    lb.addEventListener('mousedown', function (e) {{
      if (e.target.closest('.lb-close')) return;
      down = true; sx = e.clientX; sy = e.clientY;
      var sc = lb.querySelector('.lb-scroll');
      sl = sc.scrollLeft; st = sc.scrollTop;
    }});
    window.addEventListener('mousemove', function (e) {{
      if (!down) return;
      var sc = lb.querySelector('.lb-scroll');
      sc.scrollLeft = sl - (e.clientX - sx);
      sc.scrollTop = st - (e.clientY - sy);
    }});
    window.addEventListener('mouseup', function () {{ down = false; }});
  }})();
}})();
</script>
</body>
</html>"""

        out.write_text(doc, encoding="utf-8")
        logger.info("Wrote report -> %s (%.1f MB, %d sections)",
                    out, out.stat().st_size / 1e6, len(self.sections))
        return out
