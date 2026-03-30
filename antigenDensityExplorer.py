#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FlowGrid Viewer — Scatter (multi-dimension pickle DataFrames)

WHAT THIS VERSION DOES
- Reads a SINGLE capitalized colormap CSV with columns:
    CellType, Marker, Density, Class, Batch
  (Batch is ignored.)
- Grid squares are COLOR-CODED by Density (Low=blue, Medium=grey, High=red; NA=white).
- Grid squares encode "Class" (Primary/Secondary/Tertiary) by the SIZE of an inner
  filled square:
    Primary   -> largest
    Secondary -> medium
    Tertiary  -> small
    NA        -> no inner fill
- On click, loads a PICKLE DataFrame and shows a SCATTER plot:
    x-axis: always "PE-A"
    y-axis: user-selectable from a dropdown of all other numeric dimensions
            (default y-axis is "SSC-A" if present; otherwise first available).
- DataFrame format (new): NO special index levels; columns are measurement dimensions.
- File naming: PREFIX_MARKER_CELLTYPE.pkl (marker BEFORE celltype), same as before.
- Prefix is adjustable from the toolbar; default prefix "universal_kde".
- Robust Qt Matplotlib backend selection to avoid backend/widget errors.

REQUIREMENTS
    pip install PySide6 matplotlib pandas numpy
    # Recommended (known-good combo):
    #   matplotlib==3.7.3  PySide6==6.6.3.1

RUN
    python flowgrid_viewer_scatter.py
"""

from pathlib import Path  # if not already imported

# Folder where this script lives (robust even if launched from elsewhere)
APP_DIR = Path(__file__).resolve().parent

def _abs_from_app_dir(p: str | None) -> Path | None:
    if not p:
        return None
    pth = Path(p)
    return (APP_DIR / pth).resolve() if not pth.is_absolute() else pth.resolve()

import os
import sys
import re
import html
import math
import traceback
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional, Set
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.ticker import FixedLocator, FixedFormatter

import numpy as np
import pandas as pd
import json

#import flowkit as fk
import matplotlib.pyplot as plt

from wtml_fcs_extract import read_fcs_text_segment, memmap_fcs_data_float32, fcs_channel_names

# --------------------------------------------
# USER: set these to match how the data were transformed
# (FlowKit WSPBiexTransform -> FlowJo-style Logicle T/M/W/A)
# --------------------------------------------
T = 4_194_304    # == max_value
M = 6         # == positive (decades)
A = 0.0          # == negative (extra negative decades, often 0)
W = 0.50         # pick/tune if your workspace had width = -1000 (unknown). 0.5 is a common default.

# -----------------------------
# Tick label scheme
# -----------------------------
def make_flow_style_ticks(decades_pos=(3, 4, 5, 6), include_zero=True, negative_marker=-1e3):
    ticks = []
    labels = []
    if negative_marker is not None:
        k = int(round(np.log10(abs(negative_marker))))
        ticks.append(float(negative_marker))
        labels.append(f"-10^{k}")
    if include_zero:
        ticks.append(0.0)
        labels.append("0")
    for k in decades_pos:
        ticks.append(float(10**k))
        labels.append(f"10^{k}")
    return np.array(ticks, dtype=float), labels

# -----------------------------
# Method A: exact Logicle via flowutils (if available)
# -----------------------------
def _flowutils_forward(x, T, M, W, A):
    from flowutils.logicle import LogicleTransform
    lt = LogicleTransform(T=T, W=W, M=M, A=A)
    return lt.scale(np.asarray(x, dtype=float))

# -----------------------------
# Method B: fallback (asinh-log hybrid), good enough for ticks
# -----------------------------
def _asinh_log_hybrid_forward(x, T, M, W):
    x = np.asarray(x, dtype=float)
    ln10 = np.log(10.0)
    target = M * ln10
    sinh_target = np.clip(np.sinh(target), 1e-12, np.inf)
    s_base = T / sinh_target
    s = s_base * (10.0 ** (W))      # widen linear region with W
    y_dec = np.arcsinh(x / s) / ln10
    y_T = np.arcsinh(T / s) / ln10
    scale = M / y_T if y_T != 0 else 1.0
    return y_dec * scale

def _compute_positions(linear_ticks, T, M, W, A, prefer_method="A"):
    if str(prefer_method).upper() == "A":
        try:
            return _flowutils_forward(linear_ticks, T, M, W, A)
        except Exception:
            pass
    return _asinh_log_hybrid_forward(linear_ticks, T, M, W)

# -----------------------------
# Defensive setter
# -----------------------------
def set_logicle_ticks_defensive(ax,
                                data,
                                T, M, W, A,
                                axis="x",
                                decades_pos=(3, 4, 5, 6),
                                include_zero=True,
                                negative_marker=-1e3,
                                prefer_method="A",
                                fit_to_data=True,
                                verbose=True):
    """
    Applies Flow-style ticks robustly and avoids "all labels stacked at start".

    Parameters
    ----------
    data : array-like
        The actual values currently plotted on the chosen axis (already-transformed data).
        Used for range checks and optional affine fit.
    fit_to_data : bool
        If True and the computed tick positions are wildly off-scale vs. the data range,
        linearly rescale the positions to fit the axis domain while preserving order.
        (Helps when your plotting transform != tick transform.)
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if data.size == 0:
        raise ValueError("No finite data provided to determine axis range.")

    # 1) Build desired linear tick values and pretty labels
    linear_ticks, labels = make_flow_style_ticks(decades_pos=decades_pos,
                                                 include_zero=include_zero,
                                                 negative_marker=negative_marker)

    # 2) Compute positions in "your axis space"
    positions = _compute_positions(linear_ticks, T, M, W, A, prefer_method=prefer_method)

    # 3) Sanity checks: finite & strictly monotone
    mask_finite = np.isfinite(positions)
    if not np.all(mask_finite):
        if verbose:
            bad_idx = np.where(~mask_finite)[0]
            print(f"[logicle ticks] Dropping non-finite positions at indices: {bad_idx}")
        positions = positions[mask_finite]
        labels    = [lab for lab, keep in zip(labels, mask_finite) if keep]
        linear_ticks = linear_ticks[mask_finite]

    # If duplicates (numerically same), drop them to avoid label overlap
    uniq_pos, uniq_idx = np.unique(np.round(positions, 9), return_index=True)
    if uniq_pos.size < positions.size:
        if verbose:
            print("[logicle ticks] Detected coincident tick positions -> de-duplicating.")
        positions = positions[np.sort(uniq_idx)]
        labels    = [labels[i] for i in np.sort(uniq_idx)]
        linear_ticks = linear_ticks[np.sort(uniq_idx)]

    # 4) Optional: affine fit if positions are way off the plotted data range
    dmin, dmax = np.nanmin(data), np.nanmax(data)
    if fit_to_data:
        # Heuristic: if tick span and data span differ by >50x, rescale
        pmin, pmax = float(np.min(positions)), float(np.max(positions))
        span_p = max(pmax - pmin, 1e-12)
        span_d = max(dmax - dmin, 1e-12)
        ratio = span_p / span_d
        if ratio > 50 or ratio < 1/50:
            if verbose:
                print(f"[logicle ticks] Affine-fitting tick positions to data range "
                      f"(span ratio {ratio:.2e}).")
            # Map [pmin,pmax] -> [dmin,dmax]
            positions = (positions - pmin) * (span_d / span_p) + dmin

    # 5) Apply via FixedLocator/FixedFormatter (prevents stacking at origin)
    locator = FixedLocator(positions.tolist())
    formatter = FixedFormatter(labels)

    if axis == "x":
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
        # Ensure ticks are within limits; expand if needed so labels are visible
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(min(xmin, positions.min()), max(xmax, positions.max()))
    elif axis == "y":
        ax.yaxis.set_major_locator(locator)
        ax.yaxis.set_major_formatter(formatter)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(min(ymin, positions.min()), max(ymax, positions.max()))
    else:
        raise ValueError("axis must be 'x' or 'y'")

    return {
        "linear_ticks": linear_ticks,
        "labels": labels,
        "positions": positions,
        "data_range": (dmin, dmax),
    }

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

# -----------------------------
# Superscript label helpers
# -----------------------------
_SUPER_TRANSLATE = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")

def _format_power_of_ten(value: float, superscript: bool = True) -> str:
    """
    Format values that are exact powers of 10 (and their negatives)
    as '10^k'/'−10^k' or with superscripts if superscript=True.
    Assumes value is one of {..., -1e4, -1e3, 0, 1e3, 1e4, 1e5, 1e6, ...}.
    """
    if value == 0:
        return "0"
    sign = -1 if value < 0 else +1
    abs_val = abs(value)
    k = int(round(np.log10(abs_val)))
    if not np.isclose(abs_val, 10**k, rtol=0, atol=1e-9):
        return f"{value:g}"  # fallback for non-decades (won't trigger in your case)
    if superscript:
        exp = str(k).translate(_SUPER_TRANSLATE)
        ten = "10"
        if sign < 0:
            return f"{'-'.translate(_SUPER_TRANSLATE)}{ten}{exp}"
        return f"{ten}{exp}"
    else:
        return f"{'-' if sign < 0 else ''}10^{k}"

def _build_labels(values, superscript=True, skip_values=None, skip_blank=True):
    """
    Build labels for values; optionally BLANK labels for values in skip_values.
    skip_values is compared numerically (e.g., {-1e3, 1e3}).
    """
    if skip_values is None:
        skip_values = set()
    else:
        skip_values = set(float(v) for v in skip_values)

    labels = []
    for v in values:
        if float(v) in skip_values and skip_blank:
            labels.append("")  # leave tick mark, but no label text
        else:
            labels.append(_format_power_of_ten(v, superscript=superscript))
    return labels

# -----------------------------
# Main setter with label skipping
# -----------------------------
def set_fixed_ticks_with_skips(ax,
                               linear_values,
                               positions,
                               axis="x",
                               superscript=True,
                               ensure_visible=True,
                               drop_nonfinite=True,
                               deduplicate=True,
                               skip_label_values=None,
                               label_fontsize=None,
                               also_add_minor_ticks=False):
    """
    Apply a fixed mapping: 'positions' (in current axis units) -> labels derived from 'linear_values',
    but leave labels BLANK for any value present in skip_label_values. The tick mark remains visible.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axis.
    linear_values : sequence of float
        Conceptual linear values you want to show as labels (e.g., [-1e4, -1e3, 0, 1e3, 1e4, 1e5, 1e6]).
    positions : sequence of float
        Where the ticks should appear on the axis (e.g., [100, 900, 1100, 1200, 2000, 2800, 3600]).
    axis : {'x','y'}
        Axis to set.
    superscript : bool
        Use superscript exponents (−10⁴) rather than caret.
    ensure_visible : bool
        If True, expands current axis limits so outermost tick is visible.
    drop_nonfinite : bool
        Drop non-finite positions.
    deduplicate : bool
        Drop duplicate positions (within rounding).
    skip_label_values : sequence of float or None
        Any conceptual values whose labels should be BLANK (ticks still show).
        Example: [-1e3, 1e3] to hide '−10³' and '10³' labels.
    label_fontsize : float or None
        Set major tick label fontsize if provided.
    also_add_minor_ticks : bool
        If True, add a minor tick at every skipped position (purely visual; no labels).

    Returns
    -------
    dict with 'positions' and 'labels' applied.
    """
    positions = np.asarray(positions, dtype=float)
    if drop_nonfinite:
        mask = np.isfinite(positions)
        positions = positions[mask]
        linear_values = [lv for lv, keep in zip(linear_values, mask) if keep]

    if deduplicate and positions.size:
        rounded, idx = np.unique(np.round(positions, 12), return_index=True)
        if rounded.size < positions.size:
            keep = np.sort(idx)
            positions = positions[keep]
            linear_values = [linear_values[i] for i in keep]

    labels = _build_labels(linear_values, superscript=superscript, skip_values=skip_label_values, skip_blank=True)

    # Major ticks: include ALL positions; some labels may be blank by design
    major_locator = FixedLocator(positions.tolist())
    major_formatter = FixedFormatter(labels)

    if axis == "x":
        ax.xaxis.set_major_locator(major_locator)
        ax.xaxis.set_major_formatter(major_formatter)
        if label_fontsize is not None:
            for lbl in ax.get_xticklabels():
                lbl.set_fontsize(label_fontsize)
        if ensure_visible and positions.size:
            xmin, xmax = ax.get_xlim()
            ax.set_xlim(min(xmin, positions.min()), max(xmax, positions.max()))
        if also_add_minor_ticks and skip_label_values:
            # Add minor ticks at the positions that were skipped (purely visual)
            skipped_positions = [p for p, lv in zip(positions, linear_values) if float(lv) in set(map(float, skip_label_values))]
            if skipped_positions:
                ax.xaxis.set_minor_locator(FixedLocator(skipped_positions))
    elif axis == "y":
        ax.yaxis.set_major_locator(major_locator)
        ax.yaxis.set_major_formatter(major_formatter)
        if label_fontsize is not None:
            for lbl in ax.get_yticklabels():
                lbl.set_fontsize(label_fontsize)
        if ensure_visible and positions.size:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(min(ymin, positions.min()), max(ymax, positions.max()))
        if also_add_minor_ticks and skip_label_values:
            skipped_positions = [p for p, lv in zip(positions, linear_values) if float(lv) in set(map(float, skip_label_values))]
            if skipped_positions:
                ax.yaxis.set_minor_locator(FixedLocator(skipped_positions))
    else:
        raise ValueError("axis must be 'x' or 'y'")

    return {"positions": positions, "labels": labels}


# -------------------------- Robust Qt Matplotlib import ----------------------- #
def _load_qt_canvas_strict():
    """
    Strictly load a Qt Matplotlib backend (QtAgg or Qt5Agg).
    Fails with a clear error if only non-Qt backends are available.
    Returns (FigureCanvasQTAgg class, selected_backend_tuple).
    """
    def _force_backend(name: str):
        import matplotlib
        matplotlib.use(name, force=True)
        return matplotlib

    def _try_import(modname: str, attr: str):
        mod = __import__(modname, fromlist=[attr])
        return getattr(mod, attr)

    env = os.environ.get("MPLBACKEND", "").strip().lower()
    cands = []
    if env in {"qtagg", "qt", "qt6agg"}:
        cands = [("QtAgg", "matplotlib.backends.backend_qtagg", "FigureCanvasQTAgg")]
    elif env in {"qt5agg"}:
        cands = [("Qt5Agg", "matplotlib.backends.backend_qt5agg", "FigureCanvasQTAgg")]
    else:
        cands = [
            ("QtAgg",  "matplotlib.backends.backend_qtagg",  "FigureCanvasQTAgg"),
            ("Qt5Agg", "matplotlib.backends.backend_qt5agg", "FigureCanvasQTAgg"),
        ]

    FigureCanvasQTAgg = None
    selected = None
    last_err = None
    for backend_name, modname, attr in cands:
        try:
            mpl = _force_backend(backend_name)
            FigureCanvasQTAgg = _try_import(modname, attr)
            selected = (backend_name, modname, attr)
            last_err = None
            break
        except Exception as e:
            last_err = e
            FigureCanvasQTAgg = None

    if FigureCanvasQTAgg is None:
        raise RuntimeError(
            "Could not load a Qt Matplotlib backend (QtAgg/Qt5Agg). "
            "This GUI needs a Qt backend because the canvas must be a QWidget.\n\n"
            "Fixes:\n"
            "  1) Ensure PySide6 is installed:  pip install --upgrade PySide6\n"
            "  2) Pin compatible versions (examples):\n"
            "       pip install 'matplotlib==3.7.3' 'PySide6==6.6.3.1'\n"
            "  3) Force a Qt backend before imports (PowerShell):\n"
            "       $env:MPLBACKEND='QtAgg'\n"
            "     or (CMD):\n"
            "       set MPLBACKEND=QtAgg\n"
            f"\nLast import error: {repr(last_err)}"
        )

    # sanity: ensure widget subclass
    try:
        from PySide6.QtWidgets import QWidget  # type: ignore
    except Exception:
        QWidget = None
    if QWidget is not None and not issubclass(FigureCanvasQTAgg, QWidget):
        raise RuntimeError("Loaded Matplotlib canvas is not a QWidget. A non-Qt backend was resolved unexpectedly.")

    return FigureCanvasQTAgg, selected

FigureCanvasQTAgg, _MPL_SELECTED = _load_qt_canvas_strict()
from matplotlib.figure import Figure

# ------------------------------- Qt imports ----------------------------------- #
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QFileDialog,
    QGridLayout,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QFrame,
    QSplitter,
    QMessageBox,
    QToolBar,
    QStatusBar,
    QLineEdit,
    QStyle,
    QMenu,
    QToolButton,
    QPushButton,
    QComboBox,
    QSpinBox,
    QCheckBox,
)

# ------------------------------- Config --------------------------------------- #

# DENSITY_TO_COLOR: Dict[str, QtGui.QColor] = {
#     "low": QtGui.QColor("#1f77b4"),    # blue
#     "medium": QtGui.QColor("#7f7f7f"), # grey
#     "high": QtGui.QColor("#d62728"),   # red
#     "na": QtGui.QColor("#ffffff"),     # white
# }

DENSITY_TO_COLOR: Dict[str, QtGui.QColor] = {
    "low": QtGui.QColor("#639754"),    # blue
    "medium": QtGui.QColor("#FFD301"), # grey
    "high": QtGui.QColor("#d62728"),   # red
    "na": QtGui.QColor("#ffffff"),     # white
}

# Alternate colors for marker header labels by Batch
MARKER_BATCH_LABEL_COLORS = [
    QtGui.QColor("#301934"),  # near-black
    QtGui.QColor("#7d7f7c"),  # dark gray
]

DEFAULT_COLOR = QtGui.QColor("#ffffff")  # fallback if density not found
SQUARE_SIZE_PX = 36

# Name of the marker→clone JSON file expected in the data folder
DEFAULT_CLONE_JSON = r"data/marker_to_clone.json"

# --- Default file/folder to auto-load at startup ---
# Edit these two lines to your actual paths:
DEFAULT_COLORMAP_CSV = r"data/cellTypeSpecificClassDensities_final.csv"
DEFAULT_DATA_DIR     = r"data/transformedFCS"

BORDER_COLOR_DEFAULT = QtGui.QColor("#888888")
BORDER_COLOR_HOVER = QtGui.QColor("#333333")
BORDER_COLOR_SELECTED = QtGui.QColor("#000000")

# CLASS -> inner-size scale
CLASS_TO_SCALE = {
    "P": 0.90,  # Primary   (largest)
    "S": 0.70,  # Secondary (medium)
    "T": 0.3,  # Tertiary  (small)
    "":  0.00,  # NA        (no inner filled square)
}

DEFAULT_PREFIX = "universal"

# Scatter plotting
X_DIM_FIXED = "PE-A"
DEFAULT_Y_DIM = "SSC-A"
MAX_SCATTER_POINTS = 200_000  # safety cap for performance; sampled if exceeded
SCATTER_MARKER_SIZE = 2
SCATTER_ALPHA = 0.5
SUPPORTED_DATA_EXTS = {".fcs", ".hdf", ".h5", ".hdf5", ".pkl", ".pickle", ".csv"}
LEGACY_DATA_EXTS = {".hdf", ".h5", ".hdf5", ".pkl", ".pickle", ".csv"}
FLOWKIT_MAX_VALUE = 4194304.0
FLOWKIT_POSITIVE = 5.62
FLOWKIT_WIDTH = -1000.0
FLOWKIT_NEGATIVE = 0.0
NON_FLUORESCENCE_CHANNELS = {
    "time",
    "fsca",
    "fsch",
    "fscw",
    "ssca",
    "ssch",
    "sscw",
    "sscb",
    "sscba",
    "sscbh",
    "sscbw",
}


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").strip().lower())


def _pick_channel_index(channel_names: List[str], requested: str) -> Optional[int]:
    rq = _norm_token(requested)
    for i, ch in enumerate(channel_names):
        if _norm_token(ch) == rq:
            return i
    for i, ch in enumerate(channel_names):
        if rq and rq in _norm_token(ch):
            return i
    return None


def _flatten_flowkit_columns(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex):
        out = df.copy()
        out.columns = [str(c).strip() for c in out.columns]
        return out

    names = [str(n) if n is not None else "" for n in df.columns.names]
    pns_vals: Optional[List[str]] = None
    pnn_vals: Optional[List[str]] = None
    if "pns" in names:
        pns_vals = [str(x).strip() for x in df.columns.get_level_values("pns")]
    if "pnn" in names:
        pnn_vals = [str(x).strip() for x in df.columns.get_level_values("pnn")]

    out = df.copy()
    flat_cols: List[str] = []
    if pns_vals is not None and pnn_vals is not None and len(pns_vals) == len(pnn_vals):
        for pns, pnn in zip(pns_vals, pnn_vals):
            flat_cols.append(pns if pns else pnn)
    else:
        for tup in df.columns:
            vals = [str(x).strip() for x in tup if str(x).strip() and str(x).strip().lower() != "nan"]
            flat_cols.append(vals[0] if vals else "")

    out.columns = [str(c).strip() for c in flat_cols]
    return out


def _is_non_fluorescence_channel(name: str) -> bool:
    n = _norm_token(name)
    if not n:
        return False
    if n in NON_FLUORESCENCE_CHANNELS:
        return True
    if n.endswith("area") or n.endswith("height") or n.endswith("width"):
        if "fsc" in n or "ssc" in n:
            return True
    return False


def _load_fcs_dataframe_for_plot(path: str) -> pd.DataFrame:
    """
    Load FCS and apply the same FlowKit WSPBiex transform used in the main pipeline
    for fluorescence channels while keeping scatter/time channels in linear/raw space.
    """
    info = read_fcs_text_segment(path)
    mm = memmap_fcs_data_float32(path, info)
    raw_cols = [str(c).strip() for c in fcs_channel_names(info["kv"])]
    raw_df = pd.DataFrame(np.asarray(mm, dtype=np.float64), columns=raw_cols)

    try:
        import flowkit as fk  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Loading .fcs in antigenDensityExplorer requires 'flowkit' for logicle/bi-exponential preprocessing. "
            "Install with: py -m pip install flowkit"
        ) from e

    sample = fk.Sample(str(path))
    biex_xform = fk.transforms.WSPBiexTransform(
        max_value=float(FLOWKIT_MAX_VALUE),
        positive=float(FLOWKIT_POSITIVE),
        width=float(FLOWKIT_WIDTH),
        negative=float(FLOWKIT_NEGATIVE),
    )
    sample.apply_transform(biex_xform)

    try:
        xform_df = sample.as_dataframe(source="xform")
    except Exception:
        xform_df = sample.as_dataframe()
    xform_df = _flatten_flowkit_columns(xform_df)

    xform_cols = [str(c).strip() for c in xform_df.columns]
    xform_col_by_norm = {_norm_token(c): c for c in xform_cols}

    out = raw_df.copy()
    for ch in list(out.columns):
        if _is_non_fluorescence_channel(ch):
            continue
        norm = _norm_token(ch)
        xcol = xform_col_by_norm.get(norm)
        if not xcol:
            idx = _pick_channel_index(xform_cols, ch)
            if idx is not None and 0 <= idx < len(xform_cols):
                xcol = xform_cols[idx]
        if xcol and xcol in xform_df.columns:
            out[ch] = pd.to_numeric(xform_df[xcol], errors="coerce").to_numpy(dtype=np.float64)
    return out

# ------------------------------- Data models ---------------------------------- #

@dataclass(frozen=True)
class GridKey:
    celltype: str
    marker: str


class ColorMap:
    """
    Keeps (celltype, marker) -> density AND class, plus ordered lists of labels.

    Expected CSV columns (case-insensitive matching, but typical headers are capitalized):
        - CellType
        - Marker
        - Density
        - Class    (values: NA / blank, or 1/2/3 possibly as 1.0/2.0/3.0)
        - Batch    (ignored)
    """
    def __init__(self):
        self._density_map: Dict[GridKey, str] = {}
        self._class_letter_map: Dict[GridKey, str] = {}     # "P"/"S"/"T"/""
        self._class_name_map: Dict[GridKey, str] = {}       # "Primary"/"Secondary"/"Tertiary"/"NA"
        self.celltypes_ordered: List[str] = []
        self.markers_ordered: List[str] = []
        self._celltype_seen: Set[str] = set()
        self._marker_seen: Set[str] = set()
        self._missing_pairs: List[Tuple[str, str]] = []
        self._batch_map: Dict[GridKey, str] = {}
        self.batches_ordered: List[str] = []          # ADD this line

    @staticmethod
    def _normalize_density(density: str) -> str:
        d = (density or "").strip().lower()
        if d in {"low", "medium", "high", "na"}:
            return d
        if d in {"med", "mid", "int", "intermediate"}:
            return "medium"
        if d in {"lo"}:
            return "low"
        if d in {"hi"}:
            return "high"
        if d in {"", "none", "n/a", "null", "nan"}:
            return "na"
        return "na"

    @staticmethod
    def _normalize_class_to_letter(value) -> Tuple[str, str]:
        """
        Returns (letter, full_name). Accepts numeric codes 1,2,3 (including '1.0'),
        or words (Primary/Secondary/Tertiary), case-insensitive. Others -> NA.
        """
        # Handle true NaN / None early
        if value is None:
            return "", "NA"
        if isinstance(value, float) and math.isnan(value):
            return "", "NA"

        v = str(value).strip().lower()
        if v in {"", "na", "n/a", "nan", "none"}:
            return "", "NA"

        m = re.match(r"^\s*([1-3])(?:\.0+)?\s*$", v)
        if m:
            code = m.group(1)
            if code == "1":
                return "P", "Primary"
            if code == "2":
                return "S", "Secondary"
            if code == "3":
                return "T", "Tertiary"

        if v in {"1", "primary", "p"}:
            return "P", "Primary"
        if v in {"2", "secondary", "s"}:
            return "S", "Secondary"
        if v in {"3", "tertiary", "t"}:
            return "T", "Tertiary"

        return "", "NA"

    def set_density(self, celltype: str, marker: str, value: str):
        key = GridKey(celltype, marker)
        self._density_map[key] = self._normalize_density(value)

    def set_class(self, celltype: str, marker: str, value):
        # accept "P"/"S"/"T"/"" or 1/2/3/NA etc.
        letter, fullname = self._normalize_class_to_letter(value)
        key = GridKey(celltype, marker)
        self._class_letter_map[key] = letter
        self._class_name_map[key] = fullname

    def clear(self):
        self._density_map.clear()
        self._class_letter_map.clear()
        self._class_name_map.clear()
        self.celltypes_ordered.clear()
        self.markers_ordered.clear()
        self._celltype_seen.clear()
        self._marker_seen.clear()
        self._missing_pairs.clear()
        self._batch_map.clear()
        self.batches_ordered.clear()                  # ADD this line

    def get_marker_batch(self, marker: str) -> str:
        """
        Return a representative Batch for a marker.
        Uses the first non-empty Batch seen across ordered celltypes.
        If none present, returns "".
        """
        for ct in self.celltypes_ordered:
            b = self._batch_map.get(GridKey(ct, marker), "")
            if b:
                return b
        return ""

    def batch_index(self, batch: str) -> int:
        """
        Index of batch in first-seen order; 0 if unknown/empty.
        """
        try:
            return self.batches_ordered.index(batch)
        except ValueError:
            return 0

    def load_from_csv(self, path: str) -> None:
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError("Color map CSV is empty.")

        # Normalize column names to lowercase for matching
        cols_lower = {c.lower().strip(): c for c in df.columns}

        def get_col(name_lower: str) -> Optional[str]:
            return cols_lower.get(name_lower)

        col_batch    = get_col("batch")   # optional
        col_celltype = get_col("celltype")
        col_marker   = get_col("marker")
        col_density  = get_col("density")
        col_class    = get_col("class")   # optional

        if any(c is None for c in [col_celltype, col_marker, col_density]):
            raise ValueError(
                "CSV must include columns: CellType, Marker, Density "
                "(case-insensitive; 'Class' optional, 'Batch' ignored)."
            )

        use_cols = [col_celltype, col_marker, col_density] \
                + ([col_class] if col_class else []) \
                + ([col_batch] if col_batch else [])
        df = df[use_cols].copy()

        df.rename(columns={
            col_celltype: "CellType",
            col_marker:   "Marker",
            col_density:  "Density",
            **({col_class: "Class"} if col_class else {}),
            **({col_batch: "Batch"} if col_batch else {}),
        }, inplace=True)

        # Clean strings for the mandatory columns
        for c in ["CellType", "Marker", "Density"]:
            df[c] = df[c].astype(str).str.strip()
        if "Batch" in df.columns:
            df["Batch"] = df["Batch"].astype(str).str.strip()
        # DO NOT coerce Class to string; keep NaNs as NaNs so parser can detect them

        self.clear()

        for _, row in df.iterrows():
            ct = str(row["CellType"])
            mk = str(row["Marker"])
            dn = self._normalize_density(str(row["Density"]))
            if ct not in self._celltype_seen:
                self._celltype_seen.add(ct)
                self.celltypes_ordered.append(ct)
            if mk not in self._marker_seen:
                self._marker_seen.add(mk)
                self.markers_ordered.append(mk)

            key = GridKey(ct, mk)
            self._density_map[key] = dn

            if "Class" in row:
                letter, fullname = self._normalize_class_to_letter(row["Class"])
            else:
                letter, fullname = "", "NA"
            self._class_letter_map[key] = letter
            self._class_name_map[key] = fullname

            batch_val = str(row["Batch"]) if "Batch" in df.columns else ""
            self._batch_map[key] = batch_val

            # Track new batches in order of first appearance
            if batch_val and (batch_val not in self.batches_ordered):   # ADD this block
                self.batches_ordered.append(batch_val)

        # Coverage check (non-fatal)
        for ct in self.celltypes_ordered:
            for mk in self.markers_ordered:
                if GridKey(ct, mk) not in self._density_map:
                    self._missing_pairs.append((ct, mk))

    def get_density(self, celltype: str, marker: str) -> str:
        return self._density_map.get(GridKey(celltype, marker), "na")

    def get_color(self, celltype: str, marker: str) -> QtGui.QColor:
        return DENSITY_TO_COLOR.get(self.get_density(celltype, marker), DEFAULT_COLOR)

    def get_class_letter(self, celltype: str, marker: str) -> str:
        return self._class_letter_map.get(GridKey(celltype, marker), "")

    def get_class_name(self, celltype: str, marker: str) -> str:
        return self._class_name_map.get(GridKey(celltype, marker), "NA")

    def to_matrix_dataframe(self) -> pd.DataFrame:
        """
        Export the matrix of Density strings (row=CellType, cols=Marker) for convenience.
        """
        if not self.celltypes_ordered or not self.markers_ordered:
            raise ValueError("No data loaded.")
        data = []
        for ct in self.celltypes_ordered:
            row = [ct]
            for mk in self.markers_ordered:
                row.append(self.get_density(ct, mk))
            data.append(row)
        columns = ["CellType"] + self.markers_ordered
        return pd.DataFrame(data, columns=columns)

    def missing_pairs(self) -> List[Tuple[str, str]]:
        return list(self._missing_pairs)
    
    def _class_letter_to_code(self, letter: str) -> str:
        """
        Map overlay letter -> CSV code: P->'1', S->'2', T->'3', ''->'NA'
        """
        m = {"P": "1", "S": "2", "T": "3", "": "NA"}
        return m.get((letter or "").upper(), "NA")

    def _density_for_csv(self, density_norm: str) -> str:
        """
        Map normalized density ('low','medium','high','na') -> CSV display ('Low','Medium','High','NA').
        """
        d = (density_norm or "").lower()
        if d == "low":
            return "Low"
        if d == "medium":
            return "Medium"
        if d == "high":
            return "High"
        return "NA"

    def to_long_colormap_dataframe(self) -> pd.DataFrame:
        """
        Build a long-form DataFrame with columns:
        CellType, Batch, Marker, Class, Density
        using current in-memory maps (including any edits).
        - Class is exported as codes: '1','2','3','NA'
        - Density is exported as 'Low','Medium','High','NA'
        """
        if not self.celltypes_ordered or not self.markers_ordered:
            raise ValueError("No data loaded.")

        rows = []
        for ct in self.celltypes_ordered:
            for mk in self.markers_ordered:
                key = GridKey(ct, mk)
                dens_norm = self._density_map.get(key, "na")
                cls_letter = self._class_letter_map.get(key, "")
                batch = self._batch_map.get(key, "")

                rows.append({
                    "CellType": ct,
                    "Batch": batch,
                    "Marker": mk,
                    "Class": self._class_letter_to_code(cls_letter),
                    "Density": self._density_for_csv(dens_norm),
                })
        return pd.DataFrame(rows, columns=["CellType", "Batch", "Marker", "Class", "Density"])


class MatrixModel:
    """
    Holds ordered celltypes and markers and constructs expected pickle filenames.
    """
    def __init__(self):
        self.celltypes: List[str] = []
        self.markers: List[str] = []
        self.prefix: str = DEFAULT_PREFIX

    def load_from_colormap(self, cmap: ColorMap) -> None:
        self.celltypes = list(cmap.celltypes_ordered)
        self.markers = list(cmap.markers_ordered)

    @staticmethod
    def _safe(s: str) -> str:
        s = s.strip()
        s = re.sub(r"\s+", "_", s)
        s = re.sub(r"[^A-Za-z0-9_.\-]+", "", s)
        return s

    def set_prefix(self, prefix: str):
        self.prefix = prefix.strip() or DEFAULT_PREFIX

    def pickle_filename_for(self, celltype: str, marker: str) -> str:
        # ORDER: PREFIX_MARKER_CELLTYPE.h5  (marker BEFORE celltype)
        return f"{self._safe(self.prefix)}_{self._safe(marker)}_{self._safe(celltype)}.hdf"

# ------------------------- Matplotlib canvas widget --------------------------- #

class MplCanvas(FigureCanvasQTAgg):
    def __init__(self):
        self.fig = Figure(figsize=(5, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)

# ------------------------------ Grid square UI -------------------------------- #

class GridSquare(QFrame):
    clicked = QtCore.Signal(str, str)  # celltype, marker

    def __init__(
        self,
        celltype: str,
        marker: str,
        color: QtGui.QColor,
        class_letter: str = "",   # "P"/"S"/"T"/""
        tooltip: str = "",
    ):
        super().__init__()
        self.celltype = celltype
        self.marker = marker
        self._color = color
        self._class_letter = (class_letter or "").strip().upper()
        self._selected = False

        self.setFixedSize(SQUARE_SIZE_PX, SQUARE_SIZE_PX)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tooltip)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

    def set_selected(self, selected: bool):
        self._selected = selected
        self.update()

    def set_color_and_class(self, color: QtGui.QColor, class_letter: str):
        self._color = color
        self._class_letter = (class_letter or "").strip().upper()
        self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.celltype, self.marker)

    def _inner_scale(self) -> float:
        return CLASS_TO_SCALE.get(self._class_letter, 0.0)

    def paintEvent(self, event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect_outer = self.rect().adjusted(1, 1, -1, -1)

        # Background (white ensures NA density looks blank)
        painter.setBrush(QtGui.QBrush(Qt.white))
        painter.setPen(Qt.NoPen)
        painter.drawRect(rect_outer)

        # Border
        border_color = BORDER_COLOR_DEFAULT
        if self._selected:
            border_color = BORDER_COLOR_SELECTED
        elif self.underMouse():
            border_color = BORDER_COLOR_HOVER
        painter.setPen(QtGui.QPen(border_color, 2))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect_outer)

        # Inner colored square whose size depends on class
        scale = self._inner_scale()
        if scale > 0:
            w = rect_outer.width()
            h = rect_outer.height()
            inner_w = int(w * scale)
            inner_h = int(h * scale)
            dx = (w - inner_w) // 2
            dy = (h - inner_h) // 2
            rect_inner = QtCore.QRect(
                rect_outer.x() + dx,
                rect_outer.y() + dy,
                inner_w,
                inner_h
            )
            painter.setBrush(QtGui.QBrush(self._color))
            painter.setPen(Qt.NoPen)
            painter.drawRect(rect_inner)

# ------------------------------ Right panel UI -------------------------------- #

class RightPanel(QWidget):
    densityChanged = QtCore.Signal(str)   # values: "low","medium","high","na"
    classChanged   = QtCore.Signal(str)   # values: "","P","S","T"

    def __init__(self):
        super().__init__()
        self._current_file: Optional[str] = None
        self._df_cache: Optional[pd.DataFrame] = None
        self._x_col_name: str = X_DIM_FIXED

        self.title_label = QLabel("No selection")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        
        self._current_marker = None  # add this line

        # Controls: y-axis selector
        self.y_label = QLabel("Y axis:")
        self.y_combo = QComboBox()
        self.y_combo.currentTextChanged.connect(self._on_y_changed)

        # --- Editors for selected square's metadata ---
        self.edit_density_label = QLabel("Density:")
        self.edit_density_combo = QComboBox()
        self.edit_density_combo.addItems(["low", "medium", "high", "na"])
        self.edit_density_combo.currentTextChanged.connect(self._emit_density_changed)

        self.edit_class_label = QLabel("Class:")
        self.edit_class_combo = QComboBox()
        # Display nice names, but keep a mapping to letters
        self._class_display_to_letter = {
            "NA": "",
            "Primary": "P",
            "Secondary": "S",
            "Tertiary": "T",
        }
        for name in ["NA", "Primary", "Secondary", "Tertiary"]:
            self.edit_class_combo.addItem(name)
        self.edit_class_combo.currentTextChanged.connect(self._emit_class_changed)

        # Optional controls: cap points + alpha (to keep UI snappy for huge files)
        self.cap_label = QLabel("Max points:")
        self.cap_spin = QSpinBox()
        self.cap_spin.setRange(1000, 2_000_000)
        self.cap_spin.setSingleStep(5000)
        self.cap_spin.setValue(MAX_SCATTER_POINTS)
        self.cap_spin.valueChanged.connect(self._replot)

        self.alpha_label = QLabel("Alpha:")
        self.alpha_spin = QDoubleSpinBoxFixed()
        self.alpha_spin.setRange(0.05, 1.0)
        self.alpha_spin.setSingleStep(0.05)
        self.alpha_spin.setValue(SCATTER_ALPHA)
        self.alpha_spin.valueChanged.connect(self._replot)
        
        self._colorbar = None  # add this line

        controls = QHBoxLayout()
        controls.addWidget(self.y_label)
        controls.addWidget(self.y_combo, 1)
        controls.addSpacing(12)
        controls.addWidget(self.cap_label)
        controls.addWidget(self.cap_spin)
        controls.addSpacing(12)
        controls.addSpacing(12)
        controls.addWidget(self.edit_density_label)
        controls.addWidget(self.edit_density_combo)
        controls.addSpacing(12)
        controls.addWidget(self.edit_class_label)
        controls.addWidget(self.edit_class_combo)

        # Matplotlib canvas
        self.canvas = MplCanvas()

        # Info label
        self.info_label = QLabel("")
        self.info_label.setTextFormat(Qt.RichText)
        self.info_label.setWordWrap(True)

        v = QVBoxLayout(self)
        v.addWidget(self.title_label)
        v.addLayout(controls)
        v.addWidget(self.canvas, 1)
        v.addWidget(self.info_label)
        
        self._clone_map: dict[str, str] | None = None

    def set_clone_map(self, clone_map: dict[str, str] | None):
        """Provide a marker→clone mapping (or None)."""
        self._clone_map = clone_map or {}

    def _emit_density_changed(self, txt: str):
        # forward normalized lower-case density
        self.densityChanged.emit(txt.strip().lower())

    def _emit_class_changed(self, txt: str):
        # map display name -> letter
        letter = self._class_display_to_letter.get(txt.strip(), "")
        self.classChanged.emit(letter)

    def set_metadata_editors(self, density_value: str, class_letter: str):
        """
        Sync comboboxes to reflect current selection's metadata.
        density_value: "low"/"medium"/"high"/"na"
        class_letter:  "","P","S","T"
        """
        # block signals to avoid spurious updates while setting
        b1 = self.edit_density_combo.blockSignals(True)
        try:
            self.edit_density_combo.setCurrentText((density_value or "na").lower())
        finally:
            self.edit_density_combo.blockSignals(b1)

        # find display name from letter
        letter_to_name = {"": "NA", "P": "Primary", "S": "Secondary", "T": "Tertiary"}
        disp = letter_to_name.get((class_letter or "").upper(), "NA")

        b2 = self.edit_class_combo.blockSignals(True)
        try:
            idx = self.edit_class_combo.findText(disp)
            if idx >= 0:
                self.edit_class_combo.setCurrentIndex(idx)
        finally:
            self.edit_class_combo.blockSignals(b2)

    def set_current_marker(self, marker: Optional[str]):
        self._current_marker = marker

    def set_selection_title(self, celltype: str, marker: str, data_path: Optional[str]):
        base = f"<b>{html.escape(celltype)}</b> × <b>{html.escape(marker)}</b>"
        if data_path:
            base += f" &nbsp;—&nbsp; <code>{html.escape(os.path.basename(data_path))}</code>"
        self.title_label.setText(base)

    def set_current_file(self, fpath: Optional[str]):
        self._current_file = fpath

    def _on_y_changed(self, _text: str):
        self._replot()

    def _set_channels(self, df: pd.DataFrame):
        # Numeric columns only
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Require X present
        x_idx = _pick_channel_index([str(c) for c in num_cols], X_DIM_FIXED)
        if x_idx is None:
            raise ValueError(f"Required x-dimension '{X_DIM_FIXED}' not found among numeric columns.")
        self._x_col_name = str(num_cols[int(x_idx)])

        # Y choices exclude X
        y_choices = [str(c) for c in num_cols if str(c) != self._x_col_name]

        # Update combo
        prev_block = self.y_combo.blockSignals(True)
        self.y_combo.clear()
        for c in y_choices:
            self.y_combo.addItem(c)
        # Default Y = DEFAULT_Y_DIM if present, else first
        y_idx = _pick_channel_index(y_choices, DEFAULT_Y_DIM)
        if y_idx is not None:
            self.y_combo.setCurrentIndex(int(y_idx))
        elif y_choices:
            self.y_combo.setCurrentIndex(0)
        self.y_combo.blockSignals(prev_block)

    def load_dataframe(self):
        """
        Read the selected data file into cache and set up y-axis choices.
        Supports gated .fcs exports and legacy .hdf/.pkl data files.
        """
        self._df_cache = None
        if not self._current_file:
            return

        path = Path(self._current_file)
        ext = path.suffix.lower()
        if ext == ".fcs":
            df = _load_fcs_dataframe_for_plot(str(path))
        elif ext in {".hdf", ".h5", ".hdf5"}:
            df = pd.read_hdf(path)
        elif ext in {".pkl", ".pickle"}:
            df = pd.read_pickle(path)
        elif ext == ".csv":
            df = pd.read_csv(path)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        # No special index expected; ensure columns exist
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Loaded data is not a pandas DataFrame.")
        if df.empty:
            raise ValueError("DataFrame is empty.")

        # Setup channels
        self._set_channels(df)
        self._df_cache = df

    def _replot(self):
        """
        Plot scatter: x = 'PE-A', y = selected combo.
        """
        # Fully reset axes to avoid cumulative layout changes from prior colorbars
        self.canvas.fig.clf()
        self.canvas.ax = self.canvas.fig.add_subplot(111)
        self._colorbar = None

        if self._df_cache is None:
            self.canvas.ax.set_title("No data")
            self.canvas.draw()
            return

        try:
            df = self._df_cache

            x_col = self._x_col_name or X_DIM_FIXED
            x = pd.to_numeric(df[x_col], errors="coerce").to_numpy()
            y_dim = self.y_combo.currentText().strip()
            if not y_dim:
                self.canvas.ax.set_title("Select a Y axis")
                self.canvas.draw()
                return
            y = pd.to_numeric(df[y_dim], errors="coerce").to_numpy()

            mask = np.isfinite(x) & np.isfinite(y)
            x = x[mask]
            y = y[mask]

            n = x.size
            cap = int(self.cap_spin.value())
            if n > cap:
                # Random sample without replacement
                idx = np.random.choice(n, size=cap, replace=False)
                x = x[idx]
                y = y[idx]
                n = cap

            # Clear old colorbar (if any)
            if self._colorbar is not None:
                try:
                    self._colorbar.remove()
                except Exception:
                    pass
                self._colorbar = None

            hb = self.canvas.ax.hexbin(
                x, y,
                gridsize=200,
                mincnt=1,
                norm=LogNorm(),
            )

            # Put the colorbar in a fixed-width inset to the right of the axes
            cax = inset_axes(
                self.canvas.ax,
                width="3%", height="100%",
                loc="lower left",
                bbox_to_anchor=(1.02, 0.0, 1, 1),  # anchor just to the right of the axes
                bbox_transform=self.canvas.ax.transAxes,
                borderpad=0,
            )

            # Remove previous colorbar if it exists
            if getattr(self, "_colorbar", None) is not None:
                try:
                    self._colorbar.remove()
                except Exception:
                    pass
                self._colorbar = None

            self._colorbar = self.canvas.fig.colorbar(hb, cax=cax)
            self._colorbar.set_label("Event count (log scale)")

            if self._current_marker:
                clone = ""
                if getattr(self, "_clone_map", None):
                    clone = self._clone_map.get(self._current_marker.strip(), "")
                if clone:
                    xlabel = f"{x_col} ({self._current_marker} • {clone})"
                else:
                    xlabel = f"{x_col} ({self._current_marker})"
            else:
                xlabel = x_col
            self.canvas.ax.set_xlabel(xlabel)
            self.canvas.ax.set_ylabel(y_dim)
            self.canvas.ax.set_title(os.path.basename(self._current_file))

            # info = set_logicle_ticks_defensive(
            #     ax=self.canvas.ax,
            #     data=df[X_DIM_FIXED].values,
            #     T=T, M=M, W=W, A=A,
            #     axis="x",
            #     decades_pos=(3, 4, 5, 6),
            #     include_zero=True,
            #     negative_marker=-1e3,
            #     prefer_method="A",   # try exact with flowutils; fallback otherwise
            #     fit_to_data=True,    # auto-rescale if your data's “units” differ
            #     verbose=False
            # )
            # Your mapping:
            linear_values = [-1e4, -1e3, 0, 1e3, 1e4, 1e5, 1e6]
            positions     = [  100,   1000,1100,1200, 2000, 2800, 3600]

            # We'll SKIP labels for −10^3 and 10^3, but keep their tick marks.
            skip_values = [-1e3, 1e3]
            ax = self.canvas.ax
            info = set_fixed_ticks_with_skips(
                    ax=ax,
                    linear_values=linear_values,
                    positions=positions,
                    axis="x",
                    superscript=True,         # superscript exponents
                    ensure_visible=True,      # expand xlim if needed
                    drop_nonfinite=True,
                    deduplicate=True,
                    skip_label_values=skip_values,   # <<--- hide labels here (ticks remain)
                    label_fontsize=None,
                    also_add_minor_ticks=True        # optional: show minor ticks at skipped positions
                )

            # Optional cosmetics so you can see minor ticks clearly:
            ax.tick_params(axis="x", which="minor", length=4)  # make minor tick marks visible
            ax.tick_params(axis="x", which="major", length=7)
            ax.set_xlim([0,4065])

            if 'SSC' in y_dim or 'FSC' in y_dim:
                pass
            else:
                info = set_fixed_ticks_with_skips(
                        ax=ax,
                        linear_values=linear_values,
                        positions=positions,
                        axis="y",
                        superscript=True,         # superscript exponents
                        ensure_visible=True,      # expand xlim if needed
                        drop_nonfinite=True,
                        deduplicate=True,
                        skip_label_values=skip_values,   # <<--- hide labels here (ticks remain)
                        label_fontsize=None,
                        also_add_minor_ticks=True        # optional: show minor ticks at skipped positions
                    )
                ax.tick_params(axis="y", which="minor", length=4)  # make minor tick marks visible
                ax.tick_params(axis="y", which="major", length=7)
                ax.set_ylim([0,4000])
                # info = set_logicle_ticks_defensive(
                #     ax=self.canvas.ax,
                #     data=df[y_dim].values,
                #     T=T, M=M, W=W, A=A,
                #     axis="y",
                #     decades_pos=(3, 4, 5, 6),
                #     include_zero=True,
                #     negative_marker=-1e3,
                #     prefer_method="A",   # try exact with flowutils; fallback otherwise
                #     fit_to_data=True,    # auto-rescale if your data's “units” differ
                #     verbose=False
                # )

            #self.canvas.ax.set_ylim([0,4096])
            #self.canvas.fig.tight_layout()
            self.canvas.draw()

            info_html = (
                f"<b>Points plotted:</b> {n:,} "
                f"(from {self._df_cache.shape[0]:,} raw rows)<br>"
                f"<b>X:</b> {html.escape(str(x_col))} &nbsp; "
                f"<b>Y:</b> {html.escape(y_dim)}"
            )
            self.info_label.setText(info_html)

        except Exception as e:
            tb = traceback.format_exc()
            self.canvas.ax.clear()
            self.canvas.ax.set_title("Error rendering scatter")
            self.canvas.draw()
            self.info_label.setText(
                f"<b>Error:</b> Failed to plot scatter.<br>"
                f"<pre style='white-space:pre-wrap'>{html.escape(str(e))}</pre>"
                f"<details><summary>Traceback</summary><pre>{html.escape(tb)}</pre></details>"
            )

    def plot_from_file(self, data_path: Optional[str]):
        """
        Convenience: load DF and plot once (called by main window when a square is clicked).
        """
        self.set_current_file(data_path)
        self.info_label.setText("")
        if not data_path:
            self.canvas.ax.clear()
            self.canvas.ax.set_title("File not found")
            self.canvas.draw()
            return
        try:
            self.load_dataframe()
            self._replot()
        except Exception as e:
            tb = traceback.format_exc()
            self.canvas.ax.clear()
            self.canvas.ax.set_title("Error loading data")
            self.canvas.draw()
            self.info_label.setText(
                f"<b>Error:</b> {html.escape(str(e))}"
                f"<details><summary>Traceback</summary><pre>{html.escape(tb)}</pre></details>"
            )

class QDoubleSpinBoxFixed(QtWidgets.QDoubleSpinBox):
    """
    Small helper to avoid locale weirdness and to always show one/two decimals nicely.
    """
    def textFromValue(self, value: float) -> str:
        return f"{value:.2f}"

# ------------------------------ Main window UI -------------------------------- #

class FlowGridWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FlowGrid Viewer — Scatter (Gated FCS / HDF)")
        self.resize(1400, 900)

        # Data models
        self.matrix = MatrixModel()
        self.colors = ColorMap()

        # Paths / settings
        self.colors_csv_path: Optional[str] = None
        self.data_dir: Optional[str] = None  # where data files live (.fcs/.hdf/.pkl/.csv)
        self.prefix: str = DEFAULT_PREFIX
        self._row_label_overrides: dict[str, str] = {'Classical':'Classical_Mono','NonClassical':'Nonclassical_Mono','Transitional':'Transitional_Mono','CD4':'CD4_T','CD8':'CD8_T'}  # display-name overrides for celltype labels

        # UI
        self._make_toolbar()
        self._make_central()
        self.setStatusBar(QStatusBar())

        # State
        self._squares: Dict[Tuple[str, str], GridSquare] = {}
        self._selected_key: Optional[GridKey] = None
        self._data_file_index: Dict[Tuple[str, str], List[str]] = {}

        # Log chosen MPL backend to console (helpful on new machines)
        try:
            print("[Matplotlib] Using:", _MPL_SELECTED)
        except Exception:
            pass
        
        self._auto_bootstrap_defaults()
        self.rebuild_grid()

    # --------------------------- UI building blocks --------------------------- #
    def _auto_bootstrap_defaults(self):
        """
        Auto-load defaults in dev, onedir, and onefile (PyInstaller) builds.

        Priority for the *data* folder:
        1) onedir: Path(sys.executable).parent / "data"
        2) onefile: Path(sys._MEIPASS) / "data"
        3) dev: _abs_from_app_dir(DEFAULT_DATA_DIR)

        If a 'transformedFCS' subfolder exists inside the chosen data folder,
        prefer that as self.data_dir. CSV is searched first in the chosen data
        folder (same basename as DEFAULT_COLORMAP_CSV), then falls back to the
        dev-resolved DEFAULT_COLORMAP_CSV path.
        """
        import sys
        from pathlib import Path
        import os, html

        # --- Resolve frozen/dev roots ---
        exe_data_dir = None
        try:
            if getattr(sys, "frozen", False):
                exe_data_dir = Path(sys.executable).parent / "data"  # onedir
        except Exception:
            exe_data_dir = None

        bundled_data_dir = None
        try:
            if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
                bundled_data_dir = Path(sys._MEIPASS) / "data"        # onefile
        except Exception:
            bundled_data_dir = None

        # Dev-resolved (your existing helper keeps working)
        data_dir_path_fs = _abs_from_app_dir(DEFAULT_DATA_DIR)          # <app_dir>/data/...
        cmap_csv_path_fs = _abs_from_app_dir(DEFAULT_COLORMAP_CSV)      # <app_dir>/data/...csv

        # --- Choose data folder (onedir → onefile → dev) ---
        data_dir_path: Path | None = None
        for cand in (exe_data_dir, bundled_data_dir, data_dir_path_fs):
            if cand and Path(cand).is_dir():
                data_dir_path = Path(cand)
                break

        # Set self.data_dir once; prefer 'transformedFCS' if present
        try:
            if data_dir_path and data_dir_path.is_dir():
                tfcs = data_dir_path / "transformedFCS"
                self.data_dir = str(tfcs if tfcs.is_dir() else data_dir_path)
                self._reindex_data_files()
                self.statusBar().showMessage(f"Data directory set: {self.data_dir}", 3000)
        except Exception:
            pass

        # --- Choose colormap CSV (prefer the chosen data folder, then dev fallback) ---
        cmap_csv_path: Path | None = None
        csv_name = Path(DEFAULT_COLORMAP_CSV).name
        csv_candidates: list[Path] = []
        if data_dir_path and data_dir_path.is_dir():
            csv_candidates.append(data_dir_path / csv_name)   # e.g., <exe>/data/<csv>
        if cmap_csv_path_fs:
            csv_candidates.append(Path(cmap_csv_path_fs))     # dev fallback

        for cand in csv_candidates:
            try:
                if Path(cand).is_file():
                    cmap_csv_path = Path(cand)
                    break
            except Exception:
                continue

        # --- Load CSV and build grid (if found) ---
        try:
            if cmap_csv_path and cmap_csv_path.is_file():
                self.colors.load_from_csv(str(cmap_csv_path))
                self.colors_csv_path = str(cmap_csv_path)
                self.matrix.load_from_colormap(self.colors)
                self.matrix.set_prefix(self.prefix)
                self._reindex_data_files()

                n_pairs = len(self.colors.celltypes_ordered) * len(self.colors.markers_ordered)
                msg = (f"Color map: <b>{html.escape(cmap_csv_path.name)}</b> — "
                    f"{len(self.colors.celltypes_ordered)} celltypes × "
                    f"{len(self.colors.markers_ordered)} markers "
                    f"= {n_pairs} squares")
                if self.colors.missing_pairs():
                    msg += f" &nbsp; <span style='color:#b00'>(Warning: {len(self.colors.missing_pairs())} missing pairs)</span>"
                self.header_info.setText(msg)

                self.rebuild_grid()
                self._refresh_right_panel_clone_map()
                self.statusBar().showMessage("Loaded default color map and data directory.", 4000)
        except Exception as e:
            self.statusBar().showMessage(f"Failed to auto-load defaults: {e}", 5000)


    def _make_toolbar(self):
        tb = QToolBar("Main")
        tb.setIconSize(QtCore.QSize(20, 20))
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(tb)

        # Load color map CSV
        act_load_colors = QtGui.QAction(
            self.style().standardIcon(QStyle.SP_DirOpenIcon),
            "1) Load Color Map CSV (Required First)",
            self,
        )
        act_load_colors.setToolTip("Step 1: Choose the class/density color map CSV.")
        act_load_colors.setStatusTip("Step 1: Choose the class/density color map CSV.")
        act_load_colors.triggered.connect(self.action_load_colors_csv)
        tb.addAction(act_load_colors)

        # Set data directory
        act_set_data_dir = QtGui.QAction(
            self.style().standardIcon(QStyle.SP_DirOpenIcon),
            "2) Load Gated FCS Folder (Required)",
            self,
        )
        act_set_data_dir.setToolTip("Step 2: Choose the folder containing gated FCS (or legacy HDF/PKL) files.")
        act_set_data_dir.setStatusTip("Step 2: Choose the folder containing gated FCS (or legacy HDF/PKL) files.")
        act_set_data_dir.triggered.connect(self.action_set_data_directory)
        tb.addAction(act_set_data_dir)

        # Make required setup steps visually prominent.
        for act in (act_load_colors, act_set_data_dir):
            w = tb.widgetForAction(act)
            if isinstance(w, QToolButton):
                f = w.font()
                f.setBold(True)
                w.setFont(f)
                w.setStyleSheet("QToolButton { padding: 6px 10px; }")

        tb.addSeparator()

        # Prefix controls
        tb.addWidget(QLabel(" Prefix: "))
        self.prefix_edit = QLineEdit(self)
        self.prefix_edit.setText(self.prefix)
        self.prefix_edit.setFixedWidth(180)
        tb.addWidget(self.prefix_edit)

        btn_apply_prefix = QPushButton("Apply")
        btn_apply_prefix.clicked.connect(self.action_apply_prefix)
        tb.addWidget(btn_apply_prefix)

        tb.addSeparator()

        # Export menu
        export_menu = QMenu("Export", self)
        export_matrix = QtGui.QAction("Export Inferred Matrix CSV…", self)
        export_matrix.triggered.connect(self.action_export_matrix_csv)
        export_menu.addAction(export_matrix)

        export_btn = QToolButton()
        export_btn.setText("Export")
        export_btn.setPopupMode(QToolButton.InstantPopup)
        export_btn.setMenu(export_menu)
        tb.addWidget(export_btn)

        tb.addSeparator()

        # Rebuild
        reload_grid = QtGui.QAction(self.style().standardIcon(QStyle.SP_BrowserReload), "Rebuild Grid", self)
        reload_grid.triggered.connect(self.rebuild_grid)
        tb.addAction(reload_grid)

        tb.addSeparator()

        legend_act = QtGui.QAction("Legend", self)
        legend_act.triggered.connect(self.show_legend)
        tb.addAction(legend_act)

    def _make_central(self):
        splitter = QSplitter()
        splitter.setOrientation(Qt.Horizontal)

        # Left: scrollable grid + headers
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        self.header_info = QLabel("Load a Color Map CSV to begin.")
        self.header_info.setWordWrap(True)
        left_layout.addWidget(self.header_info)

        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setSpacing(4)
        self.grid_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.grid_widget)
        left_layout.addWidget(scroll, 1)

        splitter.addWidget(left_container)

        # Right: scatter plot + info
        self.right_panel = RightPanel()
        splitter.addWidget(self.right_panel)

        splitter.setSizes([800, 600])
        self.setCentralWidget(splitter)

        self.right_panel.densityChanged.connect(self._on_density_changed)
        self.right_panel.classChanged.connect(self._on_class_changed)

    def _load_manifest_lookup(self, root: Path) -> Dict[str, Tuple[str, str]]:
        out: Dict[str, Tuple[str, str]] = {}
        candidates = [
            root / "gated_export_manifest.csv",
            root.parent / "gated_export_manifest.csv",
        ]
        for mp in candidates:
            if not mp.is_file():
                continue
            try:
                df = pd.read_csv(mp)
            except Exception:
                continue
            if df.empty:
                continue
            col_map = {_norm_token(str(c)): str(c) for c in df.columns}
            file_col = col_map.get("outputfile") or col_map.get("samplefile") or col_map.get("fcsfilename") or col_map.get("filename")
            marker_col = col_map.get("marker")
            gate_col = col_map.get("exportgatename") or col_map.get("gatename") or col_map.get("gate")
            status_col = col_map.get("status")
            if not file_col or not marker_col or not gate_col:
                continue
            for _, row in df.iterrows():
                if status_col:
                    st = str(row.get(status_col, "")).strip().lower()
                    if st and st not in {"written", "exists_skip"}:
                        continue
                fn = str(row.get(file_col, "")).strip()
                mk = str(row.get(marker_col, "")).strip()
                ct = str(row.get(gate_col, "")).strip()
                if fn and mk and ct:
                    out[fn.lower()] = (mk, ct)
            if out:
                break
        return out

    def _match_marker_celltype_from_stem(self, stem: str) -> Optional[Tuple[str, str]]:
        stem_norm = _norm_token(stem)
        if not stem_norm:
            return None
        marker_match: Optional[str] = None
        for mk in sorted(self.matrix.markers, key=lambda x: len(_norm_token(x)), reverse=True):
            mk_norm = _norm_token(mk)
            if not mk_norm:
                continue
            if stem_norm.startswith(mk_norm):
                marker_match = mk
                break
        if marker_match is None:
            for mk in sorted(self.matrix.markers, key=lambda x: len(_norm_token(x)), reverse=True):
                mk_norm = _norm_token(mk)
                if mk_norm and mk_norm in stem_norm:
                    marker_match = mk
                    break

        celltype_match: Optional[str] = None
        for ct in sorted(self.matrix.celltypes, key=lambda x: len(_norm_token(x)), reverse=True):
            ct_norm = _norm_token(ct)
            if not ct_norm:
                continue
            if stem_norm.endswith(ct_norm):
                celltype_match = ct
                break
        if celltype_match is None:
            for ct in sorted(self.matrix.celltypes, key=lambda x: len(_norm_token(x)), reverse=True):
                ct_norm = _norm_token(ct)
                if ct_norm and ct_norm in stem_norm:
                    celltype_match = ct
                    break

        if marker_match and celltype_match:
            return (marker_match, celltype_match)
        return None

    def _reindex_data_files(self) -> None:
        self._data_file_index.clear()
        if not self.data_dir:
            return
        root = Path(self.data_dir)
        if not root.is_dir():
            return

        manifest_lookup = self._load_manifest_lookup(root)
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_DATA_EXTS]

        for p in files:
            marker = ""
            celltype = ""
            ext = p.suffix.lower()
            if ext == ".fcs":
                meta = manifest_lookup.get(p.name.lower())
                if meta:
                    marker, celltype = meta
                else:
                    mc = self._match_marker_celltype_from_stem(p.stem)
                    if mc:
                        marker, celltype = mc
            else:
                parts = p.stem.split("_")
                if len(parts) >= 3 and _norm_token(parts[0]) == _norm_token(self.prefix):
                    marker = parts[1]
                    celltype = "_".join(parts[2:])
                else:
                    mc = self._match_marker_celltype_from_stem(p.stem)
                    if mc:
                        marker, celltype = mc

            if marker and celltype:
                key = (_norm_token(marker), _norm_token(celltype))
                self._data_file_index.setdefault(key, []).append(str(p))

        for key, vals in list(self._data_file_index.items()):
            uniq = list(dict.fromkeys(vals))
            uniq.sort(
                key=lambda s: (
                    0 if Path(s).suffix.lower() == ".fcs" else 1,
                    len(Path(s).name),
                    Path(s).name.lower(),
                )
            )
            self._data_file_index[key] = uniq

        self.statusBar().showMessage(
            f"Indexed {len(files)} data files. Matched {len(self._data_file_index)} marker×celltype pairs.",
            4000,
        )

    def _resolve_data_file_for(self, celltype: str, marker: str) -> Optional[str]:
        key = (_norm_token(marker), _norm_token(celltype))
        candidates = self._data_file_index.get(key) or []
        if candidates:
            return candidates[0]

        # Legacy fallback: prefix_marker_celltype.hdf
        legacy_name = self.matrix.pickle_filename_for(celltype, marker)
        if self.data_dir:
            cand = Path(self.data_dir) / legacy_name
            if cand.is_file():
                return str(cand)
        cand = Path.cwd() / legacy_name
        if cand.is_file():
            return str(cand)

        return None

    def _on_density_changed(self, density_value: str):
        if not self._selected_key:
            return
        ct, mk = self._selected_key.celltype, self._selected_key.marker
        # update model
        self.colors.set_density(ct, mk, density_value)
        # refresh square color + tooltip
        sq = self._squares.get((ct, mk))
        if sq:
            new_color = self.colors.get_color(ct, mk)
            class_letter = self.colors.get_class_letter(ct, mk)
            sq.set_color_and_class(new_color, class_letter)
            # update tooltip text to reflect new density/class
            class_name = self.colors.get_class_name(ct, mk)
            sq.setToolTip(f"{ct} × {mk}\nDensity: {density_value.upper()}\nClass: {class_name}")
            sq.update()

    def _on_class_changed(self, class_letter: str):
        if not self._selected_key:
            return
        ct, mk = self._selected_key.celltype, self._selected_key.marker
        # update model
        self.colors.set_class(ct, mk, class_letter)
        # refresh square class-size + tooltip
        sq = self._squares.get((ct, mk))
        if sq:
            new_color = self.colors.get_color(ct, mk)
            letter = self.colors.get_class_letter(ct, mk)
            sq.set_color_and_class(new_color, letter)
            class_name = self.colors.get_class_name(ct, mk)
            density_value = self.colors.get_density(ct, mk)
            sq.setToolTip(f"{ct} × {mk}\nDensity: {density_value.upper()}\nClass: {class_name}")
            sq.update()

    # ----------------------------- Actions ----------------------------------- #
    def action_apply_prefix(self):
        new_prefix = self.prefix_edit.text().strip()
        if not new_prefix:
            new_prefix = DEFAULT_PREFIX
            self.prefix_edit.setText(new_prefix)
        self.prefix = new_prefix
        self.matrix.set_prefix(self.prefix)
        self._reindex_data_files()
        self.statusBar().showMessage(f"Prefix set to: {self.prefix}", 4000)

        # Refresh selection (if any) to reflect new filename
        if self._selected_key:
            self.on_square_clicked(self._selected_key.celltype, self._selected_key.marker)

    def action_load_colors_csv(self):
        default_dir = ""
        # Try to point to a likely file name if present
        for guess in ("cellTypeSpecificClassDensities_final.csv", "cellTypeSpecificClassDensities_colormap.csv"):
            gp = os.path.join(os.getcwd(), guess)
            if os.path.isfile(gp):
                default_dir = os.getcwd()
                break

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Color Map CSV",
            default_dir,
            "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return
        try:
            self.colors.load_from_csv(path)
            self.colors_csv_path = path
            self.matrix.load_from_colormap(self.colors)
            self.matrix.set_prefix(self.prefix)
            self._reindex_data_files()
            n_pairs = len(self.colors.celltypes_ordered) * len(self.colors.markers_ordered)
            msg = (f"Color map: <b>{html.escape(os.path.basename(path))}</b> — "
                   f"{len(self.colors.celltypes_ordered)} celltypes × "
                   f"{len(self.colors.markers_ordered)} markers "
                   f"= {n_pairs} squares")
            if self.colors.missing_pairs():
                msg += f" &nbsp; <span style='color:#b00'>(Warning: {len(self.colors.missing_pairs())} missing pairs)</span>"
            self.header_info.setText(msg)
            self.statusBar().showMessage(f"Loaded color map CSV: {os.path.basename(path)}", 5000)
            self.rebuild_grid()
            self._refresh_right_panel_clone_map()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load color map CSV:\n{e}")

    def action_set_data_directory(self):
        path = QFileDialog.getExistingDirectory(self, "Select Data Directory (Gated FCS / HDF)", "")
        if not path:
            return
        self.data_dir = path
        self._reindex_data_files()
        self._refresh_right_panel_clone_map()
        self.statusBar().showMessage(f"Data directory set: {path}", 5000)

    def action_export_matrix_csv(self):
        if not self.colors_csv_path or not self.colors.celltypes_ordered or not self.colors.markers_ordered:
            QMessageBox.information(self, "Export Colormap CSV", "Load a Color Map CSV first.")
            return

        try:
            df_long = self.colors.to_long_colormap_dataframe()
        except Exception as e:
            QMessageBox.critical(self, "Export Colormap CSV", f"Could not build export dataframe:\n{e}")
            return

        default_name = "edited_colormap_export.csv"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Colormap CSV (CellType, Batch, Marker, Class, Density)",
            os.path.join(os.getcwd(), default_name),
            "CSV Files (*.csv);;All Files (*)"
        )
        if not save_path:
            return

        try:
            df_long.to_csv(save_path, index=False)
            self.statusBar().showMessage(f"Saved colormap CSV: {save_path}", 5000)
        except Exception as e:
            QMessageBox.critical(self, "Export Colormap CSV", f"Failed to save CSV:\n{e}")

    # ---------------------------- Grid building ------------------------------ #

    def clear_grid(self):
        for r in reversed(range(self.grid_layout.count())):
            item = self.grid_layout.itemAt(r)
            w = item.widget()
            if w is not None:
                self.grid_layout.removeWidget(w)
                w.deleteLater()
        self._squares.clear()
        self._selected_key = None

    def rebuild_grid(self):
        self.clear_grid()

        if not self.matrix.celltypes or not self.matrix.markers:
            return

        header_font = QtGui.QFont()
        header_font.setBold(True)

        corner = QLabel("")
        corner.setFixedHeight(28)
        corner.setFixedWidth(140)
        self.grid_layout.addWidget(corner, 0, 0)

        for j, marker in enumerate(self.matrix.markers, start=1):
            lbl = QLabel(marker)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFont(header_font)
            lbl.setFixedHeight(28)
            lbl.setWordWrap(True)

            # Determine this marker's representative batch and color
            batch = self.colors.get_marker_batch(marker)
            idx = self.colors.batch_index(batch)
            color = MARKER_BATCH_LABEL_COLORS[idx % len(MARKER_BATCH_LABEL_COLORS)].name()
            lbl.setStyleSheet(f"color: {color};")  # colorize by batch

            # Improved tooltip shows batch too
            batch_disp = batch if batch else "NA"
            lbl.setToolTip(f"Marker: {html.escape(marker)}\nBatch: {html.escape(batch_disp)}")

            self.grid_layout.addWidget(lbl, 0, j)

        for i, celltype in enumerate(self.matrix.celltypes, start=1):
            display_ct = self._display_celltype_label(celltype)
            lbl = QLabel(display_ct)
            lbl.setFont(header_font)
            lbl.setFixedWidth(140)
            lbl.setWordWrap(True)
            #lbl.setToolTip(f"CellType: {html.escape(celltype)}")
            lbl.setToolTip(f"CellType: {html.escape(display_ct)}")
            self.grid_layout.addWidget(lbl, i, 0)

        for i, celltype in enumerate(self.matrix.celltypes, start=1):
            for j, marker in enumerate(self.matrix.markers, start=1):
                color = self.colors.get_color(celltype, marker)
                density = self.colors.get_density(celltype, marker)
                class_letter = self.colors.get_class_letter(celltype, marker)  # "P"/"S"/"T"/""
                class_name = self.colors.get_class_name(celltype, marker)      # "Primary"/"Secondary"/"Tertiary"/"NA"

                tooltip = (
                    f"{celltype} × {marker}\n"
                    f"Density: {density.upper()}\n"
                    f"Class: {class_name}"
                )
                sq = GridSquare(celltype, marker, color, class_letter=class_letter, tooltip=tooltip)
                sq.clicked.connect(self.on_square_clicked)
                self.grid_layout.addWidget(sq, i, j)
                self._squares[(celltype, marker)] = sq
                
    def set_row_label_overrides(self, overrides: dict[str, str] | None):
        """
        Provide a mapping like {"Classical": "Classical_Mono", ...} to override the
        display text used for the left-hand (row) labels. Call this anytime before
        or after loading the colormap; call rebuild_grid() to refresh the UI.
        """
        self._row_label_overrides = {}
        if overrides:
            # normalize keys: exact match on loaded CellType strings
            self._row_label_overrides = {str(k).strip(): str(v).strip() for k, v in overrides.items()}

    def _display_celltype_label(self, celltype: str) -> str:
        """
        Return the display label for a row header given a canonical celltype.
        Falls back to the original if there's no override.
        """
        return self._row_label_overrides.get(celltype, celltype)

    # ---------------------------- Interactions -------------------------------- #

    def on_square_clicked(self, celltype: str, marker: str):
        # Update selection visuals
        if self._selected_key:
            prev = self._squares.get((self._selected_key.celltype, self._selected_key.marker))
            if prev:
                prev.set_selected(False)
        self._selected_key = GridKey(celltype, marker)
        curr = self._squares.get((celltype, marker))
        if curr:
            curr.set_selected(True)

        if not self._data_file_index and self.data_dir:
            self._reindex_data_files()

        data_path = self._resolve_data_file_for(celltype, marker)

        self.right_panel.set_selection_title(celltype, marker, data_path)

        self.right_panel.set_current_marker(marker)

        # Sync the right-panel editors for the selected square
        self.right_panel.set_metadata_editors(
            density_value=self.colors.get_density(celltype, marker),
            class_letter=self.colors.get_class_letter(celltype, marker),
        )
        # Load and plot (handles None internally)
        self.right_panel.plot_from_file(data_path)

    # ------------------------------ Utilities --------------------------------- #
    def _try_load_clone_map_from(self, folder_path: str | None) -> dict[str, str] | None:
        """Attempt to load marker→clone mapping JSON from a folder, supporting frozen apps."""
        # Build candidate paths in priority order
        candidates = []

        # 1) If frozen, prefer the bundled data/ under sys._MEIPASS (preserves 'data/...' in DEFAULT)
        try:
            if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
                candidates.append(Path(sys._MEIPASS) / DEFAULT_CLONE_JSON)  # type: ignore[attr-defined]
        except Exception:
            pass

        # 2) If a folder was provided, try both <folder>/<basename> and <folder>/<DEFAULT_CLONE_JSON>
        #    (the first avoids duplicating 'data/data/...', the second covers callers passing a parent dir)
        if folder_path:
            folder = Path(folder_path)
            candidates.append(folder / Path(DEFAULT_CLONE_JSON).name)
            candidates.append(folder / DEFAULT_CLONE_JSON)

        # 3) Fallback: resolve DEFAULT_CLONE_JSON relative to this script's directory
        app_dir = Path(__file__).resolve().parent
        candidates.append((app_dir / DEFAULT_CLONE_JSON))

        # 4) Absolute DEFAULT_CLONE_JSON (harmless if it's already relative)
        p = Path(DEFAULT_CLONE_JSON)
        if p.is_absolute():
            candidates.append(p)

        # Try candidates in order
        for cand in candidates:
            try:
                cand = cand.resolve()
                if not cand.is_file():
                    continue
                with cand.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return {str(k).strip(): str(v).strip() for k, v in data.items()}
            except Exception:
                continue

        return None

    def _refresh_right_panel_clone_map(self):
        """Determine best folder to load the clone map from and push to the right panel."""
        # Prefer the data dir; else fallback to the colormap CSV folder
        candidates = []
        if self.data_dir:
            candidates.append(self.data_dir)
        if self.colors_csv_path:
            candidates.append(os.path.dirname(self.colors_csv_path))
        clone_map = None
        for folder in candidates:
            clone_map = self._try_load_clone_map_from(folder)
            if clone_map:
                break
        # Push mapping (or empty) to the panel
        self.right_panel.set_clone_map(clone_map or {})

    def show_legend(self):
        msg = QMessageBox(self)
        msg.setWindowTitle("Legend")
        msg.setIcon(QMessageBox.Information)

        # Use the actual configured colors
        def _hex(qc: QtGui.QColor) -> str:
            return qc.name()

        low_hex  = _hex(DENSITY_TO_COLOR.get("low", DEFAULT_COLOR))
        med_hex  = _hex(DENSITY_TO_COLOR.get("medium", DEFAULT_COLOR))
        high_hex = _hex(DENSITY_TO_COLOR.get("high", DEFAULT_COLOR))
        na_hex   = _hex(DENSITY_TO_COLOR.get("na", DEFAULT_COLOR))

        html_legend = (
            "<b>Color Legend — Antigen Density</b><br><br>"
            f"<span style='color:{low_hex}; font-weight:bold;'>Low</span> — {low_hex}<br>"
            f"<span style='color:{med_hex}; font-weight:bold;'>Medium</span> — {med_hex}<br>"
            f"<span style='color:{high_hex}; font-weight:bold;'>High</span> — {high_hex}<br>"
            # NA as readable text; showing the hex so users know it's white
            f"<span style='color:#000; font-weight:bold;'>NA</span> — white ({na_hex})<br><br>"

            "<b>Class Legend — Size</b><br>"
            "Filled square size encodes class:<br>"
            "Primary (largest), Secondary (medium), Tertiary (small), NA (no fill).<br><br>"

            "<b>Scatter Plot</b><br>"
            "X = PE-A (fixed), Y = selected dimension (default SSC-A)."
        )

        msg.setTextFormat(Qt.RichText)
        msg.setText(html_legend)
        msg.exec()

    # ------------------------------ Lifecycle --------------------------------- #

    def closeEvent(self, e: QtGui.QCloseEvent):
        super().closeEvent(e)

# --------------------------------- Main --------------------------------------- #

def main():
    app = QApplication(sys.argv)
    win = FlowGridWindow()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
