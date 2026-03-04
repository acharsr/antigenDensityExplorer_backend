#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fcsToPDF.py

Convert raw FCS files into a combined KDE table (pdfDf_fmo.pkl) that
HDFtoClassification.py can consume.

Output schema:
  MultiIndex: CellType, Marker, Batch, Event
  Columns:    Intensity, Density
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from wtml_fcs_extract import fcs_channel_names, memmap_fcs_data_float32, read_fcs_text_segment


def normalize_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").strip().lower())


def load_batch_key(path: Path) -> Dict[str, str]:
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    if df.empty or df.shape[1] < 2:
        raise ValueError(f"Batch key must have at least 2 columns: {path}")

    # Prefer explicit column names; otherwise use first 2 columns.
    file_col = None
    batch_col = None
    for c in df.columns:
        n = normalize_token(str(c))
        if n in ("fcsfilename", "fcsfile", "filename", "fcsfilename"):
            file_col = c
        elif n == "batch":
            batch_col = c
    if file_col is None:
        file_col = df.columns[0]
    if batch_col is None:
        batch_col = df.columns[1]

    out: Dict[str, str] = {}
    for _, row in df.iterrows():
        fn = str(row[file_col]).strip()
        bt = str(row[batch_col]).strip()
        if not fn:
            continue
        out[fn] = bt
    return out


def discover_batch_key(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Batch key path does not exist: {p}")
        return p

    candidates = [
        Path("data/batchCorrectionKey.xlsx"),
        Path("batchCorrectionKey.xlsx"),
        Path("data/batchCorrectionKey.csv"),
        Path("batchCorrectionKey.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not locate batchCorrectionKey file. Expected one of: "
        "data/batchCorrectionKey.xlsx, batchCorrectionKey.xlsx, "
        "data/batchCorrectionKey.csv, batchCorrectionKey.csv"
    )


def load_annotation_marker_map(paths: Sequence[Path]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in paths:
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if df.empty:
            continue

        # Expected columns from annotation files:
        #   Unnamed: 0 (fcs filename), Infinity_target
        name_col = None
        target_col = None
        for c in df.columns:
            n = normalize_token(str(c))
            if n in ("unnamed0", "filename", "fcsfilename"):
                name_col = c
            elif n in ("infinitytarget", "target"):
                target_col = c
        if name_col is None:
            name_col = df.columns[0]
        if target_col is None and len(df.columns) >= 2:
            target_col = df.columns[1]
        if target_col is None:
            continue

        for _, row in df.iterrows():
            fn = str(row[name_col]).strip()
            tg = str(row[target_col]).strip()
            if fn and tg:
                out[fn] = tg
    return out


def load_sample_meta_map(path: Path) -> Dict[str, Dict[str, str]]:
    """
    Optional explicit filename metadata for split/exported FCS files.
    Supported columns (flexible headers):
      - file name / output_file / sample_file
      - marker
      - celltype / gate / export_gate_name
      - batch
    """
    df = pd.read_csv(path)
    if df.empty:
        return {}

    col_map: Dict[str, str] = {}
    for c in df.columns:
        n = normalize_token(str(c))
        col_map[n] = c

    file_col = (
        col_map.get("fcsfilename")
        or col_map.get("filename")
        or col_map.get("outputfile")
        or col_map.get("samplefile")
        or col_map.get("fcsfilename")
        or df.columns[0]
    )
    marker_col = col_map.get("marker")
    batch_col = col_map.get("batch")
    celltype_col = (
        col_map.get("celltype")
        or col_map.get("exportgatename")
        or col_map.get("gatename")
        or col_map.get("gate")
    )

    out: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        fn = str(row.get(file_col, "")).strip()
        if not fn:
            continue
        meta = out.setdefault(fn, {})
        if marker_col:
            v = str(row.get(marker_col, "")).strip()
            if v:
                meta["marker"] = v
        if batch_col:
            v = str(row.get(batch_col, "")).strip()
            if v:
                meta["batch"] = v
        if celltype_col:
            v = str(row.get(celltype_col, "")).strip()
            if v:
                meta["celltype"] = v
    return out


def infer_marker_from_filename(stem: str) -> str:
    # Remove plate/well prefix like "A3 " when present.
    s = re.sub(r"^[A-Za-z]\d+\s+", "", stem.strip())
    # Marker is generally before first underscore.
    first = s.split("_")[0].strip() if s else ""
    return first or "Unknown"


def infer_celltype(stem: str, parent_name: str, default_celltype: str) -> str:
    # 1) If files are under per-celltype subfolders, use folder name.
    if parent_name:
        pn = parent_name.strip()
        if pn and pn.lower() not in ("fcsfiles", "data"):
            return pn

    # 2) For legacy "universal_marker_celltype" names.
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0].lower() == "universal":
        return parts[-1].strip() or default_celltype

    # 3) Heuristic for suffix token.
    # Supports both:
    #   MARKER_CLONE_CELLTYPE
    #   MARKER_CELLTYPE
    if len(parts) >= 2:
        suffix = parts[-1].strip()
        # Technical suffixes in raw panel filenames, not biological cell types.
        if suffix.lower() not in ("mc", "3", "mc mc", "mcmc"):
            return suffix

    return default_celltype


def pick_channel_index(channel_names: Sequence[str], requested: str) -> Optional[int]:
    rq = normalize_token(requested)
    for i, ch in enumerate(channel_names):
        if normalize_token(ch) == rq:
            return i
    # Allow partial containment as fallback.
    for i, ch in enumerate(channel_names):
        if rq in normalize_token(ch):
            return i
    return None


def _flatten_flowkit_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize FlowKit dataframe columns to a single string column namespace.
    Prefers `pns` names when present, falling back to `pnn`.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df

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

    out.columns = flat_cols
    return out


def extract_channel_values_raw(fp: Path, channel: str) -> np.ndarray:
    info = read_fcs_text_segment(str(fp))
    mm = memmap_fcs_data_float32(str(fp), info)
    ch_names = fcs_channel_names(info["kv"])
    ch_idx = pick_channel_index(ch_names, channel)
    if ch_idx is None:
        raise ValueError(f"channel '{channel}' not found")
    return np.asarray(mm[:, int(ch_idx)], dtype=np.float64)


def extract_channel_values_flowkit_biex(
    fp: Path,
    channel: str,
    *,
    max_value: float,
    positive: float,
    width: float,
    negative: float,
) -> np.ndarray:
    try:
        import flowkit as fk  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "FlowKit transform mode requires the 'flowkit' package. "
            "Install it (and its dependencies) or run with --transform-mode raw."
        ) from e

    sample = fk.Sample(str(fp))
    biex_xform = fk.transforms.WSPBiexTransform(
        max_value=float(max_value),
        positive=float(positive),
        width=float(width),
        negative=float(negative),
    )
    sample.apply_transform(biex_xform)

    # Prefer transformed matrix source when available.
    try:
        sdf = sample.as_dataframe(source="xform")
    except Exception:
        sdf = sample.as_dataframe()

    sdf = _flatten_flowkit_columns(sdf)
    ch_names = [str(c).strip() for c in sdf.columns]
    ch_idx = pick_channel_index(ch_names, channel)
    if ch_idx is None:
        raise ValueError(f"channel '{channel}' not found after FlowKit transform")

    col = sdf.columns[int(ch_idx)]
    values = pd.to_numeric(sdf[col], errors="coerce").to_numpy(dtype=np.float64)
    return values


def extract_channel_values(
    fp: Path,
    channel: str,
    *,
    transform_mode: str,
    flowkit_max_value: float,
    flowkit_positive: float,
    flowkit_width: float,
    flowkit_negative: float,
) -> np.ndarray:
    mode = str(transform_mode).strip().lower()
    if mode == "raw":
        return extract_channel_values_raw(fp, channel)
    if mode == "flowkit_biex":
        return extract_channel_values_flowkit_biex(
            fp,
            channel,
            max_value=flowkit_max_value,
            positive=flowkit_positive,
            width=flowkit_width,
            negative=flowkit_negative,
        )
    raise ValueError(f"Unknown transform mode: {transform_mode}")


def silverman_factor(values: np.ndarray) -> Optional[float]:
    n = int(values.shape[0])
    if n < 2:
        return None
    std_dev = float(np.std(values, ddof=1))
    if not np.isfinite(std_dev) or std_dev <= 0:
        return None
    iqr = float(np.subtract(*np.percentile(values, [75, 25])))
    sigma = min(std_dev, iqr / 1.34) if np.isfinite(iqr) and iqr > 0 else std_dev
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = std_dev
    bw = 0.9 * sigma * (n ** (-1.0 / 5.0))
    factor = bw / std_dev
    if not np.isfinite(factor) or factor <= 0:
        return None
    return float(factor)


def build_kde(values: np.ndarray, n_points: int) -> Tuple[np.ndarray, np.ndarray]:
    factor = silverman_factor(values)
    x_values = np.linspace(float(values.min()) - 1.0, float(values.max()) + 1.0, int(n_points))

    try:
        kde = gaussian_kde(values, bw_method=factor if factor is not None else "scott")
    except Exception:
        # Fallback when covariance is singular.
        jitter = np.random.default_rng(0).normal(0.0, 1e-6, size=values.shape[0])
        kde = gaussian_kde(values + jitter, bw_method="scott")
    y_values = kde.evaluate(x_values)
    return x_values, y_values


def choose_fmo_marker(pdf_df: pd.DataFrame) -> Dict[Tuple[str, str], str]:
    """
    Return mapping (celltype, batch) -> marker that has minimum intensity at
    peak density among markers in that celltype+batch.
    """
    by = []
    grouped = pdf_df.groupby(["CellType", "Marker", "Batch"], sort=False)
    for (ct, mk, bt), g in grouped:
        d = g["Density"].to_numpy(dtype=float)
        x = g["Intensity"].to_numpy(dtype=float)
        if d.size == 0:
            continue
        peak_idx = int(np.nanargmax(d))
        by.append((ct, bt, mk, float(x[peak_idx])))

    if not by:
        return {}

    peak_df = pd.DataFrame(by, columns=["CellType", "Batch", "Marker", "PeakIntensity"])
    out: Dict[Tuple[str, str], str] = {}
    for (ct, bt), sub in peak_df.groupby(["CellType", "Batch"], sort=False):
        sel = sub.loc[sub["PeakIntensity"].idxmin()]
        out[(str(ct), str(bt))] = str(sel["Marker"])
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Convert FCS files to pdfDf_fmo.pkl for HDFtoClassification.")
    ap.add_argument("--fcs-root", default="data/fcsFiles", help="Folder containing .fcs files")
    ap.add_argument("--batch-key", default="", help="Optional path to batchCorrectionKey (.xlsx/.csv)")
    ap.add_argument(
        "--sample-meta-csv",
        default="",
        help="Optional explicit per-file metadata CSV (file name, marker, celltype, batch).",
    )
    ap.add_argument("--annotation-csv", action="append", default=[], help="Optional annotation CSV path (repeatable)")
    ap.add_argument("--channel", default="PE-A", help="Fluorescence channel to model")
    ap.add_argument(
        "--transform-mode",
        choices=["flowkit_biex", "raw"],
        default="flowkit_biex",
        help="How to preprocess FCS intensities before KDE (default: flowkit_biex).",
    )
    ap.add_argument("--flowkit-max-value", type=float, default=4194304.0, help="FlowKit WSPBiexTransform max_value")
    ap.add_argument("--flowkit-positive", type=float, default=5.62, help="FlowKit WSPBiexTransform positive")
    ap.add_argument("--flowkit-width", type=float, default=-1000.0, help="FlowKit WSPBiexTransform width")
    ap.add_argument("--flowkit-negative", type=float, default=0.0, help="FlowKit WSPBiexTransform negative")
    ap.add_argument("--kde-points", type=int, default=1000, help="Number of points per KDE curve")
    ap.add_argument("--default-celltype", default="B", help="Fallback celltype when not inferable")
    ap.add_argument("--exclude-fmo-batch", action="append", default=["CD1-10", "CD1-CD10"], help="Batch to exclude from appended FMO rows (repeatable)")
    ap.add_argument("--out-pkl", default="data/pdfDf_fmo.pkl", help="Output pickle path")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    fcs_root = Path(args.fcs_root)
    if not fcs_root.exists():
        raise FileNotFoundError(f"FCS root not found: {fcs_root}")

    batch_key_path = discover_batch_key(args.batch_key.strip() or None)
    batch_map = load_batch_key(batch_key_path)
    sample_meta: Dict[str, Dict[str, str]] = {}
    if args.sample_meta_csv.strip():
        meta_path = Path(args.sample_meta_csv)
        if not meta_path.exists():
            raise FileNotFoundError(f"Sample metadata CSV does not exist: {meta_path}")
        sample_meta = load_sample_meta_map(meta_path)
        print(f"Using sample metadata CSV: {meta_path} (rows={len(sample_meta)})")

    annotation_paths: List[Path] = [Path(p) for p in args.annotation_csv]
    if not annotation_paths:
        annotation_paths = [Path("data/annotation.csv"), Path("data/annotation2.csv")]
    marker_map = load_annotation_marker_map(annotation_paths)

    fcs_files = sorted(fcs_root.rglob("*.fcs"), key=lambda p: p.name.lower())
    if not fcs_files:
        raise RuntimeError(f"No .fcs files found under: {fcs_root}")

    rows: List[pd.DataFrame] = []
    skipped: List[str] = []

    print(f"Using batch key: {batch_key_path}")
    print(f"Found {len(fcs_files)} FCS files under {fcs_root}")
    print(f"Transform mode: {args.transform_mode}")
    if args.transform_mode == "flowkit_biex":
        print(
            "FlowKit biex params: "
            f"max_value={args.flowkit_max_value}, positive={args.flowkit_positive}, "
            f"width={args.flowkit_width}, negative={args.flowkit_negative}"
        )

    for i, fp in enumerate(fcs_files, start=1):
        fname = fp.name
        stem = fp.stem
        parent_name = fp.parent.name if fp.parent != fcs_root else ""
        explicit = sample_meta.get(fname, {})

        marker = str(explicit.get("marker") or marker_map.get(fname) or infer_marker_from_filename(stem)).strip()
        celltype = str(explicit.get("celltype") or infer_celltype(stem, parent_name, args.default_celltype)).strip()
        batch = str(explicit.get("batch") or batch_map.get(fname) or "").strip()

        if not batch:
            skipped.append(f"{fname} (missing batch mapping)")
            continue

        try:
            values = extract_channel_values(
                fp,
                args.channel,
                transform_mode=args.transform_mode,
                flowkit_max_value=args.flowkit_max_value,
                flowkit_positive=args.flowkit_positive,
                flowkit_width=args.flowkit_width,
                flowkit_negative=args.flowkit_negative,
            )
            values = values[np.isfinite(values)]
            if values.size < 2:
                skipped.append(f"{fname} (insufficient channel values)")
                continue

            x, y = build_kde(values, args.kde_points)

            df = pd.DataFrame(
                {
                    "CellType": [celltype] * x.size,
                    "Marker": [marker] * x.size,
                    "Batch": [batch] * x.size,
                    "Event": [str(k + 1) for k in range(x.size)],
                    "Intensity": x.astype(float),
                    "Density": y.astype(float),
                }
            ).set_index(["CellType", "Marker", "Batch", "Event"])
            rows.append(df)
            print(
                f"[{i}/{len(fcs_files)}] {fname} -> marker={marker}, celltype={celltype}, "
                f"batch={batch}, n={values.size}"
            )
        except Exception as e:
            skipped.append(f"{fname} ({e})")

    if not rows:
        raise RuntimeError(
            "No distributions were generated. Check channel name and batch key coverage.\n"
            f"Skipped examples: {skipped[:8]}"
        )

    pdf_df = pd.concat(rows).sort_index()

    # Build and append FMO rows (same intent as notebook flow).
    fmo_marker_map = choose_fmo_marker(pdf_df)
    fmo_rows: List[pd.DataFrame] = []
    excluded = set(str(x) for x in args.exclude_fmo_batch)

    for (ct, bt), fmo_marker in fmo_marker_map.items():
        if bt in excluded:
            continue
        part = (
            pdf_df.xs((ct, fmo_marker, bt), level=("CellType", "Marker", "Batch"), drop_level=False)
            .reset_index()
        )
        part["Marker"] = "FMO"
        fmo_rows.append(part.set_index(["CellType", "Marker", "Batch", "Event"]))

    if fmo_rows:
        pdf_df = pd.concat([pdf_df] + fmo_rows).sort_index()

    out_path = Path(args.out_pkl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_df.to_pickle(out_path)

    print("")
    print(f"Wrote: {out_path}")
    print(f"Rows: {pdf_df.shape[0]}")
    print(f"CellTypes: {len(pdf_df.index.unique('CellType'))}")
    print(f"Markers: {len(pdf_df.index.unique('Marker'))}")
    print(f"Batches: {len(pdf_df.index.unique('Batch'))}")
    print(f"Added FMO groups: {len(fmo_rows)}")
    print(f"Skipped files: {len(skipped)}")
    if skipped:
        print("Skip sample:")
        for s in skipped[:20]:
            print(f"  - {s}")


if __name__ == "__main__":
    main()
