#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
wtml_batch_export_fcs.py

Apply selected WTML gate sequences to many FCS samples and export gated
populations as separate FCS files.

Typical workflow:
1) Use GUI_WTMLparser.py to create a mapping CSV
2) Run this script with that mapping + the WTML template
3) Get one output FCS per (sample, selected gate)
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from wtml_fcs_extract import WTMLExtractor, WTMLGateNode, memmap_fcs_data_float32, read_fcs_text_segment, safe_int
from wtml_gate_apply import (
    TransformConfig,
    attach_plot_display_mins_to_nodes,
    build_eval_order,
    eval_logical_expression,
    evaluate_geometry_gate,
)


def sanitize_name(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return "unnamed"
    s = re.sub(r"[^\w\-.]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unnamed"


def build_name_to_zids(nodes: Dict[str, WTMLGateNode]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for z, n in nodes.items():
        out.setdefault(n.name, []).append(z)
    return out


def parse_mapping_csv(mapping_csv: str) -> Dict[str, List[Dict[str, str]]]:
    """
    Returns:
      sample_abs_path -> list of rows containing gate_zid + export info
    """
    p = Path(mapping_csv)
    if not p.exists():
        raise FileNotFoundError(f"Mapping CSV not found: {mapping_csv}")

    rows = list(csv.DictReader(p.read_text(encoding="utf-8", errors="replace").splitlines()))
    out: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        sp = str(r.get("sample_abs_path") or "").strip()
        gz = str(r.get("gate_zid") or "").strip()
        if not sp or not gz:
            continue
        out.setdefault(sp, []).append(
            {
                "batch": str(r.get("batch") or "").strip(),
                "sample_file": str(r.get("sample_file") or "").strip(),
                "marker": str(r.get("marker") or "").strip(),
                "clone": str(r.get("clone") or "").strip(),
                "gate_zid": gz,
                "gate_name": str(r.get("gate_name") or "").strip(),
                "gate_path": str(r.get("gate_path") or "").strip(),
                "export_gate_name": str(r.get("export_gate_name") or "").strip(),
                "sample_export_name": str(r.get("sample_export_name") or "").strip(),
            }
        )

    # de-duplicate by gate_zid per sample (keep first row for naming fields)
    dedup: Dict[str, List[Dict[str, str]]] = {}
    for sp, lst in out.items():
        seen: Set[str] = set()
        keep: List[Dict[str, str]] = []
        for r in lst:
            gz = r["gate_zid"]
            if gz in seen:
                continue
            seen.add(gz)
            keep.append(r)
        dedup[sp] = keep
    return dedup


def _serialize_fcs_text(kv: Dict[str, str], delim: str = "|") -> bytes:
    d = delim
    parts: List[str] = [d]
    for k, v in kv.items():
        kk = str(k).replace(d, d + d)
        vv = str(v).replace(d, d + d)
        parts.append(kk)
        parts.append(d)
        parts.append(vv)
        parts.append(d)
    return "".join(parts).encode("latin1", errors="replace")


def _build_fcs_header(
    *,
    version: str,
    text_start: int,
    text_end: int,
    data_start: int,
    data_end: int,
    analysis_start: int = 0,
    analysis_end: int = 0,
) -> bytes:
    v = (version or "FCS3.1")[:6].ljust(6)
    # FCS fixed-width fields are 8 chars.
    def f8(n: int) -> str:
        # If offset doesn't fit 8 chars, write 0 and rely on TEXT keywords.
        s = str(int(n))
        if len(s) > 8:
            return "       0"
        return s.rjust(8)

    fields = [
        f8(text_start),
        f8(text_end),
        f8(data_start),
        f8(data_end),
        f8(analysis_start),
        f8(analysis_end),
    ]
    hdr = (v + "    " + "".join(fields)).encode("ascii", errors="replace")
    if len(hdr) != 58:
        raise RuntimeError(f"Invalid FCS header length: {len(hdr)}")
    return hdr


def write_subset_fcs(
    *,
    out_path: str,
    source_info: Dict[str, Any],
    subset_data: np.ndarray,
) -> None:
    kv_src: Dict[str, str] = dict(source_info["kv"])
    version = str(source_info.get("version") or "FCS3.1")
    byteord = str(kv_src.get("$BYTEORD", "1,2,3,4")).strip()
    par = safe_int(kv_src.get("$PAR"), 0)
    if par <= 0:
        raise RuntimeError("Cannot write FCS: invalid $PAR")

    n = int(subset_data.shape[0])
    if subset_data.shape[1] != par:
        raise RuntimeError(f"Subset data shape mismatch: expected {par} cols, got {subset_data.shape[1]}")

    dt = np.dtype("<f4") if byteord == "1,2,3,4" else np.dtype(">f4")
    data_bytes = np.asarray(subset_data, dtype=dt, order="C").tobytes(order="C")

    kv = dict(kv_src)
    kv["$TOT"] = str(n)
    kv["$PAR"] = str(par)
    kv["$DATATYPE"] = "F"
    kv["$BYTEORD"] = byteord
    kv["$MODE"] = "L"
    kv["$BEGINANALYSIS"] = "0"
    kv["$ENDANALYSIS"] = "0"
    kv["$NEXTDATA"] = "0"

    text_start = 256
    delim = "|"
    # Fixed-point for BEGINDATA/ENDDATA because text size depends on these fields.
    for _ in range(12):
        text_bytes = _serialize_fcs_text(kv, delim=delim)
        text_end = text_start + len(text_bytes) - 1
        data_start = text_end + 1
        data_end = data_start + len(data_bytes) - 1
        old_bd = kv.get("$BEGINDATA")
        old_ed = kv.get("$ENDDATA")
        kv["$BEGINDATA"] = str(data_start)
        kv["$ENDDATA"] = str(data_end)
        if kv["$BEGINDATA"] == old_bd and kv["$ENDDATA"] == old_ed:
            break

    text_bytes = _serialize_fcs_text(kv, delim=delim)
    text_end = text_start + len(text_bytes) - 1
    data_start = text_end + 1
    data_end = data_start + len(data_bytes) - 1
    header = _build_fcs_header(
        version=version,
        text_start=text_start,
        text_end=text_end,
        data_start=data_start,
        data_end=data_end,
    )

    pad = b" " * (text_start - len(header))
    if len(pad) < 0:
        raise RuntimeError("Header larger than TEXT start offset.")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(header)
        f.write(pad)
        f.write(text_bytes)
        f.write(data_bytes)


@dataclass
class BatchConfig:
    coord_mode: str = "normalized"
    tf: TransformConfig = field(default_factory=TransformConfig)
    max_gates: int = 20000


def apply_all_masks_for_sample(
    *,
    data: np.ndarray,
    nodes: Dict[str, WTMLGateNode],
    root_zid: str,
    name_to_zids: Dict[str, List[str]],
    fcs_ranges: List[Optional[float]],
    cfg: BatchConfig,
    channel_names: List[str],
) -> Dict[str, np.ndarray]:
    order = build_eval_order(root_zid, nodes, name_to_zids)
    n_events = data.shape[0]
    masks: Dict[str, np.ndarray] = {}
    all_true = np.ones(n_events, dtype=bool)

    for zid in order:
        node = nodes[zid]
        parent_mask = masks.get(node.parent_zid, all_true) if node.parent_zid else all_true

        if node.kind == "Not":
            dep_mask = masks.get(node.depending_gate_zid, np.zeros(n_events, dtype=bool))
            gate_mask = parent_mask & (~dep_mask)
        elif node.kind == "Logical":
            expr = eval_logical_expression(node, masks, nodes, name_to_zids, n_events)
            gate_mask = parent_mask & expr
        elif node.kind == "AllEvents":
            gate_mask = parent_mask.copy()
        else:
            g = evaluate_geometry_gate(
                node,
                data,
                coord_mode=cfg.coord_mode,
                tf=cfg.tf,
                fcs_ranges=fcs_ranges,
                channel_names=channel_names,
                parent_quad=nodes.get(node.parent_zid) if node.parent_zid else None,
            )
            gate_mask = parent_mask & g

        masks[zid] = gate_mask
    return masks


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch export gated FCS files from WTML + mapping CSV.")
    ap.add_argument("--wtml", required=True, help="Path to WTML template")
    ap.add_argument("--mapping-csv", required=True, help="Mapping CSV from GUI export")
    ap.add_argument("--outdir", required=True, help="Output directory for gated FCS files")
    ap.add_argument("--name-field", choices=["export_gate_name", "gate_name", "gate_zid"], default="export_gate_name")
    ap.add_argument("--coord-mode", choices=["normalized", "raw"], default="normalized")
    ap.add_argument("--range-source", choices=["auto", "fcs", "wtml"], default="auto")
    ap.add_argument("--logicle-t", type=float, default=0.0)
    ap.add_argument("--logicle-m", type=float, default=4.5)
    ap.add_argument("--logicle-w", type=float, default=0.5)
    ap.add_argument("--logicle-a", type=float, default=0.0)
    ap.add_argument("--use-xr-yr-anchor", action="store_true")
    ap.add_argument("--no-display-min-for-biex", action="store_true")
    ap.add_argument("--biex-display-min-override", type=float, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-gates", type=int, default=20000)
    ap.add_argument("--no-remap-channels-by-name", action="store_true")
    ap.add_argument("--manifest-csv", default="", help="Optional manifest CSV path to record output filename metadata")
    args = ap.parse_args()

    mapping = parse_mapping_csv(args.mapping_csv)
    if not mapping:
        raise RuntimeError("No valid rows found in mapping CSV.")

    wx = WTMLExtractor(args.wtml)
    wx.parse()
    root_zid, nodes = wx.extract_gate_graph(max_gates=args.max_gates)
    plots = wx.extract_plots()
    attach_plot_display_mins_to_nodes(nodes, plots)
    name_to_zids = build_name_to_zids(nodes)

    tf = TransformConfig(
        logicle_t=(None if args.logicle_t <= 0 else float(args.logicle_t)),
        logicle_m=float(args.logicle_m),
        logicle_w=float(args.logicle_w),
        logicle_a=float(args.logicle_a),
        use_xr_yr_anchor=bool(args.use_xr_yr_anchor),
        range_source=str(args.range_source),
        use_display_min_for_biex=not bool(args.no_display_min_for_biex),
        biex_display_min_override=(None if args.biex_display_min_override is None else float(args.biex_display_min_override)),
        remap_channels_by_name=not bool(args.no_remap_channels_by_name),
    )
    cfg = BatchConfig(coord_mode=args.coord_mode, tf=tf, max_gates=args.max_gates)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_skipped = 0
    manifest_rows: List[Dict[str, str]] = []

    sample_items = list(mapping.items())
    for i, (sample_path, rows) in enumerate(sample_items, start=1):
        sp = Path(sample_path)
        if not sp.exists():
            print(f"[{i}/{len(sample_items)}] MISSING sample: {sample_path}")
            n_skipped += len(rows)
            for r in rows:
                manifest_rows.append(
                    {
                        "status": "missing_sample",
                        "sample_abs_path": sample_path,
                        "sample_file": str(r.get("sample_file") or ""),
                        "sample_export_name": str(r.get("sample_export_name") or ""),
                        "batch": str(r.get("batch") or ""),
                        "marker": str(r.get("marker") or ""),
                        "clone": str(r.get("clone") or ""),
                        "gate_zid": str(r.get("gate_zid") or ""),
                        "gate_name": str(r.get("gate_name") or ""),
                        "export_gate_name": str(r.get("export_gate_name") or ""),
                        "output_file": "",
                        "output_abs_path": "",
                        "events": "",
                    }
                )
            continue

        try:
            info = read_fcs_text_segment(sample_path)
            mm = memmap_fcs_data_float32(sample_path, info)
            data = np.asarray(mm, dtype=np.float64)
            par = safe_int(info["kv"].get("$PAR"), 0)
            fcs_ranges: List[Optional[float]] = []
            for p in range(1, par + 1):
                try:
                    fcs_ranges.append(float(int(str(info["kv"].get(f"$P{p}R", "0")).strip())))
                except Exception:
                    fcs_ranges.append(None)

            # Attach channel names for completeness in logical resolution.
            names: List[str] = []
            for p in range(1, par + 1):
                names.append(info["kv"].get(f"$P{p}N") or f"P{p}")
            for n in nodes.values():
                chans: List[str] = []
                for di in n.data_indices:
                    chans.append(names[di] if 0 <= di < len(names) else f"UNKNOWN_DI_{di}")
                n.fcs_channels = chans

            masks = apply_all_masks_for_sample(
                data=data,
                nodes=nodes,
                root_zid=root_zid,
                name_to_zids=name_to_zids,
                fcs_ranges=fcs_ranges,
                cfg=cfg,
                channel_names=names,
            )
        except Exception as e:
            print(f"[{i}/{len(sample_items)}] FAILED sample: {sample_path} :: {e}")
            n_skipped += len(rows)
            for r in rows:
                manifest_rows.append(
                    {
                        "status": "sample_failed",
                        "sample_abs_path": sample_path,
                        "sample_file": str(r.get("sample_file") or ""),
                        "sample_export_name": str(r.get("sample_export_name") or ""),
                        "batch": str(r.get("batch") or ""),
                        "marker": str(r.get("marker") or ""),
                        "clone": str(r.get("clone") or ""),
                        "gate_zid": str(r.get("gate_zid") or ""),
                        "gate_name": str(r.get("gate_name") or ""),
                        "export_gate_name": str(r.get("export_gate_name") or ""),
                        "output_file": "",
                        "output_abs_path": "",
                        "events": "",
                    }
                )
            continue

        sample_export_name = ""
        for r in rows:
            v = str(r.get("sample_export_name") or "").strip()
            if v:
                sample_export_name = v
                break
        sample_stem = sanitize_name(sample_export_name or sp.stem)
        used_names: Set[str] = set()

        print(f"[{i}/{len(sample_items)}] {sample_path} :: selected gates={len(rows)}")
        for r in rows:
            gz = r["gate_zid"]
            if gz not in masks:
                print(f"  - skip gate_zid={gz} (not in WTML graph)")
                n_skipped += 1
                manifest_rows.append(
                    {
                        "status": "missing_gate",
                        "sample_abs_path": sample_path,
                        "sample_file": str(r.get("sample_file") or ""),
                        "sample_export_name": str(r.get("sample_export_name") or ""),
                        "batch": str(r.get("batch") or ""),
                        "marker": str(r.get("marker") or ""),
                        "clone": str(r.get("clone") or ""),
                        "gate_zid": str(r.get("gate_zid") or ""),
                        "gate_name": str(r.get("gate_name") or ""),
                        "export_gate_name": str(r.get("export_gate_name") or ""),
                        "output_file": "",
                        "output_abs_path": "",
                        "events": "",
                    }
                )
                continue

            mask = masks[gz]
            subset = np.asarray(data[mask, :], dtype=np.float32)
            gate_name = (
                r.get(args.name_field)
                if args.name_field != "gate_zid"
                else gz
            ) or r.get("export_gate_name") or r.get("gate_name") or gz
            gate_safe = sanitize_name(gate_name)
            # Flat export layout with simplified naming:
            #   <sample>_<gate>.fcs
            # (No zid suffix; if duplicate names collide, append _2, _3, ...)
            base_name = f"{sample_stem}_{gate_safe}"
            final_name = f"{base_name}.fcs"
            if final_name.lower() in used_names:
                k = 2
                while f"{base_name}_{k}.fcs".lower() in used_names:
                    k += 1
                final_name = f"{base_name}_{k}.fcs"
            used_names.add(final_name.lower())
            out_path = outdir / final_name
            if out_path.exists() and not args.overwrite:
                print(f"  - exists (skip): {out_path.name}")
                n_skipped += 1
                manifest_rows.append(
                    {
                        "status": "exists_skip",
                        "sample_abs_path": sample_path,
                        "sample_file": str(r.get("sample_file") or ""),
                        "sample_export_name": str(r.get("sample_export_name") or ""),
                        "batch": str(r.get("batch") or ""),
                        "marker": str(r.get("marker") or ""),
                        "clone": str(r.get("clone") or ""),
                        "gate_zid": str(r.get("gate_zid") or ""),
                        "gate_name": str(r.get("gate_name") or ""),
                        "export_gate_name": str(r.get("export_gate_name") or ""),
                        "output_file": out_path.name,
                        "output_abs_path": str(out_path),
                        "events": str(int(subset.shape[0])),
                    }
                )
                continue

            try:
                write_subset_fcs(out_path=str(out_path), source_info=info, subset_data=subset)
                n_written += 1
                print(f"  - wrote: {out_path.name} (events={subset.shape[0]})")
                manifest_rows.append(
                    {
                        "status": "written",
                        "sample_abs_path": sample_path,
                        "sample_file": str(r.get("sample_file") or ""),
                        "sample_export_name": str(r.get("sample_export_name") or ""),
                        "batch": str(r.get("batch") or ""),
                        "marker": str(r.get("marker") or ""),
                        "clone": str(r.get("clone") or ""),
                        "gate_zid": str(r.get("gate_zid") or ""),
                        "gate_name": str(r.get("gate_name") or ""),
                        "export_gate_name": str(r.get("export_gate_name") or ""),
                        "output_file": out_path.name,
                        "output_abs_path": str(out_path),
                        "events": str(int(subset.shape[0])),
                    }
                )
            except Exception as e:
                print(f"  - failed: {out_path.name} :: {e}")
                n_skipped += 1
                manifest_rows.append(
                    {
                        "status": "write_failed",
                        "sample_abs_path": sample_path,
                        "sample_file": str(r.get("sample_file") or ""),
                        "sample_export_name": str(r.get("sample_export_name") or ""),
                        "batch": str(r.get("batch") or ""),
                        "marker": str(r.get("marker") or ""),
                        "clone": str(r.get("clone") or ""),
                        "gate_zid": str(r.get("gate_zid") or ""),
                        "gate_name": str(r.get("gate_name") or ""),
                        "export_gate_name": str(r.get("export_gate_name") or ""),
                        "output_file": out_path.name,
                        "output_abs_path": str(out_path),
                        "events": str(int(subset.shape[0])),
                    }
                )

    print("")
    print(f"Done. written={n_written}, skipped={n_skipped}, samples={len(sample_items)}")
    if args.manifest_csv:
        mf = Path(args.manifest_csv)
        mf.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "status",
            "sample_abs_path",
            "sample_file",
            "sample_export_name",
            "batch",
            "marker",
            "clone",
            "gate_zid",
            "gate_name",
            "export_gate_name",
            "output_file",
            "output_abs_path",
            "events",
        ]
        with mf.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in manifest_rows:
                w.writerow({k: row.get(k, "") for k in cols})
        print(f"Manifest CSV: {mf}")


if __name__ == "__main__":
    main()
